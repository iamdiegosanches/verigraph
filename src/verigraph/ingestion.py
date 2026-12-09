import hashlib
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .chunking import SemanticChunker
from .graph import GraphExtractor
from .models import Chunk, IngestResponse
from .store import Store


@dataclass
class SourceDocument:
    id: str
    name: str
    path: str
    content_hash: str
    text: str


class IngestionService:
    def __init__(
        self, store: Store, chunker: SemanticChunker, graph_extractor: GraphExtractor
    ) -> None:
        self.store = store
        self.chunker = chunker
        self.graph_extractor = graph_extractor

    def ingest_directory(self, directory: Path, use_llm_graph: bool = False) -> IngestResponse:
        documents, skipped = self._load_documents(directory)
        if not documents:
            raise ValueError("Nenhum documento .md, .txt ou PDF com texto foi encontrado.")
        chunks_by_document = {
            document.id: self.chunker.chunk(document.id, document.name, document.text)
            for document in documents
        }
        all_chunks = [chunk for chunks in chunks_by_document.values() for chunk in chunks]
        if not all_chunks:
            raise ValueError("Os documentos não produziram chunks utilizáveis.")

        self.store.clear_knowledge_base()
        for document in documents:
            self.store.add_document(
                document.id, document.name, document.path, document.content_hash
            )
            self.store.add_chunks(chunks_by_document[document.id])
        graph_inputs = all_chunks
        if not use_llm_graph:
            graph_inputs = [
                Chunk(
                    id=chunks_by_document[document.id][0].id,
                    document_id=document.id,
                    document_name=document.name,
                    ordinal=0,
                    text=document.text,
                )
                for document in documents
                if chunks_by_document[document.id]
            ]
        nodes, edges = self.graph_extractor.build(graph_inputs, use_llm=use_llm_graph)
        return IngestResponse(
            documents=len(documents),
            chunks=len(all_chunks),
            nodes=nodes,
            edges=edges,
            skipped=skipped,
        )

    def _load_documents(self, directory: Path) -> tuple[list[SourceDocument], list[str]]:
        documents = []
        skipped = []
        paths = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in {".md", ".txt", ".pdf"}
        )
        for path in paths:
            raw = path.read_bytes()
            text = self._extract_text(path)
            if not text.strip():
                skipped.append(
                    f"{path.name}: PDF sem camada de texto; execute OCR antes da ingestão."
                )
                continue
            content_hash = hashlib.sha256(raw).hexdigest()
            document_id = hashlib.sha256(f"{path.as_posix()}:{content_hash}".encode()).hexdigest()[
                :20
            ]
            documents.append(
                SourceDocument(
                    id=document_id,
                    name=path.name,
                    path=path.as_posix(),
                    content_hash=content_hash,
                    text=text,
                )
            )
        return documents, skipped

    @staticmethod
    def _extract_text(path: Path) -> str:
        if path.suffix.lower() != ".pdf":
            return path.read_text(encoding="utf-8-sig")
        reader = PdfReader(path)
        return "\n\n".join(
            f"## Página {index + 1}\n{page.extract_text() or ''}"
            for index, page in enumerate(reader.pages)
        )
