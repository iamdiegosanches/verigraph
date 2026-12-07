import hashlib
import re
from dataclasses import dataclass

import numpy as np

from .embeddings import Embedder
from .models import Chunk


@dataclass
class Unit:
    text: str
    section: str


class SemanticChunker:
    def __init__(
        self,
        embedder: Embedder,
        min_chars: int = 180,
        max_chars: int = 1100,
        similarity_percentile: int = 35,
    ) -> None:
        self.embedder = embedder
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.similarity_percentile = similarity_percentile

    def chunk(self, document_id: str, document_name: str, text: str) -> list[Chunk]:
        units = self._units(text)
        if not units:
            return []
        embeddings = self.embedder.embed([unit.text for unit in units])
        similarities = [
            float(
                np.dot(
                    np.asarray(embeddings[index], dtype=np.float32),
                    np.asarray(embeddings[index + 1], dtype=np.float32),
                )
            )
            for index in range(len(units) - 1)
        ]
        threshold = (
            float(np.percentile(similarities, self.similarity_percentile)) if similarities else 1.0
        )
        groups: list[list[Unit]] = []
        current: list[Unit] = []
        current_size = 0
        for index, unit in enumerate(units):
            would_exceed = current and current_size + len(unit.text) > self.max_chars
            topic_shift = (
                current
                and current_size >= self.min_chars
                and index > 0
                and similarities[index - 1] < threshold
            )
            section_shift = current and unit.section != current[-1].section
            if would_exceed or topic_shift or section_shift:
                groups.append(current)
                current = []
                current_size = 0
            current.append(unit)
            current_size += len(unit.text) + 2
        if current:
            groups.append(current)

        if len(groups) > 1 and sum(len(unit.text) for unit in groups[-1]) < self.min_chars:
            if groups[-1][-1].section == groups[-2][-1].section:
                groups[-2].extend(groups.pop())

        chunks = []
        for ordinal, group in enumerate(groups):
            body = "\n\n".join(unit.text for unit in group).strip()
            section = group[0].section
            chunk_id = hashlib.sha256(f"{document_id}:{ordinal}:{body}".encode()).hexdigest()[:20]
            chunks.append(
                Chunk(
                    id=chunk_id,
                    document_id=document_id,
                    document_name=document_name,
                    ordinal=ordinal,
                    text=body,
                    section=section,
                    embedding=embeddings[0] if len(units) == 1 else [],
                )
            )
        if len(chunks) > 1:
            chunk_embeddings = self.embedder.embed([chunk.text for chunk in chunks])
            for chunk, embedding in zip(chunks, chunk_embeddings, strict=True):
                chunk.embedding = embedding
        return chunks

    def _units(self, text: str) -> list[Unit]:
        lines = text.replace("\r\n", "\n").split("\n")
        section = "Documento"
        units: list[Unit] = []
        paragraph: list[str] = []

        def flush() -> None:
            if paragraph:
                units.extend(self._split_long("\n".join(paragraph).strip(), section))
                paragraph.clear()

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("#"):
                flush()
                section = stripped.lstrip("#").strip() or section
            elif not stripped:
                flush()
            elif stripped.startswith("|"):
                if paragraph and not paragraph[-1].startswith("|"):
                    flush()
                paragraph.append(stripped)
            else:
                if paragraph and paragraph[-1].startswith("|"):
                    flush()
                paragraph.append(stripped)
        flush()
        return [unit for unit in units if unit.text]

    def _split_long(self, text: str, section: str) -> list[Unit]:
        if len(text) <= self.max_chars:
            return [Unit(text=text, section=section)]
        pieces = re.split(r"(?<=[.!?;])\s+", text)
        result: list[Unit] = []
        current = ""
        for piece in pieces:
            if current and len(current) + len(piece) > self.max_chars:
                result.append(Unit(text=current.strip(), section=section))
                current = ""
            current += " " + piece
        if current.strip():
            result.append(Unit(text=current.strip(), section=section))
        return result
