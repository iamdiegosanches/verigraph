import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .models import IngestResponse, QueryRequest, QueryResponse
from .services import Services, get_services

STATIC_DIR = Path(__file__).parent / "static"


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        current = services or get_services()
        if not current.store.list_documents():
            current.ingestion.ingest_directory(
                current.settings.documents_dir,
                use_llm_graph=current.settings.llm_provider == "openai",
            )
        yield
        if services is None:
            current.close()

    app = FastAPI(
        title="VeriGraph RAG",
        description="RAG com citações verificadas, GraphRAG e traces auditáveis.",
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/api/health")
    def health() -> dict:
        current = services or get_services()
        nodes, edges = current.graph.counts()
        return {
            "status": "ok",
            "documents": len(current.store.list_documents()),
            "chunks": len(current.store.list_chunks()),
            "nodes": nodes,
            "edges": edges,
            "llm_provider": current.settings.llm_provider,
            "embedding_provider": current.settings.embedding_provider,
            "reranker_provider": current.settings.reranker_provider,
            "graph_backend": current.settings.graph_backend,
            "verification_threshold": current.settings.verification_threshold,
        }

    @app.post("/api/query", response_model=QueryResponse)
    def query(request: QueryRequest) -> QueryResponse:
        current = services or get_services()
        return current.pipeline.ask(request.question)

    @app.post("/api/ingest", response_model=IngestResponse)
    def ingest() -> IngestResponse:
        current = services or get_services()
        try:
            return current.ingestion.ingest_directory(
                current.settings.documents_dir,
                use_llm_graph=current.settings.llm_provider == "openai",
            )
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/api/documents")
    def documents() -> list[dict]:
        return (services or get_services()).store.list_documents()

    @app.get("/api/graph")
    def graph() -> dict:
        return (services or get_services()).store.graph_overview()

    @app.get("/api/traces")
    def traces() -> list[dict]:
        return (services or get_services()).store.list_traces()

    @app.get("/api/traces/{trace_id}")
    def trace(trace_id: str) -> dict:
        result = (services or get_services()).store.get_trace(trace_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Trace não encontrado")
        return result

    @app.get("/api/evaluation/latest")
    def latest_evaluation() -> dict:
        current = services or get_services()
        path = current.settings.data_dir / "eval" / "latest.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Avaliação ainda não executada")
        return json.loads(path.read_text(encoding="utf-8"))

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
