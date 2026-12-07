import argparse
import json
from pathlib import Path

import uvicorn

from .evaluation import evaluate_pipeline
from .services import get_services


def main() -> None:
    parser = argparse.ArgumentParser(prog="verigraph", description="VeriGraph RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingere os documentos")
    ingest_parser.add_argument("--path", type=Path)

    query_parser = subparsers.add_parser("query", help="Consulta a base")
    query_parser.add_argument("question")

    eval_parser = subparsers.add_parser("eval", help="Executa avaliação determinística")
    eval_parser.add_argument("--dataset", type=Path, default=Path("evals/dataset.jsonl"))
    eval_parser.add_argument("--output", type=Path, default=Path("data/eval/latest.json"))

    ragas_parser = subparsers.add_parser("ragas", help="Executa métricas RAGAS com LLM")
    ragas_parser.add_argument("--input", type=Path, default=Path("data/eval/latest.json"))
    ragas_parser.add_argument("--output", type=Path, default=Path("data/eval/ragas.json"))

    serve_parser = subparsers.add_parser("serve", help="Inicia API e interface")
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")

    args = parser.parse_args()
    if args.command == "serve":
        uvicorn.run("verigraph.app:app", host=args.host, port=args.port, reload=args.reload)
        return

    services = get_services()
    try:
        if args.command == "ingest":
            result = services.ingestion.ingest_directory(
                args.path or services.settings.documents_dir,
                use_llm_graph=services.settings.llm_provider == "openai",
            )
            print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        elif args.command == "query":
            result = services.pipeline.ask(args.question)
            print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        elif args.command == "eval":
            if not services.store.list_documents():
                services.ingestion.ingest_directory(services.settings.documents_dir)
            report = evaluate_pipeline(services.pipeline, args.dataset, args.output)
            print(json.dumps({"metrics": report["metrics"], "gates": report["gates"]}, indent=2))
            if not report["passed"]:
                raise SystemExit(1)
        elif args.command == "ragas":
            from .ragas_eval import run_ragas

            print(json.dumps(run_ragas(args.input, args.output, services.settings), indent=2))
    finally:
        services.close()
