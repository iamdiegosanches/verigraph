import asyncio
import json
from pathlib import Path

from .config import Settings


def run_ragas(local_report_path: Path, output_path: Path, settings: Settings) -> dict:
    if settings.llm_provider != "openai":
        raise ValueError("RAGAS exige VERIGRAPH_LLM_PROVIDER=openai e uma chave válida.")
    try:
        from openai import AsyncOpenAI
        from ragas.embeddings import OpenAIEmbeddings as RagasOpenAIEmbeddings
        from ragas.llms import llm_factory
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness
    except ImportError as error:
        raise RuntimeError(
            'Instale as dependências opcionais: pip install -e ".[ragas]"'
        ) from error

    local_report = json.loads(local_report_path.read_text(encoding="utf-8"))
    samples = [case for case in local_report["results"] if case["status"] == "answered"]
    if not samples:
        raise ValueError("Não há respostas para avaliar com RAGAS.")

    client = AsyncOpenAI(
        api_key=settings.llm_api_key.get_secret_value(), base_url=settings.llm_base_url
    )
    llm = llm_factory(settings.llm_model, client=client)
    embeddings = RagasOpenAIEmbeddings(client=client, model=settings.embedding_model)
    faithfulness = Faithfulness(llm=llm)
    relevancy = AnswerRelevancy(llm=llm, embeddings=embeddings)

    async def score_samples() -> list[dict]:
        results = []
        for case in samples:
            faith_result = await faithfulness.ascore(
                user_input=case["question"],
                response=case["answer"],
                retrieved_contexts=case["retrieved_contexts"],
            )
            relevance_result = await relevancy.ascore(
                user_input=case["question"], response=case["answer"]
            )
            results.append(
                {
                    "id": case["id"],
                    "faithfulness": faith_result.value,
                    "answer_relevancy": relevance_result.value,
                }
            )
        return results

    results = asyncio.run(score_samples())
    output = {
        "samples": len(results),
        "scores": {
            "faithfulness": sum(item["faithfulness"] for item in results) / len(results),
            "answer_relevancy": sum(item["answer_relevancy"] for item in results) / len(results),
        },
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output
