import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .pipeline import VeriGraphPipeline
from .text import lexical_overlap, normalize


def load_dataset(path: Path) -> list[dict[str, Any]]:
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    if not records:
        raise ValueError("Dataset de avaliação vazio")
    return records


def evaluate_pipeline(
    pipeline: VeriGraphPipeline, dataset_path: Path, output_path: Path
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    cases = []
    for record in dataset:
        response = pipeline.ask(record["question"])
        normalized_answer = normalize(response.answer)
        required_hits = [
            fact
            for fact in record.get("required_facts", [])
            if normalize(fact) in normalized_answer
        ]
        forbidden_hits = [
            fact
            for fact in record.get("forbidden_facts", [])
            if normalize(fact) in normalized_answer
        ]
        cited_sources = {citation.document for citation in response.citations}
        required_sources = set(record.get("required_sources", []))
        source_recall = (
            len(required_sources & cited_sources) / len(required_sources)
            if required_sources
            else 1.0
        )
        if record.get("should_abstain"):
            correct = response.status == "abstained"
        else:
            correct = (
                response.status == "answered"
                and len(required_hits) == len(record.get("required_facts", []))
                and not forbidden_hits
            )
        faithfulness = (
            sum(item.supported for item in response.verification) / len(response.verification)
            if response.verification
            else (1.0 if response.status == "abstained" else 0.0)
        )
        citation_validity = (
            sum(
                bool(claim.citation_ids)
                and all(
                    citation_id in {citation.id for citation in response.citations}
                    for citation_id in claim.citation_ids
                )
                for claim in response.claims
            )
            / len(response.claims)
            if response.claims
            else (1.0 if response.status == "abstained" else 0.0)
        )
        relevancy_proxy = (
            lexical_overlap(record["question"], response.answer)
            if response.status == "answered"
            else (1.0 if correct else 0.0)
        )
        answer_relevance = (
            float(bool(response.relevance and response.relevance.relevant))
            if response.status == "answered"
            else (1.0 if correct else 0.0)
        )
        is_catalog = record.get("query_type") in {"catalog", "count"}
        catalog_completeness = (
            float(bool(response.relevance and response.relevance.complete is True))
            if is_catalog
            else None
        )
        cases.append(
            {
                "id": record["id"],
                "question": record["question"],
                "query_type": record.get("query_type", "point"),
                "status": response.status,
                "answer": response.answer,
                "correct": correct,
                "faithfulness": round(faithfulness, 4),
                "citation_validity": round(citation_validity, 4),
                "source_recall": round(source_recall, 4),
                "answer_relevancy_lexical_proxy": round(relevancy_proxy, 4),
                "answer_relevance_gate": answer_relevance,
                "catalog_completeness": catalog_completeness,
                "missing_facts": [
                    fact for fact in record.get("required_facts", []) if fact not in required_hits
                ],
                "forbidden_facts_found": forbidden_hits,
                "cited_sources": sorted(cited_sources),
                "retrieved_contexts": [citation.excerpt for citation in response.citations],
                "trace_id": response.trace_id,
                "revisions": response.revisions,
            }
        )

    def average(metric: str) -> float:
        return sum(case[metric] for case in cases) / len(cases)

    catalog_scores = [
        case["catalog_completeness"] for case in cases if case["catalog_completeness"] is not None
    ]
    metrics = {
        "faithfulness": round(average("faithfulness"), 4),
        "citation_validity": round(average("citation_validity"), 4),
        "source_recall": round(average("source_recall"), 4),
        "correctness": round(sum(case["correct"] for case in cases) / len(cases), 4),
        "answer_relevancy_lexical_proxy": round(average("answer_relevancy_lexical_proxy"), 4),
        "answer_relevance_gate": round(average("answer_relevance_gate"), 4),
        "catalog_completeness": round(
            sum(catalog_scores) / len(catalog_scores) if catalog_scores else 1.0,
            4,
        ),
        "abstention_accuracy": round(
            sum(
                case["correct"]
                for case, record in zip(cases, dataset, strict=True)
                if record.get("should_abstain")
            )
            / max(1, sum(record.get("should_abstain", False) for record in dataset)),
            4,
        ),
    }
    gates = {
        "faithfulness_eq_1": metrics["faithfulness"] == 1.0,
        "citation_validity_eq_1": metrics["citation_validity"] == 1.0,
        "source_recall_gte_0_8": metrics["source_recall"] >= 0.8,
        "correctness_gte_0_8": metrics["correctness"] >= 0.8,
        "abstention_accuracy_eq_1": metrics["abstention_accuracy"] == 1.0,
        "answer_relevance_eq_1": metrics["answer_relevance_gate"] == 1.0,
        "catalog_completeness_eq_1": metrics["catalog_completeness"] == 1.0,
    }
    report = {
        "dataset": str(dataset_path),
        "cases": len(cases),
        "generated_at": datetime.now(UTC).isoformat(),
        "metrics": metrics,
        "gates": gates,
        "passed": all(gates.values()),
        "results": cases,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
