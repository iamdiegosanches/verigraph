from pathlib import Path

from verigraph.evaluation import evaluate_pipeline


def test_versioned_evaluation_passes_all_gates(services, tmp_path):
    dataset = Path(__file__).parents[1] / "evals" / "dataset.jsonl"
    report = evaluate_pipeline(services.pipeline, dataset, tmp_path / "latest.json")
    assert report["passed"], {case["id"]: case for case in report["results"] if not case["correct"]}
    assert report["cases"] == 13
    assert report["metrics"]["faithfulness"] == 1.0
    assert report["metrics"]["answer_relevance_gate"] == 1.0
    assert report["metrics"]["catalog_completeness"] == 1.0
    assert (tmp_path / "latest.json").exists()
