from fastapi.testclient import TestClient

from verigraph.app import create_app
from verigraph.llm import LocalResponseGenerator
from verigraph.models import Chunk, Claim, RetrievedChunk
from verigraph.pipeline import VeriGraphPipeline


def test_multi_hop_answer_is_filtered_and_cited(services):
    response = services.pipeline.ask(
        "Quais contratos do fornecedor Atlas Facilities foram assinados depois que a "
        "Política de Segurança PS-02 mudou?"
    )
    assert response.status == "answered"
    assert "CT-2024-001" in response.answer
    assert "15/03/2024" in response.answer
    assert "CT-2023-017" not in response.answer
    assert response.verification
    assert all(item.supported for item in response.verification)
    assert {citation.document for citation in response.citations} == {
        "contrato-atlas-2024.md",
        "politica-seguranca-ps02.md",
    }


def test_unknown_supplier_causes_abstention(services):
    response = services.pipeline.ask(
        "Qual é o limite de reajuste anual do contrato com a Padaria Estrela do Bairro?"
    )
    assert response.status == "abstained"
    assert response.claims == []
    assert "Não sei" in response.answer


def test_verifier_rejects_unsupported_claim(services):
    chunk = Chunk(
        id="chunk-1",
        document_id="doc-1",
        document_name="fonte.txt",
        ordinal=0,
        text="O contrato CT-01 tem vigência de 12 meses.",
        embedding=[],
    )
    report = services.verifier.verify(
        [Claim(text="O contrato CT-01 tem vigência de 36 meses.", citation_ids=["C1"])],
        [RetrievedChunk(chunk=chunk, score=1.0)],
    )
    assert not report.all_supported
    assert report.results[0].score < services.settings.verification_threshold


def test_trace_exposes_each_decision(services):
    response = services.pipeline.ask("Quem deve abrir a ponte de crise e em quanto tempo?")
    trace = services.store.get_trace(response.trace_id)
    names = [event["name"] for event in trace["events"]]
    assert names[:3] == ["retrieval", "graph", "generation"]
    assert "verification" in names
    assert "relevance" in names
    assert trace["status"] == response.status


def test_api_query_and_health(services):
    with TestClient(create_app(services)) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["documents"] == 5
        question = "Qual é o prazo de atendimento de chamados críticos no contrato CT-2024-001?"
        response = client.post("/api/query", json={"question": question})
        assert response.status_code == 200
        assert "2 horas" in response.json()["answer"]


class FlakyGenerator:
    def __init__(self):
        self.fallback = LocalResponseGenerator()

    def generate(self, question, contexts, graph_facts, feedback=""):
        if feedback:
            return self.fallback.generate(question, contexts, graph_facts, feedback)
        return [
            Claim(
                text="O plantonista deve abrir a ponte de crise em até 30 minutos.",
                citation_ids=["C1"],
            )
        ]


def test_failed_claim_is_revised_before_delivery(services):
    pipeline = VeriGraphPipeline(
        services.retriever,
        services.graph,
        FlakyGenerator(),
        services.verifier,
        services.telemetry,
        max_revision_loops=1,
    )
    response = pipeline.ask("Quem deve abrir a ponte de crise e em quanto tempo?")
    assert response.status == "answered"
    assert response.revisions == 1
    assert "15 minutos" in response.answer
    assert "30 minutos" not in response.answer
    trace = services.store.get_trace(response.trace_id)
    assert "revision" in [event["name"] for event in trace["events"]]
