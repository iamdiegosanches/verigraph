import pytest

from verigraph.models import Chunk, Claim, GraphFact, RetrievedChunk
from verigraph.relevance import AnswerRelevanceAssessor


def test_supported_but_irrelevant_claim_does_not_pass_answer_gate(services):
    text = (
        "A autenticação multifator passa a ser obrigatória para todo acesso remoto, "
        "inclusive para fornecedores e administradores de sistemas."
    )
    chunk = Chunk(
        id="policy-chunk",
        document_id="policy",
        document_name="politica.md",
        ordinal=0,
        text=text,
        embedding=[],
    )
    claim = Claim(text=text, citation_ids=["C1"])
    contexts = [RetrievedChunk(chunk=chunk, score=1.0)]
    fidelity = services.verifier.verify([claim], contexts)
    assert fidelity.all_supported

    assessment = AnswerRelevanceAssessor().assess(
        "Quais fornecedores temos?", [claim], [], contexts
    )
    assert not assessment.passed
    assert not assessment.complete


def test_incomplete_supplier_catalog_is_rejected():
    facts = [
        GraphFact(
            text="O fornecedor Atlas Facilities está cadastrado.",
            source_chunk_ids=["atlas"],
            relationship="supplier_catalog",
        ),
        GraphFact(
            text="O fornecedor Horizonte Sistemas está cadastrado.",
            source_chunk_ids=["horizonte"],
            relationship="supplier_catalog",
        ),
    ]
    claims = [Claim(text=facts[0].text, citation_ids=["C1"])]
    assessment = AnswerRelevanceAssessor().assess("Quais fornecedores temos?", claims, facts, [])
    assert assessment.relevant
    assert assessment.complete is False
    assert not assessment.passed
    assert "Horizonte Sistemas" in assessment.reason


def test_supplier_catalog_is_complete_and_cited(services):
    response = services.pipeline.ask("Quais fornecedores temos?")
    assert response.status == "answered"
    assert "Atlas Facilities" in response.answer
    assert "Horizonte Sistemas" in response.answer
    assert "autenticação multifator" not in response.answer
    assert response.relevance.complete is True
    assert {fact.relationship for fact in response.graph_facts} == {"supplier_catalog"}
    assert {citation.document for citation in response.citations} == {
        "contrato-atlas-2023.md",
        "contrato-atlas-2024.md",
        "contrato-horizonte-2024.md",
    }


def test_contract_count_is_a_cited_graph_aggregation(services):
    response = services.pipeline.ask("Quantos contratos estão cadastrados?")
    assert response.status == "answered"
    assert "três contratos" in response.answer
    assert all(
        contract in response.answer for contract in ("CT-2023-017", "CT-2024-001", "CT-2024-009")
    )
    assert response.relevance.complete is True
    assert response.graph_facts[0].relationship == "contract_catalog_count"


@pytest.mark.parametrize(
    "question",
    [
        "Qual é a capital da França?",
        "Qual é o desconto trimestral do contrato CT-2024-001?",
        "Quais são as condições?",
    ],
)
def test_irrelevant_or_under_specified_questions_abstain(services, question):
    response = services.pipeline.ask(question)
    assert response.status == "abstained"
    assert response.claims == []


def test_point_answer_does_not_claim_proven_completeness(services):
    response = services.pipeline.ask(
        "Qual é o prazo de atendimento de chamados críticos no contrato CT-2024-001?"
    )
    assert response.status == "answered"
    assert response.relevance.relevant
    assert response.relevance.complete is None
    assert "não é comprovada" in response.relevance.reason
