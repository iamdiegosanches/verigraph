import time
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .graph import GraphRepository
from .llm import ResponseGenerator
from .models import (
    AnswerAssessment,
    Citation,
    Claim,
    ClaimVerification,
    GraphFact,
    QueryResponse,
    RetrievedChunk,
)
from .relevance import AnswerRelevanceAssessor
from .retrieval import HybridRetriever
from .telemetry import Telemetry
from .text import excerpt
from .verification import FidelityVerifier, VerificationReport


class PipelineState(TypedDict, total=False):
    question: str
    trace_id: str
    contexts: list[RetrievedChunk]
    graph_facts: list[GraphFact]
    claims: list[Claim]
    verification: list[ClaimVerification]
    report: VerificationReport
    assessment: AnswerAssessment | None
    status: str
    revisions: int
    feedback: str


class VeriGraphPipeline:
    def __init__(
        self,
        retriever: HybridRetriever,
        graph: GraphRepository,
        generator: ResponseGenerator,
        verifier: FidelityVerifier,
        telemetry: Telemetry,
        max_revision_loops: int = 1,
        relevance_assessor: AnswerRelevanceAssessor | None = None,
    ) -> None:
        self.retriever = retriever
        self.graph = graph
        self.generator = generator
        self.verifier = verifier
        self.relevance_assessor = relevance_assessor or AnswerRelevanceAssessor()
        self.telemetry = telemetry
        self.max_revision_loops = max_revision_loops
        self.workflow = self._build_workflow()

    def ask(self, question: str) -> QueryResponse:
        started = time.perf_counter()
        trace_id = self.telemetry.start_trace(question)
        try:
            state = self.workflow.invoke(
                {
                    "question": question,
                    "trace_id": trace_id,
                    "revisions": 0,
                    "claims": [],
                    "graph_facts": [],
                    "verification": [],
                    "feedback": "",
                }
            )
            assessment = state.get("assessment")
            status = (
                "answered"
                if state.get("report")
                and state["report"].all_supported
                and assessment
                and assessment.passed
                else "abstained"
            )
            claims = state.get("claims", []) if status == "answered" else []
            contexts = state.get("contexts", [])
            used_citation_ids = {
                citation_id for claim in claims for citation_id in claim.citation_ids
            }
            citations = [
                Citation(
                    id=f"C{index + 1}",
                    chunk_id=item.chunk.id,
                    document=item.chunk.document_name,
                    section=item.chunk.section,
                    excerpt=excerpt(item.chunk.text),
                    retrieval_score=round(item.score, 4),
                )
                for index, item in enumerate(contexts)
                if f"C{index + 1}" in used_citation_ids
            ]
            if status == "answered":
                answer = " ".join(
                    f"{claim.text} {' '.join(f'[{item}]' for item in claim.citation_ids)}"
                    for claim in claims
                )
            else:
                answer = (
                    "Não sei: as fontes recuperadas não permitiram verificar uma resposta "
                    "relevante, completa e fiel para a pergunta."
                )
            response = QueryResponse(
                status=status,
                answer=answer,
                claims=claims,
                citations=citations,
                verification=state.get("verification", []),
                relevance=assessment,
                graph_facts=state.get("graph_facts", []),
                trace_id=trace_id,
                revisions=state.get("revisions", 0),
            )
            self.telemetry.finish(trace_id, response.status, (time.perf_counter() - started) * 1000)
            return response
        except Exception:
            self.telemetry.finish(trace_id, "error", (time.perf_counter() - started) * 1000)
            raise

    def _build_workflow(self):
        workflow = StateGraph(PipelineState)
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("generate", self._generate)
        workflow.add_node("verify", self._verify)
        workflow.add_node("assess", self._assess)
        workflow.add_node("revise", self._revise)
        workflow.add_node("abstain", self._abstain)
        workflow.add_edge(START, "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", "verify")
        workflow.add_edge("verify", "assess")
        workflow.add_edge("revise", "verify")
        workflow.add_conditional_edges(
            "assess",
            self._route,
            {"answered": END, "revise": "revise", "abstain": "abstain"},
        )
        workflow.add_edge("abstain", END)
        return workflow.compile()

    def _retrieve(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        retrieval = self.retriever.retrieve(state["question"])
        contexts = list(retrieval.chunks)
        self.telemetry.record(
            state["trace_id"],
            "retrieval",
            retrieval.diagnostics,
            (time.perf_counter() - started) * 1000,
        )

        started = time.perf_counter()
        graph_facts = self.graph.search(state["question"])
        known_ids = {item.chunk.id for item in contexts}
        source_ids = [
            source_id
            for fact in graph_facts
            for source_id in fact.source_chunk_ids
            if source_id not in known_ids
        ]
        for chunk in self.retriever.store.get_chunks(source_ids):
            if chunk.id not in known_ids:
                contexts.append(RetrievedChunk(chunk=chunk, score=0.0))
                known_ids.add(chunk.id)
        self.telemetry.record(
            state["trace_id"],
            "graph",
            {
                "backend": type(self.graph).__name__,
                "facts": [fact.model_dump() for fact in graph_facts],
            },
            (time.perf_counter() - started) * 1000,
        )
        return {"contexts": contexts, "graph_facts": graph_facts}

    def _generate(self, state: PipelineState) -> dict[str, Any]:
        return self._generate_with_feedback(state, state.get("feedback", ""), "generation")

    def _revise(self, state: PipelineState) -> dict[str, Any]:
        revisions = state.get("revisions", 0) + 1
        result = self._generate_with_feedback(
            {**state, "revisions": revisions}, state["feedback"], "revision"
        )
        return {**result, "revisions": revisions}

    def _generate_with_feedback(
        self, state: PipelineState, feedback: str, event_name: str
    ) -> dict[str, Any]:
        started = time.perf_counter()
        claims = self.generator.generate(
            state["question"], state.get("contexts", []), state.get("graph_facts", []), feedback
        )
        self.telemetry.record(
            state["trace_id"],
            event_name,
            {
                "generator": type(self.generator).__name__,
                "claims": [claim.model_dump() for claim in claims],
            },
            (time.perf_counter() - started) * 1000,
        )
        return {"claims": claims}

    def _verify(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        report = self.verifier.verify(state.get("claims", []), state.get("contexts", []))
        self.telemetry.record(
            state["trace_id"],
            "verification",
            {
                "threshold": self.verifier.threshold,
                "all_supported": report.all_supported,
                "results": [result.model_dump() for result in report.results],
            },
            (time.perf_counter() - started) * 1000,
        )
        return {"report": report, "verification": report.results, "feedback": report.feedback}

    def _assess(self, state: PipelineState) -> dict[str, Any]:
        started = time.perf_counter()
        report = state["report"]
        claims = state.get("claims", [])
        assessment = None
        feedback = report.feedback
        if report.all_supported:
            assessment = self.relevance_assessor.assess(
                state["question"],
                claims,
                state.get("graph_facts", []),
                state.get("contexts", []),
            )
            if not assessment.passed:
                feedback = "\n".join(
                    f"Afirmação rejeitada: {claim.text}\nMotivo: {assessment.reason}"
                    for claim in claims
                )
        self.telemetry.record(
            state["trace_id"],
            "relevance",
            {
                "assessment": assessment.model_dump() if assessment else None,
                "skipped": assessment is None,
            },
            (time.perf_counter() - started) * 1000,
        )
        return {"assessment": assessment, "feedback": feedback}

    def _route(self, state: PipelineState) -> str:
        report = state["report"]
        assessment = state.get("assessment")
        if report.all_supported and assessment and assessment.passed:
            return "answered"
        if not state.get("claims") or state.get("revisions", 0) >= self.max_revision_loops:
            return "abstain"
        return "revise"

    @staticmethod
    def _abstain(state: PipelineState) -> dict[str, Any]:
        return {"status": "abstained", "claims": []}
