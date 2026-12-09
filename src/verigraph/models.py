from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str
    document_id: str
    document_name: str
    ordinal: int
    text: str
    embedding: list[float] = Field(default_factory=list, exclude=True)
    section: str = ""


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None


class GraphFact(BaseModel):
    text: str
    source_chunk_ids: list[str]
    relationship: str


class Claim(BaseModel):
    text: str
    citation_ids: list[str]


class Citation(BaseModel):
    id: str
    chunk_id: str
    document: str
    section: str = ""
    excerpt: str
    retrieval_score: float


class ClaimVerification(BaseModel):
    claim: str
    supported: bool
    score: float
    citation_ids: list[str]
    reason: str


class AnswerAssessment(BaseModel):
    relevant: bool
    complete: bool | None
    score: float
    reason: str

    @property
    def passed(self) -> bool:
        return self.relevant and self.complete is not False


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class QueryResponse(BaseModel):
    status: Literal["answered", "abstained"]
    answer: str
    claims: list[Claim]
    citations: list[Citation]
    verification: list[ClaimVerification]
    relevance: AnswerAssessment | None = None
    graph_facts: list[GraphFact]
    trace_id: str
    revisions: int


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    nodes: int
    edges: int
    skipped: list[str]
