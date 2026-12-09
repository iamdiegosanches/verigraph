from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import SecretStr
from rank_bm25 import BM25Okapi

from .embeddings import Embedder, cosine
from .models import RetrievedChunk
from .store import Store
from .text import lexical_overlap, tokenize


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    diagnostics: dict[str, Any]


class Reranker(Protocol):
    def rerank(self, question: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]: ...


class LocalReranker:
    def rerank(self, question: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        for candidate in candidates:
            overlap = lexical_overlap(question, candidate.chunk.text)
            dense = max(0.0, candidate.score)
            candidate.score = round(0.75 * overlap + 0.25 * dense, 6)
        return sorted(candidates, key=lambda item: item.score, reverse=True)


class CohereReranker:
    def __init__(self, api_key: SecretStr, model: str, top_k: int) -> None:
        self.api_key = api_key
        self.model = model
        self.top_k = top_k

    def rerank(self, question: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        response = httpx.post(
            "https://api.cohere.com/v2/rerank",
            headers={"Authorization": f"Bearer {self.api_key.get_secret_value()}"},
            json={
                "model": self.model,
                "query": question,
                "documents": [item.chunk.text for item in candidates],
                "top_n": min(self.top_k, len(candidates)),
            },
            timeout=45,
        )
        response.raise_for_status()
        reranked = []
        for result in response.json()["results"]:
            candidate = candidates[result["index"]].model_copy(deep=True)
            candidate.score = result["relevance_score"]
            reranked.append(candidate)
        return reranked


class HybridRetriever:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        reranker: Reranker,
        candidates: int = 12,
        top_k: int = 5,
        dense_weight: float = 0.55,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.reranker = reranker
        self.candidates = candidates
        self.top_k = top_k
        self.dense_weight = dense_weight

    def retrieve(self, question: str) -> RetrievalResult:
        chunks = self.store.list_chunks()
        if not chunks:
            return RetrievalResult(chunks=[], diagnostics={"status": "empty"})
        question_embedding = self.embedder.embed_query(question)
        dense_scores = [cosine(question_embedding, chunk.embedding) for chunk in chunks]
        dense_order = sorted(range(len(chunks)), key=lambda i: dense_scores[i], reverse=True)

        tokenized_corpus = [tokenize(chunk.text, remove_stopwords=False) for chunk in chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        lexical_scores = bm25.get_scores(tokenize(question, remove_stopwords=False))
        lexical_order = sorted(range(len(chunks)), key=lambda i: lexical_scores[i], reverse=True)
        dense_ranks = {index: rank + 1 for rank, index in enumerate(dense_order)}
        lexical_ranks = {index: rank + 1 for rank, index in enumerate(lexical_order)}

        fused: list[RetrievedChunk] = []
        for index, chunk in enumerate(chunks):
            dense_rank = dense_ranks[index]
            lexical_rank = lexical_ranks[index]
            score = self.dense_weight / (60 + dense_rank) + (1 - self.dense_weight) / (
                60 + lexical_rank
            )
            fused.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    dense_rank=dense_rank,
                    lexical_rank=lexical_rank,
                )
            )
        candidates = sorted(fused, key=lambda item: item.score, reverse=True)[: self.candidates]
        reranked = self.reranker.rerank(question, candidates)[: self.top_k]
        diagnostics = {
            "documents_considered": len(chunks),
            "fusion": "weighted_reciprocal_rank_fusion",
            "dense_weight": self.dense_weight,
            "reranker": type(self.reranker).__name__,
            "candidates": [
                {
                    "chunk_id": item.chunk.id,
                    "document": item.chunk.document_name,
                    "dense_rank": item.dense_rank,
                    "bm25_rank": item.lexical_rank,
                    "rerank_score": round(item.score, 4),
                }
                for item in reranked
            ],
        }
        return RetrievalResult(chunks=reranked, diagnostics=diagnostics)
