import json
import re
from typing import Protocol

import httpx
from pydantic import SecretStr, ValidationError

from .models import Claim, GraphFact, RetrievedChunk
from .text import lexical_overlap, normalize, split_sentences, tokenize


class JsonChatClient(Protocol):
    def complete_json(self, system: str, user: str) -> dict: ...


class OpenAIChatClient:
    def __init__(self, api_key: SecretStr, base_url: str, model: str, timeout: float = 60) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete_json(self, system: str, user: str) -> dict:
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key.get_secret_value()}"},
            json={
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return json.loads(content)


class ResponseGenerator(Protocol):
    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        graph_facts: list[GraphFact],
        feedback: str = "",
    ) -> list[Claim]: ...


def evidence_sentences(text: str) -> list[str]:
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text):
        prose: list[str] = []
        for line in block.splitlines():
            stripped = line.strip()
            if stripped.startswith("|"):
                if prose:
                    units.extend(split_sentences(" ".join(prose)))
                    prose = []
                cells = [cell.strip() for cell in stripped.strip("|").split("|")]
                if cells and not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                    units.append(" | ".join(cells))
            else:
                prose.append(stripped)
        if prose:
            units.extend(split_sentences(" ".join(prose)))
    return [unit for unit in units if unit]


class LocalResponseGenerator:
    """Gerador extrativo para demonstrar o pipeline sem inventar conteúdo."""

    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        graph_facts: list[GraphFact],
        feedback: str = "",
    ) -> list[Claim]:
        citation_by_chunk = {item.chunk.id: f"C{index + 1}" for index, item in enumerate(contexts)}
        claims: list[Claim] = []
        if graph_facts:
            for fact in graph_facts:
                citations = [
                    citation_by_chunk[chunk_id]
                    for chunk_id in fact.source_chunk_ids
                    if chunk_id in citation_by_chunk
                ]
                if citations:
                    claims.extend(
                        Claim(text=sentence, citation_ids=citations)
                        for sentence in split_sentences(fact.text)
                    )
        else:
            corpus = normalize(" ".join(item.chunk.text for item in contexts))
            named_tokens = [
                match.group()
                for match in re.finditer(r"(?<!\w)[A-ZÀ-Ú][\wÀ-ú-]+", question)
                if match.start() > 0 and len(match.group()) > 1
            ]
            if any(normalize(token) not in corpus for token in named_tokens):
                return []
            focus_question = question
            if named_tokens:
                remaining = question
                for token in named_tokens:
                    remaining = re.sub(rf"(?<!\w){re.escape(token)}(?!\w)", " ", remaining)
                focus_question = remaining if tokenize(remaining) else question
            candidates: list[tuple[float, Claim]] = []
            for context in contexts:
                for sentence in evidence_sentences(context.chunk.text):
                    relevance = 0.85 * lexical_overlap(
                        focus_question, sentence
                    ) + 0.15 * lexical_overlap(question, context.chunk.text)
                    candidates.append(
                        (
                            relevance,
                            Claim(
                                text=sentence,
                                citation_ids=[citation_by_chunk[context.chunk.id]],
                            ),
                        )
                    )
            if candidates:
                relevance, best = max(candidates, key=lambda item: item[0])
                if relevance >= 0.18:
                    claims.append(best)
        if feedback:
            rejected = set(re.findall(r"Afirmação rejeitada: (.+)", feedback))
            claims = [claim for claim in claims if claim.text not in rejected]
        return claims[:5]


class OpenAIResponseGenerator:
    def __init__(self, client: JsonChatClient) -> None:
        self.client = client

    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        graph_facts: list[GraphFact],
        feedback: str = "",
    ) -> list[Claim]:
        context_text = "\n\n".join(
            f"[C{index + 1}] Documento: {item.chunk.document_name}\n{item.chunk.text}"
            for index, item in enumerate(contexts)
        )
        citation_by_chunk = {item.chunk.id: f"C{index + 1}" for index, item in enumerate(contexts)}
        facts_text = "\n".join(
            f"- {fact.text} Fontes: {', '.join(citations)}"
            for fact in graph_facts
            if (
                citations := [
                    citation_by_chunk[source]
                    for source in fact.source_chunk_ids
                    if source in citation_by_chunk
                ]
            )
        )
        system = """Você responde em português usando exclusivamente as fontes fornecidas.
Cada afirmação deve ser uma frase autocontida e citar um ou mais IDs [C1], [C2].
Não use conhecimento externo. Se as fontes não bastarem, retorne uma lista vazia.
Retorne JSON no formato {"claims":[{"text":"frase sem a citação","citation_ids":["C1"]}]}.
Não inclua Markdown nem uma introdução. Fatos do grafo também exigem as fontes indicadas."""
        user = f"Pergunta: {question}\n\nFontes:\n{context_text}\n\nFatos do grafo:\n{facts_text}"
        if feedback:
            user += (
                "\n\nA tentativa anterior falhou na verificação. "
                f"Corrija ou remova estas afirmações:\n{feedback}"
            )
        payload = self.client.complete_json(system, user)
        claims: list[Claim] = []
        for raw in payload.get("claims", []):
            try:
                claim = Claim.model_validate(raw)
            except ValidationError:
                continue
            for sentence in split_sentences(claim.text):
                claims.append(Claim(text=sentence, citation_ids=claim.citation_ids))
        return claims


class HeuristicGraphExtractionClient:
    def complete_json(self, system: str, user: str) -> dict:
        raise RuntimeError("Extração por LLM requer VERIGRAPH_LLM_PROVIDER=openai")
