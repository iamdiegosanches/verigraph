from .models import AnswerAssessment, Claim, GraphFact, RetrievedChunk
from .query import detect_catalog_intent
from .text import normalize, tokenize

GENERIC_QUERY_TOKENS = {
    "cadastrado",
    "cadastrada",
    "cadastrados",
    "cadastradas",
    "disponivel",
    "disponiveis",
    "diz",
    "existe",
    "existem",
    "liste",
    "listar",
    "mostre",
    "apresente",
    "antes",
    "depois",
    "posterior",
    "anterior",
    "mudou",
    "mudar",
    "mudanca",
    "mudancas",
    "entrada",
    "vigor",
    "quanto",
    "quantos",
    "quanta",
    "quantas",
    "quem",
    "temos",
}


def semantic_tokens(text: str) -> set[str]:
    tokens = set()
    for token in tokenize(text):
        if len(token) > 4 and token.endswith("res"):
            token = token[:-2]
        elif len(token) > 4 and token.endswith("s"):
            token = token[:-1]
        tokens.add(token)
    return tokens


class AnswerRelevanceAssessor:
    def __init__(self, threshold: float = 0.25) -> None:
        self.threshold = threshold

    def assess(
        self,
        question: str,
        claims: list[Claim],
        graph_facts: list[GraphFact],
        contexts: list[RetrievedChunk],
    ) -> AnswerAssessment:
        if not claims:
            return AnswerAssessment(
                relevant=False,
                complete=False,
                score=0.0,
                reason="Nenhuma afirmação foi produzida para avaliar.",
            )
        answer = " ".join(claim.text for claim in claims)
        normalized_answer = normalize(answer)
        question_tokens = semantic_tokens(question)
        answer_tokens = semantic_tokens(answer)
        lexical_score = (
            len(question_tokens & answer_tokens) / len(question_tokens) if question_tokens else 0.0
        )
        intent = detect_catalog_intent(question)
        expected_facts = graph_facts
        if intent:
            expected_facts = [
                fact
                for fact in graph_facts
                if fact.relationship
                in {
                    intent.relationship,
                    intent.relationship.removesuffix("_count"),
                }
            ]
            if not expected_facts:
                return AnswerAssessment(
                    relevant=False,
                    complete=False,
                    score=0.0,
                    reason=(
                        "A pergunta exige um catálogo completo do grafo, "
                        "mas nenhum fato desse tipo foi recuperado."
                    ),
                )

        missing_facts = [
            fact.text for fact in expected_facts if normalize(fact.text) not in normalized_answer
        ]
        graph_coverage = 1 - len(missing_facts) / len(expected_facts) if expected_facts else None
        complete = not missing_facts if expected_facts else None
        source_text = " ".join(item.chunk.text for item in contexts)
        source_tokens = semantic_tokens(source_text) | semantic_tokens(
            " ".join(fact.text for fact in graph_facts)
        )
        generic_tokens = semantic_tokens(" ".join(GENERIC_QUERY_TOKENS))
        missing_query_terms = sorted(
            token for token in question_tokens - source_tokens if token not in generic_tokens
        )
        enough_focus = bool(intent or graph_facts or len(question_tokens) >= 2)
        relevant = lexical_score >= self.threshold and len(missing_query_terms) < 2 and enough_focus
        score = min(lexical_score, graph_coverage) if graph_coverage is not None else lexical_score
        if not relevant:
            reason = (
                "A afirmação tem baixa relação lexical com a pergunta, não possui foco "
                "suficiente ou depende de termos ausentes nas fontes."
            )
            if missing_query_terms:
                reason += f" Termos sem cobertura: {', '.join(missing_query_terms)}."
        elif complete is False:
            reason = (
                "A resposta é relacionada à pergunta, mas omite fatos do catálogo ou "
                f"do plano do grafo: {' | '.join(missing_facts)}"
            )
        elif complete:
            reason = (
                "A resposta cobre todos os fatos retornados pelo plano do grafo e mantém "
                "relação lexical com a pergunta."
            )
        else:
            reason = (
                "A resposta mantém relação lexical com a pergunta. A completude semântica "
                "de uma resposta pontual não é comprovada por este proxy."
            )
        return AnswerAssessment(
            relevant=relevant,
            complete=complete,
            score=round(score, 4),
            reason=reason,
        )
