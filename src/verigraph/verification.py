import re
from dataclasses import dataclass

from .models import Claim, ClaimVerification, RetrievedChunk
from .text import lexical_overlap, tokenize


@dataclass
class VerificationReport:
    results: list[ClaimVerification]

    @property
    def all_supported(self) -> bool:
        return bool(self.results) and all(result.supported for result in self.results)

    @property
    def feedback(self) -> str:
        failures = [result for result in self.results if not result.supported]
        return "\n".join(
            f"Afirmação rejeitada: {result.claim}\nMotivo: {result.reason}" for result in failures
        )


class FidelityVerifier:
    def __init__(self, threshold: float = 0.30) -> None:
        self.threshold = threshold

    def verify(self, claims: list[Claim], contexts: list[RetrievedChunk]) -> VerificationReport:
        sources = {f"C{index + 1}": item.chunk for index, item in enumerate(contexts)}
        results = []
        for claim in claims:
            unique_ids = list(dict.fromkeys(claim.citation_ids))
            cited = [sources[citation_id] for citation_id in unique_ids if citation_id in sources]
            invalid_ids = [citation_id for citation_id in unique_ids if citation_id not in sources]
            if not claim.text.strip() or not tokenize(claim.text):
                results.append(
                    ClaimVerification(
                        claim=claim.text,
                        supported=False,
                        score=0,
                        citation_ids=unique_ids,
                        reason="Afirmação vazia ou sem conteúdo lexical.",
                    )
                )
                continue
            if not cited:
                reason = "Nenhuma citação válida foi fornecida."
                results.append(
                    ClaimVerification(
                        claim=claim.text,
                        supported=False,
                        score=0,
                        citation_ids=unique_ids,
                        reason=reason,
                    )
                )
                continue
            individual_scores = [lexical_overlap(claim.text, source.text) for source in cited]
            combined_text = "\n".join(source.text for source in cited)
            combined_score = lexical_overlap(claim.text, combined_text)
            score = max(max(individual_scores), combined_score)
            claim_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", claim.text))
            source_numbers = set(re.findall(r"\d+(?:[.,]\d+)?", combined_text))
            missing_numbers = sorted(claim_numbers - source_numbers)
            supported = not invalid_ids and not missing_numbers and score >= self.threshold
            if invalid_ids:
                reason = f"Citações inexistentes: {', '.join(invalid_ids)}."
            elif missing_numbers:
                score = 0.0
                reason = f"Números ou datas sem suporte na fonte: {', '.join(missing_numbers)}."
            elif supported:
                reason = "Sobreposição lexical igual ou superior ao limiar configurado."
            else:
                reason = (
                    f"Sobreposição lexical {score:.2f} abaixo do limiar "
                    f"{self.threshold:.2f}; a afirmação pode extrapolar a fonte."
                )
            results.append(
                ClaimVerification(
                    claim=claim.text,
                    supported=supported,
                    score=round(score, 4),
                    citation_ids=unique_ids,
                    reason=reason,
                )
            )
        return VerificationReport(results=results)
