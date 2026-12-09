import re
from dataclasses import dataclass

from .text import normalize


@dataclass(frozen=True)
class CatalogIntent:
    entity_kind: str
    count: bool = False

    @property
    def relationship(self) -> str:
        prefix = {
            "Supplier": "supplier",
            "Contract": "contract",
            "Policy": "policy",
        }[self.entity_kind]
        return f"{prefix}_catalog{'_count' if self.count else ''}"


def detect_catalog_intent(question: str) -> CatalogIntent | None:
    normalized = normalize(question)
    if any(term in normalized for term in ("antes", "depois", "posterior", "anterior")):
        return None
    if not re.search(
        r"\b(quais|liste|listar|mostre|apresente|temos|existem|cadastrad\w*|"
        r"disponiv\w*|quanto|quantos|quanta|quantas|quem sao)\b",
        normalized,
    ):
        return None
    matches = []
    for pattern, kind in (
        (r"\bfornecedor\w*\b", "Supplier"),
        (r"\bcontrat\w*\b", "Contract"),
        (r"\bpolitica\w*\b", "Policy"),
    ):
        match = re.search(pattern, normalized)
        if match:
            matches.append((match.start(), kind))
    if not matches:
        return None
    kind = min(matches)[1]
    count = bool(re.search(r"\b(quanto|quantos|quanta|quantas)\b", normalized))
    return CatalogIntent(kind, count)
