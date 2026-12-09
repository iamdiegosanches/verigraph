import re
import unicodedata

STOPWORDS = {
    "a",
    "ao",
    "aos",
    "as",
    "com",
    "como",
    "da",
    "das",
    "de",
    "do",
    "dos",
    "e",
    "em",
    "entre",
    "foi",
    "foram",
    "mais",
    "na",
    "nas",
    "no",
    "nos",
    "o",
    "os",
    "ou",
    "para",
    "pela",
    "pelo",
    "por",
    "qual",
    "quais",
    "que",
    "se",
    "sem",
    "ser",
    "são",
    "sao",
    "um",
    "uma",
    "à",
    "às",
    "é",
}


def normalize(value: str) -> str:
    ascii_value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", ascii_value.lower()).strip()


def tokenize(value: str, remove_stopwords: bool = True) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)?", normalize(value))
    if remove_stopwords:
        return [token for token in tokens if token not in STOPWORDS and len(token) > 1]
    return tokens


def lexical_overlap(text: str, context: str) -> float:
    claim_tokens = tokenize(text)
    if not claim_tokens:
        return 0.0
    context_tokens = set(tokenize(context))
    return sum(token in context_tokens for token in claim_tokens) / len(claim_tokens)


def split_sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ú0-9])", clean)
    return [sentence.strip() for sentence in sentences if sentence.strip()]


def excerpt(text: str, limit: int = 280) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"
