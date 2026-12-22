import math
import re

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2]


_TR_FOLD = str.maketrans(
    {"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "â": "a", "î": "i", "û": "u"}
)


def tokenize_folded(text: str) -> list[str]:
    return [
        t.translate(_TR_FOLD) for t in tokenize((text or "").replace("İ", "i").replace("I", "ı"))
    ]


def bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Basit BM25 sözcüksel puanları (anlamsal skorla birleştirmek için). Türkçe harfler katlanır."""
    q_terms = set(tokenize_folded(query))
    if not documents or not q_terms:
        return [0.0] * len(documents)
    tokenized = [tokenize_folded(d) for d in documents]
    avg_len = sum(len(t) for t in tokenized) / max(1, len(tokenized))
    n_docs = len(tokenized)
    df = {term: sum(1 for toks in tokenized if term in toks) for term in q_terms}
    scores = [0.0] * n_docs
    for i, toks in enumerate(tokenized):
        length = len(toks) or 1
        for term in q_terms:
            tf = toks.count(term)
            if not tf:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            scores[i] += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * length / avg_len))
    return scores
