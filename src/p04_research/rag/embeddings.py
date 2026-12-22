"""Yerel gömme (embedding) modelleri: Ollama (anlamsal) ve özetleme tabanlı sözcüksel yedek.

- ``OllamaEmbedder``: yerel Ollama sunucusundaki gömme modeli (varsayılan ``nomic-embed-text``).
  Ücretli API bağımlılığı yoktur; adres SSRF koruması nedeniyle yalnızca yerel olabilir.
- ``HashingEmbedder``: Ollama'da gömme modeli yoksa kullanılan sözcüksel (anlamsal OLMAYAN) yedek.
  Arayüzde ve kayıtta ``embedding_kind="lexical"`` olarak açıkça etiketlenir.
"""

from __future__ import annotations

import hashlib
import math
import re
from urllib.parse import urlsplit

import httpx
import numpy as np

from p04_research.providers.base import ProviderError

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}


def validate_local_url(url: str) -> str:
    """Yalnızca yerel ağdaki http(s) adreslerini kabul eder (SSRF koruması)."""
    cleaned = (url or "").strip().rstrip("/")
    parts = urlsplit(cleaned)
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("A valid http(s) local URL is required")
    if host not in _LOCAL_HOSTS and not host.endswith(".local"):
        raise ValueError("Embedding endpoint must point to localhost or a .local host")
    return cleaned


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if len(t) >= 2]


class HashingEmbedder:
    """Özellik karma (feature hashing) ile TF-IDF benzeri sözcüksel vektör. Anlamsal değildir."""

    kind = "lexical"

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim
        self.model = f"hashing-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            grams = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
            for gram in grams:
                digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if digest[4] & 1 else -1.0
                out[row, idx] += sign
            norm = float(np.linalg.norm(out[row]))
            if norm > 0:
                out[row] /= norm
        return out


class OllamaEmbedder:
    """Ollama `/api/embed` uç noktası; yoksa OpenAI uyumlu `/v1/embeddings` denenir."""

    kind = "semantic"

    def __init__(self, base_url: str, model: str, timeout: float = 120.0, client: httpx.Client | None = None) -> None:
        cleaned = validate_local_url(base_url)
        self.origin = cleaned[:-3] if cleaned.endswith("/v1") else cleaned
        self.model = model
        self.timeout = timeout
        self._client = client or httpx.Client(timeout=timeout)

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            vectors.extend(self._embed_batch(batch))
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        try:
            resp = self._client.post(f"{self.origin}/api/embed", json={"model": self.model, "input": batch})
            if resp.status_code == 404:
                resp = self._client.post(f"{self.origin}/v1/embeddings", json={"model": self.model, "input": batch})
                if resp.status_code < 400:
                    return [item["embedding"] for item in resp.json().get("data", [])]
        except httpx.TimeoutException as exc:
            raise ProviderError("timeout", "Yerel gömme modeli zamanında yanıt vermedi.", True) from exc
        except httpx.RequestError as exc:
            raise ProviderError("network_error", f"Yerel gömme sunucusuna ulaşılamadı: {type(exc).__name__}", True) from exc
        if resp.status_code >= 400:
            detail = resp.text[:200]
            raise ProviderError(
                "api_error",
                f"Gömme modeli '{self.model}' kullanılamadı (HTTP {resp.status_code}). "
                f"`ollama pull {self.model}` ile indirin. {detail}",
                False,
            )
        data = resp.json()
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise ProviderError("api_error", "Gömme yanıtı beklenen biçimde değil.", False)
        return embeddings


def make_embedder(base_url: str, model: str, probe: bool = True):
    """Ollama gömme modelini dener; erişilemezse sözcüksel yedeğe düşer. (embedder, uyarı) döndürür."""
    try:
        embedder = OllamaEmbedder(base_url, model)
    except ValueError as exc:
        return HashingEmbedder(), f"Gömme adresi reddedildi ({exc}); sözcüksel arama kullanılıyor."
    if not probe:
        return embedder, None
    try:
        embedder.embed(["probe"])
        return embedder, None
    except ProviderError as exc:
        return HashingEmbedder(), f"{exc.message} Sözcüksel (anlamsal olmayan) arama kullanılıyor."


_TR_FOLD = str.maketrans({"ç": "c", "ğ": "g", "ı": "i", "ö": "o", "ş": "s", "ü": "u", "â": "a", "î": "i", "û": "u"})


def tokenize_folded(text: str) -> list[str]:
    """Türkçe harfleri ASCII karşılığına indirger: OCR çıktısı ('gunes') ile sorgu ('güneş') eşleşebilsin.

    Yalnızca anında hesaplanan BM25 puanında kullanılır; kayıtlı vektörler (HashingEmbedder) değişmez.
    """
    return [t.translate(_TR_FOLD) for t in tokenize((text or "").replace("İ", "i").replace("I", "ı"))]


def bm25_scores(query: str, documents: list[str], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Basit BM25 sözcüksel puanları (anlamsal skorla birleştirmek için). Türkçe harfler katlanır."""
    q_terms = set(tokenize_folded(query))
    if not documents or not q_terms:
        return np.zeros(len(documents), dtype=np.float32)
    tokenized = [tokenize_folded(d) for d in documents]
    avg_len = sum(len(t) for t in tokenized) / max(1, len(tokenized))
    n_docs = len(tokenized)
    df = {term: sum(1 for toks in tokenized if term in toks) for term in q_terms}
    scores = np.zeros(n_docs, dtype=np.float32)
    for i, toks in enumerate(tokenized):
        length = len(toks) or 1
        for term in q_terms:
            tf = toks.count(term)
            if not tf:
                continue
            idf = math.log(1 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            scores[i] += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * length / avg_len))
    return scores
