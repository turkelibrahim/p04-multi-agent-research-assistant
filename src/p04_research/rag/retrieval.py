"""Yüklenen belgelerde anlamsal + sözcüksel (hibrit) arama ve araştırma akışı için arama sağlayıcısı."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from p04_research.config import AppConfig
from p04_research.models import AcademicMetadata, EvidenceLevel, SourceType
from p04_research.providers.base import ProviderError, RawSearchItem, SearchResponse
from p04_research.rag.embeddings import HashingEmbedder, OllamaEmbedder, bm25_scores
from p04_research.rag.store import DocumentStore, StoredChunk
from p04_research.security.prompt_guard import sanitize_untrusted_text


@dataclass(slots=True)
class RetrievedPassage:
    document_id: str
    filename: str
    title: str
    chunk_index: int
    page_number: int
    text: str
    score: float
    semantic_score: float | None
    lexical_score: float
    retrieval_kind: str  # semantic+lexical | lexical

    @property
    def ref(self) -> str:
        return f"{self.document_id}:{self.chunk_index}"


def _embedder_for(config: AppConfig, doc: dict):
    if doc.get("embedding_kind") == "semantic" and doc.get("embedding_model"):
        return OllamaEmbedder(config.embedding_base_url, doc["embedding_model"])
    return HashingEmbedder(int(doc.get("embedding_dim") or 768))


def retrieve(
    config: AppConfig,
    store: DocumentStore,
    query: str,
    document_ids: list[str],
    top_k: int = 6,
) -> tuple[list[RetrievedPassage], list[str]]:
    """Belge başına uygun gömme modeliyle sorguyu vektörleştirir; kosinüs + BM25 birleşik sıralama döndürür."""
    warnings: list[str] = []
    passages: list[RetrievedPassage] = []
    docs = {d: store.get(d) for d in document_ids}
    missing = [d for d, meta in docs.items() if meta is None]
    if missing:
        warnings.append("Bulunamayan belge: " + ", ".join(missing))
    for doc_id, meta in docs.items():
        if not meta or meta["status"] != "ready":
            continue
        chunks: list[StoredChunk] = store.chunks([doc_id])
        if not chunks:
            continue
        texts = [c.text for c in chunks]
        lexical = bm25_scores(query, texts)
        lex_norm = lexical / lexical.max() if lexical.max() > 0 else lexical
        semantic: np.ndarray | None = None
        kind = "lexical"
        try:
            embedder = _embedder_for(config, meta)
            matrix = np.stack([c.embedding for c in chunks if c.embedding is not None]) if all(
                c.embedding is not None for c in chunks) else None
            if matrix is not None:
                qvec = embedder.embed([query])[0]
                if qvec.shape[0] == matrix.shape[1]:
                    semantic = matrix @ qvec
                    kind = "semantic+lexical" if meta["embedding_kind"] == "semantic" else "lexical"
        except ProviderError as exc:
            warnings.append(f"{meta['filename']}: {exc.message} Bu belgede sözcüksel aramaya düşüldü.")
        if semantic is not None and kind == "semantic+lexical":
            combined = 0.7 * np.clip(semantic, 0, 1) + 0.3 * lex_norm
        elif semantic is not None:
            combined = 0.5 * np.clip(semantic, 0, 1) + 0.5 * lex_norm
        else:
            combined = lex_norm
        for i, chunk in enumerate(chunks):
            passages.append(RetrievedPassage(
                document_id=doc_id, filename=meta["filename"], title=meta["title"] or meta["filename"],
                chunk_index=chunk.chunk_index, page_number=chunk.page_number, text=chunk.text,
                score=float(combined[i]),
                semantic_score=float(semantic[i]) if semantic is not None else None,
                lexical_score=float(lexical[i]), retrieval_kind=kind,
            ))
    passages.sort(key=lambda p: -p.score)
    return [p for p in passages if p.score > 0][:top_k], warnings


class DocumentSearchProvider:
    """Belge Araştırmacısı ajanı: yüklenen PDF'lerde arama yapıp sayfa atıflı kaynak üretir."""

    def __init__(self, config: AppConfig, document_ids: list[str], store: DocumentStore | None = None) -> None:
        self.config = config
        self.document_ids = document_ids
        self.store = store or DocumentStore(config.db_path)
        self.requests_sent = 0

    def search(self, query: str, max_results: int, depth: str) -> SearchResponse:
        self.requests_sent += 1
        passages, warnings = retrieve(self.config, self.store, query, self.document_ids, top_k=max_results)
        items = []
        for p in passages:
            text, flags = sanitize_untrusted_text(p.text)
            del flags  # bayraklar araştırma düğümünde yeniden hesaplanır
            items.append(RawSearchItem(
                url=f"doc://{p.document_id}/page/{p.page_number}/chunk/{p.chunk_index}",
                title=f"{p.title} — s. {p.page_number}",
                publisher=p.filename,
                content=text,
                language="en",
                provider="uploaded_document",
                evidence_level=EvidenceLevel.PRIMARY_RECORD,
                retrieval_method="page_text",
                source_type=SourceType.UPLOADED_DOCUMENT,
                is_accessible=bool(text),
                source_category="uploaded_document",
                academic=AcademicMetadata(
                    title=p.title, content_scope="page_text", found_in=["uploaded"],
                    document_id=p.document_id, page_number=p.page_number,
                ),
            ))
        # Belge araması web arama bütçesinden düşülmez (yerel işlem, harici API çağrısı yok)
        return SearchResponse(query=query, items=items, search_calls=0, warnings=warnings, api_requests=0)
