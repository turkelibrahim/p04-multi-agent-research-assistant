"""Belge yükleme ve belge soru-cevap servis katmanı (FastAPI uç noktaları bunu kullanır)."""

from __future__ import annotations

from p04_research.analysis.grounded_qa import Passage, answer_with_passages
from p04_research.config import AppConfig
from p04_research.rag.embeddings import make_embedder
from p04_research.rag.pdf_ingest import chunk_pages, extract_pdf
from p04_research.rag.retrieval import retrieve
from p04_research.rag.store import DocumentStore


def ingest_pdf(config: AppConfig, store: DocumentStore, filename: str, data: bytes,
               ocr: bool = False) -> tuple[dict, bool]:
    """PDF'i doğrular, sayfa bazlı parçalar, yerel modelle gömer ve kaydeder. (kayıt, yeni_mi) döndürür."""
    from p04_research.rag.pdf_ingest import sha256_of

    existing = store.find_by_hash(sha256_of(data))
    if existing:
        return existing, False
    pdf = extract_pdf(data, max_mb=config.max_upload_mb, max_pages=config.max_pdf_pages, ocr=ocr,
                      ocr_max_pages=config.ocr_max_pages)
    chunks = chunk_pages(pdf.pages)
    vectors = None
    model, kind = "", "lexical"
    if chunks:
        embedder, warning = make_embedder(config.embedding_base_url, config.embedding_model)
        if warning:
            pdf.warnings.append(warning)
        vectors = embedder.embed([c.text for c in chunks])
        model, kind = embedder.model, embedder.kind
    record = store.add_document(filename, pdf, chunks, vectors, model, kind)
    return record, True


def ask_documents(
    config: AppConfig,
    store: DocumentStore,
    question: str,
    document_ids: list[str],
    language: str,
    provider: str | None = None,
    top_k: int = 6,
) -> dict:
    passages, warnings = retrieve(config, store, question, document_ids, top_k=top_k)
    grounded = [
        Passage(
            ref=f"{p.document_id}:{p.chunk_index}",
            text=p.text,
            label=f"{p.title} — s. {p.page_number}" if language == "tr" else f"{p.title} — p. {p.page_number}",
            meta={"document_id": p.document_id, "page_number": p.page_number, "filename": p.filename,
                  "chunk_index": p.chunk_index, "score": round(p.score, 4), "retrieval_kind": p.retrieval_kind,
                  **_ocr_meta(store, p.document_id, p.page_number)},
        )
        for p in passages
    ]
    result = answer_with_passages(
        config, question, grounded, language, provider=provider,
        task_hint="Questions are about the user's uploaded academic documents. Mention page numbers via citations.",
    )
    result["warnings"] = warnings
    result["retrieval"] = [g.meta | {"ref": g.ref, "label": g.label} for g in grounded]
    return result


def _ocr_meta(store: DocumentStore, document_id: str, page_number: int) -> dict:
    """Pasaj OCR ile okunmuş bir sayfadansa bunu ve güven puanını yanıtta işaretler."""
    doc = store.get(document_id) or {}
    pages = (doc.get("ocr") or {}).get("pages") or {}
    conf = pages.get(str(page_number))
    return {"ocr": True, "ocr_confidence": conf} if conf is not None else {}
