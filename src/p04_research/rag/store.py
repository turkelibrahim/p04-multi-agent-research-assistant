"""Yüklenen belgelerin SQLite deposu: belge kaydı, sayfa bazlı parçalar ve gömme vektörleri."""

from __future__ import annotations

import json
import secrets
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from p04_research.db.schema import get_connection, init_db
from p04_research.rag.pdf_ingest import ExtractedPdf, PageChunk
from p04_research.security.prompt_guard import scan_text


@dataclass(slots=True)
class StoredChunk:
    document_id: str
    chunk_index: int
    page_number: int
    text: str
    embedding: np.ndarray | None
    injection_flags: list[str]


class DocumentStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_db(db_path)

    def find_by_hash(self, sha256: str) -> dict | None:
        with closing(get_connection(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM documents WHERE sha256 = ?", (sha256,)).fetchone()
        return self._row(row) if row else None

    def add_document(
        self,
        filename: str,
        pdf: ExtractedPdf,
        chunks: list[PageChunk],
        vectors: np.ndarray | None,
        embedding_model: str,
        embedding_kind: str,
    ) -> dict:
        document_id = "doc_" + secrets.token_hex(8)
        status = "ready" if chunks else "no_text"
        dim = int(vectors.shape[1]) if vectors is not None and len(vectors) else 0
        with closing(get_connection(self.db_path)) as conn, conn:
            conn.execute(
                """INSERT INTO documents (document_id, filename, title, sha256, size_bytes, page_count, text_pages,
                       empty_pages_json, chunk_count, embedding_model, embedding_kind, embedding_dim, status,
                       warnings_json, uploaded_at, ocr_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    document_id, filename[:255], pdf.title[:300], pdf.sha256, pdf.size_bytes, pdf.page_count,
                    pdf.text_pages, json.dumps(pdf.empty_pages), len(chunks), embedding_model, embedding_kind,
                    dim, status, json.dumps(pdf.warnings, ensure_ascii=False),
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    json.dumps(pdf.ocr or {}, ensure_ascii=False),
                ),
            )
            for i, chunk in enumerate(chunks):
                blob = vectors[i].astype(np.float32).tobytes() if vectors is not None and len(vectors) > i else None
                conn.execute(
                    """INSERT INTO document_chunks (document_id, chunk_index, page_number, text, char_start, embedding,
                           injection_flags_json) VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (document_id, chunk.chunk_index, chunk.page_number, chunk.text, chunk.char_start, blob,
                     json.dumps(scan_text(chunk.text))),
                )
        return self.get(document_id) or {}

    @staticmethod
    def _row(row) -> dict:
        data = dict(row)
        data["empty_pages"] = json.loads(data.pop("empty_pages_json") or "[]")
        data["warnings"] = json.loads(data.pop("warnings_json") or "[]")
        data["ocr"] = json.loads(data.pop("ocr_json", None) or "{}")
        return data

    def get(self, document_id: str) -> dict | None:
        with closing(get_connection(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM documents WHERE document_id = ?", (document_id,)).fetchone()
        return self._row(row) if row else None

    def list_documents(self) -> list[dict]:
        with closing(get_connection(self.db_path)) as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY uploaded_at DESC").fetchall()
        return [self._row(r) for r in rows]

    def delete(self, document_id: str) -> bool:
        with closing(get_connection(self.db_path)) as conn, conn:
            cur = conn.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return cur.rowcount > 0

    def chunks(self, document_ids: list[str], page: int | None = None) -> list[StoredChunk]:
        if not document_ids:
            return []
        marks = ",".join("?" for _ in document_ids)
        sql = f"SELECT * FROM document_chunks WHERE document_id IN ({marks})"
        params: list = list(document_ids)
        if page is not None:
            sql += " AND page_number = ?"
            params.append(page)
        sql += " ORDER BY document_id, chunk_index"
        with closing(get_connection(self.db_path)) as conn:
            rows = conn.execute(sql, params).fetchall()
        return [
            StoredChunk(
                document_id=r["document_id"], chunk_index=r["chunk_index"], page_number=r["page_number"],
                text=r["text"],
                embedding=np.frombuffer(r["embedding"], dtype=np.float32) if r["embedding"] else None,
                injection_flags=json.loads(r["injection_flags_json"] or "[]"),
            )
            for r in rows
        ]
