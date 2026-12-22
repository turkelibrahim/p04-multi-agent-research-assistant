"""SQLite veritabanı şeması (v2), yabancı anahtar zorunluluğu ve güvenli şema göçü."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

CURRENT_SCHEMA_VERSION = 8

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    description TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS app_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    settings_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS research_runs (
    run_id TEXT PRIMARY KEY,
    idempotency_key TEXT NOT NULL UNIQUE,
    question TEXT NOT NULL,
    language TEXT NOT NULL CHECK(language IN ('tr', 'en')),
    depth TEXT NOT NULL CHECK(depth IN ('fast', 'standard')),
    mode TEXT NOT NULL CHECK(mode IN ('demo', 'live')),
    model_name TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL CHECK(status IN ('running', 'completed', 'partial', 'failed')),
    plan_summary TEXT NOT NULL DEFAULT '',
    scope_notes TEXT NOT NULL DEFAULT '',
    research_purpose TEXT NOT NULL DEFAULT '',
    timeframe TEXT NOT NULL DEFAULT '',
    key_concepts_json TEXT NOT NULL DEFAULT '[]',
    model_calls INTEGER NOT NULL DEFAULT 0,
    search_calls INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    token_measurement_type TEXT NOT NULL DEFAULT 'unmeasured',
    estimated_cost_usd REAL,
    research_quality TEXT NOT NULL DEFAULT 'high',
    error_type TEXT,
    error_message TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_started_at ON research_runs(started_at DESC);

CREATE TABLE IF NOT EXISTS sub_questions (
    run_id TEXT NOT NULL,
    sq_id TEXT NOT NULL,
    order_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    scope_note TEXT NOT NULL DEFAULT '',
    search_intent TEXT NOT NULL DEFAULT '',
    required_evidence TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL CHECK(status IN ('answered', 'partially_answered', 'conflicting', 'unanswered')),
    findings_json TEXT NOT NULL DEFAULT '[]',
    remaining_gaps_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (run_id, sq_id),
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS search_rounds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    round_no INTEGER NOT NULL,
    query TEXT NOT NULL,
    result_count INTEGER NOT NULL DEFAULT 0,
    source_ids_json TEXT NOT NULL DEFAULT '[]',
    triggered_by_claim_id TEXT,
    trigger_reason TEXT,
    missing_info TEXT,
    error_message TEXT,
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS sources (
    run_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    url TEXT NOT NULL,
    normalized_url TEXT NOT NULL,
    title TEXT NOT NULL,
    publisher TEXT NOT NULL,
    author TEXT,
    published_date TEXT,
    retrieved_at TEXT NOT NULL,
    language TEXT NOT NULL,
    provider TEXT NOT NULL,
    is_mock INTEGER NOT NULL DEFAULT 0,
    evidence_level TEXT NOT NULL,
    source_type TEXT NOT NULL DEFAULT 'trusted_secondary_analysis',
    retrieval_method TEXT NOT NULL DEFAULT 'search_snippet',
    retrieved_content TEXT NOT NULL DEFAULT '',
    relevance_score REAL NOT NULL DEFAULT 1.0,
    relevance_assessment TEXT NOT NULL DEFAULT '',
    credibility_score REAL NOT NULL DEFAULT 0.7,
    is_accessible INTEGER NOT NULL DEFAULT 1,
    content_fingerprint TEXT NOT NULL DEFAULT '',
    duplicate_of_source_id TEXT,
    PRIMARY KEY (run_id, source_id),
    UNIQUE (run_id, normalized_url),
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (run_id, duplicate_of_source_id) REFERENCES sources(run_id, source_id)
);

CREATE TABLE IF NOT EXISTS evidence_chunks (
    run_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    round_no INTEGER NOT NULL,
    excerpt_text TEXT NOT NULL,
    char_count INTEGER NOT NULL,
    is_truncated INTEGER NOT NULL DEFAULT 0,
    query_used TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (run_id, chunk_id),
    FOREIGN KEY (run_id, source_id) REFERENCES sources(run_id, source_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS claims (
    run_id TEXT NOT NULL,
    claim_id TEXT NOT NULL,
    sq_id TEXT NOT NULL,
    statement TEXT NOT NULL,
    initial_source_id TEXT NOT NULL,
    initial_chunk_id TEXT NOT NULL,
    initial_quote TEXT NOT NULL,
    initial_quote_language TEXT NOT NULL DEFAULT 'tr',
    explanatory_note TEXT,
    round_created INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (run_id, claim_id),
    FOREIGN KEY (run_id, sq_id) REFERENCES sub_questions(run_id, sq_id) ON DELETE CASCADE,
    FOREIGN KEY (run_id, initial_source_id) REFERENCES sources(run_id, source_id),
    FOREIGN KEY (run_id, initial_chunk_id) REFERENCES evidence_chunks(run_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS verifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    claim_id TEXT NOT NULL,
    round_no INTEGER NOT NULL,
    verdict TEXT NOT NULL CHECK(verdict IN ('supported', 'contradicted', 'conflicting', 'insufficient', 'irrelevant')),
    rationale TEXT NOT NULL,
    missing_info TEXT,
    follow_up_query TEXT,
    is_final INTEGER NOT NULL DEFAULT 1,
    causation_warning TEXT,
    guardrail_notes_json TEXT NOT NULL DEFAULT '[]',
    claim_nature TEXT NOT NULL DEFAULT 'direct_quote_measurement',
    numeric_context TEXT NOT NULL DEFAULT '',
    independent_support_count INTEGER NOT NULL DEFAULT 1,
    single_source_warning TEXT,
    UNIQUE (run_id, claim_id, round_no),
    FOREIGN KEY (run_id, claim_id) REFERENCES claims(run_id, claim_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS verification_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    verification_id INTEGER NOT NULL,
    run_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    quote TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('supporting', 'contradicting', 'conflicting', 'context')),
    quote_language TEXT NOT NULL DEFAULT 'tr',
    explanatory_note TEXT,
    FOREIGN KEY (verification_id) REFERENCES verifications(id) ON DELETE CASCADE,
    FOREIGN KEY (run_id, source_id) REFERENCES sources(run_id, source_id),
    FOREIGN KEY (run_id, chunk_id) REFERENCES evidence_chunks(run_id, chunk_id)
);

CREATE TABLE IF NOT EXISTS reports (
    run_id TEXT PRIMARY KEY,
    language TEXT NOT NULL CHECK(language IN ('tr', 'en')),
    title TEXT NOT NULL,
    short_answer TEXT NOT NULL,
    report_markdown TEXT NOT NULL,
    report_json TEXT NOT NULL,
    used_source_ids_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS run_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    seq INTEGER NOT NULL,
    node_name TEXT NOT NULL,
    round_no INTEGER NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    message TEXT NOT NULL,
    payload_summary TEXT NOT NULL DEFAULT '',
    UNIQUE (run_id, seq),
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE
);
"""


V7_DDL = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    sha256 TEXT NOT NULL UNIQUE,
    size_bytes INTEGER NOT NULL,
    page_count INTEGER NOT NULL DEFAULT 0,
    text_pages INTEGER NOT NULL DEFAULT 0,
    empty_pages_json TEXT NOT NULL DEFAULT '[]',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    embedding_model TEXT NOT NULL DEFAULT '',
    embedding_kind TEXT NOT NULL DEFAULT 'lexical',
    embedding_dim INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'ready',
    warnings_json TEXT NOT NULL DEFAULT '[]',
    uploaded_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS document_chunks (
    document_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER NOT NULL,
    text TEXT NOT NULL,
    char_start INTEGER NOT NULL DEFAULT 0,
    embedding BLOB,
    injection_flags_json TEXT NOT NULL DEFAULT '[]',
    PRIMARY KEY (document_id, chunk_index),
    FOREIGN KEY (document_id) REFERENCES documents(document_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    meta_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_chat_run ON chat_messages(run_id, id);

CREATE TABLE IF NOT EXISTS paper_comparisons (
    run_id TEXT PRIMARY KEY,
    comparison_json TEXT NOT NULL,
    engine TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS eval_results (
    eval_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    mode TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL DEFAULT '',
    is_simulated INTEGER NOT NULL DEFAULT 0,
    summary_json TEXT NOT NULL,
    records_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS human_labels (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    claim_id TEXT NOT NULL,
    label TEXT NOT NULL CHECK(label IN ('correct', 'incorrect', 'unsure')),
    note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE (run_id, claim_id),
    FOREIGN KEY (run_id) REFERENCES research_runs(run_id) ON DELETE CASCADE
);
"""


def backup_before_migration(db_path: Path, target_version: int) -> Path | None:
    """Şema yükseltmesinden önce mevcut veritabanının zaman damgalı yedeğini alır (veri silinmez)."""
    if not db_path.exists() or db_path.stat().st_size == 0:
        return None
    with closing(sqlite3.connect(str(db_path))) as conn:
        try:
            row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
        except sqlite3.Error:
            return None
    current = row[0] if row and row[0] is not None else 0
    if current >= target_version:
        return None
    backup_dir = db_path.parent / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    target = backup_dir / f"{db_path.stem}.v{current}.{stamp}.db"
    with closing(sqlite3.connect(str(db_path))) as src, closing(sqlite3.connect(str(target))) as dst:
        src.backup(dst)
    return target


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, definition: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition};")


def _migrate_v1_to_v2(conn: sqlite3.Connection) -> None:
    """Mevcut v1 veritabanını veri kaybetmeden v2 şemasına yükseltir."""
    _ensure_column(conn, "research_runs", "research_purpose", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "research_runs", "timeframe", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "research_runs", "key_concepts_json", "TEXT NOT NULL DEFAULT '[]'")
    _ensure_column(conn, "research_runs", "token_measurement_type", "TEXT NOT NULL DEFAULT 'unmeasured'")
    _ensure_column(conn, "research_runs", "estimated_cost_usd", "REAL")
    _ensure_column(conn, "research_runs", "research_quality", "TEXT NOT NULL DEFAULT 'high'")

    _ensure_column(conn, "sub_questions", "search_intent", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "sub_questions", "required_evidence", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "sub_questions", "findings_json", "TEXT NOT NULL DEFAULT '[]'")
    _ensure_column(conn, "sub_questions", "remaining_gaps_json", "TEXT NOT NULL DEFAULT '[]'")

    _ensure_column(conn, "sources", "author", "TEXT")
    _ensure_column(conn, "sources", "source_type", "TEXT NOT NULL DEFAULT 'trusted_secondary_analysis'")
    _ensure_column(conn, "sources", "retrieval_method", "TEXT NOT NULL DEFAULT 'search_snippet'")
    _ensure_column(conn, "sources", "retrieved_content", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "sources", "relevance_score", "REAL NOT NULL DEFAULT 1.0")
    _ensure_column(conn, "sources", "relevance_assessment", "TEXT NOT NULL DEFAULT ''")
    _ensure_column(conn, "sources", "credibility_score", "REAL NOT NULL DEFAULT 0.7")
    _ensure_column(conn, "sources", "is_accessible", "INTEGER NOT NULL DEFAULT 1")

    # verifications CHECK kısıtını 'irrelevant' destekleyecek şekilde güvenli yeniden kur
    tbl_sql_row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='verifications'"
    ).fetchone()
    tbl_sql = tbl_sql_row["sql"] if tbl_sql_row else ""
    if "irrelevant" not in tbl_sql:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.executescript(
            """
            CREATE TABLE verifications_v2 (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                claim_id TEXT NOT NULL,
                round_no INTEGER NOT NULL,
                verdict TEXT NOT NULL CHECK(verdict IN ('supported', 'contradicted', 'conflicting', 'insufficient', 'irrelevant')),
                rationale TEXT NOT NULL,
                missing_info TEXT,
                follow_up_query TEXT,
                is_final INTEGER NOT NULL DEFAULT 1,
                causation_warning TEXT,
                guardrail_notes_json TEXT NOT NULL DEFAULT '[]',
                claim_nature TEXT NOT NULL DEFAULT 'direct_quote_measurement',
                numeric_context TEXT NOT NULL DEFAULT '',
                independent_support_count INTEGER NOT NULL DEFAULT 1,
                single_source_warning TEXT,
                UNIQUE (run_id, claim_id, round_no),
                FOREIGN KEY (run_id, claim_id) REFERENCES claims(run_id, claim_id) ON DELETE CASCADE
            );
            INSERT INTO verifications_v2 (
                id, run_id, claim_id, round_no, verdict, rationale,
                missing_info, follow_up_query, is_final, causation_warning, guardrail_notes_json
            )
            SELECT
                id, run_id, claim_id, round_no, verdict, rationale,
                missing_info, follow_up_query, is_final, causation_warning, guardrail_notes_json
            FROM verifications;
            DROP TABLE verifications;
            ALTER TABLE verifications_v2 RENAME TO verifications;
            """
        )
        conn.execute("PRAGMA foreign_keys = ON;")


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Her bağlantıda yabancı anahtarları etkinleştirerek SQLite bağlantısı açar."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


def init_db(db_path: Path) -> None:
    """Veritabanı tablolarını oluşturur ve şemayı günceller."""
    backup_before_migration(db_path, CURRENT_SCHEMA_VERSION)
    with closing(get_connection(db_path)) as conn:
        with conn:
            conn.executescript(SCHEMA_DDL)
            conn.executescript(V7_DDL)
            _migrate_v1_to_v2(conn)
            conn.execute("BEGIN IMMEDIATE")
            _ensure_column(conn, "sources", "exclusion_reason", "TEXT")
            _ensure_column(conn, "research_runs", "parent_run_id", "TEXT REFERENCES research_runs(run_id) ON DELETE SET NULL")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_runs_parent ON research_runs(parent_run_id)")
            _ensure_column(conn, "research_runs", "quality_score", "INTEGER")
            _ensure_column(conn, "research_runs", "llm_engine", "TEXT")
            _ensure_column(conn, "research_runs", "fallback_reason", "TEXT")
            # v7: akademik / hibrit mod, plan onayı, kaynak kategorisi, akademik üst veri
            _ensure_column(conn, "research_runs", "research_mode", "TEXT NOT NULL DEFAULT 'web'")
            _ensure_column(conn, "research_runs", "plan_origin", "TEXT NOT NULL DEFAULT 'auto'")
            _ensure_column(conn, "research_runs", "llm_provider", "TEXT")
            _ensure_column(conn, "sources", "source_category", "TEXT NOT NULL DEFAULT 'web'")
            _ensure_column(conn, "sources", "academic_json", "TEXT")
            _ensure_column(conn, "sources", "injection_flags_json", "TEXT NOT NULL DEFAULT '[]'")
            _ensure_column(conn, "sources", "found_by_agent", "TEXT NOT NULL DEFAULT ''")
            _ensure_column(conn, "sub_questions", "assigned_agents_json", "TEXT NOT NULL DEFAULT '[]'")
            # v8: isteğe bağlı OCR bilgisi (motor, sayfa güvenleri)
            _ensure_column(conn, "documents", "ocr_json", "TEXT NOT NULL DEFAULT '{}'")
            conn.execute("""
                UPDATE research_runs SET llm_engine = CASE
                    WHEN mode = 'demo' THEN 'demo'
                    WHEN token_measurement_type IN ('estimated', 'mixed') THEN 'local_fallback'
                    WHEN token_measurement_type = 'provider' THEN 'legacy_provider'
                    ELSE NULL END
                WHERE llm_engine IS NULL AND (
                    mode = 'demo' OR token_measurement_type IN ('estimated', 'mixed', 'provider')
                )
            """)
            def _recorded(version: int) -> bool:
                return conn.execute(
                    "SELECT 1 FROM schema_migrations WHERE version = ?", (version,)
                ).fetchone() is not None

            if not _recorded(6):
                conn.execute("""
                    UPDATE research_runs SET quality_score = (
                        SELECT CASE WHEN json_valid(report_json) THEN
                            CASE WHEN json_type(report_json, '$.quality_score') = 'integer'
                                AND json_extract(report_json, '$.quality_score') BETWEEN 0 AND 100
                            THEN json_extract(report_json, '$.quality_score') END
                        END FROM reports WHERE reports.run_id = research_runs.run_id
                    ) WHERE quality_score IS NULL
                """)
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (6, datetime.now(UTC).isoformat(), "P04 v6 şeması: araştırma kalite puanı"),
                )
            if not _recorded(7):
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (
                        7,
                        datetime.now(UTC).isoformat(),
                        "P04 v7 şeması: akademik mod, RAG belgeleri, sohbet, karşılaştırma, değerlendirme",
                    ),
                )
            if not _recorded(8):
                conn.execute(
                    "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                    (8, datetime.now(UTC).isoformat(), "P04 v8 şeması: belge OCR bilgisi"),
                )


def verify_migration_on_copy(db_path: Path) -> bool:
    """Mevcut veritabanının geçici kopyası üzerinde şema ve bütünlük denetimi yapar (Bölüm 7)."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        copy_path = Path(tmp_dir) / "migration_test_copy.db"
        if db_path.exists():
            shutil.copy2(db_path, copy_path)
        init_db(copy_path)
        with closing(get_connection(copy_path)) as conn:
            fk_row = conn.execute("PRAGMA foreign_keys;").fetchone()
            integrity = conn.execute("PRAGMA integrity_check;").fetchone()
            version_row = conn.execute(
                "SELECT MAX(version) AS v FROM schema_migrations"
            ).fetchone()
            return (
                fk_row is not None
                and fk_row[0] == 1
                and integrity is not None
                and integrity[0] == "ok"
                and version_row is not None
                and version_row["v"] == CURRENT_SCHEMA_VERSION
            )
