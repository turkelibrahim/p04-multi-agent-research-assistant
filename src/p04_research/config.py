"""Uygulama yapılandırması, girdi doğrulama ve gizli bilgi maskeleme."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import dotenv_values

from p04_research.research_options import ResearchOptions

MIN_QUESTION_CHARS = 10
MAX_QUESTION_CHARS = 2000
DEFAULT_EVREN_BASE_URL = "https://evren-llmapi.ssyz.org.tr/v1"
DEFAULT_LOCAL_LLM_BASE_URL = "http://127.0.0.1:11434/v1"

_SECRET_PATTERNS = [
    re.compile(r"sk[-][A-Za-z0-9_-]{12,}"),
    re.compile(r"tvly[-][A-Za-z0-9_-]{8,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{12,}"),
]



def _default_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_int(raw: str | None, default: int) -> int:
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(str(raw).strip())
    except ValueError:
        return default


def _has_api_key(value: str | None) -> bool:
    key = (value or "").strip().lower()
    if key.replace("-", "_") in {"", "sk_", "sk_proj_", "tvly_"}:
        return False
    placeholder = key.replace("-", "_").replace(" ", "_")
    return not any(marker in placeholder for marker in (
        "...", "…", "your_api_key", "buraya", "placeholder", "changeme",
    ))


@dataclass(slots=True)
class AppConfig:
    """Uygulama çalışma ve bütçe sınırları (Bölüm 8)."""

    evren_api_key: str | None = None
    evren_base_url: str = DEFAULT_EVREN_BASE_URL
    llm_provider: str = "evren"
    local_llm_base_url: str = DEFAULT_LOCAL_LLM_BASE_URL
    local_llm_model: str = ""
    local_llm_api_key: str = "ollama"
    llm_model: str = ""  # Boşsa EVREN model listesinden otomatik seçilir
    max_output_tokens: int = 6000
    # Yerel düşünen modellerde (ör. qwen3) iç akıl yürütme çıktı bütçesini tüketip JSON'u keser
    local_llm_thinking: bool = False
    evren_thinking: bool = False  # Düşünen modellerde iç akıl yürütmeyi kapatmak yanıtı belirgin hızlandırır
    fallback_policy: str = "stop"
    research_options: ResearchOptions = field(default_factory=ResearchOptions)
    tavily_api_key: str | None = None
    default_mode: str = "auto"
    default_depth: str = "standard"
    default_language: str = "tr"
    max_cost_usd: float = 0
    preferred_domains: list[str] = field(default_factory=list)
    excluded_domains: list[str] = field(default_factory=list)
    max_model_calls: int = 14
    followup_deadline_sec: int = 150  # Bu süre geçtiyse 2. arama turu atlanır (EVREN yoğunluğunda bekleme süresini sınırlar)
    max_search_calls_fast: int = 1
    max_search_calls_standard: int = 4
    max_initial_queries_standard: int = 3
    max_results_per_query: int = 5
    max_source_chars: int = 3500
    max_llm_input_chars: int = 50_000
    model_timeout_sec: int = 240
    search_timeout_sec: int = 20
    total_run_timeout_sec: int = 900
    max_quality_retries: int = 1
    # Akademik arama (arXiv / Semantic Scholar / Crossref)
    academic_sources: tuple[str, ...] = ("arxiv", "semantic_scholar", "crossref")
    semantic_scholar_api_key: str | None = None
    crossref_mailto: str = ""
    academic_fetch_fulltext: bool = False
    # Paralel araştırma ajanları: arama ve LLM için eşzamanlılık sınırları
    search_concurrency: int = 3
    evren_concurrency: int = 2  # EVREN hesap başına eşzamanlı istek sınırı
    local_llm_concurrency: int = 1  # Tek GPU/CPU'da yerel model istekleri sıralı yürütülür
    # RAG: yerel gömme modeli (Ollama) ve yükleme sınırları
    embedding_model: str = "nomic-embed-text"
    embedding_base_url: str = DEFAULT_LOCAL_LLM_BASE_URL
    max_upload_mb: int = 25
    max_pdf_pages: int = 400
    ocr_max_pages: int = 30  # İsteğe bağlı OCR yalnızca kullanıcı seçerse, en çok bu kadar sayfaya uygulanır
    db_path: Path = field(
        default_factory=lambda: _default_project_root() / "data" / "research_assistant.db"
    )

    def has_llm_key(self) -> bool:
        return _has_api_key(self.evren_api_key)

    def has_local_llm_config(self) -> bool:
        return bool((self.local_llm_base_url or "").strip())

    def has_tavily_key(self) -> bool:
        return _has_api_key(self.tavily_api_key)

    def max_search_calls_for_depth(self, depth: str) -> int:
        if depth == "fast":
            return self.max_search_calls_fast
        return self.max_search_calls_standard

    def known_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self.evren_api_key:
            secrets.append(self.evren_api_key)
        if self.local_llm_api_key:
            secrets.append(self.local_llm_api_key)
        if self.tavily_api_key:
            secrets.append(self.tavily_api_key)
        if self.semantic_scholar_api_key:
            secrets.append(self.semantic_scholar_api_key)
        return tuple(secrets)

    def llm_concurrency(self, provider: str | None = None) -> int:
        """Sağlayıcıya göre eşzamanlı LLM isteği sınırı (EVREN: hesap sınırı, Yerel: donanım)."""
        chosen = provider or self.llm_provider
        return max(1, self.local_llm_concurrency if chosen == "local_llm" else self.evren_concurrency)


def load_config(
    env_path: Path | None = None,
    base_dir: Path | None = None,
) -> AppConfig:
    """Ortam değişkenlerinden ve varsa .env dosyasından ayarları yükler."""
    root = base_dir or _default_project_root()
    resolved_env = env_path or (root / ".env")
    file_values: dict[str, str] = {}
    if resolved_env.exists():
        raw_vals = dotenv_values(resolved_env)
        file_values.update({k: v for k, v in raw_vals.items() if v is not None and v.strip()})

    def get_val(key: str, default: str | None = None) -> str | None:
        env_val = os.environ.get(key)
        if env_val is not None and env_val.strip() != "":
            return env_val.strip()
        f_val = file_values.get(key)
        if f_val is not None and f_val.strip() != "":
            return f_val.strip()
        return default

    raw_db = get_val("P04_DB_PATH", "data/research_assistant.db") or "data/research_assistant.db"
    db_candidate = Path(raw_db)
    if not db_candidate.is_absolute():
        db_candidate = root / db_candidate

    try:
        max_cost = float(get_val("MAX_COST_USD", "0") or "0")
    except ValueError:
        max_cost = 0

    return AppConfig(
        default_mode=get_val("P04_DEFAULT_MODE", "auto") or "auto",
        default_depth=get_val("P04_DEFAULT_DEPTH", "standard") or "standard",
        default_language=get_val("P04_DEFAULT_LANGUAGE", "tr") or "tr",
        max_cost_usd=max_cost,
        preferred_domains=(get_val("P04_PREFERRED_DOMAINS", "") or "").replace(",", " ").split(),
        excluded_domains=(get_val("P04_EXCLUDED_DOMAINS", "") or "").replace(",", " ").split(),
        evren_api_key=get_val("EVREN_API_KEY"),
        evren_base_url=(get_val("EVREN_BASE_URL", DEFAULT_EVREN_BASE_URL) or DEFAULT_EVREN_BASE_URL).rstrip("/"),
        llm_provider="local_llm" if (get_val("LLM_PROVIDER", "evren") or "evren").lower() == "local_llm" else "evren",
        local_llm_base_url=(
            get_val("LOCAL_LLM_BASE_URL", DEFAULT_LOCAL_LLM_BASE_URL) or DEFAULT_LOCAL_LLM_BASE_URL
        ).rstrip("/"),
        local_llm_model=get_val("LOCAL_LLM_MODEL", "") or "",
        local_llm_api_key=get_val("LOCAL_LLM_API_KEY", "ollama") or "ollama",
        llm_model=get_val("EVREN_MODEL", "") or "",
        max_output_tokens=_parse_int(get_val("EVREN_MAX_OUTPUT_TOKENS"), 6000),
        local_llm_thinking=(get_val("LOCAL_LLM_THINKING", "off") or "off").lower() in ("on", "1", "true", "açık", "acik"),
        evren_thinking=(get_val("EVREN_THINKING", "off") or "off").lower() in ("on", "1", "true", "açık", "acik"),
        fallback_policy="continue" if get_val("FALLBACK_POLICY") == "continue" else "stop",
        tavily_api_key=get_val("TAVILY_API_KEY"),
        max_model_calls=_parse_int(get_val("MAX_MODEL_CALLS"), 14),
        followup_deadline_sec=_parse_int(get_val("FOLLOWUP_DEADLINE_SEC"), 150),
        max_search_calls_fast=_parse_int(get_val("MAX_SEARCH_CALLS_FAST"), 1),
        max_search_calls_standard=_parse_int(get_val("MAX_SEARCH_CALLS_STANDARD"), 4),
        max_initial_queries_standard=_parse_int(get_val("MAX_INITIAL_QUERIES_STANDARD"), 3),
        max_results_per_query=_parse_int(get_val("MAX_RESULTS_PER_QUERY"), 5),
        max_source_chars=_parse_int(get_val("MAX_SOURCE_CHARS"), 3500),
        max_llm_input_chars=_parse_int(get_val("MAX_LLM_INPUT_CHARS"), 50_000),
        model_timeout_sec=_parse_int(get_val("MODEL_TIMEOUT_SEC"), 240),
        search_timeout_sec=_parse_int(get_val("SEARCH_TIMEOUT_SEC"), 20),
        total_run_timeout_sec=_parse_int(get_val("TOTAL_RUN_TIMEOUT_SEC"), 900),
        max_quality_retries=_parse_int(get_val("MAX_QUALITY_RETRIES"), 1),
        academic_sources=tuple(
            s for s in (get_val("ACADEMIC_SOURCES", "arxiv,semantic_scholar,crossref") or "").replace(",", " ").split()
            if s in ("arxiv", "semantic_scholar", "crossref")
        ) or ("arxiv", "semantic_scholar", "crossref"),
        semantic_scholar_api_key=get_val("SEMANTIC_SCHOLAR_API_KEY"),
        crossref_mailto=get_val("CROSSREF_MAILTO", "") or "",
        academic_fetch_fulltext=(get_val("ACADEMIC_FETCH_FULLTEXT", "off") or "off").lower() in ("on", "1", "true"),
        search_concurrency=max(1, min(8, _parse_int(get_val("SEARCH_CONCURRENCY"), 3))),
        evren_concurrency=max(1, min(4, _parse_int(get_val("EVREN_CONCURRENCY"), 2))),
        local_llm_concurrency=max(1, min(4, _parse_int(get_val("LOCAL_LLM_CONCURRENCY"), 1))),
        embedding_model=get_val("EMBEDDING_MODEL", "nomic-embed-text") or "nomic-embed-text",
        embedding_base_url=(get_val("EMBEDDING_BASE_URL", None) or get_val("LOCAL_LLM_BASE_URL", DEFAULT_LOCAL_LLM_BASE_URL)
                            or DEFAULT_LOCAL_LLM_BASE_URL).rstrip("/"),
        max_upload_mb=max(1, min(100, _parse_int(get_val("MAX_UPLOAD_MB"), 25))),
        max_pdf_pages=max(1, min(2000, _parse_int(get_val("MAX_PDF_PAGES"), 400))),
        ocr_max_pages=max(1, min(200, _parse_int(get_val("OCR_MAX_PAGES"), 30))),
        db_path=db_candidate,
    )


def validate_question(raw_question: str, language: str = "tr") -> tuple[bool, str, str]:
    """Kullanıcı sorusunu kurallara göre doğrular (boş / <10 / >2000 karakter reddi)."""
    cleaned = " ".join((raw_question or "").strip().split())
    if not cleaned:
        msg = (
            "Lütfen araştırılacak bir soru girin (boş bırakılamaz)."
            if language == "tr"
            else "Please enter a research question (cannot be empty)."
        )
        return False, "", msg
    if len(cleaned) < MIN_QUESTION_CHARS:
        msg = (
            f"Soru en az {MIN_QUESTION_CHARS} karakter olmalıdır (girilen: {len(cleaned)})."
            if language == "tr"
            else f"Question must be at least {MIN_QUESTION_CHARS} characters (got {len(cleaned)})."
        )
        return False, cleaned, msg
    if len(cleaned) > MAX_QUESTION_CHARS:
        msg = (
            f"Soru en fazla {MAX_QUESTION_CHARS} karakter olabilir (girilen: {len(cleaned)})."
            if language == "tr"
            else f"Question must be at most {MAX_QUESTION_CHARS} characters (got {len(cleaned)})."
        )
        return False, cleaned, msg
    return True, cleaned, ""


def redact_secrets(text: str, secrets: Iterable[str] = ()) -> str:
    """Metin içindeki API anahtarlarını ve gizli belirteçleri maskeler."""
    if not text:
        return text
    masked = text
    for secret in secrets:
        s = (secret or "").strip()
        if len(s) >= 4:
            masked = masked.replace(s, "[GIZLI_ANAHTAR]")
    for idx, pattern in enumerate(_SECRET_PATTERNS):
        if idx == 2:
            masked = pattern.sub(r"\1[GIZLI_ANAHTAR]", masked)
        else:
            masked = pattern.sub("[GIZLI_ANAHTAR]", masked)
    return masked
