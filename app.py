"""Çok Ajanlı Araştırma Asistanı — FastAPI Web Sunucusu ve REST / SSE API."""

from __future__ import annotations

import html
import io
import json
import os
import queue
import re
import sys
import threading
import time
import uuid
import webbrowser
import zipfile
from collections import deque
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlsplit

_ROOT_DIR = Path(__file__).resolve().parent
_SRC_DIR = _ROOT_DIR / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field, ValidationError, model_validator  # noqa: E402

from p04_research.app_settings import WorkspaceSettings, write_keys  # noqa: E402
from p04_research.config import AppConfig, load_config, redact_secrets, validate_question  # noqa: E402
from p04_research.db.repository import ResearchRepository  # noqa: E402
from p04_research.export.academic_pdf import render_academic_pdf_bytes  # noqa: E402
from p04_research.export.markdown_export import (  # noqa: E402
    clean_publisher_name,
    clean_report_title,
    format_source_display_name,
    is_external_web_url,
    is_statement_duplicate_of_quote,
    render_report_markdown,
)
from p04_research.models import RunBundle, RunEvent, RunStatus, SourceRecord  # noqa: E402
from p04_research.providers.base import ProviderError  # noqa: E402
from p04_research.providers.evren_llm import EvrenLLMProvider  # noqa: E402
from p04_research.providers.local_llm import LocalLLMProvider  # noqa: E402
from p04_research.providers.mock_demo import DEMO_PRESET_KEYS, DEMO_PRESETS  # noqa: E402
from p04_research.providers.tavily_search import TavilySearchProvider  # noqa: E402
from p04_research.research_options import ResearchOptions  # noqa: E402
from p04_research.workflow.graph import estimate_cost_usd, execute_research_run, new_run_id  # noqa: E402
from p04_research.workflow.i18n import (  # noqa: E402
    run_status_label,
    source_type_label,
    sq_status_label,
    t,
    verdict_label,
)
from p04_research.workflow.plan_preview import ApprovedPlan, preview_plan  # noqa: E402

_WEB_DIR = _ROOT_DIR / "web"
_CITE_TAG_RE = re.compile(r"\[(S\d+)\]")
_PRESET_PREFIX_RE = re.compile(r"^\d+\s*·\s*[^:]+:\s*")

_NODE_DISPLAY: dict[str, dict[str, str]] = {
    "tr": {
        "planner": "Planlayıcı",
        "researcher": "Web Araştırmacısı",
        "analyst": "Analist",
        "verifier": "Kanıt Denetçisi",
        "router": "Takip Yönlendiricisi",
        "reporter": "Raportör",
        "quality_gate": "Kalite Denetimi",
    },
    "en": {
        "planner": "Planner",
        "researcher": "Web Researcher",
        "analyst": "Analyst",
        "verifier": "Evidence Verifier",
        "router": "Follow-up Router",
        "reporter": "Reporter",
        "quality_gate": "Quality Gate",
    },
}


class ResearchStopped(Exception):
    """İstemci yürüyen araştırmayı durdurdu."""


class TermsAcceptance(BaseModel):
    version: int
    confirmed: bool


class HealthResponse(BaseModel):
    ok: bool


class LocalInferenceTestRequest(BaseModel):
    prompt: str = Field(
        default="Briefly explain in two sentences how verbatim quote verification reduces LLM hallucination.",
        min_length=3,
        max_length=1000,
    )


class ResearchRequest(BaseModel):
    question: str = ""
    mode: Literal["demo", "live"] = "demo"
    depth: Literal["fast", "standard"] = "standard"
    language: Literal["tr", "en"] = "tr"
    llm_provider: Literal["evren", "local_llm"] | None = None
    idempotency_key: str | None = None
    preset_key: str | None = None
    parent_run_id: str | None = None
    require_model: bool = False
    options: ResearchOptions = ResearchOptions()
    approved_plan: ApprovedPlan | None = None

    @model_validator(mode="after")
    def validate_preset(self) -> Self:
        if self.preset_key is not None and (self.mode != "demo" or self.preset_key not in DEMO_PRESET_KEYS):
            raise ValueError("Geçersiz demo örneği.")
        return self


class PlanPreviewRequest(BaseModel):
    question: str
    mode: Literal["demo", "live"] = "demo"
    depth: Literal["fast", "standard"] = "standard"
    language: Literal["tr", "en"] = "tr"
    llm_provider: Literal["evren", "local_llm"] | None = None
    preset_key: str | None = None
    options: ResearchOptions = ResearchOptions()

class DocumentQuestion(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] = Field(min_length=1, max_length=20)
    language: Literal["tr", "en"] = "tr"
    llm_provider: Literal["evren", "local_llm"] | None = None

class ComparisonRequest(BaseModel):
    llm_provider: Literal["evren", "local_llm"] | None = None
    use_llm: bool = True
    source_ids: list[str] = Field(default_factory=list, max_length=30)

class ChatRequest(BaseModel):
    message: str = Field(min_length=2, max_length=1500)
    llm_provider: Literal["evren", "local_llm"] | None = None
    allow_research: bool = True

class HumanLabel(BaseModel):
    claim_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,40}$")
    label: Literal["correct", "incorrect", "unsure"]
    note: str = Field(default="", max_length=500)

class EvalRequest(BaseModel):
    mode: Literal["offline", "live"] = "offline"
    llm_provider: Literal["evren", "local_llm"] | None = None
    case_ids: list[str] = Field(default_factory=list, max_length=25)
    # K11: eski 10 soruluk set; K12: 23 vakalık dengeli referans set (yalnızca canlı)
    dataset: Literal["k11", "k12"] = "k11"
    # Yalnızca bu değerlendirme için yerel model; varsayılan model (LOCAL_LLM_MODEL) değiştirilmez
    local_model: str | None = Field(default=None, max_length=80, pattern=r"^[\w.:/@-]+$")


def _clean_preset_label(raw: str) -> str:
    return _PRESET_PREFIX_RE.sub("", raw).strip()


def _source_short_label(src: SourceRecord) -> str:
    pub = clean_publisher_name(src.publisher, title=src.title, url=src.url)
    if pub:
        return pub
    title, _ = format_source_display_name(src.title, src.publisher, src.url)
    return title[:32]


def _linkify_citations_html(text: str, src_map: dict[str, SourceRecord]) -> str:
    """[S#] atıflarını ham URL göstermeden güvenli tıklanabilir kaynak adına dönüştürür."""
    escaped = html.escape(text or "")

    def _repl(match: re.Match) -> str:
        sid = match.group(1)
        src = src_map.get(sid)
        if src is None:
            return match.group(0)
        label = html.escape(_source_short_label(src))
        if is_external_web_url(src.url, is_mock=src.is_mock):
            safe_url = html.escape(src.url.strip(), quote=True)
            return (
                f'<a class="inline-cite" href="{safe_url}" target="_blank" '
                f'rel="noopener noreferrer">{label}</a>'
            )
        return f'<span class="inline-cite-static">{label}</span>'

    return _CITE_TAG_RE.sub(_repl, escaped)


def _source_display_payload(
    source_id: str,
    title: str,
    publisher: str,
    url: str,
    is_mock: bool,
) -> dict[str, Any]:
    clean_t, clean_pub = format_source_display_name(title, publisher, url)
    if clean_pub and clean_pub.lower() not in clean_t.lower():
        display_label = f"{clean_t} — {clean_pub}"
    else:
        display_label = clean_t
    has_ext = is_external_web_url(url, is_mock=is_mock)
    return {
        "source_id": source_id,
        "clean_title": clean_t,
        "clean_publisher": clean_pub,
        "display_label": display_label,
        "short_label": clean_pub or clean_t[:28],
        "url": url.strip() if has_ext else None,
        "has_external_url": has_ext,
        "is_mock": is_mock,
    }


def _serialize_bundle(
    bundle: RunBundle,
    *,
    persisted: bool = True,
    persist_error: str | None = None,
) -> dict[str, Any]:
    m = bundle.metadata
    lang = m.language.value
    rep = bundle.report
    src_map = {s.source_id: s for s in bundle.sources}
    chunks_by_src: dict[str, list[dict[str, Any]]] = {}
    for ch in bundle.chunks:
        chunks_by_src.setdefault(ch.source_id, []).append(
            {
                "chunk_id": ch.chunk_id,
                "round_no": ch.round_no,
                "excerpt_text": ch.excerpt_text,
            }
        )

    sources_out: list[dict[str, Any]] = []
    for s in bundle.sources:
        disp = _source_display_payload(s.source_id, s.title, s.publisher, s.url, s.is_mock)
        sources_out.append(
            {
                **disp,
                "published_date": s.published_date,
                "publisher": s.publisher,
                "domain": urlsplit(s.url).hostname if not s.is_mock else None,
                "retrieved_at": s.retrieved_at,
                "retrieval_method": s.retrieval_method,
                "relevance_assessment": s.relevance_assessment,
                "stored_text": s.retrieved_content,
                "queries": list(dict.fromkeys(
                    sr.query for sr in bundle.search_rounds if s.source_id in sr.source_ids
                )),
                "linked_claim_ids": list(dict.fromkeys(
                    v.claim_id for v in bundle.verifications if v.is_final
                    and any(e.source_id == s.source_id and e.role.value != "context" for e in v.evidence_items)
                )),
                "published_date_label": s.published_date or t("unknown", lang),
                "source_type_label": source_type_label(s.source_type, lang),
                "source_type": s.source_type.value,
                "exclusion_reason": s.exclusion_reason,
                "relevance_score": round(s.relevance_score, 2),
                "credibility_score": round(s.credibility_score, 2),
                "is_accessible": s.is_accessible,
                "duplicate_of_source_id": s.duplicate_of_source_id,
                "excerpts": chunks_by_src.get(s.source_id, []),
                "source_category": s.source_category.value,
                "academic": s.academic.model_dump(mode="json") if s.academic else None,
                "injection_flags": s.injection_flags,
                "found_by_agent": s.found_by_agent,
                "doi_url": f"https://doi.org/{s.academic.doi}" if s.academic and s.academic.doi else None,
            }
        )

    report_out: dict[str, Any] | None = None
    if rep is not None:
        findings_out: list[dict[str, Any]] = []
        for item in rep.supported_findings:
            primary_q = item.quotes[0] if item.quotes else None
            src_obj = src_map.get(primary_q.source_id) if primary_q else None
            is_dup = (
                primary_q is not None
                and not primary_q.explanatory_note
                and primary_q.quote_language == lang
                and is_statement_duplicate_of_quote(item.statement, primary_q.quote)
            )
            src_disp = (
                _source_display_payload(
                    src_obj.source_id, src_obj.title, src_obj.publisher, src_obj.url, src_obj.is_mock
                )
                if src_obj is not None
                else None
            )
            findings_out.append(
                {
                    "claim_id": item.claim_id,
                    "sq_id": item.sq_id,
                    "statement": item.statement,
                    "statement_html": _linkify_citations_html(item.statement, src_map),
                    "primary_quote": primary_q.quote if primary_q else None,
                    "language_note": item.language_note,
                    "independent_support_count": item.independent_support_count,
                    "quotes": [quote.model_dump(mode="json") for quote in item.quotes],
                    "explanatory_note": primary_q.explanatory_note if primary_q else None,
                    "is_duplicate_of_quote": is_dup,
                    "citation_ids": list(item.citation_ids),
                    "causation_warning": item.causation_warning,
                    "source": src_disp,
                }
            )

        conflicts_out: list[dict[str, Any]] = []
        for conf in rep.conflicts:
            sa = src_map.get(conf.side_a.source_id)
            sb = src_map.get(conf.side_b.source_id)
            conflicts_out.append(
                {
                    "claim_id": conf.claim_id,
                    "statement": conf.statement,
                    "explanation": conf.explanation,
                    "side_a": {
                        "source_id": conf.side_a.source_id,
                        "quote": conf.side_a.quote,
                        "source": _source_display_payload(
                            sa.source_id, sa.title, sa.publisher, sa.url, sa.is_mock
                        )
                        if sa
                        else None,
                    },
                    "side_b": {
                        "source_id": conf.side_b.source_id,
                        "quote": conf.side_b.quote,
                        "source": _source_display_payload(
                            sb.source_id, sb.title, sb.publisher, sb.url, sb.is_mock
                        )
                        if sb
                        else None,
                    },
                }
            )

        limitations_out = [
            {
                "claim_id": lim.claim_id,
                "statement": lim.statement,
                "verdict": lim.verdict.value,
                "verdict_label": verdict_label(lim.verdict, lang),
                "rationale": lim.rationale,
                "missing_info": lim.missing_info,
            }
            for lim in rep.limitations
        ]

        sub_questions_out = [
            {
                "sq_id": sq.sq_id,
                "text": sq.text,
                "status": sq.status.value,
                "status_label": sq_status_label(sq.status, lang),
            }
            for sq in rep.sub_questions
        ]

        bib_out: list[dict[str, Any]] = []
        for b in rep.bibliography:
            disp = _source_display_payload(b.source_id, b.title, b.publisher, b.url, b.is_mock)
            bib_out.append(
                {
                    **disp,
                    "published_date": b.published_date,
                    "publisher": b.publisher,
                    "author": b.author,
                    "duplicate_of_source_id": b.duplicate_of_source_id,
                }
            )

        report_out = {
            "title": rep.title,
            "research_quality": rep.research_quality,
            "quality_score": rep.quality_score,
            "quality_breakdown": rep.quality_breakdown,
            "quality_notes": rep.quality_notes,
            "display_title": clean_report_title(rep.title),
            "short_answer": rep.short_answer,
            **rep.model_dump(mode="json", include={"key_facts", "timeline", "follow_up_questions", "related_topics"}),
            "short_answer_html": _linkify_citations_html(rep.short_answer, src_map),
            "findings": findings_out,
            "conflicts": conflicts_out,
            "limitations": limitations_out,
            "sub_questions": sub_questions_out,
            "bibliography": bib_out,
            "error_notice": rep.error_notice,
            **rep.model_dump(mode="json", include={
                "claim_statuses", "support_groups", "conflict_analysis", "research_gaps", "future_questions",
                "gap_evidence_note", "agent_summary",
            }),
        }

    # İddia denetim zinciri
    provenance_out: list[dict[str, Any]] = []
    sq_map = {sq.sq_id: sq.text for sq in bundle.sub_questions}
    for claim in bundle.claims:
        all_vers = sorted(
            [v for v in bundle.verifications if v.claim_id == claim.claim_id],
            key=lambda v: v.round_no,
        )
        r1 = next((v for v in all_vers if v.round_no == 1), None)
        fv = next((v for v in all_vers if v.is_final), all_vers[-1] if all_vers else None)
        fu = next(
            (sr for sr in bundle.search_rounds if sr.round_no > 1 and sr.triggered_by_claim_id == claim.claim_id),
            None,
        )
        provenance_out.append(
            {
                "claim_id": claim.claim_id,
                "statement": claim.statement,
                "sub_question": sq_map.get(claim.sq_id, ""),
                "sq_id": claim.sq_id,
                "initial_source_id": claim.initial_source_id,
                "initial_quote": claim.initial_quote,
                "round1_verdict_label": verdict_label(r1.verdict, lang) if r1 else None,
                "round1_rationale": r1.rationale if r1 else None,
                "followup_query": fu.query if fu else r1.follow_up_query if r1 else None,
                "final_round": fv.round_no if fv else None,
                "final_verdict": fv.verdict.value if fv else None,
                "final_verdict_label": verdict_label(fv.verdict, lang) if fv else None,
                "final_rationale": fv.rationale if fv else None,
                "independent_support_count": fv.independent_support_count if fv else None,
                "guardrail_notes": fv.guardrail_notes if fv else [],
                "round1_guardrail_notes": r1.guardrail_notes if r1 else [],
                "evidence_items": [
                    {"source_id": ev.source_id, "quote": ev.quote, "role": ev.role.value}
                    for ev in (fv.evidence_items if fv else [])
                ],
            }
        )

    node_labels = _NODE_DISPLAY["en" if lang == "en" else "tr"]
    events_out = [
        {
            "seq": ev.seq,
            "node_name": ev.node_name,
            "node_label": node_labels.get(ev.node_name, ev.node_name),
            "round_no": ev.round_no,
            "status": ev.status,
            "message": ev.message,
            "duration_ms": ev.duration_ms,
            "summary": ev.payload_summary,
        }
        for ev in bundle.events
        if ev.status in ("finish", "decision", "error")
    ]

    rounds_out = [
        {
            "round_no": sr.round_no,
            "query": sr.query,
            "result_count": sr.result_count,
            "accepted_count": len({sid for sid in sr.source_ids if sid in src_map and not src_map[sid].exclusion_reason
                                   and src_map[sid].is_accessible and not src_map[sid].duplicate_of_source_id}),
            "error_message": sr.error_message,
            "triggered_by_claim_id": sr.triggered_by_claim_id,
            "trigger_reason": sr.trigger_reason,
        }
        for sr in bundle.search_rounds
    ]

    return {
        "persisted": persisted,
        "persist_error": persist_error,
        "metadata": {
            "run_id": m.run_id,
            "parent_run_id": m.parent_run_id,
            "model_name": m.model_name,
            "error_type": m.error_type,
            "error_message": m.error_message,
            "round_count": max((item.round_no for item in bundle.search_rounds), default=0),
            "question": m.question,
            "display_title": clean_report_title(rep.title if rep else m.question),
            "language": lang,
            "depth": m.depth.value,
            "mode": m.mode.value,
            "started_at": m.started_at,
            "duration_ms": m.duration_ms,
            "status": m.status.value,
            "status_label": run_status_label(m.status, lang),
            "model_calls": m.model_calls,
            "search_calls": m.search_calls,
            "total_tokens": m.total_tokens,
            "token_measurement_type": m.token_measurement_type,
            "estimated_cost_usd": m.estimated_cost_usd,
            "source_count": len(bundle.sources),
            "supported_finding_count": len(rep.supported_findings) if rep else 0,
            "quality_score": rep.quality_score if rep else None,
            "research_quality": m.research_quality,
            "quality_breakdown": rep.quality_breakdown if rep else {},
            "llm_engine": m.llm_engine,
            "fallback_reason": m.fallback_reason,
            "used_local_fallback": m.llm_engine == "local_fallback",
            "research_mode": m.research_mode.value,
            "plan_origin": m.plan_origin,
            "llm_provider": m.llm_provider,
            "result_kind": "demo" if m.mode.value == "demo" else (
                "local_fallback" if m.llm_engine == "local_fallback" else "real"),
        },
        "report": report_out,
        "sources": sources_out,
        "provenance": provenance_out,
        "events": events_out,
        "search_rounds": rounds_out,
    }


def _get_runtime(base_dir: Path) -> tuple[AppConfig, ResearchRepository]:
    config = load_config(base_dir=base_dir)
    repo = ResearchRepository(config.db_path, known_secrets=config.known_secrets())
    repo.ensure_initialized()
    return config, repo


def create_app(base_dir: Path | None = None) -> FastAPI:
    root = base_dir or _ROOT_DIR
    base_config, repo = _get_runtime(root)
    defaults = {name: getattr(base_config, name) for name in WorkspaceSettings.model_fields if hasattr(base_config, name)}
    stored = {k: v for k, v in repo.load_settings().items() if k in WorkspaceSettings.model_fields}
    settings = WorkspaceSettings.model_validate({**defaults, **stored})
    config = settings.apply(base_config)
    settings_lock = threading.Lock()
    jobs: dict[str, dict[str, Any]] = {}
    jobs_lock = threading.Lock()
    api = FastAPI(title="Araştırma Asistanı", docs_url=None, redoc_url=None)

    if _WEB_DIR.exists():
        api.mount("/static", StaticFiles(directory=str(_WEB_DIR)), name="static")

    @api.get("/favicon.ico", include_in_schema=False)
    def serve_favicon() -> FileResponse:
        return FileResponse(_WEB_DIR / "favicon.ico", media_type="image/x-icon")

    @api.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(_WEB_DIR / "index.html")

    health: dict[str, tuple[float, dict]] = {}
    health_locks = {service: threading.Lock() for service in ("llm", "local_llm", "search")}

    def cached_health(service: str) -> dict:
        item = health.get(service)
        return item[1] if item and time.monotonic() < item[0] else {"status": "unchecked"}

    def check_health(service: str, refresh: bool = False) -> dict:
        with health_locks[service]:
            cached = cached_health(service)
            if cached["status"] != "unchecked" and not refresh:
                return cached
            try:
                if service == "llm":
                    provider = EvrenLLMProvider(config)
                    result, _ = provider._parse_structured(
                        "Reply with ok=true.", "Connection check", HealthResponse, remaining_budget=1,
                    )
                    if not result.ok:
                        raise ProviderError("unexpected_response", "EVREN sağlık yanıtı doğrulanamadı.", False)
                    outcome = {"status": "ok", "model": provider.model_name()}
                elif service == "local_llm":
                    local_provider = LocalLLMProvider(config)
                    model = local_provider.model_name()
                    result, _ = local_provider._parse_structured(
                        "Reply with ok=true.", "Connection check", HealthResponse, remaining_budget=1,
                    )
                    if not result.ok:
                        raise ProviderError("unexpected_response", "Yerel LLM sağlık yanıtı doğrulanamadı.", False)
                    outcome = {"status": "ok", "model": model, "endpoint": config.local_llm_base_url}
                else:
                    TavilySearchProvider(config).search("Ankara", max_results=1, depth="fast")
                    outcome = {"status": "ok"}
            except ProviderError as exc:
                outcome = {
                    "status": "error", "error_type": exc.error_type,
                    "message": redact_secrets(exc.message, config.known_secrets()),
                }
            except Exception:
                outcome = {"status": "error", "error_type": "unexpected_response"}
            health[service] = (time.monotonic() + 600, outcome)
            return outcome

    @api.get("/api/health/llm")
    def llm_health(refresh: bool = False) -> dict:
        return check_health("llm", refresh)

    @api.get("/api/health/local-llm")
    def local_llm_health(refresh: bool = False) -> dict:
        return check_health("local_llm", refresh)

    @api.get("/api/health/search")
    def search_health(refresh: bool = False) -> dict:
        return check_health("search", refresh)

    @api.get("/api/llm/terms")
    def llm_terms(response: Response) -> dict[str, Any]:
        """EVREN kullanım şartlarının metnini gösterir; kabul işlemi yapmaz."""
        response.headers["Cache-Control"] = "no-store"
        try:
            return EvrenLLMProvider(config).terms_text()
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=redact_secrets(exc.message, config.known_secrets())) from None

    @api.post("/api/llm/terms/accept")
    def accept_llm_terms(body: TermsAcceptance, request: Request) -> dict[str, Any]:
        """Kullanıcının arayüzde açıkça onayladığı şart sürümünü EVREN'e iletir."""
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(status_code=403, detail="Aynı kaynak gerekir. / Same origin required.")
        if not body.confirmed:
            raise HTTPException(status_code=400, detail="Şartları kabul ettiğinizi onaylayın. / Please confirm acceptance.")
        try:
            EvrenLLMProvider(config).accept_terms(body.version)
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=redact_secrets(exc.message, config.known_secrets())) from None
        with health_locks["llm"]:
            health.pop("llm", None)
        return {"accepted": True, "version": body.version}

    @api.get("/api/config")
    def get_app_config() -> dict[str, Any]:
        force_demo = os.environ.get("P04_FORCE_DEMO_DEFAULT") == "1"
        llm = cached_health("llm")
        local_llm = cached_health("local_llm")
        search = cached_health("search")
        llm_ready = (
            (config.llm_provider == "local_llm" and local_llm["status"] != "error")
            or (config.llm_provider == "evren" and config.has_llm_key() and llm["status"] != "error")
        )
        live_ready = config.has_tavily_key() and search["status"] != "error" and (
            config.fallback_policy == "continue" or llm_ready
        )
        default_mode = "live" if live_ready and not force_demo else "demo"
        return {
            "default_mode": settings.default_mode if settings.default_mode != "auto" and not force_demo else default_mode,
            "default_depth": settings.default_depth,
            "default_language": settings.default_language,
            "llm_health": llm,
            "local_llm_health": local_llm,
            "search_health": search,
            "fallback_policy": config.fallback_policy,
            "has_tavily_key": config.has_tavily_key(),
            "has_llm_key": config.has_llm_key(),
            "has_local_llm_config": config.has_local_llm_config(),
            "active_llm_provider": config.llm_provider,
            "local_llm_base_url": config.local_llm_base_url,
            "local_llm_model": config.local_llm_model,
            "llm_provider": "EVREN" if config.llm_provider == "evren" else "Local LLM",
            "academic_sources": list(config.academic_sources),
            "has_semantic_scholar_key": bool(config.semantic_scholar_api_key),
            "embedding_model": config.embedding_model,
            "presets": [
                {
                    "key": p.key,
                    "label": _clean_preset_label(p.label_tr),
                    "label_en": _clean_preset_label(p.label_en),
                    "question_tr": p.default_question_tr,
                    "question_en": p.default_question_en,
                    "description": p.description_tr,
                }
                for p in DEMO_PRESETS
            ],
        }

    def settings_payload() -> dict:
        return {
            **settings.model_dump(),
            "evren_key_mask": "••••••••" if config.has_llm_key() else None,
            "evren_base_url": config.evren_base_url,
            "tavily_key_mask": "••••••••" if config.has_tavily_key() else None,
            "semantic_scholar_key_mask": "••••••••" if config.semantic_scholar_api_key else None,
            "academic_sources": list(config.academic_sources),
            "embedding_model": config.embedding_model,
            "max_upload_mb": config.max_upload_mb,
            "concurrency": {"search": config.search_concurrency, "evren": config.evren_concurrency,
                            "local_llm": config.local_llm_concurrency},
            "database_bytes": repo.db_path.stat().st_size,
            "llm_health": cached_health("llm"),
            "local_llm_health": cached_health("local_llm"),
            "search_health": cached_health("search"),
        }

    @api.get("/api/settings")
    def get_settings(response: Response):
        response.headers["Cache-Control"] = "no-store"
        return settings_payload()

    @api.put("/api/settings")
    async def put_settings(request: Request, response: Response):
        nonlocal settings, config, base_config
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(status_code=403, detail="Ayarlar için aynı kaynak gerekir. / Same origin required.")
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise ValueError()
            keys = {}
            for field, env in (("evren_api_key", "EVREN_API_KEY"), ("tavily_api_key", "TAVILY_API_KEY"),
                               ("semantic_scholar_api_key", "SEMANTIC_SCHOLAR_API_KEY")):
                value = data.pop(field, None)
                if value in (None, ""):
                    continue
                if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.:+/=-]{12,2048}", value.strip()):
                    raise ValueError()
                keys[env] = value.strip()
            with settings_lock, health_locks["llm"], health_locks["local_llm"], health_locks["search"]:
                updated = WorkspaceSettings.model_validate({**settings.model_dump(), **data})
                if keys:
                    write_keys(root / ".env", keys)
                    base_config = replace(base_config,
                        evren_api_key=keys.get("EVREN_API_KEY", base_config.evren_api_key),
                        tavily_api_key=keys.get("TAVILY_API_KEY", base_config.tavily_api_key),
                        semantic_scholar_api_key=keys.get("SEMANTIC_SCHOLAR_API_KEY",
                                                          base_config.semantic_scholar_api_key))
                repo.save_settings(updated.model_dump())
                settings = updated
                config = settings.apply(base_config)
                repo.known_secrets = tuple(dict.fromkeys((*repo.known_secrets, *config.known_secrets())))
                health.clear()
        except (ValueError, ValidationError):
            raise HTTPException(status_code=422, detail="Ayar değerlerini kontrol edin. / Check your settings.") from None
        except OSError:
            raise HTTPException(status_code=500, detail="Ayarlar yazılamadı. / Could not write settings.") from None
        response.headers["Cache-Control"] = "no-store"
        return settings_payload()

    @api.get("/api/llm/models")
    def llm_models() -> dict[str, Any]:
        """EVREN hesabında kullanılabilen modelleri ve otomatik seçilecek modeli döndürür."""
        if not config.has_llm_key():
            return {"models": [], "selected": config.llm_model or None, "auto": None, "error": "missing_key"}
        try:
            provider = EvrenLLMProvider(config)
            metadata = provider.model_metadata()
        except ProviderError as exc:
            return {"models": [], "selected": config.llm_model or None, "auto": None,
                    "error": redact_secrets(exc.message, config.known_secrets())}
        from p04_research.providers.evren_llm import chat_model_candidates

        chat_models = chat_model_candidates([str(m["id"]) for m in metadata], metadata)
        return {"models": chat_models, "selected": config.llm_model or None,
                "auto": chat_models[0] if chat_models else None, "error": None}

    @api.get("/api/llm/local/models")
    def local_llm_models() -> dict[str, Any]:
        """Yerel LLM sunucusundaki (Ollama / LM Studio) kullanılabilir modelleri döndürür."""
        try:
            models = LocalLLMProvider(config).list_models()
        except ProviderError as exc:
            return {
                "models": [],
                "selected": config.local_llm_model or None,
                "auto": None,
                "endpoint": config.local_llm_base_url,
                "error": redact_secrets(exc.message, config.known_secrets()),
            }
        return {
            "models": models,
            "selected": config.local_llm_model or None,
            "auto": models[0] if models else None,
            "endpoint": config.local_llm_base_url,
            "error": None,
        }

    @api.post("/api/llm/local/test")
    def test_local_llm_inference(body: LocalInferenceTestRequest, request: Request) -> dict[str, Any]:
        """Appendix C: Senaryosuz bağımsız yerel LLM çıkarım testi çalıştırır."""
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(status_code=403, detail="Aynı kaynak gerekir. / Same origin required.")
        try:
            return LocalLLMProvider(config).independent_inference_test(body.prompt)
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=redact_secrets(exc.message, config.known_secrets())) from None

    @api.get("/api/history/export.zip")
    def export_history() -> Response:
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            for run in repo.list_runs(limit=-1):
                bundle = repo.load_run_bundle(run["run_id"])
                if bundle:
                    content = redact_secrets(bundle.model_dump_json(), config.known_secrets())
                    archive.writestr(f'{run["run_id"]}.json', content)
        return Response(output.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": 'attachment; filename="research-history.zip"'})

    @api.get("/api/research/estimate")
    def research_estimate(mode: Literal["live", "demo"] = "demo", depth: Literal["fast", "standard"] = "standard"):
        searches = config.max_search_calls_for_depth(depth)
        if mode == "demo":
            return {"seconds": [1, 5], "usd": 0, "searches": 0}
        cost = estimate_cost_usd(3500 * searches, 900 * searches, config.llm_model)
        return {"seconds": [min(5, config.total_run_timeout_sec), min(15 * searches, config.total_run_timeout_sec)],
                "usd": cost, "searches": searches}

    @api.get("/api/runs")
    def list_runs(limit: int = 100) -> dict[str, Any]:
        raw_runs = repo.list_runs(limit=min(max(limit, 1), 200))
        items = []
        for r in raw_runs:
            lang = r["language"]
            st_enum = RunStatus(r["status"])
            items.append(
                {
                    "run_id": r["run_id"],
                    "question": r["question"],
                    "display_title": clean_report_title(r["title"] or r["question"]),
                    "quality_score": r["quality_score"],
                    "language": lang,
                    "depth": r["depth"],
                    "mode": r["mode"],
                    "started_at": r["started_at"],
                    "status": r["status"],
                    "status_label": run_status_label(st_enum, lang),
                    "supported_claim_count": r["supported_claim_count"],
                    "source_count": r["source_count"],
                }
            )
        return {"runs": items}

    @api.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        bundle = repo.load_run_bundle(run_id)
        if bundle is None:
            job = jobs.get(run_id)
            if job and (job["status"] != "completed" or job.get("result")):
                if job.get("result"):
                    return job["result"]
                return {"job": {"run_id": run_id, "status": job["status"],
                                "question": job["question"], "events": list(job["events"].copy()),
                                "started": job["started"],
                                "message": job.get("message")}}
            raise HTTPException(status_code=404, detail="Araştırma kaydı bulunamadı.")
        return {**_serialize_bundle(bundle), "children": repo.child_runs(run_id)}

    @api.post("/api/runs/{run_id}/cancel")
    def cancel_run(run_id: str):
        job = jobs.get(run_id)
        if job is None or job["status"] not in ("running", "stopping"):
            raise HTTPException(status_code=404, detail="Etkin araştırma bulunamadı.")
        job["stop"].set()
        job["status"] = "stopping"
        return {"status": "stopping"}

    @api.post("/api/runs/{run_id}/retry-save")
    def retry_save(run_id: str):
        with jobs_lock:
            job = jobs.get(run_id)
            if job is None or "unsaved" not in job:
                raise HTTPException(status_code=404, detail="Kaydedilmeyi bekleyen rapor yok. / No report awaiting save.")
            bundle = job["unsaved"]
            persisted, error = repo.save_run_bundle(bundle)
            result = _serialize_bundle(bundle, persisted=persisted, persist_error=error)
            if persisted:
                job.pop("unsaved")
                job.pop("result", None)
            else:
                job["result"] = result
            return result

    @api.delete("/api/runs/{run_id}")
    def delete_run(run_id: str) -> dict[str, Any]:
        deleted = repo.delete_run(run_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Silinecek kayıt bulunamadı.")
        return {"deleted": True, "run_id": run_id}

    @api.delete("/api/runs")
    def clear_runs() -> dict[str, Any]:
        count = repo.clear_all_runs()
        with jobs_lock:
            for key, job in list(jobs.items()):
                if job["ended"] is not None:
                    jobs.pop(key)
        return {"deleted_count": count}

    @api.post("/api/research")
    def run_research_sync(req: ResearchRequest) -> dict[str, Any]:
        if req.parent_run_id and repo.load_run_bundle(req.parent_run_id) is None:
            raise HTTPException(status_code=404, detail="Üst araştırma bulunamadı. / Parent research not found.")
        lang = req.language
        depth = req.depth
        mode = req.mode
        ok, cleaned_q, err_msg = validate_question(req.question, lang)
        if redact_secrets(req.question, config.known_secrets()) != req.question:
            raise HTTPException(status_code=400, detail=(
                "Sorudan gizli anahtar veya belirteci kaldırın." if lang == "tr" else
                "Remove the secret key or token from the question."
            ))
        if not ok:
            raise HTTPException(status_code=400, detail=err_msg)

        bundle, persisted_ok, persist_err = execute_research_run(
            question=cleaned_q,
            language=lang,
            depth=depth,
            mode=mode,
            config=replace(
                config,
                llm_provider=req.llm_provider or config.llm_provider,
                research_options=req.options,
                fallback_policy="stop" if req.require_model else config.fallback_policy,
            ),
            repository=repo,
            idempotency_key=req.idempotency_key or f"web_{uuid.uuid4().hex}",
            preset_key=req.preset_key,
            parent_run_id=req.parent_run_id,
            approved_plan=req.approved_plan.to_planner_dict(cleaned_q) if req.approved_plan else None,
        )
        return _serialize_bundle(bundle, persisted=persisted_ok, persist_error=persist_err)

    @api.post("/api/research/stream")
    def run_research_stream(req: ResearchRequest) -> StreamingResponse:
        if req.parent_run_id and repo.load_run_bundle(req.parent_run_id) is None:
            raise HTTPException(status_code=404, detail="Üst araştırma bulunamadı. / Parent research not found.")
        lang = req.language
        depth = req.depth
        mode = req.mode
        ok, cleaned_q, err_msg = validate_question(req.question, lang)
        if redact_secrets(req.question, config.known_secrets()) != req.question:
            raise HTTPException(status_code=400, detail=(
                "Sorudan gizli anahtar veya belirteci kaldırın." if lang == "tr" else
                "Remove the secret key or token from the question."
            ))
        if not ok:
            raise HTTPException(status_code=400, detail=err_msg)

        run_config = replace(
            config,
            llm_provider=req.llm_provider or config.llm_provider,
            research_options=req.options,
            fallback_policy="stop" if req.require_model else config.fallback_policy,
        )
        idem = req.idempotency_key or f"web_{uuid.uuid4().hex}"
        node_labels = _NODE_DISPLAY["en" if lang == "en" else "tr"]
        existing_id = repo.get_run_id_by_idempotency_key(idem)
        existing = repo.load_run_bundle(existing_id) if existing_id else None
        if existing:
            def replay():
                for event in ({"type": "started", "run_id": existing_id},
                              {"type": "complete", "data": _serialize_bundle(existing)}):
                    yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            return StreamingResponse(replay(), media_type="text/event-stream")

        run_id = new_run_id()
        ev_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()
        job: dict[str, Any] = {
            "question": cleaned_q, "status": "running", "events": deque(maxlen=400),
            "started": int(time.time() * 1000),
            "stop": threading.Event(), "ended": None,
        }
        with jobs_lock:
            for key, item in list(jobs.items()):
                if item["ended"] is not None and time.monotonic() - item["ended"] > 3600:
                    jobs.pop(key)
            if sum(item["ended"] is None for item in jobs.values()) >= 8:
                raise HTTPException(status_code=429, detail="Çok fazla etkin araştırma.")
            jobs[run_id] = job
        ev_queue.put({"type": "started", "run_id": run_id})

        def _on_event(ev: RunEvent) -> None:
            if job["stop"].is_set():
                raise ResearchStopped()
            event = {
                "type": "event", "seq": ev.seq, "node_name": ev.node_name,
                "node_label": node_labels.get(ev.node_name, ev.node_name),
                "round_no": ev.round_no, "status": ev.status, "message": ev.message,
                "duration_ms": ev.duration_ms, "summary": ev.payload_summary,
                "model_calls": ev.model_calls_used,
            }
            job["events"].append(event)
            ev_queue.put(event)

        def _worker() -> None:
            try:
                bundle, persisted_ok, persist_err = execute_research_run(
                    question=cleaned_q, language=lang, depth=depth, mode=mode,
                    config=run_config, repository=repo,
                    idempotency_key=idem, preset_key=req.preset_key, on_event=_on_event, run_id=run_id,
                    parent_run_id=req.parent_run_id,
                    approved_plan=req.approved_plan.to_planner_dict(cleaned_q) if req.approved_plan else None,
                )
                job["status"] = "completed"
                if not persisted_ok:
                    job["unsaved"] = bundle
                result = _serialize_bundle(bundle, persisted=persisted_ok, persist_error=persist_err)
                if not persisted_ok:
                    job["result"] = result
                ev_queue.put({"type": "complete", "data": result})
            except ResearchStopped:
                job["status"] = "cancelled"
                ev_queue.put({"type": "cancelled"})
            except Exception as exc:
                job["status"] = "failed"
                job["message"] = redact_secrets(str(exc), config.known_secrets())
                ev_queue.put({"type": "error", "message": job["message"]})
            finally:
                job["ended"] = time.monotonic()
                ev_queue.put(None)

        threading.Thread(target=_worker, daemon=True).start()

        def _event_gen() -> Iterator[str]:
            while True:
                try:
                    item = ev_queue.get(timeout=5)
                except queue.Empty:
                    yield ": heartbeat\n\n"
                    continue
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @api.get("/api/runs/{run_id}/export/json")
    def export_json(run_id: str) -> Response:
        bundle = repo.load_run_bundle(run_id)
        if bundle is None:
            raise HTTPException(status_code=404, detail="Araştırma kaydı bulunamadı. / Research not found.")
        return Response(
            content=redact_secrets(bundle.model_dump_json(), config.known_secrets()),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="research_{run_id}.json"'},
        )

    @api.get("/api/runs/{run_id}/export/md")
    def export_markdown(run_id: str) -> Response:
        bundle = repo.load_run_bundle(run_id)
        if bundle is None:
            raise HTTPException(status_code=404, detail="Araştırma kaydı bulunamadı.")
        md_text = render_report_markdown(bundle)
        return Response(
            content=md_text.encode("utf-8"),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="arastirma_raporu_{run_id}.md"'},
        )

    @api.get("/api/runs/{run_id}/export/pdf")
    def export_pdf(run_id: str, style: Literal["apa", "ieee"] = "apa") -> Response:
        bundle = repo.load_run_bundle(run_id)
        if bundle is None:
            raise HTTPException(status_code=404, detail="Araştırma kaydı bulunamadı.")
        pdf_bytes = render_academic_pdf_bytes(bundle, style, repo.load_comparison(run_id))
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="arastirma_raporu_{run_id}.pdf"'},
        )


    # ======================= v7: Akademik platform uç noktaları =======================

    from fastapi.concurrency import run_in_threadpool

    from p04_research.analysis.followup_chat import chat_turn
    from p04_research.analysis.paper_comparison import (
        build_comparison,
        comparison_to_csv,
        filter_rows,
    )
    from p04_research.eval.service import human_eval_summary, run_and_store
    from p04_research.export.academic_report import render_academic_markdown, render_docx_bytes
    from p04_research.providers.academic_search import AcademicSearchProvider, normalize_doi
    from p04_research.rag.pdf_ingest import PdfValidationError
    from p04_research.rag.service import ask_documents, ingest_pdf
    from p04_research.rag.store import DocumentStore

    doc_store = DocumentStore(repo.db_path)
    eval_jobs: dict[str, dict[str, Any]] = {}

    def _same_origin(request: Request) -> None:
        origin = request.headers.get("origin")
        if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
            raise HTTPException(status_code=403, detail="Aynı kaynak gerekir. / Same origin required.")

    def _bundle_or_404(run_id: str) -> RunBundle:
        bundle = repo.load_run_bundle(run_id)
        if bundle is None:
            raise HTTPException(status_code=404, detail="Araştırma kaydı bulunamadı. / Research not found.")
        return bundle

    def _runtime_config(provider: str | None = None, options: ResearchOptions | None = None) -> AppConfig:
        cfg = replace(config, llm_provider=provider or config.llm_provider)
        return replace(cfg, research_options=options) if options is not None else cfg

    # --- HITL: plan önizleme ---

    @api.post("/api/research/plan")
    def research_plan(req: PlanPreviewRequest, request: Request) -> dict[str, Any]:
        _same_origin(request)
        ok, cleaned_q, err_msg = validate_question(req.question, req.language)
        if not ok:
            raise HTTPException(status_code=400, detail=err_msg)
        if req.preset_key is not None and (req.mode != "demo" or req.preset_key not in DEMO_PRESET_KEYS):
            raise HTTPException(status_code=400, detail="Geçersiz demo örneği.")
        result = preview_plan(_runtime_config(req.llm_provider, req.options), cleaned_q, req.language, req.depth,
                              req.mode, req.preset_key)
        if "error" in result:
            raise HTTPException(status_code=502, detail=result["error"])
        return result

    # --- Akademik arama (bağımsız) ve DOI doğrulama ---
    @api.get("/api/academic/search")
    def academic_search(q: str, limit: int = 8, year_from: int | None = None, year_to: int | None = None) -> dict:
        query = " ".join(q.split())[:300]
        if len(query) < 3:
            raise HTTPException(status_code=400, detail="Sorgu çok kısa. / Query too short.")
        provider = AcademicSearchProvider(config)
        try:
            papers = provider.search_papers(query, max(1, min(limit, 20)), year_from, year_to)
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=redact_secrets(exc.message, config.known_secrets())) from None
        return {"papers": [p.to_metadata().model_dump() for p in papers], "warnings": provider.last_warnings,
                "filter_stats": provider.last_filter_stats}

    @api.get("/api/academic/doi/{doi:path}")
    def check_doi(doi: str) -> dict:
        norm = normalize_doi(doi)
        if norm is None:
            return {"doi": doi, "syntax_valid": False, "resolved": False}
        try:
            paper = AcademicSearchProvider(config).resolve_doi(norm)
        except ProviderError as exc:
            return {"doi": norm, "syntax_valid": True, "resolved": None,
                    "error": redact_secrets(exc.message, config.known_secrets())}
        return {"doi": norm, "syntax_valid": True, "resolved": paper is not None,
                "metadata": paper.to_metadata().model_dump() if paper else None}

    # --- PDF yükleme ve RAG ---
    def _ocr_availability() -> dict[str, Any]:
        from p04_research.rag.ocr import ocr_status

        ok, engine, reason = ocr_status()
        return {"available": ok, "engine": engine, "reason": reason, "max_pages": config.ocr_max_pages}

    @api.post("/api/documents")
    async def upload_documents(request: Request, files: list[UploadFile] = File(...),
                               ocr: str = Form("0")) -> dict[str, Any]:
        _same_origin(request)
        use_ocr = str(ocr).strip().lower() in ("1", "true", "on", "yes")
        if len(files) > 10:
            raise HTTPException(status_code=400, detail="En fazla 10 dosya. / At most 10 files.")
        limit = config.max_upload_mb * 1024 * 1024
        results = []
        for upload in files:
            name = Path(upload.filename or "document.pdf").name[:200]
            data = await upload.read(limit + 1)
            if len(data) > limit:
                results.append({"filename": name, "error": "too_large",
                                "message": f"Dosya {config.max_upload_mb} MB sınırını aşıyor."})
                continue
            if not name.lower().endswith(".pdf") and upload.content_type not in ("application/pdf", "application/x-pdf"):
                results.append({"filename": name, "error": "not_pdf", "message": "Yalnızca PDF dosyaları kabul edilir."})
                continue
            try:
                record, created = await run_in_threadpool(ingest_pdf, config, doc_store, name, data, use_ocr)
                results.append({**record, "created": created})
            except PdfValidationError as exc:
                results.append({"filename": name, "error": exc.code, "message": exc.message})
        return {"documents": results}

    @api.get("/api/documents")
    def list_documents() -> dict[str, Any]:
        return {"documents": doc_store.list_documents(),
                "embedding_model": config.embedding_model, "max_upload_mb": config.max_upload_mb,
                "ocr": _ocr_availability()}

    @api.get("/api/documents/{document_id}")
    def get_document(document_id: str) -> dict[str, Any]:
        doc = doc_store.get(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Belge bulunamadı. / Document not found.")
        return doc

    @api.get("/api/documents/{document_id}/pages/{page}")
    def document_page(document_id: str, page: int) -> dict[str, Any]:
        doc = doc_store.get(document_id)
        if doc is None:
            raise HTTPException(status_code=404, detail="Belge bulunamadı. / Document not found.")
        chunks = doc_store.chunks([document_id], page=page)
        ocr_conf = ((doc.get("ocr") or {}).get("pages") or {}).get(str(page))
        return {"document": doc, "page": page, "readable": bool(chunks),
                "ocr": ocr_conf is not None, "ocr_confidence": ocr_conf,
                "chunks": [{"chunk_index": c.chunk_index, "text": c.text, "injection_flags": c.injection_flags}
                           for c in chunks]}

    @api.delete("/api/documents/{document_id}")
    def delete_document(document_id: str, request: Request) -> dict[str, Any]:
        _same_origin(request)
        if not doc_store.delete(document_id):
            raise HTTPException(status_code=404, detail="Belge bulunamadı. / Document not found.")
        return {"deleted": True, "document_id": document_id}


    @api.post("/api/documents/ask")
    def ask_docs(body: DocumentQuestion, request: Request) -> dict[str, Any]:
        _same_origin(request)
        return ask_documents(_runtime_config(body.llm_provider), doc_store, body.question, body.document_ids,
                             body.language, provider=body.llm_provider or config.llm_provider)

    # --- Makale karşılaştırma ---

    @api.post("/api/runs/{run_id}/comparison")
    def create_comparison(run_id: str, body: ComparisonRequest, request: Request) -> dict[str, Any]:
        _same_origin(request)
        bundle = _bundle_or_404(run_id)
        comparison = build_comparison(_runtime_config(body.llm_provider), bundle,
                                      provider=body.llm_provider, use_llm=body.use_llm,
                                      source_ids=body.source_ids or None)
        repo.save_comparison(run_id, comparison)
        return comparison

    @api.get("/api/runs/{run_id}/comparison")
    def get_comparison(run_id: str, q: str = "", year_from: int | None = None, year_to: int | None = None,
                       category: str | None = None) -> dict[str, Any]:
        _bundle_or_404(run_id)
        comparison = repo.load_comparison(run_id)
        if comparison is None:
            return {"rows": [], "exists": False}
        rows = filter_rows(comparison["rows"], q, year_from, year_to, category)
        return {**comparison, "rows": rows, "exists": True, "total_rows": len(comparison["rows"])}

    @api.get("/api/runs/{run_id}/comparison/export")
    def export_comparison(run_id: str, format: Literal["csv", "json"] = "csv", q: str = "",
                          year_from: int | None = None, year_to: int | None = None) -> Response:
        comparison = repo.load_comparison(run_id)
        if comparison is None:
            raise HTTPException(status_code=404, detail="Karşılaştırma yok. / No comparison.")
        comparison = {**comparison, "rows": filter_rows(comparison["rows"], q, year_from, year_to)}
        if format == "json":
            return Response(json.dumps(comparison, ensure_ascii=False, indent=2), media_type="application/json",
                            headers={"Content-Disposition": f'attachment; filename="comparison_{run_id}.json"'})
        return Response(("\ufeff" + comparison_to_csv(comparison)).encode("utf-8"), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="comparison_{run_id}.csv"'})

    # --- Takip sohbeti ---

    @api.get("/api/runs/{run_id}/chat")
    def get_chat(run_id: str) -> dict[str, Any]:
        _bundle_or_404(run_id)
        return {"messages": repo.chat_history(run_id)}

    @api.post("/api/runs/{run_id}/chat")
    def post_chat(run_id: str, body: ChatRequest, request: Request) -> dict[str, Any]:
        _same_origin(request)
        bundle = _bundle_or_404(run_id)
        if redact_secrets(body.message, config.known_secrets()) != body.message:
            raise HTTPException(status_code=400, detail="Mesajdan gizli anahtarı kaldırın. / Remove the secret.")
        cfg = _runtime_config(body.llm_provider or bundle.metadata.llm_provider)
        return chat_turn(cfg, repo, bundle, body.message, provider=body.llm_provider, allow_research=body.allow_research)

    @api.delete("/api/runs/{run_id}/chat")
    def clear_chat(run_id: str, request: Request) -> dict[str, Any]:
        _same_origin(request)
        _bundle_or_404(run_id)
        return {"deleted": repo.clear_chat(run_id)}

    # --- İnsan değerlendirmesi (iddia etiketleri) ---

    @api.post("/api/runs/{run_id}/labels")
    def label_claim(run_id: str, body: HumanLabel, request: Request) -> dict[str, Any]:
        _same_origin(request)
        bundle = _bundle_or_404(run_id)
        if body.claim_id not in {c.claim_id for c in bundle.claims}:
            raise HTTPException(status_code=404, detail="İddia bulunamadı. / Claim not found.")
        repo.set_human_label(run_id, body.claim_id, body.label, body.note)
        return {"labels": repo.human_labels(run_id)}

    @api.get("/api/runs/{run_id}/labels")
    def get_labels(run_id: str) -> dict[str, Any]:
        return {"labels": repo.human_labels(run_id)}

    # --- Akademik rapor dışa aktarımı ---
    @api.get("/api/runs/{run_id}/export/docx")
    def export_docx(run_id: str, style: Literal["apa", "ieee"] = "apa") -> Response:
        bundle = _bundle_or_404(run_id)
        data = render_docx_bytes(bundle, style, repo.load_comparison(run_id))
        return Response(data, media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                        headers={"Content-Disposition": f'attachment; filename="academic_report_{run_id}.docx"'})

    @api.get("/api/runs/{run_id}/export/academic-md")
    def export_academic_md(run_id: str, style: Literal["apa", "ieee"] = "apa") -> Response:
        bundle = _bundle_or_404(run_id)
        text = render_academic_markdown(bundle, style, repo.load_comparison(run_id))
        return Response(text.encode("utf-8"), media_type="text/markdown; charset=utf-8",
                        headers={"Content-Disposition": f'attachment; filename="academic_report_{run_id}.md"'})

    # --- Değerlendirme (tek ajan vs çok ajan) ---

    @api.get("/api/evaluations")
    def list_evaluations() -> dict[str, Any]:
        return {"results": repo.list_eval_results(), "human": human_eval_summary(repo),
                "default_local_model": config.local_llm_model or None,
                "jobs": [{"job_id": k, **{x: v.get(x) for x in ("status", "progress", "mode", "provider", "error", "eval_id",
                                                                "dataset", "local_model")}}
                         for k, v in eval_jobs.items()]}

    @api.post("/api/evaluations")
    def start_evaluation(body: EvalRequest, request: Request) -> dict[str, Any]:
        _same_origin(request)
        if any(j["status"] == "running" for j in eval_jobs.values()):
            raise HTTPException(status_code=409, detail="Bir değerlendirme zaten çalışıyor. / An evaluation is running.")
        provider = body.llm_provider or config.llm_provider
        if body.dataset == "k12" and body.mode != "live":
            raise HTTPException(status_code=400, detail="K12 referans seti yalnızca canlı modda çalışır. / K12 requires live mode.")
        local_model = body.local_model if body.mode == "live" and provider == "local_llm" else None
        if body.mode == "live":
            from p04_research.providers.llm_factory import provider_available

            ok, reason = provider_available(config, provider)
            if not ok:
                raise HTTPException(status_code=400, detail=f"Sağlayıcı hazır değil: {reason}")
            if local_model:
                try:
                    installed = LocalLLMProvider(config).list_models()
                except ProviderError as exc:
                    raise HTTPException(status_code=400, detail=redact_secrets(exc.message, config.known_secrets())) from exc
                if local_model not in installed:
                    raise HTTPException(status_code=400, detail=f"Yerel model kurulu değil: {local_model}")
        job_id = "job_" + uuid.uuid4().hex[:8]
        job = {"status": "running", "progress": "0/?", "mode": body.mode, "provider": provider, "error": None,
               "eval_id": None, "dataset": body.dataset, "local_model": local_model}
        eval_jobs[job_id] = job

        def _progress(i: int, total: int, case_id: str) -> None:
            job["progress"] = f"{i}/{total} ({case_id})"

        def _work() -> None:
            try:
                result = run_and_store(config, repo, body.mode, provider, body.case_ids or None, _progress,
                                       dataset=body.dataset, local_model=local_model)
                job.update(status="completed", eval_id=result["eval_id"], progress="done")
            except Exception as exc:
                job.update(status="failed", error=redact_secrets(str(exc), config.known_secrets()))

        if body.mode == "offline":
            _work()
        else:
            threading.Thread(target=_work, daemon=True).start()
        return {"job_id": job_id, **job}

    return api


def __getattr__(name: str) -> Any:
    """`uvicorn app:app` için uygulama ilk erişimde oluşturulur.

    Modül içe aktarıldığında (ör. testler `from app import create_app` yaptığında) proje veritabanı açılmaz
    veya taşınmaz; böylece testler gerçek SQLite verisine dokunmaz.
    """
    if name == "app":
        application = create_app()
        globals()["app"] = application
        return application
    raise AttributeError(name)


def main() -> None:
    import uvicorn

    host = os.environ.get("P04_HOST", "127.0.0.1")
    port = int(os.environ.get("P04_PORT", "8000"))
    if os.environ.get("P04_NO_BROWSER") != "1":
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run(create_app(), host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()
