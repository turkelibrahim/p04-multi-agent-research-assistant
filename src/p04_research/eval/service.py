"""Değerlendirme servis katmanı: koşumları çalıştırır, SQLite'a kaydeder ve insan değerlendirmesini ayrı özetler."""

from __future__ import annotations

import uuid
from dataclasses import asdict

from p04_research.config import AppConfig
from p04_research.db.repository import ResearchRepository
from p04_research.eval.runner import run_benchmark


def run_and_store(
    config: AppConfig,
    repo: ResearchRepository,
    mode: str,
    provider: str | None,
    case_ids: list[str] | None = None,
    progress=None,
    dataset: str = "k11",
    local_model: str | None = None,
) -> dict:
    records: list = []
    single, multi, _ = run_benchmark(
        mode=mode, config=config, provider=provider if mode == "live" else None,
        case_ids=case_ids, records_out=records, progress=progress, dataset=dataset, local_model=local_model,
    )
    chosen = provider or config.llm_provider
    model = ((local_model or config.local_llm_model or "auto") if chosen == "local_llm"
             else (config.llm_model or "auto"))
    eval_id = "eval_" + uuid.uuid4().hex[:10]
    summary = {
        "single_agent": asdict(single),
        "multi_agent": asdict(multi),
        "conditions": {
            "same_questions": True,
            "same_model": mode == "live",
            "same_sources": True,
            "source_access": "fixed benchmark sources (no live search variance)",
            "budget_note": (
                "Tek ajan tasarım gereği tek çağrı kullanır; çok ajanlı sistem MAX_MODEL_CALLS bütçesiyle çalışır. "
                "Gerçek çağrı ve token sayıları tabloda ayrıca raporlanır."
            ),
            "cases": case_ids or "all",
            "dataset": dataset,
            "model_override": bool(local_model),
        },
    }
    compact = [
        {"case_id": r.case_id, "method": r.method, "status": r.status, "duration_ms": r.duration_ms,
         "model_calls": r.model_calls, "search_calls": r.search_calls, "total_tokens": r.total_tokens,
         "claims": len(r.claims), "asserted": sum(1 for c in r.claims if c.asserted), "error": r.error}
        for r in records
    ]
    repo.save_eval_result(eval_id, mode, chosen if mode == "live" else "offline", model if mode == "live" else
                          "offline-deterministic-fixed-sources", mode != "live", summary, compact)
    return {"eval_id": eval_id, **summary, "records": compact}


def human_eval_summary(repo: ResearchRepository) -> dict:
    """Araştırma iddialarına verilen insan etiketlerini motor bazında (EVREN / Yerel LLM / ...) özetler."""
    by_engine: dict[str, dict[str, int]] = {}
    for row in repo.human_labels():
        engine = row.get("llm_engine") or row.get("mode") or "unknown"
        bucket = by_engine.setdefault(engine, {"correct": 0, "incorrect": 0, "unsure": 0})
        bucket[row["label"]] += 1
    out = {}
    for engine, counts in by_engine.items():
        judged = counts["correct"] + counts["incorrect"]
        out[engine] = {**counts, "accuracy": round(counts["correct"] / judged, 4) if judged else None}
    return out
