"""K11 10 soruluk karşılaştırma koşucusu: python -m p04_research.eval.runner --mode offline|live."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from p04_research.config import AppConfig, load_config
from p04_research.eval.benchmark_dataset import (
    BENCHMARK_CASES,
    BenchmarkCase,
    FixedBenchmarkProvider,
)
from p04_research.eval.metrics import (
    EvalClaimItem,
    EvalRunRecord,
    MethodMetrics,
    evaluate_method_runs,
)
from p04_research.eval.single_agent import run_single_agent_live, run_single_agent_offline
from p04_research.models import RunBundle, SubQuestionStatus
from p04_research.providers.base import SearchProvider, SearchResponse
from p04_research.providers.llm_factory import make_llm
from p04_research.workflow.graph import execute_research_run


class _FixedSourceOnlySearch(SearchProvider):
    def __init__(self, case: BenchmarkCase) -> None:
        self.case = case

    def search(self, query: str, max_results: int, depth: str) -> SearchResponse:
        return SearchResponse(
            query=query,
            items=list(self.case.sources)[:max_results],
            search_calls=1,
        )


def _bundle_to_eval_record(
    case: BenchmarkCase,
    bundle: RunBundle,
    human_scores: dict[str, bool],
) -> EvalRunRecord:
    sources_by_id = {
        s.source_id: " ".join(ch.excerpt_text for ch in bundle.chunks if ch.source_id == s.source_id)
        for s in bundle.sources
    }
    final_vers = {v.claim_id: v for v in bundle.verifications if v.is_final}
    eval_claims: list[EvalClaimItem] = []

    for claim in bundle.claims:
        ver = final_vers.get(claim.claim_id)
        if ver is None:
            continue
        cited = [ev.source_id for ev in ver.evidence_items] or [claim.initial_source_id]
        quoted_text = ver.evidence_items[0].quote if ver.evidence_items else claim.initial_quote
        quoted_sid = ver.evidence_items[0].source_id if ver.evidence_items else claim.initial_source_id
        h_key = f"multi_agent:{case.case_id}:{claim.claim_id}"
        eval_claims.append(
            EvalClaimItem(
                claim_id=claim.claim_id,
                statement=claim.statement,
                cited_source_ids=cited,
                quoted_text=quoted_text,
                quoted_source_id=quoted_sid,
                verdict=ver.verdict.value,
                human_supported=human_scores.get(h_key),
                asserted=ver.verdict.value == "supported",
            )
        )

    conflict_flagged = any(v.verdict.value == "conflicting" for v in final_vers.values()) or bool(
        bundle.report and bundle.report.conflicts)
    return EvalRunRecord(
        conflict_flagged=conflict_flagged,
        case_id=case.case_id,
        method="multi_agent",
        status=bundle.metadata.status.value,
        duration_ms=bundle.metadata.duration_ms,
        model_calls=bundle.metadata.model_calls,
        search_calls=bundle.metadata.search_calls,
        sources_by_id=sources_by_id,
        claims=eval_claims,
        collected_sources=len(bundle.sources),
        accessible_sources=sum(1 for s in bundle.sources if s.is_accessible),
        answered_sub_questions=sum(
            1
            for sq in bundle.sub_questions
            if sq.status in (SubQuestionStatus.ANSWERED, SubQuestionStatus.PARTIALLY_ANSWERED)
        ),
        total_sub_questions=len(bundle.sub_questions),
        total_tokens=bundle.metadata.total_tokens,
        estimated_cost_usd=bundle.metadata.estimated_cost_usd,
        quality_score=bundle.report.quality_score if bundle.report else None,
        gold_claims=[(c.statement, c.verdict.value) for c in case.claims],
        error=bundle.metadata.error_message,
    )


def _render_summary_markdown(
    mode: str,
    model_name: str,
    single_m: MethodMetrics,
    multi_m: MethodMetrics,
) -> str:
    lines = [
        "# K11 Akademik Değerlendirme Karşılaştırma Raporu",
        "",
        f"- **Çalışma Modu:** `{mode}`",
        f"- **Model:** `{model_name}`",
        "- **Veri Seti:** 10 sabit kaynaklı soru (`Q01`–`Q10`)",
        "- **Not:** Başarısız koşumların taslakları atıf/alıntı oranlarına dahil edilmez; paydası sıfır olan ölçütler `Ölçülemedi` olarak yazılır.",
        "",
        "| Ölçüt | Tek Ajan | Çok Ajanlı (P04) |",
        "|---|---|---|",
        f"| Tamamlanan Soru | {single_m.completed_cases}/{single_m.total_cases} | {multi_m.completed_cases}/{multi_m.total_cases} |",
        f"| Üretilen İddia Sayısı (Destekli) | {single_m.total_claims} ({single_m.supported_claims}) | {multi_m.total_claims} ({multi_m.supported_claims}) |",
        f"| Geçerli Atıf Oranı | {single_m.citation_validity_rate} | {multi_m.citation_validity_rate} |",
        f"| Birebir Alıntı Eşleşme Oranı | {single_m.quote_match_rate} | {multi_m.quote_match_rate} |",
        f"| İnsan Destek Oranı | {single_m.human_support_rate} | {multi_m.human_support_rate} |",
        f"| Ortalama Süre (ms) | {single_m.mean_duration_ms} | {multi_m.mean_duration_ms} |",
        f"| Toplam Model / Arama Çağrısı | {single_m.total_model_calls} / {single_m.total_search_calls} | {multi_m.total_model_calls} / {multi_m.total_search_calls} |",
        f"| Olgusal Doğruluk (altın iddia) | {single_m.factual_accuracy_rate} | {multi_m.factual_accuracy_rate} |",
        f"| Atıf Doğruluğu | {single_m.citation_accuracy_rate} | {multi_m.citation_accuracy_rate} |",
        f"| Kanıt Kapsamı | {single_m.evidence_coverage_rate} | {multi_m.evidence_coverage_rate} |",
        f"| Desteklenmeyen İddia Oranı | {single_m.unsupported_claim_rate} | {multi_m.unsupported_claim_rate} |",
        f"| Halüsinasyon Oranı (uydurma alıntı) | {single_m.hallucination_rate} | {multi_m.hallucination_rate} |",
        f"| Rapor Kalitesi (ort.) | {single_m.report_quality_mean} | {multi_m.report_quality_mean} |",
        f"| Toplam Token | {single_m.total_tokens_reported if single_m.total_tokens_reported is not None else 'Ölçülmedi'} | {multi_m.total_tokens_reported if multi_m.total_tokens_reported is not None else 'Ölçülmedi'} |",
        "",
    ]
    if mode == "offline":
        lines.insert(5, "- **Simülasyon sınırı** — Sabit senaryolar ve önceden belirlenmiş yanıtlar kullanılır. Tek ajan bazı etiketlerde alıntıyı boş bırakır. Oranlar canlı model başarısını veya iddiaların doğruluğunu ölçmez.")
    return "\n".join(lines)


def validate_case_ids(dataset: str, case_ids: list[str] | None) -> None:
    if dataset == "k12":
        from p04_research.eval.benchmark_v2 import REFERENCE_CASES

        cases = REFERENCE_CASES
    elif dataset == "k11":
        cases = BENCHMARK_CASES
    else:
        raise ValueError("Bilinmeyen veri seti.")
    if not cases or case_ids == []:
        raise ValueError("En az bir değerlendirme vakası seçin.")
    if set(case_ids or ()) - {case.case_id for case in cases}:
        raise ValueError("Seçilen veri setinde bulunmayan vaka kimliği var.")


def run_benchmark(
    mode: str = "offline",
    config: AppConfig | None = None,
    output_dir: Path | None = None,
    human_scores_path: Path | None = None,
    provider: str | None = None,
    case_ids: list[str] | None = None,
    records_out: list | None = None,
    progress=None,
    dataset: str = "k11",
    local_model: str | None = None,
) -> tuple[MethodMetrics, MethodMetrics, Path | None]:
    """Sabit kaynaklı K11 karşılaştırmasını tek ajan ve çok ajanlı için aynı koşullarda yürütür.

    Canlı modda iki yöntem de AYNI sağlayıcı/model (EVREN veya Yerel LLM), AYNI soru ve AYNI sabit kaynak seti ile
    çalışır; arama sonucu değişkenliği bu sayede ortadan kalkar. Çevrimdışı mod betik tabanlı bir boru hattı
    sınamasıdır (simülasyon) ve model kalitesi ölçümü değildir.
    """
    validate_case_ids(dataset, case_ids)
    cfg = config or load_config()
    if provider:
        from dataclasses import replace as _replace

        cfg = _replace(cfg, llm_provider=provider, fallback_policy="stop")
    if local_model:
        # Yalnızca bu değerlendirme için model seçimi; kayıtlı varsayılan model değiştirilmez
        from dataclasses import replace as _replace

        cfg = _replace(cfg, local_llm_model=local_model)
    reference_cases: dict = {}
    if dataset == "k12":
        if mode != "live":
            raise ValueError("K12 veri seti yalnızca canlı modda çalışır (betikli simülasyonu yoktur).")
        from p04_research.eval.benchmark_v2 import REFERENCE_CASES

        reference_cases = {c.case_id: c for c in REFERENCE_CASES if not case_ids or c.case_id in case_ids}
        cases = [c.as_benchmark_case() for c in reference_cases.values()]
    else:
        cases = [c for c in BENCHMARK_CASES if not case_ids or c.case_id in case_ids]
    human_scores: dict[str, bool] = {}
    if human_scores_path is not None:
        raw_scores = json.loads(human_scores_path.read_text(encoding="utf-8"))
        if not isinstance(raw_scores, dict) or any(
            value is not None and not isinstance(value, bool) for value in raw_scores.values()
        ):
            raise ValueError("İnsan puanları true, false veya null içeren bir JSON nesnesi olmalıdır.")
        human_scores = {k: v for k, v in raw_scores.items() if v is not None}

    single_runs: list[EvalRunRecord] = []
    multi_runs: list[EvalRunRecord] = []

    for index, case in enumerate(cases):
        if progress:
            progress(index, len(cases), case.case_id)
        if mode == "live":
            s_rec = run_single_agent_live(case, cfg, cfg.llm_provider)
            llm = make_llm(cfg, cfg.llm_provider)
            search = _FixedSourceOnlySearch(case)
            bundle, _, _ = execute_research_run(
                question=case.question,
                language=case.language,
                depth="fast",
                mode="live",
                config=cfg,
                llm_provider=llm,
                search_provider=search,
            )
            m_rec = _bundle_to_eval_record(case, bundle, human_scores)
        else:
            s_rec = run_single_agent_offline(case)
            fixed_prov = FixedBenchmarkProvider(case)
            bundle, _, _ = execute_research_run(
                question=case.question,
                language=case.language,
                depth="fast",
                mode="demo",
                config=cfg,
                llm_provider=fixed_prov,
                search_provider=fixed_prov,
            )
            m_rec = _bundle_to_eval_record(case, bundle, human_scores)

        for c in s_rec.claims:
            c.human_supported = human_scores.get(f"single_agent:{case.case_id}:{c.claim_id}")

        single_runs.append(s_rec)
        multi_runs.append(m_rec)

    single_m = evaluate_method_runs("single_agent", single_runs)
    multi_m = evaluate_method_runs("multi_agent", multi_runs)
    if reference_cases:
        from p04_research.eval.reference_scoring import aggregate, score_case

        for metrics, runs in ((single_m, single_runs), (multi_m, multi_runs)):
            scores = [score_case(reference_cases[r.case_id], [c.statement for c in r.claims if c.asserted],
                                 r.conflict_flagged,
                                 [c.statement for c in r.claims if not c.asserted and c.verdict == "conflicting"])
                      for r in runs if r.status in ("completed", "partial")]
            metrics.reference = aggregate(scores)
            metrics.reference["failed_cases"] = [r.case_id for r in runs if r.status not in ("completed", "partial")]
    if records_out is not None:
        records_out.extend([*single_runs, *multi_runs])

    summary_path: Path | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        model_label = (
            (cfg.local_llm_model or "Local LLM (auto)") if cfg.llm_provider == "local_llm"
            else (cfg.llm_model or "EVREN (otomatik model)")
        ) if mode == "live" else "offline-deterministic-fixed-sources"
        summary_md = _render_summary_markdown(mode, model_label, single_m, multi_m)
        summary_path = output_dir / "eval_summary.md"
        summary_path.write_text(summary_md, encoding="utf-8")

        results_payload = {
            "mode": mode,
            "model": model_label,
            "single_agent": asdict(single_m),
            "multi_agent": asdict(multi_m),
        }
        (output_dir / "eval_results.json").write_text(
            json.dumps(results_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        scoring_template: dict[str, bool | None] = {}
        for rec in [*single_runs, *multi_runs]:
            for cl in rec.claims:
                scoring_template[f"{rec.method}:{rec.case_id}:{cl.claim_id}"] = cl.human_supported
        (output_dir / "human_scoring_template.json").write_text(
            json.dumps(scoring_template, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return single_m, multi_m, summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Araştırma Asistanı Değerlendirme Koşucusu")
    parser.add_argument("--mode", choices=["offline", "live"], default="offline")
    parser.add_argument("--output-dir", type=Path, default=Path("data/eval_output"))
    parser.add_argument("--human-scores", type=Path, default=None)
    parser.add_argument("--provider", choices=["evren", "local_llm"], default=None)
    parser.add_argument("--cases", help="Virgülle ayrılmış vaka kimlikleri (ör. Q01,Q02)")
    parser.add_argument("--dataset", choices=["k11", "k12"], default="k11")
    parser.add_argument("--local-model", default=None, help="Yalnızca bu çalıştırma için yerel model (ör. qwen2.5:7b)")
    args = parser.parse_args()

    selected = None if args.cases is None else [c.strip() for c in args.cases.split(",") if c.strip()]
    try:
        validate_case_ids(args.dataset, selected)
    except ValueError as exc:
        parser.error(str(exc))
    single_m, multi_m, summary_path = run_benchmark(
        mode=args.mode,
        output_dir=args.output_dir,
        human_scores_path=args.human_scores,
        provider=args.provider,
        case_ids=selected,
        dataset=args.dataset,
        local_model=args.local_model,
    )
    if multi_m.reference:
        for label, m in (("Tek Ajan", single_m), ("Çok Ajan", multi_m)):
            r = m.reference
            print(f"{label} K12 -> kesinlik {r['factual_precision']}, olgu kapsamı {r['fact_recall']}, tuzak {r['trap_rate']}, "
                  f"çelişki işareti {r['conflict_flag_rate']}, kaçınma {r['abstention_rate']}, token {m.total_tokens_reported}")
    print(f"Tek Ajan -> Tamamlanan: {single_m.completed_cases}/{single_m.total_cases}, İddia: {single_m.total_claims}, Alıntı: {single_m.quote_match_rate}")
    print(f"Çok Ajan -> Tamamlanan: {multi_m.completed_cases}/{multi_m.total_cases}, İddia: {multi_m.total_claims}, Alıntı: {multi_m.quote_match_rate}")
    if summary_path:
        print(f"Rapor yazıldı: {summary_path}")


if __name__ == "__main__":
    main()
