"""K11 akademik değerlendirme ve kalite güvence metrikleri (sıfır paydada 'Ölçülemedi' ve başarısız koşum hariç tutma)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class EvalClaimItem:
    claim_id: str
    statement: str
    cited_source_ids: list[str]
    quoted_text: str
    quoted_source_id: str
    verdict: str  # supported | contradicted | conflicting | insufficient | irrelevant | unverified_single_pass
    human_supported: bool | None = None
    asserted: bool = True  # Kullanıcıya bulgu olarak sunulan iddia mı (tek ajan: tümü; çok ajan: destekliler)


@dataclass(slots=True)
class EvalRunRecord:
    case_id: str
    method: str  # single_agent | multi_agent
    status: str  # completed | partial | failed
    duration_ms: int
    model_calls: int
    search_calls: int
    sources_by_id: dict[str, str]  # source_id -> stored excerpt
    claims: list[EvalClaimItem] = field(default_factory=list)
    collected_sources: int | None = None
    accessible_sources: int | None = None
    answered_sub_questions: int = 0
    total_sub_questions: int = 0
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    quality_score: int | None = None
    # Altın standart: (iddia metni, beklenen karar) — veri setindeki insan açıklamalı referans iddialar
    gold_claims: list[tuple[str, str]] = field(default_factory=list)
    error: str | None = None
    # Çok ajanlı sistem çelişkiyi açıkça işaretledi mi (CONFLICTING karar veya rapor çelişkisi)
    conflict_flagged: bool = False


@dataclass(slots=True)
class MethodMetrics:
    method: str
    total_cases: int
    completed_cases: int
    total_claims: int
    supported_claims: int
    citation_valid_count: int
    citation_total_count: int
    citation_validity_rate: str
    quote_match_count: int
    quote_checked_count: int
    quote_match_rate: str
    human_supported_count: int
    human_scored_count: int
    human_support_rate: str
    mean_duration_ms: float
    total_model_calls: int
    total_search_calls: int
    total_collected_sources: int = 0
    total_accessible_sources: int = 0
    rejected_claims: int = 0
    irrelevant_claims: int = 0
    irrelevant_rate: str = "Ölçülemedi"
    sub_question_coverage_rate: str = "Ölçülemedi"
    total_tokens_reported: int | None = None
    estimated_cost_usd_total: float | None = None
    # Genişletilmiş metrikler (altın standart iddialara göre otomatik ölçüm)
    asserted_claims: int = 0
    factual_accuracy_rate: str = "Ölçülemedi"
    citation_accuracy_rate: str = "Ölçülemedi"
    evidence_coverage_rate: str = "Ölçülemedi"
    unsupported_claim_rate: str = "Ölçülemedi"
    hallucination_rate: str = "Ölçülemedi"
    report_quality_mean: str = "Ölçülemedi"
    numeric: dict = field(default_factory=dict)  # grafikler için 0-1 oranları (None = ölçülemedi)
    reference: dict = field(default_factory=dict)  # K12 referans tabanlı puanlama (yalnızca K12 veri setinde)


def _ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator > 0 else None


_STOPWORDS = {"the", "and", "for", "with", "bir", "ve", "ile", "için", "olan", "olarak", "bu", "da", "de"}


def claim_similarity(a: str, b: str) -> float:
    import re

    ta = {w for w in re.findall(r"\w+", a.lower()) if (len(w) >= 3 or w.isdigit()) and w not in _STOPWORDS}
    tb = {w for w in re.findall(r"\w+", b.lower()) if (len(w) >= 3 or w.isdigit()) and w not in _STOPWORDS}
    if not ta or not tb:
        return 0.0
    nums_a = {w for w in ta if w.isdigit()}
    nums_b = {w for w in tb if w.isdigit()}
    if nums_a and nums_b and not (nums_a & nums_b):
        return 0.0  # farklı sayılar içeren iddialar aynı olgu değildir
    return len(ta & tb) / min(len(ta), len(tb))


def match_gold(statement: str, gold: list[tuple[str, str]], threshold: float = 0.5) -> str | None:
    """İddiaya en çok benzeyen altın iddianın beklenen kararını döndürür (eşik altındaysa None)."""
    best, best_score = None, 0.0
    for text, verdict in gold:
        score = claim_similarity(statement, text)
        if score > best_score:
            best, best_score = verdict, score
    return best if best_score >= threshold else None


def _format_rate(numerator: int, denominator: int) -> str:
    if denominator <= 0:
        return "Ölçülemedi"
    return f"{numerator / denominator:.1%} ({numerator}/{denominator})"


def evaluate_method_runs(
    method: str,
    runs: list[EvalRunRecord],
) -> MethodMetrics:
    """Bölüm 11 deney ölçütlerini ve ek QA metriklerini hesaplar; başarısız koşumların taslağını puana katmaz."""
    from p04_research.verification_rules import quote_matches_source

    completed = [r for r in runs if r.status in ("completed", "partial")]
    total_claims = 0
    supported_claims = 0
    rejected_claims = 0
    irrelevant_claims = 0
    cit_valid = 0
    cit_total = 0
    q_match = 0
    q_checked = 0
    h_supp = 0
    h_scored = 0
    sq_ans = 0
    sq_tot = 0
    col_sources = 0
    acc_sources = 0
    tok_sum: int | None = None
    cost_sum: float | None = None

    for r in completed:
        col_sources += len(r.sources_by_id) if r.collected_sources is None else r.collected_sources
        acc_sources += len(r.sources_by_id) if r.accessible_sources is None else r.accessible_sources
        sq_ans += r.answered_sub_questions
        sq_tot += r.total_sub_questions
        if r.total_tokens is not None:
            tok_sum = (tok_sum or 0) + r.total_tokens
        if r.estimated_cost_usd is not None:
            cost_sum = round((cost_sum or 0.0) + r.estimated_cost_usd, 6)

        for c in r.claims:
            total_claims += 1
            if c.verdict == "supported":
                supported_claims += 1
            elif c.verdict == "irrelevant":
                irrelevant_claims += 1
                rejected_claims += 1
            else:
                rejected_claims += 1

            for sid in c.cited_source_ids:
                cit_total += 1
                if sid in r.sources_by_id:
                    cit_valid += 1

            if c.quoted_text or c.verdict == "supported":
                q_checked += 1
                src_txt = r.sources_by_id.get(c.quoted_source_id, "")
                if c.quoted_text and src_txt and quote_matches_source(c.quoted_text, src_txt):
                    q_match += 1

            if c.human_supported is not None:
                h_scored += 1
                if c.human_supported:
                    h_supp += 1

    mean_dur = sum(r.duration_ms for r in runs) / len(runs) if runs else 0.0

    asserted = acc_ok = acc_den = cite_ok = unsupported = halluc = 0
    gold_supported = gold_covered = 0
    quality_scores: list[int] = []
    for r in completed:
        all_text = " ".join(r.sources_by_id.values())
        if r.quality_score is not None:
            quality_scores.append(r.quality_score)
        gold = r.gold_claims
        gold_sup = [g for g in gold if g[1] == "supported"]
        gold_supported += len(gold_sup)
        asserted_claims = [c for c in r.claims if c.asserted]
        for g_text, _ in gold_sup:
            if any(claim_similarity(c.statement, g_text) >= 0.5 for c in asserted_claims):
                gold_covered += 1
        for c in asserted_claims:
            asserted += 1
            src_txt = r.sources_by_id.get(c.quoted_source_id, "")
            quote_ok = bool(c.quoted_text and src_txt and quote_matches_source(c.quoted_text, src_txt))
            if quote_ok and c.quoted_source_id in c.cited_source_ids:
                cite_ok += 1
            if not (c.quoted_text and quote_matches_source(c.quoted_text, all_text)):
                halluc += 1  # alıntı sağlanan hiçbir kaynakta yok: uydurulmuş kanıt
            expected = match_gold(c.statement, gold) if gold else None
            if not quote_ok or (expected is not None and expected != "supported"):
                unsupported += 1
            if gold:
                acc_den += 1
                if expected == "supported" and quote_ok:
                    acc_ok += 1

    return MethodMetrics(
        method=method,
        total_cases=len(runs),
        completed_cases=len(completed),
        total_claims=total_claims,
        supported_claims=supported_claims,
        citation_valid_count=cit_valid,
        citation_total_count=cit_total,
        citation_validity_rate=_format_rate(cit_valid, cit_total),
        quote_match_count=q_match,
        quote_checked_count=q_checked,
        quote_match_rate=_format_rate(q_match, q_checked),
        human_supported_count=h_supp,
        human_scored_count=h_scored,
        human_support_rate=_format_rate(h_supp, h_scored),
        mean_duration_ms=round(mean_dur, 1),
        total_model_calls=sum(r.model_calls for r in runs),
        total_search_calls=sum(r.search_calls for r in runs),
        total_collected_sources=col_sources,
        total_accessible_sources=acc_sources,
        rejected_claims=rejected_claims,
        irrelevant_claims=irrelevant_claims,
        irrelevant_rate=_format_rate(irrelevant_claims, total_claims),
        sub_question_coverage_rate=_format_rate(sq_ans, sq_tot),
        total_tokens_reported=tok_sum,
        estimated_cost_usd_total=cost_sum,
        asserted_claims=asserted,
        factual_accuracy_rate=_format_rate(acc_ok, acc_den),
        citation_accuracy_rate=_format_rate(cite_ok, asserted),
        evidence_coverage_rate=_format_rate(gold_covered, gold_supported),
        unsupported_claim_rate=_format_rate(unsupported, asserted),
        hallucination_rate=_format_rate(halluc, asserted),
        report_quality_mean=(f"{sum(quality_scores) / len(quality_scores):.1f}/100" if quality_scores else "Ölçülemedi"),
        numeric={
            "factual_accuracy": _ratio(acc_ok, acc_den),
            "citation_accuracy": _ratio(cite_ok, asserted),
            "evidence_coverage": _ratio(gold_covered, gold_supported),
            "research_completeness": _ratio(sq_ans, sq_tot),
            "unsupported_claim_rate": _ratio(unsupported, asserted),
            "hallucination_rate": _ratio(halluc, asserted),
            "report_quality": round(sum(quality_scores) / len(quality_scores) / 100, 4) if quality_scores else None,
            "mean_duration_ms": round(mean_dur, 1),
            "total_tokens": tok_sum,
            "llm_calls": sum(r.model_calls for r in runs),
            "search_calls": sum(r.search_calls for r in runs),
            "human_support": _ratio(h_supp, h_scored),
        },
    )
