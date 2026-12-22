"""İddia durum etiketleri, destek grupları, çelişki analizi ve araştırma boşluğu tespiti.

Tümü deterministiktir ve yalnızca kayıtlı doğrulama sonuçlarına, birebir alıntılara ve kaynak üst verisine
dayanır; bu nedenle EVREN, Yerel LLM, yerel yedek ve demo modunda aynı biçimde çalışır.

- Kaynak güvenilirliği (``credibility_score``) ile iddia doğruluğu (alıntı eşleşmesi + denetçi kararı) ayrı
  eksenlerde raporlanır; güvenilir bir kaynak, iddiayı desteklemeyen bir alıntıyı "doğru" yapmaz.
- Araştırma boşlukları "incelenen kaynaklar içindeki" boşluklardır; literatürde kesin boşluk iddiası yapılmaz.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

from p04_research.models import (
    ClaimRecord,
    ClaimStatusItem,
    ConflictAnalysisItem,
    ConflictComparisonItem,
    EvidenceChunk,
    EvidenceRole,
    ResearchGapItem,
    SourceCategory,
    SourceRecord,
    SubQuestion,
    SubQuestionStatus,
    SupportGroup,
    VerdictStatus,
    VerificationRecord,
)
from p04_research.verification_rules import normalize_whitespace_nfc, quote_matches_source

_GUARDRAIL_GAP_NOISE_RE = re.compile(
    r"(?:programatik\s+kanıt\s+denetimi|programmatic\s+(?:guardrail|check)|"
    r"kayıtlı\s+kaynakta\s+birebir\s+ve\s+tam\s+alıntı\s+bulunamadı|"
    r"no\s+complete\s+verbatim\s+quote\s+verified|"
    r"denetçi\s+bu\s+iddia\s+için\s+karar\s+üretmedi|"
    r"verifier\s+produced\s+no\s+decision|"
    r"kesme\s+sınırında\s+yarım\s+kaldığı|"
    r"truncation\s+boundary)",
    re.IGNORECASE,
)

_STOP = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "has", "have", "been", "its",
    "bir", "ve", "ile", "için", "olan", "olarak", "bu", "da", "de", "ise", "gibi", "daha", "çok", "en",
}
STATUS_LABELS = {
    "tr": {"verified": "Doğrulandı", "partially_supported": "Kısmen destekleniyor",
           "unsupported": "Desteklenmiyor", "conflicting": "Çelişkili"},
    "en": {"verified": "Verified", "partially_supported": "Partially Supported",
           "unsupported": "Unsupported", "conflicting": "Conflicting"},
}


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", normalize_whitespace_nfc(text).lower())
            if (len(w) >= 3 or w.isdigit()) and w not in _STOP}


def quote_claim_overlap(statement: str, quotes: list[str]) -> float:
    """İddia terimlerinin destekleyici alıntılarda geçme oranı (0-1)."""
    claim_terms = _tokens(statement)
    if not claim_terms:
        return 0.0
    quote_terms: set[str] = set()
    for quote in quotes:
        quote_terms |= _tokens(quote)
    # Sayılar iddia ile alıntıda aynı olmalı: sayısal terimler iki kat ağırlıklı
    nums = {t for t in claim_terms if t.isdigit()}
    score = sum(2 if (t in nums and t in quote_terms) else (1 if t in quote_terms else 0) for t in claim_terms)
    return round(score / (len(claim_terms) + len(nums)), 3)


def compute_claim_statuses(
    claims: list[ClaimRecord],
    verifications: list[VerificationRecord],
    sources: list[SourceRecord],
    chunks: list[EvidenceChunk],
    language: str,
) -> list[ClaimStatusItem]:
    final = {v.claim_id: v for v in verifications if v.is_final}
    src_by_id = {s.source_id: s for s in sources}
    chunk_by_id = {c.chunk_id: c for c in chunks}
    tr = language == "tr"
    items: list[ClaimStatusItem] = []
    for claim in claims:
        ver = final.get(claim.claim_id)
        if ver is None:
            continue
        supporting = [e for e in ver.evidence_items if e.role == EvidenceRole.SUPPORTING]
        opposing = [e for e in ver.evidence_items if e.role in (EvidenceRole.CONTRADICTING, EvidenceRole.CONFLICTING)]
        verbatim = [e for e in supporting if e.chunk_id in chunk_by_id
                    and quote_matches_source(e.quote, chunk_by_id[e.chunk_id].excerpt_text)]
        overlap = quote_claim_overlap(claim.statement, [e.quote for e in verbatim])
        source_ids = list(dict.fromkeys(e.source_id for e in ver.evidence_items if e.source_id in src_by_id))
        creds = [src_by_id[sid].credibility_score for sid in source_ids]
        reasons: list[str] = []
        if ver.verdict == VerdictStatus.CONFLICTING or (supporting and opposing):
            status = "conflicting"
            reasons.append("Kaynaklar iddiayı hem destekliyor hem çürütüyor." if tr
                           else "Sources both support and contradict the claim.")
        elif ver.verdict == VerdictStatus.SUPPORTED and verbatim:
            weak = []
            if overlap < 0.5:
                weak.append(f"İddia ile alıntı arasındaki terim örtüşmesi düşük ({overlap:.2f})." if tr
                            else f"Low term overlap between claim and quote ({overlap:.2f}).")
            if ver.single_source_warning:
                weak.append("Yalnızca tek bağımsız kaynak destekliyor." if tr else "Supported by a single independent source.")
            if ver.causation_warning:
                weak.append("Nedensellik kanıtlanmamış; yalnızca ilişki raporlanıyor." if tr
                            else "Causation not established; only association reported.")
            status = "partially_supported" if weak else "verified"
            reasons.extend(weak or ["Birebir alıntı kaynak metninde bulundu ve denetçi destekledi." if tr
                                    else "Verbatim quote found in source text and the verifier supported it."])
        elif ver.verdict == VerdictStatus.SUPPORTED:
            status = "unsupported"
            reasons.append("Destekleyici alıntı kaynak metninde birebir bulunamadı." if tr
                           else "Supporting quote was not found verbatim in the source text.")
        elif ver.verdict == VerdictStatus.CONTRADICTED:
            status = "unsupported"
            reasons.append("Kaynak iddiayı çürütüyor." if tr else "The source contradicts the claim.")
        else:
            status = "unsupported"
            reasons.append((ver.missing_info or ver.rationale or "").strip()[:240]
                           or ("Yeterli kanıt yok." if tr else "Insufficient evidence."))
        items.append(ClaimStatusItem(
            claim_id=claim.claim_id, statement=claim.statement, status=status, verdict=ver.verdict.value,
            quote_match=overlap, quote_found_verbatim=bool(verbatim), source_ids=source_ids,
            source_credibility=round(sum(creds) / len(creds), 2) if creds else None, reasons=reasons,
        ))
    return items


def build_support_groups(
    claims: list[ClaimRecord], statuses: list[ClaimStatusItem], language: str,
) -> list[SupportGroup]:
    """Aynı alt sorudaki, birbirine benzeyen destekli iddiaları gruplar (birbirini destekleyen çalışmalar)."""
    status_by_id = {s.claim_id: s for s in statuses}
    groups: list[SupportGroup] = []
    by_sq: dict[str, list[ClaimRecord]] = {}
    for claim in claims:
        st = status_by_id.get(claim.claim_id)
        if st and st.status in ("verified", "partially_supported"):
            by_sq.setdefault(claim.sq_id, []).append(claim)
    for sq_id, sq_claims in by_sq.items():
        clusters: list[list[ClaimRecord]] = []
        for claim in sq_claims:
            toks = _tokens(claim.statement)
            for cluster in clusters:
                ref = _tokens(cluster[0].statement)
                if toks and ref and len(toks & ref) / len(toks | ref) >= 0.3:
                    cluster.append(claim)
                    break
            else:
                clusters.append([claim])
        for cluster in clusters:
            src_ids = list(dict.fromkeys(sid for c in cluster for sid in status_by_id[c.claim_id].source_ids))
            theme = cluster[0].statement
            groups.append(SupportGroup(
                group_id=f"G{len(groups) + 1}", sq_id=sq_id, theme=theme[:220] + ("…" if len(theme) > 220 else ""),
                claim_ids=[c.claim_id for c in cluster], source_ids=src_ids,
            ))
    return groups


def _year_of(src: SourceRecord) -> int | None:
    if src.academic and src.academic.year:
        return src.academic.year
    match = re.match(r"(\d{4})", src.published_date or "")
    return int(match.group(1)) if match else None


def explain_conflict_causes(side_a: list[SourceRecord], side_b: list[SourceRecord], language: str) -> tuple[list[str], str]:
    """Çelişkinin olası nedenlerini YALNIZCA kaynak üst verisindeki farklardan türetir."""
    tr = language == "tr"
    causes: list[str] = []
    years_a = sorted({y for s in side_a if (y := _year_of(s))})
    years_b = sorted({y for s in side_b if (y := _year_of(s))})
    if years_a and years_b and abs(max(years_a) - max(years_b)) >= 2:
        causes.append(
            f"Yayın tarihleri farklı ({', '.join(map(str, years_a))} / {', '.join(map(str, years_b))}); veriler farklı dönemlere ait olabilir."
            if tr else
            f"Different publication years ({', '.join(map(str, years_a))} vs {', '.join(map(str, years_b))}); data may reflect different periods."
        )
    types_a = {s.source_type.value for s in side_a}
    types_b = {s.source_type.value for s in side_b}
    if types_a and types_b and types_a != types_b:
        causes.append(
            "Kaynak türleri farklı (ör. hakemli yayın / ön baskı / haber); yöntem ve inceleme düzeyi farklılaşabilir."
            if tr else
            "Different source types (e.g. peer-reviewed / preprint / news); methods and review rigor may differ."
        )
    scopes = {s.academic.content_scope for s in [*side_a, *side_b] if s.academic}
    if "abstract_only" in scopes:
        causes.append(
            "En az bir taraf yalnızca makale özetine dayanıyor; tam metindeki koşullar görülemedi."
            if tr else "At least one side relies only on an abstract; conditions in the full text could not be checked."
        )
    cats = {s.source_category.value for s in [*side_a, *side_b]}
    if len(cats) > 1:
        causes.append(
            "Akademik kaynaklar ile web/yüklenen belge kaynakları karşılaştırılıyor; ölçüm tanımları farklı olabilir."
            if tr else "Academic sources are compared with web/uploaded sources; measurement definitions may differ."
        )
    basis = (
        "Nedenler yalnızca kaynak üst verisindeki (yıl, tür, içerik kapsamı) farklardan çıkarılmıştır; kesin neden değildir."
        if tr else "Causes are derived only from source metadata differences (year, type, content scope); they are not definitive."
    )
    if not causes:
        causes.append(
            "Üst veride belirgin bir fark yok; çelişkinin nedeni mevcut kanıtla belirlenemiyor."
            if tr else "No clear metadata difference; the cause cannot be determined from the available evidence."
        )
    return causes, basis


def build_conflict_analysis(
    conflicts: list[ConflictComparisonItem],
    statuses: list[ClaimStatusItem],
    verifications: list[VerificationRecord],
    sources: list[SourceRecord],
    language: str,
) -> list[ConflictAnalysisItem]:
    src_by_id = {s.source_id: s for s in sources}
    final = {v.claim_id: v for v in verifications if v.is_final}
    items: list[ConflictAnalysisItem] = []
    seen: set[str] = set()
    for conflict in conflicts:
        a = [src_by_id[conflict.side_a.source_id]] if conflict.side_a.source_id in src_by_id else []
        b = [src_by_id[conflict.side_b.source_id]] if conflict.side_b.source_id in src_by_id else []
        causes, basis = explain_conflict_causes(a, b, language)
        items.append(ConflictAnalysisItem(
            conflict_id=f"K{len(items) + 1}", sq_id=conflict.sq_id, claim_ids=[conflict.claim_id],
            summary=conflict.statement, side_a_source_ids=[s.source_id for s in a],
            side_b_source_ids=[s.source_id for s in b], side_a_quote=conflict.side_a.quote,
            side_b_quote=conflict.side_b.quote, possible_causes=causes, cause_basis=basis,
        ))
        seen.add(conflict.claim_id)
    for st in statuses:
        if st.status != "conflicting" or st.claim_id in seen:
            continue
        ver = final.get(st.claim_id)
        if ver is None:
            continue
        sup = [e for e in ver.evidence_items if e.role == EvidenceRole.SUPPORTING and e.source_id in src_by_id]
        opp = [e for e in ver.evidence_items if e.role != EvidenceRole.SUPPORTING and e.role != EvidenceRole.CONTEXT
               and e.source_id in src_by_id]
        if not sup or not opp:
            continue
        causes, basis = explain_conflict_causes(
            [src_by_id[e.source_id] for e in sup], [src_by_id[e.source_id] for e in opp], language)
        items.append(ConflictAnalysisItem(
            conflict_id=f"K{len(items) + 1}", sq_id="", claim_ids=[st.claim_id], summary=st.statement,
            side_a_source_ids=list(dict.fromkeys(e.source_id for e in sup)),
            side_b_source_ids=list(dict.fromkeys(e.source_id for e in opp)),
            side_a_quote=sup[0].quote, side_b_quote=opp[0].quote, possible_causes=causes, cause_basis=basis,
        ))
    return items


def detect_research_gaps(
    sub_questions: list[SubQuestion],
    statuses: list[ClaimStatusItem],
    verifications: list[VerificationRecord],
    conflicts: list[ConflictAnalysisItem],
    sources: list[SourceRecord],
    language: str,
) -> tuple[list[ResearchGapItem], list[str], str]:
    """İncelenen kaynaklardaki olası boşlukları ve gelecekte araştırılabilecek soruları üretir."""
    tr = language == "tr"
    gaps: list[ResearchGapItem] = []
    questions: list[str] = []

    def add(desc: str, basis: str, strength: str, sq_ids=(), src_ids=(), question: str = "") -> None:
        gaps.append(ResearchGapItem(
            gap_id=f"B{len(gaps) + 1}", description=desc, basis=basis, evidence_strength=strength,
            related_sq_ids=list(dict.fromkeys(sq_ids)), related_source_ids=list(dict.fromkeys(src_ids)),
            suggested_question=question,
        ))
        if question and question not in questions:
            questions.append(question)

    for sq in sub_questions:
        if sq.status == SubQuestionStatus.UNANSWERED:
            add(("İncelenen kaynaklarda bu alt soruyu yanıtlayan doğrulanmış kanıt bulunamadı: " if tr
                 else "No verified evidence answering this sub-question was found in the reviewed sources: ") + sq.text,
                "unanswered_sub_question", "moderate", [sq.sq_id], question=sq.text)
        elif sq.status == SubQuestionStatus.PARTIALLY_ANSWERED:
            add(("Alt soru yalnızca kısmen yanıtlanabildi: " if tr else "Sub-question only partially answered: ") + sq.text,
                "insufficient_evidence", "weak", [sq.sq_id], question=sq.text)
    final = [v for v in verifications if v.is_final]
    seen_missing: set[str] = set()
    for ver in final:
        if ver.verdict == VerdictStatus.INSUFFICIENT and ver.missing_info:
            info = ver.missing_info.strip().rstrip(".")
            if not info or _GUARDRAIL_GAP_NOISE_RE.search(info) or _GUARDRAIL_GAP_NOISE_RE.search(ver.rationale or ""):
                continue
            key = info.lower()
            if key in seen_missing:
                continue
            seen_missing.add(key)
            q_cand = (
                info if info.endswith("?")
                else (f"{info} konusunda hangi birincil kanıtlar mevcut?" if tr
                      else f"What primary evidence exists regarding {info}?")
            )
            add(("Eksik kanıt: " if tr else "Missing evidence: ") + info, "insufficient_evidence", "weak",
                question=q_cand)
    single = [s for s in statuses if s.status == "partially_supported"
              and any("tek bağımsız" in r or "single independent" in r for r in s.reasons)]
    if single:
        add(("Bazı bulgular yalnızca tek bir bağımsız kaynağa dayanıyor; bağımsız tekrar (replikasyon) kanıtı görülmedi."
             if tr else "Some findings rest on a single independent source; no independent replication was observed."),
            "single_source", "weak", src_ids=[sid for s in single for sid in s.source_ids])
    for conflict in conflicts:
        add(("Çözülmemiş çelişki: " if tr else "Unresolved conflict: ") + conflict.summary[:200],
            "conflict_unresolved", "moderate", [conflict.sq_id] if conflict.sq_id else [],
            [*conflict.side_a_source_ids, *conflict.side_b_source_ids],
            question=(f"Hangi koşullar bu çelişkili sonuçları açıklıyor: {conflict.summary[:140]}?" if tr
                      else f"Which conditions explain the conflicting results on: {conflict.summary[:140]}?"))
    academic = [s for s in sources if s.source_category == SourceCategory.ACADEMIC and not s.exclusion_reason
                and not s.duplicate_of_source_id]
    if academic:
        years = [y for s in academic if (y := _year_of(s))]
        current = datetime.now(UTC).year
        if years and max(years) <= current - 3:
            add((f"İncelenen akademik kaynakların en yenisi {max(years)} yılına ait; son yıllara ait çalışma incelenmedi."
                 if tr else f"The newest reviewed academic source is from {max(years)}; recent studies were not reviewed."),
                "coverage", "weak", src_ids=[s.source_id for s in academic])
        if all(s.academic and s.academic.content_scope == "abstract_only" for s in academic):
            add(("Akademik kaynakların tamamı yalnızca özet düzeyinde incelendi; tam metin bulguları doğrulanamadı."
                 if tr else "All academic sources were reviewed at abstract level only; full-text findings were not verified."),
                "coverage", "weak", src_ids=[s.source_id for s in academic])
    usable = len([s for s in sources if not s.exclusion_reason and not s.duplicate_of_source_id])
    note = (
        f"Bu boşluklar yalnızca incelenen {usable} kaynak içinde tespit edilmiştir; literatürde kesin bir araştırma "
        "boşluğu olduğu anlamına gelmez. Daha kapsamlı bir tarama gerekir."
        if tr else
        f"These gaps were identified only within the {usable} reviewed sources; they do not establish a definitive gap "
        "in the literature. A broader search is required."
    )
    if not gaps:
        note = (
            "İncelenen kaynaklarda belirgin bir boşluk sinyali yok; ancak bu, literatürde boşluk olmadığı anlamına gelmez."
            if tr else "No clear gap signal in the reviewed sources; this does not mean the literature has no gaps."
        ) + " " + note
    return gaps, questions[:8], note


def attach_evidence_analysis(report, claims, verifications, sources, chunks, sub_questions, language: str) -> None:
    """Rapora iddia durumlarını, destek gruplarını, çelişki analizini ve araştırma boşluklarını ekler."""
    statuses = compute_claim_statuses(claims, verifications, sources, chunks, language)
    report.claim_statuses = statuses
    report.support_groups = build_support_groups(claims, statuses, language)
    report.conflict_analysis = build_conflict_analysis(report.conflicts, statuses, verifications, sources, language)
    gaps, questions, note = detect_research_gaps(
        sub_questions, statuses, verifications, report.conflict_analysis, sources, language)
    report.research_gaps = gaps
    report.future_questions = questions
    report.gap_evidence_note = note
