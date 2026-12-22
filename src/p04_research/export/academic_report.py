"""Akademik rapor: akıcı tematik sentez, birebir eşleşen APA/IEEE atıflar, Ek (Appendix) kanıt günlüğü ve PDF/DOCX/MD çıktısı.

Ana metin yapısı:
1. Executive Summary (Yönetici Özeti) — 1 bütünlüklü paragraf
2. Key Findings (Temel Bulgular) — en kritik 4-5 doğrulanmış bulgu maddesi
3. Introduction & Research Methodology (Giriş ve Araştırma Yöntemi) — tutarlı kaynak ve ajan sayıları
4..N. Tematik Ana Bölümler (2-3 mantıksal tema başlığı, akıcı akademik paragraflar; ham SQ1/C1 kartları yok)
   (+ varsa Comparative Analysis / Karşılaştırmalı Analiz tablosu)
N+1. Conclusion (Sonuç) — tüm bulguları bütünleştiren kapanış paragrafı
N+2. Limitations and Research Gaps (Sınırlılıklar ve Araştırma Boşlukları) — yazılımsal guardrail mesajlarından arınmış bilimsel/kapsam kısıtları ve açık araştırma soruları
N+3. References (Kaynakça) — metin içi atıflarla 1'e 1 eşleşen APA 7 veya IEEE listesi
Appendix: Evidence & Verification Log (Ek: Kanıt ve Doğrulama Günlüğü) — Kanıt ve Kapsam Tablosu + C1..Cn doğrulama ve alıntı kartları
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from p04_research.export.markdown_export import (
    clean_publisher_name,
    clean_report_prose,
    clean_report_title,
    format_source_display_name,
)
from p04_research.models import RunBundle, RunMode, SourceCategory, SourceRecord
from p04_research.providers.live_extractive import (
    build_structured_academic_narrative,
    is_guardrail_noise,
)

_CITE_RE = re.compile(r"\[(S\d+)\]")
_MULTI_CITE_RE = re.compile(r"\[(S\d+)\](?:[\s,;]*\[(S\d+)\])*")
_SINGLE_TAG_RE = re.compile(r"\[(S\d+)\]")

HEADINGS = {
    "tr": {
        "executive_summary": "Yönetici Özeti",
        "key_findings": "Temel Bulgular",
        "methodology": "Giriş ve Araştırma Yöntemi",
        "comparative": "Karşılaştırmalı Analiz",
        "conclusion": "Sonuç",
        "limitations_gaps": "Sınırlılıklar ve Araştırma Boşlukları",
        "references": "Kaynakça",
        "appendix": "Ek: Kanıt ve Doğrulama Günlüğü",
        "evidence_table": "Kanıt ve Kapsam Tablosu",
    },
    "en": {
        "executive_summary": "Executive Summary",
        "key_findings": "Key Findings",
        "methodology": "Introduction & Research Methodology",
        "comparative": "Comparative Analysis",
        "conclusion": "Conclusion",
        "limitations_gaps": "Limitations and Research Gaps",
        "references": "References",
        "appendix": "Appendix: Evidence & Verification Log",
        "evidence_table": "Evidence and Coverage Table",
    },
}
STATUS_TEXT = {
    "tr": {"verified": "Doğrulandı", "partially_supported": "Kısmen destekleniyor", "conflicting": "Çelişkili", "unsupported": "Doğrulanmadı"},
    "en": {"verified": "Verified", "partially_supported": "Partially supported", "conflicting": "Conflicting", "unsupported": "Unverified"},
}
AGENT_NAMES = {
    "tr": {"web": "Web", "academic": "Akademik", "technical": "Teknik", "evidence": "Kanıt", "documents": "Belge (RAG)"},
    "en": {"web": "Web", "academic": "Academic", "technical": "Technical", "evidence": "Evidence", "documents": "Document (RAG)"},
}


@dataclass(slots=True)
class Section:
    key: str
    heading: str
    paragraphs: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    table: list[list[str]] | None = None


# --- Kanonik Yazar / Kurum ve Kaynakça Biçimleri ---------------------------------------


def _authors_apa(authors: list[str]) -> str:
    def fmt(name: str) -> str:
        parts = name.replace(",", " ").split()
        if len(parts) < 2:
            return name
        initials = " ".join(f"{p[0]}." for p in parts[:-1] if p)
        return f"{parts[-1]}, {initials}"

    names = [fmt(a) for a in authors if a.strip()]
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) <= 20:
        return ", ".join(names[:-1]) + ", & " + names[-1]
    return ", ".join(names[:19]) + ", … " + names[-1]


def _authors_ieee(authors: list[str]) -> str:
    def fmt(name: str) -> str:
        parts = name.replace(",", " ").split()
        if len(parts) < 2:
            return name
        return " ".join(f"{p[0]}." for p in parts[:-1] if p) + " " + parts[-1]

    names = [fmt(a) for a in authors if a.strip()]
    if len(names) > 6:
        return ", ".join(names[:6]) + ", et al."
    if len(names) <= 2:
        return " and ".join(names)
    return ", ".join(names[:-1]) + ", and " + names[-1]


def _year(src: SourceRecord, language: str | None = None) -> str:
    if src.academic and src.academic.year:
        return str(src.academic.year)
    match = re.match(r"(\d{4})", src.published_date or "")
    return match.group(1) if match else ("t.y." if (language or src.language) == "tr" else "n.d.")


def _dot(text: str) -> str:
    """Cümle sonu noktası ekler; 'n.d.' gibi noktayla biten değerlerde çift nokta oluşmaz."""
    return text if text.endswith(".") else text + "."


def _canonical_web_author_and_publisher(src: SourceRecord) -> tuple[str, str, str]:
    """Metin içi atıf ve Kaynakça satır başı için BİREBİR AYNI yazar/kurum adını döndürür: (author_key, publisher, clean_title)."""
    # Başlık soneklerinden yanıltıcı haber etiketi ("Son Dakika Haberleri") türetmemek için title="" ile yayıncı temizlenir
    pub = clean_publisher_name(src.publisher, title="", url=src.url)
    host = (urlparse(src.url).hostname or "").removeprefix("www.")
    if not pub:
        pub = host or "Source"
    clean_t, _ = format_source_display_name(src.title, pub, src.url)
    raw_author = (src.author or "").strip()
    if raw_author:
        first_author = raw_author.split(",")[0].strip()
        return first_author, pub, clean_t
    return pub, pub, clean_t


def _inline_apa_author(src: SourceRecord) -> str:
    """APA metin içi atıfta görünecek yazar/kurum adı (Kaynakça satır başıyla birebir uyumlu)."""
    meta = src.academic
    if src.source_category == SourceCategory.UPLOADED_DOCUMENT and meta:
        return meta.title or src.publisher or "Document"
    if meta and meta.authors:
        surnames = [a.replace(",", " ").split()[-1] for a in meta.authors if a.strip()]
        if len(surnames) == 1:
            return surnames[0]
        if len(surnames) == 2:
            return f"{surnames[0]} & {surnames[1]}"
        if len(surnames) > 2:
            return f"{surnames[0]} et al."
    if meta and (meta.doi or meta.venue):
        return (meta.title or src.title)[:42].rstrip()
    author_key, _, _ = _canonical_web_author_and_publisher(src)
    return author_key


def _disambiguated_years(refs: list[SourceRecord], language: str) -> dict[str, str]:
    """Aynı APA yazar+yıl anahtarını paylaşan farklı kaynaklara 2025a/2025b (veya t.y.-a/t.y.-b) eki verir."""
    groups: dict[tuple[str, str], list[str]] = {}
    for src in refs:
        key = (_inline_apa_author(src).casefold(), _year(src, language))
        groups.setdefault(key, []).append(src.source_id)
    out: dict[str, str] = {}
    for (_, yr), sids in groups.items():
        if len(sids) == 1:
            out[sids[0]] = yr
        else:
            for idx, sid in enumerate(sids):
                suffix = chr(ord("a") + (idx % 26))
                sep = "-" if not yr[:1].isdigit() else ""
                out[sid] = f"{yr}{sep}{suffix}"
    return out


def format_reference(
    src: SourceRecord,
    style: str,
    number: int,
    language: str,
    year_label: str | None = None,
) -> str:
    """Kaynak kaydını APA 7 veya IEEE biçiminde yazar; metin içi atıf anahtarıyla birebir eşleşir."""
    meta = src.academic
    accessed = (src.retrieved_at or "")[:10]
    nd = "t.y." if language == "tr" else "n.d."
    yr = year_label or _year(src, language)

    if src.source_category == SourceCategory.UPLOADED_DOCUMENT and meta:
        doc_title = meta.title or src.publisher
        page = f", p. {meta.page_number}" if meta.page_number else ""
        if style == "ieee":
            return f'[{number}] "{doc_title}," user-uploaded document ({src.publisher}){page}.'
        return f"{doc_title}. ({yr}). [User-uploaded document: {src.publisher}{page}]."

    if meta and (meta.authors or meta.doi or meta.venue):
        authors = meta.authors
        venue = meta.venue
        doi_or_url = f"https://doi.org/{meta.doi}" if meta.doi else (meta.url or src.url)
        paper_title = meta.title or src.title
        if style == "ieee":
            parts = [f"[{number}]"]
            if authors:
                parts.append(_authors_ieee(authors) + ",")
            parts.append(f'"{paper_title},"')
            if venue:
                parts.append(f"{venue},")
            parts.append(_dot(str(meta.year or nd)))
            if meta.doi:
                parts.append(f"doi: {meta.doi}.")
            elif doi_or_url:
                parts.append(f"[Online]. Available: {doi_or_url}")
            return " ".join(parts)
        author_txt = _authors_apa(authors) or paper_title
        lead = f"{author_txt} ({yr}). " + (f"{paper_title}. " if authors else "")
        return lead + (f"*{venue}*. " if venue else "") + doi_or_url

    author_key, publisher, title = _canonical_web_author_and_publisher(src)
    if style == "ieee":
        author_lead = f"{_authors_ieee([src.author])}, " if src.author else f"{publisher}, "
        return (
            f'[{number}] {author_lead}"{title}," {_dot(src.published_date or nd)} '
            f"[Online]. Available: {src.url} (accessed {accessed})."
        )
    author_apa = _authors_apa([src.author]) if src.author else author_key
    retrieved = f"Erişim: {accessed}, " if language == "tr" else f"Retrieved {accessed}, from "
    pub_part = f"{publisher}. " if publisher.casefold() != author_apa.rstrip(".").casefold() else ""
    return f"{author_apa}. ({yr}). *{title}*. {pub_part}{retrieved}{src.url}"


def _collect_ordered_cited_sources(
    raw_sections: list[Section],
    bundle: RunBundle,
    comparison: dict | None = None,
) -> list[SourceRecord]:
    """Metinde ve Ek tablosunda gerçekten atıf yapılan kaynakları ilk geçiş sırasıyla toplar (Kaynakça ile 1'e 1)."""
    by_id = {s.source_id: s for s in bundle.sources}
    seen_ids: list[str] = []

    def _scan(text: str) -> None:
        for sid in _CITE_RE.findall(text or ""):
            if sid in by_id and sid not in seen_ids:
                seen_ids.append(sid)

    for sec in raw_sections:
        for p in sec.paragraphs:
            _scan(p)
        for b in sec.bullets:
            _scan(b)
        for row in sec.table or []:
            for cell in row:
                _scan(str(cell))

    for row in (comparison or {}).get("rows", []):
        for sid in row.get("source_ids", []):
            if sid in by_id and sid not in seen_ids:
                seen_ids.append(sid)

    if not seen_ids and bundle.report:
        for b in bundle.report.bibliography:
            if b.source_id in by_id and b.source_id not in seen_ids:
                seen_ids.append(b.source_id)

    non_mock = [by_id[sid] for sid in seen_ids if not by_id[sid].is_mock]
    return non_mock or [by_id[sid] for sid in seen_ids]


def _make_reciter(
    style: str,
    order: dict[str, int],
    by_id: dict[str, SourceRecord],
    year_labels: dict[str, str],
    language: str,
):
    def cite_one(sid: str) -> str:
        if sid not in order:
            return ""
        if style == "ieee":
            return f"[{order[sid]}]"
        src = by_id[sid]
        return f"({_inline_apa_author(src)}, {year_labels.get(sid, _year(src, language))})"

    def recite(text: str) -> str:
        cleaned = clean_report_prose(text)

        def _replace_group(match: re.Match) -> str:
            sids = list(dict.fromkeys(s for s in _SINGLE_TAG_RE.findall(match.group(0)) if s in order))
            if not sids:
                return ""
            if style == "ieee":
                nums = sorted(order[s] for s in sids)
                return ", ".join(f"[{n}]" for n in nums)
            inner = "; ".join(
                f"{_inline_apa_author(by_id[s])}, {year_labels.get(s, _year(by_id[s], language))}"
                for s in sids
            )
            return f"({inner})"

        out = _MULTI_CITE_RE.sub(_replace_group, cleaned)
        out = re.sub(r"\s+([.,;:])", r"\1", out)
        return re.sub(r"\s{2,}", " ", out).strip()

    return cite_one, recite


# --- Rapor Bölümleri İnşası ------------------------------------------------------------


def build_sections(bundle: RunBundle, style: str = "apa", comparison: dict | None = None) -> list[Section]:
    rep = bundle.report
    m = bundle.metadata
    lang = m.language.value
    H = HEADINGS[lang]
    tr = lang == "tr"
    if rep is None:
        return [Section("executive_summary", H["executive_summary"], [m.error_message or "—"])]

    # Eski kayıtlı koşumlarda yeni tematik alanlar boşsa deterministik sentezle tamamla
    fallback_narrative = build_structured_academic_narrative(
        question=m.question,
        language=lang,
        research_mode=m.research_mode.value,
        sub_questions=rep.sub_questions,
        supported_findings=rep.supported_findings,
        conflicts=rep.conflicts,
        limitations=rep.limitations,
        sources=bundle.sources,
        short_answer=rep.short_answer,
    )
    exec_summary = (rep.executive_summary or "").strip() or fallback_narrative["executive_summary"]
    key_bullets = list(rep.key_finding_bullets) or list(fallback_narrative["key_finding_bullets"])
    thematic_sections = list(rep.thematic_sections) or list(fallback_narrative["thematic_sections"])
    conclusion_para = (rep.conclusion_paragraph or "").strip() or fallback_narrative["conclusion_paragraph"]
    domain_lims = [x for x in (rep.domain_limitations or fallback_narrative["domain_limitations"]) if not is_guardrail_noise(x)]

    draft_sections: list[Section] = []

    # 1. Executive Summary (Yönetici Özeti) — tek bütünlüklü paragraf (+ anahtar kavramlar varsa kısa satır)
    exec_paras = [exec_summary]
    if m.key_concepts:
        kw_label = "Anahtar kavramlar: " if tr else "Keywords: "
        exec_paras.append(kw_label + "; ".join(m.key_concepts))
    draft_sections.append(Section("executive_summary", H["executive_summary"], exec_paras))

    # 2. Key Findings (Temel Bulgular) — en kritik 4-5 bulgu
    if key_bullets:
        draft_sections.append(Section("key_findings", H["key_findings"], bullets=key_bullets[:5]))

    # 3. Introduction & Research Methodology (Giriş ve Araştırma Yöntemi) — tutarlı sayılar
    used_sources = [s for s in bundle.sources if not s.exclusion_reason and not s.duplicate_of_source_id]
    academic_used = [s for s in used_sources if s.source_category == SourceCategory.ACADEMIC]
    academic_collected = [s for s in bundle.sources if s.source_category == SourceCategory.ACADEMIC]
    counts = {cat: sum(1 for s in used_sources if s.source_category == cat) for cat in SourceCategory}
    excluded = sum(bool(s.exclusion_reason) for s in bundle.sources)
    duplicates = sum(bool(s.duplicate_of_source_id) for s in bundle.sources)
    engine = m.llm_engine or "—"

    intro_para = (
        f"{rep.research_purpose or m.question} "
        + (
            "Bu çalışma özgün bir laboratuvar veya saha deneyi değil; araştırma sorusunu alt boyutlara ayırarak "
            "toplanan kaynakları birebir alıntı düzeyinde doğrulayan ve tematik olarak sentezleyen kanıt temelli bir ikincil kaynak incelemesidir."
            if tr else
            "This study is not an original experiment; it is an evidence-based secondary-source synthesis that decomposes "
            "the research question, verifies claims against verbatim source excerpts, and integrates corroborated findings thematically."
        )
    )
    method_paras = [intro_para]
    if m.mode == RunMode.DEMO:
        method_paras.append(
            "Not: Bu rapor çevrimdışı kurgusal demo verisiyle üretilmiştir."
            if tr else "Note: This report was generated from offline fictional demo data."
        )

    plan_label = ("kullanıcı onaylı plan" if m.plan_origin == "user_approved" else "otomatik planlama") if tr else (
        "user-approved plan" if m.plan_origin == "user_approved" else "automatic planning"
    )
    acad_detail = ""
    if len(academic_collected) != counts[SourceCategory.ACADEMIC]:
        acad_detail = (
            f" (akademik toplanan: {len(academic_collected)}, uygunluk/erişim sonrası incelenen: {counts[SourceCategory.ACADEMIC]})"
            if tr else
            f" (academic collected: {len(academic_collected)}, reviewed after eligibility filtering: {counts[SourceCategory.ACADEMIC]})"
        )
    source_summary = (
        f"Araştırma kapsamı: {m.research_mode.value} ({plan_label}); dil modeli motoru: {engine} ({m.model_name}); "
        f"tarama tarihi: {m.started_at[:10]} ({m.search_calls} arama çağrısı, {m.model_calls} model çağrısı). "
        f"Toplam {len(bundle.sources)} kaynak kaydı toplanmış, {excluded} kayıt kapsam/erişim kriterleriyle dışlanmış ve "
        f"{duplicates} yinelenen kayıt ayrılmıştır. Analize dahil edilen {len(used_sources)} incelenen kaynağın dağılımı: "
        f"{counts[SourceCategory.WEB]} web, {counts[SourceCategory.ACADEMIC]} akademik{acad_detail} ve "
        f"{counts[SourceCategory.UPLOADED_DOCUMENT]} yüklenen belge parçasıdır."
        if tr else
        f"Research scope: {m.research_mode.value} ({plan_label}); language model engine: {engine} ({m.model_name}); "
        f"review date: {m.started_at[:10]} ({m.search_calls} search calls, {m.model_calls} model calls). "
        f"In total, {len(bundle.sources)} source records were collected, {excluded} were excluded by eligibility/access filters, "
        f"and {duplicates} duplicates were separated. The {len(used_sources)} reviewed sources comprise "
        f"{counts[SourceCategory.WEB]} web, {counts[SourceCategory.ACADEMIC]} academic{acad_detail}, and "
        f"{counts[SourceCategory.UPLOADED_DOCUMENT]} uploaded-document passages."
    )
    method_paras.append(source_summary)

    agents = [a for a in rep.agent_summary if a.status != "skipped"]
    if agents:
        names = AGENT_NAMES[lang]
        states = {"completed": "tamamlandı", "partial": "kısmi", "failed": "başarısız"} if tr else {}
        agent_parts: list[str] = []
        for a in agents:
            acc = a.sources_accepted
            if acc is None:
                acc = sum(
                    1 for s in used_sources
                    if s.found_by_agent == a.agent
                )
            st_lbl = states.get(a.status, a.status)
            if acc == a.sources_found:
                cnt_lbl = f"{acc} " + ("incelenen kaynak" if tr else "reviewed sources")
            else:
                cnt_lbl = (
                    f"{acc} incelenen / {a.sources_found} toplanan kaynak"
                    if tr else f"{acc} reviewed / {a.sources_found} collected sources"
                )
            agent_parts.append(f"{names.get(a.agent, a.agent)} ({st_lbl}, {cnt_lbl})")
        method_paras.append(("Çalışan uzman ajanlar: " if tr else "Active specialist agents: ") + "; ".join(agent_parts) + ".")

    if academic_used and any(s.academic and s.academic.content_scope == "abstract_only" for s in academic_used):
        method_paras.append(
            "Açık erişimli tam metnine ulaşılamayan akademik makalelerde doğrulama hakemli özet (abstract) metni üzerinden yürütülmüştür."
            if tr else
            "For academic papers without open-access full text, claim verification was conducted against the published abstract."
        )
    draft_sections.append(Section("methodology", H["methodology"], method_paras))

    # 4..N. Tematik Ana Bölümler (2-3 mantıksal tema; ham SQ1/C1 kartları olmadan akıcı paragraflar)
    if thematic_sections:
        for t_sec in thematic_sections:
            draft_sections.append(Section("theme", t_sec.heading, list(t_sec.paragraphs)))
    else:
        draft_sections.append(
            Section(
                "theme",
                "Bulguların Sentezi" if tr else "Synthesis of Findings",
                ["İncelenen kaynaklarda doğrulanmış bulgu saptanamamıştır." if tr else "No verified findings were established in the reviewed sources."],
            )
        )

    # Varsa Makale Karşılaştırma Tablosu
    if comparison and comparison.get("rows"):
        labels = comparison["labels"]
        cols = ["title", "year", "methodology", "dataset", "sample_size", "evaluation_metrics", "key_findings"]
        comp_table = [[labels[c] for c in cols]]
        for row in comparison["rows"]:
            comp_table.append([
                row["title"][:80],
                str(row["year"] or "—"),
                *(
                    (row["fields"][c]["value"] or ("—" if row["fields"][c]["status"] == "not_reported" else "?"))[:160]
                    for c in cols[2:]
                ),
            ])
        draft_sections.append(Section("comparative", H["comparative"], list(comparison.get("comparability_notes", [])), table=comp_table))

    # N+1. Conclusion (Sonuç) — bütüncül kapanış paragrafı
    draft_sections.append(Section("conclusion", H["conclusion"], [conclusion_para]))

    # N+2. Limitations and Research Gaps (Sınırlılıklar ve Araştırma Boşlukları)
    gap_bullets: list[str] = list(domain_lims)
    seen_gaps = {g.casefold() for g in gap_bullets}
    for g in rep.research_gaps:
        if is_guardrail_noise(g.description):
            continue
        desc = g.description.strip()
        if desc and desc.casefold() not in seen_gaps:
            seen_gaps.add(desc.casefold())
            gap_bullets.append(desc)
    for fq in rep.future_questions:
        if is_guardrail_noise(fq):
            continue
        label = ("Önerilen gelecek araştırma sorusu: " if tr else "Suggested future research question: ") + fq.strip()
        if label.casefold() not in seen_gaps:
            seen_gaps.add(label.casefold())
            gap_bullets.append(label)
    if m.llm_engine == "local_fallback":
        fb_note = (
            "Dil modeli servisi kullanılamadığı için kural tabanlı yerel çıkarım motoru kullanılmıştır; tematik sentez derinliği sınırlıdır."
            if tr else
            "Because the primary LLM service was unavailable, the rule-based local extraction engine was used; synthesis depth is bounded."
        )
        gap_bullets.insert(0, fb_note)
    if gap_bullets:
        gap_intro = [rep.gap_evidence_note] if rep.gap_evidence_note else []
        draft_sections.append(Section("limitations_gaps", H["limitations_gaps"], gap_intro, bullets=gap_bullets))

    # Appendix: Evidence & Verification Log (Kanıt ve Kapsam Tablosu + C1..Cn Doğrulama ve Alıntı Kartları)
    appendix_table: list[list[str]] | None = None
    if rep.sub_questions:
        appendix_table = [
            ["Alt soru", "Durum", "Bulgu", "Kaynak"] if tr else ["Sub-question", "Status", "Findings", "Sources"]
        ]
        for sq in rep.sub_questions:
            related = [f for f in rep.supported_findings if f.sq_id == sq.sq_id]
            sids = list(dict.fromkeys(sid for f in related for sid in f.citation_ids))
            cite_tags = ", ".join(f"[{sid}]" for sid in sids) or "—"
            appendix_table.append([f"{sq.sq_id}: {sq.text[:110]}", sq.status.value, str(len(related)), cite_tags])

    status_by_claim = {s.claim_id: s.status for s in rep.claim_statuses}
    appendix_bullets: list[str] = []
    for sq in rep.sub_questions:
        sq_findings = [f for f in rep.supported_findings if f.sq_id == sq.sq_id]
        appendix_bullets.append(
            f"{sq.sq_id} — {sq.text} ({len(sq_findings)} " + ("doğrulanmış bulgu)" if tr else "verified findings)")
        )
        if not sq_findings:
            appendix_bullets.append(
                "Bu alt soru için doğrulanmış doğrudan bulgu bulunamadı." if tr
                else "No directly verified finding was found for this sub-question."
            )
        for f in sq_findings:
            label = STATUS_TEXT[lang].get(status_by_claim.get(f.claim_id, "verified"), "")
            cites = " ".join(f"[{sid}]" for sid in f.citation_ids)
            detail = f"{f.claim_id}: {f.statement} {cites}".strip() + (f" [{label}]" if label else "")
            if f.rationale:
                detail += (" Denetim: " if tr else " Verification: ") + f.rationale
            supporting = next((q for q in f.quotes if q.source_id in f.citation_ids and q.quote), None)
            if supporting:
                quote = clean_report_prose(supporting.quote).replace('"', "”")[:340].rstrip()
                detail += (
                    f' Kanıt alıntısı: “{quote}” [{supporting.source_id}]'
                    if tr else f' Evidence excerpt: “{quote}” [{supporting.source_id}]'
                )
            appendix_bullets.append(detail)

    if not rep.sub_questions:
        for f in rep.supported_findings:
            cites = " ".join(f"[{sid}]" for sid in f.citation_ids)
            appendix_bullets.append(f"{f.claim_id}: {f.statement} {cites}".strip())

    if rep.limitations:
        appendix_bullets.append(
            "ELENEN / DOĞRULANAMAYAN İDDİALAR — Programatik ve Denetçi Kayıtları (0 doğrulanmış bulgu)"
            if tr else
            "EXCLUDED / UNVERIFIED CLAIMS — Verifier & Guardrail Audit Records (0 verified findings)"
        )
        for item in rep.limitations:
            ce_cites = " ".join(f"[{e.source_id}]" for e in item.counter_evidence if e.source_id)
            tail = f" {ce_cites}" if ce_cites else ""
            appendix_bullets.append(
                f"{item.claim_id}: {item.statement}{tail}"
                + ((" Denetim: " if tr else " Verification: ") + item.rationale if item.rationale else "")
            )

    appendix_intro = [
        (
            f"{H['evidence_table']} ve tekil iddia doğrulama kartları (C1..Cn) denetlenebilirlik için bu ekte "
            "korunmuştur."
            if tr else
            f"The {H['evidence_table']} and per-claim verification cards (C1..Cn) are preserved in this appendix "
            "for full auditability."
        )
    ]
    appendix_section = Section(
        "appendix",
        H["appendix"],
        appendix_intro,
        bullets=appendix_bullets,
        table=appendix_table,
    )

    # --- Tüm bölümlerde geçen atıfları topla ve References ile 1'e 1 eşleştir -----------
    all_for_scan = [*draft_sections, appendix_section]
    refs = _collect_ordered_cited_sources(all_for_scan, bundle, comparison)
    order = {s.source_id: i + 1 for i, s in enumerate(refs)}
    by_id = {s.source_id: s for s in bundle.sources}
    year_labels = _disambiguated_years(refs, lang)
    _, recite = _make_reciter(style, order, by_id, year_labels, lang)

    def _finalize_section(sec: Section) -> Section:
        new_paras = [recite(p) for p in sec.paragraphs if p.strip()]
        new_bullets: list[str] = []
        for b in sec.bullets:
            if sec.key == "appendix" and " — " in b and b.endswith(("doğrulanmış bulgu)", "verified findings)")):
                new_bullets.append(b)
            elif sec.key == "appendix":
                stmt_part, sep_ex, ex_part = b.partition(" Kanıt alıntısı: " if tr else " Evidence excerpt: ")
                clm_part, sep_ver, ver_part = stmt_part.partition(" Denetim: " if tr else " Verification: ")
                out_b = recite(clm_part)
                if sep_ver:
                    out_b += sep_ver + recite(ver_part)
                if sep_ex:
                    out_b += sep_ex + recite(ex_part)
                new_bullets.append(out_b)
            else:
                new_bullets.append(recite(b))
        new_table = None
        if sec.table:
            new_table = [list(sec.table[0])]
            for row in sec.table[1:]:
                new_row = list(row)
                if sec.key == "appendix" and len(new_row) >= 4:
                    new_row[3] = recite(new_row[3]) or "—"
                new_table.append(new_row)
        return Section(sec.key, sec.heading, new_paras, new_bullets, new_table)

    final_sections = [_finalize_section(sec) for sec in draft_sections]
    ref_bullets = [
        format_reference(s, style, order[s.source_id], lang, year_label=year_labels.get(s.source_id))
        for s in refs
    ]
    final_sections.append(Section("references", H["references"], bullets=ref_bullets))
    final_sections.append(_finalize_section(appendix_section))
    return final_sections


def render_academic_markdown(bundle: RunBundle, style: str = "apa", comparison: dict | None = None) -> str:
    title = clean_report_title(bundle.report.title) if bundle.report else bundle.metadata.question
    lines = [f"# {title}", ""]
    if bundle.metadata.mode == RunMode.DEMO:
        lines += ["> Kurgusal demo verisi / Fictional demo data", ""]
    main_idx = 0
    for sec in build_sections(bundle, style, comparison):
        if sec.key == "appendix":
            lines += ["---", "", f"## {sec.heading}", ""]
        else:
            main_idx += 1
            lines += [f"## {main_idx}. {sec.heading}", ""]
        lines += [p for para in sec.paragraphs for p in (para, "")]
        if sec.table:
            lines.append("| " + " | ".join(sec.table[0]) + " |")
            lines.append("|" + "---|" * len(sec.table[0]))
            for row in sec.table[1:]:
                lines.append("| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |")
            lines.append("")
        if sec.bullets:
            if sec.key == "references":
                lines += [*sec.bullets, ""]
            elif sec.key == "appendix":
                for b in sec.bullets:
                    if " — " in b and b.endswith(("doğrulanmış bulgu)", "verified findings)")):
                        lines += [f"### {b}", ""]
                    else:
                        lines.append(f"- {b}")
                lines.append("")
            else:
                lines += [f"- {b}" for b in sec.bullets] + [""]
    return "\n".join(lines)


def render_docx_bytes(bundle: RunBundle, style: str = "apa", comparison: dict | None = None) -> bytes:
    """Düzenlenebilir Word belgesi (python-docx): tematik başlıklar, kaynakça ve Ek doğrulama günlüğü."""
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    styles = doc.styles
    styles["Normal"].font.name = "Calibri"
    styles["Normal"].font.size = Pt(11)
    title = clean_report_title(bundle.report.title) if bundle.report else bundle.metadata.question
    doc.add_heading(title, level=0)
    meta = bundle.metadata
    doc.add_paragraph(f"{meta.started_at[:10]} · {meta.mode.value} · {meta.research_mode.value} · {meta.model_name}")
    if meta.mode == RunMode.DEMO:
        doc.add_paragraph("Kurgusal demo verisi / Fictional demo data").runs[0].italic = True
    main_idx = 0
    for sec in build_sections(bundle, style, comparison):
        if sec.key == "appendix":
            doc.add_page_break()
            doc.add_heading(sec.heading, level=1)
        else:
            main_idx += 1
            doc.add_heading(f"{main_idx}. {sec.heading}", level=1)
        for para in sec.paragraphs:
            doc.add_paragraph(para.replace("*", ""))
        if sec.table:
            table = doc.add_table(rows=len(sec.table), cols=len(sec.table[0]))
            table.style = "Table Grid"
            for r, row in enumerate(sec.table):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = str(cell)
                    if r == 0:
                        for run in table.cell(r, c).paragraphs[0].runs:
                            run.bold = True
        for bullet in sec.bullets:
            if sec.key == "appendix" and " — " in bullet and bullet.endswith(("doğrulanmış bulgu)", "verified findings)")):
                doc.add_heading(bullet, level=2)
                continue
            style_name = "Normal" if sec.key == "references" else "List Bullet"
            doc.add_paragraph(bullet.replace("*", ""), style=style_name)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()
