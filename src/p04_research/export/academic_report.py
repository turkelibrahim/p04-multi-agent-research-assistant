"""Akademik rapor: dinamik bölümler, APA/IEEE kaynakça, Markdown ve düzenlenebilir Word (.docx) çıktısı.

Bölümler araştırma türüne göre oluşturulur; içeriği olmayan bölüm (ör. çelişki yoksa "Conflicting Evidence",
akademik kaynak yoksa "Literature Review", karşılaştırma tablosu yoksa "Comparative Analysis") eklenmez.
Rapor yalnızca kayıtlı doğrulanmış bulgulardan üretilir; yeni iddia eklenmez. Kısmen desteklenen bulgular
etiketiyle gösterilir; desteklenmeyen iddialar bulgu olarak yazılmaz.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from p04_research.export.markdown_export import (
    clean_report_prose,
    clean_report_title,
    format_source_display_name,
)
from p04_research.models import RunBundle, RunMode, SourceCategory, SourceRecord

_CITE_RE = re.compile(r"\[(S\d+)\]")

HEADINGS = {
    "tr": {
        "abstract": "Özet", "keywords": "Anahtar Kelimeler", "introduction": "Giriş", "questions": "Araştırma Soruları", "methodology": "Yöntem",
        "literature": "Literatür Taraması", "findings": "Bulgular", "comparative": "Karşılaştırmalı Analiz",
        "conflicts": "Çelişkili Kanıtlar", "gaps": "Araştırma Boşlukları", "limitations": "Sınırlılıklar",
        "discussion": "Tartışma", "evidence": "Kanıt ve Kapsam Tablosu",
        "conclusion": "Sonuç", "references": "Kaynakça",
    },
    "en": {
        "abstract": "Abstract", "keywords": "Keywords", "introduction": "Introduction", "questions": "Research Questions",
        "methodology": "Methodology", "literature": "Literature Review", "findings": "Findings",
        "comparative": "Comparative Analysis", "conflicts": "Conflicting Evidence", "gaps": "Research Gaps",
        "limitations": "Limitations", "discussion": "Discussion", "evidence": "Evidence and Coverage Table",
        "conclusion": "Conclusion", "references": "References",
    },
}
STATUS_TEXT = {
    "tr": {"verified": "Doğrulandı", "partially_supported": "Kısmen destekleniyor"},
    "en": {"verified": "Verified", "partially_supported": "Partially supported"},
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


# --- Kaynakça biçimleri ---------------------------------------------------------------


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
        parts = name.split()
        if len(parts) < 2:
            return name
        return " ".join(f"{p[0]}." for p in parts[:-1]) + " " + parts[-1]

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


def format_reference(src: SourceRecord, style: str, number: int, language: str) -> str:
    """Kaynak kaydını APA 7 veya IEEE biçiminde yazar; yalnızca kayıtlı alanları kullanır."""
    meta = src.academic
    title, publisher = format_source_display_name(src.title, src.publisher, src.url)
    accessed = (src.retrieved_at or "")[:10]
    nd = "t.y." if language == "tr" else "n.d."
    if src.source_category == SourceCategory.UPLOADED_DOCUMENT and meta:
        doc_title = meta.title or src.publisher
        page = f", p. {meta.page_number}" if meta.page_number else ""
        if style == "ieee":
            return f"[{number}] \"{doc_title},\" user-uploaded document ({src.publisher}){page}."
        return f"{doc_title}. ({nd}). [User-uploaded document: {src.publisher}{page}]."
    if meta and (meta.authors or meta.doi or meta.venue):
        authors = meta.authors
        venue = meta.venue
        doi = f"https://doi.org/{meta.doi}" if meta.doi else (meta.url or src.url)
        paper_title = meta.title or src.title
        if style == "ieee":
            parts = [f"[{number}]"]
            if authors:
                parts.append(_authors_ieee(authors) + ",")
            parts.append(f"\"{paper_title},\"")
            if venue:
                parts.append(f"{venue},")
            parts.append(_dot(str(meta.year or nd)))
            if meta.doi:
                parts.append(f"doi: {meta.doi}.")
            elif doi:
                parts.append(f"[Online]. Available: {doi}")
            return " ".join(parts)
        author_txt = _authors_apa(authors) or paper_title
        lead = f"{author_txt} ({meta.year or nd}). " + (f"{paper_title}. " if authors else "")
        return lead + (f"*{venue}*. " if venue else "") + doi
    # Web kaynağı: yayıncı kayıtlı değilse alan adından türetilmiş bir "yazar" uydurulmaz; alan adı aynen yazılır
    host = (urlparse(src.url).hostname or "").removeprefix("www.")
    labels = {part.lower() for part in host.split(".")}
    stored = (src.publisher or "").strip().lower().removeprefix("www.")
    if host and (not stored or stored == host or stored in labels):
        publisher = host
    if style == "ieee":
        return (f"[{number}] {publisher}, \"{title},\" {_dot(src.published_date or nd)} "
                f"[Online]. Available: {src.url} (accessed {accessed}).")
    author = src.author or publisher
    retrieved = f"Erişim: {accessed}, " if language == "tr" else f"Retrieved {accessed}, from "
    return f"{author}. ({_year(src, language)}). *{title}*. {publisher}. {retrieved}{src.url}"


def _cited_sources(bundle: RunBundle, comparison: dict | None = None) -> list[SourceRecord]:
    rep = bundle.report
    used: list[str] = []
    if rep:
        for f in rep.supported_findings:
            used.extend(f.citation_ids)
        for c in rep.conflicts:
            used.extend([c.side_a.source_id, c.side_b.source_id])
        for b in rep.bibliography:
            used.append(b.source_id)
    by_id = {s.source_id: s for s in bundle.sources}
    # Karşılaştırma tablosundaki akademik çalışmalar da metinde anıldığı için kaynakçaya girer.
    for row in (comparison or {}).get("rows", []):
        used.extend(row.get("source_ids", []))
    return [by_id[sid] for sid in dict.fromkeys(used) if sid in by_id and not by_id[sid].is_mock] or [
        by_id[sid] for sid in dict.fromkeys(used) if sid in by_id
    ]


def _citer(style: str, order: dict[str, int], by_id: dict[str, SourceRecord], language: str):
    def cite(sid: str) -> str:
        if sid not in order:
            return f"[{sid}]"
        if style == "ieee":
            return f"[{order[sid]}]"
        src = by_id[sid]
        if src.academic and src.academic.authors:
            first = src.academic.authors[0].split()[-1]
            etal = " et al." if len(src.academic.authors) > 2 else (f" & {src.academic.authors[1].split()[-1]}" if len(src.academic.authors) == 2 else "")
            return f"({first}{etal}, {_year(src, language)})"
        _, publisher = format_source_display_name(src.title, src.publisher, src.url)
        return f"({publisher}, {_year(src, language)})"
    return cite


def build_sections(bundle: RunBundle, style: str = "apa", comparison: dict | None = None) -> list[Section]:
    rep = bundle.report
    m = bundle.metadata
    lang = m.language.value
    H = HEADINGS[lang]
    tr = lang == "tr"
    if rep is None:
        return [Section("abstract", H["abstract"], [m.error_message or "—"])]
    refs = _cited_sources(bundle, comparison)
    order = {s.source_id: i + 1 for i, s in enumerate(refs)}
    by_id = {s.source_id: s for s in bundle.sources}
    cite = _citer(style, order, by_id, lang)

    def recite(text: str) -> str:
        return _CITE_RE.sub(lambda mt: cite(mt.group(1)), clean_report_prose(text))

    sections: list[Section] = []
    used_sources = [s for s in bundle.sources if not s.exclusion_reason and not s.duplicate_of_source_id]
    academic_scope = [s for s in used_sources if s.source_category == SourceCategory.ACADEMIC and s.academic]
    answered = sum(bool(sq.findings) for sq in rep.sub_questions)
    abstract = [
        (f"Amaç: {rep.research_purpose or m.question}" if tr else
         f"Objective: {rep.research_purpose or m.question}"),
        (f"Yöntem: Bu çalışma özgün deney değil, {len(used_sources)} kaynağın kanıt temelli taramasıdır; "
         f"{len(bundle.search_rounds)} arama kaydı ve {len(bundle.verifications)} doğrulama kaydı incelenmiştir."
         if tr else f"Method: This is an evidence-based review, not an original experiment. "
         f"It examined {len(used_sources)} sources, {len(bundle.search_rounds)} search records and "
         f"{len(bundle.verifications)} verification records."),
        (f"Bulgular: {len(rep.supported_findings)} destekli iddia; "
         f"{answered}/{len(rep.sub_questions)} alt soruda en az bir bulgu var. {recite(rep.short_answer)}"
         if tr else f"Results: {len(rep.supported_findings)} supported claims; "
         f"{answered}/{len(rep.sub_questions)} sub-questions have at least one finding. {recite(rep.short_answer)}"),
        ("Yorum sınırı: Bulgular yalnızca taranan kaynakların erişilebilir metinleriyle sınırlıdır; "
         "bu tarama nedensellik veya literatürün tamamı hakkında kesin hüküm kurmaz." if tr else
         "Interpretation is limited to accessible text in the reviewed sources; the review does not "
         "establish causality or exhaustive coverage of the literature."),
    ]
    sections.append(Section("abstract", H["abstract"], abstract))
    if m.key_concepts:
        sections.append(Section("keywords", H["keywords"], ["; ".join(m.key_concepts)]))
    intro = [recite(rep.research_purpose or m.question),
             ("Bu rapor, araştırma sorusunu alt sorulara ayırıp her iddiayı kaynak ve alıntı düzeyinde denetleyen "
              "bir ikincil kaynak sentezidir. Özgün katılımcı verisi toplanmamıştır." if tr else
              "This report is a secondary-source synthesis that checks each claim against sources and excerpts. "
              "No original participant data were collected.")]
    if m.mode == RunMode.DEMO:
        intro.append("Bu rapor kurgusal demo verisiyle üretilmiştir." if tr else "This report was generated from fictional demo data.")
    sections.append(Section("introduction", H["introduction"], intro))
    if rep.sub_questions:
        sections.append(Section("questions", H["questions"], bullets=[
            f"{sq.sq_id}: {sq.text}" for sq in rep.sub_questions]))

    counts = {cat: sum(1 for s in used_sources if s.source_category == cat) for cat in SourceCategory}
    agents = [a for a in rep.agent_summary if a.status != "skipped"]
    engine = m.llm_engine or "—"
    method = [
        (f"Araştırma modu: {m.research_mode.value}; planlama: {'kullanıcı onaylı plan' if m.plan_origin == 'user_approved' else 'otomatik'}; "
         f"dil modeli motoru: {engine} ({m.model_name})." if tr else
         f"Research mode: {m.research_mode.value}; planning: {'user-approved plan' if m.plan_origin == 'user_approved' else 'automatic'}; "
         f"language model engine: {engine} ({m.model_name})."),
        (f"İncelenen kaynaklar: {counts[SourceCategory.WEB]} web, {counts[SourceCategory.ACADEMIC]} akademik, "
         f"{counts[SourceCategory.UPLOADED_DOCUMENT]} yüklenen belge parçası (toplam toplanan {len(bundle.sources)})."
         if tr else
         f"Sources reviewed: {counts[SourceCategory.WEB]} web, {counts[SourceCategory.ACADEMIC]} academic, "
         f"{counts[SourceCategory.UPLOADED_DOCUMENT]} uploaded-document passages (collected in total {len(bundle.sources)})."),
        ("Her iddia, kaynak metindeki birebir alıntıyla eşleştirilmiş ve bağımsız bir denetçi ajan tarafından doğrulanmıştır; "
         "doğrulanamayan iddialar bulgulara alınmamıştır." if tr else
         "Each claim was matched to a verbatim quote in the source text and checked by an independent verifier agent; "
         "claims that could not be verified are excluded from the findings."),
    ]
    queries = list(dict.fromkeys(sr.query for sr in bundle.search_rounds if sr.query))
    if queries:
        method.append(("Arama sorguları: " if tr else "Search queries: ") + "; ".join(queries))
    method.append(f"Tarama tarihi: {m.started_at[:10]}; kayıtlı arama çağrıları: {m.search_calls}; "
                   f"kayıtlı model çağrıları: {m.model_calls}." if tr else
                   f"Review date: {m.started_at[:10]}; recorded search calls: {m.search_calls}; "
                   f"recorded model calls: {m.model_calls}.")
    excluded = sum(bool(s.exclusion_reason) for s in bundle.sources)
    duplicates = sum(bool(s.duplicate_of_source_id) for s in bundle.sources)
    method.append(f"Kaynak seçimi: {len(bundle.sources)} kayıt toplandı; {excluded} dışlandı, "
                   f"{duplicates} yinelenen kayıt ayrıldı. Bu tarama önceden kayıtlı bir sistematik derleme "
                   "protokolü değildir." if tr else
                   f"Source selection: {len(bundle.sources)} records collected, {excluded} excluded and "
                   f"{duplicates} duplicates separated. This is not a preregistered systematic review.")
    if agents:
        names = AGENT_NAMES[lang]
        states = {"completed": "tamamlandı", "failed": "başarısız"} if tr else {}
        method.append(("Çalışan araştırma ajanları: " if tr else "Research agents: ") + "; ".join(
            f"{names.get(a.agent, a.agent)} ({states.get(a.status, a.status)}, {a.sources_found} " + ("kaynak)" if tr else "sources)") for a in agents))
    if academic_scope and any(s.academic.content_scope == "abstract_only" for s in academic_scope):
        method.append("Tam metnine erişilemeyen akademik kaynaklarda yalnızca özet kullanılmıştır." if tr
                      else "For academic sources without accessible full text, only the abstract was used.")
    sections.append(Section("methodology", H["methodology"], method))

    lit_sources = refs
    if lit_sources:
        bullets = []
        for s in lit_sources:
            meta = s.academic
            scope = {"abstract_only": "özet" if tr else "abstract", "full_text": "tam metin" if tr else "full text",
                     "page_text": "PDF sayfası" if tr else "PDF page"}.get(meta.content_scope if meta else "",
                     "web kaynağı" if tr else "web source")
            title = meta.title if meta and meta.title else s.title
            linked = [f for f in rep.supported_findings if s.source_id in f.citation_ids]
            entry = f"{cite(s.source_id)} {title}" + (f" — {meta.venue}" if meta and meta.venue else "")
            entry += (f" ({scope})" if scope else "")
            entry += (f"; {len(linked)} doğrulanmış bulguyla ilişkili" if tr else
                      f"; linked to {len(linked)} verified findings")
            if linked:
                entry += ": " + "; ".join(recite(f.statement)[:220] for f in linked[:2])
            bullets.append(entry)
        sections.append(Section("literature", H["literature"], [
            "Aşağıdaki kaynaklar raporda kullanılmıştır. Her kayıt için erişilen içerik türü ve doğrulanmış "
            "bulguyla bağlantı sayısı belirtilmiştir." if tr else
            "The following sources are used in the report. The accessible content type and number of linked "
            "verified findings are shown for each source."], bullets=bullets))

    status_by_claim = {s.claim_id: s.status for s in rep.claim_statuses}
    findings = []
    for sq in rep.sub_questions:
        sq_findings = [f for f in rep.supported_findings if f.sq_id == sq.sq_id]
        findings.append(f"{sq.sq_id} — {sq.text} ({len(sq_findings)} " +
                        ("doğrulanmış bulgu)" if tr else "verified findings)"))
        if not sq_findings:
            findings.append("Bu alt soru için doğrulanmış doğrudan bulgu bulunamadı." if tr else
                            "No directly verified finding was found for this sub-question.")
        for f in sq_findings:
            label = STATUS_TEXT[lang].get(status_by_claim.get(f.claim_id, "verified"), "")
            cites = " ".join(cite(sid) for sid in f.citation_ids)
            detail = f"{f.claim_id}: {recite(f.statement)} {cites}" + (f" [{label}]" if label else "")
            if f.rationale:
                detail += (" Denetim: " if tr else " Verification: ") + recite(f.rationale)
            supporting = next((q for q in f.quotes if q.source_id in f.citation_ids and q.quote), None)
            if supporting:
                quote = clean_report_prose(supporting.quote).replace('"', "”")[:320].rstrip()
                detail += (f' Kanıt alıntısı: “{quote}” {cite(supporting.source_id)}' if tr else
                           f' Evidence excerpt: “{quote}” {cite(supporting.source_id)}')
            findings.append(detail)
    if not rep.sub_questions:
        for f in rep.supported_findings:
            findings.append(f"{f.claim_id}: {recite(f.statement)} " + " ".join(cite(s) for s in f.citation_ids))
    sections.append(Section("findings", H["findings"], [] if findings else [
        "Doğrulanmış bulgu bulunamadı." if tr else "No verified findings."], bullets=findings))

    if rep.sub_questions:
        table = [["Alt soru", "Durum", "Bulgu", "Kaynak"] if tr else
                 ["Sub-question", "Status", "Findings", "Sources"]]
        for sq in rep.sub_questions:
            related = [f for f in rep.supported_findings if f.sq_id == sq.sq_id]
            source_ids = list(dict.fromkeys(sid for f in related for sid in f.citation_ids))
            table.append([sq.sq_id + ": " + sq.text[:110], sq.status.value,
                          str(len(related)), ", ".join(cite(sid) for sid in source_ids) or "—"])
        sections.append(Section("evidence", H["evidence"], table=table))

    discussion = []
    for sq in rep.sub_questions:
        related = [f for f in rep.supported_findings if f.sq_id == sq.sq_id]
        if related:
            ids = list(dict.fromkeys(sid for f in related for sid in f.citation_ids))
            discussion.append((f"{sq.sq_id} için {len(related)} bulgu {len(ids)} kaynağa dayanıyor. "
                               if tr else f"{sq.sq_id} has {len(related)} findings from {len(ids)} sources. ") +
                              ("Bu bulguların kapsamı, ilgili kaynakların ölçtüğü olgularla sınırlıdır. " if tr else
                               "The findings apply only to the phenomena measured by those sources. ") +
                              " ".join(cite(sid) for sid in ids))
        else:
            discussion.append(f"{sq.sq_id} için doğrudan kanıt bulunamadığından etki yönü veya büyüklüğü "
                               "hakkında sonuç çıkarılamaz." if tr else
                               f"No direct evidence was found for {sq.sq_id}; the direction or size of an "
                               "effect cannot be concluded.")
    if discussion:
        sections.append(Section("discussion", H["discussion"], discussion))

    if comparison and comparison.get("rows"):
        labels = comparison["labels"]
        cols = ["title", "year", "methodology", "dataset", "sample_size", "evaluation_metrics", "key_findings"]
        table = [[labels[c] for c in cols]]
        for row in comparison["rows"]:
            table.append([
                row["title"][:80], str(row["year"] or "—"),
                *((row["fields"][c]["value"] or ("—" if row["fields"][c]["status"] == "not_reported" else "?"))[:160]
                  for c in cols[2:]),
            ])
        sections.append(Section("comparative", H["comparative"], list(comparison.get("comparability_notes", [])), table=table))

    if rep.conflict_analysis:
        bullets = []
        for c in rep.conflict_analysis:
            a = " ".join(cite(s) for s in c.side_a_source_ids)
            b = " ".join(cite(s) for s in c.side_b_source_ids)
            bullets.append(f"{recite(c.summary)} — {a} ↔ {b}. " + ("Olası nedenler: " if tr else "Possible causes: ")
                           + " ".join(c.possible_causes))
        sections.append(Section("conflicts", H["conflicts"], [rep.conflict_analysis[0].cause_basis], bullets=bullets))

    if rep.research_gaps or rep.future_questions:
        strengths = {"weak": "zayıf", "moderate": "orta", "strong": "güçlü"} if tr else {}
        bullets = [f"{g.description} ({'kanıt düzeyi' if tr else 'evidence strength'}: {strengths.get(g.evidence_strength, g.evidence_strength)})"
                   for g in rep.research_gaps]
        bullets += [("Gelecek araştırma sorusu: " if tr else "Future research question: ") + q for q in rep.future_questions]
        sections.append(Section("gaps", H["gaps"], [rep.gap_evidence_note], bullets=bullets))

    lim = [recite(f"{item.statement} — {item.rationale}") for item in rep.limitations]
    if m.research_mode.value == "web":
        lim.insert(0, "Bu tarama web kapsamındadır; akademik veri tabanlarının sistematik taraması yapılmamıştır."
                   if tr else "This was a web review; academic databases were not searched systematically.")
    if academic_scope:
        abstract_only = sum(s.academic.content_scope == "abstract_only" for s in academic_scope)
        if abstract_only:
            lim.insert(0, (f"{abstract_only}/{len(academic_scope)} akademik kaynak yalnızca özet düzeyinde "
                           "incelendi; yöntem ve sonuç ayrıntıları tam metinden doğrulanamadı." if tr else
                           f"{abstract_only}/{len(academic_scope)} academic sources were reviewed only at "
                           "abstract level; methods and results could not be checked in full text."))
    if m.llm_engine == "local_fallback":
        lim.insert(0, "Dil modeli kullanılamadığı için kural tabanlı yerel motor kullanıldı; kalite sınırlıdır." if tr
                   else "The rule-based local fallback engine was used because the language model was unavailable; quality is limited.")
    if lim:
        sections.append(Section("limitations", H["limitations"], bullets=lim))
    conclusion = [recite(rep.overall_assessment or rep.short_answer)]
    unanswered = [sq.sq_id for sq in rep.sub_questions if not sq.findings]
    if unanswered:
        conclusion.append(("Doğrudan doğrulanmış bulgu bulunmayan alt sorular: " if tr else
                           "Sub-questions without directly verified findings: ") + ", ".join(unanswered) +
                          (". Bu başlıklarda sonuç ileri sürülmemelidir." if tr else
                           ". No conclusion should be claimed for these topics."))
    sections.append(Section("conclusion", H["conclusion"], conclusion))
    sections.append(Section("references", H["references"], bullets=[
        format_reference(s, style, order[s.source_id], lang) for s in refs]))
    return sections


def render_academic_markdown(bundle: RunBundle, style: str = "apa", comparison: dict | None = None) -> str:
    title = clean_report_title(bundle.report.title) if bundle.report else bundle.metadata.question
    lines = [f"# {title}", ""]
    if bundle.metadata.mode == RunMode.DEMO:
        lines += ["> Kurgusal demo verisi / Fictional demo data", ""]
    for i, sec in enumerate(build_sections(bundle, style, comparison), start=1):
        lines += [f"## {i}. {sec.heading}", ""]
        lines += [p for para in sec.paragraphs for p in (para, "")]
        if sec.table:
            lines.append("| " + " | ".join(sec.table[0]) + " |")
            lines.append("|" + "---|" * len(sec.table[0]))
            for row in sec.table[1:]:
                lines.append("| " + " | ".join(cell.replace("|", "/") for cell in row) + " |")
            lines.append("")
        if sec.bullets:
            marker = "" if sec.key == "references" else "- "
            lines += [f"{marker}{b}" for b in sec.bullets] + [""]
    return "\n".join(lines)


def render_docx_bytes(bundle: RunBundle, style: str = "apa", comparison: dict | None = None) -> bytes:
    """Düzenlenebilir Word belgesi (python-docx): başlıklar, madde işaretleri, karşılaştırma tablosu, kaynakça."""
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
    for i, sec in enumerate(build_sections(bundle, style, comparison), start=1):
        doc.add_heading(f"{i}. {sec.heading}", level=1)
        for para in sec.paragraphs:
            doc.add_paragraph(para.replace("*", ""))
        if sec.table:
            table = doc.add_table(rows=len(sec.table), cols=len(sec.table[0]))
            table.style = "Table Grid"
            for r, row in enumerate(sec.table):
                for c, cell in enumerate(row):
                    table.cell(r, c).text = cell
                    if r == 0:
                        for run in table.cell(r, c).paragraphs[0].runs:
                            run.bold = True
        for bullet in sec.bullets:
            style_name = "Normal" if sec.key == "references" else "List Bullet"
            doc.add_paragraph(bullet.replace("*", ""), style=style_name)
    out = io.BytesIO()
    doc.save(out)
    return out.getvalue()
