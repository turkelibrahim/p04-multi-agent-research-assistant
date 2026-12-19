"""ReportLab ile kurumsal, sade ve profesyonel A4 Türkçe/İngilizce PDF rapor dışa aktarımı."""

from __future__ import annotations

import os
import re
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from p04_research.export.markdown_export import (
    clean_report_prose,
    clean_report_title,
    format_source_display_name,
    is_external_web_url,
)
from p04_research.models import BibliographyItem, ReportFindingItem, RunBundle, RunMode
from p04_research.verification_rules import _content_tokens, _fold_tr_ascii
from p04_research.workflow.i18n import (
    t,
    verdict_label,
)

_FONT_REGISTERED_FAMILY: str | None = None
_CITE_LINK_RE = re.compile(r"\[(S\d+)\]")

# Kurumsal renk paleti (yönetici raporu)
_NAVY = colors.HexColor("#1E3A5F")
_ACCENT_LINK = colors.HexColor("#1D4ED8")
_INK = colors.HexColor("#0F172A")
_BODY = colors.HexColor("#1E293B")
_MUTED = colors.HexColor("#64748B")
_SOFT_BG = colors.HexColor("#F8FAFC")
_ALT_ROW = colors.HexColor("#F9FAFB")
_RULE = colors.HexColor("#E2E8F0")
_WARN_BG = colors.HexColor("#FFFBEB")
_WARN_TEXT = colors.HexColor("#92400E")
_WARN_BORDER = colors.HexColor("#D97706")

_TR_MONTHS = (
    "",
    "Ocak",
    "Şubat",
    "Mart",
    "Nisan",
    "Mayıs",
    "Haziran",
    "Temmuz",
    "Ağustos",
    "Eylül",
    "Ekim",
    "Kasım",
    "Aralık",
)
_EN_MONTHS = (
    "",
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def _find_font_candidates() -> list[tuple[str, Path, Path | None, Path | None]]:
    windir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    mac_fonts = Path("/System/Library/Fonts/Supplemental")
    return [
        ("P04SegoeUI", windir / "segoeui.ttf", windir / "segoeuib.ttf", windir / "segoeuii.ttf"),
        ("P04Arial", windir / "arial.ttf", windir / "arialbd.ttf", windir / "ariali.ttf"),
        ("P04Calibri", windir / "calibri.ttf", windir / "calibrib.ttf", windir / "calibrii.ttf"),
        (
            "P04ArialMac",
            mac_fonts / "Arial.ttf",
            mac_fonts / "Arial Bold.ttf",
            mac_fonts / "Arial Italic.ttf",
        ),
        ("P04ArialUnicodeMac", mac_fonts / "Arial Unicode.ttf", None, None),
        ("P04ArialUnicodeLibrary", Path("/Library/Fonts/Arial Unicode.ttf"), None, None),
        (
            "P04DejaVu",
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
            None,
        ),
    ]


def register_turkish_font_family() -> str:
    """Türkçe karakterleri (ç, ğ, ı, İ, ö, ş, ü) destekleyen TrueType yazı tipi ailesini kaydeder."""
    global _FONT_REGISTERED_FAMILY
    if _FONT_REGISTERED_FAMILY is not None:
        return _FONT_REGISTERED_FAMILY

    for family_name, regular_path, bold_path, italic_path in _find_font_candidates():
        if not regular_path.exists():
            continue
        reg_name = family_name
        bold_name = f"{family_name}-Bold"
        italic_name = f"{family_name}-Italic"

        pdfmetrics.registerFont(TTFont(reg_name, str(regular_path)))
        if bold_path and bold_path.exists():
            pdfmetrics.registerFont(TTFont(bold_name, str(bold_path)))
        else:
            bold_name = reg_name
        if italic_path and italic_path.exists():
            pdfmetrics.registerFont(TTFont(italic_name, str(italic_path)))
        else:
            italic_name = reg_name

        registerFontFamily(
            family_name,
            normal=reg_name,
            bold=bold_name,
            italic=italic_name,
            boldItalic=bold_name,
        )
        _FONT_REGISTERED_FAMILY = family_name
        return family_name

    raise RuntimeError(
        "PDF için Türkçe karakterleri destekleyen TrueType yazı tipi bulunamadı. "
        "Sisteminizde Arial, Arial Unicode veya DejaVu Sans yazı tipini etkinleştirin."
    )


def _format_human_date(iso_prefix: str, lang: str) -> str:
    """YYYY-MM-DD tarihini okunaklı biçime (ör. 2 Aralık 2026) çevirir."""
    raw = (iso_prefix or "").strip()[:10]
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", raw)
    if not m:
        return raw
    year, month, day = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return raw
    if lang == "tr":
        return f"{day} {_TR_MONTHS[month]} {year}"
    return f"{_EN_MONTHS[month]} {day}, {year}"


def _p(text: str, style: ParagraphStyle) -> Paragraph:
    safe = escape(text or "").replace("\n", "<br/>")
    return Paragraph(safe, style)


def _p_with_links(text: str, style: ParagraphStyle, valid_sids: set[str]) -> Paragraph:
    """Metindeki [S#] atıflarını PDF içi kaynakça çapalarına bağlar."""
    safe = escape(text or "").replace("\n", "<br/>")

    def _repl(match: re.Match) -> str:
        sid = match.group(1)
        if sid in valid_sids:
            return f'<a href="#src_{sid}" color="#1D4ED8"><b>[{sid}]</b></a>'
        return f"[{sid}]"

    linked = _CITE_LINK_RE.sub(_repl, safe)
    return Paragraph(linked, style)


def _p_source_line(item: BibliographyItem, style: ParagraphStyle, lang: str) -> Paragraph:
    """Kaynak başlığının içine URL'yi gömer; açıkta URL göstermez, tarihi zarifçe yanına ekler."""
    clean_t, clean_pub = format_source_display_name(item.title, item.publisher, item.url)
    safe_t = escape(clean_t)
    safe_pub = escape(clean_pub)
    tag = f' <font color="#92400E">[{escape(t("mock_tag", lang))}]</font>' if item.is_mock else ""

    if is_external_web_url(item.url, is_mock=item.is_mock):
        safe_url = escape(item.url.strip(), {'"': "&quot;"})
        title_part = f'<a href="{safe_url}" color="#1D4ED8"><b>{safe_t}</b></a>'
    else:
        title_part = f"<b>{safe_t}</b>"

    pub_part = f" — {safe_pub}" if safe_pub and safe_pub.lower() not in clean_t.lower() else ""
    pub_date = item.published_date or t("unknown", lang)
    date_part = f'  <font color="#64748B" size="8.2">· {escape(pub_date)}</font>'
    return Paragraph(f"{title_part}{pub_part}{tag}{date_part}", style)


def _dedupe_findings_for_pdf(findings: list[ReportFindingItem]) -> list[tuple[str, list[str], str | None]]:
    """Neredeyse aynı içeriği tekrarlayan bulguları birleştirir ve atıflarını korur."""
    merged: list[tuple[str, set[str], list[str], str | None]] = []
    for item in findings:
        stmt = clean_report_prose(item.statement)
        if not stmt:
            continue
        toks = _content_tokens(stmt)
        cites = list(dict.fromkeys(item.citation_ids))
        matched_idx: int | None = None
        if toks:
            for idx, (existing_stmt, existing_toks, _, _) in enumerate(merged):
                if not existing_toks:
                    continue
                overlap = len(toks & existing_toks) / len(toks | existing_toks)
                if overlap >= 0.72:
                    matched_idx = idx
                    break
        if matched_idx is not None:
            ex_stmt, ex_toks, ex_cites, ex_warn = merged[matched_idx]
            better_stmt = stmt if len(stmt) > len(ex_stmt) else ex_stmt
            combined_cites = list(dict.fromkeys([*ex_cites, *cites]))
            combined_warn = ex_warn or item.causation_warning
            merged[matched_idx] = (better_stmt, ex_toks | toks, combined_cites, combined_warn)
        else:
            merged.append((stmt, toks, cites, item.causation_warning))
    return [(s, c, w) for s, _, c, w in merged]


def _make_numbered_canvas(
    *,
    family: str,
    short_hdr: str,
    date_human: str,
    lang: str,
    logo_path: Path | None,
):
    """Sayfa 1'i temiz bırakıp 2+ sayfalara üstbilgi ve tüm sayfalara 'Sayfa X / Y' altbilgisi ekler."""

    class _ExecutiveCanvas(pdfcanvas.Canvas):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._saved_page_states: list[dict] = []

        def showPage(self):
            self._saved_page_states.append(dict(self.__dict__))
            self._startPage()

        def save(self):
            total_pages = len(self._saved_page_states)
            for state in self._saved_page_states:
                self.__dict__.update(state)
                self._draw_page_chrome(total_pages)
                super().showPage()
            super().save()

        def _draw_page_chrome(self, total_pages: int):
            self.saveState()
            page_num = self._pageNumber
            width, height = A4

            # 2. sayfadan itibaren zarif üstbilgi
            if page_num > 1:
                self.setFont(family, 8)
                self.setFillColor(_MUTED)
                text_x = 18 * mm
                if logo_path is not None and logo_path.is_file():
                    self.drawImage(
                        str(logo_path),
                        18 * mm,
                        height - 13 * mm,
                        width=4.5 * mm,
                        height=4.5 * mm,
                        mask="auto",
                    )
                    text_x = 24.5 * mm
                self.drawString(text_x, height - 11.3 * mm, short_hdr)
                self.setStrokeColor(_RULE)
                self.setLineWidth(0.5)
                self.line(18 * mm, height - 15 * mm, width - 18 * mm, height - 15 * mm)

            # Altbilgi: ince çizgi + tarih + Sayfa X / Y
            self.setStrokeColor(_RULE)
            self.setLineWidth(0.5)
            self.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
            self.setFont(family, 8)
            self.setFillColor(_MUTED)
            self.drawString(18 * mm, 9.5 * mm, date_human)
            page_lbl = (
                f"Sayfa {page_num} / {total_pages}"
                if lang == "tr"
                else f"Page {page_num} / {total_pages}"
            )
            self.drawRightString(width - 18 * mm, 9.5 * mm, page_lbl)
            self.restoreState()

    return _ExecutiveCanvas


def render_report_pdf_bytes(bundle: RunBundle) -> bytes:
    """Kayıtlı RunBundle ve FinalReport verisinden sade, kurumsal A4 Türkçe/İngilizce PDF üretir."""
    family = register_turkish_font_family()
    bold_font = f"{family}-Bold" if f"{family}-Bold" in pdfmetrics.getRegisteredFontNames() else family
    italic_font = f"{family}-Italic" if f"{family}-Italic" in pdfmetrics.getRegisteredFontNames() else family

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "P04ExecTitle",
        parent=base_styles["Title"],
        fontName=bold_font,
        fontSize=17.5,
        leading=22.5,
        alignment=0,
        textColor=_INK,
        spaceBefore=0,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "P04ExecSubtitle",
        parent=base_styles["BodyText"],
        fontName=family,
        fontSize=8.8,
        leading=12,
        textColor=_MUTED,
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "P04ExecH2",
        parent=base_styles["Heading2"],
        fontName=bold_font,
        fontSize=11.5,
        leading=15,
        textColor=_NAVY,
        spaceBefore=13,
        spaceAfter=6,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "P04ExecBody",
        parent=base_styles["BodyText"],
        fontName=family,
        fontSize=9.6,
        leading=14.4,
        textColor=_BODY,
        spaceAfter=4,
    )
    summary_style = ParagraphStyle(
        "P04ExecSummary",
        parent=body_style,
        fontSize=9.8,
        leading=15,
        textColor=_INK,
        spaceAfter=0,
    )
    bullet_style = ParagraphStyle(
        "P04ExecBullet",
        parent=body_style,
        leftIndent=10,
        firstLineIndent=-10,
        spaceAfter=6,
    )
    fact_label_style = ParagraphStyle(
        "P04FactLabel",
        parent=body_style,
        fontName=bold_font,
        fontSize=9.0,
        leading=13,
        textColor=_NAVY,
        spaceAfter=0,
    )
    fact_val_style = ParagraphStyle(
        "P04FactVal",
        parent=body_style,
        fontSize=9.2,
        leading=13.2,
        textColor=_BODY,
        spaceAfter=0,
    )
    note_style = ParagraphStyle(
        "P04ExecNote",
        parent=body_style,
        fontName=italic_font,
        fontSize=8.6,
        leading=12.4,
        leftIndent=12,
        textColor=_MUTED,
        spaceAfter=5,
    )
    bib_id_style = ParagraphStyle(
        "P04BibId",
        parent=body_style,
        fontName=bold_font,
        fontSize=8.8,
        leading=12.5,
        textColor=_NAVY,
        spaceAfter=0,
    )
    bib_text_style = ParagraphStyle(
        "P04BibText",
        parent=body_style,
        fontSize=8.8,
        leading=12.8,
        textColor=_BODY,
        spaceAfter=0,
    )
    badge_style = ParagraphStyle(
        "P04ExecBadge",
        parent=body_style,
        fontName=bold_font,
        fontSize=8.5,
        leading=12,
        textColor=_WARN_TEXT,
        backColor=_WARN_BG,
        borderPadding=6,
        spaceAfter=8,
    )

    m = bundle.metadata
    lang = m.language.value
    rep = bundle.report
    buffer = BytesIO()
    raw_title = rep.title if rep else m.question
    title_text = clean_report_title(raw_title)
    short_hdr = title_text if len(title_text) <= 70 else f"{title_text[:67]}..."
    date_short = (m.started_at or "")[:10]
    date_human = _format_human_date(date_short, lang)
    logo_candidate = Path(__file__).resolve().parents[3] / "web" / "apple-touch-icon.png"
    logo_path = logo_candidate if logo_candidate.is_file() else None

    content_width = A4[0] - 36 * mm  # 174 mm

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=19 * mm,
        title=title_text,
    )

    story: list = []

    # Üst Başlık Bandı (sade, teknik kalabalıktan arındırılmış)
    story.append(_p(title_text, title_style))
    header_meta = f"{'Araştırma Raporu' if lang == 'tr' else 'Research Report'}  ·  {date_human}" if date_human else (
        "Araştırma Raporu" if lang == "tr" else "Research Report"
    )
    story.append(_p(header_meta, subtitle_style))
    story.append(HRFlowable(width="100%", thickness=1.5, color=_NAVY, spaceBefore=2, spaceAfter=10))

    if m.mode == RunMode.DEMO:
        story.append(_p(f"{t('mock_badge', lang)} ({t('mode_demo', lang)})", badge_style))

    if rep is None:
        story.append(_p(f"{t('technical_error_prefix', lang)}: {m.error_message or '-'}", body_style))
        canvas_cls = _make_numbered_canvas(
            family=family, short_hdr=short_hdr, date_human=date_human, lang=lang, logo_path=logo_path
        )
        doc.build(story, canvasmaker=canvas_cls)
        return buffer.getvalue()

    if rep.error_notice:
        story.append(_p(rep.error_notice, badge_style))

    valid_sids = {b.source_id for b in rep.bibliography}

    # 1. Kısa Yanıt (Sol kenarı vurgulu yönetici özeti kutusu)
    summary_heading = "Kısa Yanıt" if lang == "tr" else "Executive Summary"
    summary_text = clean_report_prose(rep.short_answer)
    summary_box = Table(
        [[_p_with_links(summary_text, summary_style, valid_sids)]],
        colWidths=[content_width],
    )
    summary_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), _SOFT_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 3, _NAVY),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )
    story.append(KeepTogether([_p(summary_heading, h2_style), summary_box]))

    # 2. Temel Bilgiler (2 sütunlu kurumsal bilgi tablosu)
    clean_facts = []
    for fact in rep.key_facts:
        lbl = clean_report_prose(fact.label)
        val = clean_report_prose(fact.value)
        if not lbl or not val:
            continue
        # Eski kayıtlardaki "Mimarlar: İnsan, Toplum Bilimleri" gibi yanlış fakülte eşleşmelerini ele
        if _fold_tr_ascii(lbl) in {"mimarlar", "architects"} and re.search(
            r"fakulte|bilimler|muhendislik|hukuk|faculty|engineering", _fold_tr_ascii(val)
        ):
            continue
        cites = " ".join(f"[{sid}]" for sid in fact.source_ids)
        val_with_cite = f"{val} {cites}".strip()
        clean_facts.append([_p(lbl, fact_label_style), _p_with_links(val_with_cite, fact_val_style, valid_sids)])

    if clean_facts:
        facts_heading = "Temel Bilgiler" if lang == "tr" else "Key Facts"
        facts_table = Table(clean_facts, colWidths=[46 * mm, content_width - 46 * mm], splitByRow=1)
        style_cmds = [
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 5.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, _RULE),
            ("LINEABOVE", (0, 0), (-1, 0), 0.5, _RULE),
        ]
        for idx in range(len(clean_facts)):
            if idx % 2 == 1:
                style_cmds.append(("BACKGROUND", (0, idx), (-1, idx), _ALT_ROW))
        facts_table.setStyle(TableStyle(style_cmds))
        story.append(KeepTogether([_p(facts_heading, h2_style), facts_table]))

    # 3. Zaman Çizelgesi (yalnızca tarihli olaylar varsa)
    if rep.timeline:
        tl_heading = "Zaman Çizelgesi" if lang == "tr" else "Timeline"
        tl_rows = []
        for entry in rep.timeline:
            dt = clean_report_prose(entry.date)
            ev = clean_report_prose(entry.event)
            cites = " ".join(f"[{sid}]" for sid in entry.source_ids)
            ev_with_cite = f"{ev} {cites}".strip()
            tl_rows.append([_p(dt, fact_label_style), _p_with_links(ev_with_cite, fact_val_style, valid_sids)])
        tl_table = Table(tl_rows, colWidths=[38 * mm, content_width - 38 * mm], splitByRow=1)
        tl_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.5, _RULE),
                ]
            )
        )
        story.append(KeepTogether([_p(tl_heading, h2_style), tl_table]))

    # 4. Temel Bulgular (ham alıntı tekrarı olmadan, akıcı ve birleştirilmiş)
    story.append(_p(t("report_heading_findings", lang), h2_style))
    deduped = _dedupe_findings_for_pdf(rep.supported_findings)
    if not deduped:
        story.append(_p(t("no_supported_findings", lang), body_style))
    else:
        for stmt, cites, warn in deduped:
            cite_suffix = " " + " ".join(f"[{sid}]" for sid in cites) if cites else ""
            bullet_html = f'<font color="#1E3A5F"><b>•</b></font>  {escape(stmt)}'
            if cite_suffix:
                safe_cites = escape(cite_suffix)

                def _repl_cite(match: re.Match) -> str:
                    sid = match.group(1)
                    if sid in valid_sids:
                        return f'<a href="#src_{sid}" color="#1D4ED8"><b>[{sid}]</b></a>'
                    return f"[{sid}]"

                bullet_html += _CITE_LINK_RE.sub(_repl_cite, safe_cites)
            block: list = [Paragraph(bullet_html, bullet_style)]
            if warn:
                note_lbl = "Not" if lang == "tr" else "Note"
                block.append(_p(f"{note_lbl}: {clean_report_prose(warn)}", note_style))
            story.append(KeepTogether(block))

    # 5. Sınırlılıklar ve Çelişen Bulgular (yalnızca varsa)
    if rep.conflicts or rep.limitations:
        sec_title = (
            "Sınırlılıklar ve Çelişen Bulgular"
            if lang == "tr"
            else "Limitations & Conflicting Evidence"
        )
        story.append(_p(sec_title, h2_style))
        for conf in rep.conflicts:
            conf_block: list = [
                Paragraph(f"<b>{escape(clean_report_prose(conf.statement))}</b>", body_style),
                _p(clean_report_prose(conf.explanation), body_style),
            ]
            conf_table = Table(
                [
                    [
                        _p_with_links(f"[{conf.side_a.source_id}]", fact_label_style, valid_sids),
                        _p_with_links(f"[{conf.side_b.source_id}]", fact_label_style, valid_sids),
                    ],
                    [
                        _p(f'"{clean_report_prose(conf.side_a.quote)}"', note_style),
                        _p(f'"{clean_report_prose(conf.side_b.quote)}"', note_style),
                    ],
                ],
                colWidths=[content_width / 2, content_width / 2],
                splitByRow=1,
            )
            conf_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), _SOFT_BG),
                        ("BOX", (0, 0), (-1, -1), 0.5, _RULE),
                        ("INNERGRID", (0, 0), (-1, -1), 0.5, _RULE),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("PADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            conf_block.append(conf_table)
            conf_block.append(Spacer(1, 5))
            story.append(KeepTogether(conf_block))

        for lim in rep.limitations:
            v_lbl = verdict_label(lim.verdict, lang)
            lim_p = Paragraph(
                f"<b>{escape(v_lbl)}:</b> {escape(clean_report_prose(lim.statement))} — "
                f"{escape(clean_report_prose(lim.rationale))}",
                body_style,
            )
            lim_box = Table([[lim_p]], colWidths=[content_width])
            lim_box.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), _WARN_BG),
                        ("LINEBEFORE", (0, 0), (0, -1), 2.5, _WARN_BORDER),
                        ("LEFTPADDING", (0, 0), (-1, -1), 9),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(KeepTogether([lim_box, Spacer(1, 4)]))

    # 6. Kompakt Kaynakça (URL kaynak adının içine gizli, boş tarih sütunu olmadan)
    story.append(_p(t("report_heading_bibliography", lang), h2_style))
    if not rep.bibliography:
        story.append(_p("Kaynak kaydedilmedi." if lang == "tr" else "No sources recorded.", body_style))
    else:
        bib_rows = []
        for b in rep.bibliography:
            id_cell = Paragraph(
                f'<a name="src_{escape(b.source_id)}"/>{escape(b.source_id)}',
                bib_id_style,
            )
            bib_rows.append([id_cell, _p_source_line(b, bib_text_style, lang)])
        bib_table = Table(
            bib_rows,
            colWidths=[13 * mm, content_width - 13 * mm],
            splitByRow=1,
        )
        bib_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LINEBELOW", (0, 0), (-1, -1), 0.4, _RULE),
                ]
            )
        )
        story.append(bib_table)

    canvas_cls = _make_numbered_canvas(
        family=family, short_hdr=short_hdr, date_human=date_human, lang=lang, logo_path=logo_path
    )
    doc.build(story, canvasmaker=canvas_cls)
    return buffer.getvalue()
