"""Render the same evidence-grounded article sections as the Word export to PDF."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from p04_research.export.academic_report import build_sections
from p04_research.export.markdown_export import clean_report_title
from p04_research.export.pdf_export import (
    _format_human_date,
    _make_numbered_canvas,
    register_turkish_font_family,
)
from p04_research.models import RunBundle, RunMode


def _reference_markup(text: str) -> str:
    """Only turn HTTP(S) addresses and DOI identifiers into external links."""
    parts = []
    end = 0
    for match in re.finditer(r"https?://[^\s<>\"*]+|(?<=doi: )10\.\d{4,9}/\S+", text):
        label = match.group().rstrip(".,;")
        target = label if label.startswith("http") else "https://doi.org/" + label
        parts.append(re.sub(r"\*([^*]+)\*", r"<i>\1</i>", escape(text[end : match.start()])))
        parts.append(f'<link href={quoteattr(target)} color="#174BA4">{escape(label)}</link>')
        end = match.start() + len(label)
    parts.append(re.sub(r"\*([^*]+)\*", r"<i>\1</i>", escape(text[end:])))
    return "".join(parts)


def render_academic_pdf_bytes(
    bundle: RunBundle, style: str = "apa", comparison: dict | None = None
) -> bytes:
    """Create an A4 article PDF from the sections shared with DOCX and academic Markdown."""
    family = register_turkish_font_family()
    bold = f"{family}-Bold" if f"{family}-Bold" in pdfmetrics.getRegisteredFontNames() else family
    ink = colors.HexColor("#17263C")
    muted = colors.HexColor("#53657B")
    rule = colors.HexColor("#D8E1EC")
    pale = colors.HexColor("#F1F5FA")
    blue = colors.HexColor("#174BA4")
    title_style = ParagraphStyle(
        "ArticleTitle", fontName=bold, fontSize=21, leading=26, textColor=ink, spaceAfter=9
    )
    meta_style = ParagraphStyle(
        "ArticleMeta", fontName=family, fontSize=8.5, leading=12, textColor=muted, spaceAfter=10
    )
    heading_style = ParagraphStyle(
        "ArticleHeading",
        fontName=bold,
        fontSize=13,
        leading=17,
        textColor=ink,
        spaceBefore=15,
        spaceAfter=7,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "ArticleBody",
        fontName=family,
        fontSize=10,
        leading=15,
        allowOrphans=False,
        allowWidows=False,
        textColor=ink,
        spaceAfter=8,
        splitLongWords=True,
    )
    bullet_style = ParagraphStyle(
        "ArticleBullet",
        parent=body_style,
        leftIndent=11 * mm,
        firstLineIndent=-5 * mm,
        spaceAfter=6,
    )
    reference_style = ParagraphStyle(
        "ArticleReference",
        parent=body_style,
        leftIndent=7 * mm,
        firstLineIndent=-7 * mm,
        spaceAfter=7,
    )
    cell_style = ParagraphStyle(
        "ArticleCell",
        parent=body_style,
        fontSize=8.6,
        leading=12,
        spaceAfter=0,
        splitLongWords=True,
    )
    header_style = ParagraphStyle(
        "ArticleCellHeader", parent=cell_style, fontName=bold, textColor=colors.white
    )

    eyebrow = ParagraphStyle(
        "Kicker", parent=meta_style, fontName=bold, textColor=blue, keepWithNext=True
    )
    question = ParagraphStyle(
        "Question",
        parent=body_style,
        fontName=bold,
        textColor=blue,
        spaceBefore=7,
        keepWithNext=True,
    )
    note = ParagraphStyle(
        "Review",
        parent=body_style,
        fontSize=9,
        leading=13,
        textColor=muted,
        leftIndent=10,
        spaceAfter=5,
    )
    quote = ParagraphStyle(
        "Quote",
        parent=note,
        textColor=ink,
        leftIndent=16,
        rightIndent=10,
        backColor=pale,
        borderPadding=6,
        spaceBefore=6,
        spaceAfter=12,
    )
    title = clean_report_title(bundle.report.title) if bundle.report else bundle.metadata.question
    meta = bundle.metadata
    lang = meta.language.value
    date = _format_human_date(meta.started_at[:10], lang)
    short_header = title if len(title) <= 70 else f"{title[:67]}..."
    logo = Path(__file__).resolve().parents[3] / "web" / "apple-touch-icon.png"
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=19 * mm,
        title=title,
    )
    width = doc.width - 12  # SimpleDocTemplate frames use six points of padding per side.
    tr = lang == "tr"
    kind = "ARAŞTIRMA RAPORU" if tr else "RESEARCH REPORT"
    if meta.mode == RunMode.DEMO:
        kind += "    /    KURGUSAL DEMO VERİSİ" if tr else "    /    FICTIONAL DEMO DATA"
    scope = (
        {"academic": "Akademik", "hybrid": "Hibrit", "web": "Web"}.get(meta.research_mode.value)
        if tr
        else None
    )
    scope = scope or meta.research_mode.value.title()
    story = [
        HRFlowable(width="100%", thickness=2, color=blue, spaceAfter=10),
        Paragraph(escape(f"{kind}    /    {scope}    /    {style.upper()}"), eyebrow),
        Paragraph(escape(title), title_style),
    ]
    if title.strip().casefold() != meta.question.strip().casefold():
        label = "Araştırma sorusu" if tr else "Research question"
        story.append(Paragraph(f"<b>{label}</b>   {escape(meta.question)}", body_style))

    if bundle.report:
        report = bundle.report
        used = sum(not s.exclusion_reason and not s.duplicate_of_source_id for s in bundle.sources)
        covered = sum(bool(q.findings) for q in report.sub_questions)
        metrics = [
            (str(used), "İncelenen kaynak" if tr else "Sources reviewed"),
            (str(len(report.supported_findings)), "Destekli iddia" if tr else "Supported claims"),
            (
                f"{covered}/{len(report.sub_questions)}" if report.sub_questions else "—",
                "Bulgu içeren alt soru" if tr else "Questions with findings",
            ),
        ]
        tiles = [
            Paragraph(
                f'<font size="15" color="#174BA4"><b>{value}</b></font><br/>{label}',
                ParagraphStyle("Metric", parent=cell_style, leading=16),
            )
            for value, label in metrics
        ]
        story.append(
            Table(
                [tiles],
                colWidths=[width / 3] * 3,
                style=[
                    ("BACKGROUND", (0, 0), (-1, -1), pale),
                    ("INNERGRID", (0, 0), (-1, -1), 1, colors.white),
                    ("LEFTPADDING", (0, 0), (-1, -1), 11),
                    ("TOPPADDING", (0, 0), (-1, -1), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ],
            )
        )

    statuses = {
        "answered": "Yanıtlandı",
        "partially_answered": "Kısmen yanıtlandı",
        "unanswered": "Yanıtsız",
        "conflicting": "Çelişkili",
    }
    linked_claim = ParagraphStyle("LinkedClaim", parent=body_style, keepWithNext=True)
    linked_note = ParagraphStyle("LinkedNote", parent=note, keepWithNext=True)
    sections = build_sections(bundle, style, comparison)
    main_number = 0
    for section in sections:
        if section.key == "appendix":
            story.append(PageBreak())
            story.append(HRFlowable(width="100%", thickness=1, color=rule, spaceAfter=6))
            heading = f'<font color="#174BA4">APPENDIX</font>   {escape(section.heading)}' if not tr else (
                f'<font color="#174BA4">EK</font>   {escape(section.heading)}'
            )
        else:
            main_number += 1
            heading = f'<font color="#174BA4">{main_number:02d}</font>   {escape(section.heading)}'
        story.append(Paragraph(heading, heading_style))
        for paragraph in section.paragraphs:
            if paragraph.strip():
                text = escape(paragraph)
                if section.key == "executive_summary" and paragraph.startswith(("Anahtar kavramlar:", "Keywords:")):
                    text = re.sub(r"^([^:]{1,22}:)", r"<b>\1</b>", text)
                    story.append(Paragraph(text, meta_style))
                    continue
                story.append(Paragraph(text, body_style))
        if section.key == "references" and not section.bullets:
            story.append(
                Paragraph("Atıf yapılan kaynak yok." if tr else "No cited sources.", body_style)
            )
        if section.table:
            rows = [list(row) for row in section.table]
            if section.key in ("evidence", "appendix") and bundle.report:
                for row, sq in zip(rows[1:], bundle.report.sub_questions):
                    row[0] = f"{sq.sq_id} · {sq.text}"
                    row[1] = (
                        statuses.get(row[1], row[1])
                        if tr
                        else row[1].replace("_", " ").capitalize()
                    )
            if len(rows[0]) <= 4:
                col_widths = (
                    [width * 0.40, width * 0.19, width * 0.12, width * 0.29]
                    if len(rows[0]) == 4
                    else [width / len(rows[0])] * len(rows[0])
                )
                cells = [
                    [
                        Paragraph(escape(str(value)), header_style if index == 0 else cell_style)
                        for value in row
                    ]
                    for index, row in enumerate(rows)
                ]
                table = Table(
                    cells, colWidths=col_widths, repeatRows=1, splitInRow=1, hAlign="LEFT"
                )
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), ink),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, pale]),
                            ("ALIGN", (2, 1), (2, -1), "CENTER"),
                            ("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("GRID", (0, 0), (-1, -1), 0.35, rule),
                            ("LEFTPADDING", (0, 0), (-1, -1), 5),
                            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                            ("TOPPADDING", (0, 0), (-1, -1), 6),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ]
                    )
                )
                story.extend([table, Spacer(1, 9)])
            else:
                # Seven-column comparison data is readable as labeled article entries on portrait A4.
                for row_number, row in enumerate(rows[1:], start=1):
                    story.append(Paragraph(escape(f"{row_number}. {row[0]}"), question))
                    for label, value in zip(rows[0][1:], row[1:]):
                        story.append(
                            Paragraph(f"<b>{escape(label)}</b>   {escape(str(value))}", note)
                        )
                    story.append(Spacer(1, 7))
        for item in section.bullets:
            if section.key == "references":
                story.append(Paragraph(_reference_markup(item), reference_style))
            elif section.key in ("findings", "appendix"):
                if " — " in item and item.endswith(("doğrulanmış bulgu)", "verified findings)")):
                    story.append(Paragraph(escape(item), question))
                    continue
                statement, _, excerpt = item.partition(
                    " Kanıt alıntısı: " if tr else " Evidence excerpt: "
                )
                claim, _, review = statement.partition(" Denetim: " if tr else " Verification: ")
                story.append(
                    Paragraph(escape(claim), linked_claim if review or excerpt else body_style)
                )
                if review:
                    label = "Denetim" if tr else "Verification"
                    story.append(
                        Paragraph(
                            f"<b>{label}</b>   {escape(review)}", linked_note if excerpt else note
                        )
                    )
                if excerpt:
                    label = "Kanıt alıntısı" if tr else "Evidence excerpt"
                    story.append(Paragraph(f"<b>{label}</b>   {escape(excerpt)}", quote))
            else:
                story.append(Paragraph(escape(f"• {item}"), bullet_style))

    doc.build(
        story,
        canvasmaker=_make_numbered_canvas(
            family=family,
            short_hdr=short_header,
            date_human=date,
            lang=lang,
            logo_path=logo if logo.is_file() else None,
        ),
    )
    return buffer.getvalue()
