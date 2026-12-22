"""Render the same evidence-grounded article sections as the Word export to PDF."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import HRFlowable, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from p04_research.export.academic_report import build_sections
from p04_research.export.markdown_export import clean_report_title
from p04_research.export.pdf_export import (
    _format_human_date,
    _make_numbered_canvas,
    register_turkish_font_family,
)
from p04_research.models import RunBundle, RunMode


def render_academic_pdf_bytes(bundle: RunBundle, style: str = "apa", comparison: dict | None = None) -> bytes:
    """Create an A4 article PDF from the sections shared with DOCX and academic Markdown."""
    family = register_turkish_font_family()
    bold = f"{family}-Bold" if f"{family}-Bold" in pdfmetrics.getRegisteredFontNames() else family
    ink = colors.HexColor("#17263C")
    muted = colors.HexColor("#53657B")
    rule = colors.HexColor("#D8E1EC")
    pale = colors.HexColor("#F1F5FA")
    title_style = ParagraphStyle("ArticleTitle", fontName=bold, fontSize=17, leading=22, textColor=ink, spaceAfter=9)
    meta_style = ParagraphStyle("ArticleMeta", fontName=family, fontSize=8.5, leading=12, textColor=muted, spaceAfter=10)
    heading_style = ParagraphStyle("ArticleHeading", fontName=bold, fontSize=12, leading=16,
                                   textColor=ink, spaceBefore=15, spaceAfter=7, keepWithNext=True)
    body_style = ParagraphStyle("ArticleBody", fontName=family, fontSize=9.5, leading=14.5,
                                textColor=ink, spaceAfter=8, splitLongWords=True)
    bullet_style = ParagraphStyle("ArticleBullet", parent=body_style, leftIndent=11 * mm,
                                  firstLineIndent=-5 * mm, spaceAfter=6)
    reference_style = ParagraphStyle("ArticleReference", parent=body_style, leftIndent=7 * mm,
                                     firstLineIndent=-7 * mm, spaceAfter=7)
    cell_style = ParagraphStyle("ArticleCell", parent=body_style, fontSize=7.7, leading=10,
                                spaceAfter=0, splitLongWords=True)
    header_style = ParagraphStyle("ArticleCellHeader", parent=cell_style, fontName=bold)

    title = clean_report_title(bundle.report.title) if bundle.report else bundle.metadata.question
    meta = bundle.metadata
    lang = meta.language.value
    date = _format_human_date(meta.started_at[:10], lang)
    short_header = title if len(title) <= 70 else f"{title[:67]}..."
    logo = Path(__file__).resolve().parents[3] / "web" / "apple-touch-icon.png"
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm,
                            topMargin=20 * mm, bottomMargin=19 * mm, title=title)
    width = A4[0] - 36 * mm
    story: list = [Paragraph(escape(title), title_style)]
    story.append(Paragraph(escape(f"{meta.started_at[:10]} · {meta.mode.value} · "
                                  f"{meta.research_mode.value} · {meta.model_name} · {style.upper()}"), meta_style))
    story.append(HRFlowable(width="100%", thickness=1, color=rule, spaceAfter=10))
    if meta.mode == RunMode.DEMO:
        story.append(Paragraph("Kurgusal demo verisi" if lang == "tr" else "Fictional demo data", meta_style))

    for number, section in enumerate(build_sections(bundle, style, comparison), start=1):
        story.append(Paragraph(escape(f"{number}. {section.heading}"), heading_style))
        for paragraph in section.paragraphs:
            if paragraph.strip():
                story.append(Paragraph(escape(paragraph), body_style))
        if section.table:
            rows = section.table
            if len(rows[0]) <= 4:
                col_widths = ([width * .45, width * .18, width * .13, width * .24]
                              if len(rows[0]) == 4 else [width / len(rows[0])] * len(rows[0]))
                cells = [[Paragraph(escape(str(value)), header_style if index == 0 else cell_style)
                          for value in row] for index, row in enumerate(rows)]
                table = Table(cells, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
                table.setStyle(TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), pale),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), .35, rule),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ]))
                story.extend([table, Spacer(1, 7)])
            else:
                # Seven-column comparison data is readable as labeled article entries on portrait A4.
                for row_number, row in enumerate(rows[1:], start=1):
                    story.append(Paragraph(escape(f"{row_number}. {row[0]}"), header_style))
                    for label, value in zip(rows[0][1:], row[1:]):
                        story.append(Paragraph(escape(f"{label}: {value}"), cell_style))
                    story.append(Spacer(1, 7))
        for item in section.bullets:
            if section.key == "references":
                story.append(Paragraph(escape(item), reference_style))
            else:
                story.append(Paragraph(escape(f"• {item}"), bullet_style))

    doc.build(story, canvasmaker=_make_numbered_canvas(
        family=family, short_hdr=short_header, date_human=date, lang=lang,
        logo_path=logo if logo.is_file() else None,
    ))
    return buffer.getvalue()
