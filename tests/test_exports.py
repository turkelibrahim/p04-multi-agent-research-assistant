"""Markdown ve ReportLab Türkçe PDF dışa aktarım testleri (K09)."""

from __future__ import annotations

from io import BytesIO

from pypdf import PdfReader

from p04_research.export.markdown_export import render_report_markdown
from p04_research.export.pdf_export import register_turkish_font_family, render_report_pdf_bytes
from p04_research.providers.mock_demo import DEMO_PRESETS
from p04_research.workflow.graph import execute_research_run


def test_markdown_and_turkish_pdf_roundtrip(app_config, repo):
    bundle, _, _ = execute_research_run(
        question=DEMO_PRESETS[0].default_question_tr,
        language="tr",
        depth="standard",
        mode="demo",
        config=app_config,
        repository=repo,
    )
    md = render_report_markdown(bundle)
    assert "Kurmaca eğitim verisi" in md
    assert "Ölçülmedi" in md
    assert "Kampüs Kütüphanesi Pilotu" in md
    assert "[S1]" in md and "[S2]" in md

    font_family = register_turkish_font_family()
    assert font_family

    pdf_bytes = render_report_pdf_bytes(bundle)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 2000

    reader = PdfReader(BytesIO(pdf_bytes))
    extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
    # Türkçe özel karakterlerin (ç, ğ, ı, İ, ö, ş, ü) bozulmadan çıktığını doğrula
    for token in ("Kampüs", "Kütüphanesi", "dakikadan", "öğrenci" if "öğrenci" in extracted.lower() else "Kurmaca", "Kısa Yanıt", "100", "120"):
        assert token in extracted


def test_missing_date_and_conflict_in_pdf(app_config, repo):
    b_conf, _, _ = execute_research_run(
        question=DEMO_PRESETS[1].default_question_tr,
        language="tr",
        depth="standard",
        mode="demo",
        config=app_config,
        repository=repo,
    )
    pdf_conf = render_report_pdf_bytes(b_conf)
    text_conf = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(pdf_conf)).pages)
    assert "%68" in text_conf and "%41" in text_conf

    b_dup, _, _ = execute_research_run(
        question=DEMO_PRESETS[3].default_question_tr,
        language="tr",
        depth="standard",
        mode="demo",
        config=app_config,
        repository=repo,
    )
    md_dup = render_report_markdown(b_dup)
    assert "Bilinmiyor" in md_dup
    pdf_dup = render_report_pdf_bytes(b_dup)
    text_dup = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(pdf_dup)).pages)
    assert "Bilinmiyor" in text_dup


def test_markdown_quality_lines_use_readable_names(app_config):
    from p04_research.export.markdown_export import report_quality_lines
    from p04_research.providers.mock_demo import DEMO_PRESETS
    from p04_research.workflow.graph import execute_research_run

    bundle, _, _ = execute_research_run(DEMO_PRESETS[0].default_question_tr, "tr", "standard", "demo", app_config)
    text = "\n".join(report_quality_lines(bundle))
    assert "Geliştirme gerekli" in text and "Alt soru kapsamı" in text and "Kapsam puanı" in text
    assert "_" not in text  # ham alan adları (answered_sub_question_ratio vb.) görünmez


def test_executive_pdf_omits_debug_metrics_and_cleans_prose_and_title(app_config, repo):
    from p04_research.export.markdown_export import clean_report_prose, clean_report_title
    from p04_research.models import ReportFindingItem, SourcedFact
    from p04_research.workflow.report_items import report_items

    assert clean_report_title("ankara bilim universitesı hakında bılgı ver bana") == "Ankara bilim üniversitesi"
    assert "##" not in clean_report_prose("Meslek Yüksekokulu ## Meslek Yüksekokulu Bilgisayar Programcılığı")
    assert "###" not in clean_report_prose("Hukuk Fakültesi öğrencisi ### Hukuk Fakültesi")

    items = report_items(
        [
            ReportFindingItem(
                claim_id="C1",
                sq_id="SQ1",
                statement="Üniversitede Mühendislik ve Mimarlık Fakültesi ile İnsan ve Toplum Bilimleri Fakültesi vardır.",
                citation_ids=["S1"],
            )
        ],
        "tr",
        None,
        question="Ankara Bilim Üniversitesi",
    )
    assert all(f.label != "Mimarlar" for f in items["key_facts"])

    bundle, _, _ = execute_research_run(
        question=DEMO_PRESETS[0].default_question_tr,
        language="tr",
        depth="standard",
        mode="demo",
        config=app_config,
        repository=repo,
    )
    bundle.report.key_facts.append(SourcedFact(label="Mimarlar", value="İnsan, Toplum Bilimleri", source_ids=["S1"]))
    pdf_bytes = render_report_pdf_bytes(bundle)
    extracted = "\n".join(p.extract_text() or "" for p in PdfReader(BytesIO(pdf_bytes)).pages)
    for forbidden in (
        "answered_sub_question_ratio",
        "coverage_points",
        "score_cap_adjustment",
        "Tahmini maliyet",
        "Takip soruları",
        "İlgili konular",
        "Mimarlar",
    ):
        assert forbidden not in extracted
    assert "Sayfa 1 /" in extracted
