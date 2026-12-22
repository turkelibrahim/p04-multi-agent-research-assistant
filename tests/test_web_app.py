"""FastAPI web uygulaması, SSE akışı, doğrulama, gizli kaynak linkleri ve geçmiş yönetimi testleri."""

from __future__ import annotations

import json
import os
import re
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

# app.py başlangıçta SQLite şemasını hazırlar. Kişisel geçmişi açma.
with TemporaryDirectory() as db_dir, patch.dict(os.environ, P04_DB_PATH=str(Path(db_dir) / "boot.db")):
    from app import create_app

from p04_research.db.repository import ResearchRepository  # noqa: E402
from p04_research.providers.mock_demo import DEMO_PRESETS  # noqa: E402


@pytest.fixture(autouse=True)
def isolate_database(monkeypatch):
    monkeypatch.delenv("P04_DB_PATH", raising=False)


def test_web_app_full_lifecycle_validation_stream_export_and_delete(tmp_path, monkeypatch):
    db_path = tmp_path / "web_test.db"
    monkeypatch.setenv("P04_DB_PATH", str(db_path))
    monkeypatch.setenv("P04_FORCE_DEMO_DEFAULT", "1")

    client = TestClient(create_app(base_dir=ROOT_DIR))

    # 1) Ana sayfa HTML ve statik dosyalar sorunsuz sunulur
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "Araştırma Asistanı" in r_index.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # 2) Yapılandırma ve hazır örnekler döner
    r_cfg = client.get("/api/config")
    assert r_cfg.status_code == 200
    cfg_data = r_cfg.json()
    assert cfg_data["default_mode"] == "demo"
    assert len(cfg_data["presets"]) == len(DEMO_PRESETS)

    # 3) Kısa soru reddedilir ve DB'ye kayıt oluşmaz
    r_bad = client.post("/api/research", json={"question": "kısa", "mode": "demo"})
    assert r_bad.status_code == 400
    repo = ResearchRepository(db_path)
    assert repo.list_runs() == []

    # 4) SSE akışı demo araştırmasını canlı olaylarla yürütür ve kaydeder
    r_stream = client.post(
        "/api/research/stream",
        json={
            "question": DEMO_PRESETS[0].default_question_tr,
            "mode": "demo",
            "depth": "standard",
            "language": "tr",
        },
    )
    assert r_stream.status_code == 200
    events = [
        json.loads(line[5:].strip())
        for line in r_stream.text.splitlines()
        if line.startswith("data:")
    ]
    assert any(ev["type"] == "event" and ev["node_name"] == "planner" for ev in events)
    complete_ev = next(ev for ev in events if ev["type"] == "complete")
    bundle_data = complete_ev["data"]
    run_id = bundle_data["metadata"]["run_id"]
    assert len(bundle_data["report"]["findings"]) == 2
    assert len(bundle_data["sources"]) == 2
    # Kurmaca demo kaynakları harici URL sızdırmamalı
    assert all(s["url"] is None for s in bundle_data["sources"])

    # 5) Geçmişten yeniden yükleme yeni koşum oluşturmaz
    r_list = client.get("/api/runs")
    assert r_list.status_code == 200
    assert len(r_list.json()["runs"]) == 1

    r_get = client.get(f"/api/runs/{run_id}")
    assert r_get.status_code == 200
    assert r_get.json()["metadata"]["run_id"] == run_id
    assert len(repo.list_runs()) == 1

    # 6) Markdown ve PDF dışa aktarımları açık URL sızdırmadan çalışır
    r_md = client.get(f"/api/runs/{run_id}/export/md")
    assert r_md.status_code == 200
    md_text = r_md.text
    assert "## Kısa Yanıt" in md_text
    md_without_targets = re.sub(r"\[[^\]]+\]\(https?://[^)]+\)", "", md_text)
    assert "http://" not in md_without_targets and "https://" not in md_without_targets

    r_pdf = client.get(f"/api/runs/{run_id}/export/pdf")
    assert r_pdf.status_code == 200
    assert r_pdf.content.startswith(b"%PDF-")
    pdf_text = "\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(r_pdf.content)).pages)
    for heading in (
        "Yönetici Özeti",
        "Temel Bulgular",
        "Giriş ve Araştırma Yöntemi",
        "Sonuç",
        "Kaynakça",
        "Kanıt ve Doğrulama Günlüğü",
    ):
        assert heading in pdf_text
    assert "Kısa Yanıt" not in pdf_text

    # 7) Kayıt silme işlemi veritabanından temizler
    r_del = client.delete(f"/api/runs/{run_id}")
    assert r_del.status_code == 200
    assert repo.list_runs() == []


def test_app_cold_import_has_no_circular_import(tmp_path):
    import subprocess

    env = os.environ.copy()
    env["P04_DB_PATH"] = str(tmp_path / "import.db")
    env["PYTHONPATH"] = str(ROOT_DIR / "src")
    res = subprocess.run(
        [sys.executable, "-c", "import app; assert app.app is not None"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_runtime_loads_config_once_and_rejects_invalid_options(tmp_path, monkeypatch):
    monkeypatch.setenv("P04_DB_PATH", str(tmp_path / "runtime.db"))
    monkeypatch.setenv("TAVILY_API_KEY", "tvly\x2d...")
    client = TestClient(create_app(base_dir=tmp_path))
    monkeypatch.setenv("TAVILY_API_KEY", "fixture-test-valid-value")
    assert client.get("/api/config").json()["has_tavily_key"] is False
    for route in ("/api/research", "/api/research/stream"):
        for field in ("mode", "depth", "language", "preset_key"):
            response = client.post(route, json={"question": "Geçerli örnek soru nedir?", field: "invalid"})
            assert response.status_code == 422
    assert client.get("/api/runs").json()["runs"] == []


def test_demo_api_uses_explicit_preset_and_treats_keywords_as_free_text(tmp_path, monkeypatch):
    monkeypatch.setenv("P04_DB_PATH", str(tmp_path / "preset.db"))
    client = TestClient(create_app(base_dir=tmp_path))
    request = {"question": "2029 yılında video üretimi nasıl değişecek?", "depth": "fast"}
    custom = client.post("/api/research", json=request).json()
    preset = client.post("/api/research", json={**request, "preset_key": "zero_results"}).json()
    assert custom["sources"]
    assert preset["sources"] == []


def test_provider_health_is_cached_and_reflected_in_config(tmp_path, monkeypatch):
    from app import EvrenLLMProvider, ProviderError

    attempts = []

    def quota(*args, **kwargs):
        attempts.append(1)
        raise ProviderError("quota_error", "EVREN HTTP 429 (kota/kredi): bakiye yetersiz", False)

    monkeypatch.setattr(EvrenLLMProvider, "_parse_structured", quota)
    client = TestClient(create_app(base_dir=tmp_path))
    assert client.get("/api/config").json()["llm_health"]["status"] == "unchecked"
    first = client.get("/api/health/llm").json()
    assert first["error_type"] == "quota_error"
    assert client.get("/api/health/llm").json() == first
    assert client.get("/api/config").json()["llm_health"] == first
    assert len(attempts) == 1


def test_local_brand_assets_are_served(tmp_path):
    client = TestClient(create_app(base_dir=tmp_path))
    ico = client.get("/favicon.ico")
    assert ico.status_code == 200
    assert ico.content.startswith(b"\x00\x00\x01\x00\x02\x00")
    assert client.get("/static/favicon.svg").status_code == 200
    assert client.get("/static/logo.svg").status_code == 200
    assert client.get("/static/apple-touch-icon.png").content.startswith(b"\x89PNG")


def test_enriched_report_followup_and_raw_export(tmp_path):
    client = TestClient(create_app(base_dir=tmp_path))
    payload = {"question": DEMO_PRESETS[0].default_question_tr, "preset_key": "library_pilot"}
    parent = client.post("/api/research", json=payload).json()
    parent_id = parent["metadata"]["run_id"]
    report = parent["report"]
    supported = {sid for finding in report["findings"] for sid in finding["citation_ids"]}
    assert report["key_facts"]
    assert all(not item["value"].startswith("Bu bulgu hakkında") for item in report["follow_up_questions"])
    for section in ("key_facts", "timeline"):
        assert all(set(item["source_ids"]) <= supported and item["source_ids"] for item in report[section])
    child = client.post("/api/research", json={**payload, "parent_run_id": parent_id}).json()
    child_id = child["metadata"]["run_id"]
    assert client.get(f"/api/runs/{parent_id}").json()["children"][0]["run_id"] == child_id
    raw = client.get(f"/api/runs/{child_id}/export/json")
    assert raw.status_code == 200
    assert raw.json()["metadata"]["parent_run_id"] == parent_id
    assert raw.json()["report"]["key_facts"] == child["report"]["key_facts"]
    assert "Temel bilgiler" in client.get(f"/api/runs/{child_id}/export/md").text
    assert client.delete(f"/api/runs/{parent_id}").status_code == 200
    assert client.get(f"/api/runs/{child_id}").json()["metadata"]["parent_run_id"] is None


def test_workspace_settings_keep_credentials_out_of_api_and_database(tmp_path, monkeypatch):
    import io
    import zipfile

    monkeypatch.delenv("EVREN_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    workspace = create_app(base_dir=tmp_path)
    client = TestClient(workspace)
    fake_key = "evren-unit-test-credential-12345"
    updated = client.put("/api/settings", json={
        "evren_api_key": fake_key, "fallback_policy": "continue", "default_language": "en",
        "preferred_domains": ["example.org"], "max_results_per_query": 2,
    })
    assert updated.status_code == 200
    assert fake_key not in updated.text
    assert fake_key in (tmp_path / ".env").read_text()
    assert fake_key.encode() not in (tmp_path / "data/research_assistant.db").read_bytes()
    restored = TestClient(create_app(base_dir=tmp_path))
    assert restored.get("/api/settings").json()["evren_key_mask"] == "••••••••"
    assert "EVREN_API_KEY" in (tmp_path / ".env").read_text()
    assert restored.get("/api/config").json()["default_language"] == "en"
    assert restored.get("/api/settings").json()["preferred_domains"] == ["example.org"]
    assert restored.put("/api/settings", json={"excluded_domains": ["https://example.org/"]}).status_code == 422
    assert restored.put("/api/settings", json={"max_model_calls": 0}).status_code == 422
    assert restored.put("/api/settings", headers={"Origin": "https://example.org"},
                        json={"fallback_policy": "stop"}).status_code == 403
    run_id = client.post("/api/research", json={"question": DEMO_PRESETS[0].default_question_en}).json()["metadata"]["run_id"]
    archive = client.get("/api/history/export.zip")
    with zipfile.ZipFile(io.BytesIO(archive.content)) as file:
        assert file.namelist() == [run_id + ".json"]
        assert fake_key.encode() not in file.read(run_id + ".json")


def test_stream_id_and_settings_migration(tmp_path):
    client = TestClient(create_app(base_dir=tmp_path))
    response = client.post("/api/research/stream", json={"question": DEMO_PRESETS[0].default_question_tr})
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[0]["type"] == "started"
    run_id = events[0]["run_id"]
    assert re.fullmatch(r"run_\d{8}_\d{6}_[0-9a-f]{6}", run_id)
    assert events[-1]["data"]["metadata"]["run_id"] == run_id
    assert client.get(f"/api/runs/{run_id}").status_code == 200
    assert client.get("/api/settings").json()["database_bytes"] > 0


def test_provider_report_items_cannot_cite_an_unrelated_source():
    from p04_research.models import ReporterSynthesisOutput, ReportFindingItem, SourcedFact
    from p04_research.workflow.report_items import report_items

    findings = [
        ReportFindingItem(claim_id="C1", sq_id="SQ1", statement="Yapım 1944 yılında başladı.", citation_ids=["S1"]),
        ReportFindingItem(claim_id="C2", sq_id="SQ1", statement="Yapı Ankara'dadır.", citation_ids=["S2"]),
    ]
    proposed = ReporterSynthesisOutput(title="Tarih", short_answer="", key_facts=[
        SourcedFact(label="Tarih", value="1944", source_ids=["S2"]),
        SourcedFact(label="Tarih", value="1944", source_ids=["S1"]),
        SourcedFact(label="Tarih", value="2000"),
    ])
    accepted = report_items(findings, "tr", proposed)
    explicit = [item for item in accepted["key_facts"] if item.value == "1944"]
    assert [item.source_ids for item in explicit] == [["S1"]]
    assert all(item.value != "2000" for item in accepted["key_facts"])


def test_v4_runs_migrate_without_losing_existing_reports(tmp_path):
    import sqlite3

    create_app(base_dir=tmp_path)
    db_path = tmp_path / "data/research_assistant.db"
    client = TestClient(create_app(base_dir=tmp_path))
    run = client.post("/api/research", json={"question": DEMO_PRESETS[0].default_question_tr}).json()
    run_id = run["metadata"]["run_id"]
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM schema_migrations WHERE version >= 5")
        conn.execute("DROP TABLE app_settings")
    migrated = TestClient(create_app(base_dir=tmp_path))
    assert migrated.get("/api/settings").status_code == 200
    assert migrated.get(f"/api/runs/{run_id}").json()["report"]["key_facts"]
    with sqlite3.connect(db_path) as conn:
        assert conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()[0] == 8
    # Yükseltmeden önce mevcut veriler yedeklenir; hiçbir kayıt silinmez
    assert list((tmp_path / "data/backups").glob("research_assistant.v*.db"))


def test_running_stream_status_and_cooperative_cancel(tmp_path, monkeypatch):
    import queue
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import app as web_app

    from p04_research.models import RunEvent

    started = queue.Queue()
    proceed = threading.Event()

    def simulate_run(*, run_id, on_event, **kwargs):
        started.put(run_id)
        assert proceed.wait(5)
        on_event(RunEvent(seq=1, node_name="planner", round_no=1, status="start", started_at="", message="ready"))
        raise AssertionError("Cancellation did not stop work at the next checkpoint.")

    monkeypatch.setattr(web_app, "execute_research_run", simulate_run)
    application = create_app(base_dir=tmp_path)
    client = TestClient(application)
    with ThreadPoolExecutor() as workers:
        stream = workers.submit(TestClient(application).post, "/api/research/stream",
                                json={"question": DEMO_PRESETS[0].default_question_tr})
        try:
            run_id = started.get(timeout=5)
            assert client.get(f"/api/runs/{run_id}").json()["job"]["status"] == "running"
            assert client.post(f"/api/runs/{run_id}/cancel").json()["status"] == "stopping"
        finally:
            proceed.set()
        assert '"type": "cancelled"' in stream.result(timeout=5).text
        assert client.get(f"/api/runs/{run_id}").json()["job"]["status"] == "cancelled"


def test_unsaved_stream_can_retry_without_rerunning(tmp_path, monkeypatch):
    first = True
    original = ResearchRepository.save_run_bundle

    def save_once_fails(self, bundle):
        nonlocal first
        if first:
            first = False
            return False, "Test storage failure"
        return original(self, bundle)

    monkeypatch.setattr(ResearchRepository, "save_run_bundle", save_once_fails)
    client = TestClient(create_app(base_dir=tmp_path))
    stream = client.post("/api/research/stream", json={"question": DEMO_PRESETS[0].default_question_tr})
    last = [json.loads(line[6:]) for line in stream.text.splitlines() if line.startswith("data: ")][-1]["data"]
    run_id = last["metadata"]["run_id"]
    assert not last["persisted"]
    assert client.get(f"/api/runs/{run_id}/export/md").status_code == 404
    retried = client.post(f"/api/runs/{run_id}/retry-save").json()
    assert retried["persisted"]
    assert retried["metadata"]["run_id"] == run_id
    assert client.get(f"/api/runs/{run_id}/export/md").status_code == 200
    assert client.delete(f"/api/runs/{run_id}").status_code == 200
    assert client.get(f"/api/runs/{run_id}").status_code == 404


def test_v5_quality_score_backfill_and_detail_metadata(tmp_path):
    import sqlite3

    client = TestClient(create_app(base_dir=tmp_path))
    run = client.post("/api/research", json={"question": DEMO_PRESETS[0].default_question_tr}).json()
    run_id = run["metadata"]["run_id"]
    score = run["report"]["quality_score"]
    assert score is not None
    db = tmp_path / "data/research_assistant.db"
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT quality_score FROM research_runs WHERE run_id = ?", (run_id,)).fetchone()[0] == score
        conn.execute("ALTER TABLE research_runs DROP COLUMN quality_score")
        conn.execute("DELETE FROM schema_migrations WHERE version = 6")
    migrated = TestClient(create_app(base_dir=tmp_path))
    detail = migrated.get(f"/api/runs/{run_id}").json()
    assert detail["metadata"]["research_quality"] == run["report"]["research_quality"]
    assert migrated.get("/api/runs").json()["runs"][0]["quality_score"] == score
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT quality_score FROM research_runs WHERE run_id = ?", (run_id,)).fetchone()[0] == score


def test_llm_model_catalog_reports_missing_key(tmp_path, monkeypatch):
    monkeypatch.delenv("EVREN_API_KEY", raising=False)
    client = TestClient(create_app(base_dir=tmp_path))
    catalog = client.get("/api/llm/models").json()
    assert catalog == {"models": [], "selected": None, "auto": None, "error": "missing_key"}
    config = client.get("/api/config").json()
    assert config["has_llm_key"] is False and config["llm_provider"] == "EVREN"


def test_terms_acceptance_requires_explicit_confirmation_and_health_refresh(tmp_path, monkeypatch):
    from app import EvrenLLMProvider, ProviderError

    calls = {"accept": [], "health": 0}

    def health(*args, **kwargs):
        calls["health"] += 1
        raise ProviderError("terms_required", "EVREN kullanım şartlarını kabul etmeniz gerekiyor.", False)

    monkeypatch.setattr(EvrenLLMProvider, "_parse_structured", health)
    monkeypatch.setattr(EvrenLLMProvider, "terms_text", lambda self: {"version": 1, "content": "metin"})
    monkeypatch.setattr(EvrenLLMProvider, "accept_terms", lambda self, version: calls["accept"].append(version))
    client = TestClient(create_app(base_dir=tmp_path))
    assert client.get("/api/health/llm").json()["error_type"] == "terms_required"
    client.get("/api/health/llm")
    assert calls["health"] == 1
    client.get("/api/health/llm?refresh=1")
    assert calls["health"] == 2
    assert client.get("/api/llm/terms").json() == {"version": 1, "content": "metin"}
    assert client.post("/api/llm/terms/accept", json={"version": 1, "confirmed": False}).status_code == 400
    assert calls["accept"] == []
    assert client.post("/api/llm/terms/accept", headers={"Origin": "https://example.org"},
                       json={"version": 1, "confirmed": True}).status_code == 403
    assert client.post("/api/llm/terms/accept", json={"version": 1, "confirmed": True}).json()["accepted"] is True
    assert calls["accept"] == [1]


def test_academic_pdf_evidence_and_links(tmp_path):
    client = TestClient(create_app(base_dir=tmp_path))
    preset = client.get("/api/config").json()["presets"][0]
    run = client.post("/api/research", json={
        "mode": "demo", "question": preset["question_tr"], "preset_key": preset["key"],
    }).json()
    for style in ("apa", "ieee"):
        response = client.get(f"/api/runs/{run['metadata']['run_id']}/export/pdf?style={style}")
        reader = PdfReader(BytesIO(response.content))
        pages = [page.extract_text() for page in reader.pages]
        assert "KURGUSAL DEMO" in pages[0] and "İncelenen kaynak" in pages[0]
        text = " ".join(pages)
        assert "Kanıt alıntısı" in text and "Yanıtlandı" in text
        assert "partially_answered" not in text
        assert all(f"Sayfa {i} / {len(pages)}" in page for i, page in enumerate(pages, 1))
        assert any(
            annotation.get_object().get("/A", {}).get("/URI", "").startswith("https://")
            for page in reader.pages for annotation in page.get("/Annots", [])
        )


@pytest.mark.parametrize("preset", DEMO_PRESETS, ids=lambda preset: preset.key)
@pytest.mark.parametrize("language", ["tr", "en"])
@pytest.mark.parametrize("depth", ["fast", "standard"])
def test_demo_matrix_and_exports(tmp_path, preset, language, depth):
    with TestClient(create_app(base_dir=tmp_path)) as client:
        question = getattr(preset, f"default_question_{language}")
        result = client.post("/api/research", json={
            "question": question, "mode": "demo", "preset_key": preset.key,
            "language": language, "depth": depth,
        }).raise_for_status().json()
        meta = result["metadata"]
        assert result["persisted"] and meta["status"] == "completed"
        assert (meta["language"], meta["depth"]) == (language, depth)
        assert (meta["source_count"] == 0) == (preset.key == "zero_results")
        path = f"/api/runs/{meta['run_id']}/export/"
        assert client.get(path + "json").raise_for_status().json()
        assert client.get(path + "md").raise_for_status().text.strip()
        pdf = PdfReader(BytesIO(client.get(path + "pdf").raise_for_status().content))
        assert pdf.pages and all(page.extract_text().strip() for page in pdf.pages)
