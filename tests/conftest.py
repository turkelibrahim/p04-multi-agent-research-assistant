"""Ortak pytest test fikstürleri."""

from __future__ import annotations

from pathlib import Path

import pytest

from p04_research.config import AppConfig
from p04_research.db.repository import ResearchRepository

_REAL_DB = Path(__file__).resolve().parents[1] / "data" / "research_assistant.db"


def _db_fingerprint() -> tuple[int, int] | None:
    try:
        stat = _REAL_DB.stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_size


@pytest.fixture(scope="session", autouse=True)
def _real_database_is_never_touched():
    """Testler gerçek proje veritabanını (data/research_assistant.db) asla açmamalı veya taşımamalı."""
    before = _db_fingerprint()
    yield
    after = _db_fingerprint()
    assert after == before, (
        "Testler gerçek SQLite veritabanını değiştirdi; her test ayrı (tmp_path) veritabanı kullanmalıdır."
    )



@pytest.fixture()
def tmp_db_path(tmp_path: Path) -> Path:
    return tmp_path / "test_p04.db"


@pytest.fixture()
def app_config(tmp_db_path: Path) -> AppConfig:
    return AppConfig(
        evren_api_key=None,
        tavily_api_key=None,
        db_path=tmp_db_path,
    )


@pytest.fixture()
def repo(tmp_db_path: Path) -> ResearchRepository:
    repository = ResearchRepository(tmp_db_path)
    repository.ensure_initialized()
    return repository


@pytest.fixture(autouse=True)
def _reset_academic_circuit():
    """Akademik API devre kesicisi süreç geneli durum tutar; testler birbirini etkilemesin."""
    from p04_research.providers.academic_search import CIRCUIT

    CIRCUIT.reset()
    yield
    CIRCUIT.reset()


@pytest.fixture(autouse=True)
def _no_thinking_capability_probe(request, monkeypatch):
    """Yerel model yetenek sorgusu (/api/show) testlerde gerçek Ollama'ya veya sahte taşımaya gitmesin."""
    from p04_research.providers import local_llm

    local_llm._THINKING_CAPABILITY_CACHE.clear()
    if "real_thinking_probe" not in request.keywords:
        monkeypatch.setattr(local_llm.LocalLLMProvider, "_supports_thinking", lambda self, model: False)
    yield
    local_llm._THINKING_CAPABILITY_CACHE.clear()
