"""Sağlayıcı eşdeğerliği: yeni özellikler (belge/sohbet soru-cevabı, makale karşılaştırma, plan önizleme)
hem EVREN hem Yerel LLM (Ollama) istemci yolunda aynı sözleşmeyle çalışmalı.

Ağ çağrıları httpx.MockTransport ile taklit edilir: bu testler canlı EVREN veya Ollama doğrulaması DEĞİLDİR;
istek biçimini (uç nokta, kimlik doğrulama, yanıt biçimi) ve yanıt işleme yolunu doğrular.
"""

from __future__ import annotations

import json

import httpx
import pytest

from p04_research.analysis.grounded_qa import Passage, answer_with_passages
from p04_research.analysis.paper_comparison import _llm_extract
from p04_research.config import AppConfig
from p04_research.providers.academic_search import topic_relevance
from p04_research.providers.llm_factory import make_llm, provider_available
from p04_research.workflow.plan_preview import preview_plan

PASSAGE_TEXT = ("Quote verification reduced unsupported claims from 18 percent to 6 percent in the benchmark. "
                "The study used 240 questions.")

_PLAN = {
    "plan_summary": "RAG etkinliği", "scope_notes": "", "research_purpose": "", "timeframe": "", "key_concepts": ["RAG"],
    "sub_questions": [{"sq_id": "SQ1", "text": "How much does RAG reduce hallucination?", "scope_note": "",
                       "search_intent": "", "required_evidence": "", "assigned_agents": ["academic"]}],
    "initial_queries": ["retrieval augmented generation hallucination"],
}


def _content_for(system: str) -> dict:
    if "Extract structured facts" in system:
        return {"research_objective": {"value": "Test quote verification", "quote": "Quote verification reduced unsupported claims"},
                "dataset": {"value": "240 questions", "quote": "The study used 240 questions."},
                "key_findings": {"value": "Unsupported claims fell", "quote": "an invented sentence that is not in the text"}}
    if "sub_questions" in system or "planner" in system.lower() or "plan" in system.lower()[:400]:
        return _PLAN
    return {"answer": "Unsupported claims fell from 18% to 6%.",
            "citations": [{"ref": "P1", "quote": "reduced unsupported claims from 18 percent to 6 percent"}],
            "insufficient_evidence": False, "needs_new_research": False, "suggested_query": ""}


@pytest.fixture
def mock_llm_http(monkeypatch):
    calls: list[dict] = []
    real_client = httpx.Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "qwen2.5:3b"}, {"id": "glm-test"}], "models": []})
        body = json.loads(request.content)
        system = next((m["content"] for m in body["messages"] if m["role"] == "system"), "")
        calls.append({"url": str(request.url), "auth": request.headers.get("Authorization"),
                      "response_format": (body.get("response_format") or {}).get("type"), "model": body.get("model")})
        return httpx.Response(200, json={
            "choices": [{"message": {"role": "assistant", "content": json.dumps(_content_for(system))}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
        })

    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(*args, transport=httpx.MockTransport(handler), **kwargs)

    monkeypatch.setattr(httpx, "Client", factory)
    return calls


def _config(provider: str) -> AppConfig:
    return AppConfig(llm_provider=provider, evren_api_key="evren-test-key-1234567890", llm_model="glm-test",
                     local_llm_base_url="http://127.0.0.1:11434/v1", local_llm_model="qwen2.5:3b",
                     fallback_policy="stop")


@pytest.mark.parametrize("provider", ["evren", "local_llm"])
def test_grounded_answer_contract_is_provider_agnostic(mock_llm_http, provider):
    result = answer_with_passages(_config(provider), "How much did unsupported claims fall?",
                                  [Passage(ref="P1", text=PASSAGE_TEXT, label="Study p.3")], "en", provider=provider)
    assert result["status"] == "grounded"
    assert result["engine"] == provider
    assert result["citations"][0]["quote"] in PASSAGE_TEXT
    call = mock_llm_http[-1]
    assert call["url"].endswith("/chat/completions")
    if provider == "evren":
        assert call["auth"] == "Bearer evren-test-key-1234567890"
        assert call["response_format"] == "json_schema"
    else:
        assert call["url"].startswith("http://127.0.0.1:11434/v1/")
        assert call["response_format"] == "json_object"   # küçük yerel modeller için şema yerine JSON nesnesi


@pytest.mark.parametrize("provider", ["evren", "local_llm"])
def test_comparison_extraction_verifies_quotes_on_both_providers(mock_llm_http, provider):
    llm = make_llm(_config(provider), provider, max_calls=4)
    fields, calls = _llm_extract(llm, {"title": "T", "content_scope": "abstract_only"}, PASSAGE_TEXT, "en")
    assert calls == 1
    assert fields["research_objective"]["status"] == "verified"
    assert fields["dataset"]["status"] == "verified"
    # Kaynakta olmayan alıntı doğrulanmış sayılmaz
    assert fields["key_findings"]["status"] == "unverified"
    assert fields["methodology"]["status"] == "not_reported"


@pytest.mark.parametrize("provider", ["evren", "local_llm"])
def test_plan_preview_works_with_each_provider(mock_llm_http, provider):
    result = preview_plan(_config(provider), "How effective is RAG at reducing hallucinations?", "en", "standard", "live")
    assert "error" not in result, result
    assert result["engine"] == provider
    assert result["plan"]["sub_questions"][0]["text"].startswith("How much")
    assert result["model_calls"] == 1


def test_local_llm_does_not_require_evren_key():
    cfg = AppConfig(llm_provider="local_llm", evren_api_key=None, local_llm_base_url="http://127.0.0.1:11434/v1")
    assert provider_available(cfg, "local_llm") == (True, "")
    assert provider_available(cfg, "evren")[0] is False


def test_generic_instruction_words_do_not_count_as_topic_match():
    query = "Identify common types of hallucinations and their effects on retrieval-augmented generation"
    unrelated = topic_relevance(query, "Text mining police narratives to identify types of abuse", "identify abuse types")
    related = topic_relevance(query, "Hallucinations in large language models", "retrieval augmented generation")
    assert unrelated < 0.15 <= related


def test_settings_accepts_semantic_scholar_key_without_echoing_it(tmp_path, monkeypatch):
    from app import create_app
    from fastapi.testclient import TestClient

    monkeypatch.setenv("P04_DB_PATH", str(tmp_path / "s.db"))
    monkeypatch.delenv("SEMANTIC_SCHOLAR_API_KEY", raising=False)
    client = TestClient(create_app(base_dir=tmp_path))  # anahtar tmp_path/.env dosyasına yazılır
    secret = "s2-test-key-abcdefghijkl"
    res = client.put("/api/settings", json={"semantic_scholar_api_key": secret})
    assert res.status_code == 200, res.text
    assert res.json()["semantic_scholar_key_mask"] == "••••••••"
    assert secret not in res.text
    assert client.get("/api/config").json()["has_semantic_scholar_key"] is True


def test_frontend_serves_academic_module_and_pages(tmp_path):
    from app import create_app
    from fastapi.testclient import TestClient

    client = TestClient(create_app(base_dir=tmp_path))
    html = client.get("/").text
    assert "/static/academic.js" in html
    js = client.get("/static/academic.js").text
    for marker in ("/api/research/plan", "/comparison", "/labels", "/chat", "/settings"):
        assert marker in js
    for marker in ("/documents", "/papers", "/evaluation", "Yüklenen belgeler", "Akademik arama"):
        assert marker not in js
    assert client.get("/api/documents").status_code == 404
    assert client.post("/api/documents/ask", json={}).status_code == 404
