"""Yerel (on-device) LocalLLMProvider ve API uç noktası testleri."""

from __future__ import annotations

import json

import httpx
import pytest
from app import create_app
from fastapi.testclient import TestClient

from p04_research.config import AppConfig
from p04_research.models import AnalystOutput, ClaimRecord, EvidenceChunk, SourceRecord
from p04_research.providers import LocalLLMProvider, ProviderError
from p04_research.providers.live_extractive import ResilientLiveLLMProvider
from p04_research.providers.local_llm import _LOCAL_MODEL_CACHE


@pytest.fixture(autouse=True)
def _clear_local_cache():
    _LOCAL_MODEL_CACHE.clear()
    yield
    _LOCAL_MODEL_CACHE.clear()


def _chat_reply(content: str) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": content}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12},
        },
    )


def test_local_llm_discovers_v1_models_without_evren_key():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models")
        return httpx.Response(200, json={"data": [{"id": "nomic-embed-text"}, {"id": "qwen2.5:3b"}]})

    cfg = AppConfig(
        evren_api_key=None,
        llm_provider="local_llm",
        local_llm_base_url="http://127.0.0.1:11434/v1",
        local_llm_model="",
    )
    client = httpx.Client(base_url="http://127.0.0.1:11434/v1/", transport=httpx.MockTransport(handler))
    prov = LocalLLMProvider(cfg, http_client=client)
    assert prov.model_name() == "qwen2.5:3b"
    assert prov.engine_name == "local_llm"


def test_local_llm_falls_back_to_ollama_api_tags():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(404, json={"error": "not found"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "qwen2.5:3b"}]})
        return httpx.Response(500)

    cfg = AppConfig(
        llm_provider="local_llm",
        local_llm_base_url="http://127.0.0.1:11434/v1",
    )
    client = httpx.Client(base_url="http://127.0.0.1:11434/v1/", transport=httpx.MockTransport(handler))
    prov = LocalLLMProvider(cfg, http_client=client)
    assert prov.list_models() == ["qwen2.5:3b"]
    assert prov.model_name() == "qwen2.5:3b"


def test_local_llm_plan_and_verify_omit_evren_thinking_switch_and_retry_missing():
    seen_bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen_bodies.append(payload)
        assert "chat_template_kwargs" not in payload
        content_obj = json.loads(payload["messages"][1]["content"])
        if "claims" in content_obj:
            ids = [c["claim_id"] for c in content_obj["claims"]]
            answered = ids[:1] if len(seen_bodies) == 2 else ids
            return _chat_reply(
                json.dumps(
                    {
                        "verifications": [
                            {"claim_id": cid, "verdict": "insufficient", "rationale": "Zayıf kanıt."}
                            for cid in answered
                        ]
                    }
                )
            )
        return _chat_reply(
            json.dumps(
                {
                    "plan_summary": "Yerel plan.",
                    "sub_questions": [{"sq_id": "SQ1", "text": "Ana soru nedir?"}],
                    "initial_queries": ["yerel llm testi"],
                }
            )
        )

    cfg = AppConfig(llm_provider="local_llm", local_llm_model="qwen2.5:3b")
    client = httpx.Client(base_url="http://127.0.0.1:11434/v1/", transport=httpx.MockTransport(handler))
    prov = LocalLLMProvider(cfg, http_client=client)

    plan_out, usage_plan = prov.plan("Yerel LLM nasıl çalışır?", "tr", "fast", 1)
    assert plan_out.initial_queries == ["yerel llm testi"]
    assert usage_plan.model_calls == 1

    sources = [
        SourceRecord(
            source_id="S1",
            url="https://ornek.org/1",
            normalized_url="https://ornek.org/1",
            title="Kaynak",
            publisher="Örnek",
            retrieved_at="2026-12-19",
        )
    ]
    chunks = [EvidenceChunk(chunk_id="E1", source_id="S1", round_no=1, excerpt_text="Örnek metin.", char_count=12)]
    claims = [
        ClaimRecord(
            claim_id=f"C{n}",
            sq_id="SQ1",
            statement=f"İddia {n}",
            initial_source_id="S1",
            initial_chunk_id="E1",
            initial_quote="x",
        )
        for n in (1, 2)
    ]
    ver_out, usage_ver = prov.verify_claims("Yerel LLM nasıl çalışır?", "tr", 1, claims, sources, chunks)
    assert [v.claim_id for v in ver_out.verifications] == ["C1", "C2"]
    assert usage_ver.model_calls == 2


def test_local_llm_independent_inference_test_and_offline_error():
    def ok_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/chat/completions")
        return _chat_reply("Verbatim quotes ensure every claim matches the source text.")

    cfg = AppConfig(llm_provider="local_llm", local_llm_model="qwen2.5:3b")
    ok_client = httpx.Client(base_url="http://127.0.0.1:11434/v1/", transport=httpx.MockTransport(ok_handler))
    res = LocalLLMProvider(cfg, http_client=ok_client).independent_inference_test("Explain grounding.")
    assert res["ok"] is True
    assert res["model"] == "qwen2.5:3b"
    assert res["endpoint"] == "http://127.0.0.1:11434/v1"
    assert "Verbatim" in res["response"]
    assert isinstance(res["elapsed_ms"], int) and res["elapsed_ms"] >= 0

    def fail_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    fail_client = httpx.Client(base_url="http://127.0.0.1:11434/v1/", transport=httpx.MockTransport(fail_handler))
    with pytest.raises(ProviderError) as exc_info:
        LocalLLMProvider(cfg, http_client=fail_client).independent_inference_test("Explain grounding.")
    assert exc_info.value.error_type == "network_error"


def test_local_llm_keeps_valid_claim_when_same_batch_has_null_quote():
    def handler(request: httpx.Request) -> httpx.Response:
        return _chat_reply(json.dumps({"claims": [
            {
                "claim_id": "C1", "sq_id": "SQ1", "statement": "The war began in 1919.",
                "initial_source_id": "S1", "initial_chunk_id": "E1",
                "initial_quote": "The war began in 1919.",
            },
            {
                "claim_id": "C2", "sq_id": "SQ1", "statement": "Unsupported statement.",
                "initial_source_id": "S1", "initial_chunk_id": "E1",
                "initial_quote": None,
            },
        ]}))

    cfg = AppConfig(llm_provider="local_llm", local_llm_model="qwen2.5:3b")
    client = httpx.Client(base_url="http://127.0.0.1:11434/v1/", transport=httpx.MockTransport(handler))
    result, usage = LocalLLMProvider(cfg, http_client=client)._parse_structured(
        "Extract claims.", "{}", AnalystOutput
    )
    assert [claim.claim_id for claim in result.claims] == ["C1"]
    assert usage.model_calls == 1


def test_resilient_provider_uses_local_llm_when_configured():
    cfg = AppConfig(llm_provider="local_llm", local_llm_model="qwen2.5:3b")
    resilient = ResilientLiveLLMProvider(cfg)
    assert resilient.engine == "local_llm"
    assert isinstance(resilient._llm, LocalLLMProvider)
    assert resilient.resolved_model() == "qwen2.5:3b"


def test_web_api_local_llm_settings_validation_and_endpoints(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("", encoding="utf-8")
    monkeypatch.setenv("P04_DB_PATH", str(tmp_path / "test.db"))
    app = create_app(base_dir=tmp_path)
    client = TestClient(app)

    # SSRF guard: reject arbitrary external URL for local_llm_base_url
    bad = client.put(
        "/api/settings",
        json={"llm_provider": "local_llm", "local_llm_base_url": "https://evil.example.com/v1"},
    )
    assert bad.status_code == 422

    # Valid localhost endpoint saves properly
    ok = client.put(
        "/api/settings",
        json={
            "llm_provider": "local_llm",
            "local_llm_base_url": "http://127.0.0.1:11434/v1/",
            "local_llm_model": "qwen2.5:3b",
        },
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["llm_provider"] == "local_llm"
    assert body["local_llm_base_url"] == "http://127.0.0.1:11434/v1"
    assert body["local_llm_model"] == "qwen2.5:3b"

    cfg = client.get("/api/config").json()
    assert cfg["active_llm_provider"] == "local_llm"
    assert cfg["llm_provider"] == "Local LLM"

    # Mocked LocalLLMProvider endpoints
    monkeypatch.setattr(
        LocalLLMProvider,
        "list_models",
        lambda self: ["qwen2.5:3b"],
    )
    monkeypatch.setattr(
        LocalLLMProvider,
        "independent_inference_test",
        lambda self, prompt: {
            "ok": True,
            "runtime": "Ollama",
            "endpoint": self.config.local_llm_base_url,
            "model": "qwen2.5:3b",
            "response": f"Echo: {prompt}",
            "elapsed_ms": 42,
            "prompt_tokens": 10,
            "completion_tokens": 8,
        },
    )
    models_res = client.get("/api/llm/local/models")
    assert models_res.status_code == 200
    assert models_res.json()["models"] == ["qwen2.5:3b"]

    test_res = client.post("/api/llm/local/test", json={"prompt": "Hello local model"})
    assert test_res.status_code == 200
    assert test_res.json()["model"] == "qwen2.5:3b"
    assert test_res.json()["elapsed_ms"] == 42


def test_local_llm_errors_never_say_evren_and_backfills_verbatim_quote():
    def truncated_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{broken"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 100},
            },
        )

    cfg = AppConfig(llm_provider="local_llm", local_llm_model="qwen2.5:3b")
    t_client = httpx.Client(base_url="http://127.0.0.1:11434/v1/", transport=httpx.MockTransport(truncated_handler))
    prov = LocalLLMProvider(cfg, http_client=t_client)
    assert prov.parallel_workers == 1
    assert prov.max_output_tokens_override == 1400
    with pytest.raises(ProviderError) as exc_info:
        prov.plan("Yerel LLM testi nedir?", "tr", "fast", 1)
    assert "Yerel LLM" in exc_info.value.message
    assert "EVREN" not in exc_info.value.message

    # Lowercase/numeric claim_id normalization + verbatim quote backfill on empty evidence_items
    def verify_handler(request: httpx.Request) -> httpx.Response:
        return _chat_reply(
            json.dumps(
                {
                    "verifications": [
                        {"claim_id": "c1", "verdict": "supported", "rationale": "Açık kanıt.", "evidence_items": []},
                        {"claim_id": "2", "verdict": "insufficient", "rationale": "Yetersiz.", "evidence_items": []},
                    ]
                }
            )
        )

    v_client = httpx.Client(base_url="http://127.0.0.1:11434/v1/", transport=httpx.MockTransport(verify_handler))
    v_prov = LocalLLMProvider(cfg, http_client=v_client)
    sources = [
        SourceRecord(
            source_id="S1",
            url="https://ornek.org/1",
            normalized_url="https://ornek.org/1",
            title="Kaynak",
            publisher="Örnek",
            retrieved_at="2026-12-19",
        )
    ]
    chunks = [
        EvidenceChunk(
            chunk_id="E1",
            source_id="S1",
            round_no=1,
            excerpt_text="Birebir alıntı kanıtı burada yer alır ve iddiayı doğrular.",
            char_count=58,
        )
    ]
    claims = [
        ClaimRecord(
            claim_id="C1",
            sq_id="SQ1",
            statement="İddia 1.",
            initial_source_id="S1",
            initial_chunk_id="E1",
            initial_quote="Birebir alıntı kanıtı burada yer alır",
        ),
        ClaimRecord(
            claim_id="C2",
            sq_id="SQ1",
            statement="İddia 2.",
            initial_source_id="S1",
            initial_chunk_id="E1",
            initial_quote="Başka bir ifade.",
        ),
    ]
    out, _ = v_prov.verify_claims("Test?", "tr", 1, claims, sources, chunks)
    assert [v.claim_id for v in out.verifications] == ["C1", "C2"]
    assert len(out.verifications[0].evidence_items) == 1
    assert out.verifications[0].evidence_items[0].quote == "Birebir alıntı kanıtı burada yer alır"
