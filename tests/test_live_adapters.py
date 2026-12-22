"""Canlı EVREN ve Tavily adaptörlerinin hata ayrımı, boş arama ve tek tekrar testleri."""

from __future__ import annotations

import httpx
import pytest

from p04_research.config import AppConfig
from p04_research.providers.base import ProviderError
from p04_research.providers.evren_llm import (
    EvrenLLMProvider,
    choose_chat_model,
    extract_json_object,
)
from p04_research.providers.tavily_search import TavilySearchProvider


def test_tavily_missing_key_raises_auth_error():
    cfg = AppConfig(tavily_api_key=None)
    prov = TavilySearchProvider(cfg)
    with pytest.raises(ProviderError) as exc_info:
        prov.search("test query", max_results=5, depth="fast")
    assert exc_info.value.error_type == "auth_error"


def test_tavily_empty_200_vs_http_errors():
    cfg = AppConfig(tavily_api_key="fixture-test-key-12345")

    # Boş HTTP 200 -> teknik arıza değil, 0 sonuç
    transport_empty = httpx.MockTransport(
        lambda req: httpx.Response(200, json={"results": []})
    )
    prov_empty = TavilySearchProvider(cfg, http_client=httpx.Client(transport=transport_empty))
    resp = prov_empty.search("olmayan konu", max_results=5, depth="fast")
    assert resp.items == []
    assert resp.search_calls == 1

    # HTTP 401 -> auth_error
    transport_401 = httpx.MockTransport(lambda req: httpx.Response(401, json={"error": "bad key"}))
    prov_401 = TavilySearchProvider(cfg, http_client=httpx.Client(transport=transport_401))
    with pytest.raises(ProviderError) as exc_401:
        prov_401.search("q", max_results=5, depth="fast")
    assert exc_401.value.error_type == "auth_error"

    # HTTP 503 -> 1 tekrar denemeden sonra 200 alırsa kurtarır
    calls = {"n": 0}

    def handler_503_then_200(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "temporary"})
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "url": "https://example.edu.tr/rapor",
                        "title": "Üniversite Raporu",
                        "content": "Bekleme süresi 6 dakika ölçüldü.",
                    }
                ]
            },
        )

    prov_retry = TavilySearchProvider(
        cfg, http_client=httpx.Client(transport=httpx.MockTransport(handler_503_then_200))
    )
    resp2 = prov_retry.search("bekleme suresi", max_results=5, depth="standard")
    assert calls["n"] == 2
    assert len(resp2.items) == 1
    assert resp2.items[0].published_date is None


@pytest.fixture(autouse=True)
def _clear_evren_model_cache():
    """Model listesi önbelleği modül düzeyinde; testler birbirini etkilemesin."""
    from p04_research.providers import evren_llm

    evren_llm._MODEL_CACHE.clear()
    yield
    evren_llm._MODEL_CACHE.clear()


_PLAN_JSON = {
    "plan_summary": "Test planı",
    "scope_notes": "Test",
    "sub_questions": [
        {"sq_id": "SQ1", "text": "Alt soru 1?", "scope_note": ""},
        {"sq_id": "SQ2", "text": "Alt soru 2?", "scope_note": ""},
    ],
    "initial_queries": ["test sorgusu"],
}


def _evren(handler, **config_kwargs) -> EvrenLLMProvider:
    cfg = AppConfig(evren_api_key="evren-test-key-1234567890", **config_kwargs)
    client = httpx.Client(transport=httpx.MockTransport(handler), base_url=cfg.evren_base_url + "/")
    return EvrenLLMProvider(cfg, http_client=client)


def _chat_reply(content: str, usage: dict | None = None) -> httpx.Response:
    return httpx.Response(200, json={
        "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": usage or {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
    })


def test_evren_missing_key_raises_auth_error():
    prov = EvrenLLMProvider(AppConfig(evren_api_key=None))
    with pytest.raises(ProviderError) as exc_info:
        prov.plan("Kampüs kütüphanesi sorusu?", "tr", "fast", 1)
    assert exc_info.value.error_type == "auth_error"


def test_evren_transient_timeout_retries_once():
    import json

    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/v1/chat/completions")
        assert request.headers["Authorization"] == "Bearer" + " " + "evren-test-key-1234567890"
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise httpx.ReadTimeout("zaman aşımı", request=request)
        return _chat_reply(json.dumps(_PLAN_JSON, ensure_ascii=False))

    prov = _evren(handler, llm_model="glm-test")
    out, usage = prov.plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert attempts["n"] == 2
    assert usage.model_calls == 2
    assert usage.total_tokens == 165
    assert usage.measurement_type == "provider"
    assert len(out.sub_questions) == 2


def test_evren_falls_back_to_json_object_and_strips_thinking():
    import json

    formats = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        fmt = (body.get("response_format") or {}).get("type")
        formats.append(fmt)
        if fmt == "json_schema":
            return httpx.Response(400, json={"error": {"message": "response_format json_schema is not supported"}})
        content = "<think>plan düşünülüyor</think>\n```json\n" + json.dumps(_PLAN_JSON, ensure_ascii=False) + "\n```"
        return _chat_reply(content)

    prov = _evren(handler, llm_model="qwen-test")
    out, usage = prov.plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert formats == ["json_schema", "json_object"]
    assert usage.model_calls == 1
    assert out.plan_summary == "Test planı"
    prov.plan("İkinci soru nedir?", "tr", "fast", 1)
    assert formats[-1] == "json_object"


def test_evren_repairs_invalid_json_once():
    import json

    replies = iter(["Elbette! İşte plan:", json.dumps(_PLAN_JSON)])

    def handler(request: httpx.Request) -> httpx.Response:
        return _chat_reply(next(replies))

    out, usage = _evren(handler, llm_model="glm-test").plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert usage.model_calls == 2
    assert out.initial_queries == ["test sorgusu"]


def test_evren_auto_selects_chat_model_and_maps_credit_errors():
    import json

    seen_models = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [
                {"id": "bge-m3-embedding"}, {"id": "qwen3-vl-30b"}, {"id": "deepseek-v4.1-flash"}, {"id": "glm-5.3"},
            ]})
        seen_models.append(json.loads(request.content)["model"])
        return httpx.Response(429, json={"error": {"message": "Kredi bakiyeniz yetersiz."}})

    prov = _evren(handler)
    with pytest.raises(ProviderError) as exc_info:
        prov.plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert seen_models == ["deepseek-v4.1-flash"]
    assert exc_info.value.error_type == "quota_error"
    assert "kota/kredi" in exc_info.value.message
    assert choose_chat_model(["whisper-large", "text-embed"]) is None


def test_evren_json_extraction_handles_wrapped_content():
    assert extract_json_object('Yanıt: {"ok": true} bitti') == {"ok": True}
    assert extract_json_object("<think>x</think>{\"a\": 1}") == {"a": 1}
    with pytest.raises(ValueError):
        extract_json_object("JSON yok")


def test_extractive_verifier_returns_one_content_based_decision_per_claim():
    from p04_research.models import ClaimRecord, VerdictStatus
    from p04_research.providers.live_extractive import ExtractiveLiveLLMProvider

    claims = [
        ClaimRecord(
            claim_id=f"C{index}", sq_id="SQ1", statement=statement,
            initial_source_id="S1", initial_chunk_id="E1", initial_quote=statement,
            initial_quote_language="tr",
        )
        for index, statement in enumerate([
            "Ziyaretçi sayısı iki katına çıkabilir diye tahmin edildi.",
            "Ekim ayında 320 ziyaretçi sayıldı.",
        ], start=1)
    ]
    provider = ExtractiveLiveLLMProvider()
    for round_no in (1, 2):
        result, _ = provider.verify_claims("Ziyaretçi sayısı", "tr", round_no, claims, [], [])
        assert [(item.claim_id, item.verdict) for item in result.verifications] == [
            ("C1", VerdictStatus.INSUFFICIENT), ("C2", VerdictStatus.SUPPORTED),
        ]
        assert bool(result.verifications[0].follow_up_query) == (round_no == 1)


def test_evren_evidence_input_budget_preserves_priority_and_reports_omissions():
    import json

    from p04_research.models import EvidenceChunk, SourceRecord
    from p04_research.providers.base import UsageDelta

    class RecordingProvider(EvrenLLMProvider):
        def _parse_structured(self, system_prompt, user_payload, text_format, remaining_budget=2):
            assert len(system_prompt) + len(user_payload) <= self.config.max_llm_input_chars
            self.sent = json.loads(user_payload)
            output = {"claims": []} if text_format.__name__ == "AnalystOutput" else {"verifications": []}
            return text_format.model_validate(output), UsageDelta(model_calls=1)

    sources = [
        SourceRecord(
            source_id=f"S{n}", url=f"https://example.com/{n}", normalized_url=f"https://example.com/{n}",
            title=f"Kaynak {n}", publisher="Örnek", retrieved_at="2026-11-30", content_fingerprint=f"fp-{n}",
            duplicate_of_source_id="S2" if n == 3 else None, relevance_score=0.9 if n == 2 else 0.4,
        )
        for n in range(1, 5)
    ]
    chunks = [
        EvidenceChunk(
            chunk_id=f"E{n}", source_id=f"S{n}", round_no=1 if n == 1 else 2,
            excerpt_text="Örnek bulgu. " * 50, char_count=len("Örnek bulgu. " * 50),
        )
        for n in range(1, 5)
    ]
    provider = RecordingProvider(AppConfig(max_llm_input_chars=2700))
    for method in (
        lambda: provider.extract_claims("Örnek konu nedir?", "tr", 2, [], sources, chunks, []),
        lambda: provider.verify_claims("Örnek konu nedir?", "tr", 2, [], sources, chunks),
    ):
        _, usage = method()
        assert [chunk["chunk_id"] for chunk in provider.sent["chunks"]] == ["E2"]
        assert [source["source_id"] for source in provider.sent["sources"]] == ["S2"]
        assert usage.omitted_input_chunks == 3


def test_fallback_is_explicit_and_reason_is_retained(monkeypatch):
    from p04_research.providers.live_extractive import ResilientLiveLLMProvider

    def quota(*args, **kwargs):
        raise ProviderError("quota_error", "EVREN HTTP 429 (kota/kredi): bakiye yetersiz", False)

    monkeypatch.setattr(EvrenLLMProvider, "plan", quota)
    stopped = ResilientLiveLLMProvider(AppConfig())
    with pytest.raises(ProviderError, match="kota/kredi"):
        stopped.plan("Anıtkabir hakkında bilgi ver", "tr", "standard", 3)
    assert stopped.engine == "evren"
    continued = ResilientLiveLLMProvider(AppConfig(fallback_policy="continue"))
    result, _ = continued.plan("Anıtkabir hakkında bilgi ver", "tr", "standard", 3)
    assert result.initial_queries
    assert continued.engine == "local_fallback"
    assert "kota/kredi" in continued.fallback_reason


def test_tavily_receives_preferred_and_excluded_domains():
    import json

    from p04_research.research_options import ResearchOptions

    def check(request):
        payload = json.loads(request.content)
        assert payload["include_domains"] == ["example.org", "gov.tr", "tsk.tr", "bel.tr"]
        assert payload["include_domains_mode"] == "prefer"
        assert payload["exclude_domains"] == ["blocked.org", "ignored.org"]
        assert "site:" not in payload["query"]
        return httpx.Response(200, json={"results": []})

    cfg = AppConfig(
        tavily_api_key="fixture-offline-test", preferred_domains=["example.org"],
        excluded_domains=["blocked.org"], research_options=ResearchOptions(
            source_priority="official", excluded_domains=["ignored.org", "blocked.org"],
        ),
    )
    with httpx.Client(transport=httpx.MockTransport(check)) as client:
        result = TavilySearchProvider(cfg, client).search("Anıtkabir resmî tarihçe", 4, "standard")
    assert result.items == []


def test_evren_terms_error_is_recognised_and_terms_can_be_read_and_accepted():
    import json

    accepted = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/terms/text"):
            return httpx.Response(200, json={"version": 1, "content": "# Şartlar"})
        if path.endswith("/terms/accept"):
            accepted.append(json.loads(request.content))
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(403, json={"error": {"message": "kullanım şartlarının güncel sürümünü (v1) kabul etmeniz gerekiyor"}})

    prov = _evren(handler, llm_model="glm-test")
    with pytest.raises(ProviderError) as exc_info:
        prov.plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert exc_info.value.error_type == "terms_required"
    assert prov.terms_text() == {"version": 1, "content": "# Şartlar"}
    prov.accept_terms(1)
    assert accepted == [{"version": 1}]


def test_evren_waits_on_busy_model_and_switches_model_in_auto_mode(monkeypatch):
    import json

    monkeypatch.setattr(EvrenLLMProvider, "busy_delays", (0.0, 0.0))
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [
                {"id": "deepseek-v4.1-flash", "task": "chat"}, {"id": "glm-5.3", "task": "chat"},
                {"id": "laya", "task": "decision"},
            ]})
        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == "deepseek-v4.1-flash":
            return httpx.Response(503, json={"error": {"message": "Model şu anda dolu, lütfen kısa bir süre sonra tekrar deneyin."}})
        if len(seen) == 4:
            return httpx.Response(429, json={"error": {"message": "Modeller şu an yoğun; en fazla 4 eşzamanlı istek."}})
        return _chat_reply(json.dumps(_PLAN_JSON))

    prov = _evren(handler, max_model_calls=2)
    out, usage = prov.plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert seen == ["deepseek-v4.1-flash"] * 3 + ["glm-5.3", "glm-5.3"]
    assert usage.model_calls == 1  # yoğunluk yanıtları model bütçesinden düşülmez
    assert prov._model == "glm-5.3"
    assert out.plan_summary == "Test planı"


def test_evren_pinned_model_reports_busy_without_switching(monkeypatch):
    import json

    monkeypatch.setattr(EvrenLLMProvider, "busy_delays", (0.0,))
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content)["model"])
        return httpx.Response(503, json={"error": {"message": "Model şu anda dolu"}})

    with pytest.raises(ProviderError) as exc_info:
        _evren(handler, llm_model="glm-5.3").plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert set(seen) == {"glm-5.3"} and len(seen) == 2
    assert "yoğun" in exc_info.value.message and exc_info.value.retryable


def test_chat_model_candidates_use_task_metadata():
    from p04_research.providers.evren_llm import chat_model_candidates

    ids = ["auto", "laya", "glm-5.3", "qwen3-embedding-8b", "deepseek-v4.1-flash", "gemma-4-31b"]
    meta = [{"id": "laya", "task": "decision"}, {"id": "auto", "task": "chat"}]
    assert chat_model_candidates(ids, meta) == ["auto", "deepseek-v4.1-flash", "glm-5.3", "gemma-4-31b"]


def test_evren_disables_thinking_and_drops_switch_if_rejected():
    import json

    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, json={"error": {"message": "Unknown field chat_template_kwargs"}})
        return _chat_reply(json.dumps(_PLAN_JSON))

    prov = _evren(handler, llm_model="glm-test")
    _, usage = prov.plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "chat_template_kwargs" not in bodies[1]
    assert bodies[1]["response_format"]["type"] == "json_schema"
    assert usage.model_calls == 1
    from p04_research.models import PlannerOutput

    thinking = _evren(lambda r: _chat_reply(json.dumps(_PLAN_JSON)), llm_model="glm-test", evren_thinking=True)
    assert "chat_template_kwargs" not in thinking._request_body("glm-test", [], PlannerOutput)


def test_evren_switches_model_after_timeout_in_auto_mode():
    import json

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3.8-flash-next", "task": "chat"},
                                                      {"id": "glm-5.3", "task": "chat"}]})
        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == "qwen3.8-flash-next":
            raise httpx.ReadTimeout("yavaş", request=request)
        return _chat_reply(json.dumps(_PLAN_JSON))

    prov = _evren(handler)
    out, _ = prov.plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert seen == ["qwen3.8-flash-next", "glm-5.3"]
    assert prov._model == "glm-5.3" and out.plan_summary == "Test planı"


def test_evren_analyst_and_verifier_split_work_into_parallel_batches():
    import json
    import threading

    from p04_research.models import ClaimRecord, EvidenceChunk, SourceRecord

    lock = threading.Lock()
    payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        data = json.loads(body["messages"][1]["content"])
        with lock:
            payloads.append(data)
        if "claims" in data:  # denetçi
            return _chat_reply(json.dumps({"verifications": [
                {"claim_id": c["claim_id"], "verdict": "supported", "rationale": "Uygun."} for c in data["claims"]
            ]}))
        chunk = data["chunks"][0]
        return _chat_reply(json.dumps({"claims": [{
            "claim_id": "C1", "sq_id": "SQ1", "statement": f"{chunk['source_id']} bulgusu",
            "initial_source_id": chunk["source_id"], "initial_chunk_id": chunk["chunk_id"],
            "initial_quote": chunk["excerpt_text"][:20],
        }]}))

    sources = [
        SourceRecord(source_id=f"S{n}", url=f"https://ornek.org/{n}", normalized_url=f"https://ornek.org/{n}",
                     title=f"Kaynak {n}", publisher="Örnek", retrieved_at="2026-11-30")
        for n in range(1, 5)
    ]
    chunks = [
        EvidenceChunk(chunk_id=f"E{n}", source_id=f"S{n}", round_no=1,
                      excerpt_text=f"Kaynak {n} için ayrıntılı ölçüm metni.", char_count=40)
        for n in range(1, 5)
    ]
    existing = [ClaimRecord(claim_id="C7", sq_id="SQ1", statement="Eski", initial_source_id="S1",
                            initial_chunk_id="E1", initial_quote="Eski alıntı")]
    prov = _evren(handler, llm_model="glm-test")
    out, usage = prov.extract_claims("Örnek konu nedir?", "tr", 1, [], sources, chunks, existing)
    assert len(payloads) == 2 and usage.model_calls == 2
    sent = sorted(c["chunk_id"] for p in payloads for c in p["chunks"])
    assert sent == ["E1", "E2", "E3", "E4"]  # her parça yalnızca bir gruba gider
    assert [c.claim_id for c in out.claims] == ["C8", "C9"]  # çakışan kimlikler yeniden numaralandı

    payloads.clear()
    claims = [ClaimRecord(claim_id=f"C{n}", sq_id="SQ1", statement=f"İddia {n}", initial_source_id=f"S{n}",
                          initial_chunk_id=f"E{n}", initial_quote="x") for n in range(1, 5)]
    result, usage = prov.verify_claims("Örnek konu nedir?", "tr", 1, claims, sources, chunks)
    assert len(payloads) == 2 and usage.model_calls == 2
    assert sorted(len(p["claims"]) for p in payloads) == [2, 2]
    assert sorted(v.claim_id for v in result.verifications) == ["C1", "C2", "C3", "C4"]


def test_evren_switches_to_large_context_model_when_auto_context_is_exceeded():
    import json

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "auto", "task": "chat"},
                                                      {"id": "qwen3.8-flash-next", "task": "chat"}]})
        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == "auto":
            return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 32768 tokens."}})
        return _chat_reply(json.dumps(_PLAN_JSON))

    prov = _evren(handler)
    _, usage = prov.plan("Test araştırma sorusu nedir?", "tr", "fast", 1)
    assert seen == ["auto", "qwen3.8-flash-next"]
    assert usage.model_calls == 1 and prov._model == "qwen3.8-flash-next"


def test_evren_verifier_reasks_claims_the_model_skipped():
    import json

    from p04_research.models import ClaimRecord, EvidenceChunk, SourceRecord

    requested = []

    def handler(request: httpx.Request) -> httpx.Response:
        data = json.loads(json.loads(request.content)["messages"][1]["content"])
        ids = [c["claim_id"] for c in data["claims"]]
        requested.append(ids)
        assert all(cid in data["instruction"] for cid in ids)
        # İlk turda her gruptan yalnızca ilk iddiaya karar döner (gözlenen model davranışı)
        answered = ids[:1] if len(requested) <= 2 else ids
        return _chat_reply(json.dumps({"verifications": [
            {"claim_id": cid, "verdict": "insufficient", "rationale": "Kanıt zayıf."} for cid in answered
        ] + [{"claim_id": "C99", "verdict": "supported", "rationale": "İstenmeyen."}]}))

    sources = [SourceRecord(source_id="S1", url="https://ornek.org/1", normalized_url="https://ornek.org/1",
                            title="Kaynak", publisher="Örnek", retrieved_at="2026-11-30")]
    chunks = [EvidenceChunk(chunk_id="E1", source_id="S1", round_no=1, excerpt_text="Ölçüm metni.", char_count=12)]
    claims = [ClaimRecord(claim_id=f"C{n}", sq_id="SQ1", statement=f"İddia {n}", initial_source_id="S1",
                          initial_chunk_id="E1", initial_quote="x") for n in range(1, 7)]

    prov = _evren(handler, llm_model="glm-test")
    result, usage = prov.verify_claims("Örnek konu nedir?", "tr", 1, claims, sources, chunks)
    assert usage.model_calls == 3
    assert sorted(requested[2]) == ["C2", "C3", "C5", "C6"]
    assert [v.claim_id for v in result.verifications] == ["C1", "C2", "C3", "C4", "C5", "C6"]
