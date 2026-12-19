"""Yerel (on-device) OpenAI-uyumlu LLM sağlayıcısı (Ollama, LM Studio, llama.cpp)."""

from __future__ import annotations

import threading
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from p04_research.config import AppConfig
from p04_research.providers.base import ProviderError
from p04_research.providers.evren_llm import EvrenLLMProvider

_LOCAL_MODEL_CACHE: dict[str, tuple[float, list[dict]]] = {}
_LOCAL_MODEL_CACHE_LOCK = threading.Lock()
_NON_CHAT_HINTS = ("embed", "rerank", "whisper", "nomic-embed", "bge-", "mxbai")


class LocalLLMProvider(EvrenLLMProvider):
    """Ollama / LM Studio gibi yerel OpenAI-uyumlu sunucular üzerinden 4 ajan rolünü çalıştırır.

    EvrenLLMProvider'ın yapılandırılmış JSON müzakeresini (json_schema -> json_object -> metinden JSON),
    eksik iddia yeniden sorma mantığını (PR #3) ve Pydantic doğrulamasını yeniden kullanır.
    """

    engine_name = "local_llm"
    busy_delays: tuple[float, ...] = (1.0, 3.0)

    def __init__(self, config: AppConfig, http_client: httpx.Client | None = None) -> None:
        super().__init__(config, http_client=http_client)
        self._model = config.local_llm_model or None
        self._pinned = bool(config.local_llm_model)
        # Yerel sunuculara EVREN'e özel chat_template_kwargs gönderilmez.
        self._send_thinking_switch = False

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                base_url=self.config.local_llm_base_url.rstrip("/") + "/",
                timeout=float(self.config.model_timeout_sec),
            )
        return self._client

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        api_key = (self.config.local_llm_api_key or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    def _ollama_origin(self) -> str | None:
        raw = self.config.local_llm_base_url.rstrip("/")
        if not raw.endswith("/v1"):
            return None
        parts = urlsplit(raw)
        if not parts.scheme or not parts.netloc:
            return None
        base_path = parts.path[:-3].rstrip("/")
        return f"{parts.scheme}://{parts.netloc}{base_path}"

    def model_metadata(self) -> list[dict]:
        """Yerel sunucudaki modelleri `/v1/models` (ve gerekirse Ollama `/api/tags`) ile keşfeder."""
        cache_key = self.config.local_llm_base_url.rstrip("/")
        with _LOCAL_MODEL_CACHE_LOCK:
            cached = _LOCAL_MODEL_CACHE.get(cache_key)
            if cached and cached[0] > time.monotonic():
                return list(cached[1])

        models: list[dict] = []
        try:
            resp = self._http().get("models", headers=self._headers(), timeout=10.0)
            if resp.status_code < 400:
                data = resp.json().get("data") or []
                models = [item for item in data if isinstance(item, dict) and item.get("id")]
            elif resp.status_code not in (404, 405):
                self._raise_for_status(resp, allow_format_downgrade=False)
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "timeout",
                f"Yerel LLM sunucusuna zamanında ulaşılamadı ({self.config.local_llm_base_url}). "
                "Ollama veya yerel sunucunun çalıştığından emin olun.",
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                "network_error",
                f"Yerel LLM sunucusuna ulaşılamadı ({self.config.local_llm_base_url}). "
                "Ollama veya yerel sunucunun çalıştığından emin olun.",
                retryable=True,
            ) from exc

        if not models:
            origin = self._ollama_origin()
            if origin:
                try:
                    tags_url = f"{origin}/api/tags"
                    if self._client is not None:
                        tag_resp = self._client.get(tags_url, headers=self._headers(), timeout=10.0)
                    else:
                        tag_resp = httpx.get(tags_url, headers=self._headers(), timeout=10.0)
                    if tag_resp.status_code < 400:
                        raw_models = tag_resp.json().get("models") or []
                        models = [
                            {"id": str(m["name"])}
                            for m in raw_models
                            if isinstance(m, dict) and m.get("name")
                        ]
                except (httpx.RequestError, ValueError):
                    pass

        with _LOCAL_MODEL_CACHE_LOCK:
            _LOCAL_MODEL_CACHE[cache_key] = (time.monotonic() + 30, models)
        return models

    def model_name(self) -> str:
        """Seçili yerel modeli döndürür; boşsa kurulu ilk sohbet modelini otomatik seçer."""
        if self._model:
            return self._model
        candidates = [
            mid for mid in self.list_models()
            if not any(h in mid.lower() for h in _NON_CHAT_HINTS)
        ]
        if not candidates:
            raise ProviderError(
                "api_error",
                f"Yerel LLM sunucusunda ({self.config.local_llm_base_url}) kullanılabilir sohbet modeli bulunamadı. "
                "Örneğin `ollama pull qwen2.5:3b` komutuyla bir model indirin.",
                retryable=False,
            )
        self._model = candidates[0]
        return self._model

    def independent_inference_test(self, prompt: str) -> dict[str, Any]:
        """Senaryosuz (non-scripted) bağımsız yerel LLM çıkarım testi çalıştırır."""
        model = self.model_name()
        t0 = time.monotonic()
        try:
            resp = self._http().post(
                "chat/completions",
                headers={**self._headers(), "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.2,
                    "max_tokens": 256,
                },
                timeout=min(120.0, float(self.config.model_timeout_sec)),
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                "timeout",
                f"Yerel LLM çıkarım testi zaman aşımına uğradı ({self.config.local_llm_base_url}).",
                retryable=True,
            ) from exc
        except httpx.RequestError as exc:
            raise ProviderError(
                "network_error",
                f"Yerel LLM sunucusuna ulaşılamadı ({self.config.local_llm_base_url}).",
                retryable=True,
            ) from exc

        self._raise_for_status(resp, allow_format_downgrade=False)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderError("unexpected_response", "Yerel LLM yanıtı JSON olarak ayrıştırılamadı.", False) from exc

        choices = payload.get("choices") or []
        message = choices[0].get("message", {}) if choices and isinstance(choices[0], dict) else {}
        content = str(message.get("content") or "").strip()
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        if not content:
            raise ProviderError("unexpected_response", "Yerel LLM boş yanıt döndürdü.", False)

        return {
            "ok": True,
            "runtime": "Local OpenAI-compatible runtime (Ollama / LM Studio)",
            "endpoint": self.config.local_llm_base_url,
            "model": model,
            "response": content,
            "elapsed_ms": elapsed_ms,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
        }
