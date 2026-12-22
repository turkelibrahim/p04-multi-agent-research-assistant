"""Sağlayıcıdan bağımsız yapılandırılmış LLM çağrısı (EVREN veya Yerel LLM / Ollama).

Yeni modüller (makale karşılaştırma, belge soru-cevap, takip sohbeti, çelişki açıklaması) doğrudan
EVREN'e veya Ollama'ya bağlanmaz; bu fabrikadan bir sağlayıcı alır. Böylece:
- Aynı istem ve şema iki sağlayıcıda da kullanılır,
- Yerel modellerde girdi bütçesi otomatik daraltılır (küçük bağlam penceresi),
- Yerel LLM seçiliyken EVREN anahtarı gerekmez.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TypeVar

from pydantic import BaseModel

from p04_research.config import AppConfig
from p04_research.providers.base import UsageDelta
from p04_research.providers.evren_llm import EvrenLLMProvider
from p04_research.providers.local_llm import LocalLLMProvider

TModel = TypeVar("TModel", bound=BaseModel)


def make_llm(config: AppConfig, provider: str | None = None, max_calls: int | None = None) -> EvrenLLMProvider:
    """Seçilen sağlayıcı için istemci döndürür. max_calls verilirse çağrı bütçesi bu örnek için ayarlanır."""
    chosen = provider or config.llm_provider
    cfg = replace(config, llm_provider=chosen, max_model_calls=max_calls or config.max_model_calls)
    return LocalLLMProvider(cfg) if chosen == "local_llm" else EvrenLLMProvider(cfg)


def input_char_budget(llm: EvrenLLMProvider) -> int:
    """Tek istekte gönderilecek azami kaynak metni (yerel modellerde 4K bağlama sığacak kadar)."""
    if llm.max_input_chars_override:
        return min(llm.config.max_llm_input_chars, llm.max_input_chars_override)
    return llm.config.max_llm_input_chars


def provider_available(config: AppConfig, provider: str | None = None) -> tuple[bool, str]:
    """Sağlayıcının çağrılabilir olup olmadığını ağ isteği yapmadan kontrol eder."""
    chosen = provider or config.llm_provider
    if chosen == "local_llm":
        return (bool(config.local_llm_base_url), "" if config.local_llm_base_url else "LOCAL_LLM_BASE_URL missing")
    return (config.has_llm_key(), "" if config.has_llm_key() else "EVREN_API_KEY missing")


def structured_call(
    llm: EvrenLLMProvider, system: str, payload: str, schema: type[TModel],
) -> tuple[TModel, UsageDelta]:
    """Şemaya uyan tek bir yapılandırılmış yanıt alır (JSON onarımı ve biçim düşürme dahil)."""
    return llm._parse_structured(system, payload, schema)
