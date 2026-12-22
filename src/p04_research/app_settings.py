"""Yerel uygulama ayarları ve gizli anahtarların dosyaya yazılması."""

import os
import tempfile
from dataclasses import replace
from ipaddress import ip_address
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import set_key
from pydantic import BaseModel, ConfigDict, Field, field_validator

from p04_research.config import AppConfig
from p04_research.research_options import normalize_domains


class WorkspaceSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm_provider: Literal["evren", "local_llm"] = "evren"
    local_llm_base_url: str = Field(default="http://127.0.0.1:11434/v1", max_length=240)
    local_llm_model: str = Field(default="", max_length=120, pattern=r"^(?:\w[\w./:@-]*)?$")
    llm_model: str = Field(default="", max_length=120, pattern=r"^(?:\w[\w./:@-]*)?$")
    fallback_policy: Literal["stop", "continue"] = "stop"
    max_model_calls: int = Field(default=14, ge=1, le=30)
    max_search_calls_fast: int = Field(default=1, ge=1, le=20)
    max_search_calls_standard: int = Field(default=4, ge=1, le=20)
    total_run_timeout_sec: int = Field(default=900, ge=5, le=1800)
    max_results_per_query: int = Field(default=5, ge=1, le=20)
    max_cost_usd: float = Field(default=0, ge=0, le=100, allow_inf_nan=False)
    preferred_domains: list[str] = Field(default_factory=list, max_length=50)
    excluded_domains: list[str] = Field(default_factory=list, max_length=50)
    default_mode: Literal["auto", "live", "demo"] = "auto"
    default_depth: Literal["fast", "standard"] = "standard"
    default_language: Literal["tr", "en"] = "tr"

    @field_validator("llm_model", "local_llm_model")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        if value.lower().replace("-", "_").startswith(("sk_", "tvly_")):
            raise ValueError("A model name is required")
        return value

    @field_validator("local_llm_base_url")
    @classmethod
    def validate_local_llm_url(cls, value: str) -> str:
        cleaned = (value or "").strip().rstrip("/")
        parsed = urlsplit(cleaned)
        host = (parsed.hostname or "").lower()
        allowed_hosts = {"localhost", "127.0.0.1", "::1", "host.docker.internal"}
        if parsed.scheme not in ("http", "https") or not host:
            raise ValueError("A valid http(s) local URL is required")
        try:
            private_ip = ip_address(host).is_private
        except ValueError:
            private_ip = False
        if host not in allowed_hosts and not host.endswith(".local") and not private_ip:
            raise ValueError("Local LLM endpoint must point to localhost or a private network host")
        return cleaned

    @field_validator("preferred_domains", "excluded_domains")
    @classmethod
    def validate_domains(cls, values: list[str]) -> list[str]:
        return normalize_domains(values)

    def apply(self, config: AppConfig) -> AppConfig:
        names = {
            "llm_provider", "local_llm_base_url", "local_llm_model",
            "llm_model", "fallback_policy", "max_model_calls", "max_search_calls_fast",
            "max_search_calls_standard", "total_run_timeout_sec", "max_results_per_query",
            "max_cost_usd", "preferred_domains", "excluded_domains",
        }
        return replace(config, **self.model_dump(include=names))


def write_keys(path: Path, values: dict[str, str]) -> None:
    if path.is_symlink():
        raise OSError("Symlink credential files are not supported")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".env.")
    try:
        with os.fdopen(fd, "wb") as handle:
            if path.is_file():
                handle.write(path.read_bytes())
        for key, value in values.items():
            set_key(tmp, key, value, quote_mode="always")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)
