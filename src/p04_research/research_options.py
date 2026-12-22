"""Kullanıcının canlı araştırma kapsamı."""

from datetime import date
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator, model_validator


def normalize_domains(values: list[str]) -> list[str]:
    domains = []
    for value in values:
        host = value.strip().lower().strip(".")
        labels = host.split(".")
        if len(labels) < 2 or any(
            not label or not label.isascii() or not label.replace("-", "").isalnum()
            or label.startswith("-") or label.endswith("-") for label in labels
        ):
            raise ValueError("Expected a domain name such as example.org")
        if host not in domains:
            domains.append(host)
    return domains


def matches_domain(url: str, domains: list[str]) -> bool:
    host = (urlsplit(url).hostname or "").lower()
    return any(host == domain or host.endswith("." + domain) for domain in domains)


RESEARCH_AGENTS = ("web", "academic", "technical", "evidence", "documents")


def normalize_public_url(value: str) -> str:
    """Yalnızca herkese açık http(s) adreslerini kabul eder (yerel/özel ağ adresleri reddedilir)."""
    import ipaddress

    cleaned = (value or "").strip()
    parts = urlsplit(cleaned)
    host = (parts.hostname or "").lower()
    if parts.scheme not in ("http", "https") or not host:
        raise ValueError("Expected a public http(s) URL")
    if host in {"localhost"} or host.endswith((".local", ".internal", ".localhost")):
        raise ValueError("Local addresses are not allowed")
    try:
        ip = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        ip = None
    if ip is not None and (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast):
        raise ValueError("Private network addresses are not allowed")
    return cleaned


class ResearchOptions(BaseModel):
    source_priority: Literal["balanced", "official", "academic"] = "balanced"
    start_date: date | None = None
    end_date: date | None = None
    excluded_domains: list[str] = Field(default_factory=list, max_length=50)
    # Araştırma modu: web (Tavily), academic (arXiv+Semantic Scholar+Crossref), hybrid (ikisi birlikte)
    research_mode: Literal["web", "academic", "hybrid"] = "web"
    year_from: int | None = Field(default=None, ge=1800, le=2100)
    year_to: int | None = Field(default=None, ge=1800, le=2100)
    # İnsan-döngüde kaynak denetimi: hariç tutulacak URL'ler ve dahil edilecek DOI'ler
    excluded_urls: list[str] = Field(default_factory=list, max_length=100)
    included_dois: list[str] = Field(default_factory=list, max_length=30)
    # Araştırmaya katılacak yüklenmiş PDF belgeleri (RAG)
    document_ids: list[str] = Field(default_factory=list, max_length=50)
    # Boşsa Planner ajanları otomatik seçer
    agents: list[Literal["web", "academic", "technical", "evidence", "documents"]] = Field(default_factory=list, max_length=5)

    @field_validator("excluded_urls")
    @classmethod
    def validate_urls(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(normalize_public_url(v) for v in values if v.strip()))

    @field_validator("included_dois")
    @classmethod
    def validate_dois(cls, values: list[str]) -> list[str]:
        from p04_research.providers.academic_search import normalize_doi

        cleaned = []
        for value in values:
            doi = normalize_doi(value)
            if doi is None:
                raise ValueError("Invalid DOI")
            cleaned.append(doi)
        return list(dict.fromkeys(cleaned))

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, values: list[str]) -> list[str]:
        import re

        for value in values:
            if not re.fullmatch(r"doc_[a-f0-9]{8,40}", value):
                raise ValueError("Invalid document id")
        return list(dict.fromkeys(values))

    @field_validator("excluded_domains")
    @classmethod
    def validate_domains(cls, values: list[str]) -> list[str]:
        return normalize_domains(values)

    @model_validator(mode="after")
    def validate_dates(self):
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("Start date must precede end date")
        if self.year_from and self.year_to and self.year_from > self.year_to:
            raise ValueError("Start year must precede end year")
        return self
