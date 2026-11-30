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


class ResearchOptions(BaseModel):
    source_priority: Literal["balanced", "official", "academic"] = "balanced"
    start_date: date | None = None
    end_date: date | None = None
    excluded_domains: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("excluded_domains")
    @classmethod
    def validate_domains(cls, values: list[str]) -> list[str]:
        return normalize_domains(values)

    @model_validator(mode="after")
    def validate_dates(self):
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("Start date must precede end date")
        return self
