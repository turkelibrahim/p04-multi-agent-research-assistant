"""İnsan-döngüde (HITL) plan önizleme: araştırma başlamadan önce planı üretir, kullanıcı düzenler ve onaylar."""

from __future__ import annotations

from dataclasses import replace

from pydantic import BaseModel, Field, field_validator

from p04_research.config import AppConfig, redact_secrets
from p04_research.models import PlannerOutput, SubQuestion
from p04_research.providers.base import ProviderError
from p04_research.providers.live_extractive import ResilientLiveLLMProvider
from p04_research.providers.mock_demo import MockDemoProvider
from p04_research.workflow.agents import AGENT_LABELS, build_agent_tasks, select_agents


class ApprovedSubQuestion(BaseModel):
    sq_id: str = Field(pattern=r"^SQ\d{1,2}$")
    text: str = Field(min_length=5, max_length=400)
    scope_note: str = Field(default="", max_length=400)
    search_intent: str = Field(default="", max_length=300)
    required_evidence: str = Field(default="", max_length=300)
    assigned_agents: list[str] = Field(default_factory=list, max_length=5)


class ApprovedPlan(BaseModel):
    """Kullanıcının onayladığı plan (araştırma isteğiyle geri gönderilir)."""

    plan_summary: str = Field(default="", max_length=1000)
    scope_notes: str = Field(default="", max_length=1000)
    research_purpose: str = Field(default="", max_length=1000)
    timeframe: str = Field(default="", max_length=200)
    key_concepts: list[str] = Field(default_factory=list, max_length=20)
    sub_questions: list[ApprovedSubQuestion] = Field(min_length=1, max_length=8)
    initial_queries: list[str] = Field(default_factory=list, max_length=6)

    @field_validator("initial_queries")
    @classmethod
    def clean_queries(cls, values: list[str]) -> list[str]:
        return [v.strip()[:200] for v in values if v.strip()]

    @field_validator("sub_questions")
    @classmethod
    def unique_ids(cls, values: list[ApprovedSubQuestion]) -> list[ApprovedSubQuestion]:
        # Kimlikler kullanıcının ekleme/silme işlemlerinden sonra SQ1..SQn olarak yeniden sıralanır
        for index, sq in enumerate(values, start=1):
            sq.sq_id = f"SQ{index}"
        return values

    def to_planner_dict(self, question: str) -> dict:
        data = self.model_dump()
        if not data["initial_queries"]:
            data["initial_queries"] = [question[:180]]
        if not data["plan_summary"]:
            data["plan_summary"] = question[:300]
        return PlannerOutput.model_validate(data).model_dump()


def preview_plan(
    config: AppConfig,
    question: str,
    language: str,
    depth: str,
    mode: str,
    preset_key: str | None = None,
) -> dict:
    """Planlayıcıyı tek başına çalıştırır ve ajan atamasını gösterir (arama yapılmaz)."""
    max_q = 1 if depth == "fast" else config.max_initial_queries_standard
    if mode == "demo":
        provider = MockDemoProvider(question, preset_key)
        engine = "demo"
    else:
        provider = ResilientLiveLLMProvider(config)
        engine = provider.engine
    try:
        out, usage = provider.plan(question, language, depth, max_q)
    except ProviderError as exc:
        return {"error": redact_secrets(exc.message, config.known_secrets()), "error_type": exc.error_type}
    engine = getattr(provider, "engine", engine)
    research_mode = config.research_options.research_mode if mode == "live" else "web"
    sqs = [SubQuestion(sq_id=sq.sq_id, order_index=i + 1, text=sq.text, scope_note=sq.scope_note,
                       search_intent=sq.search_intent, required_evidence=sq.required_evidence,
                       assigned_agents=list(sq.assigned_agents)) for i, sq in enumerate(out.sub_questions)]
    options = config.research_options
    agents = ["web"] if mode == "demo" else select_agents(
        question, sqs, research_mode, requested=list(options.agents), has_documents=bool(options.document_ids))
    total = config.max_search_calls_for_depth(depth)
    reserve = 1 if depth == "standard" and total > 1 else 0
    tasks, skipped = build_agent_tasks(question, sqs, out.initial_queries[:max_q], agents,
                                       min(total - reserve, max(max_q, len(agents))), language)
    assignment = {t.agent: t.sub_question_ids for t in tasks}
    plan = out.model_dump()
    for sq in plan["sub_questions"]:
        sq["assigned_agents"] = [a for a in agents if sq["sq_id"] in assignment.get(a, [])]
    return {
        "plan": plan,
        "agents": [{"agent": t.agent, "label": AGENT_LABELS[language][t.agent], "queries": t.queries,
                    "sub_question_ids": t.sub_question_ids} for t in tasks],
        "skipped_agents": skipped,
        "research_mode": research_mode,
        "engine": engine,
        "fallback_reason": getattr(provider, "fallback_reason", None),
        "model_calls": usage.model_calls,
    }


def with_provider(config: AppConfig, provider: str | None) -> AppConfig:
    return replace(config, llm_provider=provider) if provider else config
