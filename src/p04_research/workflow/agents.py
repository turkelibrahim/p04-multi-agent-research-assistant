"""Uzmanlaşmış paralel araştırma ajanları: seçim, alt soru dağıtımı, sorgu tekilleştirme ve yürütme.

Ajanlar
- web: genel web araması (Tavily)
- academic: arXiv + Semantic Scholar + Crossref
- technical: teknik belge / spesifikasyon / kıyaslama odaklı web araması
- evidence: nicel veri, istatistik ve ampirik bulgu odaklı arama (akademik modda akademik API'ler)
- documents: kullanıcının yüklediği PDF'lerde anlamsal arama (RAG)

Planner hangi ajanların çalışacağını araştırma moduna, soru içeriğine, LLM planlayıcının önerdiği
``assigned_agents`` alanına ve kullanıcının açık seçimine göre belirler. Ajanlar arama aşamasında paralel
çalışır (``search_concurrency`` sınırıyla); sonuçlar ortak duruma deterministik sırayla eklenir.
Bir ajanın hatası diğerlerini durdurmaz.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field

from p04_research.models import SubQuestion
from p04_research.providers.base import ProviderError, SearchProvider, SearchResponse
from p04_research.verification_rules import normalize_whitespace_nfc
from p04_research.workflow.query_quality import QueryAnchor

AGENT_ORDER = ("web", "academic", "technical", "evidence", "documents")
AGENT_LABELS = {
    "tr": {
        "web": "Web Araştırmacısı", "academic": "Akademik Araştırmacı", "technical": "Teknik Araştırmacı",
        "evidence": "Kanıt Araştırmacısı", "documents": "Belge Araştırmacısı (RAG)",
    },
    "en": {
        "web": "Web Researcher", "academic": "Academic Researcher", "technical": "Technical Researcher",
        "evidence": "Evidence Researcher", "documents": "Document Researcher (RAG)",
    },
}

_TECH_RE = re.compile(
    r"\b(algorithm|architecture|model|framework|protocol|implementation|api|benchmark|latency|throughput|"
    r"software|hardware|neural|transformer|llm|gpu|encryption|database|kubernetes|compiler|network|"
    r"algoritma|mimari|yazılım|donanım|protokol|uygulama geliştirme|şifreleme|veritabanı|sinir ağı|kıyaslama)\b",
    re.IGNORECASE,
)
_EVIDENCE_RE = re.compile(
    r"\b(how many|how much|rate|percentage|percent|statistics?|effect|impact|efficacy|trend|data|survey|"
    r"prevalence|outcome|evidence|risk|cost|growth|"
    r"kaç|oran\w*|yüzde|istatistik\w*|etki\w*|veri\w*|eğilim|anket|maliyet|büyüme|risk\w*|kanıt\w*)\b",
    re.IGNORECASE,
)
# Ajan başına sorgu iyileştirme (aynı sorgunun farklı odakla aranması gereksiz tekrar sayılmaz)
_REFINEMENTS = {
    "technical": ("technical documentation specification", "teknik dokümantasyon"),
    # Kısa tutulur: uzun ek ("istatistik veri araştırma sonuçları") Tavily'de konu dışı istatistik sayfaları getiriyordu
    "evidence": ("statistics", "istatistik"),
}


@dataclass(slots=True)
class AgentTask:
    agent: str
    queries: list[str] = field(default_factory=list)
    sub_question_ids: list[str] = field(default_factory=list)


@dataclass(slots=True)
class AgentResult:
    agent: str
    responses: list[tuple[str, SearchResponse]] = field(default_factory=list)
    errors: list[tuple[str, ProviderError]] = field(default_factory=list)
    error_calls: int = 0
    duration_ms: int = 0
    timed_out: bool = False
    skipped_reason: str | None = None


def select_agents(
    question: str,
    sub_questions: list[SubQuestion],
    research_mode: str,
    requested: list[str] | None = None,
    has_documents: bool = False,
) -> list[str]:
    """Araştırma konusuna ve moduna göre çalışacak ajanları dinamik seçer."""
    if requested:
        chosen = [a for a in AGENT_ORDER if a in requested]
        if "documents" in chosen and not has_documents:
            chosen.remove("documents")
        if research_mode == "web" and "academic" in chosen and "academic" not in requested:
            chosen.remove("academic")
        return chosen or ["web" if research_mode != "academic" else "academic"]

    text = " ".join([question, *(sq.text for sq in sub_questions)])
    hinted = {agent for sq in sub_questions for agent in sq.assigned_agents if agent in AGENT_ORDER}
    agents: list[str] = []
    if research_mode in ("web", "hybrid"):
        agents.append("web")
    if research_mode in ("academic", "hybrid"):
        agents.append("academic")
    if research_mode != "academic" and (_TECH_RE.search(text) or "technical" in hinted):
        agents.append("technical")
    if _EVIDENCE_RE.search(text) or "evidence" in hinted:
        agents.append("evidence")
    if has_documents:
        agents.append("documents")
    return [a for a in AGENT_ORDER if a in agents]


def _agent_fit(agent: str, sq: SubQuestion) -> int:
    text = f"{sq.text} {sq.search_intent} {sq.required_evidence}"
    if agent in sq.assigned_agents:
        return 3
    if agent == "technical" and _TECH_RE.search(text):
        return 2
    if agent == "evidence" and _EVIDENCE_RE.search(text):
        return 2
    if agent == "academic" and re.search(r"\b(study|studies|literature|paper|makale|literatür|çalışma)\b", text, re.I):
        return 2
    return 0


def assign_sub_questions(agents: list[str], sub_questions: list[SubQuestion]) -> dict[str, list[str]]:
    """Her alt soruyu en uygun ajana verir; eşitlikte yükü en az olan ajan seçilir.

    'documents' ajanı yüklenen belgelerde tüm alt soruları arar (belge bağlamı her soruya ilgili olabilir).
    """
    assignment: dict[str, list[str]] = {a: [] for a in agents}
    searchers = [a for a in agents if a != "documents"]
    for sq in sub_questions:
        if searchers:
            best = max(searchers, key=lambda a: (_agent_fit(a, sq), -len(assignment[a]), -searchers.index(a)))
            assignment[best].append(sq.sq_id)
        if "documents" in assignment:
            assignment["documents"].append(sq.sq_id)
    # Hiç alt soru almayan arama ajanına en az yüklü ajanın son alt sorusu paylaştırılır
    for agent in searchers:
        if not assignment[agent] and sub_questions:
            assignment[agent].append(sub_questions[len(assignment) % len(sub_questions)].sq_id)
    return assignment


def _query_for(sq: SubQuestion, max_len: int = 180, anchor: QueryAnchor | None = None) -> str:
    intent = sq.search_intent.strip()
    if anchor is None:
        base = intent if len(intent) >= 12 else sq.text
        return normalize_whitespace_nfc(base)[:max_len]
    # Arama amacı bir görev tanımıysa ("Faktörler hakkında araştırma yapmak") alt sorunun kendisi aranır
    base = intent if len(intent) >= 12 and anchor.is_anchored(anchor.clean(intent)) else sq.text
    return anchor.fix(base, max_len)


def refine_query(agent: str, query: str, language: str) -> str:
    suffix = _REFINEMENTS.get(agent)
    if not suffix:
        return query
    return f"{query} {suffix[1] if language == 'tr' else suffix[0]}"[:220]


def query_key(agent_family: str, query: str) -> tuple[str, str]:
    """Tekrar kontrol anahtarı: aynı sağlayıcı ailesinde aynı (normalize) sorgu bir kez çalışır."""
    words = re.findall(r"\w+", normalize_whitespace_nfc(query).lower())
    return agent_family, " ".join(sorted(set(words)))


def build_agent_tasks(
    question: str,
    sub_questions: list[SubQuestion],
    initial_queries: list[str],
    agents: list[str],
    budget: int,
    language: str,
    family_of: dict[str, str] | None = None,
    anchor: QueryAnchor | None = None,
) -> tuple[list[AgentTask], list[str]]:
    """Sorgu bütçesini ajanlara dağıtır; aynı sağlayıcı ailesinde tekrarlanan sorguları eler.

    Dönüş: (görevler, bütçe nedeniyle atlanan ajanlar)
    """
    family_of = family_of or {}
    assignment = assign_sub_questions(agents, sub_questions)
    sq_by_id = {sq.sq_id: sq for sq in sub_questions}
    tasks = {a: AgentTask(agent=a, sub_question_ids=list(assignment.get(a, []))) for a in agents}
    candidates: dict[str, list[str]] = {a: [] for a in agents}
    for agent in agents:
        if len(agents) == 1:
            # Tek ajan: yalnızca planlayıcının başlangıç sorguları (önceki tek araştırmacı davranışı)
            candidates[agent] = list(initial_queries) or [question[:180]]
            continue
        own = [_query_for(sq_by_id[sid], anchor=anchor) for sid in assignment.get(agent, []) if sid in sq_by_id]
        if agent in ("web", "academic", "documents"):
            own = [*initial_queries, *own] if agent == agents[0] or agent == "documents" else [*own, *initial_queries]
        if agent == "academic" and anchor is not None and language != "en":
            # Akademik API'ler Türkçe çekimli sorguları eşleştiremiyor; sorudaki İngilizce terimler önce aranır
            english = anchor.english_terms_query()
            if english:
                own = [english, *own]
        if not own:
            own = [question[:180]]
        candidates[agent] = [refine_query(agent, q, language) for q in own]

    seen: set[tuple[str, str]] = set()
    remaining = max(0, budget)
    skipped: list[str] = []
    # Tur tur dağıtım: her ajan sırayla bir sorgu alır (ilk turda her ajan en az bir sorgu)
    cursor = {a: 0 for a in agents}
    progressed = True
    while remaining > 0 and progressed:
        progressed = False
        for agent in agents:
            if remaining <= 0:
                break
            if agent == "documents":
                continue
            pool = candidates[agent]
            while cursor[agent] < len(pool):
                query = pool[cursor[agent]]
                cursor[agent] += 1
                key = query_key(family_of.get(agent, agent), query)
                if key in seen:
                    continue
                seen.add(key)
                tasks[agent].queries.append(query)
                remaining -= 1
                progressed = True
                break
    if "documents" in agents and not tasks["documents"].queries:
        # Belge ajanı bütçe dışıdır: kendi sorgularını her durumda alır
        tasks["documents"].queries = list(dict.fromkeys(candidates["documents"]))[:4]
    for agent in agents:
        if not tasks[agent].queries:
            skipped.append(agent)
    return [tasks[a] for a in agents if tasks[a].queries], skipped


class RefinedQuerySearch:
    """Bir sağlayıcıyı ajan adıyla sarar (istatistik ve izleme için)."""

    def __init__(self, base: SearchProvider, agent: str) -> None:
        self.base = base
        self.agent = agent

    def search(self, query: str, max_results: int, depth: str) -> SearchResponse:
        return self.base.search(query=query, max_results=max_results, depth=depth)


def run_agent_tasks(
    tasks: list[AgentTask],
    providers: dict[str, SearchProvider],
    max_results: int,
    depth: str,
    max_workers: int,
    deadline_monotonic: float,
) -> list[AgentResult]:
    """Ajanları paralel çalıştırır. Bir ajandaki hata yalnızca o ajanın sonucuna yazılır."""

    def _run(task: AgentTask) -> AgentResult:
        result = AgentResult(agent=task.agent)
        started = time.monotonic()
        provider = providers.get(task.agent)
        if provider is None:
            result.skipped_reason = "provider_unavailable"
            return result
        for query in task.queries:
            if time.monotonic() >= deadline_monotonic:
                result.timed_out = True
                break
            before = getattr(provider, "requests_sent", None)
            try:
                result.responses.append((query, provider.search(query=query, max_results=max_results, depth=depth)))
            except ProviderError as exc:
                after = getattr(provider, "requests_sent", None)
                result.error_calls += (after - before) if isinstance(before, int) and isinstance(after, int) else 1
                result.errors.append((query, exc))
                # Hata alan ajan durur; diğer ajanlar etkilenmez
                break
            except Exception as exc:  # beklenmeyen ayrıştırma hataları ajanı izole eder
                result.error_calls += 1
                result.errors.append((query, ProviderError("api_error", f"{type(exc).__name__}", False)))
                break
        result.duration_ms = int((time.monotonic() - started) * 1000)
        return result

    if len(tasks) <= 1 or max_workers <= 1:
        return [_run(task) for task in tasks]

    results: list[AgentResult] = []
    pool = ThreadPoolExecutor(max_workers=min(max_workers, len(tasks)))
    try:
        futures = [(task, pool.submit(_run, task)) for task in tasks]
        for task, future in futures:
            remaining = max(0.5, deadline_monotonic - time.monotonic())
            try:
                results.append(future.result(timeout=remaining))
            except FutureTimeout:
                results.append(AgentResult(agent=task.agent, timed_out=True))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return results
