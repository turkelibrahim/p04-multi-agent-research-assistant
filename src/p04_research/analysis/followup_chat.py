"""Tamamlanmış araştırma üzerinde bağlama duyarlı takip sohbeti.

- Bağlam: araştırmanın kayıtlı kanıt parçaları (BM25 ile soruya göre seçilir), karşılaştırma tablosunun
  doğrulanmış alanları ve (varsa) bağlı yüklenen belgeler.
- Yanıt ``grounded_qa`` ile üretilir: her atıf birebir alıntıyla doğrulanır.
- Kullanıcı ek kaynak isterse veya model mevcut kanıtın yetmediğini belirtirse (ve izin verildiyse) araştırmanın
  moduna uygun TEK bir yeni arama yapılır (web: Tavily, akademik: arXiv/S2/Crossref). Yeni kaynaklar sohbet
  mesajında saklanır; araştırma kaydının kendisi değiştirilmez.
- Demo kayıtlarında LLM çağrılmaz (kurgusal veri): yalnızca ilgili pasajlar aktarılır.
- Sohbet geçmişi ve kullanılan bağlam SQLite ``chat_messages`` tablosunda saklanır.
"""

from __future__ import annotations

import re

from p04_research.analysis.grounded_qa import Passage, answer_with_passages, extractive_answer
from p04_research.analysis.ranking import bm25_scores
from p04_research.config import AppConfig, redact_secrets
from p04_research.db.repository import ResearchRepository
from p04_research.models import RunBundle
from p04_research.providers.base import ProviderError

_RESEARCH_INTENT = re.compile(
    r"\b(araştır|ara\b|bul\b|ek kaynak|yeni kaynak|daha fazla kaynak|genişlet|search|look up|find (more|new)|"
    r"more sources|additional sources|expand|new sources)\w*",
    re.IGNORECASE,
)


def wants_new_research(message: str) -> bool:
    return bool(_RESEARCH_INTENT.search(message or ""))


def _research_topic(message: str) -> str:
    """'Daha fazla kaynak araştır: X' -> 'X'; iki nokta yoksa mesajın kendisi (en çok 200 karakter)."""
    text = (message or "").strip()
    if ":" in text and _RESEARCH_INTENT.search(text.split(":", 1)[0]):
        text = text.split(":", 1)[1].strip()
    return text[:200]


def run_passages(bundle: RunBundle, message: str, comparison: dict | None, limit: int = 8) -> list[Passage]:
    by_id = {s.source_id: s for s in bundle.sources}
    chunks = [c for c in bundle.chunks if c.source_id in by_id and not by_id[c.source_id].exclusion_reason]
    passages: list[Passage] = []
    if chunks:
        context = message + " " + (bundle.report.short_answer if bundle.report else "")
        scores = bm25_scores(context, [c.excerpt_text for c in chunks])
        ranked = sorted(range(len(chunks)), key=lambda i: -float(scores[i]))
        for i in ranked[:limit]:
            ch = chunks[i]
            src = by_id[ch.source_id]
            passages.append(Passage(
                ref=ch.chunk_id, text=ch.excerpt_text, label=f"[{src.source_id}] {src.title[:90]}",
                meta={"source_id": src.source_id, "chunk_id": ch.chunk_id, "url": src.url,
                      "category": src.source_category.value, "origin": "run"},
            ))
    if comparison:
        for row in comparison.get("rows", [])[:8]:
            facts = [f"{comparison['labels'][k]}: {v['value']}" for k, v in row["fields"].items() if v["status"] == "verified"]
            if facts:
                passages.append(Passage(
                    ref=f"T:{row['paper_id']}", text=f"{row['title']}. " + " ".join(f"{f}." for f in facts),
                    label=f"[{'/'.join(row['source_ids'])}] {row['title'][:80]}",
                    meta={"source_id": row["source_ids"][0] if row["source_ids"] else None, "origin": "comparison"},
                ))
    return passages


def _search_passages(config: AppConfig, bundle: RunBundle, query: str) -> tuple[list[Passage], dict]:
    """Araştırmanın moduna uygun tek bir yeni arama yapar; yeni kaynakları pasaja çevirir."""
    from p04_research.providers.academic_search import AcademicSearchProvider
    from p04_research.providers.tavily_search import TavilySearchProvider
    from p04_research.security.prompt_guard import sanitize_untrusted_text

    mode = bundle.metadata.research_mode.value
    use_academic = mode == "academic" or (mode == "hybrid" and not config.has_tavily_key())
    provider = AcademicSearchProvider(config) if use_academic else TavilySearchProvider(config)
    info = {"query": query, "provider": "academic" if use_academic else "tavily", "error": None}
    try:
        resp = provider.search(query=query, max_results=4, depth="fast")
    except ProviderError as exc:
        info["error"] = redact_secrets(exc.message, config.known_secrets())
        return [], info
    passages = []
    for i, item in enumerate(resp.items[:4], start=1):
        text, _ = sanitize_untrusted_text(item.content)
        if len(text) < 40:
            continue
        passages.append(Passage(
            ref=f"N{i}", text=text[:3000], label=f"[N{i}] {item.title[:90]}",
            meta={"url": item.url, "title": item.title, "category": item.source_category, "origin": "new_search",
                  "doi": item.academic.doi if item.academic else None},
        ))
    info["result_count"] = len(passages)
    return passages, info


def chat_turn(
    config: AppConfig,
    repo: ResearchRepository,
    bundle: RunBundle,
    message: str,
    provider: str | None = None,
    allow_research: bool = True,
) -> dict:
    run_id = bundle.metadata.run_id
    language = bundle.metadata.language.value
    history = [{"role": m["role"], "content": m["content"][:600]} for m in repo.chat_history(run_id)][-6:]
    comparison = repo.load_comparison(run_id)
    passages = run_passages(bundle, message, comparison)
    repo.add_chat_message(run_id, "user", message)
    is_demo = bundle.metadata.mode.value == "demo"
    search_info = None
    can_search = allow_research and not is_demo and (
        config.has_tavily_key() or bundle.metadata.research_mode.value in ("academic", "hybrid"))

    if can_search and wants_new_research(message):
        new_passages, search_info = _search_passages(config, bundle, message[:200])
        passages = [*new_passages, *passages]

    if is_demo:
        result = extractive_answer(passages, language)
        result["note"] = ("Demo kaydı kurgusal veridir; dil modeli çağrılmadı." if language == "tr"
                          else "Demo record uses fictional data; no language model was called.")
    else:
        chosen = provider or bundle.metadata.llm_provider or config.llm_provider
        result = answer_with_passages(
            config, message, passages, language, provider=chosen, history=history,
            task_hint=("Follow-up questions about a completed research report. You may explain findings in more "
                       "detail or compare papers, but only with cited passages."),
        )
        if (result.get("needs_new_research") and can_search and search_info is None
                and result["status"] in ("insufficient_evidence", "unverified")):
            query = result.get("suggested_query") or message[:200]
            new_passages, search_info = _search_passages(config, bundle, query)
            if new_passages:
                result = answer_with_passages(
                    config, message, [*new_passages, *passages], language, provider=chosen, history=history,
                    task_hint="Answer using the new search results (refs N1..) and the original research passages.",
                )
    result["search"] = search_info
    # Kullanıcı açıkça yeni araştırma istediyse, sohbetten tam bir alt araştırma başlatabilmesi için konu önerilir
    explicit = _research_topic(message) if wants_new_research(message) else ""
    result["expand_suggestion"] = result.get("suggested_query") or explicit or None
    meta = {k: result.get(k) for k in ("status", "engine", "model", "search", "rejected_citations",
                                       "needs_new_research", "suggested_query", "injection_flags",
                                       "expand_suggestion", "warnings", "ungrounded_numbers")}
    msg_id = repo.add_chat_message(run_id, "assistant", result["answer"], result.get("citations", []), meta)
    result["message_id"] = msg_id
    return result
