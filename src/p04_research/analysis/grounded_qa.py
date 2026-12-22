"""Kanıta dayalı (grounded) soru-cevap: belge soru-cevabı ve takip sohbeti için ortak çekirdek.

Kurallar
- Model yalnızca verilen pasajlardan yanıt verir ve her iddia için pasaj kimliği + birebir alıntı döndürür.
- Alıntılar pasaj metninde birebir aranır (``quote_matches_source``); bulunamayan atıf reddedilir.
- Hiç geçerli atıf yoksa modelin taslak yanıtı kesin sonuç olarak gösterilmez: durum ``unverified`` olur.
- Model pasajların yetersiz olduğunu belirtirse durum ``insufficient_evidence`` olur.
- LLM yoksa (veya demo kaydında) yalnızca en ilgili pasajlar alıntılanır: durum ``extractive``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from p04_research.config import AppConfig, redact_secrets
from p04_research.providers.base import ProviderError
from p04_research.providers.llm_factory import input_char_budget, make_llm, structured_call
from p04_research.security.prompt_guard import sanitize_untrusted_text
from p04_research.verification_rules import (
    _claim_numbers,
    normalize_whitespace_nfc,
    quote_matches_source,
)


class GroundedCitationLLM(BaseModel):
    ref: str
    quote: str


class GroundedAnswerLLM(BaseModel):
    answer: str
    citations: list[GroundedCitationLLM] = Field(default_factory=list)
    insufficient_evidence: bool = False
    needs_new_research: bool = False
    suggested_query: str = ""


@dataclass(slots=True)
class Passage:
    ref: str
    text: str
    label: str
    meta: dict = field(default_factory=dict)


def _messages(language: str) -> dict[str, str]:
    tr = language == "tr"
    return {
        "unverified": (
            "Model yanıtı verilen kaynak pasajlarındaki birebir alıntılarla doğrulanamadı; bu nedenle kesin sonuç olarak "
            "gösterilmiyor. Aşağıdaki ilgili pasajları inceleyin veya ek araştırma başlatın."
            if tr else
            "The model's answer could not be verified against verbatim quotes from the provided passages, so it is not "
            "shown as a conclusion. Review the relevant passages below or start additional research."
        ),
        "insufficient": (
            "Mevcut kaynaklarda bu soruyu yanıtlamak için yeterli kanıt bulunamadı."
            if tr else "The available sources do not contain enough evidence to answer this question."
        ),
        "extractive": (
            "Dil modeli kullanılmadı; yalnızca soruyla en ilgili pasajlar birebir aktarılıyor."
            if tr else "No language model was used; the most relevant passages are quoted verbatim."
        ),
        "no_passages": (
            "Soruyla ilgili kaynak pasajı bulunamadı." if tr else "No relevant source passages were found."
        ),
    }


def extractive_answer(passages: list[Passage], language: str, limit: int = 3) -> dict:
    msgs = _messages(language)
    if not passages:
        return {"status": "insufficient_evidence", "answer": msgs["no_passages"], "citations": [], "engine": "extractive"}
    cites = []
    for p in passages[:limit]:
        sentence = normalize_whitespace_nfc(p.text)[:320]
        cites.append({"ref": p.ref, "label": p.label, "quote": sentence, "verified": True, **p.meta})
    return {"status": "extractive", "answer": msgs["extractive"], "citations": cites, "engine": "extractive"}


def answer_with_passages(
    config: AppConfig,
    question: str,
    passages: list[Passage],
    language: str,
    provider: str | None = None,
    history: list[dict] | None = None,
    task_hint: str = "",
    max_calls: int = 3,
) -> dict:
    """Pasajlarla sınırlı yanıt üretir ve atıfları doğrular. Sağlayıcıdan bağımsızdır (EVREN / Yerel LLM)."""
    msgs = _messages(language)
    # Güvenilmeyen pasajlardan talimat içeren cümleler modele gönderilmeden çıkarılır
    injection_flags: set[str] = set()
    cleaned_passages: list[Passage] = []
    for p in passages:
        text, flags = sanitize_untrusted_text(p.text)
        injection_flags.update(flags)
        if text:
            cleaned_passages.append(Passage(ref=p.ref, text=text, label=p.label, meta=p.meta))
    passages = cleaned_passages
    if not passages:
        return {"status": "insufficient_evidence", "answer": msgs["no_passages"], "citations": [],
                "engine": provider or config.llm_provider, "needs_new_research": True, "suggested_query": question[:200]}
    llm = make_llm(config, provider, max_calls=max_calls)
    budget = input_char_budget(llm)
    # Yerel modelde küçük bağlam: pasaj başına ve toplamda sınır
    per_passage = 900 if llm.engine_name == "local_llm" else 2500
    payload_passages = []
    used = 0
    for p in passages:
        text = p.text[:per_passage]
        if used + len(text) > budget * 0.8 and payload_passages:
            break
        payload_passages.append({"ref": p.ref, "label": p.label, "text": text})
        used += len(text)
    system = (
        "You answer questions strictly from the provided passages of a completed research project.\n"
        f"Answer in language '{language}'. Every factual sentence must be backed by a citation whose 'ref' is a "
        "passage ref and whose 'quote' is copied VERBATIM (exact characters) from that passage text.\n"
        "Do not use outside knowledge. Do not invent sources, numbers, DOIs or page numbers. If the passages do not "
        "contain the answer, set insufficient_evidence=true, explain briefly, and set needs_new_research=true with "
        "a concise suggested_query for a new literature/web search.\n"
        "When comparing studies, do not treat metrics obtained on different datasets or conditions as equivalent."
        + (f"\nTask: {task_hint}" if task_hint else "")
    )
    payload = json.dumps({
        "question": question,
        "recent_conversation": (history or [])[-6:],
        "passages": payload_passages,
    }, ensure_ascii=False)
    try:
        out, usage = structured_call(llm, system, payload, GroundedAnswerLLM)
    except ProviderError as exc:
        result = extractive_answer(passages, language)
        result["llm_error"] = redact_secrets(exc.message, config.known_secrets())
        result["engine"] = "extractive"
        return result

    by_ref = {p.ref: p for p in passages}
    valid, rejected = [], 0
    for cite in out.citations:
        passage = by_ref.get(cite.ref.strip())
        if passage and len(normalize_whitespace_nfc(cite.quote)) >= 8 and quote_matches_source(cite.quote, passage.text):
            valid.append({"ref": passage.ref, "label": passage.label, "quote": normalize_whitespace_nfc(cite.quote),
                          "verified": True, **passage.meta})
        else:
            rejected += 1
    base = {
        "engine": llm.engine_name,
        "model": llm._model,
        "model_calls": usage.model_calls,
        "total_tokens": usage.total_tokens,
        "rejected_citations": rejected,
        "needs_new_research": bool(out.needs_new_research),
        "suggested_query": out.suggested_query.strip()[:200],
        "injection_flags": sorted(injection_flags),
    }
    if out.insufficient_evidence and not valid:
        return {**base, "status": "insufficient_evidence", "answer": msgs["insufficient"] + (
            f" {out.answer.strip()}" if out.answer.strip() else ""), "citations": [],
            "needs_new_research": True, "suggested_query": base["suggested_query"] or question[:200]}
    if not valid:
        fallback = extractive_answer(passages, language)
        return {**base, "status": "unverified", "answer": msgs["unverified"], "citations": fallback["citations"]}
    # Sayısal dayanak denetimi: yanıttaki her sayı (tek haneliler hariç) doğrulanmış alıntılardan birinde geçmeli.
    # Aksi halde model sayıyı kaynak dışından eklemiş olabilir; yanıt sonuç olarak gösterilmez.
    quoted_numbers = set().union(*(_claim_numbers(c["quote"]) for c in valid))
    ungrounded = sorted(n for n in _claim_numbers(out.answer) - quoted_numbers if len(n) > 1)
    if ungrounded:
        note = (f"Yanıttaki şu sayılar doğrulanmış alıntılarda bulunmadı: {', '.join(ungrounded[:6])}. "
                "Yanıt sonuç olarak gösterilmiyor; yalnızca doğrulanmış alıntılar listelenir."
                if language == "tr" else
                f"These numbers in the answer were not found in any verified quote: {', '.join(ungrounded[:6])}. "
                "The answer is not shown as a conclusion; only verified quotes are listed.")
        return {**base, "status": "unverified", "answer": msgs["unverified"], "citations": valid,
                "warnings": [note], "ungrounded_numbers": ungrounded, "needs_new_research": True,
                "suggested_query": base["suggested_query"] or question[:200]}
    status = "grounded" if rejected == 0 else "partially_grounded"
    return {**base, "status": status, "answer": out.answer.strip(), "citations": valid}
