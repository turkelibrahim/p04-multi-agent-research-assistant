"""LangGraph 5 araştırma düğümü, Quality Gate kalite geçidi ve olay günlüğü yardımcıları."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from datetime import UTC, datetime

from p04_research.analysis.evidence_analysis import attach_evidence_analysis
from p04_research.config import AppConfig, redact_secrets
from p04_research.models import (
    AgentRunSummary,
    BibliographyItem,
    ClaimRecord,
    ConflictComparisonItem,
    EvidenceChunk,
    EvidenceRole,
    FinalReport,
    LimitationItem,
    PlannerOutput,
    ReportFindingItem,
    ResearchDepth,
    RunBundle,
    RunEvent,
    RunLanguage,
    RunMetadata,
    RunMode,
    RunStatus,
    SearchRoundRecord,
    SourceCategory,
    SourceRecord,
    SourceType,
    SubQuestion,
    SubQuestionStatus,
    ThematicSection,
    VerdictStatus,
    VerificationRecord,
    VerifiedClaimLLM,
    VerifierEvidenceLLM,
)
from p04_research.providers.academic_search import academic_source_on_topic, topic_relevance
from p04_research.providers.base import LLMProvider, ProviderError, SearchProvider, UsageDelta
from p04_research.providers.live_extractive import (
    _build_academic_synthesis,
    _extract_verbatim_sentences,
    _foreign_note,
    build_structured_academic_narrative,
    is_guardrail_noise,
    is_overview_question,
)
from p04_research.providers.mock_demo import clean_question_title
from p04_research.research_options import matches_domain
from p04_research.security.prompt_guard import sanitize_untrusted_text
from p04_research.verification_rules import (
    _claim_numbers,
    _content_tokens,
    _fold_tr_ascii,
    anchor_quote,
    apply_cross_source_conflicts,
    classify_source_type,
    compute_content_fingerprint,
    echoes_sub_question,
    enforce_verification_guardrails,
    evaluate_source_quality_and_relevance,
    extract_topic,
    find_supporting_sentence,
    is_question_statement,
    is_rector_identity_question,
    is_review_source,
    is_speculative,
    localized_rationale,
    looks_turkish,
    normalize_url,
    normalize_whitespace_nfc,
    question_frame_leak,
    quote_as_statement,
    source_quality_tier,
    statement_mirrors_quote,
    statement_prefix_coverage,
    truncate_source_text,
    validate_grounded_answer,
)
from p04_research.workflow.agents import (
    AGENT_LABELS,
    AgentTask,
    build_agent_tasks,
    run_agent_tasks,
    select_agents,
)
from p04_research.workflow.finding_groups import consolidate_local_findings
from p04_research.workflow.i18n import t, verdict_label
from p04_research.workflow.query_quality import QueryAnchor, anchored_queries
from p04_research.workflow.report_items import report_items
from p04_research.workflow.state import ResearchGraphState

EventCallback = Callable[[RunEvent], None]
_CITATION_TAG_RE = re.compile(r"\[(S\d+)\]")


def _sum_usage(a: UsageDelta, b: UsageDelta) -> UsageDelta:
    measured = [u for u in (a, b) if u.total_tokens is not None]
    return UsageDelta(
        model_calls=a.model_calls + b.model_calls,
        prompt_tokens=sum(u.prompt_tokens or 0 for u in measured) if measured else None,
        completion_tokens=sum(u.completion_tokens or 0 for u in measured) if measured else None,
        total_tokens=sum(u.total_tokens or 0 for u in measured) if measured else None,
        omitted_input_chunks=a.omitted_input_chunks + b.omitted_input_chunks,
        measurement_type=next((u.measurement_type for u in measured), a.measurement_type),
    )


def _translate_report_claims(
    llm_provider, claims_by_id: dict[str, ClaimRecord], final_vers: list[VerificationRecord], lang: str,
    budget_ok: bool,
) -> tuple[dict[str, ClaimRecord], UsageDelta, int]:
    """Rapora girecek, rapor dilinde yazılmamış iddia metinlerini tek çağrıda çevirir.

    Küçük analist modeller İngilizce kaynaklarda iddiayı İngilizce yazabiliyor; Türkçe raporda bu bulgular
    "İngilizce kaynak: «…»" biçiminde görünüyordu. Çeviri denetimden SONRA yapılır (denetim özgün metinle
    yapıldı); sayı veya kısaltma değiştiren çeviri reddedilir. Alıntı özgün dilinde kalır, özgün iddia metni
    açıklama notunda saklanır.
    """
    translate = getattr(llm_provider, "translate_statements", None)
    if translate is None or not budget_ok or lang not in ("tr", "en"):
        return claims_by_id, UsageDelta(model_calls=0), 0
    shown = {VerdictStatus.SUPPORTED, VerdictStatus.CONFLICTING, VerdictStatus.CONTRADICTED}
    targets = [
        claims_by_id[v.claim_id] for v in final_vers
        if v.verdict in shown and v.claim_id in claims_by_id
        and looks_turkish(claims_by_id[v.claim_id].statement) != (lang == "tr")
    ][:8]
    if not targets:
        return claims_by_id, UsageDelta(model_calls=0), 0
    try:
        translated, usage = translate([c.statement for c in targets], lang)
    except ProviderError:
        return claims_by_id, UsageDelta(model_calls=1), 0
    updated = dict(claims_by_id)
    count = 0
    for claim, text in zip(targets, translated, strict=False):
        if not text:
            continue
        note = (f"Özgün ifade: {claim.statement}" if lang == "tr" else f"Original wording: {claim.statement}")
        updated[claim.claim_id] = claim.model_copy(update={"statement": text, "explanatory_note": note})
        count += 1
    return updated, usage, count


def _supported_evidence_by_source(
    claims: list[ClaimRecord], verifications: list[VerificationRecord],
) -> dict[str, str]:
    """Destekli her iddianın metni ve alıntıları, dayandığı kaynak kimliğine göre."""
    claims_by_id = {c.claim_id: c for c in claims}
    out: dict[str, list[str]] = {}
    for ver in verifications:
        if not ver.is_final or ver.verdict != VerdictStatus.SUPPORTED or ver.claim_id not in claims_by_id:
            continue
        claim = claims_by_id[ver.claim_id]
        for ev in ver.evidence_items:
            if ev.role == EvidenceRole.SUPPORTING:
                out.setdefault(ev.source_id, []).extend([claim.statement, ev.quote])
    return {sid: " ".join(texts) for sid, texts in out.items()}


def _ensure_direct_sub_question(
    question: str, sub_questions: list[SubQuestion], anchor: QueryAnchor, lang: str,
) -> list[SubQuestion]:
    """Hiçbir alt soru kullanıcının sorusunu doğrudan kapsamıyorsa sorunun kendisini SQ1 olarak ekler.

    Küçük planlayıcı soruyu yan konulara bölebiliyor (canlı koşu: "İstanbul nerenin başkentidir?" için
    "İstanbul'un tarihi önemi", "İstiklal Caddesi"); bu durumda asıl soru hiç aranmıyor ve yanıtlanmıyordu.
    """
    if not sub_questions or any(anchor.coverage(sq.text) >= 0.5 for sq in sub_questions):
        return sub_questions
    text = clean_question_title(question).rstrip(" .?") + "?"
    direct = SubQuestion(
        sq_id="SQ1", order_index=1, text=text,
        search_intent=anchor.fix(extract_topic(question)),
        required_evidence=("Soruyu doğrudan yanıtlayan kaynak cümlesi" if lang == "tr"
                           else "A source sentence that directly answers the question"),
    )
    renumbered = [direct]
    for i, sq in enumerate(sub_questions[:5], start=2):
        renumbered.append(sq.model_copy(update={"sq_id": f"SQ{i}", "order_index": i}))
    return renumbered


def _upgrade_mirrored_claim(
    claim: ClaimRecord, raw: VerifiedClaimLLM, chunks_by_id: dict[str, EvidenceChunk], lang: str,
) -> VerifiedClaimLLM:
    """Kaynaktaki birebir alıntının sadık aktarımı olan iddiayı, denetçi 'yetersiz/ilgisiz' dese de destekli sayar.

    Küçük denetçi modeller "alıntı iddiayı söylüyor mu?" yerine "iddia alt soruyu yanıtlıyor mu?" diye karar
    verebiliyor (canlı koşu: kaynakta aynen geçen "Zincir-Düşünme damıtması küçük modellere akıl yürütme öğretmek
    için kullanılır" iddiası 'yetersiz' sayıldı). Yükseltme yalnızca sayılar ve olumsuzluk dahil sözcüklerin
    alıntıda aynen bulunduğu aynı dilli iddialarda yapılır; konu uygunluğu, dönem, tahmin ve dipnot kuralları
    ardından yine uygulanır. 'contradicted' ve 'conflicting' kararlarına dokunulmaz.
    """
    if raw.verdict == VerdictStatus.CONTRADICTED:
        # Karşı kanıt hiçbir yeni değer getirmiyorsa (ör. iddianın kendi alıntısı) 'çelişiyor' kararı tutarsızdır:
        # canlı koşuda "Türkiye'nin başkenti Ankara'dır" kendi birebir alıntısıyla 'çelişiyor' sayıldı.
        stmt_numbers = _claim_numbers(claim.statement)
        if any(not _claim_numbers(ev.quote) <= stmt_numbers for ev in raw.evidence_items
               if ev.role in (EvidenceRole.CONTRADICTING, EvidenceRole.CONFLICTING)):
            return raw
        if any(ev.source_id != claim.initial_source_id for ev in raw.evidence_items
               if ev.role in (EvidenceRole.CONTRADICTING, EvidenceRole.CONFLICTING)):
            return raw
    elif raw.verdict not in (VerdictStatus.INSUFFICIENT, VerdictStatus.IRRELEVANT):
        return raw
    chunk = chunks_by_id.get(claim.initial_chunk_id)
    if chunk is None or chunk.source_id != claim.initial_source_id:
        return raw
    if not statement_mirrors_quote(claim.statement, claim.initial_quote, chunk.excerpt_text):
        return raw
    note = ("Programatik eşleşme: iddia, kaynaktaki birebir alıntının sadık aktarımıdır."
            if lang == "tr" else "Programmatic match: the claim faithfully restates the verbatim source quote.")
    return raw.model_copy(update={
        "verdict": VerdictStatus.SUPPORTED,
        "rationale": note,
        "missing_info": None,
        "evidence_items": [VerifierEvidenceLLM(
            source_id=claim.initial_source_id, chunk_id=claim.initial_chunk_id,
            quote=normalize_whitespace_nfc(claim.initial_quote), role=EvidenceRole.SUPPORTING,
        )],
    })


def _rector_lookup_subject(question: str) -> str | None:
    if not is_rector_identity_question(question):
        return None
    subject = re.split(r"rektör", question, maxsplit=1, flags=re.IGNORECASE)[0].strip(" ?'’")
    subject = re.sub(r"üniversitesinin$", "üniversitesi", subject, flags=re.IGNORECASE)
    return subject.strip() or None


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _add_usage(state: ResearchGraphState, delta: UsageDelta) -> dict:
    p_tok = state["prompt_tokens"]
    c_tok = state["completion_tokens"]
    t_tok = state["total_tokens"]
    if delta.prompt_tokens is not None:
        p_tok = (p_tok or 0) + delta.prompt_tokens
    if delta.completion_tokens is not None:
        c_tok = (c_tok or 0) + delta.completion_tokens
    if delta.total_tokens is not None:
        t_tok = (t_tok or 0) + delta.total_tokens

    cur_type = state.get("token_measurement_type", "unmeasured")
    new_type = cur_type
    if delta.measurement_type in ("provider", "estimated"):
        if cur_type == "unmeasured":
            new_type = delta.measurement_type
        elif cur_type != delta.measurement_type:
            new_type = "mixed"

    return {
        "model_calls_used": state["model_calls_used"] + delta.model_calls,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": t_tok,
        "token_measurement_type": new_type,
    }


def _append_event(
    events: list[RunEvent],
    node_name: str,
    round_no: int,
    status: str,
    started_at: str,
    duration_ms: int,
    message: str,
    payload_summary: str = "",
    on_event: EventCallback | None = None,
    model_calls_used: int | None = None,
) -> list[RunEvent]:
    ev = RunEvent(
        seq=len(events) + 1,
        node_name=node_name,
        round_no=round_no,
        status=status,
        started_at=started_at,
        finished_at=_utc_now_iso(),
        duration_ms=duration_ms,
        message=message,
        payload_summary=payload_summary,
        model_calls_used=model_calls_used,
    )
    if on_event is not None:
        on_event(ev)
    return [*events, ev]


def _input_budget_note(usage: UsageDelta, lang: str) -> str:
    count = usage.omitted_input_chunks
    if not count:
        return ""
    return (
        f" EVREN girdi bütçesi ve kopya elemesi nedeniyle {count} kanıt parçası gönderilmedi."
        if lang == "tr" else f" EVREN input budgeting and deduplication omitted {count} evidence excerpts."
    )


def _elapsed_sec(state: ResearchGraphState) -> float:
    return time.monotonic() - state["started_monotonic"]


def _budget_allows_model(state: ResearchGraphState, config: AppConfig) -> tuple[bool, str]:
    if state["model_calls_used"] >= config.max_model_calls:
        msg = (
            f"Model çağrı bütçesi doldu ({state['model_calls_used']}/{config.max_model_calls})."
            if state["language"] == "tr"
            else f"Model call budget reached ({state['model_calls_used']}/{config.max_model_calls})."
        )
        return False, msg
    if _elapsed_sec(state) >= config.total_run_timeout_sec:
        msg = (
            f"Toplam süre sınırı ({config.total_run_timeout_sec} sn) doldu."
            if state["language"] == "tr"
            else f"Total run timeout ({config.total_run_timeout_sec}s) reached."
        )
        return False, msg
    if config.max_cost_usd and state["mode"] == "live" and state["token_measurement_type"] in ("provider", "mixed"):
        from p04_research.workflow.graph import estimate_cost_usd

        cost = estimate_cost_usd(state["prompt_tokens"], state["completion_tokens"], config.llm_model)
        if cost is not None and cost >= config.max_cost_usd:
            return False, ("Tahmini maliyet bütçesi doldu." if state["language"] == "tr" else "Estimated cost limit reached.")
    return True, ""


def _pick_followup_candidate(
    state: ResearchGraphState,
) -> tuple[VerificationRecord, str] | None:
    """2. tur arama için uygun ilk çözülmemiş kanıt boşluğunu seçer."""
    executed_norm = {normalize_whitespace_nfc(q).lower() for q in state["executed_queries"]}
    final_vers = [v for v in state["verifications"] if v.is_final]
    for ver in final_vers:
        if ver.verdict != VerdictStatus.INSUFFICIENT:
            continue
        q = (ver.follow_up_query or "").strip()
        if not q:
            continue
        if normalize_whitespace_nfc(q).lower() in executed_norm:
            continue
        return ver, q
    return None


def _deduplicate_sub_questions(raw_sqs) -> list[SubQuestion]:
    """Tekrarlanan alt soruları metin benzerliğiyle eler (en çok 6 benzersiz alt soru)."""
    seen_texts: list[set[str]] = []
    result: list[SubQuestion] = []
    for sq in raw_sqs:
        norm = normalize_whitespace_nfc(sq.text).lower()
        words = {w for w in re.findall(r"\w+", norm) if len(w) >= 3}
        is_dup = False
        for prev_words in seen_texts:
            if not words or not prev_words:
                continue
            jaccard = len(words & prev_words) / len(words | prev_words)
            if jaccard >= 0.8:
                is_dup = True
                break
        if is_dup:
            continue
        seen_texts.append(words)
        result.append(
            SubQuestion(
                sq_id=sq.sq_id,
                order_index=len(result) + 1,
                text=sq.text,
                scope_note=sq.scope_note,
                search_intent=getattr(sq, "search_intent", ""),
                required_evidence=getattr(sq, "required_evidence", ""),
                status=SubQuestionStatus.UNANSWERED,
            )
        )
        if len(result) >= 6:
            break
    return result


def _conflict_sentence(conflicts: list, lang: str, limit: int = 3) -> str:
    """Çelişen değerleri kaynaklarıyla tek cümlede gösterir; hiçbirini kazanan olarak seçmez."""
    seen: set[str] = set()
    parts: list[str] = []
    for c in conflicts:
        key = normalize_whitespace_nfc(c.statement).lower().rstrip(".,;")
        if key in seen:
            continue
        seen.add(key)
        parts.append(f"{c.statement.rstrip(' .,;')} [{c.side_a.source_id}]")
        if len(parts) >= limit:
            break
    if not parts:
        return ""
    if lang == "tr":
        return "Kaynaklar aynı konuda farklı değerler bildiriyor; kesin hüküm verilmedi: " + "; ".join(parts) + "."
    return "Sources report different values on the same point; no definitive conclusion is drawn: " + "; ".join(parts) + "."


def _deduplicate_sentences(text: str) -> str:
    """Rapor özetindeki tekrarlanan cümleleri temizler."""
    parts = re.split(r"(?<=[.!?])\s+", normalize_whitespace_nfc(text))
    seen: set[str] = set()
    kept: list[str] = []
    for p in parts:
        key = p.strip().lower()
        if key and key not in seen:
            seen.add(key)
            kept.append(p.strip())
    return " ".join(kept)


def make_nodes(
    config: AppConfig,
    llm_provider: LLMProvider,
    search_provider: SearchProvider,
    on_event: EventCallback | None = None,
    agent_providers: dict[str, SearchProvider] | None = None,
) -> dict[str, Callable[[ResearchGraphState], dict]]:
    """Yapılandırma ve sağlayıcılarla bağlı düğümleri ve kalite geçidini oluşturur."""
    secrets = config.known_secrets()

    def planner_node(state: ResearchGraphState) -> dict:
        t0 = time.monotonic()
        started_at = _utc_now_iso()
        lang = state["language"]
        events = _append_event(
            list(state["events"]),
            "planner",
            state["round_no"],
            "start",
            started_at,
            0,
            "Soru alt sorulara ayrılıyor ve ilk arama sorguları hazırlanıyor."
            if lang == "tr"
            else "Splitting question into sub-questions and initial queries.",
            on_event=on_event,
        )

        ok, budget_msg = _budget_allows_model(state, config)
        if not ok:
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(events, "planner", 1, "error", started_at, dur, budget_msg, on_event=on_event)
            return {
                "events": events,
                "fatal_error_type": "budget_exhausted",
                "fatal_error_message": budget_msg,
            }

        max_q = 1 if state["depth"] == "fast" else config.max_initial_queries_standard
        approved = state.get("approved_plan")
        try:
            if approved:
                # İnsan-döngüde: kullanıcının düzenleyip onayladığı plan kullanılır, LLM planlayıcı çağrılmaz
                plan_out = PlannerOutput.model_validate(approved)
                usage = UsageDelta()
            else:
                plan_out, usage = llm_provider.plan(
                    question=state["question"],
                    language=lang,
                    depth=state["depth"],
                    max_initial_queries=max_q,
                )
            sub_questions = _deduplicate_sub_questions(plan_out.sub_questions)
            queries = [q.strip() for q in plan_out.initial_queries if q.strip()][:max_q]
            rector_subject = _rector_lookup_subject(state["question"])
            if rector_subject and state["mode"] == "live" and not approved:
                year = datetime.now(UTC).year
                queries = [
                    f"{rector_subject} rektör vekili {year}",
                    f"{rector_subject} rektörlük resmi site",
                    f"{rector_subject} güncel rektörü kim",
                ][:max_q]
                sub_questions = [
                    SubQuestion(
                        sq_id="SQ1", order_index=1,
                        text=f"{rector_subject} kurumunun güncel rektörü veya rektör vekili kimdir?",
                        search_intent="Güncel kişinin adını ve unvanını bul",
                        required_evidence="Kurumun resmî yönetim sayfasındaki ad ve unvan",
                    ),
                    SubQuestion(
                        sq_id="SQ2", order_index=2,
                        text="Resmî ve tarihli kaynaklar bu kişinin görevini doğruluyor mu?",
                        search_intent="Eski görevli kayıtlarını güncel kayıttan ayır",
                        required_evidence="Tarihli kurumsal açıklama veya atama kaydı",
                    ),
                ]
            anchor = None
            if state["mode"] == "live" and not approved and not rector_subject:
                # Sorguları konuya bağla: görev ifadelerini temizle, kısaltmayı aç, konusuz sorguya konuyu ekle
                anchor = QueryAnchor(state["question"], list(plan_out.key_concepts))
                queries = anchored_queries(state["question"], queries, list(plan_out.key_concepts), max_q)
                sub_questions = _ensure_direct_sub_question(state["question"], sub_questions, anchor, lang)
            if not queries:
                queries = [state["question"][:180]]

            # --- Dinamik ajan seçimi ve görev dağıtımı ---
            options = config.research_options
            research_mode = state.get("research_mode", "web")
            if state["mode"] == "demo":
                agents = ["web"]  # demo senaryoları tek kaynak setiyle deterministiktir
            else:
                agents = select_agents(
                    state["question"], sub_questions, research_mode,
                    requested=list(options.agents),
                )
                if options.included_dois and "academic" not in agents:
                    agents.append("academic")
            family = {a: ("academic" if a == "academic" or (a == "evidence" and research_mode == "academic")
                          else "web") for a in agents}
            total_budget = config.max_search_calls_for_depth(state["depth"])
            # Standart derinlikte koşullu 2. tur (takip araştırması) için bir arama ayrılır
            reserve = 1 if state["depth"] == "standard" and total_budget > 1 else 0
            budget = min(total_budget - reserve, max(max_q, len(agents)))
            tasks, skipped_agents = build_agent_tasks(
                state["question"], sub_questions, queries, agents, budget, lang, family_of=family, anchor=anchor,
            )
            if state["mode"] == "live" and options.included_dois:
                doi_queries = [f"doi:{doi}" for doi in options.included_dois]
                academic_task = next((t for t in tasks if t.agent == "academic"), None)
                if academic_task is None:
                    academic_task = AgentTask(agent="academic")
                    tasks.append(academic_task)
                academic_task.queries = [*doi_queries, *academic_task.queries]
            assignment = {t.agent: set(t.sub_question_ids) for t in tasks}
            for sq in sub_questions:
                sq.assigned_agents = [a for a in agents if sq.sq_id in assignment.get(a, set())]
            pending = [q for t in tasks for q in t.queries]

            dur = int((time.monotonic() - t0) * 1000)
            count_summary = (f"{len(sub_questions)} alt soru, {len(pending)} başlangıç sorgusu" if lang == "tr"
                             else f"{len(sub_questions)} subquestions, {len(pending)} initial queries")
            summary = f"{count_summary}: {', '.join(pending)}"
            if len(tasks) > 1 or skipped_agents:
                summary += " | " + ("Ajanlar" if lang == "tr" else "Agents") + ": " + ", ".join(
                    f"{AGENT_LABELS[lang][t.agent]} ({len(t.queries)})" for t in tasks
                )
                if skipped_agents:
                    summary += " | " + ("Bütçe nedeniyle atlanan" if lang == "tr" else "Skipped (budget)") + ": " + ", ".join(
                        AGENT_LABELS[lang][a] for a in skipped_agents)
            events = _append_event(
                events,
                "planner",
                1,
                "finish",
                started_at,
                dur,
                ("Kullanıcının onayladığı araştırma planı uygulanıyor." if lang == "tr" else "Applying the user-approved research plan.")
                if approved else ("Araştırma planı oluşturuldu." if lang == "tr" else "Research plan generated."),
                payload_summary=summary,
                model_calls_used=state["model_calls_used"] + usage.model_calls,
                on_event=on_event,
            )
            return {
                "plan_summary": plan_out.plan_summary,
                "scope_notes": plan_out.scope_notes,
                "research_purpose": plan_out.research_purpose or plan_out.plan_summary,
                "timeframe": plan_out.timeframe,
                "key_concepts": list(plan_out.key_concepts),
                "sub_questions": sub_questions,
                "pending_queries": pending,
                "active_agents": [t.agent for t in tasks] or agents,
                "agent_tasks": [{"agent": t.agent, "queries": t.queries, "sub_question_ids": t.sub_question_ids} for t in tasks],
                "agent_summary": [
                    AgentRunSummary(agent=a, status="skipped", error="search_budget").model_dump() for a in skipped_agents
                ],
                "events": events,
                **_add_usage(state, usage),
            }
        except ProviderError as exc:
            safe_msg = redact_secrets(exc.message, secrets)
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(events, "planner", 1, "error", started_at, dur, safe_msg, on_event=on_event)
            return {
                "events": events,
                "fatal_error_type": exc.error_type,
                "fatal_error_message": safe_msg,
            }

    def researcher_node(state: ResearchGraphState) -> dict:
        t0 = time.monotonic()
        started_at = _utc_now_iso()
        lang = state["language"]
        round_no = state["round_no"]
        events = _append_event(
            list(state["events"]),
            "researcher",
            round_no,
            "start",
            started_at,
            0,
            f"{round_no}. tur web/kayıt taraması yürütülüyor."
            if lang == "tr"
            else f"Running round {round_no} source search.",
            payload_summary="; ".join(state["pending_queries"]),
            on_event=on_event,
        )

        max_searches = config.max_search_calls_for_depth(state["depth"])
        search_calls_used = state["search_calls_used"]
        search_api_requests = state.get("search_api_requests", 0)
        sources = list(state["sources"])
        chunks = list(state["chunks"])
        search_rounds = list(state["search_rounds"])
        executed_queries = list(state["executed_queries"])
        agent_summary = [AgentRunSummary.model_validate(a) for a in state.get("agent_summary", [])]
        excluded_urls = {normalize_url(u) for u in config.research_options.excluded_urls}

        url_to_source: dict[str, SourceRecord] = {s.normalized_url: s for s in sources}
        fp_to_source: dict[str, SourceRecord] = {
            s.content_fingerprint: s for s in sources if s.content_fingerprint
        }

        def _title_key_tokens(raw_title: str) -> set[str]:
            clean_t = re.split(r"\s+[|\-—]\s+", raw_title or "", maxsplit=1)[0]
            clean_t = re.sub(r"\.\.\.$", "", clean_t).strip()
            folded = clean_t.translate(str.maketrans("çğıİöşüÇĞÖŞÜ", "cgiiosucgosu")).lower()
            words = re.findall(r"[a-z0-9]+", folded)
            return {w for w in words if len(w) >= 3 or w.isdigit()}

        def _find_title_duplicate(raw_title: str, excerpt_text: str) -> str | None:
            cand_toks = _title_key_tokens(raw_title)
            if len(cand_toks) < 3:
                return None
            cand_nums = {w for w in cand_toks if w.isdigit()}
            for prev in sources:
                if prev.is_mock or not prev.is_accessible or prev.duplicate_of_source_id:
                    continue
                prev_toks = _title_key_tokens(prev.title)
                if len(prev_toks) < 3:
                    continue
                prev_nums = {w for w in prev_toks if w.isdigit()}
                if cand_nums != prev_nums:
                    continue
                inter = len(cand_toks & prev_toks)
                min_len = min(len(cand_toks), len(prev_toks))
                jaccard = inter / len(cand_toks | prev_toks)
                if jaccard >= 0.82 or (min_len >= 4 and inter == min_len):
                    return prev.source_id
            del excerpt_text
            return None

        def _find_doi_duplicate(doi: str | None) -> str | None:
            if not doi:
                return None
            for prev in sources:
                if prev.academic and prev.academic.doi == doi and not prev.duplicate_of_source_id:
                    return prev.source_id
            return None

        tech_error_type: str | None = None
        tech_error_msg: str | None = None
        new_sources_count = 0
        new_chunks_count = 0

        # --- Ajan görevlerini belirle (1. tur: Planner ataması, 2. tur: takip sorgusu) ---
        if round_no == 1 and state.get("agent_tasks"):
            tasks = [AgentTask(**t) for t in state["agent_tasks"]]
        else:
            follow_agent = state.get("follow_up_agent") or (state.get("active_agents") or ["web"])[0]
            tasks = [AgentTask(agent=follow_agent, queries=list(state["pending_queries"]))]
        remaining = max(0, max_searches - search_calls_used)
        trimmed: list[AgentTask] = []
        for task in tasks:
            take = task.queries[: max(0, remaining)]
            remaining -= len(take)
            if take:
                trimmed.append(AgentTask(agent=task.agent, queries=take, sub_question_ids=task.sub_question_ids))
            else:
                agent_summary.append(AgentRunSummary(
                    agent=task.agent, queries=task.queries, sub_question_ids=task.sub_question_ids,
                    status="skipped", error="search_budget",
                ))
        if _elapsed_sec(state) >= config.total_run_timeout_sec:
            trimmed = []
            tech_error_type = "timeout"
            tech_error_msg = (
                f"Toplam süre sınırı ({config.total_run_timeout_sec} sn) arama aşamasında doldu."
                if lang == "tr"
                else f"Total timeout ({config.total_run_timeout_sec}s) reached during search."
            )
        multi_agent = len(trimmed) > 1
        providers = {task.agent: (agent_providers or {}).get(task.agent, search_provider) for task in trimmed}
        if multi_agent:
            events = _append_event(
                events, "researcher", round_no, "info", started_at, 0,
                ("Paralel araştırma ajanları başlatıldı: " if lang == "tr" else "Parallel research agents started: ")
                + ", ".join(AGENT_LABELS[lang][t.agent] for t in trimmed),
                payload_summary="agents:" + ",".join(t.agent for t in trimmed), on_event=on_event,
            )
        deadline = state["started_monotonic"] + config.total_run_timeout_sec
        results = run_agent_tasks(
            trimmed, providers, config.max_results_per_query, state["depth"],
            max_workers=config.search_concurrency, deadline_monotonic=deadline,
        )

        def _ingest(query: str, resp, agent: str) -> None:
            nonlocal search_calls_used, new_sources_count, new_chunks_count, events, search_api_requests
            search_calls_used += resp.search_calls
            search_api_requests += getattr(resp, "api_requests", None) or resp.search_calls
            round_source_ids: list[str] = []

            options = config.research_options
            preferred = {
                "official": (".gov.tr", ".bel.tr", ".tsk.tr", ".gov"),
                "academic": (".edu.tr", ".edu", ".ac.uk", "dergipark.org.tr"),
                "balanced": (),
            }[options.source_priority]
            def _domain_priority(item) -> tuple:
                return (
                    not matches_domain(item.url, config.preferred_domains),
                    not item.publisher.lower().endswith(preferred),
                )

            if len(resp.items) > config.max_results_per_query:
                ranked_idx = sorted(
                    range(len(resp.items)),
                    key=lambda i: (
                        *_domain_priority(resp.items[i]),
                        source_quality_tier(
                            resp.items[i].source_type or classify_source_type(
                                resp.items[i].url, resp.items[i].title, resp.items[i].publisher,
                                resp.items[i].content, author=resp.items[i].author,
                                evidence_level=resp.items[i].evidence_level,
                            ),
                            resp.items[i].url,
                            resp.items[i].source_category == "academic",
                        ),
                        i,
                    ),
                )[: config.max_results_per_query]
                kept_set = set(ranked_idx)
                selected_items = [resp.items[i] for i in range(len(resp.items)) if i in kept_set]
                candidates = sorted(selected_items, key=_domain_priority)
            else:
                candidates = sorted(resp.items, key=_domain_priority)
            for item in candidates[: config.max_results_per_query]:
                norm_url = normalize_url(item.url)
                if not norm_url:
                    continue
                clean_content, injection_flags = sanitize_untrusted_text(item.content)
                excerpt, is_trunc = truncate_source_text(clean_content, config.max_source_chars)
                fp = compute_content_fingerprint(excerpt)
                eval_info = evaluate_source_quality_and_relevance(
                    url=item.url,
                    title=item.title,
                    publisher=item.publisher,
                    content=clean_content,
                    question=state["question"],
                    author=item.author,
                    published_date=item.published_date,
                    evidence_level=item.evidence_level,
                    retrieval_method=item.retrieval_method if item.retrieval_method != "search_snippet" else None,
                    source_type=item.source_type,
                    is_accessible=item.is_accessible,
                )
                acad_title = item.academic.title if item.academic and item.academic.title else item.title
                acad_abs = item.academic.abstract if item.academic and item.academic.abstract else clean_content
                acad_on_topic = False
                if item.source_category == "academic" and eval_info["is_accessible"]:
                    acad_on_topic = academic_source_on_topic(state["question"], [query], acad_title, acad_abs)
                    acad_rel = max(
                        topic_relevance(query, acad_title, acad_abs),
                        topic_relevance(state["question"], acad_title, acad_abs),
                        0.45 if acad_on_topic else 0.0,
                    )
                    if acad_rel > eval_info["relevance_score"]:
                        eval_info["relevance_score"] = round(acad_rel, 2)
                        eval_info["relevance_assessment"] = (
                            "Yüksek konu uygunluğu" if acad_rel >= 0.5 else "Akademik sorgu eşleşmesi"
                        )

                existing_src = url_to_source.get(norm_url)
                had_chunk_before = existing_src is not None and any(ch.source_id == existing_src.source_id for ch in chunks)
                if existing_src is None:
                    dup_of: str | None = None
                    academic_meta = item.academic
                    if academic_meta is not None and academic_meta.doi:
                        dup_of = _find_doi_duplicate(academic_meta.doi)
                    if dup_of is None and fp and fp in fp_to_source and eval_info["is_accessible"]:
                        dup_of = fp_to_source[fp].source_id
                    elif dup_of is None and not item.is_mock and eval_info["is_accessible"]:
                        dup_of = _find_title_duplicate(item.title, excerpt)
                    sid = f"S{len(sources) + 1}"
                    exclusion = None
                    if state["mode"] == "live" and not item.is_mock:
                        published = (item.published_date or "")[:10]
                        is_doc = item.source_category == "uploaded_document"
                        explicit_doi = bool(
                            item.academic and item.academic.doi
                            and item.academic.doi.lower() in options.included_dois
                            and query.lower().startswith("doi:")
                        )
                        if norm_url in excluded_urls:
                            exclusion = "user_excluded"
                        elif matches_domain(item.url, [*options.excluded_domains, *config.excluded_domains]):
                            exclusion = "blocked_domain"
                        elif not is_doc and published and (
                            (options.start_date and published < options.start_date.isoformat()[: len(published)])
                            or (options.end_date and published > options.end_date.isoformat()[: len(published)])
                        ):
                            exclusion = "out_of_date_range"
                        elif eval_info["source_type"] == SourceType.VIDEO_SOCIAL_MEDIA:
                            exclusion = "social_context_only"
                        elif not eval_info["is_accessible"]:
                            exclusion = "metadata_only" if item.source_category == "academic" else "inaccessible"
                        elif item.source_category == "academic":
                            if not explicit_doi and not acad_on_topic:
                                exclusion = "off_topic"
                        elif eval_info["relevance_score"] == 0 and not is_doc and not explicit_doi:
                            exclusion = "off_topic"
                        elif is_overview_question(state["question"]) and is_review_source(item.url):
                            exclusion = "personal_reviews"
                        elif eval_info["relevance_score"] < 0.5 and re.search(
                            r"profil|nasil yazilir|sertifika", _fold_tr_ascii(f"{item.title} {item.url}")
                        ):
                            exclusion = "off_topic_profile_or_guide"
                    src = SourceRecord(
                        source_id=sid,
                        url=item.url,
                        normalized_url=norm_url,
                        title=item.title,
                        publisher=item.publisher,
                        author=item.author,
                        published_date=item.published_date,
                        retrieved_at=_utc_now_iso(),
                        language=item.language,
                        provider=item.provider,
                        is_mock=item.is_mock,
                        evidence_level=eval_info["evidence_level"],
                        source_type=eval_info["source_type"],
                        retrieval_method=eval_info["retrieval_method"],
                        retrieved_content=excerpt if eval_info["is_accessible"] else "",
                        relevance_score=eval_info["relevance_score"],
                        relevance_assessment=eval_info["relevance_assessment"],
                        exclusion_reason=exclusion,
                        credibility_score=eval_info["credibility_score"],
                        is_accessible=eval_info["is_accessible"],
                        content_fingerprint=fp,
                        duplicate_of_source_id=dup_of,
                        source_category=SourceCategory(item.source_category),
                        academic=item.academic,
                        injection_flags=injection_flags,
                        found_by_agent=agent,
                    )
                    sources.append(src)
                    url_to_source[norm_url] = src
                    if fp and fp not in fp_to_source and src.is_accessible:
                        fp_to_source[fp] = src
                    new_sources_count += 1
                else:
                    if item.source_category == "academic" and existing_src.source_category != SourceCategory.ACADEMIC:
                        upgraded_excl = (
                            None if (existing_src.exclusion_reason == "off_topic" and acad_on_topic)
                            else existing_src.exclusion_reason
                        )
                        upgraded = existing_src.model_copy(update={
                            "source_category": SourceCategory.ACADEMIC,
                            "academic": item.academic or existing_src.academic,
                            "source_type": eval_info["source_type"],
                            "author": existing_src.author or item.author,
                            "published_date": existing_src.published_date or item.published_date,
                            "credibility_score": max(existing_src.credibility_score, eval_info["credibility_score"]),
                            "relevance_score": max(existing_src.relevance_score, eval_info["relevance_score"]),
                            "exclusion_reason": upgraded_excl,
                            "found_by_agent": agent,
                        })
                        idx = sources.index(existing_src)
                        sources[idx] = upgraded
                        url_to_source[norm_url] = upgraded
                        existing_src = upgraded
                    src = existing_src
                    if had_chunk_before:
                        if src.source_id not in round_source_ids:
                            round_source_ids.append(src.source_id)
                        continue

                if src.source_id not in round_source_ids:
                    round_source_ids.append(src.source_id)

                # Erişilemeyen sayfalardan okuma parçası oluşturulmaz
                if not src.is_accessible or not excerpt:
                    continue
                if src.exclusion_reason:
                    continue

                chunk_id = f"E{len(chunks) + 1}"
                chunk = EvidenceChunk(
                    chunk_id=chunk_id,
                    source_id=src.source_id,
                    round_no=round_no,
                    excerpt_text=excerpt,
                    char_count=len(excerpt),
                    is_truncated=is_trunc,
                    query_used=query,
                )
                chunks.append(chunk)
                new_chunks_count += 1

            searched = [url_to_source[normalize_url(item.url)] for item in candidates
                        if normalize_url(item.url) in url_to_source]
            for source in searched:
                label = source.exclusion_reason or ("duplicate" if source.duplicate_of_source_id else "accepted")
                events = _append_event(
                    events, "researcher", round_no, "info", started_at, 0, source.title,
                    payload_summary=label, on_event=on_event,
                )
            events = _append_event(
                events, "researcher", round_no, "info", started_at, 0, query,
                payload_summary=f"search:{search_calls_used}" + (f";agent:{agent}" if multi_agent else ""),
                on_event=on_event,
            )
            for warning in getattr(resp, "warnings", []) or []:
                events = _append_event(
                    events, "researcher", round_no, "info", started_at, 0,
                    redact_secrets(warning, secrets), payload_summary=f"warning;agent:{agent}", on_event=on_event,
                )
            search_rounds.append(
                SearchRoundRecord(
                    round_no=round_no,
                    query=query,
                    result_count=len(resp.items),
                    source_ids=round_source_ids,
                    triggered_by_claim_id=state["follow_up_claim_id"] if round_no > 1 else None,
                    trigger_reason=state["follow_up_reason"] if round_no > 1 else None,
                    missing_info=state["follow_up_missing_info"] if round_no > 1 else None,
                )
            )

        task_by_agent = {t.agent: t for t in trimmed}
        failed_agents = 0
        for result in results:
            task = task_by_agent.get(result.agent)
            before_sources = len(sources)
            calls_before = search_calls_used
            for query, resp in result.responses:
                executed_queries.append(query)
                _ingest(query, resp, result.agent)
            error_text = None
            for query, exc in result.errors:
                executed_queries.append(query)
                search_calls_used += max(1, result.error_calls) if query == result.errors[0][0] else 0
                safe_msg = redact_secrets(exc.message, secrets)
                error_text = safe_msg
                tech_error_type = exc.error_type
                tech_error_msg = safe_msg
                search_rounds.append(
                    SearchRoundRecord(
                        round_no=round_no,
                        query=query,
                        result_count=0,
                        source_ids=[],
                        triggered_by_claim_id=state["follow_up_claim_id"] if round_no > 1 else None,
                        trigger_reason=state["follow_up_reason"] if round_no > 1 else None,
                        missing_info=state["follow_up_missing_info"] if round_no > 1 else None,
                        error_message=safe_msg,
                    )
                )
            if result.timed_out and not result.responses:
                error_text = error_text or ("Ajan süre sınırında yanıt vermedi." if lang == "tr" else "Agent timed out.")
            status = "completed" if result.responses and not result.errors else (
                "partial" if result.responses else "failed"
            )
            if status == "failed":
                failed_agents += 1
            agent_srcs = [s for s in sources[before_sources:] if s.found_by_agent == result.agent]
            upgraded_srcs = [s for s in sources[:before_sources] if s.found_by_agent == result.agent]
            all_agent_srcs = [*agent_srcs, *upgraded_srcs]
            accepted_agent_count = sum(
                1 for s in all_agent_srcs if not s.exclusion_reason and not s.duplicate_of_source_id
            )
            agent_summary.append(AgentRunSummary(
                agent=result.agent,
                queries=list(task.queries) if task else [],
                sub_question_ids=list(task.sub_question_ids) if task else [],
                status=status,
                sources_found=len(all_agent_srcs),
                sources_accepted=accepted_agent_count,
                search_calls=search_calls_used - calls_before,
                duration_ms=result.duration_ms,
                error=error_text,
            ))
            if multi_agent:
                events = _append_event(
                    events, "researcher", round_no, "info", started_at, result.duration_ms,
                    f"{AGENT_LABELS[lang][result.agent]}: "
                    + (f"{len(sources) - before_sources} " + ("yeni kaynak" if lang == "tr" else "new sources")),
                    payload_summary=f"agent_done:{result.agent}:{status}", on_event=on_event,
                )

        # Bazı ajanlar başarılı olduysa teknik hata ölümcül sayılmaz (kısmi sonuçla devam edilir)
        if multi_agent and failed_agents < len(results) and chunks:
            tech_error_msg_partial = tech_error_msg
            tech_error_type = None
            tech_error_msg = None
        else:
            tech_error_msg_partial = None

        dur = int((time.monotonic() - t0) * 1000)
        had_tech_fail = tech_error_msg is not None
        common = {
            "sources": sources,
            "chunks": chunks,
            "search_rounds": search_rounds,
            "executed_queries": executed_queries,
            "pending_queries": [],
            "search_calls_used": search_calls_used,
            "search_api_requests": search_api_requests,
            "agent_summary": [a.model_dump() for a in agent_summary],
        }
        if had_tech_fail and len(chunks) == 0:
            events = _append_event(
                events,
                "researcher",
                round_no,
                "error",
                started_at,
                dur,
                tech_error_msg or "Arama servisi teknik hatası",
                on_event=on_event,
            )
            return {
                **common,
                "events": events,
                "technical_search_failure": True,
                "fatal_error_type": tech_error_type,
                "fatal_error_message": tech_error_msg,
            }

        summary = (
            f"Yeni benzersiz kaynak: {new_sources_count}, yeni kanıt parçası: {new_chunks_count}, toplam kaynak: {len(sources)}"
        )
        if tech_error_msg_partial:
            summary += (" · Bir ajan başarısız oldu, diğerleri devam etti: " if lang == "tr"
                        else " · One agent failed, others continued: ") + tech_error_msg_partial
        events = _append_event(
            events,
            "researcher",
            round_no,
            "finish",
            started_at,
            dur,
            "Kaynak toplama adımı tamamlandı." if lang == "tr" else "Source collection completed.",
            payload_summary=summary,
            on_event=on_event,
        )
        update: dict = {**common, "events": events, "technical_search_failure": had_tech_fail}
        if had_tech_fail and tech_error_msg:
            update["fatal_error_type"] = tech_error_type
            update["fatal_error_message"] = tech_error_msg
        return update

    def analyst_node(state: ResearchGraphState) -> dict:
        t0 = time.monotonic()
        started_at = _utc_now_iso()
        lang = state["language"]
        round_no = state["round_no"]
        events = _append_event(
            list(state["events"]),
            "analyst",
            round_no,
            "start",
            started_at,
            0,
            f"{round_no}. tur kanıt parçalarından tekil iddialar çıkarılıyor."
            if lang == "tr"
            else f"Extracting atomic claims for round {round_no}.",
            on_event=on_event,
        )

        ok, budget_msg = _budget_allows_model(state, config)
        if not ok:
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(events, "analyst", round_no, "error", started_at, dur, budget_msg, on_event=on_event)
            return {
                "events": events,
                "fatal_error_type": "budget_exhausted",
                "fatal_error_message": budget_msg,
            }

        try:
            analyst_out, usage = llm_provider.extract_claims(
                question=state["question"],
                language=lang,
                round_no=round_no,
                sub_questions=state["sub_questions"],
                sources=state["sources"],
                chunks=state["chunks"],
                existing_claims=state["claims"],
            )
            claims = list(state["claims"])
            existing_ids = {c.claim_id for c in claims}
            allow_independent_duplicates = state["mode"] == "live" and (
                getattr(llm_provider, "engine", None) == "local_fallback" or usage.measurement_type == "estimated"
            )
            existing_stmts = {
                (normalize_whitespace_nfc(c.statement).lower(), c.initial_source_id if allow_independent_duplicates else "")
                for c in claims
            }
            valid_sq_ids = {sq.sq_id for sq in state["sub_questions"]}
            sources_by_id = {s.source_id: s for s in state["sources"]}
            chunks_by_id = {ch.chunk_id: ch for ch in state["chunks"]}

            sq_texts = [sq.text for sq in state["sub_questions"]]
            added = 0
            for raw_claim in analyst_out.claims:
                if raw_claim.claim_id in existing_ids or is_question_statement(raw_claim.statement):
                    continue
                if not raw_claim.initial_chunk_id or not raw_claim.initial_quote.strip():
                    # Model kaynak/alıntı vermediyse iddiayı gerçek bir kaynak cümlesine sabitlemeyi dene
                    usable = [c for c in state["chunks"] if (s := sources_by_id.get(c.source_id)) is not None
                              and s.is_accessible and not s.exclusion_reason]
                    found = find_supporting_sentence(raw_claim.statement, usable)
                    if found is None:
                        continue
                    raw_claim = raw_claim.model_copy(update={
                        "initial_source_id": found[0].source_id, "initial_chunk_id": found[0].chunk_id,
                        "initial_quote": found[1]})
                src = sources_by_id.get(raw_claim.initial_source_id)
                if src is None or not src.is_accessible:
                    continue
                ch = chunks_by_id.get(raw_claim.initial_chunk_id)
                if ch is None or ch.source_id != raw_claim.initial_source_id:
                    continue
                stmt_norm = normalize_whitespace_nfc(raw_claim.statement).lower()
                stmt_key = (stmt_norm, raw_claim.initial_source_id if allow_independent_duplicates else "")
                if stmt_key in existing_stmts:
                    continue
                # Yeniden yazılmış alıntıyı parçanın gerçek cümlesine sabitle; bulunamazsa olduğu gibi kalır
                # ve birebir alıntı denetimi (guardrail) iddiayı yine reddeder.
                anchored = anchor_quote(raw_claim.initial_quote, raw_claim.statement, ch.excerpt_text)
                quote_text = anchored or raw_claim.initial_quote
                # Alt sorunun yeniden yazımı bir bulgu değildir ("…teorik sınırlarının incelenmesi.")
                if echoes_sub_question(raw_claim.statement, quote_text, sq_texts):
                    continue
                statement = raw_claim.statement
                same_language = looks_turkish(statement) == looks_turkish(quote_text)
                if same_language and question_frame_leak(statement, quote_text, state["question"]):
                    # Soru cümlesi iddiaya yapıştırılmış: kaynağın söylemediği bağ kurulmasın. Alıntı aynı dilde ve
                    # tek başına anlaşılırsa iddia alıntının kendisi olur; değilse iddia alınmaz.
                    replacement = quote_as_statement(quote_text) if looks_turkish(quote_text) == (lang == "tr") else None
                    if replacement is None:
                        continue
                    statement = replacement
                    stmt_norm = normalize_whitespace_nfc(statement).lower()
                    stmt_key = (stmt_norm, raw_claim.initial_source_id if allow_independent_duplicates else "")
                    if stmt_key in existing_stmts:
                        continue
                elif same_language and statement_prefix_coverage(statement, quote_text) < 0.5:
                    # Aynı dilde yazılmış iddianın sözcüklerinin yarısından fazlası alıntıda yoksa iddia alıntının
                    # söylemediğini söylüyor (canlı koşu: alıntıda olmayan "verimi yüksek ve … aktarmak için" eklendi).
                    continue
                sq_id = raw_claim.sq_id if raw_claim.sq_id in valid_sq_ids else (
                    state["sub_questions"][0].sq_id if state["sub_questions"] else "SQ1"
                )
                claims.append(
                    ClaimRecord(
                        claim_id=raw_claim.claim_id,
                        sq_id=sq_id,
                        statement=statement,
                        initial_source_id=raw_claim.initial_source_id,
                        initial_chunk_id=raw_claim.initial_chunk_id,
                        initial_quote=normalize_whitespace_nfc(quote_text),
                        initial_quote_language=raw_claim.initial_quote_language,
                        explanatory_note=raw_claim.explanatory_note,
                        round_created=round_no,
                    )
                )
                existing_ids.add(raw_claim.claim_id)
                existing_stmts.add(stmt_key)
                added += 1

            # Kabul edilmiş erişilebilir akademik kaynakların (arXiv/Crossref/S2 özeti) sessizce düşmesini önle:
            # Analist LLM bu kaynaklardan hiç iddia çıkarmadıysa özetten en uygun birebir cümleyi aday iddia yap.
            if state["mode"] == "live":
                claimed_sids = {c.initial_source_id for c in claims}
                used_nums = [int(m.group(1)) for cid in existing_ids if (m := re.fullmatch(r"C(\d+)", cid))]
                next_cid_num = max(used_nums, default=len(claims)) + 1
                for ch in state["chunks"]:
                    if ch.round_no != round_no or ch.source_id in claimed_sids:
                        continue
                    src = sources_by_id.get(ch.source_id)
                    if (
                        src is None
                        or src.source_category != SourceCategory.ACADEMIC
                        or not src.is_accessible
                        or src.exclusion_reason
                        or src.duplicate_of_source_id
                    ):
                        continue
                    candidates_sents = [
                        s for s in _extract_verbatim_sentences(ch.excerpt_text, state["question"])
                        if not is_speculative(s) and not is_question_statement(s)
                    ]
                    if not candidates_sents:
                        norm_ex = normalize_whitespace_nfc(ch.excerpt_text)
                        for part in re.split(r"(?<=[.!])\s+", norm_ex):
                            p = part.strip()
                            if (
                                25 <= len(p) <= 500
                                and p in norm_ex
                                and p[-1] in ".!"
                                and not is_speculative(p)
                                and not is_question_statement(p)
                            ):
                                candidates_sents.append(p)
                                break
                    if not candidates_sents:
                        continue
                    best_quote = normalize_whitespace_nfc(candidates_sents[0])
                    stmt_norm = best_quote.lower()
                    stmt_key = (stmt_norm, src.source_id if allow_independent_duplicates else "")
                    if stmt_key in existing_stmts:
                        continue
                    q_toks = _content_tokens(best_quote)
                    best_sq = (
                        max(
                            state["sub_questions"],
                            key=lambda sq: (len(q_toks & _content_tokens(f"{sq.text} {sq.search_intent}")), -sq.order_index),
                        ).sq_id
                        if state["sub_questions"]
                        else "SQ1"
                    )
                    q_lang = "tr" if looks_turkish(best_quote) else "en"
                    cid = f"C{next_cid_num}"
                    next_cid_num += 1
                    claims.append(
                        ClaimRecord(
                            claim_id=cid,
                            sq_id=best_sq,
                            statement=best_quote,
                            initial_source_id=src.source_id,
                            initial_chunk_id=ch.chunk_id,
                            initial_quote=best_quote,
                            initial_quote_language=q_lang,
                            round_created=round_no,
                        )
                    )
                    existing_ids.add(cid)
                    existing_stmts.add(stmt_key)
                    claimed_sids.add(src.source_id)
                    added += 1

            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(
                events,
                "analyst",
                round_no,
                "finish",
                started_at,
                dur,
                ("İddia çıkarımı tamamlandı." if lang == "tr" else "Claim extraction completed.")
                + _input_budget_note(usage, lang),
                payload_summary=f"Eklenen yeni iddia: {added}, toplam iddia: {len(claims)}" if lang == "tr" else f"New claims: {added}, total claims: {len(claims)}",
                model_calls_used=state["model_calls_used"] + usage.model_calls,
                on_event=on_event,
            )
            return {
                "claims": claims,
                "events": events,
                **_add_usage(state, usage),
            }
        except ProviderError as exc:
            safe_msg = redact_secrets(exc.message, secrets)
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(events, "analyst", round_no, "error", started_at, dur, safe_msg, on_event=on_event)
            return {
                "events": events,
                "fatal_error_type": exc.error_type,
                "fatal_error_message": safe_msg,
            }

    def verifier_node(state: ResearchGraphState) -> dict:
        t0 = time.monotonic()
        started_at = _utc_now_iso()
        lang = state["language"]
        round_no = state["round_no"]
        events = _append_event(
            list(state["events"]),
            "verifier",
            round_no,
            "start",
            started_at,
            0,
            f"{round_no}. tur kanıt denetimi yapılıyor."
            if lang == "tr"
            else f"Verifying claims against stored excerpts (round {round_no}).",
            on_event=on_event,
        )

        if not state["claims"]:
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(
                events,
                "verifier",
                round_no,
                "finish",
                started_at,
                dur,
                "Denetlenecek iddia bulunamadı." if lang == "tr" else "No claims to verify.",
                on_event=on_event,
            )
            return {"events": events}

        ok, budget_msg = _budget_allows_model(state, config)
        if not ok:
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(events, "verifier", round_no, "error", started_at, dur, budget_msg, on_event=on_event)
            return {
                "events": events,
                "fatal_error_type": "budget_exhausted",
                "fatal_error_message": budget_msg,
            }

        try:
            ver_out, usage = llm_provider.verify_claims(
                question=state["question"],
                language=lang,
                round_no=round_no,
                claims=state["claims"],
                sources=state["sources"],
                chunks=state["chunks"],
            )
            sources_by_id = {s.source_id: s for s in state["sources"]}
            chunks_by_id = {c.chunk_id: c for c in state["chunks"]}
            claims_by_id = {c.claim_id: c for c in state["claims"]}
            raw_by_claim = {v.claim_id: v for v in ver_out.verifications}

            prior_verifications = [v.model_copy() for v in state["verifications"]]
            new_verifications: list[VerificationRecord] = []

            for claim in state["claims"]:
                raw_v = raw_by_claim.get(claim.claim_id)
                if raw_v is None:
                    existing_final = next(
                        (pv for pv in prior_verifications if pv.claim_id == claim.claim_id and pv.is_final),
                        None,
                    )
                    if existing_final is not None:
                        continue
                    no_decision = VerifiedClaimLLM(claim_id=claim.claim_id, verdict=VerdictStatus.INSUFFICIENT,
                                                   rationale="")
                    upgraded = _upgrade_mirrored_claim(claim, no_decision, chunks_by_id, lang)
                    if upgraded.verdict == VerdictStatus.SUPPORTED:
                        # Denetçi karar üretmese de birebir alıntının sadık aktarımı olan iddia, tüm kurallardan geçerek
                        # destekli sayılabilir (K12 R13: "Alexander Fleming discovered penicillin in 1928.")
                        new_verifications.append(enforce_verification_guardrails(
                            claim=claims_by_id[claim.claim_id], raw_verification=upgraded, round_no=round_no,
                            sources_by_id=sources_by_id, chunks_by_id=chunks_by_id, language=lang,
                            research_question=state["question"],
                        ))
                        continue
                    checked = VerificationRecord(
                        claim_id=claim.claim_id,
                        round_no=round_no,
                        verdict=VerdictStatus.INSUFFICIENT,
                        rationale=(
                            "Denetçi bu iddia için karar üretmedi; kanıt yetersiz sayıldı."
                            if lang == "tr"
                            else "Verifier produced no decision for this claim; marked insufficient."
                        ),
                        is_final=True,
                    )
                else:
                    for pv in prior_verifications:
                        if pv.claim_id == claim.claim_id and pv.is_final:
                            pv.is_final = False
                    raw_v = _upgrade_mirrored_claim(claim, raw_v, chunks_by_id, lang)
                    raw_v = raw_v.model_copy(update={"rationale": localized_rationale(raw_v.rationale, raw_v.verdict, lang)})
                    checked = enforce_verification_guardrails(
                        claim=claims_by_id[claim.claim_id],
                        raw_verification=raw_v,
                        round_no=round_no,
                        sources_by_id=sources_by_id,
                        chunks_by_id=chunks_by_id,
                        language=lang,
                        research_question=state["question"],
                    )
                new_verifications.append(checked)

            all_verifications = [*prior_verifications, *new_verifications]
            # Denetçi her iddiayı tek kaynağıyla karşılaştırır; bağımsız kaynaklar arasındaki sayısal
            # çelişkileri deterministik olarak yakala (ör. 828 m / 829,8 m) ve iki tarafı da göster.
            all_verifications, conflict_pairs = apply_cross_source_conflicts(
                state["claims"], all_verifications, sources_by_id, lang,
            )
            summary_parts = [
                f"{v.claim_id}={verdict_label(v.verdict, lang)}"
                for v in all_verifications
                if v.is_final
            ]
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(
                events,
                "verifier",
                round_no,
                "finish",
                started_at,
                dur,
                ("Kanıt denetimi tamamlandı." if lang == "tr" else "Claim verification completed.")
                + (
                    (f" Kaynaklar arası {len(conflict_pairs)} sayısal çelişki işaretlendi."
                     if lang == "tr" else f" {len(conflict_pairs)} cross-source numeric conflict(s) flagged.")
                    if conflict_pairs else ""
                )
                + _input_budget_note(usage, lang),
                payload_summary=", ".join(summary_parts),
                model_calls_used=state["model_calls_used"] + usage.model_calls,
                on_event=on_event,
            )
            return {
                "verifications": all_verifications,
                "events": events,
                **_add_usage(state, usage),
            }
        except ProviderError as exc:
            safe_msg = redact_secrets(exc.message, secrets)
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(events, "verifier", round_no, "error", started_at, dur, safe_msg, on_event=on_event)
            return {
                "events": events,
                "fatal_error_type": exc.error_type,
                "fatal_error_message": safe_msg,
            }

    def plan_followup_node(state: ResearchGraphState) -> dict:
        started_at = _utc_now_iso()
        lang = state["language"]
        candidate = _pick_followup_candidate(state)
        if candidate is None:
            return {}
        ver, query = candidate
        reason = (
            f"{ver.claim_id} iddiası için 1. turda '{verdict_label(ver.verdict, lang)}' kararı verildi; "
            f"eksik kanıt: {ver.missing_info or ver.rationale}"
            if lang == "tr"
            else f"Round 1 marked {ver.claim_id} as '{verdict_label(ver.verdict, lang)}'; "
            f"missing evidence: {ver.missing_info or ver.rationale}"
        )
        events = _append_event(
            list(state["events"]),
            "router",
            2,
            "decision",
            started_at,
            0,
            "Yönlendirici koşullu 2. arama turunu başlattı."
            if lang == "tr"
            else "Router triggered conditional Round 2 follow-up search.",
            payload_summary=f"{ver.claim_id} -> '{query}' ({reason})",
            on_event=on_event,
        )
        claim = next((c for c in state["claims"] if c.claim_id == ver.claim_id), None)
        src = next((x for x in state["sources"] if claim and x.source_id == claim.initial_source_id), None)
        follow_agent = (src.found_by_agent if src and src.found_by_agent in (state.get("active_agents") or []) else None)
        return {
            "round_no": 2,
            "follow_up_agent": follow_agent,
            "pending_queries": [query],
            "follow_up_claim_id": ver.claim_id,
            "follow_up_reason": reason,
            "follow_up_missing_info": ver.missing_info,
            "events": events,
        }

    def reporter_node(state: ResearchGraphState) -> dict:
        t0 = time.monotonic()
        started_at = _utc_now_iso()
        lang = state["language"]
        is_retry = state.get("quality_retry_count", 0) > 0
        events = _append_event(
            list(state["events"]),
            "reporter",
            state["round_no"],
            "start",
            started_at,
            0,
            "Kalite geçidi geri bildirimi ile rapor düzeltiliyor."
            if is_retry and lang == "tr"
            else ("Son rapor ve kaynakça derleniyor." if lang == "tr" else "Compiling final report and bibliography."),
            on_event=on_event,
        )

        sources_by_id = {s.source_id: s for s in state["sources"]}
        claims_by_id = {c.claim_id: c for c in state["claims"]}
        final_vers = [v for v in state["verifications"] if v.is_final]
        translation_usage = UsageDelta(model_calls=0)
        if state["mode"] == "live" and not is_retry and state["fatal_error_message"] is None:
            claims_by_id, translation_usage, translated_n = _translate_report_claims(
                llm_provider, claims_by_id, final_vers, lang, _budget_allows_model(state, config)[0],
            )
            if translated_n:
                events = _append_event(
                    events, "reporter", state["round_no"], "info", started_at, 0,
                    (f"{translated_n} iddia metni rapor diline çevrildi; alıntılar özgün dilinde korundu."
                     if lang == "tr" else f"{translated_n} claim statement(s) translated; quotes kept verbatim."),
                    on_event=on_event,
                )
        local_engine = state["mode"] == "live" and (
            getattr(llm_provider, "engine", None) == "local_fallback"
            or state["token_measurement_type"] == "estimated"
        )
        merged = {}
        if local_engine:
            final_vers, merged = consolidate_local_findings(claims_by_id, final_vers, sources_by_id, lang)
        round1_by_claim = {
            v.claim_id: v for v in state["verifications"] if v.round_no == 1
        }

        supported_findings: list[ReportFindingItem] = []
        conflicts: list[ConflictComparisonItem] = []
        limitations: list[LimitationItem] = []
        quantitative_comparisons: list[str] = []
        counter_evidence_summary: list[str] = []

        for ver in final_vers:
            claim = claims_by_id.get(ver.claim_id)
            if claim is None:
                continue
            if ver.verdict == VerdictStatus.SUPPORTED:
                cite_ids: list[str] = []
                for ev in ver.evidence_items:
                    if ev.role == EvidenceRole.SUPPORTING and ev.source_id in sources_by_id and ev.source_id not in cite_ids:
                        cite_ids.append(ev.source_id)
                if not cite_ids:
                    limitations.append(
                        LimitationItem(
                            claim_id=claim.claim_id,
                            sq_id=claim.sq_id,
                            statement=claim.statement,
                            verdict=VerdictStatus.INSUFFICIENT,
                            rationale=ver.rationale,
                            missing_info=ver.missing_info,
                        )
                    )
                    continue
                supported_findings.append(
                    ReportFindingItem(
                        claim_id=claim.claim_id,
                        sq_id=claim.sq_id,
                        statement=claim.statement,
                        citation_ids=cite_ids,
                        quotes=ver.evidence_items,
                        rationale=ver.rationale,
                        causation_warning=ver.causation_warning,
                        numeric_context=ver.numeric_context,
                        single_source_warning=ver.single_source_warning,
                        independent_support_count=ver.independent_support_count,
                        language_note=_foreign_note(lang) if local_engine and claim.initial_quote_language != lang else None,
                    )
                )
                if ver.numeric_context or re.search(
                    r"\d", re.sub(r"\b(?:19|20)\d{2}\b", "", claim.statement)
                ):
                    cites = " ".join(f"[{sid}]" for sid in cite_ids)
                    ctx = f" — Bağlam: {ver.numeric_context}" if ver.numeric_context else ""
                    quantitative_comparisons.append(
                        f"**{claim.claim_id}** {cites}: {claim.statement}{ctx}"
                    )
            elif ver.verdict == VerdictStatus.CONFLICTING and len(ver.evidence_items) >= 2:
                conflicts.append(
                    ConflictComparisonItem(
                        claim_id=claim.claim_id,
                        sq_id=claim.sq_id,
                        statement=claim.statement,
                        explanation=ver.rationale,
                        side_a=ver.evidence_items[0],
                        side_b=ver.evidence_items[1],
                    )
                )
                counter_evidence_summary.append(
                    f"{claim.claim_id} ([{ver.evidence_items[0].source_id}] vs [{ver.evidence_items[1].source_id}]): {ver.rationale}"
                )
            else:
                r1 = round1_by_claim.get(claim.claim_id)
                init_v = r1.verdict if (r1 and r1.round_no < ver.round_no) else None
                init_r = r1.rationale if (r1 and r1.round_no < ver.round_no) else None
                limitations.append(
                    LimitationItem(
                        claim_id=claim.claim_id,
                        sq_id=claim.sq_id,
                        statement=claim.statement,
                        verdict=ver.verdict,
                        rationale=ver.rationale,
                        missing_info=ver.missing_info,
                        initial_verdict=init_v,
                        initial_rationale=init_r,
                        counter_evidence=ver.evidence_items,
                    )
                )
                if ver.verdict == VerdictStatus.CONTRADICTED:
                    c_sids = " ".join(f"[{e.source_id}]" for e in ver.evidence_items)
                    counter_evidence_summary.append(
                        f"{claim.claim_id} ({c_sids}): {ver.rationale}"
                    )

        referenced_sids = (
            {sid for f in supported_findings for sid in f.citation_ids}
            | {c.side_a.source_id for c in conflicts}
            | {c.side_b.source_id for c in conflicts}
            | {ev.source_id for lim in limitations for ev in lim.counter_evidence}
        )
        if referenced_sids:
            bib_sources = [
                s
                for s in state["sources"]
                if s.is_mock
                or (
                    s.source_id in referenced_sids
                    and not (
                        s.duplicate_of_source_id is not None
                        and s.duplicate_of_source_id in referenced_sids
                    )
                )
            ]
        else:
            bib_sources = [
                s
                for s in state["sources"]
                if s.is_mock
                or (s.is_accessible and s.relevance_score >= 0.2 and s.duplicate_of_source_id is None)
            ]
            bib_sources.sort(key=lambda s: (-s.relevance_score, -s.credibility_score))
            bib_sources = bib_sources[:3]

        bibliography = [
            BibliographyItem(
                source_id=s.source_id,
                title=s.title,
                publisher=s.publisher,
                author=s.author,
                published_date=s.published_date,
                retrieved_at=s.retrieved_at,
                url=s.url,
                language=s.language,
                provider=s.provider,
                is_mock=s.is_mock,
                evidence_level=s.evidence_level,
                source_type=s.source_type,
                retrieval_method=s.retrieval_method,
                relevance_assessment=s.relevance_assessment,
                credibility_score=s.credibility_score,
                is_accessible=s.is_accessible,
                duplicate_of_source_id=s.duplicate_of_source_id,
            )
            for s in bib_sources
        ]

        updated_sqs = [sq.model_copy() for sq in state["sub_questions"]]
        open_questions: list[str] = []
        clean_q = clean_question_title(state["question"])
        title = extract_topic(state["question"]) if state["mode"] == "live" else clean_q
        short_answer = ""
        overall_assessment = ""
        usage_delta = UsageDelta(model_calls=0)
        enriched = None

        fatal_msg = state["fatal_error_message"]
        fatal_type = state["fatal_error_type"]
        has_usable_evidence = len(state["chunks"]) > 0

        if getattr(llm_provider, "stopped", False) or (state["technical_search_failure"] and not has_usable_evidence):
            final_status = RunStatus.FAILED
            short_answer = f"{t('technical_error_prefix', lang)}: {fatal_msg}"
            open_questions = [sq.text for sq in updated_sqs] or [clean_q]
            overall_assessment = short_answer
        elif fatal_msg and not supported_findings and not conflicts and not has_usable_evidence:
            final_status = RunStatus.FAILED
            short_answer = f"{t('technical_error_prefix', lang)}: {fatal_msg}"
            open_questions = [sq.text for sq in updated_sqs] or [clean_q]
            overall_assessment = short_answer
        else:
            ok_budget, _ = _budget_allows_model(state, config)
            can_call_llm = state["mode"] == "demo" and ok_budget and fatal_msg is None and not is_retry
            if can_call_llm and (len(state["chunks"]) > 0 or state["mode"] == "demo"):
                try:
                    syn_out, usage_delta = llm_provider.synthesize_report(
                        question=state["question"],
                        language=lang,
                        sub_questions=updated_sqs,
                        claims=state["claims"],
                        verifications=state["verifications"],
                        sources=state["sources"],
                    )
                    title = clean_question_title(syn_out.title) if syn_out.title else title
                    short_answer = syn_out.short_answer
                    overall_assessment = syn_out.overall_assessment
                    sq_status_map = {u.sq_id: u.status for u in syn_out.sub_question_updates}
                    for sq in updated_sqs:
                        if sq.sq_id in sq_status_map:
                            sq.status = sq_status_map[sq.sq_id]
                    open_questions = list(syn_out.open_questions)
                except ProviderError as exc:
                    fatal_type = fatal_type or exc.error_type
                    fatal_msg = fatal_msg or redact_secrets(exc.message, secrets)

            # Kalite geçidi düzeltmesi veya deterministik sentez yedeği
            if is_retry or not short_answer:
                if len(state["sources"]) == 0:
                    short_answer = (
                        f"{t('empty_search_notice', lang)} "
                        + (
                            "Destekli bir bulguya ulaşılamadı."
                            if lang == "tr"
                            else "No supported findings could be verified."
                        )
                    )
                    overall_assessment = short_answer
                elif conflicts and (state["mode"] == "demo" or not supported_findings):
                    c0 = conflicts[0]
                    short_answer = (
                        f"İki bağımsız kaynak çeliştiği için kesin hüküm verilmemiştir: [{c0.side_a.source_id}] ve [{c0.side_b.source_id}] farklı sonuçlar bildirmektedir."
                        if lang == "tr"
                        else f"No definitive conclusion due to conflicting independent sources [{c0.side_a.source_id}] and [{c0.side_b.source_id}]."
                    )
                    overall_assessment = short_answer
                else:
                    short_answer, overall_assessment = _build_academic_synthesis(
                        question=state["question"],
                        language=lang,
                        sub_questions=updated_sqs,
                        claims=list(claims_by_id.values()),
                        verifications=final_vers,
                        sources=state["sources"],
                        supported_only=state["mode"] == "live",
                    )
                    if conflicts and state["mode"] == "live":
                        short_answer = f"{short_answer} {_conflict_sentence(conflicts, lang)}".strip()

            # Alt soruların findings, remaining_gaps ve durumlarını kanıta göre kesinleştir
            for sq in updated_sqs:
                sq_sup = [f for f in supported_findings if f.sq_id == sq.sq_id]
                sq_conf = [c for c in conflicts if c.sq_id == sq.sq_id]
                sq_lim = [lim for lim in limitations if lim.sq_id == sq.sq_id]
                sq.findings = [f"{f.statement} {' '.join(f'[{s}]' for s in f.citation_ids)}" for f in sq_sup]
                sq.remaining_gaps = [
                    lim.missing_info or lim.rationale for lim in sq_lim
                ]
                has_unanswered_gap = any(
                    lim.verdict in (VerdictStatus.INSUFFICIENT, VerdictStatus.IRRELEVANT)
                    for lim in sq_lim
                )
                has_contra = any(lim.verdict == VerdictStatus.CONTRADICTED for lim in sq_lim)

                if sq_conf:
                    sq.status = SubQuestionStatus.CONFLICTING
                elif not sq_sup and not has_contra:
                    # Kanıt yetersiz veya hiç iddia yoksa ASLA 'Yanıtlandı' olamaz
                    sq.status = SubQuestionStatus.UNANSWERED
                elif sq_sup and has_unanswered_gap:
                    sq.status = SubQuestionStatus.PARTIALLY_ANSWERED
                elif sq_sup or has_contra:
                    if sq.status == SubQuestionStatus.UNANSWERED:
                        sq.status = SubQuestionStatus.ANSWERED

            # Açık soruları ve kısa yanıt atıflarını tutarlı kıl
            open_questions = [
                sq.text
                for sq in updated_sqs
                if sq.status in (SubQuestionStatus.UNANSWERED, SubQuestionStatus.CONFLICTING)
            ]
            if not open_questions and len(state["sources"]) == 0:
                open_questions = [clean_q]

            # Geçersiz [S#] atıflarını kısa yanıttan temizle
            def _clean_cite(match: re.Match) -> str:
                sid = match.group(1)
                return f"[{sid}]" if sid in sources_by_id else ""

            short_answer = _deduplicate_sentences(_CITATION_TAG_RE.sub(_clean_cite, short_answer))
            if not overall_assessment:
                _, overall_assessment = _build_academic_synthesis(
                    question=state["question"],
                    language=lang,
                    sub_questions=updated_sqs,
                    claims=list(claims_by_id.values()),
                    verifications=final_vers,
                    sources=state["sources"],
                )

            if fatal_msg:
                final_status = RunStatus.PARTIAL
            elif len(state["sources"]) == 0 and state["technical_search_failure"]:
                final_status = RunStatus.FAILED
            else:
                final_status = RunStatus.COMPLETED

        evidence_by_src = _supported_evidence_by_source(list(claims_by_id.values()), final_vers)
        if state["mode"] == "live" and not fatal_msg and not is_retry and supported_findings and (
            getattr(llm_provider, "engine", None) in ("evren", "local_llm") and _budget_allows_model(state, config)[0]
        ):
            accepted = {finding.claim_id for finding in supported_findings}
            synthesize = getattr(llm_provider, "synthesize_answer", llm_provider.synthesize_report)
            try:
                enriched, usage_delta = synthesize(
                    question=state["question"], language=lang, sub_questions=updated_sqs,
                    claims=[claim for claim in claims_by_id.values() if claim.claim_id in accepted],
                    verifications=[ver for ver in final_vers if ver.claim_id in accepted],
                    sources=bib_sources,
                )
                # Modelin yazdığı doğrudan yanıt yalnızca kanıta bağlı cümleleriyle kullanılır (atıf, sayı ve sözcük
                # denetimi); hiçbir cümle geçmezse deterministik özet kalır.
                grounded, rejected = validate_grounded_answer(
                    enriched.short_answer, evidence_by_src,
                    language=lang,
                )
                if _CITATION_TAG_RE.search(grounded):
                    short_answer = grounded
                    if conflicts:
                        short_answer = f"{short_answer} {_conflict_sentence(conflicts, lang)}".strip()
                events = _append_event(
                    events, "reporter", state["round_no"], "info", started_at, 0,
                    (f"Model yazımı yanıt denetlendi: {len(rejected)} kanıtsız cümle çıkarıldı."
                     if lang == "tr" else f"Model-written answer checked: {len(rejected)} ungrounded sentence(s) removed.")
                    if _CITATION_TAG_RE.search(grounded) else
                    ("Model yazımı yanıt kanıt denetiminden geçmedi; kanıt özetinden üretilen yanıt kullanıldı."
                     if lang == "tr" else "Model-written answer failed the grounding check; the evidence summary is used."),
                    payload_summary=" | ".join(rejected)[:600],
                    on_event=on_event,
                )
            except ProviderError as exc:
                error = redact_secrets(exc.message, secrets)
                # Doğrulanmış bulgular ve deterministik akademik sentez zaten hazır olduğundan, isteğe bağlı
                # zenginleştirme çağrısındaki şema/uzunluk hatası tüm koşumu 'partial' durumuna düşürmez.
                events = _append_event(
                    events, "reporter", state["round_no"], "info", started_at, 0,
                    (f"Model yazımı yanıt alınamadı ({error}); kanıt özetinden üretilen yanıt kullanıldı."
                     if lang == "tr" else f"Model-written answer unavailable ({error}); evidence summary used."),
                    on_event=on_event,
                )

        narrative = build_structured_academic_narrative(
            question=state["question"],
            language=lang,
            research_mode=state.get("research_mode", "web"),
            sub_questions=updated_sqs,
            supported_findings=supported_findings,
            conflicts=conflicts,
            limitations=limitations,
            sources=state["sources"],
            short_answer=short_answer,
        )
        exec_summary = narrative["executive_summary"]
        key_bullets = narrative["key_finding_bullets"]
        thematic_secs: list[ThematicSection] = narrative["thematic_sections"]
        domain_lims: list[str] = narrative["domain_limitations"]
        conclusion_para = narrative["conclusion_paragraph"]

        if enriched is not None and evidence_by_src:
            if enriched.executive_summary.strip():
                g_exec, _ = validate_grounded_answer(
                    enriched.executive_summary, evidence_by_src, min_word_coverage=0.42, language=lang,
                )
                if _CITATION_TAG_RE.search(g_exec) and len(g_exec) >= 60:
                    exec_summary = g_exec
            if enriched.key_finding_bullets:
                valid_bullets: list[str] = []
                for b in enriched.key_finding_bullets[:6]:
                    g_b, _ = validate_grounded_answer(b, evidence_by_src, min_word_coverage=0.45, language=lang)
                    if _CITATION_TAG_RE.search(g_b):
                        valid_bullets.append(g_b)
                if len(valid_bullets) >= 2:
                    key_bullets = valid_bullets[:5]
            if enriched.thematic_sections:
                valid_themes: list[ThematicSection] = []
                for sec in enriched.thematic_sections[:4]:
                    clean_h = re.sub(r"^(?:SQ\d+|C\d+)\s*[:·\-—]\s*", "", sec.heading.strip(), flags=re.I)
                    if not clean_h:
                        continue
                    g_paras: list[str] = []
                    for para in sec.paragraphs:
                        g_p, _ = validate_grounded_answer(
                            para, evidence_by_src, min_word_coverage=0.40, language=lang,
                        )
                        if _CITATION_TAG_RE.search(g_p):
                            g_paras.append(g_p)
                    if g_paras:
                        cites_in_p = list(dict.fromkeys(_CITATION_TAG_RE.findall(" ".join(g_paras))))
                        valid_themes.append(
                            ThematicSection(
                                heading=clean_h,
                                paragraphs=g_paras,
                                source_ids=[s for s in cites_in_p if s in sources_by_id],
                                claim_ids=[cid for cid in sec.claim_ids if cid in claims_by_id],
                            )
                        )
                if valid_themes:
                    thematic_secs = valid_themes
            if enriched.conclusion_paragraph.strip():
                g_conc, _ = validate_grounded_answer(
                    enriched.conclusion_paragraph, evidence_by_src, min_word_coverage=0.38, language=lang,
                )
                if _CITATION_TAG_RE.search(g_conc) and len(g_conc) >= 50:
                    conclusion_para = g_conc
            if enriched.domain_limitations:
                clean_llm_lims = [
                    lim.strip() for lim in enriched.domain_limitations
                    if lim.strip() and not is_guardrail_noise(lim)
                ]
                for item in clean_llm_lims[:4]:
                    if item.lower() not in {d.lower() for d in domain_lims}:
                        domain_lims.append(item)

        if conclusion_para and final_status != RunStatus.FAILED:
            overall_assessment = conclusion_para

        method_scope = (
            f"Derinlik: {state['depth']} · Taranan kaynak: {len(state['sources'])} · "
            f"Arama turu: {max((sr.round_no for sr in state['search_rounds']), default=1)}. "
            f"{state['scope_notes']}"
        ).strip()

        report = FinalReport(
            title=title,
            language=RunLanguage(lang),
            short_answer=short_answer,
            executive_summary=exec_summary,
            key_finding_bullets=key_bullets,
            thematic_sections=thematic_secs,
            domain_limitations=domain_lims,
            conclusion_paragraph=conclusion_para,
            **report_items(
                supported_findings, lang, enriched, question=state["question"],
                sub_questions=updated_sqs, limitations=limitations,
            ),
            research_purpose=state.get("research_purpose") or state["plan_summary"] or clean_q,
            methodology_and_scope=method_scope,
            sub_questions=updated_sqs,
            supported_findings=supported_findings,
            quantitative_comparisons=quantitative_comparisons,
            conflicts=conflicts,
            counter_evidence_summary=counter_evidence_summary,
            limitations=limitations,
            overall_assessment=overall_assessment,
            open_questions=open_questions,
            bibliography=bibliography,
            error_notice=fatal_msg,
        )
        attach_evidence_analysis(report, state["claims"], state["verifications"], state["sources"],
                                 state["chunks"], updated_sqs, lang)

        dur_total = int((time.monotonic() - state["started_monotonic"]) * 1000)
        usage_update = _add_usage(state, _sum_usage(translation_usage, usage_delta))
        preview_meta = RunMetadata(
            run_id=state["run_id"],
            idempotency_key=state["idempotency_key"],
            question=state["question"],
            language=RunLanguage(lang),
            depth=ResearchDepth(state["depth"]),
            mode=RunMode(state["mode"]),
            model_name=state["model_name"],
            started_at=state["started_at"],
            finished_at=_utc_now_iso(),
            duration_ms=dur_total,
            status=final_status,
            plan_summary=state["plan_summary"],
            scope_notes=state["scope_notes"],
            research_purpose=state.get("research_purpose", ""),
            timeframe=state.get("timeframe", ""),
            key_concepts=state.get("key_concepts", []),
            model_calls=usage_update["model_calls_used"],
            search_calls=state["search_calls_used"],
            prompt_tokens=usage_update["prompt_tokens"],
            completion_tokens=usage_update["completion_tokens"],
            total_tokens=usage_update["total_tokens"],
            token_measurement_type=usage_update["token_measurement_type"],
            error_type=fatal_type,
            error_message=fatal_msg,
        )
        preview_bundle = RunBundle(
            metadata=preview_meta,
            sub_questions=updated_sqs,
            search_rounds=state["search_rounds"],
            sources=state["sources"],
            chunks=state["chunks"],
            claims=state["claims"],
            verifications=state["verifications"],
            events=events,
            report=report,
        )
        from p04_research.export.markdown_export import render_report_markdown

        report.report_markdown = render_report_markdown(preview_bundle)

        dur_node = int((time.monotonic() - t0) * 1000)
        events = _append_event(
            events,
            "reporter",
            state["round_no"],
            "finish" if final_status != RunStatus.FAILED else "error",
            started_at,
            dur_node,
            "Son rapor derlendi." if lang == "tr" else "Final report compiled.",
            payload_summary=f"Durum: {final_status.value}, Destekli: {len(supported_findings)}, Çelişki: {len(conflicts)}, Sınırlılık: {len(limitations)}" if lang == "tr" else f"Status: {final_status.value}, supported: {len(supported_findings)}, conflicts: {len(conflicts)}, limitations: {len(limitations)}",
            model_calls_used=usage_update["model_calls_used"],
            on_event=on_event,
        )

        return {
            "sub_questions": updated_sqs,
            "claims": [claims_by_id.get(c.claim_id, c) for c in state["claims"]],
            "verifications": [
                merged.get(ver.claim_id, ver) if ver.is_final else ver for ver in state["verifications"]
            ],
            "report": report,
            "status": final_status.value,
            "fatal_error_type": fatal_type,
            "fatal_error_message": fatal_msg,
            "events": events,
            **usage_update,
        }

    def quality_gate_node(state: ResearchGraphState) -> dict:
        """Raportör çıktısını 10 kalite ölçütüne göre denetler ve teknik başarıdan ayrı puanlar."""
        t0 = time.monotonic()
        started_at = _utc_now_iso()
        lang = state["language"]
        rep = state["report"]
        events = list(state["events"])

        if rep is None or state["status"] == RunStatus.FAILED.value:
            events = _append_event(
                events,
                "quality_gate",
                state["round_no"],
                "finish",
                started_at,
                int((time.monotonic() - t0) * 1000),
                "Teknik hata nedeniyle kalite geçidi atlandı.",
                on_event=on_event,
            )
            update = {
                "quality_passed": False,
                "research_quality": "insufficient_evidence",
                "quality_feedback": [],
                "events": events,
            }
            if rep is not None:
                rep.research_quality = "insufficient_evidence"
                update["report"] = rep
            return update

        sources_by_id = {s.source_id: s for s in state["sources"]}
        final_vers = {v.claim_id: v for v in state["verifications"] if v.is_final}
        defects: list[str] = []

        # 1. Başlık kesme kontrolü
        if rep.title.rstrip().endswith("..."):
            defects.append("Rapor başlığı üç nokta (...) ile kesilmiş.")

        # 2. Kısa yanıt boş / çelişkili / geçersiz atıflı olmamalı
        if not rep.short_answer.strip():
            defects.append("Yönetici özeti / kısa yanıt boş.")
        for ref_sid in _CITATION_TAG_RE.findall(rep.short_answer):
            if ref_sid not in sources_by_id:
                defects.append(f"Kısa yanıtta geçersiz kaynak kimliği [{ref_sid}] bulundu.")

        # 3. Destekli bulgularda ilgisiz veya geçersiz kaynaklı iddia olmamalı
        for f in rep.supported_findings:
            if not f.citation_ids or any(sid not in sources_by_id for sid in f.citation_ids):
                defects.append(f"{f.claim_id} bulgusunun geçerli kaynak atıfı eksik.")
            v = final_vers.get(f.claim_id)
            if v is not None and v.verdict != VerdictStatus.SUPPORTED:
                defects.append(f"{f.claim_id} kesin destekli olmadığı halde bulgularda yer alıyor.")

        # 4. Çelişkili kaynaklar varken özet tek yanlı hüküm vermemeli
        if (
            rep.conflicts and (state["mode"] == "demo" or not rep.supported_findings)
            and "çeliş" not in rep.short_answer.lower() and "conflict" not in rep.short_answer.lower()
        ):
            defects.append("Çelişen kaynaklar kısa yanıtta dengeli biçimde belirtilmedi.")

        # 5. Açık sorular / alt soru durumu tutarlılığı
        unanswered_texts = {sq.text for sq in rep.sub_questions if sq.status == SubQuestionStatus.UNANSWERED}
        if unanswered_texts and not any(t in rep.open_questions for t in unanswered_texts):
            defects.append("Yanıtsız alt sorular Açık Sorular listesine tam aktarılmadı.")

        # 6. Kısa yanıtta tekrar cümle kontrolü
        raw_sents = [s.strip().lower() for s in re.split(r"(?<=[.!?])\s+", rep.short_answer) if s.strip()]
        if len(raw_sents) != len(set(raw_sents)):
            defects.append("Kısa yanıt içinde tekrarlanan cümleler tespit edildi.")

        retry_count = state.get("quality_retry_count", 0)
        if defects and retry_count < config.max_quality_retries:
            dur = int((time.monotonic() - t0) * 1000)
            events = _append_event(
                events,
                "quality_gate",
                state["round_no"],
                "decision",
                started_at,
                dur,
                "Kalite geçidi düzeltilebilir eksikler tespit etti; raportöre geri gönderiliyor.",
                payload_summary="; ".join(defects),
                on_event=on_event,
            )
            return {
                "quality_retry_count": retry_count + 1,
                "quality_feedback": defects,
                "quality_passed": False,
                "events": events,
            }

        if defects:
            research_quality = "needs_improvement"
            quality_passed = False
        elif not rep.supported_findings and not rep.conflicts:
            research_quality = "insufficient_evidence"
            quality_passed = True
        else:
            research_quality = "high"
            quality_passed = True

        fallback_reason = getattr(llm_provider, "fallback_reason", None)
        if fallback_reason:
            if research_quality == "high":
                research_quality = "needs_improvement"
            defects.append(
                ("Sınırlı kalite: yerel motor kullanıldı. " if lang == "tr" else "Limited quality: local fallback was used. ")
                + redact_secrets(fallback_reason, secrets)
            )

        # Kaynaklar arası çelişkiyi doğru tespit etmek de alt soruyu ele almaktır
        answered = {finding.sq_id for finding in rep.supported_findings} | {c.sq_id for c in rep.conflicts}
        coverage = len(answered & {sq.sq_id for sq in rep.sub_questions}) / max(1, len(rep.sub_questions))
        cited = {
            sid for finding in rep.supported_findings for sid in finding.citation_ids
            if sid in sources_by_id
        } | {
            side.source_id for c in rep.conflicts for side in (c.side_a, c.side_b)
            if side.source_id in sources_by_id
        }
        if state["mode"] == "live" and rep.sub_questions:
            # Alt soruların bir kısmı yanıtlanıp asıl soru yanıtsız kalırsa rapor yüksek puan almamalı (canlı koşu:
            # "damıtmanın sınırları neler?" sorusuna yalnızca genel SLM tanımlarıyla 68/100 verilmişti)
            anchor = QueryAnchor(state["question"])
            direct = max(rep.sub_questions, key=lambda sq: (anchor.coverage(sq.text), -sq.order_index))
            if direct.sq_id not in answered:
                defects.append(
                    f"Asıl soru ({direct.sq_id}) doğrudan yanıtlanmadı; bulgular yalnızca yan alt soruları kapsıyor."
                    if lang == "tr" else
                    f"The main question ({direct.sq_id}) was not answered directly; findings cover side questions only."
                )
        trusted_types = {SourceType.OFFICIAL_INSTITUTION, SourceType.ACADEMIC_PEER_REVIEWED, SourceType.ENCYCLOPEDIA}
        trusted_ratio = sum(sources_by_id[sid].source_type in trusted_types for sid in cited) / max(1, len(cited))
        social_count = sum(sources_by_id[sid].source_type == SourceType.VIDEO_SOCIAL_MEDIA for sid in cited)
        overview = is_overview_question(state["question"])
        finding_count = len(rep.supported_findings)
        verified_count = sum(status.status == "verified" for status in rep.claim_statuses)
        academic_cited = sum(sources_by_id[sid].source_category == SourceCategory.ACADEMIC for sid in cited)
        if state["mode"] == "live" and finding_count and verified_count == 0:
            defects.append("Tüm bulgular yalnızca kısmen destekleniyor; yüksek kalite etiketi verilemez." if lang == "tr"
                           else "All findings are only partially supported; a high-quality label is not warranted.")
        if state["mode"] == "live" and state.get("research_mode") in ("academic", "hybrid") and not academic_cited:
            defects.append("Akademik kapsam seçildi ancak doğrulanmış bulgularda akademik kaynak kullanılmadı." if lang == "tr"
                           else "Academic scope was selected, but no academic source supports the verified findings.")
        fallback_used = bool(fallback_reason) or (
            state["mode"] == "live" and state["token_measurement_type"] == "estimated"
        )
        points = {
            "coverage_points": round(35 * coverage),
            "finding_points": round(30 * min(1, finding_count / (5 if overview else 3))),
            "trusted_source_points": round(20 * trusted_ratio),
            "source_integrity_points": 10 if cited and not social_count else 0,
            "engine_points": 0 if fallback_used or not cited else 5,
        }
        raw_score = sum(points.values())
        # Etiket her modda puanla tutarlı olmalı: 80 altı hiçbir rapor "Yüksek" sayılmaz
        quality_limited = defects or raw_score < 80 or (state["mode"] == "live" and (
            (overview and finding_count < 5) or social_count or fallback_used
        ))
        if quality_limited and research_quality == "high":
            research_quality = "needs_improvement"
        score = min(raw_score, 79) if quality_limited else raw_score
        rep.quality_score = score
        rep.quality_breakdown = {
            "answered_sub_question_ratio": round(coverage, 3),
            "supported_finding_count": finding_count,
            "fully_verified_finding_count": verified_count,
            "academic_sources_cited": academic_cited,
            "trusted_source_ratio": round(trusted_ratio, 3),
            "social_sources_used": social_count,
            "local_fallback_used": int(fallback_used),
            **points,
            "score_cap_adjustment": score - raw_score,
        }
        rep.research_quality = research_quality
        rep.quality_notes = defects
        from p04_research.export.markdown_export import render_report_markdown

        meta_copy = RunMetadata(
            run_id=state["run_id"],
            idempotency_key=state["idempotency_key"],
            question=state["question"],
            language=RunLanguage(lang),
            depth=ResearchDepth(state["depth"]),
            mode=RunMode(state["mode"]),
            model_name=state["model_name"],
            started_at=state["started_at"],
            finished_at=_utc_now_iso(),
            duration_ms=int((time.monotonic() - state["started_monotonic"]) * 1000),
            status=RunStatus(state["status"]),
            plan_summary=state["plan_summary"],
            scope_notes=state["scope_notes"],
            research_purpose=state.get("research_purpose", ""),
            timeframe=state.get("timeframe", ""),
            key_concepts=state.get("key_concepts", []),
            model_calls=state["model_calls_used"],
            search_calls=state["search_calls_used"],
            prompt_tokens=state["prompt_tokens"],
            completion_tokens=state["completion_tokens"],
            total_tokens=state["total_tokens"],
            token_measurement_type=state.get("token_measurement_type", "unmeasured"),
            research_quality=research_quality,
            llm_engine=getattr(llm_provider, "engine", None),
            fallback_reason=redact_secrets(fallback_reason, secrets) if fallback_reason else None,
            error_type=state["fatal_error_type"],
            error_message=state["fatal_error_message"],
        )
        preview_bundle = RunBundle(
            metadata=meta_copy,
            sub_questions=rep.sub_questions,
            search_rounds=state["search_rounds"],
            sources=state["sources"],
            chunks=state["chunks"],
            claims=state["claims"],
            verifications=state["verifications"],
            events=events,
            report=rep,
        )
        rep.report_markdown = render_report_markdown(preview_bundle)

        dur = int((time.monotonic() - t0) * 1000)
        events = _append_event(
            events,
            "quality_gate",
            state["round_no"],
            "finish",
            started_at,
            dur,
            f"Kalite geçidi tamamlandı: {research_quality}",
            payload_summary=f"Geçti: {quality_passed}, Notlar: {len(defects)}",
            on_event=on_event,
        )
        return {
            "report": rep,
            "quality_passed": quality_passed,
            "research_quality": research_quality,
            "quality_feedback": defects,
            "events": events,
        }

    return {
        "planner": planner_node,
        "researcher": researcher_node,
        "analyst": analyst_node,
        "verifier": verifier_node,
        "plan_followup": plan_followup_node,
        "reporter": reporter_node,
        "quality_gate": quality_gate_node,
    }
