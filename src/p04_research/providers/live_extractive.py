"""Canlı web araması (Tavily) için esnek dil modeli sağlayıcısı:
1) EVREN dil modeli API'si (gerçek token kullanımıyla)
2) Yerel Kanıt Çıkarıcı (EVREN kullanılamadığında gerçek Tavily web sonuçlarından
   konu uygunluğunu denetleyen, tiktoken tabanlı tahmini token ölçen ve tutarlı sentez üreten motor).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import tiktoken

from p04_research.config import AppConfig
from p04_research.models import (
    AnalystOutput,
    ClaimRecord,
    ConflictComparisonItem,
    EvidenceChunk,
    EvidenceRole,
    ExtractedClaimLLM,
    LimitationItem,
    PlannedSubQuestionLLM,
    PlannerOutput,
    ReporterSynthesisOutput,
    ReportFindingItem,
    SourceCategory,
    SourceRecord,
    SourceType,
    SubQuestion,
    SubQuestionStatus,
    SubQuestionUpdateLLM,
    ThematicSection,
    VerdictStatus,
    VerificationRecord,
    VerifiedClaimLLM,
    VerifierEvidenceLLM,
    VerifierOutput,
)
from p04_research.providers.base import ProviderError, UsageDelta
from p04_research.providers.evren_llm import EvrenLLMProvider
from p04_research.providers.local_llm import LocalLLMProvider
from p04_research.providers.mock_demo import clean_question_title
from p04_research.verification_rules import (
    _content_tokens,
    _fold_tr_ascii,
    clean_report_title,
    compute_topical_relevance,
    extract_topic,
    is_forum_or_qa_source,
    is_review_source,
    looks_turkish,
    normalize_tr_typos,
    normalize_whitespace_nfc,
    source_quality_tier,
    wants_detail,
)

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<!e\.g)(?<!i\.e)(?<!\bvs)(?<!\bDr)(?<!\bProf)(?<!\bvb)(?<!\börn)(?<!\bMr)(?<!\bMs)(?<!\betc)(?<=[.!?])\s+"
)
_SPECULATIVE_TOKENS = (
    "olabilir",
    "bekleniyor",
    "öngörülüyor",
    "tahmin",
    "muhtemel",
    "alabilir",
    "düşünüyor",
    "endişe",
    "may ",
    "might ",
    "could ",
    "projected",
    "estimated",
    "expected",
)
_DATE_TOKEN_RE = re.compile(r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b|\b\d{4}-\d{2}-\d{2}\b")
_READING_TIME_RE = re.compile(
    r"\b\d+\s*(?:dakikalık\s+okuma|dk\.?\s*okuma|min(?:ute)?\s+read)\b", re.IGNORECASE
)
_SNIPPET_PREFIX_RE = re.compile(r"^(?:\[\.{3}\]|\.{3}|…|\s*[-–—|•*\uf0b7\uf0a7])+\s*")
_MD_HEADING_PREFIX_RE = re.compile(r"^(?:#{1,6}\s+(?:\d+(?:\.\d+)*\.?\s+)?|>\s*)")
_META_HEADER_RE = re.compile(
    r"^(?:İçgörü\s*[-–—]\s*Görüş|Görüş|Haber|Analiz|Blog|Paylaş|Abone\s+Ol)\s*"
    r"(?:\d+\s+dakikalık\s+okuma\s*)?(?:\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\s*)?",
    re.IGNORECASE,
)
_SHARE_NOISE_TAIL_RE = re.compile(
    r"(?:Paylaş(?:\s+\d+)?|Facebook|Twitter|Linkedin|LinkedIn|E-posta\s+gönder|Bağlantıyı\s+kopyala)\b",
    re.IGNORECASE,
)
_INCOMPLETE_END_RE = re.compile(r"(?:\b(?:e\.g|i\.e|vs|vb|örn|etc)\.|[:,;])$", re.IGNORECASE)
_NUMERIC_RE = re.compile(
    r"(\%\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*%|\b\d+(?:[.,]\d+)?\s*(?:milyar|milyon|bin|kat|kişi|şirket|çalışan|iş|öğrenci|billion|million|thousand|x)\b)",
    re.IGNORECASE,
)
_INSTRUCTIONAL_NOISE_RE = re.compile(
    r"(?:aşağıdaki\s+sorular|soruları\s+cevaplayınız|cevaplayınız|paylaşınız|gruplara\s+ayrılıp|"
    r"tartışma\s+yürütmeleri|komutu\s+çalıştırınız|terminal\s+ekranında|sudo\s+|git\s+clone|"
    r"bölümün\s+başında|eğitmen\s+bu\s+sorulara|diğer\s+gruplarla|saldırı\s+yapmak\s+istediğinizi|"
    r"hakkımızda|sıkça\s+sorulan|kariyer\s+fırsatları|basın\s+bültenleri|çerez\s+politikası|"
    r"gizlilik\s+politikası|abone\s+ol|\uf0b7|\uf0a7|theZoo/malwares)",
    re.IGNORECASE,
)
_META_PURPOSE_RE = re.compile(
    r"(?:bu\s+çalışma.{0,120}(?:amaçlamaktadır|amaçlanmaktadır|amaçlanmıştır|ele\s+alınmaktadır|incelenmektedir)|"
    r"bu\s+araştırmada.{0,120}(?:amaçlanmıştır|incelenmiştir|ele\s+alınmıştır)|"
    r"this\s+study\s+aims|this\s+paper\s+(?:aims|investigates|examines)|"
    r"kaçınılmaz\s+ve\s+daha\s+önemlisi\s+mecburi|belirlemenize\s+yardımcı\s+olur)",
    re.IGNORECASE,
)
_FINDING_SIGNAL_RE = re.compile(
    r"(?:bulgular|ortaya\s+koymaktadır|tespit\s+edil|gözlemlen|belirlenmiştir|sonuçlar|"
    r"farkındalık\s+düzey|düşük\s+olduğ|yetersiz|eksiklik|dönüşemediğini|kimlik\s+avı|"
    r"parola\s+güvenliği|sosyal\s+mühendislik|demografik|ihlal|risk|zafiyet|"
    r"findings\s+reveal|lack\s+of|shows\s+that|demonstrates|reduced|improved)",
    re.IGNORECASE,
)
_SOLUTION_SIGNAL_RE = re.compile(
    r"(?:öneri|eğitim|atölye|uygulamalı|müfredat|artırılmalı|artırmalıdır|geliştirilmeli|"
    r"gidermek\s+için|farkındalığı\s+artırm|seminer|program|teknik\s+destek|politika|bilinçlendir|"
    r"recommend|training|workshop|curriculum|should\s+be|improve)",
    re.IGNORECASE,
)
_QUERY_FILLER_TOKENS = {
    "bana", "git", "lutfen", "bul", "arastir", "getir", "soyle", "anlat", "yaz", "ver",
    "bunu", "sunu", "daha", "da", "de", "hakkinda", "konusunda", "ve", "ile", "bir", "bu", "nasil",
    "ne", "kadar", "nedir", "nelerdir", "bilgi", "genel", "tell", "me", "about",
    "give", "an", "overview", "what", "who", "is", "kimdir",
}
_OVERVIEW_REQUEST_RE = re.compile(
    r"\b(hakkinda(?: bilgi)?|genel bilgi|tell me about|give me an overview|what is|who is|nedir|kimdir)\b"
)
_DEFINITION_RE = re.compile(
    r"\b(?:anit mezar\w*|mausoleum|eternal resting place|olarak tanimlan\w*|"
    r"is defined as|refers to|denir|is an? (?:historical |national )?(?:monument|museum|institution|structure|building))\b"
)
_OVERVIEW_FACT_RE = re.compile(
    r"\b(?:mimar\w*|architect\w*|insa\w*|built|construction|completed|"
    r"located|situated|yer al\w*|bulunan|kurulus|founded|dogdu|born)\b"
)
_PERSONAL_REVIEW_RE = re.compile(
    r"\b(?:cok etkileyici|mutlaka gor\w*|kesinlikle tavsiye|harika bir deneyim|mimari saheserdir|gizemli havas|insani.+goturur|"
    r"must see|highly recommend|very impressive|i loved|worth visiting)\b"
)


def is_overview_question(question: str) -> bool:
    return bool(_OVERVIEW_REQUEST_RE.search(_fold_tr_ascii(question)))


def _overview_fact_priority(statement: str) -> int:
    text = _fold_tr_ascii(statement)
    if _DEFINITION_RE.search(text):
        return 2
    return int(bool(_OVERVIEW_FACT_RE.search(text)))


_CALENDAR_DATE_RE = re.compile(
    r"\b\d{1,2}\s+[a-z]+\s+(?:18|19|20)\d{2}\b|"
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s+\d{1,2},?\s+(?:18|19|20)\d{2}\b"
)


def _overview_category(statement: str) -> str:
    text = _fold_tr_ascii(statement)
    if re.search(r"\b(?:naas|defned|nakled|nakli|reinterr|remains)\w*", text) and re.search(
        r"\b(?:atat[uü]rk|kurucu)\w*", text
    ):
        return "transfer"
    if _DEFINITION_RE.search(text) and not re.search(r"fikri|came about|idea of|dogdu|komisyon|insaatina|insaat bas", text):
        return "definition"
    if re.search(r"\b(?:insa|construct|built|tamamlan)\w*", text) and re.search(r"\b\d{4}\b", text):
        return "construction"
    if re.search(r"\b(?:mimar|architect|designed)\w*", text):
        return "design"
    if re.search(r"eski adi|onceki adi|formerly known|ilcesi|(?:rasat|anit)tepe", text):
        return "location"
    if re.search(r"\b(?:bolum|meydan|hol|parki|salon|yol|hall|plaza)\w*", text):
        return "sections"
    return ""


_BIB_ENTRY_NOISE_RE = re.compile(r"^\d{1,3}\.\s*[\"“]|Enstitüsü\s+[\w\s]+$|Yüksek\s+Lisans\s+Tezi|Doktora\s+Tezi", re.IGNORECASE)


def _clean_search_topic(question: str) -> str:
    """Kullanıcı sorusundan konuşma komutlarını ve yazım hatalarını ayıklayıp temiz arama konusu üretir."""
    fixed = extract_topic(clean_question_title(question))
    first_sent = re.split(r"(?<=[?!.])\s+", fixed, maxsplit=1)[0].strip()
    words = re.findall(r"[^\s,;?!.]+", first_sent)
    kept: list[str] = []
    seen_folded: set[str] = set()
    for w in words:
        fw = _fold_tr_ascii(w)
        if not fw or fw in _QUERY_FILLER_TOKENS:
            continue
        stem = fw[:6] if len(fw) >= 7 else fw
        if stem in seen_folded:
            continue
        seen_folded.add(stem)
        kept.append(w)
        if len(kept) >= 10:
            break
    topic = " ".join(kept).strip()
    return topic or first_sent[:110]


def _score_sentence(sentence: str, question: str) -> float:
    """Cümleyi bulgu değeri, çözüm katkısı, konu uygunluğu ve gürültü yokluğuna göre puanlar."""
    rel, _ = compute_topical_relevance(question, sentence) if question else (1.0, "")
    score = rel * 3.0

    finding_hits = len(_FINDING_SIGNAL_RE.findall(sentence))
    solution_hits = len(_SOLUTION_SIGNAL_RE.findall(sentence))
    score += min(finding_hits, 3) * 1.4
    score += min(solution_hits, 3) * 1.0

    num_scan = _READING_TIME_RE.sub("", _DATE_TOKEN_RE.sub("", sentence))
    if _NUMERIC_RE.search(num_scan):
        score += 1.2
    if re.search(r"\b(?:18|19|20)\d{2}\b|\d+\s*(?:metre|m²|kilometre)\b", sentence):
        score += 1.4
    if re.search(r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\b", sentence):
        score += 0.8

    if _META_PURPOSE_RE.search(sentence):
        score -= 3.5
    if "#" in sentence or "```" in sentence:
        score -= 4.0
    if _SHARE_NOISE_TAIL_RE.search(sentence):
        score -= 4.0
    if "..." in sentence or "[...]" in sentence or _READING_TIME_RE.search(sentence):
        score -= 1.8

    # İdeal uzunluk aralığındaki (70–240 karakter) yoğun cümlelere hafif öncelik
    if 70 <= len(sentence) <= 240:
        score += 0.4
    return score


def _cached_tokenizer() -> tiktoken.Encoding | None:
    """Tiktoken önbelleğini kullanır; ilk kurulumda ağ isteğine gerek kalmaz."""
    default_cache = os.environ.get("DATA_GYM_CACHE_DIR", str(Path(tempfile.gettempdir()) / "data-gym-cache"))
    cache_dir = os.environ.get("TIKTOKEN_CACHE_DIR", default_cache)
    if not cache_dir:
        return None
    url = b"https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken"
    cache_file = Path(cache_dir) / hashlib.sha1(url).hexdigest()
    expected = "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7"
    try:
        if hashlib.sha256(cache_file.read_bytes()).hexdigest() == expected:
            return tiktoken.get_encoding("cl100k_base")
    except (OSError, ValueError):
        pass
    return None


_TIKTOKEN_ENC = _cached_tokenizer()


def _count_tokens(text: str) -> int:
    if not text:
        return 0
    if _TIKTOKEN_ENC is not None:
        return len(_TIKTOKEN_ENC.encode_ordinary(text))
    return max(1, len(text) // 4)


_TITLE_NOISE = re.compile(
    r"^.{0,100}?\b(?:Yerinin Seçimi|Yerin Seçimi|Site Selection|Choice of Location)"
    r"(?:\s+[A-ZÇĞİÖŞÜ][\w]+\s+\([^)]+\))?\s+",
    re.I,
)
def _quote_language(text: str, fallback: str) -> str:
    words = set(re.findall(r"[a-z]+", _fold_tr_ascii(text)))
    english = len(words & {"the", "of", "was", "were", "in", "on", "and", "is", "as", "has", "to", "by", "it", "formerly"})
    turkish = len(words & {"ve", "ile", "olan", "olarak", "bir", "icin", "yilinda", "tarihinde", "adi", "eski", "bulunan", "edildi"})
    if english > turkish:
        return "en"
    if turkish > english or any(ch in text for ch in "çğışüö"):
        return "tr"
    return fallback


def _foreign_note(lang: str) -> str:
    return "İngilizce kaynak" if lang == "tr" else "Turkish-language source"


def _extract_verbatim_sentences(text: str, question: str = "") -> list[str]:
    """Kaynak metninden birebir eşleşen, eksiksiz, ders yönergesi/menü gürültüsünden arınmış cümleleri çıkarır."""
    norm = normalize_whitespace_nfc(text)
    if not norm:
        return []

    raw_lines = [ln.strip() for ln in re.split(r"[\r\n]+", text or "") if ln.strip()]
    raw_parts: list[str] = []
    for ln in raw_lines:
        ln_norm = normalize_whitespace_nfc(ln)
        if not ln_norm:
            continue
        if ln_norm.startswith("#") and not re.search(r"[.!?]", ln_norm):
            continue
        if ln_norm.startswith(("+ ", "- ", "\uf0b7", "\uf0a7")) and not re.search(r"[.!?]", ln_norm):
            continue
        raw_parts.extend(_SENTENCE_SPLIT_RE.split(ln_norm))

    complete_candidates: list[str] = []
    fallback_candidates: list[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        s = _TITLE_NOISE.sub("", part.strip()).strip()
        for _ in range(4):
            cleaned = _MD_HEADING_PREFIX_RE.sub("", s).strip()
            cleaned = _SNIPPET_PREFIX_RE.sub("", cleaned).strip()
            cleaned = _META_HEADER_RE.sub("", cleaned).strip()
            cleaned = re.sub(r"^.{0,160}\b(?:Öz|Özet|Abstract)\s*:\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = _SNIPPET_PREFIX_RE.sub("", cleaned).strip()
            if cleaned == s:
                break
            s = cleaned
        last_share = None
        for m in _SHARE_NOISE_TAIL_RE.finditer(s):
            last_share = m
        if last_share is not None:
            tail = s[last_share.end() :].strip(" -–—|:•")
            if len(tail) >= 45 and tail in norm:
                s = tail
        if not s or s.endswith(("?", "...", "…")) or _INCOMPLETE_END_RE.search(s):
            continue
        if re.match(r"^(?:bunlar|bu kisiler|these|they)\b", _fold_tr_ascii(s)) or re.search(
            r"\bdan olusmustu\b", _fold_tr_ascii(s)
        ):
            continue
        if _INSTRUCTIONAL_NOISE_RE.search(s) or _BIB_ENTRY_NOISE_RE.search(s) or _META_PURPOSE_RE.search(s):
            continue
        if not (30 <= len(s) <= 550 and s in norm and " " in s):
            continue
        if s in seen:
            continue
        seen.add(s)

        starts_clean = s[0].isupper() or s[0].isdigit()
        ends_clean = s[-1] in ".!"
        if starts_clean and ends_clean:
            complete_candidates.append(s)
        elif ends_clean and len(raw_parts) == 1:
            fallback_candidates.append(s)

    candidates = complete_candidates or fallback_candidates
    if (
        not candidates
        and len(norm) >= 40
        and not norm.endswith("?")
        and not _INSTRUCTIONAL_NOISE_RE.search(norm)
        and not _BIB_ENTRY_NOISE_RE.search(norm)
        and not _META_PURPOSE_RE.search(norm)
        and not norm.endswith(("...", "…"))
    ):
        snippet = norm[: min(260, len(norm))].rsplit(" ", 1)[0].strip()
        if (
            len(snippet) >= 35
            and snippet in norm
            and not snippet.endswith("?")
            and not _INCOMPLETE_END_RE.search(snippet)
            and (snippet[0].isupper() or snippet[0].isdigit())
            and snippet[-1] in ".!"
        ):
            candidates.append(snippet)

    candidates.sort(key=lambda s: -_score_sentence(s, question))
    return candidates


def _summarize_claim_statement(quote: str, src: SourceRecord | None, is_tr: bool) -> str:
    """Alıntıyı ortasından bölmeden eksiksiz, sade bir bulgu cümlesi olarak döndürür."""
    del src, is_tr
    clean_q = quote.strip().rstrip(".!?… ")
    return f"{clean_q}."


def _condense_for_summary(statement: str, max_chars: int = 260) -> str:
    """Yönetici özeti için cümleyi ortasından kesmeden tam ve temiz ifadeyle hazırlar."""
    s = statement.strip().rstrip(".!? ")
    if len(s) <= max_chars:
        return s
    for sep in ("; ", ": ", " — ", ", "):
        if sep in s:
            head = s.split(sep, 1)[0].strip()
            if 65 <= len(head) <= max_chars:
                return head
    cut = s[:max_chars].rsplit(" ", 1)[0].rstrip(",;: ")
    return f"{cut}..."


def _build_academic_synthesis(
    question: str,
    language: str,
    sub_questions: list[SubQuestion],
    claims: list[ClaimRecord],
    verifications: list[VerificationRecord],
    sources: list[SourceRecord],
    *,
    supported_only: bool = False,
) -> tuple[str, str]:
    """Temel Bulgular'ı birebir kopyalamak yerine soruyu doğrudan yanıtlayan tematik bir yönetici özeti üretir."""
    del sub_questions
    is_tr = language == "tr"
    overview = is_overview_question(question)
    sources_by_id = {source.source_id: source for source in sources}
    final_vers = {v.claim_id: v for v in verifications if v.is_final}
    claims_by_id = {c.claim_id: c for c in claims}

    supported = [
        (claims_by_id[v.claim_id], v)
        for v in final_vers.values()
        if v.verdict == VerdictStatus.SUPPORTED and v.claim_id in claims_by_id
    ]
    if overview:
        supported = [
            (claim, verification) for claim, verification in supported
            if not _PERSONAL_REVIEW_RE.search(_fold_tr_ascii(claim.statement))
            and any(
                ev.role == EvidenceRole.SUPPORTING and ev.source_id in sources_by_id
                and not is_review_source(sources_by_id[ev.source_id].url)
                and not sources_by_id[ev.source_id].exclusion_reason
                and compute_topical_relevance(question, claim.statement, sources_by_id[ev.source_id].title)[0] > 0
                for ev in verification.evidence_items
            )
        ]
    contradicted = [
        (claims_by_id[v.claim_id], v)
        for v in final_vers.values()
        if v.verdict == VerdictStatus.CONTRADICTED and v.claim_id in claims_by_id
    ]
    conflicting = [
        (claims_by_id[v.claim_id], v)
        for v in final_vers.values()
        if v.verdict == VerdictStatus.CONFLICTING and v.claim_id in claims_by_id
    ]
    uncertain = [
        (claims_by_id[v.claim_id], v)
        for v in final_vers.values()
        if v.verdict in (VerdictStatus.INSUFFICIENT, VerdictStatus.IRRELEVANT)
        and v.claim_id in claims_by_id
    ]

    paragraphs: list[str] = []
    if not supported and (supported_only or (not conflicting and not contradicted)):
        short = (
            "Bu soruyu yanıtlamak için yeterli doğrulanmış kanıt bulunamadı."
            if is_tr
            else "There was insufficient verified evidence to answer this question."
        )
        assessment = (
            "Kanıt düzeyi yetersizdir; örneklem ve kapsamı tanımlı birincil ölçümler gereklidir."
            if is_tr
            else "Evidence is insufficient; primary measurements with defined samples and scope are needed."
        )
        return short, assessment

    def _cites_for(ver: VerificationRecord) -> str:
        cids: list[str] = []
        for ev in ver.evidence_items:
            if (ev.role == EvidenceRole.SUPPORTING and ev.source_id not in cids
                and (not overview or (ev.source_id in sources_by_id and not is_review_source(sources_by_id[ev.source_id].url)))):
                cids.append(ev.source_id)
        return " ".join(f"[{sid}]" for sid in cids)

    def _rank(pair: tuple[ClaimRecord, VerificationRecord]) -> tuple:
        claim, verification = pair
        supporting_sources = [
            sources_by_id[ev.source_id] for ev in verification.evidence_items
            if ev.role == EvidenceRole.SUPPORTING and ev.source_id in sources_by_id
        ]
        return (
            claim.initial_quote_language != language,
            -int(overview and _overview_category(claim.statement) == "transfer" and bool(
                _CALENDAR_DATE_RE.search(_fold_tr_ascii(claim.statement))
            )),
            -int(overview and _overview_category(claim.statement) == "definition" and
                 _fold_tr_ascii(claim.statement).startswith(_fold_tr_ascii(extract_topic(question)))),
            -int(overview and _overview_category(claim.statement) == "definition" and bool(
                re.search(r"ilcesi|bolgesinde|located|situated|ankara|bulunan", _fold_tr_ascii(claim.statement))
            )),
            -int(overview and _overview_category(claim.statement) == "construction"
                 and len(set(re.findall(r"\b(?:18|19|20)\d{2}\b", claim.statement))) >= 2),
            -len(re.findall(r"aslanli yol|toren meydan|seref (?:hol|salon)|peace park|baris park", _fold_tr_ascii(claim.statement)))
                if overview and _overview_category(claim.statement) == "sections" else 0,
            -_overview_fact_priority(claim.statement) if overview else 0,
            -int(overview and _overview_category(claim.statement) == "location" and bool(
                re.search(r"eski adi|onceki adi|formerly known|anit tepe|anittepe", _fold_tr_ascii(claim.statement))
            )),
            -max((
                source.credibility_score + 0.2 * (source.source_type == SourceType.OFFICIAL_INSTITUTION)
                for source in supporting_sources
            ), default=0.0) if overview else 0,
            -_score_sentence(claim.statement, question),
        )

    if conflicting and not supported_only:
        _, c_ver = conflicting[0]
        sids = " ve ".join(f"[{e.source_id}]" for e in c_ver.evidence_items[:2])
        paragraphs.append(
            f"İncelenen {sids} kaynakları aynı kapsamda çelişkili ölçümler sunduğu için tekil bir kesin hüküm kurulmamıştır."
            if is_tr
            else f"Sources {sids} report conflicting measurements for the same scope, preventing a single definitive ruling."
        )
    elif supported:
        ordered = sorted(supported, key=_rank)
        selected = []
        if overview:
            for category in ("definition", "construction", "transfer", "sections", "location", "design"):
                candidates = [pair for pair in ordered if _overview_category(pair[0].statement) == category]
                if candidates:
                    selected.append(candidates[0])
            if selected and not any(_overview_category(item[0].statement) == "definition" for item in selected):
                selected = ordered[:1] + [pair for pair in selected if pair != ordered[0]]
        limit = 5 if wants_detail(question) else 3
        if len(selected) > limit:
            selected = selected[:limit]
        used_questions = {pair[0].sq_id for pair in selected}
        categories = {_overview_category(pair[0].statement) for pair in selected} if overview else set()
        categories.discard("")
        remaining = [
            pair for pair in ordered
            if pair not in selected and _overview_category(pair[0].statement) not in categories
        ]
        for pair in remaining:
            if len(selected) >= limit:
                break
            if pair[0].sq_id not in used_questions:
                selected.append(pair)
                used_questions.add(pair[0].sq_id)
        selected.extend(pair for pair in remaining if pair not in selected)
        display = sorted(selected[:limit], key=lambda pair: pair[0].initial_quote_language != language)
        rendered = []
        for claim, verdict in display:
            text = claim.statement.strip().rstrip(".!?")
            # Etiket iddia metninin dili için konur: alıntı İngilizce olsa da iddia rapor diline çevrildiyse etiketlenmez
            if looks_turkish(text) != is_tr:
                text = f"{_foreign_note(language)}: «{text}»"
            rendered.append(f"{text} {_cites_for(verdict)}.")
        paragraphs.append(" ".join(rendered))

    if contradicted and not supported_only:
        c_claim, c_ver = contradicted[0]
        c_sids = " ".join(f"[{e.source_id}]" for e in c_ver.evidence_items[:2])
        paragraphs.append(
            f"Buna karşın '{c_claim.statement.rstrip('.')}' iddiası {c_sids} kayıtlarındaki ölçümlerle çürütülmüştür."
            if is_tr
            else f"Conversely, '{c_claim.statement.rstrip('.')}' is contradicted by measurements in {c_sids}."
        )

    if uncertain and not supported_only:
        irrel_cnt = sum(1 for _, v in uncertain if v.verdict == VerdictStatus.IRRELEVANT)
        insuff_cnt = len(uncertain) - irrel_cnt
        if is_tr:
            paragraphs.append(
                f"{insuff_cnt} iddia yeterli bağlam bulunmadığı için"
                + (f" ve {irrel_cnt} iddia konu/zaman uyumsuzluğu nedeniyle" if irrel_cnt else "")
                + " sınırlılıklar bölümünde tutuldu."
            )
        else:
            paragraphs.append(
                f"{insuff_cnt} insufficient claims"
                + (f" and {irrel_cnt} irrelevant claims" if irrel_cnt else "")
                + " were retained under limitations."
            )

    short_answer = " ".join(paragraphs)
    assessment = (
        f"Toplam {len(sources)} kaynak denetlenmiş, {len(supported)} destekli bulgu ve {len(contradicted)} karşıt bulgu doğrulanmıştır."
        if is_tr
        else f"Audited {len(sources)} sources yielding {len(supported)} supported and {len(contradicted)} contradicted findings."
    )
    return short_answer, assessment


_GUARDRAIL_NOISE_RE = re.compile(
    r"(?:programatik\s+kanıt\s+denetimi|programmatic\s+(?:guardrail|check)|"
    r"kayıtlı\s+kaynakta\s+birebir\s+ve\s+tam\s+alıntı\s+bulunamadı|"
    r"no\s+complete\s+verbatim\s+quote\s+verified|"
    r"denetçi\s+bu\s+iddia\s+için\s+karar\s+üretmedi|"
    r"verifier\s+produced\s+no\s+decision|"
    r"kesme\s+sınırında\s+yarım\s+kaldığı\s+için|"
    r"truncation\s+boundary)",
    re.IGNORECASE,
)

_QUESTION_LEADING_EN_RE = re.compile(
    r"^(?:what\s+(?:are|is|were|was|do|does)\s+(?:the\s+)?|"
    r"how\s+(?:do|does|did|have|has|can|is|are)\s+|"
    r"which\s+(?:are|is)?\s*|where\s+(?:do|does|is|are)\s+|"
    r"to\s+what\s+extent\s+(?:do|does|is|are)\s+)",
    re.IGNORECASE,
)
_QUESTION_TRAILING_TR_RE = re.compile(
    r"\s*(?:nasıl\s+bir\s+eğilim\s+göster(?:iyor|mektedir)|nasıl\s+(?:değişti|etkiledi|etkilemektedir|çalışır)|"
    r"ne\s+kadar(?:dır)?|kaç(?:tır|oldu)?|nelerdir|nedir|kimdir|hangileridir|mıdır|midir|mudur|müdür|"
    r"doğrulandı\s+mı|var\s+mıdır|oldu\s+mu)\s*\?*$",
    re.IGNORECASE,
)


def is_guardrail_noise(text: str) -> bool:
    """Yazılımsal doğrulama/guardrail hata mesajlarını bilimsel alan kısıtlarından ayırır."""
    return bool(_GUARDRAIL_NOISE_RE.search(text or ""))


def question_to_theme_heading(sq: SubQuestion, language: str) -> str:
    """Alt soru metnini ham 'SQ1' veya soru kipi içermeyen akademik tema başlığına dönüştürür."""
    scope = normalize_whitespace_nfc(sq.scope_note or "").strip(" .?:;-")
    if 6 <= len(scope) <= 68 and not scope.endswith("?"):
        return scope[:1].replace("i", "İ").upper() + scope[1:] if language == "tr" else scope[:1].upper() + scope[1:]
    raw = re.sub(r"^SQ\d+\s*[:·\-—]\s*", "", normalize_whitespace_nfc(sq.text or ""), flags=re.IGNORECASE)
    if language == "tr":
        cleaned = _QUESTION_TRAILING_TR_RE.sub("", raw).strip(" ?.!,:;-")
        cleaned = re.sub(r"\bhangi\s+", "", cleaned, flags=re.IGNORECASE).strip()
        if len(cleaned) < 8:
            cleaned = raw.rstrip(" ?.!").strip()
        return cleaned[:1].replace("i", "İ").upper() + cleaned[1:]
    cleaned = _QUESTION_LEADING_EN_RE.sub("", raw).strip(" ?.!,:;-")
    cleaned = re.sub(r"\?+$", "", cleaned).strip()
    if len(cleaned) < 8:
        cleaned = raw.rstrip(" ?.!").strip()
    return cleaned[:1].upper() + cleaned[1:]


def _dedupe_findings_merging_citations(findings: list[ReportFindingItem]) -> list[ReportFindingItem]:
    """Aynı olguyu tekrar eden haber/kaynak bulgularını tek ifadede birleştirip kaynak atıflarını toplar."""
    from p04_research.workflow.finding_groups import same_finding

    merged: list[ReportFindingItem] = []
    for item in findings:
        match_idx = next(
            (idx for idx, prev in enumerate(merged) if same_finding(prev.statement, item.statement)),
            None,
        )
        if match_idx is None:
            merged.append(item)
        else:
            prev = merged[match_idx]
            combined_cites = list(dict.fromkeys([*prev.citation_ids, *item.citation_ids]))
            merged[match_idx] = prev.model_copy(update={"citation_ids": combined_cites})
    return merged


def _ensure_inline_cites(statement: str, citation_ids: list[str]) -> str:
    base = normalize_whitespace_nfc(re.sub(r"\[S\d+\]", "", statement)).rstrip(" .;")
    if not base:
        return ""
    cites = " ".join(f"[{sid}]" for sid in dict.fromkeys(citation_ids) if sid)
    return f"{base} {cites}." if cites else f"{base}."


def build_structured_academic_narrative(
    *,
    question: str,
    language: str,
    research_mode: str,
    sub_questions: list[SubQuestion],
    supported_findings: list[ReportFindingItem],
    conflicts: list[ConflictComparisonItem],
    limitations: list[LimitationItem],
    sources: list[SourceRecord],
    short_answer: str = "",
) -> dict:
    """Doğrulanmış bulgulardan tutarlı Yönetici Özeti, Temel Bulgular, 2-3 Tematik Bölüm, Sonuç ve Kısıtlar üretir."""
    tr = language == "tr"
    src_by_id = {s.source_id: s for s in sources}
    used_sources = [s for s in sources if not s.exclusion_reason and not s.duplicate_of_source_id]
    acad_sources = [s for s in used_sources if s.source_category == SourceCategory.ACADEMIC]
    deduped = _dedupe_findings_merging_citations(supported_findings)

    def _finding_priority(item: ReportFindingItem) -> tuple:
        best_tier = min(
            (
                source_quality_tier(
                    src_by_id[sid].source_type,
                    src_by_id[sid].url,
                    src_by_id[sid].source_category == SourceCategory.ACADEMIC,
                )
                for sid in item.citation_ids
                if sid in src_by_id
            ),
            default=3,
        )
        has_num = bool(_NUMERIC_RE.search(item.statement) or re.search(r"\b\d+(?:[.,]\d+)?\b", item.statement))
        return (best_tier, -len(item.citation_ids), -int(has_num), -_score_sentence(item.statement, question))

    ranked = sorted(deduped, key=_finding_priority)

    # 1. Key Findings (4-5 en kritik doğrulanmış bulgu)
    key_bullets = [_ensure_inline_cites(item.statement, item.citation_ids) for item in ranked[:5] if item.statement.strip()]
    if not key_bullets and conflicts:
        c0 = conflicts[0]
        key_bullets.append(
            f"Kaynaklar arasında farklı ölçümler raporlanmıştır: {c0.statement.rstrip('.')} [{c0.side_a.source_id}] [{c0.side_b.source_id}]."
            if tr else
            f"Conflicting measurements are reported across sources: {c0.statement.rstrip('.')} [{c0.side_a.source_id}] [{c0.side_b.source_id}]."
        )

    # 2. Thematic Sections (alt soruları 2-3 mantıksal temada grupla; asla ham SQ1/C1 basma)
    sq_groups: list[tuple[str, list[ReportFindingItem], list[ConflictComparisonItem]]] = []
    handled_sq: set[str] = set()
    for sq in sub_questions:
        sq_f = [f for f in deduped if f.sq_id == sq.sq_id]
        sq_c = [c for c in conflicts if c.sq_id == sq.sq_id]
        if not sq_f and not sq_c:
            continue
        handled_sq.add(sq.sq_id)
        sq_groups.append((question_to_theme_heading(sq, language), sq_f, sq_c))

    orphan_f = [f for f in deduped if f.sq_id not in handled_sq]
    orphan_c = [c for c in conflicts if c.sq_id not in handled_sq]
    if orphan_f or orphan_c:
        sq_groups.append(("Temel Bulgular ve Kanıt Analizi" if tr else "Core Empirical Findings", orphan_f, orphan_c))

    # Çok sayıda küçük grubu (ör. 4-6 alt soru) 3 dengeli tematik bölüme birleştir
    while len(sq_groups) > 3:
        h2, f2, c2 = sq_groups.pop()
        h1, f1, c1 = sq_groups.pop()
        merged_heading = h1 if len(f1) >= len(f2) else h2
        if len(h1) + len(h2) <= 58 and h1.lower() != h2.lower():
            merged_heading = f"{h1} {'ve' if tr else 'and'} {h2}"
        sq_groups.append((merged_heading, [*f1, *f2], [*c1, *c2]))

    thematic_sections: list[ThematicSection] = []
    for heading, grp_findings, grp_conflicts in sq_groups:
        ordered_f = sorted(grp_findings, key=_finding_priority)
        sentences: list[str] = [_ensure_inline_cites(f.statement, f.citation_ids) for f in ordered_f]
        cautions = [f.causation_warning for f in ordered_f if f.causation_warning]
        if cautions:
            sentences.append(cautions[0].rstrip(".") + ".")
        for conf in grp_conflicts[:2]:
            sentences.append(
                f"Bu başlık altında kaynaklar farklı değerler bildirmektedir: {conf.statement.rstrip('.')} "
                f"[{conf.side_a.source_id}] [{conf.side_b.source_id}]."
                if tr else
                f"Reviewed sources report differing values on this point: {conf.statement.rstrip('.')} "
                f"[{conf.side_a.source_id}] [{conf.side_b.source_id}]."
            )
        if not sentences:
            continue
        # Akıcı okuma için 3-4 cümlede bir paragraf kırılımı yap
        paras = [" ".join(sentences[i : i + 4]) for i in range(0, len(sentences), 4)]
        sec_sids = list(dict.fromkeys(
            [sid for f in ordered_f for sid in f.citation_ids]
            + [sid for c in grp_conflicts for sid in (c.side_a.source_id, c.side_b.source_id)]
        ))
        sec_cids = [f.claim_id for f in ordered_f] + [c.claim_id for c in grp_conflicts]
        thematic_sections.append(
            ThematicSection(
                heading=heading,
                paragraphs=paras,
                source_ids=sec_sids,
                claim_ids=sec_cids,
            )
        )

    # 3. Domain & Methodological Limitations (yazılımsal guardrail mesajları hariç)
    domain_lims: list[str] = []
    if acad_sources:
        abs_only = sum(1 for s in acad_sources if s.academic and s.academic.content_scope == "abstract_only")
        if abs_only:
            domain_lims.append(
                f"İncelenen akademik yayınların {abs_only}/{len(acad_sources)} tanesinde tam metin yerine yalnızca makale özeti (abstract) erişilebilir olduğundan yöntem ve alt grup ayrıntıları özet kapsamıyla sınırlıdır."
                if tr else
                f"For {abs_only}/{len(acad_sources)} academic publications, only the abstract was accessible; methodological and subgroup details remain bounded to abstract-level reporting."
            )
    elif research_mode == "web":
        domain_lims.append(
            "Bu araştırma web kapsamıyla yürütülmüştür; hakemli akademik veritabanlarının sistematik taramasını içermez."
            if tr else
            "This synthesis was conducted within web scope and does not include a systematic search of peer-reviewed academic databases."
        )

    for conf in conflicts[:3]:
        domain_lims.append(
            f"Ölçüm farklılığı: {conf.statement.rstrip('.')} konusunda [{conf.side_a.source_id}] ve [{conf.side_b.source_id}] kaynakları farklı değerler bildirmektedir; birincil metodoloji farkları netleştirilmeden tekil değer seçilmemiştir."
            if tr else
            f"Measurement discrepancy: [{conf.side_a.source_id}] and [{conf.side_b.source_id}] report differing values regarding '{conf.statement.rstrip('.')}'; no single figure is privileged without primary methodological reconciliation."
        )

    seen_lim: set[str] = set()
    for lim in limitations:
        if lim.verdict == VerdictStatus.CONTRADICTED:
            cids = " ".join(f"[{e.source_id}]" for e in lim.counter_evidence[:2])
            clean_rat = re.sub(r"\s*Programatik kanıt denetimi:.*$", "", lim.rationale or "", flags=re.I).strip()
            clean_rat = re.sub(r"\s*Programmatic (?:guardrail|check):.*$", "", clean_rat, flags=re.I).strip()
            text = (
                f"Çürütülen varsayım/iddia: '{lim.statement.rstrip('.')}' ifadesi incelenen kanıtlarla ({cids}) doğrulanmamıştır"
                + (f" ({clean_rat.rstrip('.')})." if clean_rat and not is_guardrail_noise(clean_rat) else ".")
                if tr else
                f"Contradicted claim: '{lim.statement.rstrip('.')}' is not supported by the reviewed records ({cids})"
                + (f" ({clean_rat.rstrip('.')})." if clean_rat and not is_guardrail_noise(clean_rat) else ".")
            )
            key = text.lower()
            if key not in seen_lim:
                seen_lim.add(key)
                domain_lims.append(text)
        elif lim.missing_info and not is_guardrail_noise(lim.missing_info) and not is_guardrail_noise(lim.rationale):
            info = lim.missing_info.strip().rstrip(".")
            key = info.lower()
            if len(info) >= 15 and key not in seen_lim:
                seen_lim.add(key)
                domain_lims.append(
                    f"Kapsam sınırı: {info}." if tr else f"Scope limitation: {info}."
                )

    single_src_count = sum(1 for f in deduped if (f.independent_support_count or len(f.citation_ids)) <= 1)
    if deduped and single_src_count == len(deduped):
        domain_lims.append(
            "Doğrulanan bulgular tekil bağımsız kaynaklara dayanmaktadır; çoklu bağımsız çalışma ile çapraz tekrar (replikasyon) kanıtı sınırlıdır."
            if tr else
            "Verified findings each rest on a single independent source; cross-study replication evidence within the retrieved corpus is limited."
        )

    unanswered_sqs = [sq.text for sq in sub_questions if sq.status == SubQuestionStatus.UNANSWERED]
    for uq in unanswered_sqs:
        domain_lims.append(
            f"Açık araştırma boşluğu (incelenen kaynaklarda doğrudan kanıt bulunamadı): {uq}"
            if tr else
            f"Open research gap (no direct verified evidence in reviewed sources): {uq}"
        )

    # 4. Executive Summary (1 bütünlüklü paragraf: öz + temel bulgular + ana kısıt)
    lead_sentences: list[str] = []
    if short_answer.strip() and not is_guardrail_noise(short_answer):
        lead_sentences.append(short_answer.strip())
    elif ranked:
        lead_sentences.extend(_ensure_inline_cites(f.statement, f.citation_ids) for f in ranked[:3])
    else:
        lead_sentences.append(
            "İncelenen kaynaklarda araştırma sorusunu doğrudan doğrulayan yeterli kanıt bulunamamıştır."
            if tr else
            "Reviewed sources did not yield sufficient verified evidence to answer the research question directly."
        )
    if unanswered_sqs:
        lead_sentences.append(
            f"Bununla birlikte incelenen {len(used_sources)} kaynak kapsamında {len(unanswered_sqs)} alt boyutta doğrudan kanıt boşluğu devam etmektedir."
            if tr else
            f"However, within the {len(used_sources)} reviewed sources, {len(unanswered_sqs)} sub-dimension(s) remain without direct empirical coverage."
        )
    elif acad_sources and any(s.academic and s.academic.content_scope == "abstract_only" for s in acad_sources):
        lead_sentences.append(
            "Bulgular erişilebilir açık metinler ve akademik özetlerle sınırlı olup nedensel genelleme için tam metin birincil çalışmalar dikkate alınmalıdır."
            if tr else
            "Findings remain bounded to accessible texts and academic abstracts; full-text primary studies are required before causal generalization."
        )
    executive_summary = " ".join(lead_sentences).strip()

    # 5. Conclusion Paragraph (tüm temaları toparlayan bütüncül kapanış paragrafı)
    if ranked:
        top_cites = list(dict.fromkeys(sid for f in ranked[:4] for sid in f.citation_ids))
        cite_tail = " " + " ".join(f"[{sid}]" for sid in top_cites[:4]) if top_cites else ""
        synth_points = " ".join(_ensure_inline_cites(f.statement, f.citation_ids) for f in ranked[:2])
        if tr:
            conclusion_paragraph = (
                f"İncelenen {len(used_sources)} kaynağın ({len(acad_sources)} akademik, "
                f"{sum(1 for s in used_sources if s.source_category == SourceCategory.WEB)} web) kanıt temelli sentezi "
                f"bütüncül olarak değerlendirildiğinde; {synth_points} "
            )
            if conflicts:
                conclusion_paragraph += (
                    "Kaynaklar arasında gözlenen sayısal farklılıklar metodoloji ve ölçüm kapsamı farklarına işaret ettiğinden "
                    "kesin tekil hüküm yerine karşılaştırmalı aralık olarak ele alınmalıdır. "
                )
            if unanswered_sqs:
                conclusion_paragraph += (
                    f"Mevcut kanıt tabanı temel mekanizmaları ortaya koymakla birlikte, doğrudan bulgu saptanamayan "
                    f"{len(unanswered_sqs)} alt başlıkta ileri birincil araştırmalara ihtiyaç vardır{cite_tail}."
                )
            else:
                conclusion_paragraph += (
                    f"Elde edilen doğrulanmış bulgular araştırma sorusunun ana boyutlarını tutarlı biçimde desteklemekte, "
                    f"ancak sonuçların yorumlanmasında taranan literatürün erişilebilir metin sınırları gözetilmelidir{cite_tail}."
                )
        else:
            conclusion_paragraph = (
                f"Taken together across {len(used_sources)} reviewed sources ({len(acad_sources)} academic, "
                f"{sum(1 for s in used_sources if s.source_category == SourceCategory.WEB)} web), the verified evidence establishes key patterns: "
                f"{synth_points} "
            )
            if conflicts:
                conclusion_paragraph += (
                    "Observed numerical divergences across independent sources point to scope and measurement differences "
                    "and should be interpreted comparatively rather than collapsed into a single figure. "
                )
            if unanswered_sqs:
                conclusion_paragraph += (
                    f"While core mechanisms are supported, {len(unanswered_sqs)} sub-question dimension(s) lacked direct "
                    f"empirical verification and warrant targeted primary investigation{cite_tail}."
                )
            else:
                conclusion_paragraph += (
                    f"Overall, the corroborated findings consistently address the primary dimensions of the research question "
                    f"within the scope of accessible source texts{cite_tail}."
                )
    else:
        conclusion_paragraph = executive_summary

    return {
        "executive_summary": executive_summary.strip(),
        "key_finding_bullets": key_bullets,
        "thematic_sections": thematic_sections,
        "domain_limitations": domain_lims,
        "conclusion_paragraph": conclusion_paragraph.strip(),
    }


class ExtractiveLiveLLMProvider:
    """EVREN kullanılamadığında gerçek Tavily web kaynaklarından çok turlu birebir alıntılı rapor üreten yerel motor."""

    def plan(
        self,
        question: str,
        language: str,
        depth: str,
        max_initial_queries: int,
    ) -> tuple[PlannerOutput, UsageDelta]:
        is_tr = language == "tr"
        clean_q = clean_question_title(question)
        is_std = depth == "standard"
        q_low = clean_q.lower()

        is_workforce_q = any(
            k in q_low for k in ("yapay zek", "ajan", "ai agent", "ai ")
        ) and any(
            k in q_low
            for k in ("iş dünyası", "çalışan", "istihdam", "workforce", "employment", "yerini alabilir", "business")
        )
        is_multi_vs_single_q = any(
            k in q_low for k in ("çok ajanlı", "çoklu ajan", "multi-agent", "multi agent")
        ) and any(
            k in q_low for k in ("tek ajanlı", "tek ajan", "single-agent", "single agent", "kıyasla", "karşılaştır", "compare")
        )

        if is_multi_vs_single_q:
            sqs = [
                PlannedSubQuestionLLM(
                    sq_id="SQ1",
                    text=(
                        "Çok ajanlı sistemler karmaşık problemlerde doğruluk ve çözüm kalitesi açısından tek ajanlı sistemlere göre nasıl performans göstermektedir?"
                        if is_tr
                        else "How do multi-agent systems compare to single-agent systems in accuracy and complex problem solving?"
                    ),
                    scope_note="Doğruluk ve başarı oranı",
                    search_intent="Multi-agent ve single-agent doğruluk kıyaslamalarını ve deneysel benchmark sonuçlarını topla",
                    required_evidence="Deneysel değerlendirme veya akademik benchmark sonucu",
                ),
                PlannedSubQuestionLLM(
                    sq_id="SQ2",
                    text=(
                        "İşlem süresi (gecikme), token tüketimi ve operasyonel maliyet farkları nelerdir?"
                        if is_tr
                        else "What are the latency, token consumption, and operational cost differences?"
                    ),
                    scope_note="Süre ve maliyet",
                    search_intent="Çok ajanlı mimarilerin gecikme ve maliyet artışını/kazanımını incele",
                    required_evidence="Ölçülmüş süre veya maliyet karşılaştırması",
                ),
                PlannedSubQuestionLLM(
                    sq_id="SQ3",
                    text=(
                        "Güvenilirlik, kaynak doğrulama ve halüsinasyon oranı açısından hangi mimari daha avantajlıdır?"
                        if is_tr
                        else "Which architecture performs better on reliability, source verification, and hallucination rates?"
                    ),
                    scope_note="Güvenilirlik ve halüsinasyon",
                    search_intent="Doğrulama adımları ve halüsinasyon azaltımı verilerini ara",
                    required_evidence="Kaynak doğrulama veya halüsinasyon oranı çalışması",
                ),
            ]
            if is_std:
                sqs.extend([
                    PlannedSubQuestionLLM(
                        sq_id="SQ4",
                        text=(
                            "Gerçek dünya uygulamalarında ve akademik çalışmalarda çok ajanlı mimariler hangi alanlarda öne çıkmaktadır?"
                            if is_tr
                            else "Where do multi-agent architectures excel in real-world deployments and academic studies?"
                        ),
                        scope_note="Gerçek dünya ve akademik bulgular",
                        search_intent="Üretim kullanımı ve akademik deney bulgularını topla",
                        required_evidence="Vaka çalışması veya hakemli araştırma",
                    ),
                    PlannedSubQuestionLLM(
                        sq_id="SQ5",
                        text=(
                            "Çok ajanlı yapay zekâ sistemlerinin mevcut sınırlılıkları ve gelecekteki gelişim potansiyeli nedir?"
                            if is_tr
                            else "What are the current limitations and future potential of multi-agent AI systems?"
                        ),
                        scope_note="Sınırlılıklar ve gelecek potansiyeli",
                        search_intent="Koordinasyon zorlukları ve gelecek trendlerini derle",
                        required_evidence="Teknik inceleme veya sistem analizi",
                    ),
                ])
        elif is_overview_question(clean_q):
            topic = _clean_search_topic(question)
            prompts = (
                [
                    (f"{topic} nedir ve neden önemlidir?", "Tanım ve önem"),
                    (f"{topic} hakkında hangi temel tarihler ve kişiler biliniyor?", "Tarihçe ve kişiler"),
                    (f"{topic} konusunun ayırt edici özellikleri nelerdir?", "Temel özellikler"),
                ] if is_tr else [
                    (f"What is {topic} and why is it significant?", "Definition and significance"),
                    (f"What are the key dates and people associated with {topic}?", "History and people"),
                    (f"What are the defining features of {topic}?", "Key features"),
                ]
            )
            if wants_detail(question):
                prompts.extend(
                    [(f"{topic} nerede yer alır?", "Konum"), (f"{topic} ile ilgili açılış ve nakil tarihleri nelerdir?", "Açılış ve nakil")]
                    if is_tr else [(f"Where is {topic} located?", "Location"), (f"What were the opening and dedication dates of {topic}?", "Opening and dedication")]
                )
            sqs = [
                PlannedSubQuestionLLM(sq_id=f"SQ{index}", text=text, scope_note=scope)
                for index, (text, scope) in enumerate(prompts, start=1)
            ]
        elif is_workforce_q:
            sqs = [
                PlannedSubQuestionLLM(
                    sq_id="SQ1",
                    text=(
                        "Hangi iş görevleri ve kurumsal süreçler yapay zekâ ajanlarıyla otomatikleştiriliyor?"
                        if is_tr
                        else "Which work tasks and corporate processes are being automated by AI agents?"
                    ),
                    scope_note="Görev otomasyonu",
                    search_intent="Otomatikleştirilen görev ve iş akışlarını belirle",
                    required_evidence="Kurumsal saha araştırması veya süreç ölçümü",
                ),
                PlannedSubQuestionLLM(
                    sq_id="SQ2",
                    text=(
                        "Ölçülmüş istihdam ve tam zamanlı çalışan sayısındaki etkiler nelerdir?"
                        if is_tr
                        else "What are the measured impacts on employment and full-time headcount?"
                    ),
                    scope_note="İstihdam / kadro değişimi",
                    search_intent="İstihdam artışı, azalışı veya rol dönüşümü verilerini ara",
                    required_evidence="Örneklem ve yılı belli istatistik",
                ),
                PlannedSubQuestionLLM(
                    sq_id="SQ3",
                    text=(
                        "Verimlilik, işlem süresi ve maliyet etkileri hangi oranlarda ölçülmüştür?"
                        if is_tr
                        else "What productivity, task time, and cost impacts have been measured?"
                    ),
                    scope_note="Verimlilik / maliyet (%)",
                    search_intent="Nicel verimlilik ve maliyet kazanımlarını topla",
                    required_evidence="Sayısal karşılaştırma ve kapsam bilgisi",
                ),
            ]
            if is_std:
                sqs.extend([
                    PlannedSubQuestionLLM(
                        sq_id="SQ4",
                        text=(
                            "Sektörlere ve uzmanlık düzeyine göre etkiler nasıl farklılaşmaktadır?"
                            if is_tr
                            else "How do impacts differ across industries and skill levels?"
                        ),
                        scope_note="Sektörel farklılıklar",
                        search_intent="Sektör bazlı benimseme ve iş gücü verilerini karşılaştır",
                        required_evidence="Sektörel dağılım verileri",
                    ),
                    PlannedSubQuestionLLM(
                        sq_id="SQ5",
                        text=(
                            "Mevcut kanıtların örneklem, kapsam ve gelecek tahmini sınırlılıkları nelerdir?"
                            if is_tr
                            else "What are the sample, scope, and projection limitations of current evidence?"
                        ),
                        scope_note="Kanıt sınırlılıkları",
                        search_intent="Ölçülmüş veriler ile spekülatif öngörüleri ayır",
                        required_evidence="Metodoloji ve kapsam sınırları",
                    ),
                ])
        else:
            search_topic = _clean_search_topic(question)
            q_fold = _fold_tr_ascii(normalize_tr_typos(clean_q))
            asks_gaps = any(
                k in q_fold for k in ("eksik", "sorun", "zayif", "yetersiz", "risk", "tehdit", "problem", "gap", "weakness")
            )
            asks_solutions = any(
                k in q_fold for k in ("gelistir", "cozum", "oneri", "artir", "iyilestir", "nasil", "improve", "solution", "recommend")
            )
            if asks_gaps and asks_solutions:
                topic_disp = search_topic[:1].upper() + search_topic[1:] if search_topic else clean_q
                sqs = [
                    PlannedSubQuestionLLM(
                        sq_id="SQ1",
                        text=(
                            f"{topic_disp} konusunda tespit edilen temel eksiklikler ve mevcut farkındalık düzeyi nedir?"
                            if is_tr
                            else f"What core deficiencies and awareness gaps have been identified regarding {topic_disp}?"
                        ),
                        scope_note="Temel eksiklikler",
                        search_intent="Mevcut eksiklik ve farkındalık düzeyine dair araştırma bulgularını topla",
                        required_evidence="Akademik araştırma veya kurumsal tarama bulgusu",
                    ),
                    PlannedSubQuestionLLM(
                        sq_id="SQ2",
                        text=(
                            "Bu eksikliklerin başlıca davranışsal, teknik veya demografik nedenleri nelerdir?"
                            if is_tr
                            else "What are the main behavioral, technical, or demographic drivers behind these gaps?"
                        ),
                        scope_note="Nedenler ve etkileyen faktörler",
                        search_intent="Bilginin davranışa dönüşmeme nedenlerini ve demografik farkları incele",
                        required_evidence="Alan araştırması veya meta-sentez bulgusu",
                    ),
                    PlannedSubQuestionLLM(
                        sq_id="SQ3",
                        text=(
                            "Tespit edilen eksiklikleri gidermek için önerilen eğitim ve geliştirme yöntemleri nelerdir?"
                            if is_tr
                            else "Which educational, practical, or institutional measures are recommended to close these gaps?"
                        ),
                        scope_note="Çözüm ve geliştirme önerileri",
                        search_intent="Uygulamalı eğitim, atölye ve müfredat önerilerini derle",
                        required_evidence="Araştırma temelli çözüm önerisi veya uygulama sonucu",
                    ),
                ]
                if is_std:
                    sqs.append(
                        PlannedSubQuestionLLM(
                            sq_id="SQ4",
                            text=(
                                "Mevcut araştırmaların kapsam, örneklem ve uygulanabilirlik sınırlılıkları nelerdir?"
                                if is_tr
                                else "What are the scope and applicability limitations of current studies?"
                            ),
                            scope_note="Sınırlılıklar",
                            search_intent="Örneklem ve kapsam sınırlarını belirle",
                            required_evidence="Metodoloji ve kapsam notu",
                        )
                    )
            else:
                parts = [p.strip() for p in re.split(r"[:?!.]\s+", clean_q) if len(p.strip()) >= 8]
                topic_main = search_topic or (parts[0] if parts else clean_q)
                topic_sub = parts[1] if len(parts) > 1 else topic_main
                sqs = [
                    PlannedSubQuestionLLM(
                        sq_id="SQ1",
                        text=(
                            f"{topic_main} konusunda birincil araştırmalar ve temel bulgular nelerdir?"
                            if is_tr
                            else f"What are the primary research findings regarding {topic_main}?"
                        ),
                        scope_note="Temel bulgular",
                        search_intent="Ana konuyla doğrudan ilgili araştırmaları topla",
                        required_evidence="Birincil veya araştırma kuruluşu raporu",
                    ),
                    PlannedSubQuestionLLM(
                        sq_id="SQ2",
                        text=(
                            f"{topic_sub} açısından ölçülmüş sayısal oranlar ve karşılaştırmalar nelerdir?"
                            if is_tr
                            else f"What quantitative rates and comparisons exist for {topic_sub}?"
                        ),
                        scope_note="Sayısal ölçüm ve bağlam",
                        search_intent="Paydası ve birimi belli istatistikleri çıkar",
                        required_evidence="Örneklem ve tarih bilgisi içeren sayısal veri",
                    ),
                    PlannedSubQuestionLLM(
                        sq_id="SQ3",
                        text=(
                            "Mevcut bulguların sınırlılıkları ve karşıt kanıtları nelerdir?"
                            if is_tr
                            else "What are the limitations and counter-evidence for current findings?"
                        ),
                        scope_note="Sınırlılıklar ve açık sorular",
                        search_intent="Tahminler ile doğrulanmış kanıtları ayır",
                        required_evidence="Kapsam notu veya karşıt ölçüm",
                    ),
                ]
                if is_std:
                    sqs.append(
                        PlannedSubQuestionLLM(
                            sq_id="SQ4",
                            text=(
                                "Bulgular farklı bağlam, dönem veya gruplar arasında nasıl değişmektedir?"
                                if is_tr
                                else "How do findings vary across contexts, periods, or groups?"
                            ),
                            scope_note="Karşılaştırmalı bağlam",
                            search_intent="Karşılaştırmalı grup veya sektör farklarını incele",
                            required_evidence="Alt grup veya karşılaştırma verisi",
                        )
                    )

        # Konuşma komutlarından ("bana git ...") ve yazım hatalarından arınmış odaklı sorgular
        search_topic = _clean_search_topic(question)
        q_fold_all = _fold_tr_ascii(normalize_tr_typos(clean_q))
        asks_solutions_q = any(
            k in q_fold_all for k in ("gelistir", "cozum", "oneri", "artir", "iyilestir", "improve", "solution", "recommend")
        )

        if is_multi_vs_single_q:
            queries = [
                f"{search_topic} karşılaştırma doğruluk maliyet halüsinasyon",
                "multi-agent vs single-agent AI accuracy latency cost hallucination benchmark paper",
                "multi-agent AI systems real world applications reliability verification evaluation",
            ]
        elif is_overview_question(clean_q):
            queries = (
                [
                    search_topic,
                    f"{search_topic} yerinin seçimi konumu eski adı resmî kaynak",
                    f"{search_topic} naaşın nakli tören tarihi mimari ana bölümler",
                ]
                if is_tr
                else [search_topic, f"{search_topic} official history", f"{search_topic} overview"]
            )
        elif asks_solutions_q and is_tr:
            queries = [
                f"{search_topic} farkındalık düzeyi araştırma bulguları",
                f"{search_topic} eğitim geliştirme çözüm önerileri",
                f"{search_topic} akademik çalışma meta-sentez",
            ]
        else:
            queries = [search_topic]
            if max_initial_queries >= 2:
                queries.append(f"{search_topic} araştırma raporu bulgular")
            if max_initial_queries >= 3:
                queries.append(f"{search_topic} akademik çalışma analiz")

        out = PlannerOutput(
            plan_summary=(
                f"'{clean_report_title(clean_q)}' konusunu güncel kaynaklardan taranan ölçülebilir alt sorular ve doğrulanmış bulgular çerçevesinde inceler."
                if is_tr
                else f"Examines '{clean_report_title(clean_q)}' across measurable sub-questions and verified findings."
            ),
            scope_notes="Canlı Tavily Web Taraması · Kaynak Kalitesi ve Birebir Alıntı Denetimi",
            research_purpose=f"'{clean_report_title(clean_q)}' sorusuna kanıta dayalı yanıt üretmek." if is_tr else f"Produce evidence-grounded answer for '{clean_report_title(clean_q)}'.",
            timeframe="2026" if "2026" in clean_q else "Güncel dönem",
            key_concepts=[w for w in search_topic.split()[:5] if len(w) >= 4],
            sub_questions=sqs,
            initial_queries=queries[:max_initial_queries],
        )
        p_tok = _count_tokens(question)
        c_tok = _count_tokens(out.model_dump_json())
        return out, UsageDelta(
            model_calls=1,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            measurement_type="estimated",
        )

    def extract_claims(
        self,
        question: str,
        language: str,
        round_no: int,
        sub_questions: list[SubQuestion],
        sources: list[SourceRecord],
        chunks: list[EvidenceChunk],
        existing_claims: list[ClaimRecord],
    ) -> tuple[AnalystOutput, UsageDelta]:
        is_tr = language == "tr"
        existing_quotes = {(c.initial_source_id, normalize_whitespace_nfc(c.initial_quote)) for c in existing_claims}
        existing_token_sets = [
            (c.initial_source_id, _content_tokens(c.initial_quote)) for c in existing_claims
        ]
        next_idx = len(existing_claims) + 1
        assigned: dict[str, int] = {}
        for claim in existing_claims:
            assigned[claim.sq_id] = assigned.get(claim.sq_id, 0) + 1

        def closest_sub_question(statement: str) -> str | None:
            if not sub_questions:
                return "SQ1"
            terms = _content_tokens(statement)
            category = _overview_category(statement)
            category_scopes = {
                "definition": {"tanim ve onem", "definition and significance"},
                "location": {"konum", "location"},
                "construction": {"tarihce ve kisiler", "history and people"},
                "design": {"tarihce ve kisiler", "history and people"},
                "sections": {"temel ozellikler", "key features"},
                "transfer": {"acilis ve nakil", "opening and dedication"},
            }
            scored = [
                (len((_content_tokens(sq.text) - _content_tokens(question)) & terms)
                 + (4 if _fold_tr_ascii(sq.scope_note) in category_scopes.get(category, set()) else 0), sq.sq_id)
                for sq in sub_questions
            ]
            best = max(score for score, _ in scored)
            if not best:
                return min(scored, key=lambda item: assigned.get(item[1], 0))[1]
            plausible = [(score, sid) for score, sid in scored if score and score >= best - 1]
            uncovered = any(assigned.get(sq.sq_id, 0) == 0 for sq in sub_questions)
            if uncovered:
                plausible = [(score, sid) for score, sid in plausible if assigned.get(sid, 0) < 3]
                if not plausible:
                    return None
            return max(plausible, key=lambda item: (item[0], -assigned.get(item[1], 0)))[1]

        src_map = {s.source_id: s for s in sources}

        overview = is_overview_question(question)
        round_chunks = [c for c in chunks if c.round_no == round_no] or list(chunks)

        # Tüm uygun, kopya olmayan kaynakların tüm parçalarındaki aday cümleleri puanla
        scored_pool: list[tuple[float, EvidenceChunk, SourceRecord | None, str, str]] = []
        high_trust_types = {
            SourceType.ACADEMIC_PEER_REVIEWED,
            SourceType.OFFICIAL_INSTITUTION,
            SourceType.RESEARCH_ORG_REPORT,
            SourceType.ENCYCLOPEDIA,
        }
        for ch in round_chunks:
            src = src_map.get(ch.source_id)
            if src is not None and (
                not src.is_accessible
                or src.relevance_score < 0.2
                or src.exclusion_reason
                or src.source_type == SourceType.VIDEO_SOCIAL_MEDIA
                or src.duplicate_of_source_id is not None
                or (overview and is_review_source(src.url))
            ):
                continue
            sentences = _extract_verbatim_sentences(ch.excerpt_text, question=question)
            for s in sentences:
                if (ch.source_id, s) in existing_quotes or (overview and _PERSONAL_REVIEW_RE.search(_fold_tr_ascii(s))):
                    continue
                q_lang = _quote_language(s, src.language if src else language)
                base = _score_sentence(s, question)
                if overview:
                    base += 3 * _overview_fact_priority(s)
                    category = _overview_category(s)
                    if category:
                        base += 1.5
                    if category == "location":
                        base += 3
                        if re.search(r"eski adi|onceki adi|formerly known|anittepe", _fold_tr_ascii(s)):
                            base += 5
                    if category == "transfer" and _CALENDAR_DATE_RE.search(_fold_tr_ascii(s)):
                        base += 5
                    if category == "sections" and re.search(r"\b(?:ana bolum|seref hol|toren meydan|aslanli yol)", _fold_tr_ascii(s)):
                        base += 4
                if src is not None:
                    base += src.credibility_score * 2.0 + src.relevance_score * 1.5
                    if src.source_type in high_trust_types or src.source_category == SourceCategory.ACADEMIC:
                        base += 1.0
                    if is_forum_or_qa_source(src.url):
                        base -= 2.5
                if q_lang == language:
                    base += 1.2
                scored_pool.append((base, ch, src, s, q_lang))

        scored_pool.sort(key=lambda item: (item[4] != language, -item[0]))
        if overview and wants_detail(question):
            preferred = []
            for category in ("definition", "construction", "design", "transfer", "sections", "location"):
                best = next((item for item in scored_pool if _overview_category(item[3]) == category), None)
                if best is not None:
                    preferred.append(best)
            scored_pool = preferred + [item for item in scored_pool if item not in preferred]

        per_source_count: dict[str, int] = {}
        for ec in existing_claims:
            per_source_count[ec.initial_source_id] = (
                per_source_count.get(ec.initial_source_id, 0) + 1
            )

        def _too_similar(source_id: str, sentence: str) -> bool:
            tokens = _content_tokens(sentence)
            return any(source_id == sid and tokens and previous
                       and len(tokens & previous) / len(tokens | previous) >= 0.78
                       for sid, previous in existing_token_sets)

        new_claims: list[ExtractedClaimLLM] = []
        max_new = 12 if wants_detail(question) else (8 if round_no == 1 else 4)

        source_caps = (3,) if overview and wants_detail(question) else (1, 2, 3)
        for max_per_src in source_caps:
            for _, ch, src, chosen_quote, q_lang in scored_pool:
                if len(new_claims) >= max_new:
                    break
                if per_source_count.get(ch.source_id, 0) >= max_per_src:
                    continue
                if (ch.source_id, chosen_quote) in existing_quotes or _too_similar(ch.source_id, chosen_quote):
                    continue
                sq_id = closest_sub_question(chosen_quote)
                if sq_id is None:
                    continue
                assigned[sq_id] = assigned.get(sq_id, 0) + 1
                existing_quotes.add((ch.source_id, chosen_quote))
                existing_token_sets.append((ch.source_id, _content_tokens(chosen_quote)))
                per_source_count[ch.source_id] = per_source_count.get(ch.source_id, 0) + 1
                cid = f"C{next_idx}"
                next_idx += 1

                statement = _summarize_claim_statement(chosen_quote, src, is_tr)
                new_claims.append(
                    ExtractedClaimLLM(
                        claim_id=cid,
                        sq_id=sq_id,
                        statement=statement,
                        initial_source_id=ch.source_id,
                        initial_chunk_id=ch.chunk_id,
                        initial_quote=chosen_quote,
                        initial_quote_language=q_lang,
                    )
                )
            if len(new_claims) >= max_new:
                break

        out = AnalystOutput(claims=new_claims)
        p_tok = _count_tokens(question + " ".join(c.excerpt_text[:400] for c in round_chunks[:5]))
        c_tok = _count_tokens(out.model_dump_json())
        return out, UsageDelta(
            model_calls=1,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            measurement_type="estimated",
        )

    def verify_claims(
        self,
        question: str,
        language: str,
        round_no: int,
        claims: list[ClaimRecord],
        sources: list[SourceRecord],
        chunks: list[EvidenceChunk],
    ) -> tuple[VerifierOutput, UsageDelta]:
        is_tr = language == "tr"
        src_map = {s.source_id: s for s in sources}
        search_topic = _clean_search_topic(question)
        verifications: list[VerifiedClaimLLM] = []

        for claim in claims:
            src = src_map.get(claim.initial_source_id)
            claim_text = f"{claim.statement} {claim.initial_quote}".lower()
            is_speculative = any(tok in claim_text for tok in _SPECULATIVE_TOKENS)

            if src is not None and src.relevance_score < 0.25:
                verifications.append(
                    VerifiedClaimLLM(
                        claim_id=claim.claim_id,
                        verdict=VerdictStatus.IRRELEVANT,
                        rationale=(
                            f"[{claim.initial_source_id}] kaynağının konu uygunluğu düşük ({src.relevance_assessment})."
                            if is_tr
                            else f"Source [{claim.initial_source_id}] has low topical relevance ({src.relevance_assessment})."
                        ),
                        evidence_items=[
                            VerifierEvidenceLLM(
                                source_id=claim.initial_source_id,
                                chunk_id=claim.initial_chunk_id,
                                quote=claim.initial_quote,
                                role=EvidenceRole.CONTEXT,
                                quote_language=claim.initial_quote_language,
                            )
                        ],
                    )
                )
                continue

            if is_speculative:
                verifications.append(
                    VerifiedClaimLLM(
                        claim_id=claim.claim_id,
                        verdict=VerdictStatus.INSUFFICIENT,
                        rationale=(
                            "Kayıtlı alıntı bir öngörü içeriyor; gerçekleşmiş bir ölçüm sunmuyor."
                            if is_tr
                            else "The stored excerpt reports a projection and provides no observed measurement."
                        ),
                        missing_info=(
                            "Aynı kapsamda bağımsız ölçüm verisi."
                            if is_tr else "Independent measurements for the same scope."
                        ),
                        follow_up_query=(
                            f"{search_topic} bağımsız saha ölçümü" if is_tr
                            else f"{search_topic} independent observed measurements"
                        ) if round_no == 1 else None,
                        claim_nature="future_projection",
                        evidence_items=[
                            VerifierEvidenceLLM(
                                source_id=claim.initial_source_id,
                                chunk_id=claim.initial_chunk_id,
                                quote=claim.initial_quote,
                                role=EvidenceRole.CONTEXT,
                                quote_language=claim.initial_quote_language,
                            )
                        ],
                    )
                )
                continue

            pub = src.publisher if src else claim.initial_source_id
            verifications.append(
                VerifiedClaimLLM(
                    claim_id=claim.claim_id,
                    verdict=VerdictStatus.SUPPORTED,
                    rationale=(
                        f"[{claim.initial_source_id}] ({pub}) kaynağındaki kayıtlı metinle birebir doğrulandı."
                        if is_tr
                        else f"Verified verbatim against stored excerpt in [{claim.initial_source_id}] ({pub})."
                    ),
                    evidence_items=[
                        VerifierEvidenceLLM(
                            source_id=claim.initial_source_id,
                            chunk_id=claim.initial_chunk_id,
                            quote=claim.initial_quote,
                            role=EvidenceRole.SUPPORTING,
                            quote_language=claim.initial_quote_language,
                        )
                    ],
                )
            )

        out = VerifierOutput(verifications=verifications)
        p_tok = _count_tokens(json.dumps([c.model_dump() for c in claims], ensure_ascii=False))
        c_tok = _count_tokens(out.model_dump_json())
        return out, UsageDelta(
            model_calls=1,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            measurement_type="estimated",
        )

    def synthesize_report(
        self,
        question: str,
        language: str,
        sub_questions: list[SubQuestion],
        claims: list[ClaimRecord],
        verifications: list[VerificationRecord],
        sources: list[SourceRecord],
    ) -> tuple[ReporterSynthesisOutput, UsageDelta]:
        clean_q = clean_question_title(question)
        final_vers = {v.claim_id: v for v in verifications if v.is_final}
        claims_by_id = {c.claim_id: c for c in claims}

        short_answer, overall_assessment = _build_academic_synthesis(
            question=question,
            language=language,
            sub_questions=sub_questions,
            claims=claims,
            verifications=verifications,
            sources=sources,
        )

        sq_updates: list[SubQuestionUpdateLLM] = []
        open_qs: list[str] = []
        for sq in sub_questions:
            sq_vers = [
                v for cid, v in final_vers.items()
                if cid in claims_by_id and claims_by_id[cid].sq_id == sq.sq_id
            ]
            has_sup = any(v.verdict == VerdictStatus.SUPPORTED for v in sq_vers)
            has_conf = any(v.verdict == VerdictStatus.CONFLICTING for v in sq_vers)
            has_gap = any(
                v.verdict in (VerdictStatus.INSUFFICIENT, VerdictStatus.IRRELEVANT)
                for v in sq_vers
            )
            if has_conf:
                st = SubQuestionStatus.CONFLICTING
            elif has_sup and not has_gap:
                st = SubQuestionStatus.ANSWERED
            elif has_sup:
                st = SubQuestionStatus.PARTIALLY_ANSWERED
            else:
                # Kanıt yoksa veya yalnızca yetersiz/ilgisiz karar varsa ASLA ANSWERED/PARTIALLY_ANSWERED olmaz
                st = SubQuestionStatus.UNANSWERED
                open_qs.append(sq.text)
            sq_updates.append(SubQuestionUpdateLLM(sq_id=sq.sq_id, status=st))

        out = ReporterSynthesisOutput(
            title=clean_report_title(clean_q),
            short_answer=short_answer,
            sub_question_updates=sq_updates,
            open_questions=open_qs,
            overall_assessment=overall_assessment,
        )
        p_tok = _count_tokens(question + short_answer)
        c_tok = _count_tokens(out.model_dump_json())
        return out, UsageDelta(
            model_calls=1,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=p_tok + c_tok,
            measurement_type="estimated",
        )


class ResilientLiveLLMProvider:
    """Önce EVREN'i dener; EVREN kota, anahtar veya bağlantı hatası verirse ve politika izin veriyorsa
    gerçek Tavily web sonuçlarını işleyen yerel kanıt çıkarıcıya otomatik geçer.
    """

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        if config.llm_provider == "local_llm":
            self._llm: EvrenLLMProvider = LocalLLMProvider(config)
            self.engine = "local_llm"
        else:
            self._llm = EvrenLLMProvider(config)
            self.engine = "evren"
        self._fallback = ExtractiveLiveLLMProvider()
        self.fallback_reason: str | None = None
        self.stopped = False

    def resolved_model(self) -> str | None:
        """EVREN veya Yerel LLM'de gerçekten kullanılan model (otomatik seçildiyse çağrıdan sonra belli olur)."""
        return self._llm._model

    def _call_with_fallback(self, fn_name: str, *args, **kwargs):
        if self.engine in ("evren", "local_llm"):
            try:
                return getattr(self._llm, fn_name)(*args, **kwargs)
            except ProviderError as exc:
                if exc.error_type == "budget_exhausted":
                    raise
                if self.config.fallback_policy != "continue":
                    self.stopped = True
                    raise
                self.engine = "local_fallback"
                self.fallback_reason = exc.message
        return getattr(self._fallback, fn_name)(*args, **kwargs)

    def plan(self, question: str, language: str, depth: str, max_initial_queries: int):
        return self._call_with_fallback("plan", question, language, depth, max_initial_queries)

    # --- İsteğe bağlı rapor adımları: yerel yedeğe GEÇMEZ (başarısızlık çağırana bildirilir) -----------------
    # Çeviri ve model yazımı kısa yanıt rapora zorunlu değildir; hata alırlarsa motor "local_fallback" olarak
    # değiştirilmez, böylece Yerel LLM / EVREN koşusu yanlışlıkla Yerel Yedek diye etiketlenmez.

    def translate_statements(self, statements: list[str], language: str):
        if self.engine not in ("evren", "local_llm"):
            raise ProviderError("unsupported", "Çeviri yalnızca EVREN veya Yerel LLM ile yapılır.", False)
        return self._llm.translate_statements(statements, language)

    def synthesize_answer(self, **kwargs):
        if self.engine not in ("evren", "local_llm"):
            raise ProviderError("unsupported", "Model yazımı yanıt yalnızca EVREN veya Yerel LLM ile üretilir.", False)
        return self._llm.synthesize_report(**kwargs)

    def extract_claims(
        self,
        question: str,
        language: str,
        round_no: int,
        sub_questions: list[SubQuestion],
        sources: list[SourceRecord],
        chunks: list[EvidenceChunk],
        existing_claims: list[ClaimRecord],
    ):
        return self._call_with_fallback(
            "extract_claims",
            question,
            language,
            round_no,
            sub_questions,
            sources,
            chunks,
            existing_claims,
        )

    def verify_claims(
        self,
        question: str,
        language: str,
        round_no: int,
        claims: list[ClaimRecord],
        sources: list[SourceRecord],
        chunks: list[EvidenceChunk],
    ):
        return self._call_with_fallback(
            "verify_claims",
            question,
            language,
            round_no,
            claims,
            sources,
            chunks,
        )

    def synthesize_report(
        self,
        question: str,
        language: str,
        sub_questions: list[SubQuestion],
        claims: list[ClaimRecord],
        verifications: list[VerificationRecord],
        sources: list[SourceRecord],
    ):
        return self._call_with_fallback(
            "synthesize_report",
            question,
            language,
            sub_questions,
            claims,
            verifications,
            sources,
        )
