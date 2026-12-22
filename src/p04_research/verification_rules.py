"""Programatik kanıt denetimi, kaynak kalite/ilgililik değerlendirmesi, URL/kopya ve regresyon kuralları."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from p04_research.models import (
    ClaimRecord,
    EvidenceChunk,
    EvidenceLevel,
    EvidenceRole,
    SourceCategory,
    SourceRecord,
    SourceType,
    VerdictEvidenceItem,
    VerdictStatus,
    VerificationRecord,
    VerifiedClaimLLM,
)

_TRACKING_PARAM_PREFIXES = ("utm_", "fbclid", "gclid", "mc_cid", "mc_eid", "ref")
_PUNCT_STRIP_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_PCT_RE = re.compile(r"(?:%\s*\d+(?:[.,]\d+)?|\d+(?:[.,]\d+)?\s*%)")
_PLAIN_NUM_RE = re.compile(r"\b\d+\b")
_PERSON_NAME_RE = re.compile(
    r"\b[A-ZÇĞİÖŞÜ][a-zçğıöşü]+\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+"
    r"(?:\s+[A-ZÇĞİÖŞÜ][a-zçğıöşü]+)?"
)

_INACCESSIBLE_MARKERS = (
    "403 forbidden",
    "404 not found",
    "access denied",
    "cloudflare",
    "enable javascript and cookies",
    "sayfa bulunamadı",
    "erişim engellendi",
    "robot check",
    "verify you are human",
    "paywall",
    "subscription required",
)

_STOPWORDS = {
    "ve", "ile", "bir", "bu", "su", "o", "mi", "mi", "mu", "ne", "nasil",
    "neden", "hangi", "kac", "gibi", "icin", "olarak", "daha", "cok", "en", "da", "de",
    "bana", "git", "bul", "arastir", "getir", "soyle", "anlat", "yaz", "ver", "bunu",
    "sunu", "hakkinda", "konusunda", "bilgi", "lutfen", "kadar", "uzerine", "ilgili", "olan",
    "olur", "yapar", "yapilir", "yuzden", "gore", "sonra", "once", "kendi",
    "the", "and", "for", "with", "that", "this", "what", "how", "why", "which", "are",
    "can", "will", "from", "into", "about", "yilinda", "etkisi", "nedir", "nelerdir",
}

_TR_ASCII_TABLE = str.maketrans(
    "çğıİöşüÇĞÖŞÜ",
    "cgiiosucgosu",
)
_BIDI_STRIP_RE = re.compile(r"[\u200b\u200e\u200f\u202a-\u202e\ufeff]")
_SENTENCE_SPLIT_TITLE_RE = re.compile(r"(?<=[?!.])\s+")
_CONVERSATIONAL_LEAD_RE = re.compile(
    r"^(?:(?:lütfen|lutfen)\s+)?(?:bana\s+)?(?:git\s+)?(?:bana\s+)?(?:şunu\s+|sunu\s+|bunu\s+)?",
    re.IGNORECASE,
)
_COMMON_TR_TYPO_MAP: tuple[tuple[str, str], ...] = (
    (r"\böğrencılerın\b|\bogrencilerin\b|\boğrencılerın\b|\böğrencılerı\b", "öğrencilerin"),
    (r"\böğrencıler\b|\bogrenciler\b", "öğrenciler"),
    (r"\bguvenlık\b|\bguvenlik\b|\bgüvenlık\b", "güvenlik"),
    (r"\beksıklıklerını\b|\beksikliklerini\b|\beksıklıklerı\b|\beksıklık\b", "eksiklikleri"),
    (r"\bgelışıtıırız\b|\bgelıstırırız\b|\bgelistiririz\b|\bgelıştırırız\b|\bgelıstırebılırız\b", "geliştirilebilir"),
    (r"\bfarkindalik\b|\bfarkındalık\b", "farkındalık"),
    (r"\barastirma\b|\baraştırma\b", "araştırma"),
    (r"\bhakkinda\b|\bhakkında\b|\bhakinda\b|\bhakında\b", "hakkında"),
    (r"\bbilgi\b|\bbılgı\b|\bbılgı\b", "bilgi"),
    (r"\buniversitesı\b|\büniversitesı\b|\buniversitesi\b", "üniversitesi"),
    (r"\buniversite\b", "üniversite"),
    (r"\bcozum\b", "çözüm"),
    (r"\boneri\b", "öneri"),
    (r"\begitim\b", "eğitim"),
)


def _fold_tr_ascii(text: str) -> str:
    """Türkçe karakterleri ve noktalı/noktasız 'ı/i' yazım farklarını eşleştirme için katlar."""
    nfc = unicodedata.normalize("NFC", text or "")
    return nfc.translate(_TR_ASCII_TABLE).lower()


def is_rector_identity_question(question: str) -> bool:
    folded = _fold_tr_ascii(question)
    return bool(re.search(r"\brektor\w*\b", folded) and re.search(r"\bkim\b", folded))


def rector_identity_name(statement: str, quote: str, question: str) -> str | None:
    """Return a person's name only when the claim and its quote both name them."""
    folded_statement = _fold_tr_ascii(statement)
    folded_quote = _fold_tr_ascii(quote)
    if "rektor" not in folded_statement:
        return None
    if "rektor vekili" in folded_quote and not (
        "rektor vekili" in folded_statement or "vekaleten" in folded_statement
    ):
        return None
    folded_question = _fold_tr_ascii(question)
    for match in _PERSON_NAME_RE.finditer(statement):
        name = match.group(0)
        folded_name = _fold_tr_ascii(name)
        if folded_name in folded_question or "universite" in folded_name:
            continue
        if folded_name in folded_quote:
            return name
    return None


def normalize_tr_typos(text: str) -> str:
    """Sık görülen Türkçe hızlı yazım ve noktalı/noktasız 'ı/i' hatalarını yumuşakça düzeltir."""
    out = _WHITESPACE_RE.sub(" ", _BIDI_STRIP_RE.sub("", text or "")).strip()
    for pat, repl in _COMMON_TR_TYPO_MAP:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)
    return _WHITESPACE_RE.sub(" ", out).strip()


_DETAIL_REQUEST = re.compile(r"\b(?:(?:tam|oldukca)\s+)?(?:ayrintili|detayli(?:ca)?|kapsamli)(?:\s+olarak)?\b|\bin detail\b")
_TOPIC_COMMAND = re.compile(
    r"\b(?:(?:hakkinda|konusunda)\s+(?:genel\s+)?bilgi(?:\s+ver)?|"
    r"tell me about|give me (?:an overview of|information about)|what is|who is|"
    r"lutfen|bana|anlat|acikla|nedir|kimdir)\b"
)


def wants_detail(question: str) -> bool:
    return bool(_DETAIL_REQUEST.search(_fold_tr_ascii(question)))


def extract_topic(question: str) -> str:
    """Konu metnini istek kalıplarından ayırırken özgün yazımı korur."""
    original = normalize_tr_typos(question)
    folded = _fold_tr_ascii(original)
    ignored = [*_DETAIL_REQUEST.finditer(folded), *_TOPIC_COMMAND.finditer(folded)]
    chars = list(original)
    for match in ignored:
        chars[match.start():match.end()] = " " * (match.end() - match.start())
    topic = " ".join("".join(chars).split()).strip(" ?!.,:;-") or original
    return topic[:1].replace("i", "İ").upper() + topic[1:]


def clean_report_title(title: str) -> str:
    """Rapor başlığındaki gereksiz önekleri ve konuşma emirlerini temizler; çok cümleli uzun istemlerde ilk ana soruyu alır."""
    cleaned = _WHITESPACE_RE.sub(" ", _BIDI_STRIP_RE.sub("", title or "")).strip()
    for prefix in ("Araştırma Raporu:", "Research Report:"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()

    cleaned = normalize_tr_typos(cleaned)

    stripped_lead = _CONVERSATIONAL_LEAD_RE.sub("", cleaned).strip()
    if stripped_lead and stripped_lead != cleaned and len(stripped_lead) >= 12:
        cleaned = stripped_lead
        cleaned = re.sub(r"\bbul\s+ve\s+", "ve ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bbunu\s+daha\s+da\s+", "", cleaned, flags=re.IGNORECASE)
        words = cleaned.split()
        if len(words) >= 4 and words[-1].lower() in {w.lower() for w in words[:-1]}:
            words.pop()
            cleaned = " ".join(words)

    trailing_cmd = re.sub(
        r"\s+(?:(?:hakkında|konusunda)\s+(?:genel\s+|detaylı\s+|kapsamlı\s+)?bilgi\s+ver(?:ir\s+misin)?(?:\s+bana)?|"
        r"(?:hakkında|konusunda)\s+(?:bana\s+)?(?:bilgi\s+ver|anlat|açıkla)|"
        r"bilgi\s+ver(?:\s+bana)?)\s*[.!]?$",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    if trailing_cmd != cleaned:
        trimmed = trailing_cmd.strip(" ?!.,:;-")
        if len(trimmed) >= 6:
            cleaned = trimmed

    if cleaned:
        cleaned = cleaned[:1].replace("i", "İ").upper() + cleaned[1:]

    if len(cleaned) > 120:
        parts = _SENTENCE_SPLIT_TITLE_RE.split(cleaned, maxsplit=1)
        if len(parts) > 1 and len(parts[0].strip()) >= 25:
            return parts[0].strip()
    return cleaned

_INTERROGATIVE_PATTERNS = (
    r"(?<![\w'’])kaç\b",
    r"(?<![\w'’])nasıl\b",
    r"(?<![\w'’])neden\b(?!\s+(?:ol|olan|oldu|olmuş|olmakta))",
    r"(?<![\w'’])hangi\b",
    r"(?<![\w'’])kimler\b",
    r"(?<![\w'’])ne\s+kadar\b",
    r"\bolacak\s+mı\b",
    r"\bolabilir\s+mi\b",
    r"\balabilirler\s+mi\b",
    r"\bhow\s+many\b",
    r"\bwill\s+there\s+be\b",
)

_MEASUREMENT_SCOPE_HINTS = (
    "n=", "örneklem", "kohort", "cohort", "sample", "anket", "survey", "katılımcı",
    "respondent", "işlem", "gözlem", "turnike", "bordro", "tartım", "kayıtlı",
    "öğrenci", "şirket", "departman", "müşteri", "dakika", "saat", "puan", "birim",
    "çatı", "elektrik", "atık", "veri işleme", "kadro", "görev tanımı",
)

_GENERAL_WORKFORCE_HINTS = (
    "genel iş gücü", "genel istihdam", "tüm çalışanlar", "iş gücünün genel",
    "overall workforce", "general workforce", "total employment",
)


def normalize_whitespace_nfc(text: str) -> str:
    """Unicode NFC normalizasyonu uygular ve boşlukları tek boşluğa indirger."""
    normalized = unicodedata.normalize("NFC", text or "")
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def normalize_url(url: str) -> str:
    """Aynı sayfaya işaret eden adresleri birleştirmek için URL'yi normalleştirir."""
    raw = (url or "").strip()
    if not raw:
        return ""
    parts = urlsplit(raw)
    scheme = (parts.scheme or "https").lower()
    netloc = parts.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    kept_params = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not any(k.lower().startswith(prefix) for prefix in _TRACKING_PARAM_PREFIXES)
    ]
    kept_params.sort(key=lambda pair: (pair[0], pair[1]))
    query = urlencode(kept_params)
    return urlunsplit((scheme, netloc, path, query, ""))


def compute_content_fingerprint(text: str) -> str:
    """Kopya/aynı metinli haberleri tespit etmek için içerik parmak izi üretir."""
    nfc = unicodedata.normalize("NFC", text or "").lower()
    stripped = _PUNCT_STRIP_RE.sub(" ", nfc)
    collapsed = _WHITESPACE_RE.sub(" ", stripped).strip()
    return hashlib.sha256(collapsed.encode("utf-8")).hexdigest()


def truncate_source_text(text: str, max_chars: int = 3500) -> tuple[str, bool]:
    """Kaynak metnini sınır karakterde keser ve kesilme durumunu döndürür."""
    cleaned = unicodedata.normalize("NFC", (text or "").strip())
    if len(cleaned) <= max_chars:
        return cleaned, False
    return cleaned[:max_chars], True


def quote_matches_source(quote: str, source_text: str) -> bool:
    """Alıntının kaynak metinde birebir (yalnızca boşluk/NFC toleranslı) geçip geçmediğini doğrular."""
    q_norm = normalize_whitespace_nfc(quote)
    s_norm = normalize_whitespace_nfc(source_text)
    if not q_norm or not s_norm:
        return False
    return q_norm in s_norm


def is_quote_cut_at_boundary(quote: str, chunk: EvidenceChunk) -> bool:
    """Alıntının kesilmiş parçanın son sınırına denk gelip yarım kaldığını sınar (Bölüm 8)."""
    if not chunk.is_truncated:
        return False
    q_norm = normalize_whitespace_nfc(quote)
    s_norm = normalize_whitespace_nfc(chunk.excerpt_text)
    if not q_norm or not s_norm:
        return True
    idx = s_norm.find(q_norm)
    if idx == -1:
        return True
    end_pos = idx + len(q_norm)
    return (len(s_norm) - end_pos) <= 15


def get_independent_source_ids(
    source_ids: Iterable[str],
    sources_by_id: dict[str, SourceRecord],
) -> list[str]:
    """Kopya kaynakları eleyerek bağımsız kaynak kimliklerini döndürür."""
    seen_roots: set[str] = set()
    seen_fingerprints: set[str] = set()
    independent: list[str] = []

    for sid in source_ids:
        src = sources_by_id.get(sid)
        if src is None:
            continue
        root_id = src.duplicate_of_source_id or src.source_id
        fp = src.content_fingerprint
        if root_id in seen_roots:
            continue
        if fp and fp in seen_fingerprints:
            continue
        seen_roots.add(root_id)
        if fp:
            seen_fingerprints.add(fp)
        independent.append(src.source_id)
    return independent


def is_page_accessible(content: str, url: str = "") -> bool:
    """Sayfa içeriğinin gerçekten okunabilir olup olmadığını kontrol eder."""
    norm = normalize_whitespace_nfc(content).lower()
    if len(norm) < 15:
        return False
    if any(marker in norm for marker in _INACCESSIBLE_MARKERS) and len(norm) < 260:
        return False
    return True


_FORUM_QA_DOMAINS = (
    "quora.com",
    "reddit.com",
    "eksisozluk.com",
    "eksisozluk1923.com",
    "eksisozluk42.com",
    "uludagsozluk.com",
    "incisozluk.com.tr",
    "kizlarsoruyor.com",
    "brainly.com",
    "eodev.com",
    "answers.yahoo.com",
    "answers.com",
    "stackexchange.com",
    "stackoverflow.com",
    "superuser.com",
    "serverfault.com",
    "askubuntu.com",
    "donanimhaber.com",
)


def is_forum_or_qa_source(url: str) -> bool:
    """Quora, soru-cevap toplulukları ve forum sitelerini düşük öncelik için tespit eder."""
    parts = urlsplit(url or "")
    host = (parts.hostname or "").lower()
    if not host:
        return False
    return (
        any(host == domain or host.endswith("." + domain) for domain in _FORUM_QA_DOMAINS)
        or any(label in {"forum", "forums", "community", "discuss", "questions"} for label in host.split("."))
        or bool(re.search(r"/(?:forum|forums|sosyal|community|questions|qna)(?:/|$)", parts.path, re.IGNORECASE))
    )


def source_quality_tier(
    source_type: SourceType,
    url: str = "",
    is_academic_category: bool = False,
) -> int:
    """Kaynak kalite öncelik katmanı (küçük değer = daha yüksek öncelik: 0 akademik, 1 kurumsal, ..., 4 forum/Q&A, 5 sosyal)."""
    if source_type == SourceType.VIDEO_SOCIAL_MEDIA:
        return 5
    if is_forum_or_qa_source(url):
        return 4
    if is_academic_category or source_type in (SourceType.ACADEMIC_PEER_REVIEWED, SourceType.ACADEMIC_PREPRINT):
        return 0
    if source_type in (
        SourceType.OFFICIAL_INSTITUTION,
        SourceType.RESEARCH_ORG_REPORT,
        SourceType.CORPORATE_PRIMARY_DATA,
        SourceType.UPLOADED_DOCUMENT,
    ):
        return 1
    if source_type in (SourceType.TRUSTED_SECONDARY_ANALYSIS, SourceType.ENCYCLOPEDIA):
        return 2
    return 3


def is_review_source(url: str) -> bool:
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    domains = (
        "tripadvisor.com", "tripadvisor.com.tr", "foursquare.com", "eksisozluk.com",
        "eksisozluk1923.com", "eksisozluk42.com", "yelp.com", "reddit.com", "quora.com",
    )
    return (
        any(host == domain or host.endswith("." + domain) for domain in domains)
        or any(label in {"forum", "forums"} for label in host.split("."))
        or bool(re.search(r"/(?:forum|forums)(?:/|$)", parts.path, re.IGNORECASE))
        or host.startswith("maps.google.")
        or host in {"maps.app.goo.gl", "g.page"}
        or (bool(re.fullmatch(r"(?:www\.)?google\.[a-z.]+", host)) and parts.path.startswith("/maps"))
    )


def classify_source_type(
    url: str,
    title: str,
    publisher: str,
    content: str,
    author: str | None = None,
    evidence_level: EvidenceLevel = EvidenceLevel.SECONDARY_REPORT,
) -> SourceType:
    """Kaynağı alan adı, yayıncı, yazar, yöntem ve içerik sinyallerine göre 7 sınıftan birine ayırır."""
    host = urlsplit(url).netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    combined = f"{title} {publisher} {author or ''} {content[:400]}".lower()
    social_domains = (
        "youtube.com", "youtu.be", "vimeo.com", "tiktok.com", "x.com", "twitter.com",
        "instagram.com", "facebook.com", "fb.com", "reddit.com",
    )
    if any(host == domain or host.endswith("." + domain) for domain in social_domains) or any(
        k in combined for k in ("video transkript", "video transcript")
    ):
        return SourceType.VIDEO_SOCIAL_MEDIA
    if any(host == domain or host.endswith("." + domain) for domain in ("wikipedia.org", "britannica.com", "kureansiklopedi.com")):
        return SourceType.ENCYCLOPEDIA
    if is_review_source(url) or is_forum_or_qa_source(url) or host.startswith(("sertifika.", "kurs.", "courses.")):
        return SourceType.NEWS_BLOG_OPINION
    if host.endswith((".gov", ".gov.tr", ".bel.tr", ".tsk.tr", ".mil", ".europa.eu")):
        return SourceType.OFFICIAL_INSTITUTION

    if any(host.endswith(suf) for suf in (".edu", ".edu.tr", ".ac.uk")) or any(
        d in host
        for d in (
            "arxiv.org",
            "scholar.google",
            "pubmed",
            "sciencedirect",
            "springer",
            "ieee",
            "aclanthology",
            "nature.com",
            "science.org",
            "dergipark.org.tr",
            "trdizin.gov.tr",
            "acikerisim.",
            "inased.org",
        )
    ) or any(k in combined for k in ("peer-reviewed", "hakemli", "doi:", "journal of", "randomized cohort", "akademik dergi", "bilimsel dergi", "meta-sentez")):
        return SourceType.ACADEMIC_PEER_REVIEWED

    if any(host.endswith(suf) for suf in (".gov", ".gov.tr", ".tsk.tr", ".mil", ".europa.eu")) or any(
        d in host for d in ("who.int", "oecd.org", "imf.org", "worldbank.org", "ilo.org", "tuik.gov.tr", "unesco.org")
    ) or any(k in combined for k in ("bakanlığı", "valiliği", "belediyesi", "müdürlüğü", "resmî istatistik")):
        return SourceType.OFFICIAL_INSTITUTION

    if any(
        re.search(pat, combined)
        for pat in (
            r"\bpwc\b", r"\bmckinsey\b", r"\bgartner\b", r"\bdeloitte\b", r"\bforrester\b",
            r"pew research", r"\bbrookings\b", r"enstitüsü", r"gözlemevi", r"araştırma merkezi",
            r"\bstanford\b", r"\bmit\b",
        )
    ):
        return SourceType.RESEARCH_ORG_REPORT

    if evidence_level == EvidenceLevel.PRIMARY_RECORD or any(
        k in combined for k in ("turnike", "bordro", "danışma kaydı", "tartım kaydı", "kurumsal veri", "n=")
    ):
        return SourceType.CORPORATE_PRIMARY_DATA

    if any(d in host for d in ("medium.com", "substack.com", "blogspot.com", "wordpress.com")) or any(
        k in combined for k in ("blog", "köşe yazısı", "yorum", "opinion", "haber portalı", "bülten")
    ):
        return SourceType.NEWS_BLOG_OPINION

    return SourceType.TRUSTED_SECONDARY_ANALYSIS


def _content_tokens(text: str) -> set[str]:
    folded = _fold_tr_ascii(text or "")
    words = _PUNCT_STRIP_RE.sub(" ", folded).split()
    tokens: set[str] = set()
    for w in words:
        if len(w) >= 3 and w not in _STOPWORDS:
            tokens.add(w[:5] if len(w) >= 6 else w)
    return tokens


def _near_token(token: str, doc_tokens: set[str]) -> bool:
    """Tek harflik yazım hatası toleransı ("istabul" ↔ "istanbul"): yalnızca 5 harfli kök anahtarlarda."""
    if len(token) < 5:
        return False
    for cand in doc_tokens:
        if len(cand) < 4 or cand[:2] != token[:2] or abs(len(cand) - len(token)) > 1:
            continue
        if _within_one_edit(token, cand):
            return True
    return False


def _within_one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))


def compute_topical_relevance(question: str, text: str, title: str = "") -> tuple[float, str]:
    """Soru ile kaynak/iddia arasındaki konu ve zaman uygunluğunu puanlar."""
    q_toks = _content_tokens(extract_topic(question))
    if not q_toks:
        return 1.0, "Konu eşleşmesi değerlendirildi"
    doc_toks = _content_tokens(f"{title} {text}")
    overlap = sum(1 for tok in q_toks if tok in doc_toks or _near_token(tok, doc_toks))
    ratio = min(1.0, overlap / max(1, min(len(q_toks), 4)))

    q_years = set(_YEAR_RE.findall(question))
    d_years = set(_YEAR_RE.findall(f"{title} {text}"))
    if q_years and d_years and not (q_years & d_years):
        # Farklı yıl belirtilmişse uygunluk puanını düşür
        ratio = max(0.15, ratio * 0.45) if overlap else 0.0
        return round(ratio, 2), f"Zaman aralığı uyuşmazlığı (soru: {sorted(q_years)}, metin: {sorted(d_years)})"

    if ratio >= 0.5:
        return round(ratio, 2), "Yüksek konu uygunluğu"
    if ratio >= 0.25:
        return round(ratio, 2), "Kısmi konu uygunluğu"
    return round(ratio, 2), "Düşük konu uygunluğu"


def evaluate_source_quality_and_relevance(
    *,
    url: str,
    title: str,
    publisher: str,
    content: str,
    question: str,
    author: str | None = None,
    published_date: str | None = None,
    evidence_level: EvidenceLevel = EvidenceLevel.SECONDARY_REPORT,
    retrieval_method: str | None = None,
    source_type: SourceType | None = None,
    is_accessible: bool | None = None,
) -> dict:
    """Kaynak türü, erişilebilirlik, alıntı yöntemi, çok faktörlü güvenilirlik ve ilgililik üretir."""
    accessible = (True if is_accessible is None else bool(is_accessible)) and is_page_accessible(content, url)
    s_type = source_type or classify_source_type(
        url=url,
        title=title,
        publisher=publisher,
        content=content,
        author=author,
        evidence_level=evidence_level,
    )

    if not accessible:
        method = "inaccessible"
        eff_level = EvidenceLevel.SNIPPET_ONLY
    elif retrieval_method:
        method = retrieval_method
        eff_level = evidence_level
    elif evidence_level == EvidenceLevel.PRIMARY_RECORD:
        method = "primary_record"
        eff_level = evidence_level
    elif len(content.strip()) >= 1000:
        method = "full_text"
        eff_level = evidence_level
    else:
        method = "search_snippet"
        eff_level = (
            EvidenceLevel.SNIPPET_ONLY
            if evidence_level == EvidenceLevel.SECONDARY_REPORT and len(content.strip()) <= 300
            else evidence_level
        )

    base_scores = {
        SourceType.ACADEMIC_PEER_REVIEWED: 0.85,
        # Hakem süreci doğrulanmamış ön baskı ve kullanıcı belgeleri daha temkinli puanlanır
        SourceType.ACADEMIC_PREPRINT: 0.70,
        SourceType.UPLOADED_DOCUMENT: 0.70,
        SourceType.OFFICIAL_INSTITUTION: 0.85,
        SourceType.RESEARCH_ORG_REPORT: 0.78,
        SourceType.CORPORATE_PRIMARY_DATA: 0.76,
        SourceType.TRUSTED_SECONDARY_ANALYSIS: 0.65,
        SourceType.ENCYCLOPEDIA: 0.72,
        SourceType.NEWS_BLOG_OPINION: 0.45,
        SourceType.VIDEO_SOCIAL_MEDIA: 0.30,
    }
    cred = base_scores[s_type]
    if author:
        cred += 0.06
    if published_date:
        cred += 0.06
    c_low = content.lower()
    if any(k in c_low for k in ("n=", "örneklem", "kohort", "sample", "metodoloji", "yöntem", "turnike", "bordro")):
        cred += 0.08
    if method == "search_snippet":
        cred -= 0.08
    if is_forum_or_qa_source(url) and s_type != SourceType.VIDEO_SOCIAL_MEDIA:
        cred = min(cred, 0.32)
    if not accessible:
        cred = 0.0
    cred = round(max(0.0, min(1.0, cred)), 2)

    rel_score, rel_note = compute_topical_relevance(question, content, title)
    if not accessible:
        rel_score = 0.0
        rel_note = "Sayfaya erişilemedi veya içerik okunamadı"

    return {
        "source_type": s_type,
        "retrieval_method": method,
        "evidence_level": eff_level,
        "credibility_score": cred,
        "relevance_score": rel_score,
        "relevance_assessment": rel_note,
        "is_accessible": accessible,
    }


def _is_question_or_distant_projection(statement: str, quote: str, research_question: str) -> str | None:
    """Soru cümlelerini veya uzak gelecek tahminlerini (C7 regresyonu) yakalar."""
    s_clean = normalize_whitespace_nfc(statement)
    q_clean = normalize_whitespace_nfc(quote)
    if s_clean.endswith("?") or q_clean.endswith("?"):
        return "Soru cümlesi ölçülmüş kanıt olarak kabul edilemez."
    lower_both = f"{s_clean} {q_clean}".lower()
    if any(re.search(pat, lower_both) for pat in _INTERROGATIVE_PATTERNS):
        return "Soru veya varsayımsal sorgu ifadesi kanıt olarak kabul edilemez."

    if research_question:
        rq_years = {int(y) for y in _YEAR_RE.findall(research_question)}
        doc_years = {int(y) for y in _YEAR_RE.findall(f"{s_clean} {q_clean}")}
        if rq_years and max(rq_years) <= 2027 and any(y >= 2030 for y in doc_years):
            return f"Uzak gelecek projeksiyonu ({sorted(y for y in doc_years if y >= 2030)}), mevcut dönem için ölçülmüş kanıt değildir."
    return None


def _detect_temporal_or_topical_irrelevance(
    statement: str,
    quote: str,
    research_question: str,
    supporting_sources: list[SourceRecord],
) -> str | None:
    """Tarihsel arka planı (ör. 2022) veya tamamen ilgisiz metinleri (C5 regresyonu) eler."""
    if not research_question:
        return None
    rq_years = {int(y) for y in _YEAR_RE.findall(research_question)}
    if rq_years:
        target_min = min(rq_years)
        quote_years = {int(y) for y in _YEAR_RE.findall(quote)}
        if quote_years and all(y < target_min for y in quote_years):
            return (
                f"Alıntı yalnızca önceki dönem ({sorted(quote_years)}) arka planını anlatmaktadır; "
                f"hedef dönem ({sorted(rq_years)}) etkisi için doğrudan kanıt değildir."
            )

    rel_score, _ = compute_topical_relevance(research_question, f"{statement} {quote}")
    source_context = any(
        (
            source.relevance_score >= 0.5
            and compute_topical_relevance(research_question, "", source.title)[0] >= 0.5
        )
        or (
            source.source_category == SourceCategory.ACADEMIC
            and not source.exclusion_reason
            and source.relevance_score >= 0.15
        )
        for source in supporting_sources
    )
    if rel_score < 0.15 and not source_context:
        return "Alıntı ve iddia araştırma sorusuyla doğrudan konu bütünlüğü taşımamaktadır."
    return None


def _detect_footnote_or_timestamp_number(statement: str, quote: str, chunk_text: str) -> str | None:
    """Dipnot numaralarının veya video zaman damgalarının istatistik sanılmasını (C3) engeller."""
    stmt_nums = [n for n in _PLAIN_NUM_RE.findall(statement) if not (1900 <= int(n) <= 2099)]
    if not stmt_nums:
        return None
    combined = f"{quote} {chunk_text}"
    for num in stmt_nums:
        footnote_pat = re.compile(
            rf"(\[{num}\]|\({num}\)|(?<!\d)\d{{1,2}}:{num}\b|\b{num}:\d{{2}}\b|dipnot\s*{num}\b|footnote\s*{num}\b|kaynak\s*{num}\b|[A-Za-zçğıöşüÇĞİÖŞÜ]{num}(?!\d))"
        )
        metric_pat = re.compile(
            rf"(%\s*{num}\b|\b{num}\s*%|n={num}\b|\b{num}\s+(?:kişi|şirket|öğrenci|dakika|saat|puan|birim|işlem|ziyaret|yüzde|percent|users|companies|minutes))",
            re.IGNORECASE,
        )
        if footnote_pat.search(combined) and not metric_pat.search(combined):
            return (
                f"Metindeki '{num}' değeri dipnot/atıf numarası veya zaman damgası niteliğindedir; "
                "istatistiksel ölçüm olarak yorumlanamaz."
            )
    return None


def _detect_undefined_percentage_generalization(
    statement: str,
    quote: str,
    chunk_text: str,
) -> str | None:
    """Paydası ve ölçülen grubu belirsiz yüzde oranlarının genel etki sayılmasını (C2) önler."""
    pcts = _PCT_RE.findall(f"{statement} {quote}")
    if not pcts:
        return None
    s_low = statement.lower()
    q_low = f"{quote} {chunk_text}".lower()
    has_scope = any(hint in q_low for hint in _MEASUREMENT_SCOPE_HINTS)
    broad_claim = any(hint in s_low for hint in _GENERAL_WORKFORCE_HINTS)

    if broad_claim and not has_scope:
        return (
            "Yüzde oranlarının hangi popülasyonu, payda veya ölçüm birimini kapsadığı kaynakta belirtilmediği için "
            "genel iş gücü etkisi olarak kabul edilemez."
        )
    if len(pcts) >= 2 and not has_scope and any(
        w in s_low for w in ("iş gücü", "istihdam", "etki", "workforce", "employment")
    ):
        return (
            "Birden fazla yüzde oranı verilmesine karşın örneklem, payda ve ölçülen grup tanımlanmamıştır."
        )
    return None


_HISTORICAL_YEAR = re.compile(r"\b(?:1\d{3}|20\d{2})\b")


def _historical_measurement_only(statement: str, quote: str, chunk: str) -> bool:
    """A dimension at construction alone cannot establish a present-day measurement."""
    if _HISTORICAL_YEAR.search(statement) or not re.search(
        r"\b(?:metredir|metre yüksekliğindedir|metre uzunluğundadır|is \d[\d.,]* (?:meters|metres|feet))\b",
        statement, re.I,
    ):
        return False
    text = normalize_whitespace_nfc(chunk)
    excerpt = normalize_whitespace_nfc(quote)
    start = text.find(excerpt)
    if start < 0 or re.search(r"\b(?:bugün|günümüzde|currently|today|now)\b", excerpt, re.I):
        return False
    context = text[max(0, start - 100):start] + excerpt
    return bool(_HISTORICAL_YEAR.search(context) and re.search(
        r"\b(?:tamamlandı|inşa edildi|açıldı|was built|was completed|opened)\b", context, re.I,
    ))


def enforce_verification_guardrails(
    claim: ClaimRecord,
    raw_verification: VerifiedClaimLLM,
    round_no: int,
    sources_by_id: dict[str, SourceRecord],
    chunks_by_id: dict[str, EvidenceChunk],
    language: str = "tr",
    research_question: str = "",
) -> VerificationRecord:
    """Kanıt denetçisi kararını yazılımsal olarak doğrular ve regresyon koruma kurallarını uygular."""
    guardrail_notes: list[str] = []
    valid_items: list[VerdictEvidenceItem] = []
    combined_chunks: list[str] = []

    for item in raw_verification.evidence_items:
        src = sources_by_id.get(item.source_id)
        chunk = chunks_by_id.get(item.chunk_id)
        if src is None:
            guardrail_notes.append(
                f"Bilinmeyen kaynak kimliği ({item.source_id}) reddedildi."
                if language == "tr"
                else f"Rejected unknown source ID ({item.source_id})."
            )
            continue
        if not src.is_accessible:
            guardrail_notes.append(
                f"Erişilemeyen kaynak ({item.source_id}) kanıt olarak reddedildi."
                if language == "tr"
                else f"Rejected inaccessible source ({item.source_id})."
            )
            continue
        if chunk is None or chunk.source_id != src.source_id:
            guardrail_notes.append(
                f"Geçersiz kanıt parçası ({item.chunk_id}) veya kaynak uyuşmazlığı reddedildi."
                if language == "tr"
                else f"Rejected invalid chunk ID ({item.chunk_id}) or source mismatch."
            )
            continue
        if not quote_matches_source(item.quote, chunk.excerpt_text):
            guardrail_notes.append(
                f"{item.source_id} içindeki alıntı kayıtlı kaynak metniyle birebir eşleşmedi."
                if language == "tr"
                else f"Quote for {item.source_id} did not verbatim match stored excerpt."
            )
            continue
        if raw_verification.verdict == VerdictStatus.SUPPORTED and is_quote_cut_at_boundary(
            item.quote, chunk
        ):
            guardrail_notes.append(
                f"{item.source_id} alıntısı kesme sınırında yarım kaldığı için destekli sayılamaz."
                if language == "tr"
                else f"Quote from {item.source_id} is near the truncation boundary and cannot be treated as complete support."
            )
            continue
        valid_items.append(
            VerdictEvidenceItem(
                source_id=item.source_id,
                chunk_id=item.chunk_id,
                quote=normalize_whitespace_nfc(item.quote),
                role=EvidenceRole.CONTEXT if src.source_type == SourceType.VIDEO_SOCIAL_MEDIA else item.role,
                quote_language=item.quote_language,
                explanatory_note=item.explanatory_note,
            )
        )
        combined_chunks.append(chunk.excerpt_text)

    verdict = raw_verification.verdict
    rationale = raw_verification.rationale
    missing_info = raw_verification.missing_info
    claim_nature = raw_verification.claim_nature

    supporting_items = [v for v in valid_items if v.role == EvidenceRole.SUPPORTING]
    independent_ids = get_independent_source_ids(
        [v.source_id for v in supporting_items] or [v.source_id for v in valid_items if v.role != EvidenceRole.CONTEXT],
        sources_by_id,
    )
    independent_count = len(independent_ids)
    all_quote_text = " ".join(v.quote for v in valid_items) or claim.initial_quote
    all_chunk_text = " ".join(combined_chunks)

    if verdict == VerdictStatus.SUPPORTED:
        if not supporting_items:
            if any(sources_by_id[item.source_id].source_type == SourceType.VIDEO_SOCIAL_MEDIA for item in valid_items):
                claim_nature = "opinion_commentary"
            verdict = VerdictStatus.INSUFFICIENT
            extra = (
                "Programatik kanıt denetimi: Geçerli ve kesilmemiş bir birebir alıntı doğrulanamadığı için karar 'Kanıt yetersiz' olarak düşürüldü."
                if language == "tr"
                else "Programmatic guardrail: Downgraded to 'insufficient' because no valid non-truncated verbatim quote could be verified."
            )
            rationale = f"{rationale} {extra}".strip()
            missing_info = missing_info or (
                "Kayıtlı kaynakta birebir ve tam alıntı bulunamadı."
                if language == "tr"
                else "No complete verbatim quote verified in stored sources."
            )
            guardrail_notes.append(extra)
        else:
            if is_rector_identity_question(research_question) and not rector_identity_name(
                claim.statement, all_quote_text, research_question
            ):
                verdict = VerdictStatus.IRRELEVANT
                extra = "Soru rektörün kimliğini soruyor; alıntı rektörün adını doğrulamıyor."
                rationale = f"{rationale} {extra}".strip()
                missing_info = missing_info or extra
                guardrail_notes.append(extra)
            # C7: Soru cümlesi veya uzak gelecek projeksiyonu
            q_err = _is_question_or_distant_projection(claim.statement, all_quote_text, research_question)
            if q_err:
                verdict = VerdictStatus.INSUFFICIENT
                claim_nature = "question_or_heading"
                rationale = f"{rationale} {q_err}".strip()
                missing_info = missing_info or q_err
                guardrail_notes.append(q_err)

            # C5: Tarihsel arka plan / konu uyumsuzluğu
            if verdict == VerdictStatus.SUPPORTED:
                irr_err = _detect_temporal_or_topical_irrelevance(
                    claim.statement, " ".join(item.quote for item in supporting_items), research_question,
                    [sources_by_id[item.source_id] for item in supporting_items],
                )
                if irr_err:
                    verdict = VerdictStatus.IRRELEVANT
                    rationale = f"{rationale} {irr_err}".strip()
                    missing_info = missing_info or irr_err
                    guardrail_notes.append(irr_err)

            # C3: Dipnot / zaman damgası sayısının istatistik sanılması
            if verdict == VerdictStatus.SUPPORTED:
                fn_err = _detect_footnote_or_timestamp_number(
                    claim.statement, all_quote_text, all_chunk_text
                )
                if fn_err:
                    verdict = VerdictStatus.INSUFFICIENT
                    rationale = f"{rationale} {fn_err}".strip()
                    missing_info = missing_info or fn_err
                    guardrail_notes.append(fn_err)

            # C4: Video / konuşmacı beyanının bağımsız doğrulama olmadan istatistik sayılması
            if verdict == VerdictStatus.SUPPORTED:
                supp_sources = [sources_by_id[v.source_id] for v in supporting_items if v.source_id in sources_by_id]
                all_video = bool(supp_sources) and all(
                    s.source_type == SourceType.VIDEO_SOCIAL_MEDIA for s in supp_sources
                )
                speaker_cue = any(
                    tok in f"{claim.statement} {all_quote_text}".lower()
                    for tok in ("konuşmacı", "videoda", "youtube videosunda", "speaker", "iddia etti", "röportajda")
                )
                if (all_video or speaker_cue) and independent_count < 2:
                    verdict = VerdictStatus.INSUFFICIENT
                    claim_nature = "opinion_commentary"
                    v_err = (
                        "Video veya konuşmacı beyanı bağımsız istatistiksel kaynaklarla doğrulanmadığı için kesin kanıt olarak işaretlenmedi."
                        if language == "tr"
                        else "Video or speaker assertion lacks independent statistical corroboration."
                    )
                    rationale = f"{rationale} {v_err}".strip()
                    missing_info = missing_info or v_err
                    guardrail_notes.append(v_err)

            # C2: Paydasız ve popülasyonsuz yüzde genellemesi
            if verdict == VerdictStatus.SUPPORTED:
                pct_err = _detect_undefined_percentage_generalization(
                    claim.statement, all_quote_text, all_chunk_text
                )
                if pct_err:
                    verdict = VerdictStatus.INSUFFICIENT
                    rationale = f"{rationale} {pct_err}".strip()
                    missing_info = missing_info or pct_err
                    guardrail_notes.append(pct_err)

    elif verdict == VerdictStatus.CONTRADICTED:
        contra = [
            v
            for v in valid_items
            if v.role in (EvidenceRole.CONTRADICTING, EvidenceRole.CONFLICTING)
        ]
        if not contra:
            verdict = VerdictStatus.INSUFFICIENT
            extra = (
                "Programatik kanıt denetimi: Karşı iddiayı doğrulayan birebir alıntı bulunamadığından karar 'Kanıt yetersiz' olarak güncellendi."
                if language == "tr"
                else "Programmatic guardrail: Downgraded to 'insufficient' because no verbatim contradicting quote matched."
            )
            rationale = f"{rationale} {extra}".strip()
            guardrail_notes.append(extra)

    elif verdict == VerdictStatus.CONFLICTING:
        if len(independent_ids) < 2:
            verdict = VerdictStatus.INSUFFICIENT
            extra = (
                "Programatik kanıt denetimi: Çelişki kararı için en az iki bağımsız kaynak gerekir; kopya veya tek kaynak nedeniyle karar 'Kanıt yetersiz' olarak güncellendi."
                if language == "tr"
                else "Programmatic guardrail: 'Conflicting' requires at least two independent sources; duplicate or single source downgraded to 'insufficient'."
            )
            rationale = f"{rationale} {extra}".strip()
            missing_info = missing_info or (
                "Bağımsız ikinci bir ölçüm veya birincil kaynak eksik."
                if language == "tr"
                else "Second independent measurement or primary source missing."
            )
            guardrail_notes.append(extra)

    # Tahmin/olasılık bildiren iddia (kaynak da öyle söylese bile) doğrulanmış olgu olarak sunulmaz
    if verdict == VerdictStatus.SUPPORTED and is_speculative(claim.statement):
        verdict = VerdictStatus.INSUFFICIENT
        note = ("Programatik kanıt denetimi: İddia tahmin/olasılık bildiriyor (ör. 'olabilir', 'may have'); "
                "ölçülmüş bir olgu olmadığı için 'Kanıt yetersiz' olarak işaretlendi."
                if language == "tr" else
                "Programmatic check: the claim states a possibility or estimate (e.g. 'may have'); "
                "it is not a measured fact and is marked insufficient.")
        guardrail_notes.append(note)
        rationale = f"{rationale} {note}".strip()
        missing_info = missing_info or ("Doğrudan ölçüm veya resmî kayıt gerekli." if language == "tr"
                                        else "A direct measurement or official record is needed.")

    if verdict == VerdictStatus.SUPPORTED and supporting_items and all(
        _historical_measurement_only(claim.statement, item.quote, chunks_by_id[item.chunk_id].excerpt_text)
        for item in supporting_items
    ):
        verdict = VerdictStatus.INSUFFICIENT
        missing_info = (
            "Alıntı yapının geçmişteki ölçüsünü bildiriyor. Güncel ölçüm için ayrı bir kaynak gerekli."
            if language == "tr" else
            "The excerpt describes a historical dimension. A current measurement is needed."
        )
        rationale = missing_info
        guardrail_notes.append(missing_info)

    # A source that gives only the measurement cannot corroborate its date.
    # Keep partial quotes as context, without counting them as independent proof.
    if verdict == VerdictStatus.SUPPORTED and _HISTORICAL_YEAR.search(claim.statement):
        numbers = _claim_numbers(claim.statement)
        if len(numbers) >= 2:
            for item in supporting_items:
                if not numbers <= _claim_numbers(item.quote):
                    item.role = EvidenceRole.CONTEXT
            complete = [item.source_id for item in supporting_items if item.role == EvidenceRole.SUPPORTING]
            independent_ids = get_independent_source_ids(complete, sources_by_id)
            independent_count = len(independent_ids)
            if not independent_count or (
                independent_count == 1
                and sources_by_id[independent_ids[0]].source_type == SourceType.NEWS_BLOG_OPINION
            ):
                verdict = VerdictStatus.INSUFFICIENT
                missing_info = (
                    "Yılı ve sayısal değerleri birlikte destekleyen bağımsız kanıt gerekli."
                    if language == "tr" else
                    "Independent evidence linking the year and the numerical values is required."
                )
                guardrail_notes.append(missing_info)
                rationale = missing_info

    single_source_warning: str | None = None
    if verdict == VerdictStatus.SUPPORTED and independent_count == 1:
        single_source_warning = (
            "Tek bağımsız kaynağa dayanmaktadır; ikinci bağımsız doğrulama henüz eklenmemiştir."
            if language == "tr"
            else "Supported by a single independent source; independent corroboration is not yet available."
        )

    return VerificationRecord(
        claim_id=claim.claim_id,
        round_no=round_no,
        verdict=verdict,
        rationale=rationale,
        missing_info=missing_info,
        follow_up_query=raw_verification.follow_up_query,
        evidence_items=valid_items,
        is_final=True,
        causation_warning=raw_verification.causation_warning,
        guardrail_notes=guardrail_notes,
        claim_nature=claim_nature,
        numeric_context=raw_verification.numeric_context,
        independent_support_count=independent_count,
        single_source_warning=single_source_warning,
    )


_SPECULATION_RE = re.compile(
    # Yalnızca olasılık bildiren ifadeler; 'yaklaşık' / 'tahmini 20.000' gibi ölçüm belirsizlikleri olgu sayılır
    r"\b(olabilir|olabileceği|olabileceğini|muhtemelen|sanılıyor|iddia\s+ediliyor|söyleniyor|"
    r"may\s+have|might|could\s+have|possibly|probably|reportedly|allegedly)\b",
    re.IGNORECASE,
)
_SPECULATION_SUFFIX_RE = re.compile(r"\w+(mış|miş|muş|müş)\s+olabilir\b", re.IGNORECASE)


def is_question_statement(statement: str) -> bool:
    """Soru cümlesi bir bulgu değildir: küçük modeller alt soruları iddia olarak döndürebiliyor
    (canlı koşu: "Is the length of the Amazon River 6,992 kilometers?")."""
    return (statement or "").strip().strip("\"'”’»)").endswith(("?", "？"))


def is_speculative(statement: str) -> bool:
    """İddia bir olasılık/tahmin mi bildiriyor? ('iki katına çıkmış olabilir', 'may have doubled')."""
    text = statement or ""
    return bool(_SPECULATION_RE.search(text) or _SPECULATION_SUFFIX_RE.search(text))


# --- Kaynaklar arası çelişki tespiti (deterministik) ---------------------------------------------

_CLAIM_NUMBER_RE = re.compile(r"\d[\d.,]*\d|\d")
_CAPITAL_WORD_RE = re.compile(r"\b[A-ZÇĞİÖŞÜ][\w'’-]+", flags=re.UNICODE)


def _claim_numbers(text: str) -> set[str]:
    """İddiadaki sayıları biçimden bağımsız anahtarlara çevirir (6.400 = 6,400 = 6400; 829,8 = 829.8)."""
    out: set[str] = set()
    for raw in _CLAIM_NUMBER_RE.findall(text or ""):
        digits = re.sub(r"[.,]", "", raw).lstrip("0") or "0"
        out.add(digits)
    return out


def _entity_words(text: str) -> set[str]:
    """Cümle başı dışındaki büyük harfli sözcükler (özel adlar): farklı varlıkları ayırt etmek için."""
    words = _CAPITAL_WORD_RE.findall(text or "")
    first = (text or "").strip().split(" ", 1)[0]
    # Türkçe kesme işaretli ekler aynı varlığı farklılaştırmasın: MW'dır = MW'tı = MW, Türkiye'nin = Türkiye
    return {_fold_tr_ascii(re.split(r"['’]", w)[0])[:5] for w in words if w != first}


_UNIT_AFTER_RE = re.compile(r"(\d[\d.,]*\d|\d)\s*(%|[^\W\d_]+)", flags=re.UNICODE)


def _number_kinds(text: str, numbers: set[str]) -> set[str]:
    """Verilen sayıların türü: 'year' (1000-2100 arası yalın dört basamak) ya da hemen ardından gelen birim."""
    kinds: set[str] = set()
    units = {re.sub(r"[.,]", "", raw).lstrip("0") or "0": unit for raw, unit in _UNIT_AFTER_RE.findall(text or "")}
    for raw in _CLAIM_NUMBER_RE.findall(text or ""):
        key = re.sub(r"[.,]", "", raw).lstrip("0") or "0"
        if key not in numbers:
            continue
        unit = _fold_tr_ascii(units.get(key, ""))[:3]
        if re.fullmatch(r"\d{4}", raw) and 1000 <= int(raw) <= 2100 and unit in ("", "yil", "yea", "te", "de", "da", "ta"):
            kinds.add("year")
        else:
            kinds.add(unit or "num")
    return kinds


def _topic_tokens(text: str) -> set[str]:
    return {t for t in _content_tokens(text) if not t.isdigit()}


def find_cross_source_conflicts(
    claims: list[ClaimRecord],
    verifications: list[VerificationRecord],
    sources_by_id: dict[str, SourceRecord],
    min_overlap: float = 0.6,
) -> list[tuple[str, str]]:
    """Bağımsız kaynaklardan gelen, aynı konuda fakat farklı sayısal değer bildiren iddia çiftlerini bulur.

    Küçük modellerin denetçisi her iddiayı yalnızca kendi kaynağıyla karşılaştırdığından, iki kaynağın
    aynı ölçüm için farklı değer vermesi (ör. 828 m / 829,8 m) gözden kaçabilir. Burada yalnızca
    'supported' kararları karşılaştırılır; bir çiftin çelişkili sayılması için:
    - kaynaklar farklı ve birbirinin kopyası olmamalı,
    - iki iddianın sayı dışı konu sözcükleri büyük ölçüde örtüşmeli (örtüşme katsayısı ≥ min_overlap),
    - özel adlar iki tarafta da farklılaşmamalı (farklı köprüler/kişiler çelişki değildir),
    - ortak olmayan sayılar iki tarafta da bulunmalı (aynı nicelik için farklı değer).
    """
    final = {v.claim_id: v for v in verifications if v.is_final and v.verdict == VerdictStatus.SUPPORTED}
    candidates = [c for c in claims if c.claim_id in final]
    pairs: list[tuple[str, str]] = []
    for i, a in enumerate(candidates):
        for b in candidates[i + 1:]:
            if a.initial_source_id == b.initial_source_id:
                continue
            if len(get_independent_source_ids([a.initial_source_id, b.initial_source_id], sources_by_id)) < 2:
                continue
            na, nb = _claim_numbers(a.statement), _claim_numbers(b.statement)
            common = na & nb
            if not (na - common) or not (nb - common):
                continue
            ta, tb = _topic_tokens(a.statement), _topic_tokens(b.statement)
            if not ta or not tb or len(ta & tb) / min(len(ta), len(tb)) < min_overlap:
                continue
            ea, eb = _entity_words(a.statement), _entity_words(b.statement)
            if (ea - eb) and (eb - ea):
                continue
            # Ortak özne (ör. "Eyfel Kulesi") tek başına yetmez: ölçülen şey (yüklem) de örtüşmeli. Canlı koşu:
            # "1887'de başladı", "324 metredir" ve "1889'da Dünya Fuarı için inşa edildi" yalnızca özne ortak
            # olduğu için çelişki sayılıyordu.
            capitals = {_fold_tr_ascii(re.split(r"['’]", w)[0])[:5]
                        for w in _CAPITAL_WORD_RE.findall(f"{a.statement} {b.statement}")}
            subject = {t for t in ta & tb if t[:5] in capitals}
            pa, pb = ta - subject, tb - subject
            if not pa or not pb or len(pa & pb) / min(len(pa), len(pb)) < 0.5:
                continue
            # Farklı türden sayılar (yıl ↔ metre), açıkça farklı metrikler (soket ↔ istasyon) ve başlangıç ↔ bitiş
            # yılları ("1944 yılında başladı" ↔ "1953 yılında tamamlandı") aynı niceliğin çelişen değeri değildir.
            if not (_number_kinds(a.statement, na - common) & _number_kinds(b.statement, nb - common)):
                continue
            fa, fb = _fold_tr_ascii(a.statement), _fold_tr_ascii(b.statement)
            if ("soket" in fa) != ("soket" in fb) and ("istasyon" in fa or "istasyon" in fb):
                continue
            has_start_a = bool(re.search(r"\b(?:basla\w*|temel\w*|began|started|commenced)\b", fa))
            has_start_b = bool(re.search(r"\b(?:basla\w*|temel\w*|began|started|commenced)\b", fb))
            has_end_a = bool(re.search(r"\b(?:tamamlan\w*|bit\w*|acil\w*|completed|finished|opened)\b", fa))
            has_end_b = bool(re.search(r"\b(?:tamamlan\w*|bit\w*|acil\w*|completed|finished|opened)\b", fb))
            if (has_start_a and has_end_b and not has_end_a and not has_start_b) or (
                has_end_a and has_start_b and not has_start_a and not has_end_b
            ):
                continue
            # Ortak konu her iki alıntıda da geçmeli: küçük model başka bir varlığın değerini (ör. "bu devasa
            # resif 1.000 km'den uzun") "Amazon Nehri" iddiası olarak yazdığında sahte çelişki oluşmasın.
            shared = ta & tb
            if not all(
                len(shared & _topic_tokens(q)) * 2 >= len(shared) for q in (a.initial_quote, b.initial_quote)
            ):
                continue
            pairs.append((a.claim_id, b.claim_id))
    return pairs


def apply_cross_source_conflicts(
    claims: list[ClaimRecord],
    verifications: list[VerificationRecord],
    sources_by_id: dict[str, SourceRecord],
    language: str,
) -> tuple[list[VerificationRecord], list[tuple[str, str]]]:
    """Bulunan çiftlerin kararlarını 'conflicting' yapar ve karşı tarafın alıntısını kanıt olarak ekler."""
    pairs = find_cross_source_conflicts(claims, verifications, sources_by_id)
    if not pairs:
        return verifications, []
    claims_by_id = {c.claim_id: c for c in claims}
    partner: dict[str, list[str]] = {}
    for a, b in pairs:
        partner.setdefault(a, []).append(b)
        partner.setdefault(b, []).append(a)
    updated: list[VerificationRecord] = []
    for v in verifications:
        if not v.is_final or v.claim_id not in partner:
            updated.append(v)
            continue
        others = [claims_by_id[o] for o in partner[v.claim_id]]
        extra = [
            VerdictEvidenceItem(source_id=o.initial_source_id, chunk_id=o.initial_chunk_id,
                                quote=o.initial_quote, role=EvidenceRole.CONFLICTING)
            for o in others
        ]
        values = "; ".join(f"[{o.initial_source_id}] {o.statement}" for o in others)
        note = (f"Bağımsız başka bir kaynak aynı konuda farklı değer bildiriyor: {values}"
                if language == "tr" else f"Another independent source reports a different value: {values}")
        updated.append(v.model_copy(update={
            "verdict": VerdictStatus.CONFLICTING,
            "rationale": f"{v.rationale} {note}".strip(),
            "evidence_items": [*v.evidence_items, *extra],
            "guardrail_notes": [*v.guardrail_notes, "cross_source_conflict"],
        }))
    return updated, pairs


# --- Alıntı sabitleme ve ön-denetim ---------------------------------------------------------------

def _sentences(text: str) -> list[str]:
    """Metni cümlelere böler; ondalık/binlik ayraçlı sayılar (6.400, 829.8) bölünmez."""
    parts: list[str] = []
    buf = ""
    for i, ch in enumerate(text):
        buf += ch
        nxt = text[i + 1] if i + 1 < len(text) else ""
        prev = text[i - 1] if i > 0 else ""
        if ch in ".!?;\n" and not (ch in ".," and prev.isdigit() and nxt.isdigit()):
            if buf.strip():
                parts.append(buf.strip())
            buf = ""
    if buf.strip():
        parts.append(buf.strip())
    return parts


def anchor_quote(quote: str, statement: str, chunk_text: str, min_overlap: float = 0.5) -> str | None:
    """Alıntı parçada birebir yoksa, aynı sayıları ve sözcüklerin çoğunu içeren GERÇEK kaynak cümlesini döndürür.

    Küçük modeller birleşik bir cümleyi (ör. "A 1973'te, B 1988'de ... açıldı") iddialara bölerken alıntıyı da
    yeniden yazabiliyor. Burada uydurma yapılmaz: dönen metin her zaman parçanın kendi cümlesidir; uygun
    cümle yoksa None döner ve iddia birebir alıntı denetiminden geçemez (mevcut davranış).
    """
    norm_chunk = normalize_whitespace_nfc(chunk_text)
    norm_quote = normalize_whitespace_nfc(quote)
    if norm_quote and norm_quote in norm_chunk:
        return norm_quote
    target_numbers = _claim_numbers(norm_quote) or _claim_numbers(statement)
    target_tokens = _topic_tokens(norm_quote) or _topic_tokens(statement)
    if not target_tokens:
        return None
    best, best_score = None, 0.0
    for sentence in _sentences(norm_chunk):
        if target_numbers and not target_numbers <= _claim_numbers(sentence):
            continue
        overlap = len(target_tokens & _topic_tokens(sentence)) / len(target_tokens)
        if overlap > best_score:
            best, best_score = sentence, overlap
    return best if best is not None and best_score >= min_overlap else None


def find_supporting_sentence(statement: str, chunks: list[EvidenceChunk],
                             min_overlap: float = 0.5) -> tuple[EvidenceChunk, str] | None:
    """Kaynağı belirtilmemiş bir iddia için, tüm sayılarını ve sözcüklerinin çoğunu içeren GERÇEK cümleyi bulur."""
    numbers = _claim_numbers(statement)
    tokens = _topic_tokens(statement)
    if not tokens:
        return None
    best: tuple[EvidenceChunk, str] | None = None
    best_score = 0.0
    for chunk in chunks:
        for sentence in _sentences(normalize_whitespace_nfc(chunk.excerpt_text)):
            if numbers and not numbers <= _claim_numbers(sentence):
                continue
            score = len(tokens & _topic_tokens(sentence)) / len(tokens)
            if score > best_score:
                best, best_score = (chunk, sentence), score
    return best if best is not None and best_score >= min_overlap else None


def quote_prechecks_support(statement: str, quote: str, chunk_text: str, allow_non_numeric: bool = False) -> bool:
    """Birebir alıntı parçada var ve iddianın tüm sayıları alıntıda geçiyor mu? (ikinci görüş tetikleyicisi)

    ``allow_non_numeric``: sayı içermeyen iddialar için de ikinci görüş istenir (ör. Türkçe iddia, İngilizce
    alıntı: aynı dilli birebir aktarımlar zaten programatik eşleşmeyle değerlendirilir).
    """
    norm_quote = normalize_whitespace_nfc(quote)
    if not norm_quote or norm_quote not in normalize_whitespace_nfc(chunk_text):
        return False
    numbers = _claim_numbers(statement)
    return (bool(numbers) or allow_non_numeric) and numbers <= _claim_numbers(norm_quote)


# --- İddia metni kalitesi ve birebir aktarım denetimi ---------------------------------------------

_APOS_SPLIT_RE = re.compile(r"['’]")
_NEGATION_PREFIXES = ("degil", "not", "never", "without", "cannot", "neither", "nor", "none", "hic", "asla")
_NEGATION_WORDS = {"yok", "no", "n't"}
_TR_MARKERS_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_TR_COMMON = {"ve", "bir", "bu", "için", "ile", "olarak", "olan", "değil", "daha", "çok", "gibi", "da", "de"}
_EN_COMMON = {"the", "and", "of", "is", "does", "not", "excerpt", "chunk", "claim", "provide", "that", "this", "with"}


def _full_words(text: str) -> list[str]:
    """Kesme işaretli ekleri atılmış, katlanmış tam sözcükler (Türkiye'nin → turkiye)."""
    words = re.findall(r"[\w'’]+", unicodedata.normalize("NFC", text or ""))
    return [_fold_tr_ascii(_APOS_SPLIT_RE.split(w)[0]) for w in words]


def _content_full_words(text: str) -> list[str]:
    return [w for w in _full_words(text) if len(w) >= 3 and w not in _STOPWORDS and not w.isdigit()]


def _has_negation(text: str) -> bool:
    words = _full_words(text)
    return any(w in _NEGATION_WORDS or w.startswith(_NEGATION_PREFIXES) for w in words) or "n't" in (text or "")


def looks_turkish(text: str) -> bool:
    """Kaba dil tahmini: Türkçe harf veya sık Türkçe sözcük var ve İngilizce işaretler baskın değil."""
    t = text or ""
    words = {w.lower() for w in re.findall(r"\w+", t)}
    tr_hits = len(words & _TR_COMMON) + (2 if _TR_MARKERS_RE.search(t) else 0)
    en_hits = len(words & _EN_COMMON)
    return tr_hits > 0 and tr_hits >= en_hits


def statement_quote_coverage(statement: str, quote: str) -> float:
    """İddianın içerik sözcüklerinin ne kadarı alıntıda aynen geçiyor (0-1)."""
    s_words = _content_full_words(statement)
    if not s_words:
        return 0.0
    q_words = set(_full_words(quote))
    return sum(1 for w in s_words if w in q_words) / len(s_words)


def statement_mirrors_quote(statement: str, quote: str, chunk_text: str, min_coverage: float = 0.85) -> bool:
    """İddia, parçada birebir bulunan alıntının sadık bir aktarımı mı?

    Koşullar: alıntı parçada birebir geçer; iddia sözcüklerinin en az ``min_coverage`` kadarı alıntıda aynen
    bulunur; iddiadaki tüm sayılar alıntıda vardır; olumsuzluk iki tarafta da aynıdır (alıntı 'değildir'
    derken iddia olumlu olamaz); iddia soru veya tahmin değildir. Çeviri (farklı dil) bu kurala girmez.
    """
    norm_quote = normalize_whitespace_nfc(quote)
    if not norm_quote or norm_quote not in normalize_whitespace_nfc(chunk_text):
        return False
    if is_question_statement(statement) or is_speculative(statement):
        return False
    if not _claim_numbers(statement) <= _claim_numbers(norm_quote):
        return False
    if _has_negation(statement) != _has_negation(norm_quote):
        return False
    return statement_quote_coverage(statement, norm_quote) >= min_coverage


def question_frame_leak(statement: str, quote: str, question: str, min_words: int = 3, min_ratio: float = 0.3) -> bool:
    """İddia, alıntıda olmayan fakat soruda geçen sözcüklerle şişirilmiş mi?

    Canlı koşu: alıntı yalnızca "beyaz kutu damıtma eğitim şeffaflığını artırır" derken iddia
    "Küçük dil modellerinin (SLM) bilgi damıtma … büyük modellere yakın akıl yürütme performansı göstermesi için,
    eğitim şeffaflığını artırır" oldu: soru cümlesi iddiaya yapıştırılmış ve kaynağın söylemediği bir bağ kurulmuş.
    """
    s_words = _content_full_words(statement)
    if not s_words or not question:
        return False
    q_prefixes = {w[:5] for w in _content_full_words(quote)}
    question_prefixes = {w[:5] for w in _content_full_words(question)}
    leaked = {w for w in s_words if w[:5] not in q_prefixes and w[:5] in question_prefixes}
    return len(leaked) >= min_words + 1 or (
        len(leaked) >= min_words and len(leaked) / len(set(s_words)) >= min_ratio
    )


def statement_prefix_coverage(statement: str, quote: str) -> float:
    """İddia sözcüklerinin (5 harflik kökle) alıntıda geçme oranı: aynı dilde serbest aktarımı da tanır."""
    s_words = _content_full_words(statement)
    if not s_words:
        return 0.0
    q_prefixes = {w[:5] for w in _content_full_words(quote)}
    return sum(1 for w in s_words if w[:5] in q_prefixes) / len(s_words)


def echoes_sub_question(statement: str, quote: str, sub_question_texts: list[str], min_overlap: float = 0.7) -> bool:
    """İddia bir alt sorunun yeniden yazımı mı (ör. "SLM'de bilgi damıtmanın teorik sınırlarının incelenmesi.")?"""
    s_prefixes = {w[:5] for w in _content_full_words(statement)}
    if not s_prefixes:
        return False
    # Alıntıdaki bir değeri veren iddia bir yanıttır, alt sorunun tekrarı değildir
    # (K12 R23: "Everest Dağı'nın güncel yüksekliği 8848,86 metre").
    numbers = _claim_numbers(statement)
    if numbers and numbers <= _claim_numbers(quote):
        return False
    if statement_prefix_coverage(statement, quote) >= 0.5:
        return False
    for text in sub_question_texts:
        sq_prefixes = {w[:5] for w in _content_full_words(text)}
        if sq_prefixes and len(s_prefixes & sq_prefixes) / len(s_prefixes) >= min_overlap:
            return True
    return False


def quote_as_statement(quote: str) -> str | None:
    """Alıntı tek başına anlaşılır bir cümleyse iddia metni olarak kullanılabilir biçime getirir; değilse None."""
    text = normalize_whitespace_nfc(quote).lstrip("*-•#> ").strip()
    if "|" in text or len(text.split()) < 6:
        return None
    text = text.rstrip(" ,;:")
    return text if text.endswith((".", "!", "…")) else f"{text}."


_RATIONALE_TEMPLATES = {
    "supported": "Kaynak alıntısı iddiayı doğrudan destekliyor.",
    "insufficient": "Kaynak alıntısı iddiayı doğrulamak için yeterli değil.",
    "irrelevant": "Kaynak alıntısı iddiayla veya araştırma sorusuyla doğrudan ilgili değil.",
    "contradicted": "Kaynak alıntısı iddiadan farklı bir değer veya sonuç bildiriyor.",
    "conflicting": "Bağımsız kaynaklar bu konuda farklı değerler bildiriyor.",
}


def localized_rationale(rationale: str, verdict: VerdictStatus, language: str) -> str:
    """Türkçe raporda başka dilde yazılmış model gerekçesini karara uygun Türkçe gerekçeyle değiştirir.

    Küçük modeller dil talimatına rağmen İngilizce, hatta Endonezce ("menunjukkan bahwa") gerekçe yazabiliyor.
    Gerekçenin içeriği uydurulmaz: yalnızca kararın kendisini açıklayan sabit bir cümle kullanılır.
    """
    if language != "tr" or not (rationale or "").strip() or looks_turkish(rationale):
        return rationale
    return _RATIONALE_TEMPLATES.get(verdict.value, rationale)


# --- Model yazımı kısa yanıtın kanıta bağlılık denetimi ---------------------------------------------

_CITE_RE = re.compile(r"\[(S\d+)\]")
_INSUFFICIENCY_RE = re.compile(
    r"(yeterli|bulunamad|doğrulanamad|dogrulanamad|kanıt yok|kanit yok|belirsiz|kapsam(?:ı|i)? dışı|"
    r"insufficient|not found|could not be verified|no verified|unclear)",
    re.IGNORECASE,
)


_TRAILING_CITES_RE = re.compile(r"([.!?])\s*((?:\[S\d+\][\s;,]*)+)")


def _answer_sentences(text: str) -> list[str]:
    # Noktadan sonra yazılan atıfları cümleye bağla: "… değildir. [S1]" → "… değildir [S1]."
    norm = _TRAILING_CITES_RE.sub(lambda m: " " + " ".join(f"[{c}]" for c in _CITE_RE.findall(m.group(2))) + m.group(1) + " ",
                                  normalize_whitespace_nfc(text or ""))
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZÇĞİÖŞÜ\"'(])", norm.strip())
    return [p.strip() for p in parts if p.strip()]


def validate_grounded_answer(
    answer: str,
    evidence_by_source: dict[str, str],
    min_word_coverage: float = 0.6,
    language: str | None = None,
) -> tuple[str, list[str]]:
    """Model yazımı kısa yanıtın yalnızca kanıta dayanan cümlelerini bırakır.

    ``evidence_by_source``: destekli bulgusu olan her kaynak kimliği için o kaynağa dayanan iddia metinleri ve
    alıntılar. Bir cümle şu koşullarla kalır: en az bir geçerli [S#] atfı vardır ve atıfların hepsi bu
    sözlüktedir; cümledeki tüm sayılar atıf verilen kaynakların kanıt metninde geçer; içerik sözcüklerinin en az
    ``min_word_coverage`` kadarı bu kanıt metninde bulunur; ``language`` verilirse cümle o dilde yazılmıştır.
    Atıfsız cümle yalnızca kanıtın yetersiz olduğunu söylüyor ve sayı içermiyorsa kalır.
    Dönüş: (kalan metin, reddedilen cümleler).
    """
    kept: list[str] = []
    rejected: list[str] = []
    for sentence in _answer_sentences(answer):
        cites = _CITE_RE.findall(sentence)
        body = _CITE_RE.sub(" ", sentence)
        numbers = _claim_numbers(body)
        if language in ("tr", "en") and looks_turkish(body) != (language == "tr"):
            # Rapor dilinde olmayan cümle (canlı koşu: Türkçe raporda İngilizce model cümlesi)
            rejected.append(sentence)
            continue
        if not cites:
            if not numbers and _INSUFFICIENCY_RE.search(body):
                kept.append(sentence)
            else:
                rejected.append(sentence)
            continue
        if any(sid not in evidence_by_source for sid in cites):
            rejected.append(sentence)
            continue
        evidence = " ".join(evidence_by_source[sid] for sid in dict.fromkeys(cites))
        if not numbers <= _claim_numbers(evidence):
            rejected.append(sentence)
            continue
        words = _content_full_words(body)
        evidence_prefixes = {w[:5] for w in _content_full_words(evidence)}
        coverage = (sum(1 for w in words if w[:5] in evidence_prefixes) / len(words)) if words else 0.0
        if coverage < min_word_coverage:
            rejected.append(sentence)
            continue
        kept.append(sentence)
    return " ".join(kept), rejected


_ACRONYM_TOKEN_RE = re.compile(r"\b[A-Z][A-Z0-9]{1,7}s?\b")


def faithful_translation(original: str, translated: str, language: str) -> str | None:
    """Çeviri sayıları ve kısaltmaları aynen koruyor ve hedef dilde mi? Değilse None (özgün metin kalır)."""
    if not translated.strip():
        return None
    if _claim_numbers(original) != _claim_numbers(translated):
        return None
    acronyms = {a.rstrip("s") for a in _ACRONYM_TOKEN_RE.findall(original)}
    if not acronyms <= {a.rstrip("s") for a in _ACRONYM_TOKEN_RE.findall(translated)}:
        return None
    if language == "tr" and not looks_turkish(translated):
        return None
    if is_speculative(original) != is_speculative(translated) and language == "en":
        return None
    return normalize_whitespace_nfc(translated)
