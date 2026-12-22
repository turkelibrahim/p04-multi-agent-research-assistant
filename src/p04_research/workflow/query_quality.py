"""Arama sorgusu kalitesi: konu çapası, kısaltma açılımı ve görev/dolgu ifadesi temizliği.

Küçük planlayıcı modeller alt soruların arama amacını ("Faktörler hakkında araştırmalar yapmak") ya da
kısaltmayı yalnız başına ("SLM'de bilgi damıtma") sorgu olarak üretebiliyor. Canlı koşularda bu sorgular
SPSS faktör analizi, organ bağışı ve "Seçici Lazer Ergitme (SLM)" gibi tamamen ilgisiz kaynaklar getirdi.
Buradaki kurallar yeni bilgi uydurmaz: sorguya yalnızca kullanıcının sorusunda geçen sözcükler eklenir.
"""

from __future__ import annotations

import re

from p04_research.verification_rules import extract_topic, normalize_whitespace_nfc

_WORD_RE = re.compile(r"[\w'’-]+", re.UNICODE)
_ACRONYM_RE = re.compile(r"^[A-ZÇĞİÖŞÜ]{2,8}s?$")
# "Küçük dil modellerinin (SLM)" / "SLM (küçük dil modelleri)"
_PAREN_RE = re.compile(r"([^()]{3,80}?)\s*\(\s*([^()]{2,80}?)\s*\)")
_URL_IN_QUESTION_RE = re.compile(r"https?://([^\s/]+)(/[^\s?#]*)?(?:\?[^\s#]*)?(?:#[^\s]*)?", re.IGNORECASE)


def _replace_urls_with_handles(text: str) -> str:
    """Sorudaki ham URL'leri anlamlı varlık/kanal adına dönüştürür ('https://www.youtube.com/@OTOPARKCOM' → 'OTOPARKCOM youtube')."""
    def _repl(match: re.Match) -> str:
        host = (match.group(1) or "").lower().removeprefix("www.")
        path = (match.group(2) or "").strip("/")
        platform = host.split(".")[0] if host else ""
        segments = [
            seg.lstrip("@") for seg in path.split("/")
            if seg and seg.lower() not in ("c", "channel", "user", "watch", "shorts", "reels", "p")
        ]
        handle = " ".join(segments[:2]).replace("-", " ").replace("_", " ").strip()
        if handle and platform in ("youtube", "youtu", "instagram", "x", "twitter", "github", "linkedin", "tiktok"):
            return f"{handle} {platform}"
        if handle:
            return f"{handle} {host}"
        return host

    return _URL_IN_QUESTION_RE.sub(_repl, text or "")
_TR_ASCII = str.maketrans("çğıöşüâîûÇĞİÖŞÜÂÎÛ", "cgiosuaiuCGIOSUAIU")

# Sorgudan atılacak görev/dolgu ifadeleri (arama motoruna anlam katmaz, konu dışı eşleşme üretir)
_META_PHRASES = re.compile(
    r"\b(?:hakkında\s+)?(?:araştırma(?:lar)?(?:ı)?\s+yap(?:mak|ın|ma)?|araştırılması|araştırmak|"
    r"incelenmesi|incelemek|inceleyin|belirlenmesi|bilgisini\s+bulmak\s+için|bilgi\s+edinmek|"
    r"bulmak\s+için|ilişkiyi\s+araştırma|(?:hakkında\s+)?bilgi\s+toplama|hakkında\s+bilgi|"
    r"research\s+on|conduct\s+research|find\s+information\s+(?:about|on)|investigate|examine)\b",
    re.IGNORECASE,
)
# Konu çapası sayılmayacak genel sözcük kökleri (katlanmış, ASCII)
_GENERIC = (
    "insan", "human", "sagli", "health", "etki", "effect", "impact", "rol", "analiz", "analys", "study", "studi",
    "calism", "review", "incele", "degerlen", "evaluat", "assess", "yontem", "method", "uygula", "applica", "kullan",
    "overview", "genel", "turk", "verim", "yeni", "recent", "guncel", "nedir", "neler", "what", "how", "nasil",
    "hakk", "bilgi", "edin", "nere", "miyim", "misin", "arastir", "olabil", "about", "informat", "find", "konu",
    "topic", "temel", "sinir", "limit", "pratik", "practic", "teori", "theor", "faktor", "factor", "sonuc", "result",
    "goster", "belirle", "perform", "onund", "iliski", "relation", "arasind", "hangi", "which", "neden", "why",
    "kadar", "olan", "olarak", "icin", "gibi", "daha", "cok", "yakin", "farkl", "onem", "tarih", "veri", "data",
    "istatist", "statist", "yapmak", "sure", "zaman", "when", "where", "kim", "who", "kac", "many", "much",
    "https", "http", "www", "com", "org", "net", "youtube", "youtub", "kanal", "channel", "video", "sahib", "sahip",
    "uret", "cekiy",
)
_STOP = {"ve", "ile", "bir", "bu", "da", "de", "mi", "mı", "mu", "mü", "the", "and", "for", "with", "of", "in", "on"}


def _fold(word: str) -> str:
    return word.translate(_TR_ASCII).lower().replace("'", "").replace("’", "")


def _stem(word: str) -> str:
    base = re.split(r"['’]", word)[0]
    folded = _fold(base)
    return folded[:6] if len(folded) > 6 else folded


def _content_words(text: str) -> list[str]:
    return [w for w in _WORD_RE.findall(text or "") if len(w) >= 3 and w.lower() not in _STOP and not w.isdigit()]


def _is_generic(word: str) -> bool:
    folded = _fold(re.split(r"['’]", word)[0])
    return any(folded.startswith(g) for g in _GENERIC)


class QueryAnchor:
    """Bir araştırma sorusu için sorguları konuya bağlar."""

    def __init__(self, question: str, key_concepts: list[str] | None = None) -> None:
        self.question = normalize_whitespace_nfc(_replace_urls_with_handles(question or ""))
        self.acronyms = self._acronym_map(self.question)
        q_words = _content_words(self.question)
        for acr, exp in self.acronyms.items():
            q_words.append(acr)
            q_words.extend(_content_words(exp))
        self.specific = {_stem(w) for w in q_words if not _is_generic(w)}
        # Çapa: soruyla örtüşen ilk iki anahtar kavram; yoksa sorudaki ilk dört özgül sözcük
        concepts = [
            k.strip() for k in (key_concepts or [])
            if k and k.strip() and self._shares_specific(k)
        ]
        if concepts:
            self.anchor = " ".join(concepts[:2])
        else:
            words = [w for w in _content_words(extract_topic(self.question)) if not _is_generic(w)]
            self.anchor = " ".join(words[:4])
        self.anchor = self._expand_acronyms(self.anchor)

    @staticmethod
    def _acronym_map(question: str) -> dict[str, str]:
        lead_aux = {"how", "what", "why", "which", "where", "when", "does", "do", "did", "is", "are", "can", "could", "will", "should"}
        out: dict[str, str] = {}
        for left, inner in _PAREN_RE.findall(question):
            inner = inner.strip()
            left_words = [w for w in _WORD_RE.findall(left) if w.lower() not in lead_aux]
            if _ACRONYM_RE.match(inner) and left_words:
                # Kısaltmanın harf sayısı kadar soldaki sözcük (en az 2, en fazla 6)
                n = max(2, min(6, len(inner.rstrip("s"))))
                out[inner.rstrip("s")] = " ".join(left_words[-n:])
            else:
                inner_words = _WORD_RE.findall(inner)
                if left_words and _ACRONYM_RE.match(left_words[-1]) and len(inner_words) >= 2:
                    out[left_words[-1].rstrip("s")] = inner
        return out

    def _shares_specific(self, text: str) -> bool:
        return bool({_stem(w) for w in _content_words(text)} & self.specific)

    def is_anchored(self, query: str) -> bool:
        """Uzun sorularda tek ortak sözcük, konuyla bağlantı kurmak için yeterli değildir."""
        if not self.specific:
            return True
        overlap = {_stem(w) for w in _content_words(query)} & self.specific
        return len(overlap) >= min(2, len(self.specific))

    def _expand_acronyms(self, query: str) -> str:
        """Yalnız başına geçen kısaltmanın önüne sorudaki açılımını ekler ("SLM'de" → "küçük dil modelleri SLM'de")."""
        if not self.acronyms:
            return query
        folded_query = _fold(query)
        for acr, expansion in self.acronyms.items():
            if _fold(expansion).split()[0] in folded_query:
                continue
            pattern = re.compile(rf"(?<![\w]){re.escape(acr)}s?(?=['’]|\b)")
            if pattern.search(query):
                query = pattern.sub(lambda m, e=expansion: f"{e} {m.group(0)}", query, count=1)
        return query

    def clean(self, query: str) -> str:
        cleaned = _META_PHRASES.sub(" ", _replace_urls_with_handles(query or ""))
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.;:-?")
        return cleaned or (query or "").strip()

    def fix(self, query: str, max_len: int = 180) -> str:
        """Görev ifadesini temizler, kısaltmayı açar, konu çapası yoksa sorudaki konuyu ekler."""
        q = self._expand_acronyms(self.clean(query))
        if (not self.is_anchored(q) and self.anchor
                and not _fold(q).startswith(_fold(self.anchor))):
            q = f"{self.anchor} {q}".strip()
        return normalize_whitespace_nfc(q)[:max_len]

    def coverage(self, query: str) -> float:
        if not self.specific:
            return 1.0
        return len({_stem(w) for w in _content_words(query)} & self.specific) / len(self.specific)

    def english_terms_query(self) -> str | None:
        """Türkçe soruda parantez içindeki İngilizce terimler ve kısaltmalar (akademik API'ler için)."""
        terms: list[str] = []
        for left, inner in _PAREN_RE.findall(self.question):
            inner = inner.strip()
            if re.fullmatch(r"[A-Za-z][A-Za-z\s-]{3,60}", inner) and not _ACRONYM_RE.match(inner):
                terms.append(inner)
        if not terms:
            return None
        for acr in self.acronyms:
            terms.append(acr)
        return " ".join(dict.fromkeys(terms))[:180]


def anchored_queries(question: str, queries: list[str], key_concepts: list[str] | None, max_q: int) -> list[str]:
    """Planlayıcı sorgularını konuya bağlar; hiçbiri sorunun özünü kapsamıyorsa sorunun konusunu ekler."""
    anchor = QueryAnchor(question, key_concepts)
    fixed = [anchor.fix(q) for q in queries if q and q.strip()]
    fixed = list(dict.fromkeys(q for q in fixed if q))
    topic = anchor.fix(extract_topic(_replace_urls_with_handles(question)))
    # Sorunun kendisi (konusu) her zaman aranır: canlı koşuda 3B planlayıcı "istabul nerenin başkentidir" için
    # yalnızca "Türkiye'nin haritası" sorgusunu üretti ve asıl soru hiç aranmadı.
    if topic and not any(anchor.coverage(q) >= 0.8 for q in fixed):
        fixed = [topic, *fixed]
    return fixed[:max(1, max_q)] or [topic or question[:180]]
