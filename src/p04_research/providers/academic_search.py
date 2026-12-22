"""Akademik arama sağlayıcısı: arXiv, Semantic Scholar ve Crossref.

İlkeler
- Üst veriler (başlık, yazar, yıl, DOI, URL, özet) yalnızca API yanıtından alınır; hiçbir alan uydurulmaz.
  API bir alanı döndürmüyorsa alan boş kalır.
- Tam metne erişilemiyorsa içerik yalnızca özettir ve ``content_scope="abstract_only"`` ile işaretlenir.
  Özet de yoksa kaynak ``metadata_only`` olur ve kanıt olarak kullanılamaz.
- Her API için ayrı hız sınırlayıcı, 429/5xx'te sınırlı geri çekilmeli yeniden deneme ve
  zaman aşımı vardır. Bir API başarısız olursa diğerleriyle devam edilir; hepsi başarısızsa
  ``ProviderError`` yükseltilir.
- Aynı makale DOI veya normalize edilmiş başlık üzerinden birleştirilir.
"""

from __future__ import annotations

import re
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from urllib.parse import quote

import httpx

from p04_research.config import AppConfig
from p04_research.models import AcademicMetadata, EvidenceLevel, SourceType
from p04_research.providers.base import ProviderError, RawSearchItem, SearchResponse

ARXIV_API = "https://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"
CROSSREF_API = "https://api.crossref.org/works"
_ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
_DOI_RE = re.compile(r"^10\.\d{4,9}/[^\s\"<>]+$", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "into", "over", "what", "which", "how", "are",
    "bir", "ve", "ile", "için", "olan", "nedir", "nasıl", "hangi", "üzerine", "etkisi", "gibi", "veya",
    "study", "analysis", "using", "based", "approach", "paper", "research",
    # Alt soru/talimat kalıplarındaki genel sözcükler: konu sinyali taşımaz, ilgisiz makaleleri eşleştirir
    "identify", "common", "types", "type", "their", "effect", "effects", "impact", "impacts", "role", "evaluate",
    "examine", "describe", "explain", "compare", "recent", "does", "effective", "effectiveness", "show", "there",
    "about", "between", "also", "can", "use", "used", "new", "key", "main", "current", "evidence", "findings",
    "studies", "statistics", "results", "technical", "documentation", "specification", "data",
    "nelerdir", "neler", "olarak", "kadar", "arasındaki", "güncel", "veri", "istatistik", "sonuçları",
    "araştırma", "teknik", "dokümantasyon",
}
ALL_ACADEMIC_SOURCES = ("arxiv", "semantic_scholar", "crossref")


# --- Normalizasyon ve doğrulama -----------------------------------------------------


def normalize_doi(raw: str | None) -> str | None:
    """DOI'yi küçük harfli kanonik biçime getirir; geçersizse None döner (uydurma DOI kabul edilmez)."""
    if not raw:
        return None
    value = str(raw).strip()
    value = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^doi:\s*", "", value, flags=re.IGNORECASE).strip().rstrip(".")
    return value.lower() if _DOI_RE.match(value) else None


def is_valid_doi(raw: str | None) -> bool:
    return normalize_doi(raw) is not None


def normalize_title(title: str) -> str:
    """Tekrar tespiti için başlığı aksansız, noktalamasız ve küçük harfe indirger."""
    text = unicodedata.normalize("NFKD", title or "")
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = re.sub(r"[^a-z0-9ıüğşöç]+", " ", text)
    return _WS_RE.sub(" ", text).strip()


def _clean_text(text: str | None) -> str:
    """JATS/HTML etiketlerini temizler (Crossref özetleri <jats:p> içerir)."""
    if not text:
        return ""
    return _WS_RE.sub(" ", _TAG_RE.sub(" ", str(text))).strip()


def _stem(word: str) -> str:
    """Hafif kök: 'hallucinations'~'hallucination', 'retrieval'~'retrieve'; 'general' ile 'generation' ayrı kalır."""
    return word[:7] if len(word) > 7 else word.rstrip("s") if len(word) > 3 else word


def _terms(text: str) -> set[str]:
    words = re.findall(r"\w+", (text or "").lower())
    return {_stem(w) for w in words if len(w) >= 3 and w not in _STOP}


def relevance_details(query: str, title: str, abstract: str) -> tuple[float, int, int]:
    """(puan 0-1, eşleşen farklı sorgu terimi sayısı, sorgu terimi sayısı). Başlık eşleşmeleri iki kat sayılır."""
    q_terms = _terms(query)
    if not q_terms:
        return 0.0, 0, 0
    t_terms = _terms(title)
    a_terms = _terms(abstract)
    score = sum(2 if term in t_terms else (1 if term in a_terms else 0) for term in q_terms)
    matched = sum(1 for term in q_terms if term in t_terms or term in a_terms)
    return round(min(1.0, score / (2 * len(q_terms)) * 1.5), 3), matched, len(q_terms)


def topic_relevance(query: str, title: str, abstract: str) -> float:
    """Sorgu terimlerinin başlık+özette geçme oranı (0-1). Başlık eşleşmeleri iki kat sayılır."""
    return relevance_details(query, title, abstract)[0]


def _term_sequence(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"\w+", (text or "").lower()) if len(w) >= 3 and w not in _STOP]


def _shares_phrase(query: str, text: str) -> bool:
    """Sorgudaki ardışık iki terimden biri ('climate change', 'gene editing') metinde de ardışık geçiyor mu?"""
    q = _term_sequence(query)
    t = _term_sequence(text)
    t_pairs = set(zip(t, t[1:]))
    return any(pair in t_pairs for pair in zip(q, q[1:]))


# Konuyu tek başına belirlemeyen genel araştırma sözcükleri (kök önekleri). Canlı arama: "Mikroplastiklerin insan
# sağlığına etkileri" sorgusunda "Narın İnsan Sağlığına Etkileri" yalnızca bu sözcüklerle %75 kapsama alıyordu.
_GENERIC_TERM_PREFIXES = (
    "insan", "human", "sağlı", "sagli", "health", "etki", "effect", "impact", "role", "rol", "analiz", "analys",
    "study", "studi", "çalışm", "calism", "review", "incele", "değerlen", "degerlen", "evaluat", "assess",
    "yöntem", "yontem", "method", "uygula", "applica", "use", "kullan", "overview", "genel", "türk", "turk",
    "effic", "verim", "new", "yeni", "recent", "güncel", "guncel", "nedir", "nelerdir", "what", "how", "nasıl",
    # Soru/sohbet dolgu sözcükleri (canlı koşu: "…hakkında bilgi edinebilir miyim?" sorgusu COVID-19 aşısı ve
    # anestezi programı makalelerini yalnızca "hakkında bilgi" ile geçiriyordu)
    "hakk", "bilgi", "edin", "nere", "miyim", "mıyım", "misin", "mısın", "araştır", "arastir", "olabil",
    "bulunab", "about", "informat", "find", "can", "could", "would", "learn", "öğren", "ogren", "konu", "topic",
    # Kanal/platform/üretim soru sözcükleri (canlı koşu: "otopark.com youtube kanalı ne tür videolar çekiyor ve sahibi kimdir"
    # sorgusunda yalnızca "kanalı" üzerinden "TRT Çocuk Kanalında Yayınlanan..." makaleleri geçiyordu)
    "youtube", "kanal", "channel", "video", "sahib", "sahip", "kuruc", "owner", "founder", "üret", "uret",
    "çekiy", "cekiy", "sites", "websit", "kimdir",
)


def _is_generic(term: str) -> bool:
    return any(term.startswith(p) for p in _GENERIC_TERM_PREFIXES)


def _specific_terms_ok(query: str, title: str, abstract: str) -> bool:
    """Sorguda ayırt edici (genel olmayan) terim varsa makalede en az biri geçmelidir."""
    specific = {t for t in _terms(query) if not _is_generic(t)}
    if not specific:
        return True
    doc = _terms(title) | _terms(abstract)
    return bool(specific & doc)


def is_on_topic(query: str, title: str, abstract: str, min_relevance: float = 0.15,
                min_coverage: float = 0.6) -> bool:
    """Konu uygunluğu: puan eşiği + en az iki farklı sorgu terimi (tek terimli sorguda bir) eşleşmeli.

    Ayrıca iki genel kelimenin tesadüfi eşleşmesi ('change' + 'yield', 'editing' + 'gene') yetmez: makale ya
    sorgudaki ardışık bir terim çiftini (ifade) içermeli ya da sorgu terimlerinin en az ``min_coverage`` kadarını
    kapsamalı (kısa arama sorgularında %60; dolgu sözcükleri içeren uzun sorularda %50).
    """
    score, matched, total = relevance_details(query, title, abstract)
    if total == 0 or score < min_relevance or matched < min(2, total):
        return False
    if not _specific_terms_ok(query, title, abstract):
        return False
    return total <= 2 or matched / total >= min_coverage or _shares_phrase(query, f"{title}. {abstract}")


def academic_source_on_topic(question: str, queries: list[str], title: str, abstract: str) -> bool:
    """Akademik kaynak ana soruya YA DA onu bulan arama sorgularından birine konu olarak uygun mu?

    Türkçe soru + İngilizce makale durumunda soru terimleri eşleşmeyebilir; bu yüzden makaleyi bulan
    (genellikle İngilizce) sorgu da ölçüt kabul edilir. Hiçbirine uymayan makale rapora ve karşılaştırma
    tablosuna girmez.
    """
    if question and is_on_topic(question, title, abstract, min_coverage=0.5):
        return True
    return any(is_on_topic(q, title, abstract) for q in queries if q and q.strip())


# --- Veri modeli ---------------------------------------------------------------------


@dataclass(slots=True)
class AcademicPaper:
    title: str
    authors: list[str] = field(default_factory=list)
    year: int | None = None
    doi: str | None = None
    venue: str = ""
    abstract: str = ""
    url: str = ""
    pdf_url: str | None = None
    arxiv_id: str | None = None
    s2_paper_id: str | None = None
    citation_count: int | None = None
    is_preprint: bool = False
    found_in: list[str] = field(default_factory=list)
    full_text: str = ""

    @property
    def content_scope(self) -> str:
        if self.full_text:
            return "full_text"
        if self.abstract:
            return "abstract_only"
        return "metadata_only"

    def to_metadata(self) -> AcademicMetadata:
        return AcademicMetadata(
            title=self.title,
            authors=list(self.authors),
            year=self.year,
            doi=self.doi,
            venue=self.venue,
            abstract=self.abstract,
            url=self.url,
            pdf_url=self.pdf_url,
            arxiv_id=self.arxiv_id,
            s2_paper_id=self.s2_paper_id,
            citation_count=self.citation_count,
            content_scope=self.content_scope,
            found_in=list(self.found_in),
        )


def merge_papers(primary: AcademicPaper, other: AcademicPaper) -> AcademicPaper:
    """Aynı makalenin iki kaydını birleştirir; boş alanları diğer kayıttan doldurur, hiçbir alan üretmez."""
    primary.doi = primary.doi or other.doi
    primary.year = primary.year or other.year
    primary.venue = primary.venue or other.venue
    if len(other.abstract) > len(primary.abstract):
        primary.abstract = other.abstract
    primary.authors = primary.authors or other.authors
    primary.pdf_url = primary.pdf_url or other.pdf_url
    primary.arxiv_id = primary.arxiv_id or other.arxiv_id
    primary.s2_paper_id = primary.s2_paper_id or other.s2_paper_id
    if other.citation_count is not None:
        primary.citation_count = max(primary.citation_count or 0, other.citation_count)
    primary.full_text = primary.full_text or other.full_text
    # Hakemli kayıt (DOI'li dergi) ön baskıyla birleşirse yayın hakemli sayılır
    primary.is_preprint = primary.is_preprint and other.is_preprint
    primary.url = primary.url or other.url
    for name in other.found_in:
        if name not in primary.found_in:
            primary.found_in.append(name)
    return primary


def dedupe_papers(papers: list[AcademicPaper]) -> list[AcademicPaper]:
    """DOI veya normalize edilmiş başlık eşleşmesine göre tekrarları birleştirir (sıra korunur)."""
    result: list[AcademicPaper] = []
    by_doi: dict[str, AcademicPaper] = {}
    by_title: dict[str, AcademicPaper] = {}
    for paper in papers:
        doi = normalize_doi(paper.doi)
        paper.doi = doi
        title_key = normalize_title(paper.title)
        match = (by_doi.get(doi) if doi else None) or (by_title.get(title_key) if len(title_key) >= 12 else None)
        if match is not None:
            merge_papers(match, paper)
            if match.doi:
                by_doi[match.doi] = match
            continue
        result.append(paper)
        if doi:
            by_doi[doi] = paper
        if len(title_key) >= 12:
            by_title[title_key] = paper
    return result


def filter_papers(
    papers: list[AcademicPaper],
    query: str,
    year_from: int | None = None,
    year_to: int | None = None,
    min_relevance: float = 0.15,
) -> tuple[list[AcademicPaper], dict[str, int]]:
    """Yayın yılı ve konu uygunluğuna göre filtreler. Yılı bilinmeyen makale yıl filtresinde elenir."""
    kept: list[AcademicPaper] = []
    dropped = {"year": 0, "relevance": 0}
    for paper in papers:
        if year_from or year_to:
            if paper.year is None or (year_from and paper.year < year_from) or (year_to and paper.year > year_to):
                dropped["year"] += 1
                continue
        if not is_on_topic(query, paper.title, paper.abstract, min_relevance):
            dropped["relevance"] += 1
            continue
        kept.append(paper)
    return kept, dropped


# --- Hız sınırlama ve HTTP ---------------------------------------------------------------


class RateLimiter:
    """Aynı API'ye ardışık istekler arasında asgari bekleme uygular (iş parçacığı güvenli)."""

    def __init__(self, min_interval_sec: float) -> None:
        self.min_interval = min_interval_sec
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self, sleep: Callable[[float], None] = time.sleep) -> None:
        with self._lock:
            now = time.monotonic()
            delay = self._next_at - now
            self._next_at = max(now, self._next_at) + self.min_interval
        if delay > 0:
            sleep(delay)


class CircuitBreaker:
    """Art arda başarısız olan bir API'yi bir süre atlar; araştırma diğer API'lerle kesintisiz sürer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open_until: dict[str, float] = {}

    def open(self, api: str, seconds: float) -> None:
        with self._lock:
            self._open_until[api] = max(self._open_until.get(api, 0.0), time.monotonic() + seconds)

    def remaining(self, api: str) -> float:
        with self._lock:
            return max(0.0, self._open_until.get(api, 0.0) - time.monotonic())

    def reset(self) -> None:
        with self._lock:
            self._open_until.clear()


CIRCUIT = CircuitBreaker()
# Anahtarsız Semantic Scholar 429'u: yeniden deneme beklemesi yapılmaz, servis 5 dk atlanır
S2_KEYLESS_COOLDOWN_SEC = 300.0
FAILURE_COOLDOWN_SEC = 60.0

# Süreç genelinde paylaşılır: paralel ajanlar aynı API'yi birlikte sınırlar.
# arXiv kullanım koşulları 3 sn'de bir istek önerir; Semantic Scholar anahtarsız havuzu ~1 istek/sn.
_LIMITERS = {
    "arxiv": RateLimiter(3.0),
    "semantic_scholar": RateLimiter(1.1),
    "crossref": RateLimiter(0.5),
}


class AcademicSearchProvider:
    """Akademik araştırma ajanının arama sağlayıcısı (SearchProvider sözleşmesi)."""

    retry_delays: tuple[float, ...] = (2.0, 5.0)

    def __init__(
        self,
        config: AppConfig,
        http_client: httpx.Client | None = None,
        sources: tuple[str, ...] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._client = http_client
        self.sources = tuple(s for s in (sources or config.academic_sources) if s in ALL_ACADEMIC_SOURCES)
        self._sleep = sleep
        self.requests_sent = 0
        self._count_lock = threading.Lock()
        self.last_warnings: list[str] = []
        self.last_filter_stats: dict[str, int] = {}

    # -- HTTP --------------------------------------------------------------------------

    def _http(self) -> httpx.Client:
        if self._client is None:
            mailto = (self.config.crossref_mailto or "").strip()
            agent = "p04-research-assistant/0.7 (academic research tool"
            agent += f"; mailto:{mailto})" if mailto else ")"
            self._client = httpx.Client(
                timeout=float(self.config.search_timeout_sec),
                headers={"User-Agent": agent},
                follow_redirects=True,
            )
        return self._client

    def _get(self, api: str, url: str, **kwargs) -> httpx.Response:
        """Hız sınırına uyarak GET yapar; 429/5xx/zaman aşımında sınırlı sayıda yeniden dener."""
        attempts = 0
        while True:
            _LIMITERS[api].wait(self._sleep)
            # Kuyrukta beklerken başka bir ajan 429 almış olabilir.
            if api == "semantic_scholar" and CIRCUIT.remaining(api) > 0:
                raise ProviderError("rate_limit", "Semantic Scholar geçici olarak atlanıyor.", True)
            with self._count_lock:
                self.requests_sent += 1
            try:
                resp = self._http().get(url, **kwargs)
            except httpx.TimeoutException as exc:
                if attempts < len(self.retry_delays):
                    self._sleep(self.retry_delays[attempts])
                    attempts += 1
                    continue
                CIRCUIT.open(api, FAILURE_COOLDOWN_SEC)
                raise ProviderError("timeout", f"{api} zaman aşımına uğradı.", retryable=True) from exc
            except httpx.RequestError as exc:
                CIRCUIT.open(api, FAILURE_COOLDOWN_SEC)
                raise ProviderError("network_error", f"{api} servisine ulaşılamadı: {type(exc).__name__}", True) from exc
            if resp.status_code == 429 and api == "semantic_scholar":
                retry_after = resp.headers.get("retry-after", "").strip()
                if retry_after.isascii() and retry_after.isdigit() and float(retry_after) > 10:
                    cooldown = min(86400, float(retry_after))
                    CIRCUIT.open(api, cooldown)
                    raise ProviderError("rate_limit", f"Semantic Scholar HTTP 429: {cooldown:.0f} sn atlanıyor.", True)
            if resp.status_code == 429 and api == "semantic_scholar" and not self.config.semantic_scholar_api_key:
                CIRCUIT.open(api, S2_KEYLESS_COOLDOWN_SEC)
                raise ProviderError("rate_limit", "semantic_scholar HTTP 429 (anahtarsız istek sınırı); servis geçici olarak atlanıyor.", True)
            if resp.status_code == 429 or resp.status_code >= 500:
                if attempts < len(self.retry_delays):
                    retry_after = resp.headers.get("retry-after")
                    try:
                        delay = max(0.0, min(10.0, float(retry_after))) if retry_after else self.retry_delays[attempts]
                    except ValueError:
                        delay = self.retry_delays[attempts]
                    self._sleep(delay)
                    attempts += 1
                    continue
                kind = "rate_limit" if resp.status_code == 429 else "network_error"
                CIRCUIT.open(api, FAILURE_COOLDOWN_SEC)
                raise ProviderError(kind, f"{api} HTTP {resp.status_code} (istek sınırı / geçici hata).", True)
            if resp.status_code >= 400:
                raise ProviderError("api_error", f"{api} isteği reddedildi (HTTP {resp.status_code}).", False)
            return resp

    # -- arXiv -------------------------------------------------------------------------

    def search_arxiv(self, query: str, max_results: int) -> list[AcademicPaper]:
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) >= 3 and w not in _STOP][:6]
        terms = " AND ".join(f"all:{w}" for w in words) or f"all:{query[:100]}"
        resp = self._get(
            "arxiv", ARXIV_API,
            params={"search_query": terms, "start": 0, "max_results": max_results, "sortBy": "relevance"},
        )
        return parse_arxiv_feed(resp.text)

    # -- Semantic Scholar --------------------------------------------------------------

    def search_semantic_scholar(self, query: str, max_results: int) -> list[AcademicPaper]:
        headers = {}
        if self.config.semantic_scholar_api_key:
            headers["x-api-key"] = self.config.semantic_scholar_api_key
        resp = self._get(
            "semantic_scholar", S2_API,
            params={
                "query": query[:300], "limit": max_results,
                "fields": "title,authors,year,externalIds,venue,abstract,url,openAccessPdf,citationCount,publicationTypes",
            },
            headers=headers,
        )
        return parse_semantic_scholar(resp.json())

    # -- Crossref ----------------------------------------------------------------------

    def search_crossref(self, query: str, max_results: int) -> list[AcademicPaper]:
        params = {
            "query.bibliographic": query[:300], "rows": max_results,
            "select": "DOI,title,author,issued,container-title,abstract,URL,type,is-referenced-by-count",
        }
        if self.config.crossref_mailto:
            params["mailto"] = self.config.crossref_mailto
        resp = self._get("crossref", CROSSREF_API, params=params)
        return parse_crossref(resp.json())

    def resolve_doi(self, doi: str) -> AcademicPaper | None:
        """DOI'yi Crossref'te çözer. Kayıt yoksa None döner (DOI geçerli sayılmaz)."""
        norm = normalize_doi(doi)
        if not norm:
            return None
        try:
            resp = self._get("crossref", f"{CROSSREF_API}/{quote(norm, safe='/')}")
        except ProviderError as exc:
            if exc.error_type == "api_error":
                return None
            raise
        message = resp.json().get("message") or {}
        papers = parse_crossref({"message": {"items": [message]}})
        return papers[0] if papers else None

    # -- Tam metin (yalnızca açık erişimli arXiv PDF'i) -------------------------------

    def fetch_arxiv_full_text(self, paper: AcademicPaper, max_chars: int = 20000) -> str:
        if not paper.arxiv_id:
            return ""
        url = f"https://arxiv.org/pdf/{quote(paper.arxiv_id, safe='.v/')}"
        try:
            resp = self._get("arxiv", url)
        except ProviderError:
            return ""
        if len(resp.content) > 15 * 1024 * 1024 or not resp.content.startswith(b"%PDF"):
            return ""
        try:
            import io

            from pypdf import PdfReader

            reader = PdfReader(io.BytesIO(resp.content))
            parts: list[str] = []
            for page in reader.pages[:12]:
                parts.append(page.extract_text() or "")
                if sum(len(p) for p in parts) >= max_chars:
                    break
            return _WS_RE.sub(" ", " ".join(parts)).strip()[:max_chars]
        except Exception:
            return ""

    # -- Birleşik arama ----------------------------------------------------------------

    def search_papers(
        self,
        query: str,
        max_results: int,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> list[AcademicPaper]:
        """Seçili API'leri paralel sorgular, tekrarları birleştirir ve filtreler."""
        jobs = {
            "arxiv": self.search_arxiv,
            "semantic_scholar": self.search_semantic_scholar,
            "crossref": self.search_crossref,
        }
        per_api = max(3, max_results)
        warnings: list[str] = []
        collected: list[AcademicPaper] = []
        errors: list[ProviderError] = []
        active = []
        for name in self.sources:
            wait = CIRCUIT.remaining(name)
            if wait > 0:
                warnings.append(f"{name}: son hatalar nedeniyle {int(wait)} sn atlanıyor; diğer akademik kaynaklarla devam ediliyor.")
            else:
                active.append(name)
        if not active:
            self.last_warnings = warnings
            raise ProviderError("rate_limit", "Tüm akademik API'ler geçici olarak devre dışı: " + "; ".join(warnings), True)
        with ThreadPoolExecutor(max_workers=len(active)) as pool:
            futures = {name: pool.submit(jobs[name], query, per_api) for name in active}
            for name, future in futures.items():
                try:
                    collected.extend(future.result())
                except ProviderError as exc:
                    errors.append(exc)
                    warnings.append(f"{name}: {exc.message}")
                except (ValueError, ET.ParseError) as exc:
                    warnings.append(f"{name}: yanıt çözümlenemedi ({type(exc).__name__}).")
        self.last_warnings = warnings
        if not collected and errors and len(errors) == len(active):
            raise ProviderError(errors[0].error_type, "Akademik API'lerin hiçbiri yanıt vermedi: " + "; ".join(warnings), True)
        merged = dedupe_papers(collected)
        kept, dropped = filter_papers(merged, query, year_from, year_to)
        self.last_filter_stats = {"collected": len(collected), "unique": len(merged), **dropped}
        kept.sort(key=lambda p: (-(topic_relevance(query, p.title, p.abstract)), -(p.citation_count or 0)))
        kept = kept[:max_results]
        if self.config.academic_fetch_fulltext:
            for paper in kept:
                if paper.arxiv_id and not paper.full_text:
                    paper.full_text = self.fetch_arxiv_full_text(paper)
        return kept

    def search(self, query: str, max_results: int, depth: str) -> SearchResponse:
        options = self.config.research_options
        year_from = options.year_from or (options.start_date.year if options.start_date else None)
        year_to = options.year_to or (options.end_date.year if options.end_date else None)
        before = self.requests_sent
        if query.lower().startswith("doi:"):
            # Kullanıcının dahil ettiği DOI: Crossref'te çözülemezse kaynak eklenmez (uydurulmaz)
            paper = self.resolve_doi(query[4:])
            if paper is None:
                self.last_warnings = [f"DOI Crossref'te bulunamadı: {query[4:].strip()}"]
            papers = [paper] if paper else []
        else:
            papers = self.search_papers(query, max_results, year_from, year_to)
        items = [paper_to_raw_item(p) for p in papers]
        return SearchResponse(
            query=query,
            items=items,
            search_calls=1,
            warnings=list(self.last_warnings),
            api_requests=max(1, self.requests_sent - before),
        )


# --- Yanıt çözümleyiciler (saf fonksiyonlar, test edilebilir) ------------------------------


def parse_arxiv_feed(xml_text: str) -> list[AcademicPaper]:
    root = ET.fromstring(xml_text)
    papers: list[AcademicPaper] = []
    for entry in root.findall("a:entry", _ATOM):
        title = _clean_text(entry.findtext("a:title", default="", namespaces=_ATOM))
        if not title:
            continue
        raw_id = (entry.findtext("a:id", default="", namespaces=_ATOM) or "").strip()
        arxiv_id = raw_id.rsplit("/abs/", 1)[-1] if "/abs/" in raw_id else None
        published = entry.findtext("a:published", default="", namespaces=_ATOM) or ""
        year = int(published[:4]) if published[:4].isdigit() else None
        pdf_url = None
        abs_url = raw_id.replace("http://", "https://") if raw_id else ""
        for link in entry.findall("a:link", _ATOM):
            if link.get("title") == "pdf":
                pdf_url = (link.get("href") or "").replace("http://", "https://") or None
            elif link.get("rel") == "alternate" and link.get("href"):
                abs_url = link.get("href", "").replace("http://", "https://")
        doi = normalize_doi(entry.findtext("arxiv:doi", default="", namespaces=_ATOM))
        journal = _clean_text(entry.findtext("arxiv:journal_ref", default="", namespaces=_ATOM))
        papers.append(AcademicPaper(
            title=title,
            authors=[_clean_text(a.findtext("a:name", default="", namespaces=_ATOM))
                     for a in entry.findall("a:author", _ATOM) if a.findtext("a:name", namespaces=_ATOM)],
            year=year,
            doi=doi,
            venue=journal or "arXiv",
            abstract=_clean_text(entry.findtext("a:summary", default="", namespaces=_ATOM)),
            url=abs_url,
            pdf_url=pdf_url,
            arxiv_id=arxiv_id,
            is_preprint=not (doi or journal),
            found_in=["arxiv"],
        ))
    return papers


def parse_semantic_scholar(payload: dict) -> list[AcademicPaper]:
    papers: list[AcademicPaper] = []
    for item in payload.get("data") or []:
        if not isinstance(item, dict) or not item.get("title"):
            continue
        ext = item.get("externalIds") or {}
        pdf = item.get("openAccessPdf") or {}
        types = [str(t).lower() for t in (item.get("publicationTypes") or [])]
        venue = _clean_text(item.get("venue"))
        doi = normalize_doi(ext.get("DOI"))
        arxiv_id = ext.get("ArXiv")
        papers.append(AcademicPaper(
            title=_clean_text(item["title"]),
            authors=[str(a.get("name")) for a in item.get("authors") or [] if isinstance(a, dict) and a.get("name")],
            year=item.get("year") if isinstance(item.get("year"), int) else None,
            doi=doi,
            venue=venue,
            abstract=_clean_text(item.get("abstract")),
            url=str(item.get("url") or (f"https://doi.org/{doi}" if doi else "")),
            pdf_url=pdf.get("url") or None,
            arxiv_id=str(arxiv_id) if arxiv_id else None,
            s2_paper_id=item.get("paperId"),
            citation_count=item.get("citationCount") if isinstance(item.get("citationCount"), int) else None,
            is_preprint=not doi and (not venue or venue.lower() == "arxiv.org" or "preprint" in types),
            found_in=["semantic_scholar"],
        ))
    return papers


def parse_crossref(payload: dict) -> list[AcademicPaper]:
    papers: list[AcademicPaper] = []
    for item in (payload.get("message") or {}).get("items") or []:
        if not isinstance(item, dict):
            continue
        titles = item.get("title") or []
        title = _clean_text(titles[0]) if titles else ""
        doi = normalize_doi(item.get("DOI"))
        if not title or not doi:
            continue
        parts = ((item.get("issued") or {}).get("date-parts") or [[None]])[0]
        year = parts[0] if parts and isinstance(parts[0], int) else None
        authors = []
        for author in item.get("author") or []:
            if not isinstance(author, dict):
                continue
            full = " ".join(x for x in (author.get("given"), author.get("family")) if x) or author.get("name")
            if full:
                authors.append(str(full))
        venue = item.get("container-title") or []
        work_type = str(item.get("type") or "")
        papers.append(AcademicPaper(
            title=title,
            authors=authors,
            year=year,
            doi=doi,
            venue=_clean_text(venue[0]) if venue else "",
            abstract=_clean_text(item.get("abstract")),
            url=f"https://doi.org/{doi}",
            citation_count=item.get("is-referenced-by-count") if isinstance(item.get("is-referenced-by-count"), int) else None,
            is_preprint=work_type in ("posted-content",),
            found_in=["crossref"],
        ))
    return papers


def paper_to_raw_item(paper: AcademicPaper) -> RawSearchItem:
    """Makaleyi iş akışının ortak kaynak biçimine çevirir. İçerik = tam metin veya yalnızca özet."""
    content = paper.full_text or paper.abstract
    url = paper.url or (f"https://doi.org/{paper.doi}" if paper.doi else "")
    if not url and paper.arxiv_id:
        url = f"https://arxiv.org/abs/{paper.arxiv_id}"
    publisher = paper.venue or ("arXiv" if paper.arxiv_id else "Academic")
    if paper.content_scope == "full_text":
        method = "full_text"
    elif paper.content_scope == "abstract_only":
        method = "abstract_only"
    else:
        method = "inaccessible"
    return RawSearchItem(
        url=url,
        title=paper.title,
        publisher=publisher,
        content=content,
        published_date=f"{paper.year}" if paper.year else None,
        language="en",
        provider="academic:" + "+".join(paper.found_in),
        is_mock=False,
        evidence_level=EvidenceLevel.PRIMARY_RECORD if paper.content_scope == "full_text" else EvidenceLevel.SECONDARY_REPORT,
        author=", ".join(paper.authors[:6]) or None,
        retrieval_method=method,
        source_type=SourceType.ACADEMIC_PREPRINT if paper.is_preprint else SourceType.ACADEMIC_PEER_REVIEWED,
        is_accessible=bool(content),
        source_category="academic",
        academic=paper.to_metadata(),
    )
