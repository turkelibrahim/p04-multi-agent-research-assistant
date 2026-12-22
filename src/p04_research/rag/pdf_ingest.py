"""PDF doğrulama, sayfa bazlı metin çıkarma ve sayfa sınırını aşmayan parçalama (chunking).

Destek kapsamı (açıkça):
- Metin katmanı olan (dijital) PDF'ler desteklenir; metin pypdf ile sayfa sayfa çıkarılır.
- Taranmış (yalnızca görüntü içeren) sayfalarda varsayılan olarak OCR YAPILMAZ. Bu sayfalar ``empty_pages``
  listesinde raporlanır ve içerikleri hakkında hiçbir şey üretilmez. Kullanıcı yüklemede OCR'yi seçerse
  bu sayfalar yerel OCR ile okunur (bkz. ``rag/ocr.py``). OCR sayfaları ve güven puanları ayrıca kaydedilir.
  Tüm sayfalar boş kalırsa belge "no_text" durumunda kaydedilir ve soru-cevapta kullanılamaz.
- Şifreli PDF'ler reddedilir. Dosya türü uzantıya değil, ``%PDF-`` imzasına göre doğrulanır.
"""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from dataclasses import dataclass, field

_MIN_PAGE_CHARS = 25
_WS_RE = re.compile(r"[ \t\f\v]+")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")


class PdfValidationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(slots=True)
class ExtractedPdf:
    sha256: str
    size_bytes: int
    page_count: int
    title: str
    pages: list[tuple[int, str]] = field(default_factory=list)  # (1 tabanlı sayfa no, metin)
    empty_pages: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    ocr: dict = field(default_factory=dict)  # {"engine", "pages": {no: güven}, "low_confidence_pages", ...}

    @property
    def text_pages(self) -> int:
        return len(self.pages)


@dataclass(slots=True)
class PageChunk:
    chunk_index: int
    page_number: int
    text: str
    char_start: int


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_pdf_bytes(data: bytes, max_mb: int) -> None:
    if not data:
        raise PdfValidationError("empty", "Dosya boş.")
    if len(data) > max_mb * 1024 * 1024:
        raise PdfValidationError("too_large", f"Dosya {max_mb} MB sınırını aşıyor.")
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise PdfValidationError("not_pdf", "Dosya geçerli bir PDF değil (%PDF imzası yok).")


def normalize_page_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").replace("\x00", "")
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    lines = [_WS_RE.sub(" ", line).strip() for line in text.splitlines()]
    joined = "\n".join(line for line in lines if line)
    return re.sub(r"\n{2,}", "\n", joined).strip()


def extract_pdf(data: bytes, max_mb: int = 25, max_pages: int = 400, ocr: bool = False,
                ocr_max_pages: int = 30) -> ExtractedPdf:
    """PDF'i doğrular ve sayfa sayfa metnini çıkarır. ``ocr=True`` ise metinsiz sayfalar yerel OCR ile okunur."""
    validate_pdf_bytes(data, max_mb)
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
    except (PdfReadError, ValueError, OSError) as exc:
        raise PdfValidationError("corrupt", f"PDF okunamadı: {type(exc).__name__}") from exc
    if reader.is_encrypted:
        raise PdfValidationError("encrypted", "Şifreli PDF'ler desteklenmiyor.")
    page_count = len(reader.pages)
    if page_count == 0:
        raise PdfValidationError("no_pages", "PDF sayfa içermiyor.")
    warnings: list[str] = []
    if page_count > max_pages:
        warnings.append(f"Yalnızca ilk {max_pages} sayfa işlendi (toplam {page_count}).")
    title = ""
    try:
        meta = reader.metadata
        title = str(meta.title).strip() if meta and meta.title else ""
    except Exception:
        title = ""

    pages: list[tuple[int, str]] = []
    empty: list[int] = []
    for index, page in enumerate(reader.pages[:max_pages], start=1):
        try:
            text = normalize_page_text(page.extract_text() or "")
        except Exception:
            text = ""
        if len(text) < _MIN_PAGE_CHARS:
            empty.append(index)
        else:
            pages.append((index, text))
    ocr_info: dict = {}
    if ocr and empty:
        ocr_info, recovered = _apply_ocr(data, empty, ocr_max_pages, warnings)
        if recovered:
            pages = sorted([*pages, *recovered.items()])
            empty = [n for n in empty if n not in recovered]
    if empty:
        warnings.append(
            f"{len(empty)} sayfada okunabilir metin bulunamadı (taranmış görüntü olabilir"
            + ("; OCR de metin çıkaramadı" if ocr else "; OCR seçilmedi") + "): "
            + ", ".join(map(str, empty[:20])) + ("…" if len(empty) > 20 else "")
        )
    if not pages:
        warnings.append("Belgede kullanılabilir metin yok." + (
            "" if ocr else " Taranmış bir belgeyse yüklemede 'OCR uygula' seçeneğini deneyin."))
    if not title and pages:
        first_line = pages[0][1].split("\n", 1)[0].strip()
        title = first_line[:200] if 8 <= len(first_line) <= 200 else ""
    return ExtractedPdf(
        sha256=hashlib.sha256(data).hexdigest(),
        size_bytes=len(data),
        page_count=page_count,
        title=title,
        pages=pages,
        empty_pages=empty,
        warnings=warnings,
        ocr=ocr_info,
    )


def _apply_ocr(data: bytes, empty: list[int], max_pages: int, warnings: list[str]) -> tuple[dict, dict[int, str]]:
    """Metinsiz sayfaları OCR ile okur; (ocr bilgisi, {sayfa: metin}) döndürür. OCR yoksa uyarı ekler."""
    from p04_research.rag.ocr import LOW_CONFIDENCE, ocr_pdf_pages, ocr_status

    ok, engine, reason = ocr_status()
    if not ok:
        warnings.append(f"OCR istendi ancak kullanılamıyor: {reason}")
        return {"requested": True, "available": False, "reason": reason}, {}
    result = ocr_pdf_pages(data, empty, max_pages=max_pages)
    recovered: dict[int, str] = {}
    confidences: dict[str, float] = {}
    for page in result.pages:
        text = normalize_page_text(page.text)
        if len(text) >= _MIN_PAGE_CHARS:
            recovered[page.page_number] = text
            confidences[str(page.page_number)] = page.confidence
    low = sorted(int(n) for n, c in confidences.items() if c < LOW_CONFIDENCE)
    info = {
        "requested": True, "available": True, "engine": engine, "pages": confidences,
        "low_confidence_pages": low, "skipped_pages": result.skipped_pages, "failed_pages": result.failed_pages,
        "mean_confidence": round(sum(confidences.values()) / len(confidences), 4) if confidences else None,
    }
    if recovered:
        warnings.append(
            f"{len(recovered)} sayfa OCR ile okundu ({engine}; ortalama güven %{round(100 * info['mean_confidence'])}). "
            "OCR metni hata içerebilir: rakamlar ve tablolar yanlış okunabilir; varsayılan OCR modeli Türkçe "
            "karakterleri (ç, ğ, ı, İ, ö, ş, ü) çoğunlukla ASCII karşılıklarına (c, g, i, o, s, u) çevirir. "
            "Alıntılar bu nedenle özgün yazımdan farklı olabilir; kritik değerleri özgün belgeden doğrulayın.")
    if low:
        warnings.append("Düşük OCR güveni (<%80) olan sayfalar: " + ", ".join(map(str, low[:20])))
    if result.skipped_pages:
        warnings.append(f"OCR sayfa sınırı ({max_pages}) nedeniyle okunmayan sayfalar: "
                        + ", ".join(map(str, result.skipped_pages[:20])))
    return info, recovered


def chunk_pages(pages: list[tuple[int, str]], target_chars: int = 900, overlap: int = 150) -> list[PageChunk]:
    """Sayfa sınırını aşmayan, cümle sınırına hizalı ve örtüşmeli parçalar üretir (sayfa atfı kesin kalır)."""
    chunks: list[PageChunk] = []
    for page_number, text in pages:
        flat = text.replace("\n", " ")
        start = 0
        while start < len(flat):
            end = min(len(flat), start + target_chars)
            if end < len(flat):
                window = flat[start:end]
                cut = max(window.rfind(". "), window.rfind("? "), window.rfind("! "))
                if cut > target_chars * 0.5:
                    end = start + cut + 1
            piece = flat[start:end].strip()
            if len(piece) >= 20:
                chunks.append(PageChunk(len(chunks), page_number, piece, start))
            if end >= len(flat):
                break
            start = max(end - overlap, start + 1)
            # Örtüşme bir kelimenin ortasında başlamasın
            space = flat.find(" ", start)
            if 0 <= space < end:
                start = space + 1
    return chunks
