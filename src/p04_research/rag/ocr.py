"""İsteğe bağlı yerel OCR: metin katmanı olmayan (taranmış) PDF sayfaları için.

- Tamamen yerel çalışır: sayfa PyMuPDF ile görüntüye çevrilir, RapidOCR (ONNX) ile okunur. Ağ çağrısı yoktur.
- Kullanıcı yükleme sırasında açıkça seçmedikçe çalışmaz.
- OCR metni hata içerebilir. Satır başına güven puanı saklanır; düşük güvenli sayfalar işaretlenir. Kullanıcıya
  kritik değerleri özgün belgeden doğrulaması gerektiği gösterilir.
- RapidOCR modelleri Çince ve İngilizce için eğitilmiştir. Latin harfleri genellikle doğru okunur; Türkçe karakterler
  (ş, ğ, ı, İ, ç, ö, ü) aksansız harflere dönüşebilir. Bu sınırlama uyarılarda açıkça belirtilir.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field

LOW_CONFIDENCE = 0.80
_ENGINE = None
_ENGINE_LOCK = threading.Lock()


@dataclass(slots=True)
class OcrPage:
    page_number: int
    text: str
    confidence: float  # satır güvenlerinin karakter ağırlıklı ortalaması (0-1)
    line_count: int


@dataclass(slots=True)
class OcrResult:
    engine: str
    pages: list[OcrPage] = field(default_factory=list)
    skipped_pages: list[int] = field(default_factory=list)
    failed_pages: list[int] = field(default_factory=list)


def ocr_status() -> tuple[bool, str, str]:
    """(kullanılabilir mi, motor adı, açıklama). Ağır modelleri yüklemeden yalnızca paketleri denetler."""
    try:
        import fitz  # noqa: F401  (PyMuPDF)
    except ImportError:
        return False, "", "PyMuPDF (pymupdf) kurulu değil."
    try:
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False, "", "rapidocr_onnxruntime kurulu değil (pip install rapidocr_onnxruntime)."
    return True, "rapidocr", "RapidOCR (ONNX, yerel)"


def _engine():
    global _ENGINE
    with _ENGINE_LOCK:
        if _ENGINE is None:
            from rapidocr_onnxruntime import RapidOCR

            _ENGINE = RapidOCR()
        return _ENGINE


def _boxes_to_items(result: list, scale: float = 1.0, dx: float = 0.0, dy: float = 0.0) -> list[tuple]:
    """RapidOCR kutularını sayfa koordinatına (pt) çevirir: (üst, sol, yükseklik, metin, güven, sağ)."""
    items = []
    for box, text, score in result or []:
        ys = [(p[1] + dy) * scale for p in box]
        xs = [(p[0] + dx) * scale for p in box]
        if str(text).strip():
            items.append((min(ys), min(xs), max(ys) - min(ys), str(text).strip(), float(score), max(xs)))
    return items


def _covered_by(it: tuple, p: tuple) -> bool:
    """Aynı satırda, birincil kutunun yatay aralığına düşen ikincil parça (ör. yeniden örneklemede bölünüp
    '/ to 2' diye yanlış okunan kesit) yeni bir satır değildir."""
    if len(it) < 6 or len(p) < 6:
        return False
    same_line = abs(it[0] - p[0]) <= max(4.0, 0.6 * max(it[2], p[2]))
    center = (it[1] + it[5]) / 2
    return same_line and p[1] - 2.0 <= center <= p[5] + 2.0


def _merge_items(primary: list[tuple], extra: list[tuple]) -> list[tuple]:
    """İkinci geçişte bulunan ve birincide olmayan satırları ekler (aynı konum + benzer metin = aynı satır)."""
    from difflib import SequenceMatcher

    merged = list(primary)
    for it in extra:
        duplicate = any(
            _covered_by(it, p)
            or (
                abs(it[0] - p[0]) <= max(4.0, 0.6 * max(it[2], p[2]))
                and abs(it[1] - p[1]) <= 40.0
                and SequenceMatcher(None, it[3].lower(), p[3].lower()).ratio() >= 0.6
            )
            for p in primary
        )
        if not duplicate:
            merged.append(it)
    return merged


def _ordered_text(result: list | None = None, items: list[tuple] | None = None) -> tuple[str, float, int]:
    """Kutuları okuma sırasına (yukarıdan aşağı, soldan sağa) dizer; (metin, güven, kutu sayısı) döndürür."""
    if items is None:
        items = _boxes_to_items(result or [])
    if not items:
        return "", 0.0, 0
    items = sorted(items, key=lambda it: (it[0], it[1]))
    lines: list[list[tuple]] = []
    for it in items:
        if lines and abs(it[0] - lines[-1][0][0]) <= max(3.0, 0.5 * it[2]):
            lines[-1].append(it)
        else:
            lines.append([it])
    text_lines = [" ".join(seg[3] for seg in sorted(line, key=lambda s: s[1]) if seg[3]) for line in lines]
    total_chars = sum(len(it[3]) for it in items) or 1
    confidence = sum(it[4] * len(it[3]) for it in items) / total_chars
    return "\n".join(t for t in text_lines if t), round(confidence, 4), len(items)


def _page_image(page, dpi: int):
    """Sayfayı render eder ve beyaz kenarları kırpar. (BGR dizi, kırpma_sol_px, kırpma_üst_px) döndürür."""
    import io

    import numpy as np
    from PIL import Image, ImageOps

    pix = page.get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    left = top = 0
    bbox = ImageOps.invert(img.convert("L")).point(lambda v: 255 if v > 40 else 0).getbbox()
    if bbox:
        pad = 40
        left, top = max(0, bbox[0] - pad), max(0, bbox[1] - pad)
        img = img.crop((left, top, min(img.width, bbox[2] + pad), min(img.height, bbox[3] + pad)))
    return np.array(img)[:, :, ::-1], left, top  # RapidOCR BGR bekler


# Metin algılayıcı ölçeğe duyarlıdır: tek çözünürlükte bazı satırlar kaçabiliyor. İki ölçekte okuyup
# satırları birleştirmek, yerel karşılaştırmada kaçırılan satırları ortadan kaldırdı (bkz. testler).
_OCR_PASSES_DPI = (300, 200)


def _native_image_dpi(page) -> int | None:
    """Taranmış sayfada (sayfanın çoğunu kaplayan tek görüntü) görüntünün özgün çözünürlüğü.

    Görüntüyü kendi çözünürlüğünde okumak yeniden örneklemeden doğan yanlış okumaları önler (ölçüldü: 200 DPI
    taramayı 300 DPI'da okumak '275 MW' satırını '/ to 2 275 MW' yaptı)."""
    try:
        infos = page.get_image_info()
    except Exception:  # noqa: BLE001
        return None
    page_area = max(1.0, page.rect.width * page.rect.height)
    best = None
    for info in infos:
        x0, y0, x1, y1 = info.get("bbox") or (0, 0, 0, 0)
        w_pt, area = x1 - x0, (x1 - x0) * (y1 - y0)
        if w_pt > 0 and area >= 0.3 * page_area and info.get("width"):
            dpi = float(info["width"]) / (w_pt / 72.0)
            if best is None or area > best[0]:
                best = (area, dpi)
    if best is None:
        return None
    return int(min(400, max(120, round(best[1]))))


def _passes_for(page, default: tuple[int, ...]) -> tuple[int, ...]:
    native = _native_image_dpi(page)
    if native is None:
        return default
    second = 300 if abs(native - 300) > 40 else 200
    return (native, second)


def ocr_pdf_pages(data: bytes, page_numbers: list[int], max_pages: int = 30,
                  passes_dpi: tuple[int, ...] = _OCR_PASSES_DPI) -> OcrResult:
    """Belirtilen (1 tabanlı) sayfaları OCR ile okur. En fazla ``max_pages`` sayfa işlenir."""
    ok, engine_name, reason = ocr_status()
    if not ok:
        raise RuntimeError(reason)
    import fitz

    result = OcrResult(engine=engine_name)
    targets = page_numbers[:max_pages]
    result.skipped_pages = page_numbers[max_pages:]
    engine = _engine()
    with fitz.open(stream=data, filetype="pdf") as doc:
        for number in targets:
            try:
                page = doc[number - 1]
                items: list[tuple] = []
                for dpi in _passes_for(page, passes_dpi):
                    img, left, top = _page_image(page, dpi)
                    raw, _ = engine(img)
                    found = _boxes_to_items(raw or [], scale=72.0 / dpi, dx=left, dy=top)
                    items = _merge_items(items, found) if items else found
                text, conf, count = _ordered_text(items=items)
                result.pages.append(OcrPage(number, text, conf, count))
            except Exception:
                result.failed_pages.append(number)
    return result
