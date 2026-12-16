"""PDF -> list of pages with text, with an OCR fallback for scanned pages.

Strategy, per page:
  1. Read the embedded text layer with pypdfium2 (fast, exact, no ML).
  2. If the page has almost no text (< ocr_min_chars), assume it is a scanned image:
     render it to a bitmap and run Tesseract OCR on it.

Why pypdfium2: it is a permissively licensed binding to Chrome's PDF engine, and it can both
extract text *and* render pages to images, so one library covers the text path and the OCR path.
"""

from __future__ import annotations

import logging
import shutil

import pypdfium2 as pdfium

from docagent.models import Page

log = logging.getLogger(__name__)


def tesseract_available() -> bool:
    return shutil.which("tesseract") is not None


MAX_OCR_PIXELS = 25_000_000  # ~A3 at 300 dpi; protects against huge page sizes in hostile PDFs


def _ocr_page(page: pdfium.PdfPage, dpi: int) -> str:
    import pytesseract  # imported lazily: only needed for scanned pages

    width_pt, height_pt = page.get_size()  # PDF points, 1/72 inch
    scale = dpi / 72
    pixels = width_pt * height_pt * scale * scale
    if pixels > MAX_OCR_PIXELS:
        scale *= (MAX_OCR_PIXELS / pixels) ** 0.5  # lower the resolution instead of exhausting memory
    image = page.render(scale=scale).to_pil().convert("L")  # grayscale helps Tesseract
    return pytesseract.image_to_string(image, timeout=60)


def _clean(text: str) -> str:
    # pdfium uses \r\n line endings; normalise and drop trailing whitespace per line
    lines = [line.rstrip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    return "\n".join(lines).strip()


def extract_pages(
    data: bytes,
    *,
    ocr_enabled: bool = True,
    ocr_min_chars: int = 25,
    ocr_dpi: int = 200,
    ocr_max_pages: int = 30,
) -> tuple[list[Page], list[str]]:
    """Return (pages, warnings). Raises ValueError if the bytes are not a readable PDF."""
    try:
        pdf = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as exc:
        raise ValueError(f"not a readable PDF: {exc}") from exc

    pages: list[Page] = []
    warnings: list[str] = []
    can_ocr = ocr_enabled and tesseract_available()
    ocr_count = 0
    try:
        for index in range(len(pdf)):
            page = pdf[index]
            text = _clean(page.get_textpage().get_text_range())
            used_ocr = False
            if len(text) < ocr_min_chars:
                if can_ocr and ocr_count >= ocr_max_pages:
                    warnings.append(f"page {index + 1} skipped: OCR limit of {ocr_max_pages} pages reached")
                elif can_ocr:
                    text = _clean(_ocr_page(page, ocr_dpi))
                    used_ocr = True
                    ocr_count += 1
                else:
                    reason = "the tesseract binary is not installed" if ocr_enabled else "OCR is disabled"
                    warnings.append(f"page {index + 1} has no text layer and {reason}; page left empty")
            pages.append(Page(page_no=index + 1, text=text, ocr=used_ocr))
    finally:
        pdf.close()
    return pages, warnings
