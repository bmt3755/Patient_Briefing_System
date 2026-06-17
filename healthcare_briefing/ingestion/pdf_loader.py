from __future__ import annotations

import io
import logging
import concurrent.futures
from typing import Optional

import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from pydantic import BaseModel, Field, field_validator
from langsmith import traceable

logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 60.0   # below this, page is flagged low-confidence
OCR_TIMEOUT_SECONDS = 30       # per-page OCR timeout


# ── Output models ─────────────────────────────────────────────────────────────

class PageResult(BaseModel):
    page_number: int
    text: Optional[str] = None
    extraction_method: Optional[str] = None  # "pymupdf" or "ocr"
    confidence: Optional[float] = None       # 0–100; None if page failed
    is_low_confidence: bool = False
    error: Optional[str] = None

    @field_validator("page_number")
    @classmethod
    def page_number_positive(cls, v: int) -> int:
        if v < 1:
            raise ValueError("page_number must be >= 1")
        return v

    @field_validator("confidence")
    @classmethod
    def confidence_in_range(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 100.0):
            raise ValueError("confidence must be between 0.0 and 100.0")
        return v


class DocumentResult(BaseModel):
    pages: list[PageResult]
    total_pages: int
    failed_pages: list[int] = Field(default_factory=list)
    has_low_confidence_pages: bool = False


# ── Tesseract availability check ─────────────────────────────────────────────

def _tesseract_available() -> bool:
    """Return True if Tesseract is installed and on PATH."""
    try:
        pytesseract.get_tesseract_version()
        return True
    except pytesseract.TesseractNotFoundError:
        return False


_TESSERACT_AVAILABLE = _tesseract_available()

if not _TESSERACT_AVAILABLE:
    logger.warning(
        "Tesseract is not installed or not on PATH. "
        "OCR fallback is disabled — scanned PDF pages will be marked failed. "
        "Digital PDFs will work normally."
    )


# ── Page-level helpers ────────────────────────────────────────────────────────

def _pymupdf_extract(page: fitz.Page) -> Optional[str]:
    """Extract embedded text from a digital PDF page."""
    text = page.get_text().strip()
    return text if text else None


def _ocr_extract(page: fitz.Page) -> tuple[Optional[str], float]:
    """OCR a page that had no embedded text. Returns (text, confidence 0–100)."""
    pix = page.get_pixmap(dpi=300)
    image = Image.open(io.BytesIO(pix.tobytes("png")))

    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)

    # Only include words with a valid confidence score
    words = [w for w, c in zip(data["text"], data["conf"]) if c != -1 and w.strip()]
    scores = [c for c in data["conf"] if c != -1]

    text = " ".join(words).strip()
    avg_confidence = sum(scores) / len(scores) if scores else 0.0

    return (text if text else None), avg_confidence


def _ocr_with_timeout(page: fitz.Page) -> tuple[Optional[str], float]:
    """Run OCR with a per-page timeout. Fails cleanly if Tesseract is unavailable."""
    if not _TESSERACT_AVAILABLE:
        raise RuntimeError(
            "Tesseract is not installed — OCR unavailable for this page. "
            "Install Tesseract to process scanned PDFs."
        )
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_ocr_extract, page)
        try:
            return future.result(timeout=OCR_TIMEOUT_SECONDS)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"OCR timed out after {OCR_TIMEOUT_SECONDS}s")


# ── Main loader ───────────────────────────────────────────────────────────────

@traceable(name="pdf_loader")
def load_pdf(pdf_bytes: bytes) -> DocumentResult:
    """
    Load a PDF from bytes.
    Tries PyMuPDF first; falls back to OCR for pages with no embedded text.
    Returns per-page results with text, extraction method, confidence, and failure tracking.
    """
    if not pdf_bytes:
        raise ValueError("pdf_bytes cannot be empty")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        logger.error("Failed to open PDF: %s", e)
        raise ValueError(f"Corrupt or unreadable PDF: {e}") from e

    total_pages = len(doc)
    logger.info("Opened PDF — total pages: %d", total_pages)

    page_results: list[PageResult] = []
    failed_pages: list[int] = []
    has_low_confidence = False

    for i, page in enumerate(doc):
        page_num = i + 1
        logger.info("Processing page %d / %d", page_num, total_pages)

        try:
            text = _pymupdf_extract(page)

            if text:
                logger.debug("Page %d: extracted via PyMuPDF", page_num)
                page_results.append(PageResult(
                    page_number=page_num,
                    text=text,
                    extraction_method="pymupdf",
                    confidence=100.0,
                    is_low_confidence=False,
                ))

            else:
                logger.info("Page %d: no embedded text — falling back to OCR", page_num)
                text, confidence = _ocr_with_timeout(page)

                if not text:
                    logger.warning("Page %d: OCR returned no text", page_num)
                    failed_pages.append(page_num)
                    page_results.append(PageResult(
                        page_number=page_num,
                        extraction_method="ocr",
                        error="OCR returned no text",
                    ))
                    continue

                is_low_confidence = confidence < CONFIDENCE_THRESHOLD
                if is_low_confidence:
                    has_low_confidence = True
                    logger.warning(
                        "Page %d: low OCR confidence %.1f%% (threshold %.1f%%)",
                        page_num, confidence, CONFIDENCE_THRESHOLD,
                    )

                page_results.append(PageResult(
                    page_number=page_num,
                    text=text,
                    extraction_method="ocr",
                    confidence=confidence,
                    is_low_confidence=is_low_confidence,
                ))

        except TimeoutError as e:
            logger.error("Page %d: OCR timed out — %s", page_num, e)
            failed_pages.append(page_num)
            page_results.append(PageResult(
                page_number=page_num,
                extraction_method="ocr",
                error=str(e),
            ))

        except Exception as e:
            logger.error("Page %d: unexpected error — %s", page_num, e)
            failed_pages.append(page_num)
            page_results.append(PageResult(
                page_number=page_num,
                error=str(e),
            ))

    doc.close()

    logger.info(
        "PDF load complete — pages: %d, failed: %d, low_confidence: %s",
        total_pages, len(failed_pages), has_low_confidence,
    )

    return DocumentResult(
        pages=page_results,
        total_pages=total_pages,
        failed_pages=failed_pages,
        has_low_confidence_pages=has_low_confidence,
    )
