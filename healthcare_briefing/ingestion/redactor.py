from __future__ import annotations

import re
import logging
from typing import Optional

from pydantic import BaseModel, Field
from langsmith import traceable

from .pdf_loader import DocumentResult

logger = logging.getLogger(__name__)

# PHI patterns mapped to placeholder tags.
# In production, replace this with Microsoft Presidio + a trained NER model.
_PHI_PATTERNS: list[tuple[str, str]] = [
    (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]"),
    (r"\b\d{3}[.\-\s]\d{3}[.\-\s]\d{4}\b", "[PHONE]"),
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[EMAIL]"),
    (r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", "[DATE]"),
    (r"\b\d{4}-\d{2}-\d{2}\b", "[DATE]"),
    (
        r"\b(?:January|February|March|April|May|June|July|August"
        r"|September|October|November|December)\s+\d{1,2},?\s+\d{4}\b",
        "[DATE]",
    ),
    (r"\bMRN\s*:\s*\w+", "[MRN]"),
    (r"\bPatient\s+ID\s*:\s*\w+", "[PATIENT_ID]"),
    (r"\bDOB\s*:\s*[\d/\-]+", "[DOB]"),
    (r"\bDr\.\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+", "[PROVIDER_NAME]"),
    (r"\b[A-Z][a-z]+\s+[A-Z][a-z]+,\s+M\.?D\.?", "[PROVIDER_NAME]"),
]

_COMPILED_PATTERNS = [(re.compile(p), tag) for p, tag in _PHI_PATTERNS]


# ── Output models ─────────────────────────────────────────────────────────────

class RedactedPage(BaseModel):
    page_number: int
    original_text: str          # never forwarded to any agent or LLM
    redacted_text: str          # what downstream components receive
    redaction_confirmed: bool
    entities_redacted: list[str] = Field(default_factory=list)  # tag types only, not values
    error: Optional[str] = None


class RedactionResult(BaseModel):
    pages: list[RedactedPage]
    all_confirmed: bool         # True only when every page passed redaction
    failed_pages: list[int] = Field(default_factory=list)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _redact_text(text: str) -> tuple[str, list[str]]:
    """Apply all PHI patterns to text. Returns (redacted_text, list of tag types found)."""
    found_tags: set[str] = set()
    for pattern, tag in _COMPILED_PATTERNS:
        if pattern.search(text):
            found_tags.add(tag)
            text = pattern.sub(tag, text)
    return text, sorted(found_tags)


# ── Main redactor ─────────────────────────────────────────────────────────────

@traceable(name="pii_redactor")
def redact_document(doc_result: DocumentResult) -> RedactionResult:
    """
    Redact PHI from every page in a DocumentResult.
    original_text is preserved but never forwarded. Only redacted_text moves downstream.
    """
    pages: list[RedactedPage] = []
    failed_pages: list[int] = []
    all_confirmed = True

    for page in doc_result.pages:
        page_num = page.page_number

        # Pages that already failed in the loader cannot be redacted
        if page.error or not page.text:
            logger.warning("Page %d: skipping redaction — no text available", page_num)
            failed_pages.append(page_num)
            all_confirmed = False
            pages.append(RedactedPage(
                page_number=page_num,
                original_text="",
                redacted_text="",
                redaction_confirmed=False,
                error=page.error or "No text to redact",
            ))
            continue

        # Low-confidence OCR pages are flagged but still redacted
        if page.is_low_confidence:
            logger.warning("Page %d: low-confidence OCR — redacting but flagging", page_num)

        try:
            redacted_text, entities = _redact_text(page.text)
            confirmed = True

            logger.info(
                "Page %d: redacted %d entity type(s): %s",
                page_num, len(entities), entities,
            )

            pages.append(RedactedPage(
                page_number=page_num,
                original_text=page.text,
                redacted_text=redacted_text,
                redaction_confirmed=confirmed,
                entities_redacted=entities,
            ))

        except Exception as e:
            logger.error("Page %d: redaction failed — %s", page_num, e)
            failed_pages.append(page_num)
            all_confirmed = False
            pages.append(RedactedPage(
                page_number=page_num,
                original_text=page.text,
                redacted_text="",
                redaction_confirmed=False,
                error=str(e),
            ))

    if failed_pages:
        all_confirmed = False
        logger.warning("Redaction incomplete — failed pages: %s", failed_pages)
    else:
        logger.info("All pages redacted successfully — redaction_confirmed: True")

    return RedactionResult(
        pages=pages,
        all_confirmed=all_confirmed,
        failed_pages=failed_pages,
    )
