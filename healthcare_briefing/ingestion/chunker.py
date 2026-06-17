from __future__ import annotations

import uuid
import logging

from pydantic import BaseModel, Field, field_validator
from langsmith import traceable

from .redactor import RedactionResult

logger = logging.getLogger(__name__)

CHUNK_SIZE = 800    # max characters per chunk
CHUNK_OVERLAP = 100  # characters of overlap between consecutive chunks


# ── Output models ─────────────────────────────────────────────────────────────

class Chunk(BaseModel):
    chunk_id: str
    text: str
    page_number: int
    patient_id: str
    org_id: str
    chunk_index: int  # position in the full document

    @field_validator("text")
    @classmethod
    def text_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("chunk text cannot be empty")
        return v

    @field_validator("patient_id", "org_id")
    @classmethod
    def acl_fields_required(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("patient_id and org_id are required on every chunk")
        return v


class ChunkResult(BaseModel):
    chunks: list[Chunk]
    total_chunks: int
    patient_id: str
    org_id: str
    skipped_pages: list[int] = Field(default_factory=list)  # pages with no usable text


# ── Sliding window split ──────────────────────────────────────────────────────

def _split_text(text: str) -> list[str]:
    """Split text into overlapping windows of CHUNK_SIZE with CHUNK_OVERLAP."""
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


# ── Main chunker ──────────────────────────────────────────────────────────────

@traceable(name="text_chunker")
def chunk_document(
    redaction_result: RedactionResult,
    patient_id: str,
    org_id: str,
) -> ChunkResult:
    """
    Split redacted page text into overlapping chunks.
    Attaches patient_id and org_id to every chunk as ACL metadata.
    Only processes pages where redaction_confirmed is True.
    """
    if not patient_id.strip() or not org_id.strip():
        raise ValueError("patient_id and org_id are required to attach ACL metadata to chunks")

    all_chunks: list[Chunk] = []
    skipped_pages: list[int] = []
    chunk_index = 0

    for page in redaction_result.pages:
        page_num = page.page_number

        if not page.redaction_confirmed or not page.redacted_text.strip():
            logger.warning("Page %d: skipping — redaction not confirmed or no text", page_num)
            skipped_pages.append(page_num)
            continue

        raw_chunks = _split_text(page.redacted_text)

        if not raw_chunks:
            logger.warning("Page %d: produced no chunks after splitting", page_num)
            skipped_pages.append(page_num)
            continue

        for text in raw_chunks:
            try:
                chunk = Chunk(
                    chunk_id=str(uuid.uuid4()),
                    text=text,
                    page_number=page_num,
                    patient_id=patient_id,
                    org_id=org_id,
                    chunk_index=chunk_index,
                )
                all_chunks.append(chunk)
                chunk_index += 1
            except Exception as e:
                # Log and skip invalid chunks — never crash the pipeline
                logger.error("Page %d: chunk %d rejected — %s", page_num, chunk_index, e)
                chunk_index += 1

        logger.info("Page %d: produced %d chunk(s)", page_num, len(raw_chunks))

    logger.info(
        "Chunking complete — total chunks: %d, skipped pages: %s",
        len(all_chunks), skipped_pages,
    )

    return ChunkResult(
        chunks=all_chunks,
        total_chunks=len(all_chunks),
        patient_id=patient_id,
        org_id=org_id,
        skipped_pages=skipped_pages,
    )
