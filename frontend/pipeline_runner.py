"""
Thin wrapper around the backend pipeline.
Exposes one function per step so app.py can call them individually
and report progress to the UI between each one.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the project root is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from healthcare_briefing.state.schema import (
    HealthcareState, SecuritySection, CacheSection,
)
from healthcare_briefing.ingestion import (
    load_pdf, redact_document, chunk_document, embed_chunks, store_embeddings,
)
from healthcare_briefing.ingestion.pdf_loader import DocumentResult
from healthcare_briefing.ingestion.redactor import RedactionResult
from healthcare_briefing.ingestion.chunker import ChunkResult
from healthcare_briefing.ingestion.embedder import EmbeddingResult
from healthcare_briefing.ingestion.vector_store import StoreResult
from healthcare_briefing.graph import pipeline


def step_load(pdf_bytes: bytes) -> DocumentResult:
    return load_pdf(pdf_bytes)


def step_redact(doc_result: DocumentResult) -> RedactionResult:
    result = redact_document(doc_result)
    if not result.all_confirmed:
        raise ValueError(
            f"PHI redaction failed on pages: {result.failed_pages}. "
            "Pipeline blocked — original data must not reach agents."
        )
    return result


def step_chunk(redaction_result: RedactionResult, patient_id: str, org_id: str) -> ChunkResult:
    return chunk_document(redaction_result, patient_id, org_id)


def step_embed(chunk_result: ChunkResult) -> EmbeddingResult:
    return embed_chunks(chunk_result)


def step_store(embedding_result: EmbeddingResult) -> StoreResult:
    return store_embeddings(embedding_result)


def step_build_state(
    redaction_result: RedactionResult,
    patient_id: str,
    org_id: str,
    cache_version: str = "policy-v1.0",
) -> HealthcareState:
    original_text = "\n\n".join(
        p.original_text for p in redaction_result.pages if p.original_text
    )
    redacted_text = "\n\n".join(
        p.redacted_text for p in redaction_result.pages if p.redaction_confirmed
    )
    return HealthcareState(
        security=SecuritySection(
            original_text=original_text,
            redacted_text=redacted_text,
            patient_id=patient_id,
            org_id=org_id,
            redaction_confirmed=True,
        ),
        cache=CacheSection(cache_version=cache_version, is_stale=False),
    )


def step_run_graph(initial_state: HealthcareState) -> HealthcareState:
    return HealthcareState(**pipeline.invoke(initial_state))
