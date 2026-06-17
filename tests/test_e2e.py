"""
End-to-end test for the healthcare briefing pipeline.
Runs the full flow: PDF -> ingestion -> LangGraph -> structured briefing.
All steps are traced in LangSmith under the project set in LANGCHAIN_PROJECT.

Usage:
    python tests/test_e2e.py

Prerequisites:
    1. Copy .env.example to .env and fill in your API keys
    2. pip install -r requirements.txt
    3. python tests/data/generate_sample_pdf.py  (if PDF not yet generated)
"""

import os
import sys
from pathlib import Path

# ── Load environment variables from .env ─────────────────────────────────────
from dotenv import load_dotenv
# Explicit path ensures .env is found regardless of where the script is run from
load_dotenv(Path(__file__).parent.parent / ".env")

# Add project root to path so imports resolve correctly
sys.path.insert(0, str(Path(__file__).parent.parent))

import logging
from datetime import datetime

from healthcare_briefing.state.schema import (
    HealthcareState,
    SecuritySection,
    CacheSection,
)
from healthcare_briefing.ingestion import (
    load_pdf,
    redact_document,
    chunk_document,
    embed_chunks,
    store_embeddings,
)
from healthcare_briefing.graph import pipeline

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s — %(message)s",
)
# Audit log to a separate file so compliance events are easy to find
audit_handler = logging.FileHandler("tests/audit_e2e.log")
audit_handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
logging.getLogger("healthcare.audit").addHandler(audit_handler)

logger = logging.getLogger("e2e_test")

# ── Test config ───────────────────────────────────────────────────────────────
PDF_PATH    = Path(__file__).parent / "data" / "sample_patient_record.pdf"
PATIENT_ID  = "TEST-PATIENT-001"
ORG_ID      = "CITY-GENERAL-HOSPITAL"
CACHE_VER   = "policy-v1.0"


# ── Helpers ───────────────────────────────────────────────────────────────────

def _check_env() -> None:
    """Fail fast if required environment variables are missing."""
    missing = [k for k in ["OPENAI_API_KEY", "LANGSMITH_API_KEY"] if not os.getenv(k)]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables: {missing}\n"
            f"Copy .env.example to .env and fill in your keys."
        )


def _build_initial_state(redaction_result) -> HealthcareState:
    """Convert redaction output into the initial LangGraph state."""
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
            patient_id=PATIENT_ID,
            org_id=ORG_ID,
            redaction_confirmed=redaction_result.all_confirmed,
        ),
        cache=CacheSection(cache_version=CACHE_VER, is_stale=False),
    )


def _print_separator(title: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


# ── Main test ─────────────────────────────────────────────────────────────────

def run_e2e_test() -> None:
    start = datetime.now()

    _print_separator("HEALTHCARE BRIEFING - END TO END TEST")
    print(f"LangSmith project : {os.getenv('LANGSMITH_PROJECT', 'not set')}")
    print(f"Patient ID        : {PATIENT_ID}")
    print(f"Org ID            : {ORG_ID}")

    # ── Step 1: Validate environment ──────────────────────────────────────────
    _print_separator("STEP 1: Environment check")
    _check_env()
    logger.info("Environment check passed")

    if not PDF_PATH.exists():
        raise FileNotFoundError(
            f"Sample PDF not found at {PDF_PATH}\n"
            f"Run: python tests/data/generate_sample_pdf.py"
        )
    logger.info("Sample PDF found: %s", PDF_PATH)

    # ── Step 2: Load PDF ──────────────────────────────────────────────────────
    _print_separator("STEP 2: PDF Loading")
    pdf_bytes = PDF_PATH.read_bytes()
    doc_result = load_pdf(pdf_bytes)
    print(f"  Total pages   : {doc_result.total_pages}")
    print(f"  Failed pages  : {doc_result.failed_pages}")
    print(f"  Low confidence: {doc_result.has_low_confidence_pages}")
    assert doc_result.total_pages > 0, "PDF produced no pages"

    # ── Step 3: Redact PHI ────────────────────────────────────────────────────
    _print_separator("STEP 3: PHI Redaction")
    redaction_result = redact_document(doc_result)
    print(f"  All confirmed : {redaction_result.all_confirmed}")
    print(f"  Failed pages  : {redaction_result.failed_pages}")
    for page in redaction_result.pages:
        if page.entities_redacted:
            print(f"  Page {page.page_number}: redacted {page.entities_redacted}")
    assert redaction_result.all_confirmed, "Redaction failed — pipeline cannot proceed"

    # ── Step 4: Chunk ─────────────────────────────────────────────────────────
    _print_separator("STEP 4: Text Chunking")
    chunk_result = chunk_document(redaction_result, PATIENT_ID, ORG_ID)
    print(f"  Total chunks  : {chunk_result.total_chunks}")
    print(f"  Skipped pages : {chunk_result.skipped_pages}")
    assert chunk_result.total_chunks > 0, "Chunking produced no chunks"

    # ── Step 5: Embed ─────────────────────────────────────────────────────────
    _print_separator("STEP 5: Embedding")
    embedding_result = embed_chunks(chunk_result)
    print(f"  Embedded      : {len(embedding_result.embedded_chunks)}")
    print(f"  Failed chunks : {embedding_result.failed_chunk_ids}")
    assert len(embedding_result.embedded_chunks) > 0, "Embedding produced no results"

    # ── Step 6: Store in vector store ─────────────────────────────────────────
    _print_separator("STEP 6: Vector Store")
    store_result = store_embeddings(embedding_result)
    print(f"  Stored        : {store_result.stored_count}")
    print(f"  Failed        : {store_result.failed_chunk_ids}")
    assert store_result.stored_count > 0, "Nothing was stored in the vector store"

    # ── Step 7: Build initial state ───────────────────────────────────────────
    _print_separator("STEP 7: Building Initial State")
    initial_state = _build_initial_state(redaction_result)
    print(f"  Run ID              : {initial_state.metadata.run_id}")
    print(f"  Redaction confirmed : {initial_state.security.redaction_confirmed}")
    print(f"  Cache version       : {initial_state.cache.cache_version}")

    # ── Step 8: Run the LangGraph pipeline ────────────────────────────────────
    _print_separator("STEP 8: Running LangGraph Pipeline")
    print("  (All steps visible in LangSmith under project: "
          f"{os.getenv('LANGSMITH_PROJECT', 'not set')})")
    final_state = HealthcareState(**pipeline.invoke(initial_state))

    # ── Step 9: Results ───────────────────────────────────────────────────────
    _print_separator("STEP 9: Agent Results")
    meta = final_state.metadata
    pr   = final_state.parallel_results
    sr   = final_state.sequential_results

    agents = [
        ("Medical Condition",    meta.medical_condition_agent,    pr.medical_condition),
        ("Standard Care",        meta.standard_care_agent,        pr.standard_care),
        ("Hospital",             meta.hospital_agent,             pr.hospital),
        ("Treatment Researcher", meta.treatment_researcher_agent, None),
        ("Debriefing",           meta.debriefing_agent,           None),
    ]

    for name, agent_meta, result in agents:
        confidence = f"{result.confidence:.2f}" if result and result.confidence is not None else "N/A"
        print(f"  {name:<22} status={agent_meta.status:<10} confidence={confidence}")
        if agent_meta.error:
            print(f"    ERROR: {agent_meta.error}")

    print(f"\n  Total run duration: {meta.total_run_duration_seconds:.1f}s"
          if meta.total_run_duration_seconds else "")

    # ── Step 10: Final briefing ───────────────────────────────────────────────
    _print_separator("STEP 10: FINAL BRIEFING")
    print(sr.debrief or "No briefing generated")

    # ── Summary ───────────────────────────────────────────────────────────────
    elapsed = (datetime.now() - start).total_seconds()
    _print_separator(f"TEST COMPLETE ({elapsed:.1f}s)")
    print(f"  Audit log written to: tests/audit_e2e.log")
    print(f"  LangSmith trace    : https://smith.langchain.com")


if __name__ == "__main__":
    run_e2e_test()
