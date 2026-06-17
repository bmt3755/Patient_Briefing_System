from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

from openai import OpenAI
from pydantic import BaseModel
from langsmith import traceable

from ..state.schema import HealthcareState, AgentResult, AgentMetadata

logger = logging.getLogger(__name__)

AGENT_NAME = "debriefing_agent"
LLM_MODEL = "gpt-4o-mini"
MAX_RETRIES = 2


# ── Output model ──────────────────────────────────────────────────────────────

class DebriefingOutput(BaseModel):
    briefing: str                        # final structured briefing text
    sections_populated: list[str]        # which sections had data
    sections_missing: list[str]          # which sections were empty or failed
    is_stale: bool                       # True if cache_version is unknown or outdated
    metadata: AgentMetadata


# ── Section builder ───────────────────────────────────────────────────────────

def _build_section(name: str, result: Optional[AgentResult], meta: AgentMetadata) -> tuple[str, bool]:
    """
    Format one section of the briefing context.
    Returns (section_text, is_populated).
    """
    if meta.status == "skipped":
        return (
            f"SECTION: {name}\n"
            f"Status: SKIPPED — {meta.error or 'upstream agent did not qualify'}\n"
            f"Finding: NOT AVAILABLE"
        ), False

    if meta.status == "failed" or result is None:
        return (
            f"SECTION: {name}\n"
            f"Status: FAILED — {meta.error or 'unknown error'}\n"
            f"Finding: NOT AVAILABLE"
        ), False

    confidence_str = f"{result.confidence:.2f}" if result.confidence is not None else "unknown"
    return (
        f"SECTION: {name}\n"
        f"Status: SUCCESS (confidence: {confidence_str})\n"
        f"Finding: {result.value or 'No value returned'}\n"
        f"Supporting text: {result.source_excerpt or 'None provided'}"
    ), True


def _build_context(state: HealthcareState) -> tuple[str, list[str], list[str]]:
    """
    Build the structured context block from all agent results.
    Returns (context_text, populated_sections, missing_sections).
    """
    pr = state.parallel_results
    sr = state.sequential_results
    meta = state.metadata

    sections = [
        ("Medical Condition",   pr.medical_condition,  meta.medical_condition_agent),
        ("Standard of Care",    pr.standard_care,       meta.standard_care_agent),
        ("Emerging Treatments", _treatments_result(sr), meta.treatment_researcher_agent),
        ("Healthcare Providers", pr.hospital,           meta.hospital_agent),
    ]

    blocks: list[str] = []
    populated: list[str] = []
    missing: list[str] = []

    for name, result, agent_meta in sections:
        block, is_populated = _build_section(name, result, agent_meta)
        blocks.append(block)
        (populated if is_populated else missing).append(name)

    return "\n\n".join(blocks), populated, missing


def _treatments_result(sr) -> Optional[AgentResult]:
    """Wrap the treatments string into an AgentResult for uniform section building."""
    if not sr.treatments:
        return None
    return AgentResult(value=sr.treatments, confidence=None, source_excerpt=None)


# ── Prompt ────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """You are a medical briefing specialist writing a structured clinical briefing.
Using ONLY the findings provided below, write a professional briefing using this exact template:

## Medical Condition
[Finding from Medical Condition section. If NOT AVAILABLE, write: 'Unable to determine — data was unavailable or agent failed.']

## Standard of Care
[Finding from Standard of Care section. If NOT AVAILABLE, write the reason.]

## Emerging Treatments
[Finding from Emerging Treatments section. If NOT AVAILABLE, write the reason.]

## Healthcare Providers
[Finding from Healthcare Providers section. If NOT AVAILABLE, write the reason.]

## Data Quality Notes
[List any sections with low confidence, missing data, or failures. If all sections populated successfully, write 'All sections populated.']

CRITICAL RULES:
- Do NOT add information that is not in the provided findings.
- Do NOT remove or rename any section heading.
- Each finding must stay attributed to its source section.
- Do NOT include any patient names or identifiers."""


# ── Main debriefing agent ─────────────────────────────────────────────────────

@traceable(name="debriefing_agent")
def run_debriefing_agent(state: HealthcareState) -> DebriefingOutput:
    """
    Aggregate all agent results into a structured clinical briefing.
    Uses a fixed template — every section is always present, missing data is explicit.
    Single LLM call. Retries up to MAX_RETRIES on failure.
    """
    meta = AgentMetadata(status="pending", started_at=datetime.now(timezone.utc))
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    context, populated, missing = _build_context(state)
    is_stale = state.cache.is_stale or state.cache.cache_version == "unknown"

    if is_stale:
        logger.warning(
            "%s: cache_version is '%s' — briefing may be based on outdated policy data",
            AGENT_NAME, state.cache.cache_version,
        )

    logger.info(
        "%s: sections populated=%s, missing=%s",
        AGENT_NAME, populated, missing,
    )

    last_error: Optional[Exception] = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": f"Agent findings:\n\n{context}"},
                ],
                temperature=0,  # deterministic — consistency over creativity
            )

            briefing = response.choices[0].message.content.strip()

            if not briefing:
                raise ValueError("LLM returned an empty briefing")

            # Append stale cache warning directly to briefing so clinician sees it
            if is_stale:
                briefing += (
                    f"\n\n---\n**WARNING:** This briefing was generated using policy data "
                    f"version '{state.cache.cache_version}', which may be outdated. "
                    f"Please re-run once the latest policy manual is loaded."
                )

            meta.status = "success"
            meta.ended_at = datetime.now(timezone.utc)
            logger.info("%s: briefing generated successfully", AGENT_NAME)

            return DebriefingOutput(
                briefing=briefing,
                sections_populated=populated,
                sections_missing=missing,
                is_stale=is_stale,
                metadata=meta,
            )

        except Exception as e:
            last_error = e
            logger.warning("%s: attempt %d/%d failed — %s", AGENT_NAME, attempt, MAX_RETRIES, e)

    # All retries exhausted — return a safe fallback briefing, never crash
    logger.error("%s: all retries failed — returning fallback briefing", AGENT_NAME)
    meta.status = "failed"
    meta.ended_at = datetime.now(timezone.utc)
    meta.error = str(last_error)

    fallback = (
        "## Briefing Unavailable\n"
        "The briefing could not be generated due to a system error. "
        "Please retry or contact support.\n\n"
        f"## Data Quality Notes\n"
        f"Sections populated: {populated}\n"
        f"Sections missing: {missing}"
    )

    return DebriefingOutput(
        briefing=fallback,
        sections_populated=populated,
        sections_missing=missing,
        is_stale=is_stale,
        metadata=meta,
    )
