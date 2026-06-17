from __future__ import annotations

import logging
from datetime import datetime, timezone

from langsmith import traceable

from ..state.schema import HealthcareState, AgentMetadata
from .base_agent import run_agent, AgentOutput

logger = logging.getLogger(__name__)

AGENT_NAME = "treatment_researcher_agent"
CONFIDENCE_GATE = 0.6  # Standard Care Agent must meet this before this agent runs


def _build_system_prompt(condition: str) -> str:
    """Build the prompt with the confirmed condition embedded."""
    return f"""You are a medical research specialist reviewing a patient case.
The patient's confirmed medical condition is: {condition}

You have been provided with relevant excerpts from the patient's records.
Using BOTH the provided excerpts AND your medical knowledge, identify the most promising
emerging treatments and clinical developments for this condition in the healthcare industry.

Return ONLY a JSON object with exactly these fields:
- value: a structured summary of emerging treatments (string)
- confidence: your overall confidence from 0.0 to 1.0 (float)
- source_excerpt: the most relevant text from the provided records that informed your response (string)

If you cannot identify emerging treatments, set value to null and confidence to 0.0.
Do NOT include any patient names or identifiers in your response."""


def _skipped(reason: str) -> AgentOutput:
    """Return a clean skipped output — agent was intentionally not run, not a failure."""
    now = datetime.now(timezone.utc)
    logger.warning("%s: skipped — %s", AGENT_NAME, reason)
    return AgentOutput(
        agent_name=AGENT_NAME,
        result=None,
        metadata=AgentMetadata(
            status="skipped",
            started_at=now,
            ended_at=now,
            error=reason,
        ),
    )


@traceable(name="treatment_researcher_agent")
def run_treatment_researcher_agent(state: HealthcareState) -> AgentOutput:
    """
    Research emerging treatments for the confirmed condition.
    Runs only if the Standard Care Agent succeeded with confidence >= CONFIDENCE_GATE.
    Single LLM call that combines patient record context with gpt-4o-mini's broader knowledge.
    """
    sc_result = state.parallel_results.standard_care
    sc_meta = state.metadata.standard_care_agent

    # Gate 1 — Standard Care Agent must have succeeded
    if sc_meta.status != "success" or sc_result is None:
        return _skipped("Standard Care Agent did not succeed — no confirmed condition to research")

    # Gate 2 — confidence must meet the threshold
    confidence = sc_result.confidence or 0.0
    if confidence < CONFIDENCE_GATE:
        return _skipped(
            f"Standard Care confidence {confidence:.2f} is below gate {CONFIDENCE_GATE} "
            f"— treatment research on an uncertain condition risks a wrong briefing"
        )

    # Gate 3 — condition value must not be empty
    condition = sc_result.value
    if not condition or not condition.strip():
        return _skipped("Standard Care Agent returned an empty condition value")

    logger.info(
        "%s: gates passed — researching treatments for '%s' (upstream confidence=%.2f)",
        AGENT_NAME, condition, confidence,
    )

    return run_agent(
        agent_name=AGENT_NAME,
        query_text=f"Emerging treatments and clinical developments for {condition}",
        system_prompt=_build_system_prompt(condition),
        patient_id=state.security.patient_id,
        org_id=state.security.org_id,
    )
