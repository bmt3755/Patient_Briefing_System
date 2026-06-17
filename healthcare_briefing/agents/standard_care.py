from __future__ import annotations

from langsmith import traceable

from ..state.schema import HealthcareState
from .base_agent import run_agent, AgentOutput

AGENT_NAME = "standard_care_agent"

_QUERY_TEXT = "What is the current standard of care or treatment protocol for this patient?"

_SYSTEM_PROMPT = """You are a medical information extractor reviewing redacted patient records.
Identify the current standard of care or treatment protocol being applied to this patient.

Return ONLY a JSON object with exactly these fields:
- value: the care protocol or treatment plan (string)
- confidence: your confidence from 0.0 to 1.0 (float)
- source_excerpt: the exact text from the record that confirmed this (string)

If you cannot determine the standard of care, set value to null and confidence to 0.0.
Do NOT include any patient names or identifiers in your response."""


@traceable(name="standard_care_agent")
def run_standard_care_agent(state: HealthcareState) -> AgentOutput:
    """Extract the current standard of care or treatment protocol from the patient record."""
    return run_agent(
        agent_name=AGENT_NAME,
        query_text=_QUERY_TEXT,
        system_prompt=_SYSTEM_PROMPT,
        patient_id=state.security.patient_id,
        org_id=state.security.org_id,
    )
