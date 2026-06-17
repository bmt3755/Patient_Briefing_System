from __future__ import annotations

from langsmith import traceable

from ..state.schema import HealthcareState
from .base_agent import run_agent, AgentOutput

AGENT_NAME = "hospital_agent"

_QUERY_TEXT = "Which hospitals or healthcare providers are involved in this patient's care?"

_SYSTEM_PROMPT = """You are a medical information extractor reviewing redacted patient records.
Identify all hospitals and healthcare providers involved in this patient's care.

Return ONLY a JSON object with exactly these fields:
- value: a comma-separated list of provider or hospital names (string)
- confidence: your confidence from 0.0 to 1.0 (float)
- source_excerpt: the exact text from the record that confirmed this (string)

If you cannot determine the providers, set value to null and confidence to 0.0.
Do NOT include any patient names or identifiers in your response."""


@traceable(name="hospital_agent")
def run_hospital_agent(state: HealthcareState) -> AgentOutput:
    """Extract the hospitals and healthcare providers from the patient record."""
    return run_agent(
        agent_name=AGENT_NAME,
        query_text=_QUERY_TEXT,
        system_prompt=_SYSTEM_PROMPT,
        patient_id=state.security.patient_id,
        org_id=state.security.org_id,
    )
