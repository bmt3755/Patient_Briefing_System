from __future__ import annotations

from typing import Optional, Literal
from datetime import datetime
import uuid

from pydantic import BaseModel, Field, field_validator


# ── Shared agent result (used by all parallel agents) ─────────────────────────

class AgentResult(BaseModel):
    value: Optional[str] = None
    confidence: Optional[float] = None
    source_excerpt: Optional[str] = None

    @field_validator("confidence")
    @classmethod
    def confidence_in_range(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not (0.0 <= v <= 1.0):
            raise ValueError("confidence must be between 0.0 and 1.0")
        return v


# ── Per-agent run tracking ────────────────────────────────────────────────────

class AgentMetadata(BaseModel):
    status: Literal["pending", "success", "failed", "skipped"] = "pending"
    started_at: Optional[datetime] = None
    ended_at: Optional[datetime] = None
    error: Optional[str] = None


# ── Sections ──────────────────────────────────────────────────────────────────

class SecuritySection(BaseModel):
    """PHI guardrail — original_text never leaves this section and is never passed to any agent or LLM."""
    original_text: str
    redacted_text: str
    patient_id: str
    org_id: str
    redaction_confirmed: bool = False  # graph entry checks this before any agent runs

    @field_validator("patient_id", "org_id")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("patient_id and org_id are required and cannot be blank")
        return v


class ParallelResultsSection(BaseModel):
    medical_condition: Optional[AgentResult] = None
    standard_care: Optional[AgentResult] = None
    hospital: Optional[AgentResult] = None


class SequentialResultsSection(BaseModel):
    treatments: Optional[str] = None
    debrief: Optional[str] = None


class MetadataSection(BaseModel):
    run_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    medical_condition_agent: AgentMetadata = Field(default_factory=AgentMetadata)
    standard_care_agent: AgentMetadata = Field(default_factory=AgentMetadata)
    hospital_agent: AgentMetadata = Field(default_factory=AgentMetadata)
    treatment_researcher_agent: AgentMetadata = Field(default_factory=AgentMetadata)
    debriefing_agent: AgentMetadata = Field(default_factory=AgentMetadata)
    total_run_duration_seconds: Optional[float] = None


class CacheSection(BaseModel):
    cache_version: str = "unknown"
    is_stale: bool = False  # set True when cache_version is "unknown" or outdated


# ── Input model (front-door validation before graph starts) ───────────────────

class PatientInput(BaseModel):
    """Validates the raw incoming request. Redaction step converts this into HealthcareState."""
    pdf_bytes: bytes
    patient_id: str
    org_id: str
    cache_version: str = "unknown"

    @field_validator("patient_id", "org_id")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("patient_id and org_id are required and cannot be blank")
        return v


# ── Root state ────────────────────────────────────────────────────────────────

class HealthcareState(BaseModel):
    """Root LangGraph state for the healthcare briefing system."""
    security: SecuritySection
    parallel_results: ParallelResultsSection = Field(default_factory=ParallelResultsSection)
    sequential_results: SequentialResultsSection = Field(default_factory=SequentialResultsSection)
    metadata: MetadataSection = Field(default_factory=MetadataSection)
    cache: CacheSection = Field(default_factory=CacheSection)
