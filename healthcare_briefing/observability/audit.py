from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from ..state.schema import HealthcareState
from ..agents.base_agent import AgentOutput
from ..agents.debriefing import DebriefingOutput

# Separate logger for compliance audit trail — never mixed with debug logs
audit_logger = logging.getLogger("healthcare.audit")


def log_phi_confirmation(state: HealthcareState) -> None:
    """
    Log that PHI redaction was confirmed before any agent or LLM received data.
    This is the compliance evidence that original_text never reached the pipeline.
    """
    audit_logger.info(json.dumps({
        "event": "phi_redaction_confirmed",
        "run_id": state.metadata.run_id,
        "patient_id": state.security.patient_id,
        "org_id": state.security.org_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }))


def log_agent_result(agent_name: str, output: AgentOutput) -> None:
    """
    Log agent outcome for audit trail.
    Confidence and status are logged — actual finding values are NOT logged to avoid PHI in logs.
    """
    audit_logger.info(json.dumps({
        "event": "agent_result",
        "agent": agent_name,
        "status": output.metadata.status,
        "confidence": output.result.confidence if output.result else None,
        "error": output.metadata.error,
        "started_at": output.metadata.started_at.isoformat() if output.metadata.started_at else None,
        "ended_at": output.metadata.ended_at.isoformat() if output.metadata.ended_at else None,
    }))


def log_pipeline_blocked(state: HealthcareState, reason: str) -> None:
    """Log when the supervisor blocks the pipeline — always an audit event."""
    audit_logger.warning(json.dumps({
        "event": "pipeline_blocked",
        "run_id": state.metadata.run_id,
        "patient_id": state.security.patient_id,
        "org_id": state.security.org_id,
        "reason": reason,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }))


def log_run_summary(state: HealthcareState, debrief_output: DebriefingOutput) -> None:
    """
    Log the complete run summary on finish.
    Records which sections were populated, which failed, cache staleness, and total duration.
    """
    audit_logger.info(json.dumps({
        "event": "run_complete",
        "run_id": state.metadata.run_id,
        "patient_id": state.security.patient_id,
        "org_id": state.security.org_id,
        "sections_populated": debrief_output.sections_populated,
        "sections_missing": debrief_output.sections_missing,
        "cache_version": state.cache.cache_version,
        "is_stale": debrief_output.is_stale,
        "total_run_duration_seconds": state.metadata.total_run_duration_seconds,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }))
