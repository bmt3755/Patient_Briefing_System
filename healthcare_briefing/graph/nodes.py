from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from langsmith import traceable

from ..state.schema import (
    HealthcareState,
    AgentMetadata,
    ParallelResultsSection,
)
from ..agents.base_agent import AgentOutput
from ..agents.medical_condition import run_medical_condition_agent
from ..agents.standard_care import run_standard_care_agent
from ..agents.hospital import run_hospital_agent
from ..agents.treatment_researcher import run_treatment_researcher_agent
from ..agents.debriefing import run_debriefing_agent
from ..observability.audit import (
    log_phi_confirmation,
    log_pipeline_blocked,
    log_agent_result,
    log_run_summary,
)

logger = logging.getLogger(__name__)


def _failed_output(name: str, error: str) -> AgentOutput:
    """Safe fallback AgentOutput for an agent that raised unexpectedly."""
    now = datetime.now(timezone.utc)
    return AgentOutput(
        agent_name=name,
        result=None,
        metadata=AgentMetadata(
            status="failed",
            started_at=now,
            ended_at=now,
            error=error,
        ),
    )


# ── Node 1: Supervisor ────────────────────────────────────────────────────────

@traceable(name="supervisor_node")
def supervisor_node(state: HealthcareState) -> dict:
    """
    Gate node — must run first.
    Blocks the entire pipeline if PHI redaction has not been confirmed.
    Logs the PHI confirmation to the audit trail on success.
    """
    if not state.security.redaction_confirmed:
        reason = "redaction_confirmed is False — PHI may not be masked"
        log_pipeline_blocked(state, reason)
        logger.error("SUPERVISOR: pipeline blocked — %s", reason)

        # Mark every agent as skipped so the conditional router stops the graph
        blocked = AgentMetadata(
            status="skipped",
            started_at=datetime.now(timezone.utc),
            ended_at=datetime.now(timezone.utc),
            error=reason,
        )
        return {
            "metadata": state.metadata.model_copy(update={
                "medical_condition_agent": blocked,
                "standard_care_agent": blocked,
                "hospital_agent": blocked,
                "treatment_researcher_agent": blocked,
                "debriefing_agent": blocked,
            })
        }

    log_phi_confirmation(state)
    logger.info("SUPERVISOR: PHI confirmed — pipeline approved (run_id=%s)", state.metadata.run_id)
    return {}


# ── Node 2: Parallel runner ───────────────────────────────────────────────────

@traceable(name="parallel_runner_node")
def parallel_runner_node(state: HealthcareState) -> dict:
    """
    Run Medical Condition, Standard Care, and Hospital agents simultaneously using threads.
    A failure in one agent never stops the other two.
    """
    agent_fns = {
        "medical_condition": run_medical_condition_agent,
        "standard_care": run_standard_care_agent,
        "hospital": run_hospital_agent,
    }

    results: dict[str, AgentOutput] = {}

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(fn, state): name for name, fn in agent_fns.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                results[name] = future.result()
            except Exception as e:
                logger.error("Agent %s raised unexpectedly: %s", name, e)
                results[name] = _failed_output(name, str(e))

    for name, output in results.items():
        log_agent_result(name, output)

    med  = results["medical_condition"]
    sc   = results["standard_care"]
    hosp = results["hospital"]

    return {
        "parallel_results": ParallelResultsSection(
            medical_condition=med.result,
            standard_care=sc.result,
            hospital=hosp.result,
        ),
        "metadata": state.metadata.model_copy(update={
            "medical_condition_agent": med.metadata,
            "standard_care_agent": sc.metadata,
            "hospital_agent": hosp.metadata,
        }),
    }


# ── Node 3: Treatment researcher ──────────────────────────────────────────────

@traceable(name="treatment_researcher_node")
def treatment_researcher_node(state: HealthcareState) -> dict:
    """
    Run the Treatment Researcher agent.
    Sequential — waits for parallel results; confidence gate enforced inside the agent.
    """
    try:
        output = run_treatment_researcher_agent(state)
    except Exception as e:
        logger.error("Treatment researcher raised unexpectedly: %s", e)
        output = _failed_output("treatment_researcher_agent", str(e))

    log_agent_result("treatment_researcher", output)

    return {
        "sequential_results": state.sequential_results.model_copy(update={
            "treatments": output.result.value if output.result else None,
        }),
        "metadata": state.metadata.model_copy(update={
            "treatment_researcher_agent": output.metadata,
        }),
    }


# ── Node 4: Debriefing ────────────────────────────────────────────────────────

@traceable(name="debriefing_node")
def debriefing_node(state: HealthcareState) -> dict:
    """
    Run the Debriefing agent — aggregates all results into the final structured briefing.
    Records total run duration and writes the final audit log entry.
    """
    try:
        output = run_debriefing_agent(state)
    except Exception as e:
        logger.error("Debriefing agent raised unexpectedly: %s", e)
        from ..agents.debriefing import DebriefingOutput
        output = DebriefingOutput(
            briefing=(
                "## Briefing Unavailable\n"
                "A system error prevented the briefing from being generated. "
                "Please retry or contact support."
            ),
            sections_populated=[],
            sections_missing=["Medical Condition", "Standard of Care", "Emerging Treatments", "Healthcare Providers"],
            is_stale=state.cache.is_stale,
            metadata=AgentMetadata(
                status="failed",
                started_at=datetime.now(timezone.utc),
                ended_at=datetime.now(timezone.utc),
                error=str(e),
            ),
        )

    # Compute total wall-clock duration from first parallel agent start
    start_time = state.metadata.medical_condition_agent.started_at
    duration = (
        (datetime.now(timezone.utc) - start_time).total_seconds()
        if start_time else None
    )

    updated_meta = state.metadata.model_copy(update={
        "debriefing_agent": output.metadata,
        "total_run_duration_seconds": duration,
    })

    # Build the final state before logging so the summary log has complete data
    final_state_snapshot = state.model_copy(update={
        "metadata": updated_meta,
        "cache": state.cache,
    })
    log_run_summary(final_state_snapshot, output)

    return {
        "sequential_results": state.sequential_results.model_copy(update={
            "debrief": output.briefing,
        }),
        "metadata": updated_meta,
    }
