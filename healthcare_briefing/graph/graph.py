from __future__ import annotations

import logging

from langgraph.graph import StateGraph, END

from ..state.schema import HealthcareState
from .nodes import (
    supervisor_node,
    parallel_runner_node,
    treatment_researcher_node,
    debriefing_node,
)

logger = logging.getLogger(__name__)


# ── Conditional router ────────────────────────────────────────────────────────

def _route_after_supervisor(state: HealthcareState) -> str:
    """
    Route to parallel agents if the supervisor approved the run.
    Route to END if the supervisor blocked it (all agents will be marked skipped).
    """
    if state.metadata.medical_condition_agent.status == "skipped":
        logger.warning("Graph: supervisor blocked pipeline — routing to END")
        return "end"
    return "parallel_runner"


# ── Graph builder ─────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Build and compile the LangGraph pipeline.

    Flow:
        supervisor
            ↓ (approved)
        parallel_runner   ← Medical Condition + Standard Care + Hospital (concurrent)
            ↓
        treatment_researcher   ← waits for Standard Care result
            ↓
        debriefing             ← aggregates all results into final briefing
            ↓
        END
    """
    graph = StateGraph(HealthcareState)

    # Register nodes
    graph.add_node("supervisor",            supervisor_node)
    graph.add_node("parallel_runner",       parallel_runner_node)
    graph.add_node("treatment_researcher",  treatment_researcher_node)
    graph.add_node("debriefing",            debriefing_node)

    # Entry point
    graph.set_entry_point("supervisor")

    # Supervisor → approved or blocked
    graph.add_conditional_edges(
        "supervisor",
        _route_after_supervisor,
        {
            "parallel_runner": "parallel_runner",
            "end": END,
        },
    )

    # Sequential edges after parallel runner
    graph.add_edge("parallel_runner",      "treatment_researcher")
    graph.add_edge("treatment_researcher", "debriefing")
    graph.add_edge("debriefing",           END)

    compiled = graph.compile()
    logger.info("Graph compiled successfully")
    return compiled


# ── Single shared instance ────────────────────────────────────────────────────

# Import this to run the pipeline: from healthcare_briefing.graph import pipeline
pipeline = build_graph()
