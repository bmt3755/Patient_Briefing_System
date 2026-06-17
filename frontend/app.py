"""
Healthcare Briefing System — Streamlit frontend.
Run with:  streamlit run frontend/app.py
"""

import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment and resolve project root
load_dotenv(Path(__file__).parent.parent / ".env")
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from frontend.pipeline_runner import (
    step_load, step_redact, step_chunk,
    step_embed, step_store, step_build_state, step_run_graph,
)

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Healthcare Briefing System",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Inject CSS
css_path = Path(__file__).parent / "styles.css"
st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)


# ── Header ────────────────────────────────────────────────────────────────────

st.title("Healthcare Briefing System")
st.caption("Upload a patient health record PDF to generate a structured clinical briefing.")
st.divider()


# ── Input form ────────────────────────────────────────────────────────────────

col_file, col_pid, col_oid = st.columns([3, 1.5, 1.5])

with col_file:
    uploaded_file = st.file_uploader(
        "Patient Health Record (PDF)",
        type=["pdf"],
        help="PHI will be automatically redacted before any processing.",
    )

with col_pid:
    patient_id = st.text_input("Patient ID", placeholder="e.g. PATIENT-001")

with col_oid:
    org_id = st.text_input("Organisation ID", placeholder="e.g. CITY-GENERAL")

ready = bool(uploaded_file and patient_id.strip() and org_id.strip())
run_clicked = st.button("Generate Briefing", type="primary", disabled=not ready)

st.divider()


# ── Pipeline execution ────────────────────────────────────────────────────────

if run_clicked and ready:
    st.session_state.pop("result", None)  # clear previous run

    pdf_bytes = uploaded_file.read()
    error = None

    with st.status("Running pipeline...", expanded=True) as status:
        try:
            st.write("Loading PDF...")
            doc = step_load(pdf_bytes)
            st.write(f"PDF loaded — {doc.total_pages} page(s), {len(doc.failed_pages)} failed")

            st.write("Redacting PHI...")
            redaction = step_redact(doc)
            tags = set(t for p in redaction.pages for t in p.entities_redacted)
            st.write(f"PHI redacted — tags found: {', '.join(sorted(tags)) or 'none'}")

            st.write("Chunking text...")
            chunks = step_chunk(redaction, patient_id.strip(), org_id.strip())
            st.write(f"Chunked into {chunks.total_chunks} segment(s)")

            st.write("Generating embeddings...")
            embeddings = step_embed(chunks)
            st.write(f"Embedded {len(embeddings.embedded_chunks)} chunk(s)")

            st.write("Storing in vector database...")
            store = step_store(embeddings)
            st.write(f"Stored {store.stored_count} chunk(s) with ACL tags")

            st.write("Building initial state...")
            initial_state = step_build_state(redaction, patient_id.strip(), org_id.strip())

            st.write("Running agents...")
            final_state = step_run_graph(initial_state)

            st.session_state["result"] = final_state
            status.update(label="Briefing generated successfully", state="complete", expanded=False)

        except Exception as e:
            error = str(e)
            status.update(label=f"Pipeline failed: {e}", state="error", expanded=True)

    if error:
        st.error(f"**Error:** {error}")


# ── Results ───────────────────────────────────────────────────────────────────

if "result" in st.session_state:
    state = st.session_state["result"]
    meta  = state.metadata
    pr    = state.parallel_results
    sr    = state.sequential_results

    # ── Stale cache warning ───────────────────────────────────────────────────
    if state.cache.is_stale:
        st.markdown(
            f'<div class="stale-warning">⚠ This briefing was generated using policy data '
            f'version <b>{state.cache.cache_version}</b>, which may be outdated. '
            f'Re-run after updating the policy manual.</div>',
            unsafe_allow_html=True,
        )
        st.write("")

    # ── Agent status panel ────────────────────────────────────────────────────
    st.subheader("Agent Results")

    agent_rows = [
        ("Medical Condition",    meta.medical_condition_agent,    pr.medical_condition),
        ("Standard of Care",     meta.standard_care_agent,        pr.standard_care),
        ("Healthcare Providers", meta.hospital_agent,             pr.hospital),
        ("Treatment Research",   meta.treatment_researcher_agent, None),
        ("Debriefing",           meta.debriefing_agent,           None),
    ]

    cols = st.columns(len(agent_rows))
    for col, (name, agent_meta, result) in zip(cols, agent_rows):
        with col:
            confidence = (
                f"{result.confidence:.0%}" if result and result.confidence is not None else "—"
            )
            badge_class = {
                "success": "badge-success",
                "failed":  "badge-failed",
                "skipped": "badge-skipped",
            }.get(agent_meta.status, "")

            st.markdown(f"**{name}**")
            st.markdown(
                f'<span class="{badge_class}">{agent_meta.status.upper()}</span>',
                unsafe_allow_html=True,
            )
            if confidence != "—":
                st.metric(label="Confidence", value=confidence)
            if agent_meta.error:
                st.caption(f"Note: {agent_meta.error}")

    # ── Run summary ───────────────────────────────────────────────────────────
    duration = meta.total_run_duration_seconds
    run_id   = meta.run_id
    st.caption(
        f"Run ID: `{run_id}` | "
        f"Duration: {duration:.1f}s | "
        f"Cache version: {state.cache.cache_version}"
    )

    st.divider()

    # ── Final briefing ────────────────────────────────────────────────────────
    st.subheader("Clinical Briefing")

    if sr.debrief:
        st.markdown(
            f'<div class="briefing-box">{sr.debrief}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning("No briefing was generated. Check agent statuses above.")

    # ── Audit detail (collapsed by default) ──────────────────────────────────
    with st.expander("Audit Details"):
        st.write("**PHI tags redacted:**")
        for name, agent_meta, _ in agent_rows:
            started = agent_meta.started_at.strftime("%H:%M:%S") if agent_meta.started_at else "—"
            ended   = agent_meta.ended_at.strftime("%H:%M:%S")   if agent_meta.ended_at   else "—"
            st.write(f"- **{name}**: {agent_meta.status} | {started} → {ended}")
