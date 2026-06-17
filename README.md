# Healthcare Briefing System

A HIPAA-conscious **multi-agent pipeline** that turns a patient health-record PDF into a
structured clinical briefing — redacting PHI before any data reaches a model, retrieving
context under strict patient/organisation access control, and orchestrating a team of
extraction agents through a LangGraph **supervisor** pipeline with a full compliance audit
trail.

> Built for clinical-operations and care-coordination teams who need a fast, auditable
> summary of a patient record without exposing protected health information (PHI) to a
> third-party LLM.

> **Prototype / demonstration only.** This is not a medical device and is not intended for
> clinical use. See [`LICENSE`](LICENSE).

---

## What it does

Given a patient health-record PDF, a patient ID, and an organisation ID, the system:

1. **Extracts** text from the PDF (digital text first, OCR fallback for scanned pages).
2. **Redacts PHI** — SSNs, phone numbers, emails, dates, MRNs, DOBs, patient IDs and
   provider names are masked. The original text is preserved internally but **never
   forwarded to any agent or LLM**.
3. **Chunks, embeds, and stores** the redacted text in a ChromaDB vector store, tagging
   every chunk with `patient_id` and `org_id` access-control metadata.
4. **Runs a multi-agent LangGraph pipeline** that extracts the medical condition, standard
   of care, and providers in parallel, researches emerging treatments (only when the
   upstream condition is confident enough), and aggregates everything into a fixed-template
   clinical briefing.
5. **Surfaces a briefing** in a Streamlit UI with per-agent status, confidence scores, a
   stale-policy warning, and a collapsible audit detail panel — while writing a separate,
   PHI-free compliance audit log.

---

## System flow (overall)

<p align="center">
  <a href="docs/system_flow.png">
    <img src="docs/system_flow.png" alt="System flow — overall" width="640">
  </a>
</p>

## Detailed flow

<p align="center">
  <a href="docs/detailed_flow.png">
    <img src="docs/detailed_flow.png" alt="Detailed flow" width="640">
  </a>
</p>

<sub>Click either diagram to view it full size.</sub>

---

## Architecture pattern

A **supervisor / orchestrator-worker** multi-agent pattern on top of a linear RAG ingestion
pipeline:

- **Ingestion (ETL + RAG indexing)** — a deterministic, fail-soft pipeline: load → redact →
  chunk → embed → store. Each stage is a pure function returning a validated Pydantic model.
- **Supervisor gate** — the graph's entry node. It refuses to run the agents unless PHI
  redaction has been confirmed, marking every downstream agent `skipped` and routing
  straight to `END` if not.
- **Parallel fan-out** — three independent extraction agents run concurrently in a thread
  pool. A failure in one never stops the others.
- **Sequential refinement** — the treatment researcher runs only after the parallel stage and
  only behind a **confidence gate** (standard-care confidence ≥ 0.6).
- **Aggregation** — the debriefing agent merges all results into a fixed-section template,
  explicitly labelling any missing or failed section rather than fabricating content.

The full rationale — technical decision → business consequence → risk/cost impact — is in
[`business_impact.md`](business_impact.md).

---

## Components

### Agents (`healthcare_briefing/agents/`)

| Agent | Role | Notes |
|-------|------|-------|
| `medical_condition_agent` | Extracts the primary diagnosis | Parallel |
| `standard_care_agent` | Extracts the current care protocol | Parallel; its confidence gates the researcher |
| `hospital_agent` | Extracts hospitals / providers | Parallel |
| `treatment_researcher_agent` | Researches emerging treatments for the confirmed condition | Sequential; runs only if standard-care confidence ≥ 0.6 |
| `debriefing_agent` | Aggregates all findings into the final briefing | Fixed template; never fabricates missing data |

All parallel agents share `base_agent.run_agent`: embed the query → ACL-filtered vector
search → `gpt-4o-mini` call (`temperature=0`, JSON response) → parse, with bounded retries
and a guaranteed non-crashing failure result.

### Graph (`healthcare_briefing/graph/`)

- `nodes.py` — `supervisor_node`, `parallel_runner_node`, `treatment_researcher_node`,
  `debriefing_node`.
- `graph.py` — builds and compiles the LangGraph `StateGraph`; a conditional edge routes to
  `END` when the supervisor blocks the run.

### Ingestion (`healthcare_briefing/ingestion/`)

`pdf_loader` (PyMuPDF + OCR fallback) → `redactor` (regex PHI masking) → `chunker`
(sliding window with ACL tags) → `embedder` (batched OpenAI embeddings) → `vector_store`
(ChromaDB with mandatory ACL filters on every query).

### State (`healthcare_briefing/state/schema.py`)

A typed Pydantic state tree: `SecuritySection` (the PHI guardrail), `ParallelResultsSection`,
`SequentialResultsSection`, `MetadataSection` (per-agent status + run timing), and
`CacheSection` (policy-version staleness). Validators reject blank ACL fields and
out-of-range confidence values.

### Observability (`healthcare_briefing/observability/audit.py`)

A dedicated `healthcare.audit` logger writes JSON events — PHI confirmation, per-agent
results, pipeline blocks, and run summaries — recording **status and confidence only, never
the extracted findings**. Every node and ingestion stage is wrapped with LangSmith
`@traceable`.

### Frontend (`frontend/`)

A Streamlit app (`app.py`) that drives the pipeline step by step via `pipeline_runner.py`,
showing live progress, per-agent status badges, confidence metrics, a stale-policy banner,
the final briefing, and a collapsible audit panel.

---

## Tech stack

- **Orchestration:** LangGraph
- **Observability:** LangSmith (`@traceable` tracing) + a separate PHI-free audit log
- **LLM:** OpenAI `gpt-4o-mini` (extraction, research, debriefing)
- **Embeddings:** OpenAI `text-embedding-3-small`
- **Vector store:** ChromaDB (persistent, cosine similarity, ACL metadata)
- **PDF / OCR:** PyMuPDF (`fitz`), pytesseract, Pillow
- **Validation / state:** Pydantic v2
- **Frontend:** Streamlit
- **Test data:** fpdf2 (synthetic record generator)

---

## Project structure

```
healthcare_briefing/
├── agents/            # 5 agents + shared base_agent
├── graph/             # LangGraph nodes + compiled pipeline
├── ingestion/         # load → redact → chunk → embed → store
├── observability/     # PHI-free compliance audit logging
└── state/             # Pydantic state schema (single source of truth)
frontend/              # Streamlit app + step runner
tests/                 # end-to-end test + synthetic PDF generator
```

---

## Setup

### 1. Prerequisites

- Python 3.10+
- An OpenAI API key
- *(Optional)* a LangSmith API key for tracing
- *(Optional)* [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) on your `PATH`
  — only needed for **scanned** PDFs. Digital PDFs work without it.

### 2. Install

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure environment

```bash
cp .env.example .env
```

Then fill in `.env`:

```
OPENAI_API_KEY=sk-...
LANGSMITH_TRACING=true            # optional
LANGSMITH_API_KEY=...             # optional
LANGSMITH_PROJECT=healthcare-briefing-prototype
VECTOR_STORE_PATH=./chroma_store
```

### 4. Generate sample data

The synthetic patient record is not committed — generate it locally:

```bash
python tests/data/generate_sample_pdf.py
```

This writes `tests/data/sample_patient_record.pdf` with intentional synthetic PHI (so the
redactor can be verified) and realistic medical content (so the agents have something to
extract).

---

## Running it

### Streamlit UI

```bash
streamlit run frontend/app.py
```

Upload a patient-record PDF, enter a patient ID and organisation ID, and click
**Generate Briefing**.

### End-to-end test (CLI)

```bash
python tests/test_e2e.py
```

Runs the full flow — PDF → ingestion → LangGraph → structured briefing — printing each stage
and writing a compliance audit log to `tests/audit_e2e.log`. If LangSmith is configured,
every step is traced under your `LANGSMITH_PROJECT`.

---

## Security & privacy notes

- PHI is redacted **before** any text reaches a model; original text never leaves the
  `SecuritySection`.
- Every vector-store query is rejected unless it carries both `patient_id` and `org_id`,
  preventing cross-patient and cross-tenant leakage.
- Audit logs record run metadata, status, and confidence — **never** the extracted findings.
- The regex redactor is a prototype-grade safeguard. A production deployment would replace it
  with a trained PHI/NER de-identification service (e.g. Microsoft Presidio), as noted in the
  redactor source.

---

## License

All Rights Reserved — see [`LICENSE`](LICENSE). Provided for portfolio viewing and
evaluation only.
