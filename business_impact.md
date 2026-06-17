# Business Impact of Architecture Decisions

This document maps the **real engineering decisions implemented in this codebase** to their
business consequences and their risk/cost impact. Every entry points at code that actually
exists in the repository — nothing here is hypothetical.

The domain is healthcare, where the cost of a wrong or leaked output is measured in
regulatory penalties, patient safety, and clinician trust — not just engineering rework. The
decisions below are deliberately biased toward **containment of those downside costs**.

---

## 1. PHI is redacted before any model sees it, and a supervisor gate enforces it

**Where:** `ingestion/redactor.py`, `state/schema.py` (`SecuritySection`),
`graph/nodes.py` (`supervisor_node`).

**Technical reason.** `SecuritySection` stores `original_text` but it is never forwarded to
any agent or LLM — only `redacted_text` flows downstream. The redactor masks SSNs, phone
numbers, emails, dates, MRNs, DOBs, patient IDs, and provider names. The graph's entry node,
`supervisor_node`, refuses to proceed unless `redaction_confirmed` is `True`; if it is not,
every agent is marked `skipped` and the run routes straight to `END`.

**Business consequence.** Protected Health Information never leaves the trust boundary to
reach a third-party LLM API. De-identification is a hard precondition, not a best-effort
convention — a misconfigured or failed redaction stops the pipeline instead of silently
leaking data.

**Risk / cost impact.** A single PHI disclosure to an external API is a reportable HIPAA
breach. Civil penalties run up to **$1.5M per violation category per year**, plus breach
notification, legal, and reputational costs that routinely reach seven figures. Making
redaction a gating condition converts a catastrophic, headline-grade risk into a blocked run.

---

## 2. Mandatory patient/org access control on every vector query

**Where:** `ingestion/vector_store.py` (`query_store`, `store_embeddings`),
`ingestion/chunker.py` (ACL validators).

**Technical reason.** Every chunk is stored with `patient_id` and `org_id` metadata, and
`query_store` raises before touching the store if either filter is missing, applying a
`{"$and": [...]}` filter on both. The chunker's Pydantic validators reject any chunk lacking
those fields.

**Business consequence.** In a shared, multi-tenant vector store, one patient's data can
never surface in another patient's — or another organisation's — briefing. Access control is
enforced at the data layer, not left to the caller to remember.

**Risk / cost impact.** A cross-patient retrieval is simultaneously a **privacy breach and a
clinical-safety event** (a briefing built on the wrong patient's record). Forcing the ACL
filter on every read removes the single most likely path to a wrong-patient incident, which
carries both regulatory liability and direct patient-harm exposure.

---

## 3. Confidence gate before researching treatments

**Where:** `agents/treatment_researcher.py` (`CONFIDENCE_GATE = 0.6`).

**Technical reason.** The treatment researcher runs only if the standard-care agent
*succeeded* **and** returned confidence ≥ 0.6 **and** a non-empty condition. Otherwise it
returns a clean `skipped` result with the reason recorded.

**Business consequence.** The system will not research or surface emerging treatments for a
condition it is not confident it identified correctly. It would rather present "not available,
confidence too low" than a confident-looking recommendation built on a shaky diagnosis.

**Risk / cost impact.** Emerging-treatment content is the highest-stakes output in the
briefing — the part most likely to influence a clinical decision. Gating it on upstream
confidence prevents compounding an extraction error into a **misleading treatment
recommendation**, the failure mode with the largest liability and patient-harm cost. It also
avoids spending tokens on low-value research for uncertain cases.

---

## 4. Fault isolation across the parallel agents

**Where:** `graph/nodes.py` (`parallel_runner_node`, `_failed_output`).

**Technical reason.** The three parallel agents run in a `ThreadPoolExecutor`; each future is
individually wrapped, and any exception is captured into a `failed` result via
`_failed_output`. One agent crashing never aborts the other two.

**Business consequence.** A transient failure in, say, provider extraction still yields a
briefing with the medical condition and standard of care populated and the failed section
clearly marked — instead of an all-or-nothing error screen.

**Risk / cost impact.** Higher **useful-output rate per run** directly reduces clinician
wait time and manual re-runs. Partial-but-honest results keep the tool usable under real-world
API flakiness, protecting adoption — the metric a portfolio/pilot is ultimately judged on.

---

## 5. Deterministic, schema-constrained LLM calls

**Where:** `agents/base_agent.py` (`_call_llm`), `agents/debriefing.py`.

**Technical reason.** Extraction calls use `temperature=0` with
`response_format={"type": "json_object"}`; returned confidence is clamped to `[0.0, 1.0]`
regardless of what the model emits. The debriefing call is likewise `temperature=0`.

**Business consequence.** The same record produces the same briefing, and downstream code can
trust the output shape. Reproducibility is a feature, not an accident — important when a
clinician or auditor asks "why did it say that?"

**Risk / cost impact.** Deterministic output makes runs **auditable and defensible**, reduces
parsing-failure retries (and their token cost), and removes a class of "the demo worked
yesterday" instability that erodes trust in an AI system.

---

## 6. Bounded retries with guaranteed non-crashing fallbacks

**Where:** `agents/base_agent.py` (`MAX_RETRIES = 2`), `agents/debriefing.py`,
`graph/nodes.py` (debriefing fallback).

**Technical reason.** LLM calls retry at most twice; on permanent failure an agent returns a
`failed` status rather than raising. The debriefing node has a fallback briefing, and even a
total debriefing crash is caught in the node and replaced with a safe "briefing unavailable"
message.

**Business consequence.** Transient API errors self-heal; permanent ones degrade gracefully.
The pipeline has no uncaught-exception path that shows a user a stack trace.

**Risk / cost impact.** Bounded retries cap **worst-case latency and token spend** (no
runaway retry loops), while the never-crash contract protects the user experience. Predictable
cost and predictable failure behaviour are what make the system safe to put in front of
non-engineers.

---

## 7. Fixed-template debriefing that refuses to fabricate

**Where:** `agents/debriefing.py` (`_SYSTEM_PROMPT`, `_build_context`).

**Technical reason.** The debriefing prompt enforces a fixed set of sections, instructs the
model to use *only* the provided findings, forbids adding or renaming sections, and a
`Data Quality Notes` section explicitly lists low-confidence, missing, or failed sections.
Missing data is rendered as "NOT AVAILABLE", not omitted.

**Business consequence.** A reader always sees the same structure and can immediately tell
what is missing or low-confidence. The system communicates the *boundaries of its own
knowledge* instead of papering over gaps with plausible text.

**Risk / cost impact.** Silent omission is the dangerous failure in clinical summarisation —
a reader assumes "absent" means "negative." Making absence explicit guards against **over-trust
in an incomplete briefing**, the kind of error that turns a helpful tool into a liability.

---

## 8. Stale-policy detection surfaced to the end user

**Where:** `state/schema.py` (`CacheSection`), `agents/debriefing.py`, `frontend/app.py`.

**Technical reason.** When `cache_version` is `"unknown"` or the cache is flagged stale, the
debriefing agent appends a visible warning to the briefing text, and the Streamlit UI renders
a separate stale-policy banner.

**Business consequence.** Clinicians are told, in-line, when a briefing may be based on
outdated policy/protocol data and prompted to re-run after the latest manual is loaded.

**Risk / cost impact.** Acting on a superseded care protocol is a real clinical-safety and
compliance risk. Surfacing staleness shifts that risk from a **silent, untracked failure** to
an explicit, user-acknowledged warning — cheap to implement, expensive to omit.

---

## 9. Compliance audit trail that is itself PHI-free

**Where:** `observability/audit.py`.

**Technical reason.** A dedicated `healthcare.audit` logger emits JSON events — PHI
confirmation, per-agent results, pipeline blocks, run summaries — logging `run_id`,
`patient_id`, `org_id`, status, confidence, and timestamps, but **never the extracted finding
values**.

**Business consequence.** The organisation gets a defensible record of *what the system did*
and *that PHI was confirmed redacted* for every run, without the audit log becoming a second
copy of sensitive content.

**Risk / cost impact.** This produces **HIPAA audit-readiness evidence** while ensuring the
log files are not themselves a breach surface. Audit logs that contain PHI are a common,
costly compliance gap; designing them out from the start avoids a future remediation project.

---

## 10. Strongly-typed state with fail-fast validation

**Where:** `state/schema.py`, plus Pydantic models throughout `ingestion/`.

**Technical reason.** The entire pipeline state is a typed Pydantic tree. Validators reject
blank `patient_id`/`org_id`, enforce confidence ranges, and require non-empty chunk text.
Each ingestion stage returns a validated model consumed by the next.

**Business consequence.** Bad inputs and malformed intermediate data are caught at the
boundary where they occur, with a clear error, instead of producing a corrupt briefing several
stages later.

**Risk / cost impact.** Fail-fast validation collapses debugging time and removes a class of
silent data-corruption bugs — the kind that are cheap to prevent with a validator and
expensive to diagnose in production.

---

## 11. OCR fallback with a confidence threshold and a hard timeout

**Where:** `ingestion/pdf_loader.py` (`CONFIDENCE_THRESHOLD = 60.0`,
`OCR_TIMEOUT_SECONDS = 30`).

**Technical reason.** Pages with embedded text are read directly with PyMuPDF; pages without
fall back to Tesseract OCR. OCR runs under a 30-second per-page timeout, low-confidence pages
(< 60%) are flagged, and a missing Tesseract install degrades cleanly (digital PDFs still
work) instead of crashing.

**Business consequence.** Scanned records — extremely common in healthcare — are handled, not
rejected, and a single bad page can neither hang the run nor silently pass off garbage text as
trustworthy.

**Risk / cost impact.** Broader real-world **document coverage** (more inputs the system can
actually process) with **bounded compute per page**. Flagging low-confidence OCR prevents
acting on mis-read clinical text, and the timeout caps the cost of a pathological page.

---

## 12. Batched embeddings

**Where:** `ingestion/embedder.py` (`BATCH_SIZE = 100`).

**Technical reason.** Chunks are embedded in batches of up to 100 per API call rather than one
call per chunk, with per-batch failure tracking.

**Business consequence.** Documents are indexed with far fewer API round-trips, lowering both
latency and per-document cost.

**Risk / cost impact.** Direct **API-cost and throughput efficiency** that scales with
document volume — a 100-chunk record costs one embedding call instead of one hundred, a
~100× reduction in request overhead for the indexing step.

---

## Summary

| # | Decision | Primary impact |
|---|----------|----------------|
| 1 | PHI redaction gate before any model call | Avoids HIPAA breach (up to $1.5M/category/yr) |
| 2 | Mandatory patient/org ACL on every query | Prevents wrong-patient / cross-tenant leakage |
| 3 | Confidence gate before treatment research | Prevents misleading treatment recommendations |
| 4 | Fault isolation across parallel agents | Higher useful-output rate, fewer re-runs |
| 5 | Deterministic, schema-constrained calls | Auditable, reproducible output |
| 6 | Bounded retries + non-crashing fallbacks | Capped latency/token cost, no crashes |
| 7 | Fixed-template, no-fabrication briefing | Guards against over-trust in incomplete data |
| 8 | Stale-policy detection surfaced to user | Prevents decisions on outdated protocols |
| 9 | PHI-free compliance audit trail | HIPAA audit-readiness without a new breach surface |
| 10 | Typed state + fail-fast validation | Collapses debugging cost, prevents corruption |
| 11 | OCR fallback w/ threshold + timeout | Broader coverage, bounded compute |
| 12 | Batched embeddings | ~100× fewer indexing API calls |

The through-line: in a healthcare context the dominant cost is the **downside** — a leak, a
wrong-patient briefing, or a confident-but-wrong recommendation. Each decision above spends a
small amount of engineering effort to remove or contain one of those downside costs.
