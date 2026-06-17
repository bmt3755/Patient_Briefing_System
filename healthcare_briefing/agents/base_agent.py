from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Optional

from openai import OpenAI
from pydantic import BaseModel
from langsmith import traceable

from ..state.schema import AgentResult, AgentMetadata
from ..ingestion.vector_store import query_store
from ..ingestion.embedder import EMBEDDING_MODEL

logger = logging.getLogger(__name__)

MAX_RETRIES = 2
LLM_MODEL = "gpt-4o-mini"


# ── Return type shared by all parallel agents ─────────────────────────────────

class AgentOutput(BaseModel):
    agent_name: str
    result: Optional[AgentResult]  # None if agent failed
    metadata: AgentMetadata


# ── Helpers ───────────────────────────────────────────────────────────────────

def _embed_query(client: OpenAI, query_text: str) -> list[float]:
    """Embed the query string so it can be used for vector store lookup."""
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query_text])
    return response.data[0].embedding


def _call_llm(client: OpenAI, system_prompt: str, context: str) -> dict:
    """Call gpt-4o-mini with the agent prompt and retrieved context. Returns parsed JSON."""
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Patient record excerpts:\n\n{context}"},
        ],
        response_format={"type": "json_object"},
        temperature=0,  # deterministic — accuracy over creativity
    )
    return json.loads(response.choices[0].message.content)


# ── Core agent logic shared by all parallel agents ────────────────────────────

@traceable(name="base_agent")
def run_agent(
    agent_name: str,
    query_text: str,
    system_prompt: str,
    patient_id: str,
    org_id: str,
) -> AgentOutput:
    """
    Shared logic for all parallel agents:
    embed query → query vector store (ACL-filtered) → call LLM → parse result.
    Retries up to MAX_RETRIES on LLM failure. Never crashes — returns failed status instead.
    """
    meta = AgentMetadata(status="pending", started_at=datetime.now(timezone.utc))
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    try:
        # Step 1 — embed the agent's query and retrieve matching chunks
        query_embedding = _embed_query(client, query_text)
        query_result = query_store(
            query_embedding=query_embedding,
            query_text=query_text,
            patient_id=patient_id,
            org_id=org_id,
        )

        if not query_result.matches:
            raise ValueError("Vector store returned no matches for this patient")

        context = "\n\n".join(m.text for m in query_result.matches)
        logger.info("%s: retrieved %d chunk(s) from vector store", agent_name, len(query_result.matches))

        # Step 2 — call LLM with retry loop
        last_error: Optional[Exception] = None
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                parsed = _call_llm(client, system_prompt, context)

                # Clamp confidence to valid range regardless of what the LLM returns
                raw_confidence = float(parsed.get("confidence", 0.0))
                confidence = max(0.0, min(1.0, raw_confidence))

                result = AgentResult(
                    value=parsed.get("value"),
                    confidence=confidence,
                    source_excerpt=parsed.get("source_excerpt"),
                )

                meta.status = "success"
                meta.ended_at = datetime.now(timezone.utc)
                logger.info("%s: succeeded — confidence=%.2f", agent_name, confidence)
                return AgentOutput(agent_name=agent_name, result=result, metadata=meta)

            except Exception as e:
                last_error = e
                logger.warning("%s: attempt %d/%d failed — %s", agent_name, attempt, MAX_RETRIES, e)

        raise last_error or RuntimeError("All retries exhausted")

    except Exception as e:
        logger.error("%s: failed permanently — %s", agent_name, e)
        meta.status = "failed"
        meta.ended_at = datetime.now(timezone.utc)
        meta.error = str(e)
        return AgentOutput(agent_name=agent_name, result=None, metadata=meta)
