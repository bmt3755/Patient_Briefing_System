from __future__ import annotations

import logging
import os
from typing import Optional

from openai import OpenAI
from pydantic import BaseModel, Field
from langsmith import traceable

from .chunker import ChunkResult, Chunk

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100  # max chunks per OpenAI embedding API call


# ── Output models ─────────────────────────────────────────────────────────────

class EmbeddedChunk(BaseModel):
    chunk_id: str
    text: str
    embedding: list[float]
    page_number: int
    patient_id: str
    org_id: str
    chunk_index: int


class EmbeddingResult(BaseModel):
    embedded_chunks: list[EmbeddedChunk]
    failed_chunk_ids: list[str] = Field(default_factory=list)
    patient_id: str
    org_id: str


# ── Batch embedding ───────────────────────────────────────────────────────────

def _embed_batch(client: OpenAI, chunks: list[Chunk]) -> tuple[list[EmbeddedChunk], list[str]]:
    """
    Embed a batch of chunks in a single API call.
    Returns (successful EmbeddedChunks, failed chunk_ids).
    """
    texts = [c.text for c in chunks]

    try:
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    except Exception as e:
        logger.error("Embedding batch failed for %d chunks: %s", len(chunks), e)
        return [], [c.chunk_id for c in chunks]

    embedded: list[EmbeddedChunk] = []
    failed: list[str] = []

    for chunk, embedding_obj in zip(chunks, response.data):
        try:
            embedded.append(EmbeddedChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                embedding=embedding_obj.embedding,
                page_number=chunk.page_number,
                patient_id=chunk.patient_id,
                org_id=chunk.org_id,
                chunk_index=chunk.chunk_index,
            ))
        except Exception as e:
            logger.error("Failed to store embedding for chunk %s: %s", chunk.chunk_id, e)
            failed.append(chunk.chunk_id)

    return embedded, failed


# ── Main embedder ─────────────────────────────────────────────────────────────

@traceable(name="embedder")
def embed_chunks(chunk_result: ChunkResult) -> EmbeddingResult:
    """
    Embed all chunks using OpenAI's embedding model in batches.
    Failed chunks are logged and tracked — the pipeline never crashes on a single failure.
    """
    if not chunk_result.chunks:
        logger.warning("No chunks to embed — returning empty result")
        return EmbeddingResult(
            embedded_chunks=[],
            patient_id=chunk_result.patient_id,
            org_id=chunk_result.org_id,
        )

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    all_embedded: list[EmbeddedChunk] = []
    all_failed: list[str] = []

    # Process in batches to stay within API rate limits
    for i in range(0, len(chunk_result.chunks), BATCH_SIZE):
        batch = chunk_result.chunks[i: i + BATCH_SIZE]
        logger.info(
            "Embedding batch %d-%d of %d chunks",
            i + 1, min(i + BATCH_SIZE, len(chunk_result.chunks)), len(chunk_result.chunks),
        )
        embedded, failed = _embed_batch(client, batch)
        all_embedded.extend(embedded)
        all_failed.extend(failed)

    if all_failed:
        logger.warning("Failed to embed %d chunk(s): %s", len(all_failed), all_failed)

    logger.info(
        "Embedding complete — embedded: %d, failed: %d",
        len(all_embedded), len(all_failed),
    )

    return EmbeddingResult(
        embedded_chunks=all_embedded,
        failed_chunk_ids=all_failed,
        patient_id=chunk_result.patient_id,
        org_id=chunk_result.org_id,
    )
