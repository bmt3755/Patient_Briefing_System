from __future__ import annotations

import logging
import os
from typing import Optional

import chromadb
from pydantic import BaseModel, Field
from langsmith import traceable

from .embedder import EmbeddingResult, EmbeddedChunk

logger = logging.getLogger(__name__)

COLLECTION_NAME = "healthcare_chunks"
DEFAULT_N_RESULTS = 5
STORE_PATH = os.environ.get("VECTOR_STORE_PATH", "./chroma_store")


# ── Output models ─────────────────────────────────────────────────────────────

class QueryMatch(BaseModel):
    chunk_id: str
    text: str
    page_number: int
    distance: float   # lower = more similar
    patient_id: str
    org_id: str


class QueryResult(BaseModel):
    matches: list[QueryMatch]
    patient_id: str
    org_id: str
    query_text: str


class StoreResult(BaseModel):
    stored_count: int
    failed_chunk_ids: list[str] = Field(default_factory=list)
    patient_id: str
    org_id: str


# ── Client factory ────────────────────────────────────────────────────────────

def _get_collection() -> chromadb.Collection:
    """Return the ChromaDB collection, creating it if it does not exist."""
    client = chromadb.PersistentClient(path=STORE_PATH)
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


# ── Store ─────────────────────────────────────────────────────────────────────

@traceable(name="vector_store_upsert")
def store_embeddings(embedding_result: EmbeddingResult) -> StoreResult:
    """
    Store embedded chunks in ChromaDB with ACL metadata (patient_id, org_id).
    Every chunk must carry both ACL fields — queries will filter on these to
    prevent cross-patient data leakage.
    """
    if not embedding_result.embedded_chunks:
        logger.warning("No embedded chunks to store — returning empty result")
        return StoreResult(
            stored_count=0,
            patient_id=embedding_result.patient_id,
            org_id=embedding_result.org_id,
        )

    collection = _get_collection()
    failed_ids: list[str] = []
    stored = 0

    for chunk in embedding_result.embedded_chunks:
        try:
            collection.upsert(
                ids=[chunk.chunk_id],
                embeddings=[chunk.embedding],
                documents=[chunk.text],
                metadatas=[{
                    "patient_id": chunk.patient_id,
                    "org_id": chunk.org_id,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                }],
            )
            stored += 1
        except Exception as e:
            logger.error("Failed to store chunk %s: %s", chunk.chunk_id, e)
            failed_ids.append(chunk.chunk_id)

    if failed_ids:
        logger.warning("Failed to store %d chunk(s): %s", len(failed_ids), failed_ids)

    logger.info(
        "Vector store upsert complete — stored: %d, failed: %d",
        stored, len(failed_ids),
    )

    return StoreResult(
        stored_count=stored,
        failed_chunk_ids=failed_ids,
        patient_id=embedding_result.patient_id,
        org_id=embedding_result.org_id,
    )


# ── Query ─────────────────────────────────────────────────────────────────────

@traceable(name="vector_store_query")
def query_store(
    query_embedding: list[float],
    query_text: str,
    patient_id: str,
    org_id: str,
    n_results: int = DEFAULT_N_RESULTS,
) -> QueryResult:
    """
    Query the vector store. patient_id and org_id are mandatory ACL filters —
    a query missing either is rejected before it touches the store.
    """
    if not patient_id.strip() or not org_id.strip():
        raise ValueError(
            "patient_id and org_id are required for every query — "
            "queries without ACL filters are not permitted"
        )

    collection = _get_collection()

    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where={"$and": [{"patient_id": patient_id}, {"org_id": org_id}]},
            include=["documents", "metadatas", "distances"],
        )
    except Exception as e:
        logger.error("Vector store query failed: %s", e)
        return QueryResult(
            matches=[],
            patient_id=patient_id,
            org_id=org_id,
            query_text=query_text,
        )

    matches: list[QueryMatch] = []
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for chunk_id, text, meta, distance in zip(ids, docs, metas, distances):
        try:
            matches.append(QueryMatch(
                chunk_id=chunk_id,
                text=text,
                page_number=meta.get("page_number", 0),
                distance=distance,
                patient_id=meta.get("patient_id", ""),
                org_id=meta.get("org_id", ""),
            ))
        except Exception as e:
            logger.error("Failed to parse query match %s: %s", chunk_id, e)

    logger.info(
        "Query complete — matches: %d for patient_id=%s org_id=%s",
        len(matches), patient_id, org_id,
    )

    return QueryResult(
        matches=matches,
        patient_id=patient_id,
        org_id=org_id,
        query_text=query_text,
    )
