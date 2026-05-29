"""
FastAPI wrapper for the UNDP SDG RAG Agent
-------------------------------------------
Endpoints:
  POST /ingest        — load PDFs from ./data and build the vector store
  POST /query         — ask a question, get an answer + sources
  GET  /health        — liveness check
  GET  /docs          — auto-generated Swagger UI (built into FastAPI)

Run from the project root:
  uvicorn app.api:app --reload
"""

import logging
from pathlib import Path

from fastapi import BackgroundTasks, FastAPI, HTTPException
from pydantic import BaseModel

from app.agent import (
    build_rag_chain,
    build_vector_store,
    load_vector_store,
    query_agent,
)
from app.config import CHROMA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="UNDP SDG Document Intelligence Agent",
    description="RAG-powered Q&A over UNDP/SDG PDF documents. Built with LangChain + ChromaDB.",
    version="1.0.0",
)

# Global chain (lazy-loaded on first query, or set after /ingest completes).
_chain = None
# Tracks the most recent background ingestion outcome for /health.
_ingest_status = "idle"  # idle | running | ready | error


class QueryRequest(BaseModel):
    question: str

    model_config = {
        "json_schema_extra": {
            "example": {
                "question": "What are UNDP's four strategic objectives for 2026-2029?"
            }
        }
    }


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]


class IngestResponse(BaseModel):
    status: str
    message: str


# ── Routes ────────────────────────────────────────────────────────────────────


@app.get("/health")
def health():
    """Liveness check."""
    return {
        "status": "ok",
        "vector_store_ready": Path(CHROMA_DIR).exists(),
        "chain_loaded": _chain is not None,
        "ingest_status": _ingest_status,
    }


@app.post("/ingest", response_model=IngestResponse)
def ingest(background_tasks: BackgroundTasks):
    """
    Trigger ingestion: loads PDFs from ./data, chunks them,
    embeds with HuggingFace, and persists to ChromaDB.
    Runs in the background so the request returns immediately.
    """

    def _run_ingest():
        global _chain, _ingest_status
        _ingest_status = "running"
        try:
            logger.info("Starting document ingestion ...")
            vectordb = build_vector_store()
            _chain = build_rag_chain(vectordb)
            _ingest_status = "ready"
            logger.info("Ingestion complete. Agent is ready.")
        except Exception:
            _ingest_status = "error"
            logger.exception("Ingestion failed.")

    background_tasks.add_task(_run_ingest)
    return {
        "status": "started",
        "message": "Ingestion running in background. Poll /health to check readiness.",
    }


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Ask a question about the ingested documents.
    Returns the answer and the source documents used.
    """
    global _chain

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    # Lazy-load chain if not already in memory.
    if _chain is None:
        if not Path(CHROMA_DIR).exists():
            raise HTTPException(
                status_code=503,
                detail="Vector store not found. POST /ingest first to load your documents.",
            )
        logger.info("Loading vector store from disk ...")
        vectordb = load_vector_store()
        _chain = build_rag_chain(vectordb)

    result = query_agent(_chain, request.question)
    return QueryResponse(**result)
