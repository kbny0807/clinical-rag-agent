"""
FastAPI wrapper around rag_engine.RAGEngine.

Run with:
    uvicorn app:app --reload

Endpoints:
    GET  /health          - liveness check
    POST /chat             - ask a question (with optional session memory)
    POST /admin/rebuild     - rebuild the FAISS index from data/guidelines/
"""

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_engine import RAGEngine, VALID_CATEGORIES

# In-memory session store: session_id -> list of (question, answer) tuples.
# This is fine for a portfolio/demo service running as a single process.
# It resets on restart and won't work if you ever run multiple worker
# processes (each would have its own copy). For anything beyond a demo,
# swap this for Redis or a DB table keyed by session_id.
SESSION_STORE: dict[str, list[tuple[str, str]]] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build/load the FAISS index once at startup, not per-request —
    # this is the whole point of moving off the CLI's "load every time
    # you run the script" pattern.
    engine = RAGEngine()
    engine.initialize(rebuild=False)
    app.state.engine = engine
    yield
    # (nothing to clean up on shutdown for this service)


app = FastAPI(
    title="Clinical RAG Agent",
    description="RAG service over allergy & immunology clinical guidelines",
    version="1.0.0",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The clinical question")
    session_id: str | None = Field(
        default=None,
        description="Reuse the same session_id across calls for multi-turn "
        "memory. Omit it to get a new session_id back in the response.",
    )
    category: str | None = Field(
        default=None,
        description=f"Optional filter: one of {sorted(VALID_CATEGORIES)}",
    )


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    session_id: str


class RebuildResponse(BaseModel):
    status: str
    detail: str


class DebugChunk(BaseModel):
    rank: int
    score: float
    source: str
    category: str
    text: str


class DebugRetrieveResponse(BaseModel):
    question: str
    chunks: list[DebugChunk]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    engine: RAGEngine = app.state.engine

    session_id = request.session_id or str(uuid.uuid4())
    history = SESSION_STORE.get(session_id, [])

    try:
        result = engine.ask(
            question=request.question,
            history=history,
            category_filter=request.category,
        )
    except ValueError as e:
        # Bad category filter, etc. — client error, not a server error.
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal error: {e}")

    history.append((request.question, result["answer"]))
    SESSION_STORE[session_id] = history

    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        session_id=session_id,
    )


@app.post("/admin/rebuild", response_model=RebuildResponse)
def rebuild_index():
    """Rebuilds the FAISS index from whatever PDFs are currently in
    data/guidelines/. Use this after adding/removing/changing PDFs.
    No auth on this endpoint — add some before deploying anywhere public."""
    engine: RAGEngine = app.state.engine
    try:
        engine.initialize(rebuild=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Rebuild failed: {e}")

    return RebuildResponse(status="ok", detail="Index rebuilt successfully.")


@app.get("/admin/debug_retrieve", response_model=DebugRetrieveResponse)
def debug_retrieve(question: str, k: int = 7, category: str | None = None):
    """Runs retrieval only (no LLM call) so you can see exactly what
    chunks the vector store returns for a question, with similarity
    scores. Use this when /chat says "I do not know" and you want to
    check whether that's a retrieval problem or a prompt problem.
    No auth — same caveat as /admin/rebuild."""
    engine: RAGEngine = app.state.engine

    if category and category not in VALID_CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category '{category}'. Must be one of: "
            f"{sorted(VALID_CATEGORIES)}",
        )

    try:
        results = engine.debug_retrieve(question=question, k=k, category_filter=category)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")

    return DebugRetrieveResponse(question=question, chunks=results)