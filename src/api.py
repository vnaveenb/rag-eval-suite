from __future__ import annotations

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import get_config, reload_config
from .pipeline import RAGPipeline

app = FastAPI(title="RAG API with Evals", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

_pipeline: RAGPipeline | None = None


def _get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline()
    return _pipeline


# ── Request/Response models ───────────────────────────────────

class IngestTextRequest(BaseModel):
    text: str
    source: str = "manual"


class QueryRequest(BaseModel):
    question: str


# ── Endpoints ────────────────────────────────────────────────

@app.get("/health")
def health():
    cfg = get_config()
    p = _get_pipeline()
    return {
        "status": "ok",
        "model": cfg.llm.model,
        "embedding_model": cfg.embeddings.model,
        "chunks_indexed": p.doc_count(),
    }


@app.post("/ingest/text")
def ingest_text(req: IngestTextRequest):
    p = _get_pipeline()
    n = p.ingest(req.text, source=req.source)
    return {"chunks_added": n, "total_chunks": p.doc_count()}


@app.post("/ingest/file")
async def ingest_file(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(400, "File must be UTF-8 encoded text.")

    p = _get_pipeline()
    n = p.ingest(text, source=file.filename or "upload")
    return {"filename": file.filename, "chunks_added": n, "total_chunks": p.doc_count()}


@app.post("/query")
def query(req: QueryRequest):
    p = _get_pipeline()
    if p.doc_count() == 0:
        raise HTTPException(400, "No documents indexed. POST to /ingest/text or /ingest/file first.")

    result = p.query(req.question)
    return {
        "question": result.question,
        "answer": result.answer,
        "model": result.model,
        "sources": [
            {
                "text": s.text[:300] + ("..." if len(s.text) > 300 else ""),
                "source": s.source,
                "score": round(s.score, 4),
            }
            for s in result.sources
        ],
        "tokens": {"input": result.input_tokens, "output": result.output_tokens},
    }


@app.delete("/index")
def clear_index():
    p = _get_pipeline()
    p.clear()
    return {"message": "Index cleared."}


@app.post("/reload-config")
def reload():
    """Hot-swap the model: edit config.yaml then POST here. No restart needed."""
    global _pipeline
    cfg = reload_config()
    _pipeline = None  # force rebuild with new config
    return {"message": "Config reloaded.", "active_model": cfg.llm.model}
