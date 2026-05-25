# RAG App with Evaluations

> A production-grade Retrieval-Augmented Generation (RAG) system with RAGAS quality metrics, hot-swappable LLMs via LiteLLM, and a FastAPI backend.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white)
![ChromaDB](https://img.shields.io/badge/VectorStore-ChromaDB-orange)
![LiteLLM](https://img.shields.io/badge/LLM-LiteLLM-purple)
![RAGAS](https://img.shields.io/badge/Evals-RAGAS-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## What is this?

Most RAG demos stop at "it works." This project goes further — it **measures how well it works** using RAGAS evaluation metrics, and is designed so any LLM (Claude, GPT-4o, Gemini, Ollama) can be swapped via a single config line with zero code changes and zero downtime.

Built to reflect real enterprise requirements: reproducible quality metrics, model-agnostic architecture, and local embeddings so sensitive data never leaves your infrastructure for the embedding step.

---

## Features

| Feature | Detail |
|---|---|
| Text chunking | Recursive splitter with configurable size and overlap |
| Embeddings | `all-MiniLM-L6-v2` via sentence-transformers — runs **locally**, no API key needed |
| Vector store | ChromaDB with cosine similarity search |
| LLM routing | LiteLLM — supports Claude, GPT-4o, Gemini, Ollama, Mistral, and more |
| Evaluations | RAGAS: Faithfulness, Answer Relevancy, Context Precision, Context Recall |
| API | FastAPI with `/ingest`, `/query`, `/reload-config` endpoints + Swagger UI |
| Hot-reload | Swap LLMs in production without restarting the server |

---

## Architecture

### High-Level System Overview

```
┌──────────────────────────────────────────────────────────┐
│                      CLIENT / USER                        │
└────────────────┬─────────────────┬────────────────────────┘
                 │                 │
          POST /ingest        POST /query
                 │                 │
                 ▼                 ▼
┌──────────────────────────────────────────────────────────┐
│                   FastAPI  (api.py)                       │
│  /ingest/text  /ingest/file  /query  /reload-config       │
└────────────────┬─────────────────┬────────────────────────┘
                 │                 │
                 ▼                 ▼
       ┌─────────────────┐  ┌──────────────────┐
       │   RAGPipeline   │  │   RAGPipeline    │
       │   .ingest()     │  │   .query()       │
       └────────┬────────┘  └────────┬─────────┘
                │                    │
                ▼                    ▼
       ┌─────────────────┐  ┌──────────────────┐
       │ Chunker         │  │ Embedder         │
       │ Recursive split │  │ all-MiniLM-L6-v2 │
       │ 512 / 64 overlap│  │ → query vector   │
       └────────┬────────┘  └────────┬─────────┘
                │                    │
                ▼                    ▼
       ┌─────────────────┐  ┌──────────────────┐
       │ Embedder        │  │ VectorStore      │
       │ LOCAL inference │  │ ChromaDB / HNSW  │
       │ → embeddings[]  │  │ → Top-K chunks   │
       └────────┬────────┘  └────────┬─────────┘
                │                    │
                ▼                    ▼
       ┌─────────────────┐  ┌──────────────────────────────┐
       │ VectorStore     │  │ LiteLLM (pipeline.py)        │
       │ ChromaDB upsert │  │                              │
       │ Persist to disk │  │  gemini/gemini-2.0-flash     │
       └─────────────────┘  │  gpt-4o                      │
                             │  claude-sonnet-4-5           │
                             │  ollama/llama3 (local)       │
                             └──────────────────────────────┘
```

### Flow 1 — Document Ingestion

```
Raw Text / File Upload
   │
   ▼  POST /ingest/text  or  /ingest/file
   │
   ▼  [chunker.py]  Recursive split → List[Chunk]
   │  chunk_size=512, overlap=64
   │
   ▼  [embedder.py]  SentenceTransformer (LOCAL, no API call)
   │  → List[List[float]]  (384-dim vectors)
   │
   ▼  [store.py]  ChromaDB upsert
   │  IDs = MD5(source + chunk_index)  ← deduplication
   │  Persisted to ./data/chroma/
   │
   ✓  {"chunks_added": N, "total_chunks": N}
```

### Flow 2 — Query / Answer Generation

```
User Question
   │
   ▼  embed_one(question)  →  query_vector  [LOCAL]
   │
   ▼  VectorStore.search(query_vector, top_k=5)
   │  ChromaDB cosine similarity → List[SearchResult]
   │
   ▼  Build context → system prompt + context + question
   │
   ▼  LiteLLM completion()  (model from config.yaml)
   │
   ✓  { answer, model, sources, tokens }
```

### Flow 3 — RAGAS Evaluation

```
[run_evals.py]
   ├── Load sample_qa.json  [{question, ground_truth}, ...]
   ├── Auto-ingest sample_doc.txt if index is empty
   ├── For each question → pipeline.query() → collect contexts
   ├── Build HuggingFace Dataset
   └── ragas.evaluate(dataset, metrics=[
           faithfulness,       ← answer grounded in context?
           answer_relevancy,   ← answer addresses the question?
           context_precision,  ← retrieved chunks relevant?
           context_recall      ← all needed info retrieved?
       ])
```

### Flow 4 — Hot Config Reload (Zero Downtime)

```
Edit config.yaml  →  POST /reload-config
   │
   ▼  config.py: re-reads + Pydantic re-validates
   ▼  api.py: rebuilds RAGPipeline with new LLM
   ✓  All subsequent /query calls use the new model
      ChromaDB index unchanged — no re-indexing needed
```

---

## Project Structure

```
├── config.yaml          # All configuration — swap LLMs here
├── .env                 # API keys (not committed)
├── src/
│   ├── api.py           # FastAPI app — /ingest, /query, /reload-config
│   ├── pipeline.py      # Orchestrates retrieval + LLM call
│   ├── chunker.py       # Recursive text splitter
│   ├── embedder.py      # Local sentence-transformers embeddings
│   ├── store.py         # ChromaDB vector store interface
│   └── config.py        # Pydantic config loader + hot-reload logic
├── evals/
│   ├── run_evals.py     # RAGAS evaluation runner (CLI entrypoint)
│   ├── sample_doc.txt   # Bundled sample knowledge document
│   └── datasets/
│       └── sample_qa.json  # 10 ground-truth Q&A pairs
└── tests/
    └── test_pipeline.py
```

---

## Setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv

# Mac/Linux
source .venv/bin/activate

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API keys

```bash
cp .env.example .env   # Mac/Linux
# or
Copy-Item .env.example .env   # Windows
```

Edit `.env` and add the key for whichever provider you use in `config.yaml`:

```env
GEMINI_API_KEY=your_key_here       # for gemini/*
ANTHROPIC_API_KEY=your_key_here    # for claude-*
OPENAI_API_KEY=your_key_here       # for gpt-4o, etc.
```

> **Note:** Embeddings run locally via `sentence-transformers` — no API key required for that step.

---

## Running the API

```bash
uvicorn src.api:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive Swagger UI.

---

## Demo Walkthrough

### Step 1 — Ingest a document

```bash
# Upload a file
curl -X POST http://localhost:8000/ingest/file \
  -F "file=@evals/sample_doc.txt"

# Or ingest raw text
curl -X POST http://localhost:8000/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text": "Your document text here...", "source": "my_doc"}'
```

### Step 2 — Query

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is RAG?"}'
```

### Step 3 — Hot-swap the LLM (no restart needed)

Edit `config.yaml`:

```yaml
llm:
  model: gpt-4o
  # model: claude-sonnet-4-5
  # model: gemini/gemini-2.0-flash
  # model: ollama/llama3   # fully local, no API key
```

Then reload without restarting the server:

```bash
curl -X POST http://localhost:8000/reload-config
```

The same codebase, different model, zero downtime.

---

## Running Evaluations

```bash
# Uses the bundled sample_doc.txt + sample_qa.json automatically
python -m evals.run_evals

# Against your own document and questions
python -m evals.run_evals --ingest path/to/your_doc.txt --dataset path/to/qa.json
```

### Sample RAGAS Output

```
=======================================================
  RAGAS RESULTS
=======================================================
  Faithfulness       0.9200  ██████████████████████████
  Answer Relevancy   0.8750  ██████████████████████████
  Context Precision  0.8600  █████████████████████████
  Context Recall     0.8900  ██████████████████████████
───────────────────────────────────────────────────────
  Overall Average    0.8862
=======================================================
```

**What each metric means:**

| Metric | Question it answers |
|---|---|
| **Faithfulness** | Does the answer stay grounded in the retrieved context? (no hallucination) |
| **Answer Relevancy** | Does the answer actually address the question asked? |
| **Context Precision** | Are the retrieved chunks relevant to the question? |
| **Context Recall** | Did retrieval surface all the information needed to answer? |

---

## Running Tests

```bash
# Unit tests only (no API key needed)
pytest tests/ -v -m "not integration"

# All tests including integration (API key required)
pytest tests/ -v
```

---

## Why This Matters for Enterprise

| Concern | How this project addresses it |
|---|---|
| **Data privacy** | Embeddings run locally — document content never sent to an external API |
| **Model lock-in** | LiteLLM abstraction means switching providers is a one-line config change |
| **Quality assurance** | RAGAS scores give measurable, comparable quality across model versions |
| **Operational agility** | Hot-reload endpoint allows model changes without deployment downtime |
| **Reproducibility** | All config in `config.yaml` — easy to version-control and audit |

---

## Key Design Decisions

- **Local embeddings** (`sentence-transformers`) — no document content sent externally for the embedding step
- **LiteLLM abstraction** — one interface for all LLM providers; swap models in config, not code
- **RAGAS evals** — automated quality scoring so you can prove the system works, not just demo it
- **Hot-reload endpoint** — change models in production without restarting the server
- **MD5 deduplication** — `IDs = MD5(source + chunk_index)` prevents duplicate chunks on re-ingestion

---

## License

MIT