from __future__ import annotations

import hashlib
from dataclasses import dataclass

import litellm

from .chunker import Chunk, chunk_text
from .config import AppConfig, get_config
from .embedder import get_embedder
from .store import SearchResult, VectorStore

litellm.suppress_debug_info = True

_SYSTEM = (
    "You are a precise question-answering assistant. "
    "Answer using ONLY the provided context. "
    "If the context lacks enough information, say exactly: "
    "'I don't have enough context to answer this.' "
    "Be concise and factual."
)


@dataclass
class QueryResult:
    question: str
    answer: str
    sources: list[SearchResult]
    model: str
    input_tokens: int
    output_tokens: int


class RAGPipeline:
    def __init__(self, config: AppConfig | None = None):
        self.cfg = config or get_config()
        self.embedder = get_embedder(self.cfg.embeddings.model)
        self.store = VectorStore(
            persist_dir=self.cfg.vector_store.persist_directory,
            collection_name=self.cfg.vector_store.collection_name,
        )

    def ingest(self, text: str, source: str = "document") -> int:
        chunks = chunk_text(
            text,
            source,
            chunk_size=self.cfg.chunking.chunk_size,
            overlap=self.cfg.chunking.chunk_overlap,
        )
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed(texts)
        ids = [_chunk_id(c) for c in chunks]
        metadatas = [{"source": c.source, "chunk_index": c.chunk_index} for c in chunks]

        self.store.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        return len(chunks)

    def query(self, question: str) -> QueryResult:
        q_vec = self.embedder.embed_one(question)
        sources = self.store.search(q_vec, top_k=self.cfg.retrieval.top_k)

        context = (
            "\n\n---\n\n".join(s.text for s in sources)
            if sources
            else "No relevant context found."
        )

        response = litellm.completion(
            model=self.cfg.llm.model,
            messages=[
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
            ],
            temperature=self.cfg.llm.temperature,
            max_tokens=self.cfg.llm.max_tokens,
        )

        usage = response.usage or {}
        return QueryResult(
            question=question,
            answer=response.choices[0].message.content or "",
            sources=sources,
            model=self.cfg.llm.model,
            input_tokens=getattr(usage, "prompt_tokens", 0),
            output_tokens=getattr(usage, "completion_tokens", 0),
        )

    def doc_count(self) -> int:
        return self.store.count()

    def clear(self) -> None:
        self.store.clear()


def _chunk_id(chunk: Chunk) -> str:
    key = f"{chunk.source}::{chunk.chunk_index}::{chunk.text[:64]}"
    return hashlib.md5(key.encode()).hexdigest()
