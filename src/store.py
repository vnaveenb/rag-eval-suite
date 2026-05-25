from __future__ import annotations

from dataclasses import dataclass

import chromadb
from chromadb.config import Settings


@dataclass
class SearchResult:
    text: str
    source: str
    score: float
    metadata: dict


class VectorStore:
    def __init__(self, persist_dir: str, collection_name: str):
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        self._col = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict],
    ) -> None:
        self._col.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas,
        )

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchResult]:
        n = self._col.count()
        if n == 0:
            return []

        result = self._col.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, n),
            include=["documents", "metadatas", "distances"],
        )

        return [
            SearchResult(
                text=doc,
                source=meta.get("source", "unknown"),
                score=1.0 - dist,  # cosine distance → similarity
                metadata=meta,
            )
            for doc, meta, dist in zip(
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def count(self) -> int:
        return self._col.count()

    def clear(self) -> None:
        name = self._col.name
        self._client.delete_collection(name)
        self._col = self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
