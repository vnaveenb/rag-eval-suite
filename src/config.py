from __future__ import annotations

import yaml
from pathlib import Path
from pydantic import BaseModel


class LLMConfig(BaseModel):
    model: str = "claude-sonnet-4-6"
    temperature: float = 0.0
    max_tokens: int = 1024


class EmbeddingConfig(BaseModel):
    model: str = "all-MiniLM-L6-v2"


class VectorStoreConfig(BaseModel):
    persist_directory: str = "./data/chroma"
    collection_name: str = "documents"


class ChunkingConfig(BaseModel):
    chunk_size: int = 512
    chunk_overlap: int = 64


class RetrievalConfig(BaseModel):
    top_k: int = 5


class AppConfig(BaseModel):
    llm: LLMConfig = LLMConfig()
    embeddings: EmbeddingConfig = EmbeddingConfig()
    vector_store: VectorStoreConfig = VectorStoreConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()


_config: AppConfig | None = None


def get_config(path: str = "config.yaml") -> AppConfig:
    global _config
    if _config is None:
        cfg_path = Path(path)
        if cfg_path.exists():
            with open(cfg_path) as f:
                raw = yaml.safe_load(f) or {}
            _config = AppConfig(**raw)
        else:
            _config = AppConfig()
    return _config


def reload_config(path: str = "config.yaml") -> AppConfig:
    """Force reload from disk — used by POST /reload-config."""
    global _config
    _config = None
    return get_config(path)
