from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Chunk:
    text: str
    source: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def _split(text: str, chunk_size: int, sep_idx: int) -> list[str]:
    if sep_idx >= len(_SEPARATORS) or len(text) <= chunk_size:
        return [text] if text.strip() else []

    sep = _SEPARATORS[sep_idx]
    parts = text.split(sep) if sep else list(text)

    result: list[str] = []
    current = ""

    for part in parts:
        joined = current + (sep if current else "") + part
        if len(joined) <= chunk_size:
            current = joined
        else:
            if current.strip():
                result.extend(_split(current, chunk_size, sep_idx + 1))
            current = part

    if current.strip():
        result.extend(_split(current, chunk_size, sep_idx + 1))

    return result


def chunk_text(text: str, source: str, chunk_size: int = 512, overlap: int = 64) -> list[Chunk]:
    raw = _split(text, chunk_size, 0)
    chunks: list[Chunk] = []

    for i, part in enumerate(raw):
        if not part.strip():
            continue
        # Prepend tail of previous chunk for context continuity
        if overlap > 0 and chunks:
            part = chunks[-1].text[-overlap:] + part
        chunks.append(Chunk(text=part, source=source, chunk_index=i))

    return chunks
