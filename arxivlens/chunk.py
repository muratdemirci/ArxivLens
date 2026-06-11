"""Step 2 — split paper text into overlapping chunks.

LLMs and embedding models work best on bounded pieces of text. We split on
words with a small overlap so a sentence cut at a boundary still has context
on both sides.
"""

from .config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into ~`size`-word chunks that overlap by `overlap` words."""
    words = text.split()
    if len(words) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    step = size - overlap
    while start < len(words):
        chunk = " ".join(words[start : start + size])
        chunks.append(chunk)
        start += step
    return chunks
