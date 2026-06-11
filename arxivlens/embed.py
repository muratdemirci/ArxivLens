"""Step 3 — turn text into embedding vectors using a local Ollama model.

An embedding is a list of numbers that captures the *meaning* of a piece of
text. Texts with similar meaning end up close together in vector space, which
is what makes semantic search possible.
"""

import ollama

from .config import EMBED_MODEL


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts. Returns one vector per input text."""
    vectors: list[list[float]] = []
    for text in texts:
        resp = ollama.embeddings(model=EMBED_MODEL, prompt=text)
        vectors.append(resp["embedding"])
    return vectors


def embed_query(query: str) -> list[float]:
    """Embed a single query string."""
    return embed_texts([query])[0]
