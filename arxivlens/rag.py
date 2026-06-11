"""Step 5 — the RAG core: retrieve, then generate a cited answer.

This is where retrieval meets generation. We fetch the most relevant chunks,
build a prompt that *forces* the model to ground its answer in them, and ask
it to cite sources. This is what keeps the model honest.
"""

import ollama

from .config import LLM_MODEL
from .store import query

SYSTEM_PROMPT = (
    "You are a research assistant. Answer the question using ONLY the provided "
    "paper excerpts. Cite every claim with the paper title in [brackets]. "
    "If the excerpts do not contain the answer, say so honestly instead of "
    "guessing."
)


def _build_context(hits: list[dict]) -> str:
    """Format retrieved chunks into a numbered, citable context block."""
    blocks = []
    for hit in hits:
        meta = hit["meta"]
        blocks.append(
            f"[{meta['title']}] ({meta['published']}, {meta['url']})\n{hit['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def answer(question: str) -> dict:
    """Run the full RAG pipeline for one question.

    Returns the generated answer plus the sources it was grounded in.
    """
    hits = query(question)
    if not hits:
        return {"answer": "No papers indexed yet. Fetch some first.", "sources": []}

    context = _build_context(hits)
    user_prompt = (
        f"Paper excerpts:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer (with [title] citations):"
    )

    resp = ollama.chat(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )

    # De-duplicate sources by paper id, preserving order.
    seen: set[str] = set()
    sources = []
    for hit in hits:
        meta = hit["meta"]
        if meta["arxiv_id"] not in seen:
            seen.add(meta["arxiv_id"])
            sources.append(meta)

    return {"answer": resp["message"]["content"], "sources": sources}
