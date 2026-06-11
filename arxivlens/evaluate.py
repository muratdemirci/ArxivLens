"""Evaluation harness for ArxivLens.

Measuring quality is what separates a toy from an engineered system. We use
two complementary checks that need **no manual labelling**:

1. Retrieval quality (known-item search)
   For a sample of indexed papers we build a query from the paper's title and
   check whether retrieval finds *that same paper* near the top. This gives us
   Recall@k and MRR (Mean Reciprocal Rank) on any corpus, for free.

2. Answer quality (citation rate)
   We run a few questions through the full RAG pipeline and check that the
   model actually grounds its answers with [citations].
"""

import random

from .store import query, all_papers

# --- Pure metric helpers (easy to unit-test, no I/O) ---


def reciprocal_rank(target_id: str, ranked_ids: list[str]) -> float:
    """1/rank of the first correct hit, or 0.0 if not present.

    e.g. target at position 1 -> 1.0, position 3 -> 0.333, absent -> 0.0
    """
    for i, rid in enumerate(ranked_ids, start=1):
        if rid == target_id:
            return 1.0 / i
    return 0.0


def recall_at_k(target_id: str, ranked_ids: list[str], k: int) -> bool:
    """True if the target appears within the first `k` results."""
    return target_id in ranked_ids[:k]


def ranked_paper_ids(hits: list[dict]) -> list[str]:
    """Collapse chunk-level hits into a ranked list of unique paper ids."""
    ordered: list[str] = []
    for hit in hits:
        pid = hit["meta"]["arxiv_id"]
        if pid not in ordered:
            ordered.append(pid)
    return ordered


# --- Eval runners (touch the index / model) ---


def retrieval_eval(sample_size: int = 10, k: int = 5) -> dict:
    """Known-item retrieval eval over a sample of indexed papers."""
    papers = all_papers()
    if not papers:
        return {"error": "No papers indexed."}

    sample = random.sample(papers, min(sample_size, len(papers)))

    recalls: list[bool] = []
    rrs: list[float] = []
    for paper in sample:
        hits = query(paper["title"], top_k=k)
        ranked = ranked_paper_ids(hits)
        recalls.append(recall_at_k(paper["arxiv_id"], ranked, k))
        rrs.append(reciprocal_rank(paper["arxiv_id"], ranked))

    n = len(sample)
    return {
        "sampled": n,
        f"recall@{k}": round(sum(recalls) / n, 3),
        "mrr": round(sum(rrs) / n, 3),
    }


def has_citation(answer_text: str) -> bool:
    """A grounded answer should contain at least one [bracketed] citation."""
    return "[" in answer_text and "]" in answer_text


def answer_eval(questions: list[str]) -> dict:
    """Run questions through RAG and measure how many produce cited answers."""
    from .rag import answer  # imported lazily so retrieval eval needs no LLM

    cited = 0
    for q in questions:
        result = answer(q)
        if has_citation(result["answer"]):
            cited += 1

    n = len(questions)
    return {
        "questions": n,
        "citation_rate": round(cited / n, 3) if n else 0.0,
    }
