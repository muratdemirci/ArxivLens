"""Command-line interface for ArxivLens.

Usage:
    python -m arxivlens.cli fetch "diffusion models" --max 20
    python -m arxivlens.cli ask "What are the latest advances in diffusion?"
    python -m arxivlens.cli status
"""

import argparse

from . import fetch as fetch_mod
from . import store
from . import rag
from . import evaluate


def cmd_fetch(args: argparse.Namespace) -> None:
    print(f'Searching arXiv for "{args.query}" ...')
    papers = fetch_mod.search(args.query, max_results=args.max)
    print(f"Found {len(papers)} papers. Indexing ...")
    added = store.index_papers(papers)
    print(f"Done. Added {added} chunks. Total indexed: {store.count()}")


def cmd_ask(args: argparse.Namespace) -> None:
    result = rag.answer(args.question)
    print("\n=== ANSWER ===\n")
    print(result["answer"])
    print("\n=== SOURCES ===")
    for s in result["sources"]:
        print(f"  - {s['title']} ({s['published']}) {s['url']}")


def cmd_status(args: argparse.Namespace) -> None:
    print(f"Indexed chunks: {store.count()}")


def cmd_eval(args: argparse.Namespace) -> None:
    print("Retrieval eval (known-item search)...")
    print(" ", evaluate.retrieval_eval(sample_size=args.sample))

    if args.answers:
        print("\nAnswer eval (citation rate)...")
        questions = [
            "What problem does this work address?",
            "What method is proposed?",
            "What are the main results?",
        ]
        print(" ", evaluate.answer_eval(questions))


def main() -> None:
    parser = argparse.ArgumentParser(prog="arxivlens", description="Local arXiv RAG assistant")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="search arXiv and index papers")
    p_fetch.add_argument("query")
    p_fetch.add_argument("--max", type=int, default=20)
    p_fetch.set_defaults(func=cmd_fetch)

    p_ask = sub.add_parser("ask", help="ask a question over indexed papers")
    p_ask.add_argument("question")
    p_ask.set_defaults(func=cmd_ask)

    p_status = sub.add_parser("status", help="show how many chunks are indexed")
    p_status.set_defaults(func=cmd_status)

    p_eval = sub.add_parser("eval", help="evaluate retrieval (and optionally answers)")
    p_eval.add_argument("--sample", type=int, default=10, help="papers to sample")
    p_eval.add_argument("--answers", action="store_true", help="also run answer citation eval (slower)")
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
