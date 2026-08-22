"""
Debug tool: run retrieval only (no LLM call) and print exactly what
chunks the vector store returns for a question — with scores, sources,
and full chunk text. Use this to figure out WHY the agent said "I do
not know" for a question you believe the corpus can answer.

Usage:
    python debug_retrieval.py "What is the first-line pharmacologic
    treatment for seasonal allergic rhinitis?"

    python debug_retrieval.py "your question" --category guideline
    python debug_retrieval.py "your question" --k 10
"""

import argparse
import textwrap

from rag_engine import RAGEngine, VALID_CATEGORIES


def print_result(result: dict) -> None:
    print(f"\n--- Rank {result['rank']} | score={result['score']:.4f} "
          f"(lower = more similar) ---")
    print(f"Source:   {result['source']}")
    print(f"Category: {result['category']}")
    print("Text:")
    print(textwrap.indent(textwrap.fill(result["text"], width=90), "  "))


def main():
    parser = argparse.ArgumentParser(description="Debug RAG retrieval")
    parser.add_argument("question", help="The question to test retrieval for")
    parser.add_argument(
        "--k", type=int, default=7, help="Number of chunks to retrieve (default 7)"
    )
    parser.add_argument(
        "--category",
        choices=sorted(VALID_CATEGORIES),
        default=None,
        help="Optional category filter, same as the chat endpoint",
    )
    args = parser.parse_args()

    engine = RAGEngine()
    engine.initialize(rebuild=False)

    results = engine.debug_retrieve(
        question=args.question, k=args.k, category_filter=args.category
    )

    print(f"\nQuestion: {args.question}")
    print(f"Retrieved {len(results)} chunk(s):")

    for result in results:
        print_result(result)

    print(
        "\n---\n"
        "Read through the chunks above. If none of them actually contain "
        "the answer, that's a retrieval/chunking problem (the fact exists "
        "in the PDFs but got split away from its context, or embedding "
        "similarity isn't matching your phrasing to the right passage).\n"
        "If one or more chunks DO contain the answer but the agent still "
        "said 'I do not know', that's a prompt problem — the model is "
        "being too conservative. Try loosening the 'strictly reply "
        "I do not know' instruction in rag_engine.py's prompt template."
    )


if __name__ == "__main__":
    main()
