"""
CLI entrypoint — thin wrapper around rag_engine.RAGEngine.
Kept around for quick local testing without spinning up the HTTP server.
For the deployable service, see app.py.
"""

import argparse

from rag_engine import RAGEngine, VALID_CATEGORIES


def main():
    parser = argparse.ArgumentParser(description="Clinical RAG agent (CLI)")
    parser.add_argument(
        "--rebuild", action="store_true", help="Rebuild the FAISS index from scratch"
    )
    parser.add_argument(
        "--category",
        choices=sorted(VALID_CATEGORIES),
        default=None,
        help="Restrict retrieval to one document category",
    )
    args = parser.parse_args()

    engine = RAGEngine()

    try:
        engine.initialize(rebuild=args.rebuild)

        print("\nClinical RAG Agent Initialized (Type 'exit' to quit)")
        if args.category:
            print(f"Filtering retrieval to category: {args.category}")
        print("-" * 50)

        history: list[tuple[str, str]] = []

        while True:
            question = input("\nEnter your clinical question: ")
            if question.lower() == "exit":
                break

            result = engine.ask(
                question=question, history=history, category_filter=args.category
            )
            print("\nAgent:", result["answer"])

            history.append((question, result["answer"]))

            if result["sources"]:
                print("\nSources retrieved:")
                for source in result["sources"]:
                    print(f"- {source}")

    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()