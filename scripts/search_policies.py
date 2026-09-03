"""Search indexed HR policy chunks from the command line."""

import argparse

from app.retrieval.policy_retriever import (
    DEFAULT_MIN_SCORE,
    DEFAULT_TOP_K,
    PolicyRetriever,
)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description="Search indexed HR policy documents.")
    parser.add_argument(
        "query",
        help="Question or search query.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Maximum number of policy chunks to return.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=DEFAULT_MIN_SCORE,
        help="Minimum similarity score required for a result.",
    )
    return parser.parse_args()


def main() -> None:
    """Run semantic policy retrieval."""

    arguments = parse_arguments()

    with PolicyRetriever() as retriever:
        results = retriever.retrieve(
            query=arguments.query,
            top_k=arguments.top_k,
            min_score=arguments.min_score,
        )

    if not results:
        print("No relevant policy chunks found.")
        return

    for rank, result in enumerate(results, start=1):
        metadata = result.chunk.metadata

        print(f"\n[{rank}] Score     : {result.score:.4f}")
        print(f"Document ID : {metadata.document_id}")
        print(f"Title       : {metadata.title}")
        print(f"Section     : {metadata.section_title}")
        print(f"Chunk ID    : {metadata.chunk_id}")
        print("Content:")
        print(result.chunk.content)


if __name__ == "__main__":
    main()
