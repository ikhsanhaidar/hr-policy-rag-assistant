"""Ask grounded questions about indexed HR policies."""

import argparse

from app.generation.rag_service import RAGService


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Ask questions about indexed HR policies."
    )
    parser.add_argument(
        "question",
        help="HR policy question.",
    )
    return parser.parse_args()


def main() -> None:
    """Run one grounded HR policy question."""

    arguments = parse_arguments()

    with RAGService() as service:
        response = service.answer(arguments.question)

    print("\nAnswer:")
    print(response.answer)

    if not response.sources:
        return

    print("\nSources:")

    for source in response.sources:
        print(
            f"[S{source.rank}] {source.document_id} — "
            f"{source.section_title} "
            f"(score={source.score:.4f})"
        )


if __name__ == "__main__":
    main()
