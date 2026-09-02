"""Command-line entry point for indexing sample HR policies."""

from pathlib import Path

from app.ingestion.indexing_pipeline import PolicyIndexingPipeline

SOURCE_DIRECTORY = Path("data/sample")


def main() -> None:
    """Index sample HR policy documents into Qdrant."""

    with PolicyIndexingPipeline() as pipeline:
        result = pipeline.run(SOURCE_DIRECTORY)

    print(f"Documents loaded   : {result.documents_loaded}")
    print(f"Chunks created     : {result.chunks_created}")
    print(f"Points upserted    : {result.points_upserted}")
    print(f"Points in Qdrant   : {result.points_in_collection}")


if __name__ == "__main__":
    main()
