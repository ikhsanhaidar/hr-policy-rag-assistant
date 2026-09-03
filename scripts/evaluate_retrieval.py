"""Evaluate semantic retrieval against a labeled question set."""

import json
from pathlib import Path
from statistics import fmean
from time import perf_counter

from app.retrieval.policy_retriever import PolicyRetriever
from app.schemas.retrieval import SearchResult

CASES_PATH = Path("evaluation/retrieval_cases.json")


def find_document_rank(
    results: list[SearchResult],
    expected_document_id: str,
) -> int | None:
    """Return the first rank containing the expected document."""

    for rank, result in enumerate(results, start=1):
        if result.chunk.metadata.document_id == expected_document_id:
            return rank

    return None


def main() -> None:
    """Run the labeled retrieval evaluation."""

    cases: list[dict[str, str | None]] = json.loads(
        CASES_PATH.read_text(encoding="utf-8")
    )

    positive_count = 0
    positive_hits = 0
    reciprocal_rank_total = 0.0

    negative_count = 0
    negative_rejections = 0

    latencies_ms: list[float] = []

    with PolicyRetriever() as retriever:
        for case in cases:
            case_id = str(case["id"])
            question = str(case["question"])
            expected_document_id = case["expected_document_id"]

            started_at = perf_counter()
            results = retriever.retrieve(question)
            latency_ms = (perf_counter() - started_at) * 1000
            latencies_ms.append(latency_ms)

            returned_document_ids = [
                result.chunk.metadata.document_id for result in results
            ]

            if expected_document_id is None:
                negative_count += 1
                passed = not results

                if passed:
                    negative_rejections += 1

                status = "PASS" if passed else "FAIL"
                print(
                    f"{status} {case_id} | negative | "
                    f"returned={returned_document_ids} | "
                    f"{latency_ms:.1f} ms"
                )
                continue

            positive_count += 1
            rank = find_document_rank(
                results,
                expected_document_id,
            )
            passed = rank is not None

            if passed and rank is not None:
                positive_hits += 1
                reciprocal_rank_total += 1 / rank

            status = "PASS" if passed else "FAIL"
            print(
                f"{status} {case_id} | "
                f"expected={expected_document_id} | "
                f"rank={rank} | "
                f"returned={returned_document_ids} | "
                f"{latency_ms:.1f} ms"
            )

    hit_rate = positive_hits / positive_count
    mean_reciprocal_rank = reciprocal_rank_total / positive_count
    negative_rejection_rate = negative_rejections / negative_count
    average_latency_ms = fmean(latencies_ms)

    print("\nRetrieval Evaluation Summary")
    print(f"Positive cases          : {positive_count}")
    print(f"Hit@3                   : {hit_rate:.2%}")
    print(f"MRR                     : {mean_reciprocal_rank:.4f}")
    print(f"Negative rejection rate : {negative_rejection_rate:.2%}")
    print(f"Average latency         : {average_latency_ms:.1f} ms")


if __name__ == "__main__":
    main()
