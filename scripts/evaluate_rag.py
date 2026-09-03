"""Evaluate grounded RAG answers against labeled test cases."""

import json
import re
from pathlib import Path
from statistics import fmean
from time import perf_counter

from app.generation.rag_service import RAGService

CASES_PATH = Path("evaluation/rag_cases.json")
CITATION_PATTERN = re.compile(r"\[S\d+\]")


def main() -> None:
    """Run the labeled RAG answer evaluation."""

    cases: list[dict[str, object]] = json.loads(CASES_PATH.read_text(encoding="utf-8"))

    passed_cases = 0
    context_correct_count = 0
    source_correct_count = 0

    positive_count = 0
    keyword_correct_count = 0
    citation_correct_count = 0
    positive_latencies_ms: list[float] = []

    negative_count = 0
    negative_rejections = 0
    negative_latencies_ms: list[float] = []

    with RAGService() as service:
        for case in cases:
            case_id = str(case["id"])
            question = str(case["question"])
            expected_context_found = case["expected_context_found"] is True
            expected_document_id = case["expected_document_id"]
            required_keywords = [str(keyword) for keyword in case["required_keywords"]]

            started_at = perf_counter()
            response = service.answer(question)
            latency_ms = (perf_counter() - started_at) * 1000

            context_correct = response.context_found == expected_context_found

            returned_document_ids = {source.document_id for source in response.sources}

            if expected_document_id is None:
                source_correct = not response.sources
            else:
                source_correct = str(expected_document_id) in returned_document_ids

            normalized_answer = response.answer.casefold()
            matched_keywords = [
                keyword
                for keyword in required_keywords
                if keyword.casefold() in normalized_answer
            ]
            keyword_correct = len(matched_keywords) == len(required_keywords)

            citation_found = bool(CITATION_PATTERN.search(response.answer))
            citation_correct = (
                citation_found if expected_context_found else not citation_found
            )

            case_passed = all(
                [
                    context_correct,
                    source_correct,
                    keyword_correct,
                    citation_correct,
                ]
            )

            if case_passed:
                passed_cases += 1

            if context_correct:
                context_correct_count += 1

            if source_correct:
                source_correct_count += 1

            if expected_context_found:
                positive_count += 1
                positive_latencies_ms.append(latency_ms)

                if keyword_correct:
                    keyword_correct_count += 1

                if citation_correct:
                    citation_correct_count += 1
            else:
                negative_count += 1
                negative_latencies_ms.append(latency_ms)

                if not response.context_found:
                    negative_rejections += 1

            status = "PASS" if case_passed else "FAIL"
            print(
                f"{status} {case_id} | "
                f"context={context_correct} | "
                f"source={source_correct} | "
                f"keywords={len(matched_keywords)}/"
                f"{len(required_keywords)} | "
                f"citation={citation_correct} | "
                f"{latency_ms:.1f} ms"
            )
            print(f"  Answer: {response.answer}")

    total_cases = len(cases)

    print("\nRAG Evaluation Summary")
    print(f"Case pass rate           : {passed_cases / total_cases:.2%}")
    print(f"Context decision accuracy: {context_correct_count / total_cases:.2%}")
    print(f"Source accuracy          : {source_correct_count / total_cases:.2%}")
    print(f"Keyword correctness      : {keyword_correct_count / positive_count:.2%}")
    print(f"Citation compliance      : {citation_correct_count / positive_count:.2%}")
    print(f"Negative rejection rate  : {negative_rejections / negative_count:.2%}")
    print(f"Average positive latency : {fmean(positive_latencies_ms):.1f} ms")
    print(f"Average negative latency : {fmean(negative_latencies_ms):.1f} ms")


if __name__ == "__main__":
    main()
