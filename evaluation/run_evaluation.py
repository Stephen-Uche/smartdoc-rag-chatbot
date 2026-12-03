import json
import math
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.generation.rag_pipeline import answer_question
from app.retrieval.retriever import retrieve_documents


PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_ROOT / "evaluation" / "test_questions.json"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results.json"


def percentile(values: list[float], percentage: float) -> float:
    if not values:
        return 0.0

    ordered = sorted(values)
    index = max(0, math.ceil((percentage / 100) * len(ordered)) - 1)
    return ordered[index]


def run_pytest() -> dict:
    process = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=no"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    output = f"{process.stdout}\n{process.stderr}"

    passed_match = re.search(r"(\d+) passed", output)
    failed_match = re.search(r"(\d+) failed", output)
    error_match = re.search(r"(\d+) errors?", output)

    passed = int(passed_match.group(1)) if passed_match else 0
    failed = int(failed_match.group(1)) if failed_match else 0
    errors = int(error_match.group(1)) if error_match else 0
    total = passed + failed + errors

    return {
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "total": total,
        "pass_rate": passed / total if total else 0.0,
        "exit_code": process.returncode,
    }


def run_evaluation() -> dict:
    cases = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    details = []
    retrieval_hits = 0
    accurate_answers = 0
    response_times = []

    for case in cases:
        question = case["question"]

        retrieval_start = time.perf_counter()
        documents = retrieve_documents(question)
        retrieval_seconds = time.perf_counter() - retrieval_start

        retrieved_sources = {
            Path(document.metadata.get("source", "")).name
            for document in documents
        }

        retrieval_passed = case["expected_source"] in retrieved_sources
        retrieval_hits += int(retrieval_passed)

        answer_start = time.perf_counter()
        result = answer_question(question)
        response_seconds = time.perf_counter() - answer_start
        response_times.append(response_seconds)

        answer = result["answer"]
        expected_terms = case["expected_answer_terms"]

        answer_passed = all(
            term.casefold() in answer.casefold()
            for term in expected_terms
        )
        accurate_answers += int(answer_passed)

        details.append(
            {
                "question": question,
                "answer": answer,
                "expected_source": case["expected_source"],
                "retrieved_sources": sorted(retrieved_sources),
                "retrieval_passed": retrieval_passed,
                "answer_passed": answer_passed,
                "expected_terms": expected_terms,
                "retrieval_seconds": round(retrieval_seconds, 3),
                "response_seconds": round(response_seconds, 3),
            }
        )

    total = len(cases)

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "answer_accuracy": accurate_answers / total if total else 0.0,
            "retrieval_hit_rate": retrieval_hits / total if total else 0.0,
            "average_response_seconds": (
                sum(response_times) / len(response_times)
                if response_times
                else 0.0
            ),
            "p95_response_seconds": percentile(response_times, 95),
            "questions_evaluated": total,
        },
        "code_quality": run_pytest(),
        "details": details,
    }


def write_evaluation_report() -> dict:
    report = run_evaluation()
    temporary_path = RESULTS_PATH.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(RESULTS_PATH)
    return report


if __name__ == "__main__":
    write_evaluation_report()
    print(f"Evaluation written to {RESULTS_PATH}")
