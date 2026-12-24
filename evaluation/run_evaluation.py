import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from app.generation.rag_pipeline import answer_question
from app.retrieval.retriever import retrieve_documents
from evaluation.metrics.answer_metrics import (
    citation_accuracy,
    correctly_refused,
    term_correctness,
)
from evaluation.metrics.retrieval_metrics import (
    mean,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "test_questions.json"
RESULTS_DIR = ROOT / "evaluation" / "results"
TOP_K = 5


def stable_chunk_id(document) -> str:
    source = Path(str(document.metadata.get("source", "unknown"))).name
    chunk_id = document.metadata.get("chunk_id", "unknown")
    return f"{source}::{chunk_id}"


def run_tests() -> dict:
    process = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=no"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return {
        "passed": process.returncode == 0,
        "exit_code": process.returncode,
        "output": (process.stdout + process.stderr).strip(),
    }


def evaluate_case(case: dict) -> dict:
    question = case["question"]

    retrieval_started = time.perf_counter()
    documents = retrieve_documents(question, k=TOP_K)
    retrieval_seconds = time.perf_counter() - retrieval_started

    retrieved_ids = [stable_chunk_id(document) for document in documents]
    relevant_ids = case["relevant_chunk_ids"]

    answer_started = time.perf_counter()
    result = answer_question(question, k=TOP_K)
    answer_seconds = time.perf_counter() - answer_started
    answer = result["answer"]

    if case["is_answerable"]:
        correctness = term_correctness(
            answer, case["expected_answer_terms"]
        )
        refusal_score = None
    else:
        correctness = None
        refusal_score = float(correctly_refused(answer))

    return {
        "id": case["id"],
        "question": question,
        "question_type": case["question_type"],
        "is_answerable": case["is_answerable"],
        "answer": answer,
        "reference_answer": case["reference_answer"],
        "retrieved_chunk_ids": retrieved_ids,
        "relevant_chunk_ids": relevant_ids,
        "recall_at_5": (
            recall_at_k(retrieved_ids, relevant_ids, TOP_K)
            if case["is_answerable"]
            else None
        ),
        "precision_at_5": (
            precision_at_k(retrieved_ids, relevant_ids, TOP_K)
            if case["is_answerable"]
            else None
        ),
        "reciprocal_rank": (
            reciprocal_rank(retrieved_ids, relevant_ids)
            if case["is_answerable"]
            else None
        ),
        "term_correctness": correctness,
        "citation_accuracy": (
            citation_accuracy(answer, len(result["sources"]))
            if case["is_answerable"]
            else None
        ),
        "correct_refusal": refusal_score,
        "retrieval_seconds": round(retrieval_seconds, 3),
        "answer_seconds": round(answer_seconds, 3),
    }


def numeric(rows: list[dict], key: str) -> list[float]:
    return [float(row[key]) for row in rows if row[key] is not None]


def write_csv(rows: list[dict], path: Path) -> None:
    columns = [
        "id", "question", "question_type", "is_answerable",
        "recall_at_5", "precision_at_5", "reciprocal_rank",
        "term_correctness", "citation_accuracy", "correct_refusal",
        "retrieval_seconds", "answer_seconds", "answer",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {column: row.get(column) for column in columns} for row in rows
        )


def main() -> None:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) != 50:
        print(f"Warning: expected 50 cases, found {len(cases)}")

    rows = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['question']}")
        rows.append(evaluate_case(case))

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "questions_evaluated": len(rows),
        "summary": {
            "recall_at_5": mean(numeric(rows, "recall_at_5")),
            "precision_at_5": mean(numeric(rows, "precision_at_5")),
            "mrr": mean(numeric(rows, "reciprocal_rank")),
            "answer_correctness": mean(
                numeric(rows, "term_correctness")
            ),
            "citation_accuracy": mean(
                numeric(rows, "citation_accuracy")
            ),
            "unanswerable_handling": mean(
                numeric(rows, "correct_refusal")
            ),
            "average_answer_seconds": mean(
                numeric(rows, "answer_seconds")
            ),
        },
        "targets": {
            "recall_at_5": 0.90,
            "precision_at_5": 0.80,
            "mrr": 0.85,
            "answer_correctness": 0.85,
            "citation_accuracy": 0.95,
            "unanswerable_handling": 0.90,
        },
        "code_quality": run_tests(),
        "details": rows,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "evaluation_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    write_csv(rows, RESULTS_DIR / "evaluation_results.csv")

    print(json.dumps(report["summary"], indent=2))
    print(f"Results written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()