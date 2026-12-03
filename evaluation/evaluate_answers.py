import json
from pathlib import Path

from app.generation.rag_pipeline import answer_question


def main() -> None:
    cases = json.loads(Path("evaluation/test_questions.json").read_text())
    passed_count = 0

    for case in cases:
        result = answer_question(case["question"])
        answer = result["answer"].lower()
        passed = all(term.lower() in answer for term in case["expected_answer_terms"])
        passed_count += int(passed)
        print(f"{'PASS' if passed else 'FAIL'}: {case['question']}")
        print(f"  {result['answer']}")

    score = passed_count / len(cases) if cases else 0
    print(f"Answer term score: {score:.1%} ({passed_count}/{len(cases)})")


if __name__ == "__main__":
    main()
