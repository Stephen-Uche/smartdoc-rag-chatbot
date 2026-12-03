import json
from pathlib import Path

from app.retrieval.retriever import retrieve_documents


def main() -> None:
    cases = json.loads(Path("evaluation/test_questions.json").read_text())
    hits = 0

    for case in cases:
        documents = retrieve_documents(case["question"])
        sources = {document.metadata.get("source") for document in documents}
        passed = case["expected_source"] in sources
        hits += int(passed)
        print(f"{'PASS' if passed else 'FAIL'}: {case['question']} -> {sources}")

    score = hits / len(cases) if cases else 0
    print(f"Retrieval hit rate: {score:.1%} ({hits}/{len(cases)})")


if __name__ == "__main__":
    main()
