# Step-by-Step Evaluation System Tutorial

This tutorial turns the design in `evaluation_system.md` into a working evaluation workflow for the SmartDoc RAG chatbot. Follow the steps in order from the project root.

The finished workflow will:

1. prepare and index the source documents;
2. create a manually verified evaluation dataset;
3. measure Recall@5, Precision@5, and Mean Reciprocal Rank (MRR);
4. measure answer correctness, citation accuracy, and unanswerable-question handling;
5. run the automated software tests;
6. save detailed JSON and CSV results; and
7. compare three chunking configurations.

> **Important:** The current project uses OpenAI embeddings, character-based chunks, and ChromaDB. Consequently, running the evaluator requires an OpenAI API key and may incur API charges.

## Step 1 — Open the project and create a virtual environment

Open a terminal and run:

```bash
# Open the project directory.
cd /Users/stephenucheosedumme/smartdoc-rag-chatbot
# Create an isolated Python environment.
python3 -m venv .venv
# Activate the virtual environment on macOS or Linux.
source .venv/bin/activate
# Update pip inside the active environment.
python -m pip install --upgrade pip
# Install the project's dependencies.
pip install -r requirements.txt
```

On Windows PowerShell, activate the environment with:

```powershell
# Activate the virtual environment in PowerShell.
.venv\Scripts\Activate.ps1
```

Check that Python can import the project:

```bash
# Check that Python can import the project package.
python -c "import app; print('SmartDoc import succeeded')"
```

## Step 2 — Configure the environment

Copy the example configuration:

```bash
# Create local settings from the example file.
cp .env.example .env
```

Open `.env` and add a real API key. For the first evaluation run, use top-5 retrieval:

```dotenv
# Set your API key in this local file.
OPENAI_API_KEY="your-real-api-key"
# Choose the model that generates answers.
OPENAI_CHAT_MODEL=gpt-4o-mini
# Choose the model that embeds documents and questions.
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
# Set the directory where Chroma keeps its index.
CHROMA_PERSIST_DIRECTORY=.chroma
# Choose the collection used by the CLI evaluator.
CHROMA_COLLECTION_NAME=smartdoc
# Choose the separate collection used by chat uploads.
CHROMA_CHAT_COLLECTION_NAME=smartdoc_chat
# Set the target chunk length in characters.
CHUNK_SIZE=500
# Repeat some text across neighboring chunks to preserve context.
CHUNK_OVERLAP=75
# Set the default number of retrieved chunks.
RETRIEVAL_K=5
```

Do not commit `.env`. Confirm that `.gitignore` contains these entries:

```gitignore
# Keep local credentials out of version control.
.env
# Exclude the machine-specific virtual environment.
.venv/
# Exclude the local vector index.
.chroma/
# Exclude generated Python bytecode.
__pycache__/
# Exclude pytest's local cache.
.pytest_cache/
```

The project's `RecursiveCharacterTextSplitter` interprets `CHUNK_SIZE` and `CHUNK_OVERLAP` as **characters**, not tokens. Therefore, the values above reproduce the numeric design configuration but not token-exact splitting. Token-exact chunking would require changing the splitter implementation.

## Step 3 — Run the existing automated tests

Run:

```bash
# Run the test suite with compact output.
python -m pytest -q
```

All tests should pass before evaluating RAG quality. These tests cover document loading, chunking, vector storage, retrieval validation, and the RAG pipeline without requiring live model calls.

If a test fails, fix the software failure before interpreting evaluation scores. Retrieval metrics are not meaningful when the underlying pipeline is broken.

## Step 4 — Index the evaluation document

This repository includes `docs/ai-ml-dl.md` and `docs/ai-ml-dl.pdf`. Use one version consistently so that source names in the dataset match Chroma metadata.

For the Markdown version, run:

```bash
# Index the Markdown source used for evaluation.
python -m app.main docs/ai-ml-dl.md
```

Expected output resembles:

```text
Indexed 12 chunks from 1 file(s).
```

The exact number depends on the selected chunk size and overlap.

Avoid indexing the same document repeatedly into the same collection. Chroma will add more records instead of automatically replacing old records. For repeatable experiments, Step 12 uses a separate collection name for every chunking configuration.

## Step 5 — Create a verified evaluation dataset

Replace the small example in `evaluation/test_questions.json` with a dataset whose records use this schema:

```json
[
  {
    "id": "factual-001",
    "question": "What is deep learning?",
    "question_type": "factual",
    "reference_answer": "Deep learning is a subset of machine learning based on multilayer neural networks.",
    "expected_answer_terms": ["machine learning", "neural networks"],
    "relevant_chunk_ids": ["ai-ml-dl.md::0"],
    "expected_source": "ai-ml-dl.md",
    "is_answerable": true
  },
  {
    "id": "unanswerable-001",
    "question": "What is the company's vacation policy?",
    "question_type": "unanswerable",
    "reference_answer": "The information is not available in the documents.",
    "expected_answer_terms": [],
    "relevant_chunk_ids": [],
    "expected_source": null,
    "is_answerable": false
  }
]
```

Build 50 manually checked questions using the distribution from the design:

| Type | Count |
|---|---:|
| Factual | 15 |
| Explanation | 10 |
| Complex/multi-section | 10 |
| Paraphrased | 5 |
| Unanswerable | 10 |
| **Total** | **50** |

For every answerable question:

1. find the answer in the original document;
2. write a concise reference answer;
3. record every chunk that contains evidence for the answer;
4. record the source filename exactly as stored in metadata; and
5. have a second person check the question, answer, and relevant chunk IDs when possible.

Do not invent relevant chunk IDs. To inspect the indexed chunks, create `evaluation/inspect_chunks.py`:

```python
from app.retrieval.vector_store import get_vector_store


def main() -> None:
    # Open the configured Chroma collection.
    store = get_vector_store()
    # Read stored text and metadata together.
    data = store.get(include=["documents", "metadatas"])

    # Keep each chunk paired with its ID and metadata.
    for chroma_id, text, metadata in zip(
        data["ids"], data["documents"], data["metadatas"]
    ):
        source = metadata.get("source", "unknown")
        chunk_id = metadata.get("chunk_id", "unknown")
        # Build the source-and-chunk label used in the dataset.
        stable_id = f"{source}::{chunk_id}"
        print(f"\n{stable_id} (Chroma ID: {chroma_id})")
        # Print a single-line preview of the stored text.
        print(text[:500].replace("\n", " "))


if __name__ == "__main__":
    main()
```

Run it with:

```bash
# Look up the chunk IDs before labeling questions.
python -m evaluation.inspect_chunks
```

Use the displayed `source::chunk_id` values in `relevant_chunk_ids`.

## Step 6 — Implement retrieval metrics

Create `evaluation/metrics/__init__.py` as an empty file, then create `evaluation/metrics/retrieval_metrics.py`:

```python
def recall_at_k(
    retrieved_ids: list[str], relevant_ids: list[str], k: int = 5
) -> float:
    """Fraction of all relevant chunks found in the first k results."""
    relevant = set(relevant_ids)
    if not relevant:
        return 0.0
    # Use unique IDs from the first k results.
    retrieved = set(retrieved_ids[:k])
    # Divide the number of relevant hits by the number of labeled chunks.
    return len(retrieved & relevant) / len(relevant)


def precision_at_k(
    retrieved_ids: list[str], relevant_ids: list[str], k: int = 5
) -> float:
    """Fraction of the first k result positions that are relevant."""
    # Reject a cutoff that would make precision undefined.
    if k < 1:
        raise ValueError("k must be at least 1")
    relevant = set(relevant_ids)
    retrieved = retrieved_ids[:k]
    # Count relevant positions and divide by the requested cutoff.
    return sum(item in relevant for item in retrieved) / k


def reciprocal_rank(
    retrieved_ids: list[str], relevant_ids: list[str]
) -> float:
    """Reciprocal position of the first relevant result."""
    relevant = set(relevant_ids)
    # Rank positions start at one.
    for rank, item in enumerate(retrieved_ids, start=1):
        if item in relevant:
            # Score the first relevant hit and ignore later hits.
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float:
    # Use zero when there are no scores to average.
    return sum(values) / len(values) if values else 0.0
```

`Precision@5` divides by five even when fewer than five relevant chunks exist. This matches the metric definition in `evaluation_system.md`. Answerable and unanswerable cases must be summarized separately because an unanswerable question intentionally has no relevant chunks.

## Step 7 — Implement deterministic answer metrics

Create `evaluation/metrics/answer_metrics.py`:

```python
import re


# List phrases the evaluator recognizes as evidence of refusal.
REFUSAL_PHRASES = (
    "could not find",
    "cannot find",
    "not available in the documents",
    "not in the provided context",
    "do not have enough information",
)


def term_correctness(answer: str, expected_terms: list[str]) -> float:
    """Return the fraction of required terms present in the answer."""
    # Award full term credit when no terms are required.
    if not expected_terms:
        return 1.0
    normalized = answer.casefold()
    # Count required terms using case-insensitive substring matching.
    matches = sum(term.casefold() in normalized for term in expected_terms)
    return matches / len(expected_terms)


def correctly_refused(answer: str) -> bool:
    normalized = answer.casefold()
    # Check whether the answer contains a recognized refusal phrase.
    return any(phrase in normalized for phrase in REFUSAL_PHRASES)


def citation_numbers(answer: str) -> list[int]:
    """Extract citation numbers from text such as [Source 1]."""
    return [
        # Convert matched source labels to numeric citation indices.
        int(value)
        for value in re.findall(r"\[Source\s+(\d+)\]", answer, re.I)
    ]


def citation_accuracy(answer: str, source_count: int) -> float:
    """Fraction of citations that point to an existing retrieved source."""
    citations = citation_numbers(answer)
    if not citations:
        return 0.0
    # Count citations that refer to a returned source position.
    valid = sum(1 <= citation <= source_count for citation in citations)
    return valid / len(citations)
```

These metrics are transparent and reproducible, but term matching is only a baseline. It cannot reliably judge paraphrases, contradiction, or whether every claim is supported. Step 11 adds human review for these qualities.

## Step 8 — Implement the complete evaluation runner

Replace `evaluation/run_evaluation.py` with the following version:

```python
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


# Resolve paths relative to the repository rather than the working directory.
ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "test_questions.json"
RESULTS_DIR = ROOT / "evaluation" / "results"
# Use the same retrieval cutoff for all cases.
TOP_K = 5


def stable_chunk_id(document) -> str:
    # Keep only the filename so dataset IDs do not depend on absolute paths.
    source = Path(str(document.metadata.get("source", "unknown"))).name
    chunk_id = document.metadata.get("chunk_id", "unknown")
    return f"{source}::{chunk_id}"


def run_tests() -> dict:
    # Run pytest in the current Python environment and capture its output.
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

    # Measure the standalone retrieval call.
    retrieval_started = time.perf_counter()
    # Retrieve from the selected collection.
    documents = retrieve_documents(question, k=TOP_K)
    retrieval_seconds = time.perf_counter() - retrieval_started

    # Convert retrieved documents into IDs comparable to the dataset labels.
    retrieved_ids = [stable_chunk_id(document) for document in documents]
    relevant_ids = case["relevant_chunk_ids"]

    # Measure the full answer pipeline, including its retrieval.
    answer_started = time.perf_counter()
    # Pass the experiment retriever into answer generation.
    result = answer_question(question, k=TOP_K)
    answer_seconds = time.perf_counter() - answer_started
    answer = result["answer"]

    # Score required terms on answerable cases and refusal on the others.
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
        # Retrieval scores apply only to cases with an answer in the corpus.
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
        # Check citation indices against the sources returned with this answer.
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
    # Exclude scores that do not apply before computing averages.
    return [float(row[key]) for row in rows if row[key] is not None]


def write_csv(rows: list[dict], path: Path) -> None:
    # Choose which per-case fields to include in the CSV.
    columns = [
        "id", "question", "question_type", "is_answerable",
        "recall_at_5", "precision_at_5", "reciprocal_rank",
        "term_correctness", "citation_accuracy", "correct_refusal",
        "retrieval_seconds", "answer_seconds", "answer",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        # Write one row per case using the selected columns.
        writer.writerows(
            {column: row.get(column) for column in columns} for row in rows
        )


def main() -> None:
    # Load the labeled benchmark and warn if the question count differs.
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) != 50:
        print(f"Warning: expected 50 cases, found {len(cases)}")

    rows = []
    # Report progress and collect each case's scores.
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['question']}")
        rows.append(evaluate_case(case))

    # Combine aggregate scores, acceptance targets, test output and per-case details.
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

    # Create the output directory before saving the reports.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "evaluation_results.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    write_csv(rows, RESULTS_DIR / "evaluation_results.csv")

    print(json.dumps(report["summary"], indent=2))
    print(f"Results written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
```

Notice that retrieval and answer generation are timed separately. `answer_question()` performs retrieval again, so the recorded answer time includes its own retrieval plus generation. This reflects the user-visible pipeline latency.

## Step 9 — Add unit tests for the metrics

Create `tests/test_evaluation_metrics.py`:

```python
import pytest

from evaluation.metrics.answer_metrics import (
    citation_accuracy,
    correctly_refused,
    term_correctness,
)
from evaluation.metrics.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


# Verify that retrieving two of three relevant chunks gives two-thirds recall.
def test_recall_at_5():
    retrieved = ["a", "x", "b", "y", "z"]
    assert recall_at_k(retrieved, ["a", "b", "c"], 5) == pytest.approx(2 / 3)


# Verify that two relevant slots out of five give 0.4 precision.
def test_precision_at_5():
    retrieved = ["a", "x", "b", "y", "z"]
    assert precision_at_k(retrieved, ["a", "b"], 5) == pytest.approx(0.4)


# Verify that the first relevant result at rank two gives 0.5.
def test_reciprocal_rank():
    assert reciprocal_rank(["x", "b", "a"], ["a", "b"]) == 0.5


# Verify that matching one of two required terms gives partial credit.
def test_term_correctness_is_partial():
    answer = "Deep learning uses neural networks."
    assert term_correctness(answer, ["machine learning", "neural networks"]) == 0.5


# Check that a documented refusal phrase is recognized.
def test_refusal_detection():
    assert correctly_refused(
        "The information is not available in the documents."
    )


# Check that one valid citation out of two gives 0.5.
def test_citation_accuracy():
    assert citation_accuracy("Claim [Source 1] [Source 3]", 2) == 0.5
```

Run all tests again:

```bash
# Run the test suite with compact output.
python -m pytest -q
```

## Step 10 — Run the complete evaluation

Run the evaluator from the project root:

```bash
# Evaluate the benchmark and write JSON and CSV reports.
python -m evaluation.run_evaluation
```

It creates:

```text
evaluation/results/
├── evaluation_results.json
└── evaluation_results.csv
```

Open the JSON summary:

```bash
# Print the summary from the saved JSON report.
python -c "import json; print(json.dumps(json.load(open('evaluation/results/evaluation_results.json'))['summary'], indent=2))"
```

Compare the values with these project targets:

| Metric | Target |
|---|---:|
| Recall@5 | at least 0.90 |
| Precision@5 | at least 0.80 |
| MRR | at least 0.85 |
| Answer correctness | at least 0.85 |
| Citation accuracy | at least 0.95 |
| Unanswerable handling | at least 0.90 |

Do not report targets as achieved results. Only values produced by an actual run belong in the final report.

## Step 11 — Perform human answer-quality review

Automated term matching is insufficient for correctness, relevance, and faithfulness. Select at least 10–20 responses, including failures and every question type, and have a reviewer score each item from 1 to 5.

Create `evaluation/human_review.csv`:

```csv
id,correctness,faithfulness,relevance,citation_support,reviewer_notes
factual-001,5,5,5,5,"Correct and directly supported by the cited passage"
```

Use this rubric:

| Score | Meaning |
|---:|---|
| 1 | Incorrect, unsupported, or does not answer the question |
| 2 | Major errors or mostly unsupported |
| 3 | Partly correct with omissions or weak support |
| 4 | Correct and supported, with only a minor issue |
| 5 | Fully correct, relevant, faithful, and well cited |

For faithfulness, check every factual claim against the retrieved passages. For citation support, verify that the cited passage actually supports the nearby claim; merely producing a valid citation number is not enough.

Convert the mean 1–5 score to a percentage only if your report explains the conversion. One simple conversion is:

```text
percentage = mean_score / 5 × 100
```

## Step 12 — Compare chunking configurations

The design requires three controlled experiments:

| Name | Chunk size | Overlap |
|---|---:|---:|
| Small | 250 | 40 |
| Medium | 500 | 75 |
| Large | 800 | 120 |

The cleanest experiment creates a separate Chroma collection for each configuration. Create `evaluation/compare_chunking.py`:

```python
import csv
import time
from pathlib import Path

from app.ingestion.document_loader import load_documents
from app.ingestion.text_processor import split_documents
from app.retrieval.vector_store import add_documents


# Resolve paths relative to the repository rather than the working directory.
ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [ROOT / "docs" / "ai-ml-dl.md"]
# Define each configuration as a name, chunk size and overlap.
CONFIGURATIONS = [
    ("small", 250, 40),
    ("medium", 500, 75),
    ("large", 800, 120),
]


def main() -> None:
    # Load the same source documents for every configuration.
    documents = load_documents(SOURCE_FILES)
    rows = []

    for name, chunk_size, overlap in CONFIGURATIONS:
        # Give each configuration its own Chroma collection.
        collection = f"smartdoc_eval_{name}"
        started = time.perf_counter()
        # Split the source text using this configuration's settings.
        chunks = split_documents(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )
        # Embed and index the chunks in the experiment collection.
        add_documents(chunks, collection_name=collection)
        elapsed = time.perf_counter() - started
        # Record the chunk count and elapsed indexing time.
        rows.append(
            {
                "configuration": name,
                "collection": collection,
                "chunk_size": chunk_size,
                "overlap": overlap,
                "chunk_count": len(chunks),
                "index_seconds": round(elapsed, 3),
            }
        )
        print(f"Indexed {collection}: {len(chunks)} chunks")

    # Choose where to write the index comparison CSV.
    output = ROOT / "evaluation" / "results" / "chunking_indexes.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        # Write one row per chunking configuration.
        writer.writerows(rows)


if __name__ == "__main__":
    main()
```

Run it once:

```bash
# Build the experiment indexes and record their sizes and timings.
python -m evaluation.compare_chunking
```

Then evaluate each collection. Add a `collection_name` argument to `evaluate_case()` and pass it to retrieval:

```python
# Retrieve from the selected collection.
documents = retrieve_documents(
    question,
    k=TOP_K,
    collection_name=collection_name,
)
```

The current `answer_question()` does not expose `collection_name`. To support isolated experiments, update its call by injecting a retriever:

```python
# Adapt the retriever to the answer pipeline while keeping the collection fixed.
def experiment_retriever(question: str, k: int | None):
    return retrieve_documents(
        question,
        k=k,
        collection_name=collection_name,
    )


# Pass the experiment retriever into answer generation.
result = answer_question(
    question,
    k=TOP_K,
    retriever=experiment_retriever,
)
```

Run the same 50 cases against `smartdoc_eval_small`, `smartdoc_eval_medium`, and `smartdoc_eval_large`. Save one summary row per configuration in `evaluation/results/experiment_results.csv` with:

```csv
configuration,chunk_size,overlap,recall_at_5,precision_at_5,mrr,answer_correctness,citation_accuracy,average_answer_seconds
```

Change only chunk size and overlap. Keep the document set, questions, embedding model, chat model, prompt, top-k value, and scoring code fixed. This makes the comparison fair.

> Re-running the indexing script with the same collection names adds duplicate chunks. Use new collection names for a new experiment run, or explicitly delete only those experiment collections through Chroma before rebuilding them.

## Step 13 — Run linting and optional type checking

The design calls for Ruff and type checking, but they are not currently listed in `requirements.txt`. Install development tools:

```bash
# Install the linting and type-checking tools.
pip install ruff mypy
```

Run:

```bash
# Run the linter on the application, evaluation and tests.
ruff check app evaluation tests
# Check formatting without rewriting files.
ruff format --check app evaluation tests
# Type-check the application and evaluation code.
mypy app evaluation --ignore-missing-imports
```

If these tools are part of the assessed workflow, add pinned versions to a development requirements file so another person can reproduce the checks.

## Step 14 — Write the evaluation report

Complete `docs/evaluation_report.md` using measured values:

```markdown
# SmartDoc Evaluation Report

## Test setup

- Evaluation date: YYYY-MM-DD
- Source documents: docs/ai-ml-dl.md
- Questions: 50
- Embedding model: text-embedding-3-small
- Chat model: gpt-4o-mini
- Retrieval: similarity search, top 5
- Chunk configuration: 500 characters, overlap 75

## Results

| Metric | Target | Actual | Passed? |
|---|---:|---:|:---:|
| Recall@5 | 90% | measured value | Yes/No |
| Precision@5 | 80% | measured value | Yes/No |
| MRR | 0.85 | measured value | Yes/No |
| Answer correctness | 85% | measured value | Yes/No |
| Faithfulness | 90% | human-review value | Yes/No |
| Citation accuracy | 95% | measured/reviewed value | Yes/No |
| Unanswerable handling | 90% | measured value | Yes/No |
| Automated tests | All pass | measured result | Yes/No |

## Chunking experiment

Present the three configurations and explain the trade-off between retrieval,
answer quality, latency, and the number of indexed chunks.

## Failure analysis

List representative failures, their likely causes, and evidence-based changes.

## Limitations

Explain dataset size, evaluator limitations, model variability, API dependency,
and whether the evaluation covers all intended document types.

## Conclusion

State which configuration was selected and justify it using the results.
```

Typical interpretations are:

- low Recall@5: improve chunking, query wording, embeddings, or top-k;
- low Precision@5: reduce irrelevant overlap, improve chunk boundaries, or use reranking;
- good retrieval but poor correctness: improve the prompt or model;
- poor faithfulness: strengthen refusal instructions and require claim-level citations;
- poor unanswerable handling: add an evidence threshold and stricter fallback behavior;
- high latency: reduce context size, cache embeddings, or use a faster model.

## Step 15 — Run the Streamlit application

Start the app:

```bash
# Start the Streamlit interface locally.
streamlit run app/ui/streamlit_app.py
```

Use the Chat page to ask questions and the Evaluation page to inspect live operational metrics. The current dashboard measures success status, passage count, and latency. It does **not** display the offline Recall@5, MRR, correctness, or faithfulness results produced by this tutorial.

## Final completion checklist

- [ ] A verified 50-question dataset exists.
- [ ] The dataset includes 10 unanswerable questions.
- [ ] Every answerable case has verified relevant chunk IDs.
- [ ] Recall@5, Precision@5, and MRR are calculated.
- [ ] Correctness and citation metrics are calculated.
- [ ] Unanswerable-question handling is calculated separately.
- [ ] Human faithfulness and relevance review is complete.
- [ ] All pytest tests pass.
- [ ] Ruff and type checks have been recorded.
- [ ] Three chunk configurations have been compared fairly.
- [ ] Raw JSON/CSV results have been saved.
- [ ] `docs/evaluation_report.md` contains actual results and failure analysis.

When every item is complete, the project will have evidence for both software quality and RAG performance, rather than only a proposed evaluation design.
