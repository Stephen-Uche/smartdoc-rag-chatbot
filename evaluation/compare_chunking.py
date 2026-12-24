import csv
import time
from pathlib import Path

from app.ingestion.document_loader import load_documents
from app.ingestion.text_processor import split_documents
from app.retrieval.vector_store import add_documents


ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = [ROOT / "docs" / "ai-ml-dl.md"]
CONFIGURATIONS = [
    ("small", 250, 40),
    ("medium", 500, 75),
    ("large", 800, 120),
]


def main() -> None:
    documents = load_documents(SOURCE_FILES)
    rows = []

    for name, chunk_size, overlap in CONFIGURATIONS:
        collection = f"smartdoc_eval_{name}"
        started = time.perf_counter()
        chunks = split_documents(
            documents,
            chunk_size=chunk_size,
            chunk_overlap=overlap,
        )
        add_documents(chunks, collection_name=collection)
        elapsed = time.perf_counter() - started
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

    output = ROOT / "evaluation" / "results" / "chunking_indexes.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()