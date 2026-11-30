import argparse
from pathlib import Path

from app.config import settings
from app.ingestion.document_loader import load_documents
from app.ingestion.text_processor import split_documents
from app.retrieval.vector_store import add_documents


def ingest(file_paths: list[str]) -> int:
    settings.validate()
    documents = load_documents([Path(path) for path in file_paths])
    chunks = split_documents(
        documents,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    add_documents(chunks)
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into SmartDoc.")
    parser.add_argument("files", nargs="+", help="PDF, DOCX, TXT, or MD files")
    args = parser.parse_args()

    chunk_count = ingest(args.files)
    print(f"Indexed {chunk_count} chunks from {len(args.files)} file(s).")


if __name__ == "__main__":
    main()
