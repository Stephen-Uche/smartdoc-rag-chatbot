import pytest
from langchain_core.documents import Document

from app.ingestion.text_processor import split_documents


def test_long_document_is_split_and_metadata_is_preserved():
    document = Document(page_content="word " * 300, metadata={"source": "notes.txt"})

    chunks = split_documents([document], chunk_size=120, chunk_overlap=20)

    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "notes.txt" for chunk in chunks)
    assert [chunk.metadata["chunk_id"] for chunk in chunks] == list(
        range(len(chunks))
    )


def test_invalid_overlap_is_rejected():
    with pytest.raises(ValueError):
        split_documents([], chunk_size=100, chunk_overlap=100)
