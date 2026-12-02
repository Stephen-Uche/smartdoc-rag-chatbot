import pytest

from app.ingestion.document_loader import load_document


def test_load_text_document(tmp_path):
    file_path = tmp_path / "example.txt"
    file_path.write_text("SmartDoc retrieves useful context.", encoding="utf-8")

    documents = load_document(file_path)

    assert len(documents) == 1
    assert "useful context" in documents[0].page_content
    assert documents[0].metadata["source"] == "example.txt"


def test_unsupported_extension_is_rejected(tmp_path):
    file_path = tmp_path / "example.csv"
    file_path.write_text("a,b", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file type"):
        load_document(file_path)
