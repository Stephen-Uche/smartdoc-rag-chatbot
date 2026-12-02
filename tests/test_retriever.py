import pytest

from app.retrieval.retriever import retrieve_documents


def test_empty_question_is_rejected():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        retrieve_documents("   ")
