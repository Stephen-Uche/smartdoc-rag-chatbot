import pytest

from app.retrieval import retriever
from app.retrieval.retriever import retrieve_documents


def test_empty_question_is_rejected():
    with pytest.raises(ValueError, match="Question cannot be empty"):
        retrieve_documents("   ")


def test_empty_document_scope_returns_no_results():
    assert retrieve_documents("question", document_ids=[]) == []


def test_retrieval_is_scoped_to_collection_and_documents(monkeypatch):
    calls = {}

    class FakeVectorStore:
        def similarity_search(self, question, *, k, filter):
            calls.update(question=question, k=k, filter=filter)
            return []

    def fake_get_vector_store(collection_name=None):
        calls["collection_name"] = collection_name
        return FakeVectorStore()

    monkeypatch.setattr(retriever, "get_vector_store", fake_get_vector_store)

    result = retrieve_documents(
        " scoped question ",
        k=2,
        collection_name="chat",
        document_ids=["document-1"],
    )

    assert result == []
    assert calls == {
        "collection_name": "chat",
        "question": "scoped question",
        "k": 2,
        "filter": {"document_id": {"$in": ["document-1"]}},
    }
