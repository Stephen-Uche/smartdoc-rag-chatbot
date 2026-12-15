from langchain_core.documents import Document

from app.retrieval import vector_store


def test_add_documents_uses_requested_collection(monkeypatch):
    calls = {}

    class FakeVectorStore:
        def add_documents(self, documents):
            calls["documents"] = documents

    def fake_get_vector_store(collection_name=None):
        calls["collection_name"] = collection_name
        return FakeVectorStore()

    monkeypatch.setattr(vector_store, "get_vector_store", fake_get_vector_store)
    documents = [Document(page_content="content")]

    vector_store.add_documents(documents, collection_name="chat")

    assert calls == {"collection_name": "chat", "documents": documents}
