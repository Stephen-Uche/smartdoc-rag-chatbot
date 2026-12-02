
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.generation.rag_pipeline import answer_question, format_context


def test_format_context_includes_source_and_page():
    documents = [
        Document(
            page_content="RAG combines retrieval and generation.",
            metadata={"source": "guide.pdf", "page": 0},
        )
    ]

    context = format_context(documents)

    assert "Source 1: guide.pdf, page 1" in context
    assert "retrieval and generation" in context


def test_answer_question_returns_answer_and_sources():
    documents = [
        Document(
            page_content="The launch date is 15 June.",
            metadata={"source": "plan.txt"},
        )
    ]

    def fake_retriever(question, k):
        return documents

    fake_llm = FakeListChatModel(responses=["The launch date is 15 June [Source 1]."])

    result = answer_question(
        "When is the launch?", retriever=fake_retriever, llm=fake_llm
    )

    assert "15 June" in result["answer"]
    assert result["sources"][0]["source"] == "plan.txt"


def test_no_documents_returns_fallback_without_calling_llm():
    def empty_retriever(question, k):
        return []

    result = answer_question("Unknown?", retriever=empty_retriever)

    assert "could not find" in result["answer"]
    assert result["sources"] == []