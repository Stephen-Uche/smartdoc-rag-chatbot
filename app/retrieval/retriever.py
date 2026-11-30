from langchain_core.documents import Document

from app.config import settings
from app.retrieval.vector_store import get_vector_store


def retrieve_documents(question: str, k: int | None = None) -> list[Document]:
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question cannot be empty.")

    result_count = k if k is not None else settings.retrieval_k
    if result_count < 1:
        raise ValueError("k must be at least 1.")

    return get_vector_store().similarity_search(clean_question, k=result_count)
