from langchain_core.documents import Document

from app.config import settings
from app.retrieval.vector_store import get_vector_store


def retrieve_documents(
    question: str,
    k: int | None = None,
    *,
    collection_name: str | None = None,
    document_ids: list[str] | None = None,
) -> list[Document]:
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question cannot be empty.")

    result_count = k if k is not None else settings.retrieval_k
    if result_count < 1:
        raise ValueError("k must be at least 1.")

    if document_ids is not None and not document_ids:
        return []

    metadata_filter = (
        {"document_id": {"$in": document_ids}} if document_ids else None
    )
    return get_vector_store(collection_name).similarity_search(
        clean_question,
        k=result_count,
        filter=metadata_filter,
    )
