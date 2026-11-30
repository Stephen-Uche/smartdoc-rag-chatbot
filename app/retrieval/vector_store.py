from langchain_chroma import Chroma
from langchain_core.documents import Document

from app.config import settings
from app.ingestion.embedding_service import create_embedding_service


def get_vector_store() -> Chroma:
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=create_embedding_service(),
        persist_directory=settings.persist_directory,
    )


def add_documents(documents: list[Document]) -> Chroma:
    if not documents:
        raise ValueError("No document chunks were supplied.")
    vector_store = get_vector_store()
    vector_store.add_documents(documents)
    return vector_store
