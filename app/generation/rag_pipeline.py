from typing import Callable

from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel

from app.generation.llm_service import create_llm
from app.generation.prompt_manager import get_rag_prompt
from app.retrieval.retriever import retrieve_documents


Retriever = Callable[[str, int | None], list[Document]]


def format_context(documents: list[Document]) -> str:
    sections = []
    for index, document in enumerate(documents, start=1):
        source = document.metadata.get("source", "unknown")
        page = document.metadata.get("page")
        location = f", page {page + 1}" if isinstance(page, int) else ""
        sections.append(
            f"[Source {index}: {source}{location}]\n{document.page_content}"
        )
    return "\n\n".join(sections)


def answer_question(
    question: str,
    *,
    k: int | None = None,
    retriever: Retriever = retrieve_documents,
    llm: BaseChatModel | None = None,
) -> dict:
    clean_question = question.strip()
    if not clean_question:
        raise ValueError("Question cannot be empty.")

    documents = retriever(clean_question, k)
    if not documents:
        return {
            "answer": "I could not find the answer in the uploaded documents.",
            "sources": [],
        }

    prompt_value = get_rag_prompt().invoke(
        {"context": format_context(documents), "question": clean_question}
    )
    response = (llm or create_llm()).invoke(prompt_value)

    sources = [
        {
            "source": document.metadata.get("source", "unknown"),
            "page": (
                document.metadata["page"] + 1
                if isinstance(document.metadata.get("page"), int)
                else None
            ),
            "content": document.page_content,
        }
        for document in documents
    ]
    return {"answer": str(response.content), "sources": sources}
