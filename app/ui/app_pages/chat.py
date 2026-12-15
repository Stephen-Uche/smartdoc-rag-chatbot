import time
from hashlib import sha256
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from app.config import settings
from app.generation.rag_pipeline import answer_question
from app.ingestion.document_loader import load_documents
from app.ingestion.text_processor import split_documents
from app.retrieval.retriever import retrieve_documents
from app.retrieval.vector_store import add_documents


st.title("📚 SmartDoc RAG chatbot 📚")
st.caption("Upload documents, index them, and ask grounded questions.")

st.session_state.setdefault("indexed_documents", {})


def retrieve_session_documents(question: str, k: int | None):
    return retrieve_documents(
        question,
        k,
        collection_name=settings.chat_collection_name,
        document_ids=list(st.session_state.indexed_documents),
    )


with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or Markdown files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
        key="document_uploads",
    )

    if st.button("Index documents", disabled=not uploaded_files):
        try:
            settings.validate()
            with st.spinner("Reading and indexing documents..."):
                with TemporaryDirectory() as temporary_directory:
                    paths = []
                    pending_documents = {}
                    for uploaded_file in uploaded_files:
                        file_bytes = uploaded_file.getvalue()
                        document_id = sha256(file_bytes).hexdigest()
                        path = Path(temporary_directory) / uploaded_file.name
                        path.write_bytes(file_bytes)
                        paths.append(path)
                        pending_documents[path.name] = {
                            "document_id": document_id,
                            "name": uploaded_file.name,
                            "type": uploaded_file.type,
                            "bytes": file_bytes,
                        }

                    documents = load_documents(paths)
                    for document in documents:
                        upload = pending_documents[document.metadata["source"]]
                        document.metadata["document_id"] = upload["document_id"]
                    chunks = split_documents(
                        documents,
                        chunk_size=settings.chunk_size,
                        chunk_overlap=settings.chunk_overlap,
                    )
                    add_documents(
                        chunks,
                        collection_name=settings.chat_collection_name,
                    )
                    for upload in pending_documents.values():
                        st.session_state.indexed_documents[
                            upload["document_id"]
                        ] = upload
            st.success(
                f"Indexed {len(chunks)} chunks from "
                f"{len(pending_documents)} document(s)."
            )
        except Exception as error:
            st.error(f"Indexing failed: {error}")

    if st.session_state.indexed_documents:
        st.subheader("Indexed in this session")
        for document_id, document in st.session_state.indexed_documents.items():
            with st.expander(document["name"]):
                if document["name"].lower().endswith(".pdf"):
                    st.pdf(
                        document["bytes"],
                        key=f"pdf_{document_id}",
                        alt=f"Preview of {document['name']}",
                    )
                else:
                    st.caption("Preview is currently available for PDF files.")
    else:
        st.info("No documents have been indexed in this session.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about your documents")
if question:
    response_started = time.perf_counter()
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents..."):
                result = answer_question(
                    question,
                    retriever=retrieve_session_documents,
                )
            st.markdown(result["answer"])

            if result["sources"]:
                with st.expander("Retrieved sources"):
                    for index, source in enumerate(result["sources"], start=1):
                        page = f", page {source['page']}" if source["page"] else ""
                        st.markdown(
                            f"**Source {index}: {source['source']}{page}**\n\n"
                            f"{source['content']}"
                        )
                        st.divider()
        except Exception as error:
            result = {"answer": f"Unable to answer: {error}", "sources": []}
            st.error(result["answer"])

    response_seconds = time.perf_counter() - response_started
    st.session_state.messages.append(
        {"role": "assistant", "content": result["answer"]}
    )
    st.session_state.chat_activity.append(
        {
            "asked_at": datetime.now(timezone.utc).isoformat(),
            "question": question,
            "answer": result["answer"],
            "response_seconds": round(response_seconds, 3),
            "sources": sorted(
                {
                    source["source"]
                    for source in result["sources"]
                    if source.get("source")
                }
            ),
            "source_count": len(result["sources"]),
            "succeeded": not result["answer"].startswith("Unable to answer:"),
        }
    )
