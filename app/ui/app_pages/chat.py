import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from app.config import settings
from app.generation.rag_pipeline import answer_question
from app.ingestion.document_loader import load_documents
from app.ingestion.text_processor import split_documents
from app.retrieval.vector_store import add_documents


st.title("SmartDoc RAG chatbot")
st.caption("Upload documents, index them, and ask grounded questions.")

with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or Markdown files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Index documents", disabled=not uploaded_files):
        try:
            settings.validate()
            with st.spinner("Reading and indexing documents..."):
                with TemporaryDirectory() as temporary_directory:
                    paths = []
                    for uploaded_file in uploaded_files:
                        path = Path(temporary_directory) / uploaded_file.name
                        path.write_bytes(uploaded_file.getbuffer())
                        paths.append(path)

                    documents = load_documents(paths)
                    chunks = split_documents(
                        documents,
                        chunk_size=settings.chunk_size,
                        chunk_overlap=settings.chunk_overlap,
                    )
                    add_documents(chunks)
            st.success(f"Indexed {len(chunks)} chunks.")
        except Exception as error:
            st.error(f"Indexing failed: {error}")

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
                result = answer_question(question)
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
