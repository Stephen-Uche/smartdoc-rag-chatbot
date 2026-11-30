from pathlib import Path

from docx import Document as DocxDocument
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def load_document(file_path: str | Path) -> list[Document]:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(path))
    elif suffix == ".docx":
        docx = DocxDocument(path)
        text = "\n".join(paragraph.text for paragraph in docx.paragraphs)
        return [Document(page_content=text, metadata={"source": path.name})]
    elif suffix in {".txt", ".md"}:
        loader = TextLoader(str(path), encoding="utf-8")
    else:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{suffix}'. Use: {supported}")

    documents = loader.load()
    for document in documents:
        document.metadata["source"] = path.name
    return documents


def load_documents(file_paths: list[str | Path]) -> list[Document]:
    documents: list[Document] = []
    for file_path in file_paths:
        documents.extend(load_document(file_path))
    return documents
