import os
from dataclasses import dataclass

from dotenv import load_dotenv


load_dotenv()


@dataclass(frozen=True)
class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")
    embedding_model: str = os.getenv(
        "OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"
    )
    persist_directory: str = os.getenv("CHROMA_PERSIST_DIRECTORY", ".chroma")
    collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "smartdoc")
    chat_collection_name: str = os.getenv(
        "CHROMA_CHAT_COLLECTION_NAME", "smartdoc_chat"
    )
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "4"))

    def validate(self) -> None:
        if not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is missing. Copy .env.example to .env and run 'export OPENAI_API_KEY=\"your_openai_api_key\"' to add your key."
            )
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.retrieval_k < 1:
            raise ValueError("RETRIEVAL_K must be at least 1.")


settings = Settings()
#settings.validate()
