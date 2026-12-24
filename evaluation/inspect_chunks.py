from pathlib import Path

from chromadb import PersistentClient

from app.config import settings


def main() -> None:
    client = PersistentClient(path=settings.persist_directory)
    store = client.get_collection(settings.collection_name)
    data = store.get(include=["documents", "metadatas"])

    for chroma_id, text, metadata in zip(
        data["ids"], data["documents"], data["metadatas"]
    ):
        source = Path(str(metadata.get("source", "unknown"))).name
        chunk_id = metadata.get("chunk_id", "unknown")
        stable_id = f"{source}::{chunk_id}"
        print(f"\n{stable_id} (Chroma ID: {chroma_id})")
        print(text)


if __name__ == "__main__":
    main()
