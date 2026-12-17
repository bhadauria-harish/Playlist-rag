"""Initialize the persistent vector store and its in-memory BM25 index."""

import re

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi

from rag_app.core.config import (
    CHROMA_DB_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    ENV_FILE,
)

load_dotenv(ENV_FILE, override=True)


def load_store() -> Chroma:
    """Create the configured Chroma store with normalized CPU embeddings."""
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    if not CHROMA_DB_DIR.exists():
        raise FileNotFoundError(f"ChromaDB directory not found: {CHROMA_DB_DIR}")

    return Chroma(
        persist_directory=str(CHROMA_DB_DIR),
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
    )


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens for BM25 search."""
    return re.findall(r"\w+", text.lower())


def build_bm25_index(store: Chroma) -> tuple[BM25Okapi | None, list[Document]]:
    """Build a BM25 index from the documents currently stored in Chroma."""
    raw = store.get(include=["documents", "metadatas"])
    texts = raw.get("documents") or []
    metadatas = raw.get("metadatas") or [{} for _ in texts]

    docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(texts, metadatas)
        if text
    ]
    if not docs:
        return None, []

    return BM25Okapi([tokenize(doc.page_content) for doc in docs]), docs


vectorstore = load_store()
bm25_index, bm25_docs = build_bm25_index(vectorstore)