"""Rerank retrieved documents and optionally compress their context."""

import re

from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langsmith import traceable

from rag_app.core.config import (
    ENV_FILE,
    FINAL_K,
    MAX_TOP_K,
    MIN_RELEVANCE_SCORE,
    MODEL,
    RERANK_CACHE_DIR,
    RERANK_SCORE_THRESHOLD,
    RERANKER_MODEL,
)
from rag_app.rag.prompts import compression_prompt
from rag_app.schemas.rag import CompressedContext

load_dotenv(ENV_FILE, override=True)
llm = ChatGroq(model=MODEL, temperature=0)

RERANK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
ranker = Ranker(model_name=RERANKER_MODEL, cache_dir=str(RERANK_CACHE_DIR))

compression_chain = compression_prompt | llm.with_structured_output(CompressedContext)


@traceable(name="rerank_documents")
def rerank_documents(
    question: str,
    documents: list[Document],
    min_relevance_score: float = MIN_RELEVANCE_SCORE,
) -> list[Document]:
    """Rerank documents, discard low-relevance results, and apply the top-k policy."""
    if not documents:
        return []

    passages = [
        {"id": idx, "text": doc.page_content, "meta": dict(doc.metadata or {})}
        for idx, doc in enumerate(documents)
    ]
    rerank_request = RerankRequest(query=question, passages=passages)
    results = ranker.rerank(rerank_request)
    if not results:
        return []

    top_score = max(float(item["score"]) for item in results)
    if top_score < min_relevance_score:
        return []

    scored_docs: list[Document] = []
    for item in results:
        meta = dict(item.get("meta") or {})
        meta["relevance_score"] = round(float(item["score"]), 4)
        scored_docs.append(
            Document(
                page_content=item["text"],
                metadata=meta,
            )
        )

    return select_flexible_top_k(scored_docs)


def select_flexible_top_k(
    scored_docs: list[Document],
    base_k: int = FINAL_K,
    max_k: int = MAX_TOP_K,
    score_threshold: float = RERANK_SCORE_THRESHOLD,
) -> list[Document]:
    """
    Select top-k reranked documents dynamically:
    - If more than `base_k` chunks meet `score_threshold`, keep all of them up to `max_k`.
    - Otherwise, fall back to the top `base_k` chunks.
    """
    if not scored_docs:
        return []

    if max_k < base_k:
        raise ValueError(f"MAX_TOP_K ({max_k}) cannot be smaller than FINAL_K ({base_k}).")

    ordered_docs = sorted(
        scored_docs,
        key=lambda doc: float((doc.metadata or {}).get("relevance_score", 0.0)),
        reverse=True,
    )

    high_score_count = sum(
        1
        for doc in ordered_docs
        if float((doc.metadata or {}).get("relevance_score", 0.0)) >= score_threshold
    )

    selected_count = min(max(high_score_count, base_k), max_k)
    return ordered_docs[:selected_count]


@traceable(name="compress_context")
def compress_context(question: str, documents: list[Document]) -> list[Document]:
    """Extract relevant text from retrieved documents, preserving source metadata."""
    if not documents:
        return []

    formatted_docs = "\n\n".join(
        f"[Doc {i}] {re.sub(r'\s+', ' ', doc.page_content).strip()}"
        for i, doc in enumerate(documents, start=1)
    )

    result = compression_chain.invoke(
        {
            "question": question,
            "documents": formatted_docs,
        }
    )

    compressed_docs: list[Document] = []
    seen_indices: set[int] = set()

    for chunk in result.chunks:
        idx = chunk.doc_index
        text = chunk.compressed_content.strip()
        if not text or idx in seen_indices or not (1 <= idx <= len(documents)):
            continue

        seen_indices.add(idx)
        orig = documents[idx - 1]
        compressed_docs.append(
            Document(page_content=text, metadata=dict(orig.metadata))
        )

    return compressed_docs or documents