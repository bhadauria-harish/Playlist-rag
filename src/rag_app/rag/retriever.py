"""Retrieve candidate documents using vector, keyword, and routed searches."""

from langchain_core.documents import Document
from langsmith import traceable

import rag_app.core.config as cfg
from rag_app.rag.router import (
    generate_fusion_queries,
    generate_hypothetical_document,
    generate_step_back_query,
    generate_subquestions,
)
from rag_app.rag.store import bm25_docs, bm25_index, tokenize, vectorstore


def document_key(doc: Document) -> str:
    """Return a stable identity for a document when source metadata is available."""
    metadata = doc.metadata or {}
    source = metadata.get("source_file", "")
    chunk = metadata.get("chunk_index", "")
    if source and chunk is not None and chunk != "":
        return f"{source}:{chunk}"
    return doc.page_content


def unique_documents(document_lists: list[list[Document]]) -> list[Document]:
    """Return the first document for each document key, preserving input order."""
    unique: dict[str, Document] = {}
    for documents in document_lists:
        for doc in documents:
            unique.setdefault(document_key(doc), doc)
    return list(unique.values())


def reciprocal_rank_fusion(
    document_lists: list[list[Document]],
    rrf_k: int = 60,
) -> list[Document]:
    """Fuse ranked document lists using reciprocal-rank scores."""
    fused_scores: dict[str, float] = {}
    documents_by_key: dict[str, Document] = {}

    for documents in document_lists:
        for rank, doc in enumerate(documents, start=1):
            key = document_key(doc)
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (rank + rrf_k)
            documents_by_key[key] = doc

    ranked_keys = sorted(
        fused_scores,
        key=lambda key: fused_scores[key],
        reverse=True,
    )
    return [documents_by_key[key] for key in ranked_keys]


def bm25_search(query: str, k: int | None = None) -> list[Document]:
    """Return the highest-scoring BM25 documents for a query."""
    limit = int(k if k is not None else cfg.CANDIDATE_K)
    if bm25_index is None or not bm25_docs:
        return []

    tokens = tokenize(query)
    if not tokens:
        return []

    scores = bm25_index.get_scores(tokens)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [bm25_docs[i] for i in ranked_indices[:limit] if scores[i] > 0]


@traceable(name="retrieve_candidates")
def retrieve_candidates(query: str) -> list[Document]:
    """Retrieve candidates, optionally fusing vector and keyword results."""
    k = int(cfg.CANDIDATE_K if cfg.RERANKING else cfg.FINAL_K)
    vector_docs = vectorstore.similarity_search(query, k=k)
    if not cfg.HYBRID_SEARCH:
        return vector_docs
    keyword_docs = bm25_search(query, k=k)
    return reciprocal_rank_fusion([vector_docs, keyword_docs])[:k]


@traceable(name="retrieve_with_strategy_and_queries")
def retrieve_with_strategy_and_queries(
    question: str,
    strategy: str,
) -> tuple[list[Document], list[str]]:
    """Run the selected retrieval strategy and return (documents, sub_queries)."""
    if strategy == "direct":
        return retrieve_candidates(question), []

    if strategy == "hyde":
        return retrieve_candidates(generate_hypothetical_document(question)), []

    if strategy == "step_back":
        broader_query = generate_step_back_query(question)
        docs = unique_documents(
            [
                retrieve_candidates(question),
                retrieve_candidates(broader_query),
            ]
        )
        return docs, []

    if strategy == "decomposition":
        subquestions = generate_subquestions(question) or [question]
        docs = unique_documents([retrieve_candidates(sq) for sq in subquestions])
        return docs, subquestions

    if strategy == "rag_fusion":
        queries = generate_fusion_queries(question) or [question]
        docs = reciprocal_rank_fusion([retrieve_candidates(q) for q in queries])
        return docs, []

    raise ValueError(f"Unknown retrieval strategy: {strategy}")


@traceable(name="retrieve_with_strategy")
def retrieve_with_strategy(question: str, strategy: str) -> list[Document]:
    """Run the selected retrieval strategy and return its ranked documents."""
    docs, _ = retrieve_with_strategy_and_queries(question, strategy)
    return docs