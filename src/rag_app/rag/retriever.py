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

def interleave_unique_documents(
    document_lists: list[list[Document]],
    limit: int | None = None,
) -> list[Document]:
    """Deduplicate round-robin across ranked lists so every sub-query keeps top slots."""
    unique: dict[str, Document] = {}
    max_len = max((len(docs) for docs in document_lists), default=0)

    for rank_idx in range(max_len):
        for docs in document_lists:
            if rank_idx >= len(docs):
                continue
            doc = docs[rank_idx]
            unique.setdefault(document_key(doc), doc)
            if limit is not None and len(unique) >= limit:
                return list(unique.values())

    return list(unique.values())


def _video_group_key(doc: Document) -> object | None:
    """Return a stable video identifier for candidate diversity capping."""
    meta = doc.metadata or {}
    if meta.get("video_number") is not None:
        return meta["video_number"]
    return meta.get("source_file")


def cap_candidates_per_video(
    docs: list[Document],
    max_per_video: int,
    limit: int,
) -> list[Document]:
    """Keep up to max_per_video chunks per video first, then backfill up to limit."""
    if not docs or limit <= 0:
        return []
    if max_per_video <= 0:
        return docs[:limit]

    picked: list[Document] = []
    picked_indices: set[int] = set()
    video_counts: dict[object, int] = {}

    for idx, doc in enumerate(docs):
        if len(picked) >= limit:
            return picked
        vkey = _video_group_key(doc)
        if vkey is not None and video_counts.get(vkey, 0) >= max_per_video:
            continue
        picked.append(doc)
        picked_indices.add(idx)
        if vkey is not None:
            video_counts[vkey] = video_counts.get(vkey, 0) + 1

    if len(picked) < limit:
        for idx, doc in enumerate(docs):
            if len(picked) >= limit:
                break
            if idx not in picked_indices:
                picked.append(doc)

    return picked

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
    max_per_video = int(getattr(cfg, "MAX_CANDIDATES_PER_VIDEO", 5))
    vector_docs = vectorstore.similarity_search(query, k=k)
    if not cfg.HYBRID_SEARCH:
        return cap_candidates_per_video(vector_docs, max_per_video, k)
    keyword_docs = bm25_search(query, k=k)
    fused = reciprocal_rank_fusion([vector_docs, keyword_docs])
    return cap_candidates_per_video(fused, max_per_video, k)


@traceable(name="retrieve_with_strategy_and_queries")
def retrieve_with_strategy_and_queries(
    question: str,
    strategy: str,
) -> tuple[list[Document], list[str]]:
    """Run the selected retrieval strategy and return (documents, sub_queries)."""
    max_candidates = int(getattr(cfg, "MAX_RERANK_CANDIDATES", 28))
    max_per_video = int(getattr(cfg, "MAX_CANDIDATES_PER_VIDEO", 5))

    if strategy == "direct":
        return retrieve_candidates(question)[:max_candidates], []

    if strategy == "hyde":
        raw_docs = retrieve_candidates(question)
        hyde_doc = generate_hypothetical_document(question)
        if hyde_doc.strip().lower() == question.strip().lower():
            return raw_docs[:max_candidates], []
        docs = reciprocal_rank_fusion([raw_docs, retrieve_candidates(hyde_doc)])
        return cap_candidates_per_video(docs, max_per_video, max_candidates), []

    if strategy == "step_back":
        broader_query = generate_step_back_query(question)
        lists = [retrieve_candidates(question)]
        if broader_query.strip().lower() != question.strip().lower():
            lists.append(retrieve_candidates(broader_query))
        docs = interleave_unique_documents(lists)
        return cap_candidates_per_video(docs, max_per_video, max_candidates), []

    if strategy == "decomposition":
        subquestions = generate_subquestions(question) or [question]
        docs = interleave_unique_documents([retrieve_candidates(sq) for sq in subquestions])
        return cap_candidates_per_video(docs, max_per_video, max_candidates), subquestions

    if strategy == "rag_fusion":
        generated = generate_fusion_queries(question)
        queries = [question]
        seen_q = {question.strip().lower()}
        for q in generated:
            cleaned = q.strip()
            if cleaned and cleaned.lower() not in seen_q:
                queries.append(cleaned)
                seen_q.add(cleaned.lower())
            if len(queries) >= 4:
                break
        docs = reciprocal_rank_fusion([retrieve_candidates(q) for q in queries])
        return cap_candidates_per_video(docs, max_per_video, max_candidates), []

    raise ValueError(f"Unknown retrieval strategy: {strategy}")


@traceable(name="retrieve_with_strategy")
def retrieve_with_strategy(question: str, strategy: str) -> list[Document]:
    """Run the selected retrieval strategy and return its ranked documents."""
    docs, _ = retrieve_with_strategy_and_queries(question, strategy)
    return docs