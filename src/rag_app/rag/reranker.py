"""Rerank retrieved documents, verify gray-zone sufficiency, and optionally compress context."""

import re

from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from groq import BadRequestError
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langsmith import traceable

import rag_app.core.config as cfg
from rag_app.core.config import (
    ENV_FILE,
    FINAL_K,
    MAX_TOP_K,
    MIN_RELEVANCE_SCORE,
    MODEL,
    RERANK_CACHE_DIR,
    RERANK_SCORE_THRESHOLD,
    RERANKER_MODEL,
    ROUTER_MODEL,
    MIN_CHUNK_SCORE,
)
from rag_app.rag.prompts import compression_prompt, sufficiency_prompt
from rag_app.schemas.rag import CompressedContext

load_dotenv(ENV_FILE, override=True)

GRAY_ZONE_THRESHOLD = float(getattr(cfg, "GRAY_ZONE_THRESHOLD", 0.35))
MIN_CHUNK_SCORE = float(getattr(cfg, "MIN_CHUNK_SCORE", 0.15))

REFUSAL_RE = re.compile(
    r"(i['’]m sorry|sorry|can['’]t\s+(?:help|assist|comply|fulfill|provide)|"
    r"cannot\s+(?:help|assist|comply|fulfill|provide)|"
    r"unable to\s+(?:help|assist|comply|fulfill|provide)|"
    r"content_policy|safety\s+policy)",
    re.IGNORECASE,
)

llm = ChatGroq(model=MODEL, temperature=0)
router_llm = ChatGroq(model=ROUTER_MODEL, temperature=0)

RERANK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
ranker = Ranker(model_name=RERANKER_MODEL, cache_dir=str(RERANK_CACHE_DIR))

compression_chain = compression_prompt | llm.with_structured_output(CompressedContext)
sufficiency_chain = sufficiency_prompt | router_llm | StrOutputParser()


@traceable(name="check_context_sufficiency")
def is_context_sufficient(question: str, documents: list[Document]) -> bool:
    """Verify gray-zone retrieval evidence with plain-text YES/NO (no tool calling)."""
    if not documents:
        return False

    excerpts = "\n\n".join(
        f"[{i}] {re.sub(r'\s+', ' ', doc.page_content).strip()[:500]}"
        for i, doc in enumerate(documents[:3], start=1)
    )
    try:
        verdict = sufficiency_chain.invoke(
            {
                "question": question,
                "context": excerpts,
            }
        ).strip().upper()
        return verdict.startswith("YES")
    except BadRequestError as err:
        if REFUSAL_RE.search(str(err)):
            return False
        raise


@traceable(name="rerank_documents")
def rerank_documents(
    question: str,
    documents: list[Document],
    min_relevance_score: float = MIN_RELEVANCE_SCORE,
) -> list[Document]:
    """Rerank documents, discard low-relevance results, and verify gray-zone matches."""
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

    selected = select_flexible_top_k(scored_docs)
    if top_score < GRAY_ZONE_THRESHOLD and not is_context_sufficient(question, selected):
        return []

    return selected


def select_flexible_top_k(
    scored_docs: list[Document],
    base_k: int = FINAL_K,
    max_k: int = MAX_TOP_K,
    score_threshold: float = RERANK_SCORE_THRESHOLD,
    min_chunk_score: float = MIN_CHUNK_SCORE,
    min_keep_k: int = 2,
) -> list[Document]:
    """Select top-k reranked documents dynamically and prune low-score trailing noise."""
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
    candidates = ordered_docs[:selected_count]

    filtered = [
        doc
        for doc in candidates
        if float((doc.metadata or {}).get("relevance_score", 0.0)) >= min_chunk_score
    ]
    return filtered if len(filtered) >= min_keep_k else candidates[:min_keep_k]


@traceable(name="compress_context")
def compress_context(question: str, documents: list[Document]) -> list[Document]:
    """Extract relevant text from retrieved documents, preserving source metadata."""
    if not documents:
        return []

    formatted_docs = "\n\n".join(
        f"[Doc {i}] {re.sub(r'\s+', ' ', doc.page_content).strip()}"
        for i, doc in enumerate(documents, start=1)
    )

    try:
        result = compression_chain.invoke(
            {
                "question": question,
                "documents": formatted_docs,
            }
        )
    except BadRequestError as err:
        err_text = str(err)
        if "tool_use_failed" in err_text or "json_validate_failed" in err_text:
            return [] if REFUSAL_RE.search(err_text) else documents
        raise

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