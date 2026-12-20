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
    MODEL,
    RERANK_CACHE_DIR,
    RERANKER_MODEL,
    ROUTER_MODEL,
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
        f"[{i}] {re.sub(r'\s+', ' ', doc.page_content).strip()[:900]}"
        for i, doc in enumerate(documents[:4], start=1)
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
    min_relevance_score: float | None = None,
    sub_queries: list[str] | None = None,
) -> list[Document]:
    """Rerank documents (sub-question aware for decomposition) and verify gray-zone matches."""
    if not documents:
        return []

    min_rel = float(
        cfg.MIN_RELEVANCE_SCORE if min_relevance_score is None else min_relevance_score
    )
    min_chunk = float(getattr(cfg, "MIN_CHUNK_SCORE", 0.15))
    gray_zone = float(getattr(cfg, "GRAY_ZONE_THRESHOLD", 0.35))

    queries = [question]
    seen_q = {question.strip().lower()}
    for sq in sub_queries or []:
        cleaned = (sq or "").strip()
        if cleaned and cleaned.lower() not in seen_q:
            queries.append(cleaned)
            seen_q.add(cleaned.lower())

    best_scores: dict[int, float] = {}
    guaranteed_indices: set[int] = set()

    for q_idx, query_text in enumerate(queries):
        passages = [
            {"id": idx, "text": doc.page_content}
            for idx, doc in enumerate(documents)
        ]
        results = ranker.rerank(RerankRequest(query=query_text, passages=passages))
        if not results:
            continue

        top_id_for_q: int | None = None
        top_score_for_q = -1.0

        for item in results:
            doc_id = int(item["id"])
            score = float(item["score"])
            if score > best_scores.get(doc_id, -1.0):
                best_scores[doc_id] = score
            if score > top_score_for_q:
                top_score_for_q = score
                top_id_for_q = doc_id

        # Guarantee the top qualifying chunk for each decomposition sub-question
        if q_idx > 0 and top_id_for_q is not None and top_score_for_q >= min_chunk:
            guaranteed_indices.add(top_id_for_q)

    if not best_scores:
        return []

    top_score = max(best_scores.values())
    if top_score < min_rel:
        return []

    scored_docs: list[Document] = []
    for idx, doc in enumerate(documents):
        meta = dict(doc.metadata or {})
        meta["relevance_score"] = round(best_scores.get(idx, 0.0), 4)
        scored_docs.append(Document(page_content=doc.page_content, metadata=meta))

    selected = select_flexible_top_k(
        scored_docs,
        guaranteed_indices=guaranteed_indices,
    )
    if top_score < gray_zone and not is_context_sufficient(question, selected):
        return []

    return selected


def select_flexible_top_k(
    scored_docs: list[Document],
    base_k: int | None = None,
    max_k: int | None = None,
    score_threshold: float | None = None,
    min_chunk_score: float | None = None,
    relative_score_ratio: float | None = None,
    min_keep_k: int = 1,
    guaranteed_indices: set[int] | None = None,
) -> list[Document]:
    """Select top-k reranked chunks with relative noise pruning and guaranteed sub-query slots."""
    if not scored_docs:
        return []

    base_k = int(cfg.FINAL_K if base_k is None else base_k)
    max_k = int(cfg.MAX_TOP_K if max_k is None else max_k)
    score_threshold = float(
        cfg.RERANK_SCORE_THRESHOLD if score_threshold is None else score_threshold
    )
    min_chunk_score = float(
        getattr(cfg, "MIN_CHUNK_SCORE", 0.15)
        if min_chunk_score is None
        else min_chunk_score
    )
    relative_score_ratio = float(
        getattr(cfg, "RELATIVE_SCORE_RATIO", 0.50)
        if relative_score_ratio is None
        else relative_score_ratio
    )

    if max_k < base_k:
        raise ValueError(
            f"MAX_TOP_K ({max_k}) cannot be smaller than FINAL_K ({base_k})."
        )

    indexed = sorted(
        enumerate(scored_docs),
        key=lambda pair: float((pair[1].metadata or {}).get("relevance_score", 0.0)),
        reverse=True,
    )

    top_score = float((indexed[0][1].metadata or {}).get("relevance_score", 0.0))
    effective_floor = max(min_chunk_score, top_score * relative_score_ratio)

    high_score_count = sum(
        1
        for _, doc in indexed
        if float((doc.metadata or {}).get("relevance_score", 0.0)) >= score_threshold
    )
    selected_count = min(max(high_score_count, base_k), max_k)

    guaranteed_set = guaranteed_indices or set()
    guaranteed_items = [
        (idx, doc)
        for idx, doc in indexed
        if idx in guaranteed_set
        and float((doc.metadata or {}).get("relevance_score", 0.0)) >= min_chunk_score
    ]
    qualifying = [
        (idx, doc)
        for idx, doc in indexed
        if idx not in guaranteed_set
        and float((doc.metadata or {}).get("relevance_score", 0.0)) >= effective_floor
    ]

    if len(guaranteed_items) + len(qualifying) < min_keep_k:
        return [doc for _, doc in indexed[:min_keep_k]]

    picked: list[tuple[int, Document]] = []
    picked_ids: set[int] = set()

    for idx, doc in guaranteed_items:
        if len(picked) >= max_k:
            break
        picked.append((idx, doc))
        picked_ids.add(idx)

    target_k = min(max(selected_count, len(picked)), max_k)
    for idx, doc in qualifying:
        if len(picked) >= target_k:
            break
        if idx not in picked_ids:
            picked.append((idx, doc))
            picked_ids.add(idx)

    picked.sort(
        key=lambda pair: float((pair[1].metadata or {}).get("relevance_score", 0.0)),
        reverse=True,
    )
    return [doc for _, doc in picked]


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