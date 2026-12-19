"""Coordinate the retrieval, post-processing, and answer-generation stages."""

from contextlib import nullcontext
import time
from typing import Any

from langsmith import traceable

try:
    from langchain_core.callbacks import get_usage_metadata_callback
except ImportError:
    def get_usage_metadata_callback() -> Any:
        return nullcontext()

import rag_app.core.config as cfg
from rag_app.rag.deduplicator import remove_chunk_overlaps
from rag_app.rag.generator import extract_sources, generate_answer
from rag_app.rag.reranker import compress_context, rerank_documents
from rag_app.rag.retriever import retrieve_with_strategy, retrieve_with_strategy_and_queries
from rag_app.rag.router import select_strategy


def _get_active_toggles() -> dict[str, bool]:
    return {
        "ROUTING": bool(cfg.ROUTING),
        "HYBRID_SEARCH": bool(cfg.HYBRID_SEARCH),
        "RERANKING": bool(cfg.RERANKING),
        "DEDUPLICATION": bool(cfg.DEDUPLICATION),
        "COMPRESSION": bool(cfg.COMPRESSION),
    }


@traceable(name="retrieve_and_compress")
def retrieve_and_compress(
    question: str,
    forced_strategy: str | None = None,
) -> dict[str, Any]:
    """Run strategy selection, retrieval, reranking, and context post-processing."""
    toggles = _get_active_toggles()
    timings_ms: dict[str, float] = {}
    t_start = time.perf_counter()

    # 1. Routing
    t0 = time.perf_counter()
    if forced_strategy is not None:
        strategy = forced_strategy
    elif toggles["ROUTING"]:
        strategy = select_strategy(question)
    else:
        strategy = cfg.DEFAULT_STRATEGY
    timings_ms["routing"] = round((time.perf_counter() - t0) * 1000, 2)

    if strategy in {"out_of_scope", "unsafe"}:
        timings_ms["retrieval"] = 0.0
        timings_ms["rerank"] = 0.0
        timings_ms["post_process"] = 0.0
        timings_ms["retrieval_total"] = round((time.perf_counter() - t_start) * 1000, 2)
        return {
            "question": question,
            "strategy": strategy,
            "active_toggles": toggles,
            "retrieved_documents": [],
            "reranked_documents": [],
            "compressed_documents": [],
            "sources": [],
            "timings_ms": timings_ms,
        }

    # 2. Candidate Retrieval
    t0 = time.perf_counter()
    candidates, sub_queries = retrieve_with_strategy_and_queries(question, strategy)
    timings_ms["retrieval"] = round((time.perf_counter() - t0) * 1000, 2)

    # 3. Reranking
    t0 = time.perf_counter()
    if toggles["RERANKING"]:
        reranked_docs = rerank_documents(
            question,
            candidates,
            sub_queries=sub_queries,
        )
    else:
        reranked_docs = candidates[: cfg.FINAL_K]
    timings_ms["rerank"] = round((time.perf_counter() - t0) * 1000, 2)

    # 4. Overlap Deduplication & Optional Compression
    t0 = time.perf_counter()
    if toggles["DEDUPLICATION"]:
        reranked_docs = remove_chunk_overlaps(reranked_docs)

    if toggles["COMPRESSION"]:
        compressed_docs = compress_context(question, reranked_docs)
    else:
        compressed_docs = reranked_docs
    timings_ms["post_process"] = round((time.perf_counter() - t0) * 1000, 2)
    timings_ms["retrieval_total"] = round((time.perf_counter() - t_start) * 1000, 2)

    return {
        "question": question,
        "strategy": strategy,
        "active_toggles": toggles,
        "retrieved_documents": candidates,
        "reranked_documents": reranked_docs,
        "compressed_documents": compressed_docs,
        "sources": extract_sources(compressed_docs),
        "timings_ms": timings_ms,
    }


@traceable(name="rag_pipeline")
def run_rag(
    question: str,
    forced_strategy: str | None = None,
) -> dict[str, Any]:
    """Return the generated answer, retrieved context, sources, timings, and usage."""
    t_total = time.perf_counter()

    with get_usage_metadata_callback() as usage_cb:
        retrieval_result = retrieve_and_compress(
            question,
            forced_strategy=forced_strategy,
        )
        compressed_docs = retrieval_result["compressed_documents"]

        t0 = time.perf_counter()
        answer = generate_answer(
            question,
            compressed_docs,
            strategy=retrieval_result["strategy"],
        )
        gen_ms = round((time.perf_counter() - t0) * 1000, 2)

    timings_ms = {
        **retrieval_result["timings_ms"],
        "generation": gen_ms,
        "total": round((time.perf_counter() - t_total) * 1000, 2),
    }

    usage_meta = getattr(usage_cb, "usage_metadata", None) or {}
    input_tokens = sum(m.get("input_tokens", 0) for m in usage_meta.values())
    output_tokens = sum(m.get("output_tokens", 0) for m in usage_meta.values())

    return {
        **retrieval_result,
        "answer": answer,
        "timings_ms": timings_ms,
        "token_usage": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    }