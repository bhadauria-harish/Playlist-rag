from langsmith import traceable

from rag_app.rag.generator import extract_sources, generate_answer
from rag_app.rag.reranker import compress_context, rerank_documents
from rag_app.rag.retriever import retrieve_with_strategy
from rag_app.rag.router import select_strategy

from rag_app.core.config import COMPRESSION


@traceable(name="retrieve_and_compress")
def retrieve_and_compress(question: str) -> dict:
    """Eval point 1: runs strategy selection -> hybrid retrieval -> reranking -> compression."""
    strategy = select_strategy(question)
    candidates = retrieve_with_strategy(question, strategy)
    reranked_docs = rerank_documents(question, candidates)
    if COMPRESSION:
        compressed_docs = compress_context(question, reranked_docs)  # keep your existing compression call
    else:
        compressed_docs = reranked_docs

    return {
        "question": question,
        "strategy": strategy,
        "retrieved_documents": candidates,
        "reranked_documents": reranked_docs,
        "compressed_documents": compressed_docs,
        "sources": extract_sources(compressed_docs),
    }


@traceable(name="rag_pipeline")
def run_rag(question: str) -> dict:
    """End-to-end pipeline returning both compressed context and final answer with source metadata."""
    retrieval_result = retrieve_and_compress(question)
    compressed_docs = retrieval_result["compressed_documents"]
    answer = generate_answer(question, compressed_docs)

    return {
        **retrieval_result,
        "answer": answer,
    }