import re

from dotenv import load_dotenv
from flashrank import Ranker, RerankRequest
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langsmith import traceable

from rag_app.core.config import ENV_FILE, FINAL_K, MODEL, RERANK_CACHE_DIR
from rag_app.rag.prompts import compression_prompt
from rag_app.schemas.rag import CompressedContext

load_dotenv(ENV_FILE, override=True)
llm = ChatGroq(model=MODEL, temperature=0)

RERANK_CACHE_DIR.mkdir(parents=True, exist_ok=True)
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir=str(RERANK_CACHE_DIR))

compression_chain = compression_prompt | llm.with_structured_output(CompressedContext)


@traceable(name="rerank_documents")
def rerank_documents(question: str, documents: list[Document]) -> list[Document]:
    if not documents:
        return []

    passages = [
        {"id": idx, "text": doc.page_content}
        for idx, doc in enumerate(documents)
    ]
    results = ranker.rerank(RerankRequest(query=question, passages=passages))

    ranked_docs = []
    for item in results[:FINAL_K]:
        orig = documents[item["id"]]
        ranked_docs.append(
            Document(
                page_content=orig.page_content,
                metadata={**orig.metadata, "rerank_score": float(item["score"])},
            )
        )
    return ranked_docs


@traceable(name="compress_context")
def compress_context(question: str, documents: list[Document]) -> list[Document]:
    if not documents:
        return []

    formatted_docs = "\n\n".join(
        f"[Doc {i}] {re.sub(r'\\s+', ' ', doc.page_content).strip()}"
        for i, doc in enumerate(documents, start=1)
    )

    result = compression_chain.invoke({
        "question": question,
        "documents": formatted_docs,
    })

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