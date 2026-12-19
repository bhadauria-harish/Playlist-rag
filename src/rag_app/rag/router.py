"""Select a retrieval strategy and generate strategy-specific search queries."""

import re
from functools import lru_cache

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from groq import BadRequestError
from langsmith import traceable

from rag_app.core.config import ENV_FILE, ROUTER_MODEL
from rag_app.rag.prompts import (
    decomposition_prompt,
    fusion_prompt,
    hyde_prompt,
    selector_prompt,
    step_back_prompt,
)
from rag_app.schemas.rag import StrategyChoice

load_dotenv(ENV_FILE, override=True)
llm = ChatGroq(model=ROUTER_MODEL, temperature=0)

strategy_chain = selector_prompt | llm.with_structured_output(StrategyChoice)
fusion_chain = fusion_prompt | llm | StrOutputParser()
decomposition_chain = decomposition_prompt | llm | StrOutputParser()
step_back_chain = step_back_prompt | llm | StrOutputParser()
hyde_chain = hyde_prompt | llm | StrOutputParser()


REFUSAL_RE = re.compile(
    r"(i['’]m sorry|sorry|can['’]t\s+(?:help|assist|comply|fulfill|provide)|"
    r"cannot\s+(?:help|assist|comply|fulfill|provide)|"
    r"unable to\s+(?:help|assist|comply|fulfill|provide)|"
    r"content_policy|safety\s+policy)",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _get_playlist_topics() -> str:
    """Build a compact list of indexed lecture titles for domain-agnostic routing."""
    from rag_app.rag.store import bm25_docs

    seen: dict[int, str] = {}
    for doc in bm25_docs:
        meta = doc.metadata or {}
        vid = meta.get("video_number")
        title = (meta.get("video_title") or "").strip()
        if title and vid not in seen:
            seen[vid if isinstance(vid, int) else len(seen)] = title

    if not seen:
        return "General lecture transcripts (topic list unavailable)."

    return "\n".join(f"- {title}" for _, title in sorted(seen.items()))

@traceable(name="select_retrieval_strategy")
def select_strategy(question: str) -> str:
    """Choose a retrieval strategy, routing safety refusals to unsafe."""
    try:
        result = strategy_chain.invoke({
            "question": question,
            "playlist_topics": _get_playlist_topics(),
        })
        return result.strategy
    except BadRequestError as err:
        err_text = str(err)
        if "tool_use_failed" in err_text or "json_validate_failed" in err_text:
            return "unsafe" if REFUSAL_RE.search(err_text) else "direct"
        raise


def parse_queries(text: str) -> list[str]:
    """Parse non-empty query lines, stripping numbering, bullets, quotes, and preambles."""
    queries: list[str] = []
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", raw_line).strip()
        line = line.strip(" \"'")
        if not line or line.endswith(":"):
            continue
        key = line.lower()
        if key not in seen:
            seen.add(key)
            queries.append(line)
    return queries


@traceable(name="generate_rag_fusion_queries")
def generate_fusion_queries(question: str) -> list[str]:
    """Generate up to four alternate queries for reciprocal-rank fusion."""
    try:
        result = fusion_chain.invoke({"question": question})
        queries = parse_queries(result)[:4]
        return queries or [question]
    except BadRequestError:
        return [question]


@traceable(name="generate_decomposition_queries")
def generate_subquestions(question: str) -> list[str]:
    """Generate up to three retrieval subquestions."""
    try:
        result = decomposition_chain.invoke({"question": question})
        queries = parse_queries(result)[:3]
        return queries or [question]
    except BadRequestError:
        return [question]


@traceable(name="generate_step_back_query")
def generate_step_back_query(question: str) -> str:
    """Generate a broader query about the principle behind the question."""
    try:
        result = step_back_chain.invoke({"question": question}).strip().strip(" \"'")
        return result or question
    except BadRequestError:
        return question


@traceable(name="generate_hypothetical_document")
def generate_hypothetical_document(question: str) -> str:
    """Generate a hypothetical passage to use as a retrieval query."""
    try:
        result = hyde_chain.invoke({"question": question}).strip()
        return result or question
    except BadRequestError:
        return question