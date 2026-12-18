"""Select a retrieval strategy and generate strategy-specific search queries."""

import re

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


REFUSAL_RE = re.compile(
    r"(i['’]m sorry|sorry|can['’]t\s+(?:help|assist|comply|fulfill|provide)|"
    r"cannot\s+(?:help|assist|comply|fulfill|provide)|"
    r"unable to\s+(?:help|assist|comply|fulfill|provide)|"
    r"content_policy|safety\s+policy)",
    re.IGNORECASE,
)


@traceable(name="select_retrieval_strategy")
def select_strategy(question: str) -> str:
    """Choose a retrieval strategy, routing safety refusals to unsafe."""
    try:
        result = strategy_chain.invoke({"question": question})
        return result.strategy
    except BadRequestError as err:
        err_text = str(err)
        if "tool_use_failed" in err_text or "json_validate_failed" in err_text:
            return "unsafe" if REFUSAL_RE.search(err_text) else "direct"
        raise


def parse_queries(text: str) -> list[str]:
    """Parse non-empty, optionally numbered or bulleted query lines."""
    queries: list[str] = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if line:
            queries.append(line)
    return queries


@traceable(name="generate_rag_fusion_queries")
def generate_fusion_queries(question: str) -> list[str]:
    """Generate up to four alternate queries for reciprocal-rank fusion."""
    result = (fusion_prompt | llm | StrOutputParser()).invoke({"question": question})
    return parse_queries(result)[:4]


@traceable(name="generate_decomposition_queries")
def generate_subquestions(question: str) -> list[str]:
    """Generate up to three retrieval subquestions."""
    result = (decomposition_prompt | llm | StrOutputParser()).invoke({"question": question})
    return parse_queries(result)[:3]


@traceable(name="generate_step_back_query")
def generate_step_back_query(question: str) -> str:
    """Generate a broader query about the principle behind the question."""
    return (step_back_prompt | llm | StrOutputParser()).invoke({"question": question}).strip()


@traceable(name="generate_hypothetical_document")
def generate_hypothetical_document(question: str) -> str:
    """Generate a hypothetical passage to use as a retrieval query."""
    return (hyde_prompt | llm | StrOutputParser()).invoke({"question": question}).strip()