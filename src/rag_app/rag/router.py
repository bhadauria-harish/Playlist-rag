import re

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langsmith import traceable

from rag_app.core.config import ENV_FILE, MODEL
from rag_app.rag.prompts import (
    decomposition_prompt,
    fusion_prompt,
    hyde_prompt,
    selector_prompt,
    step_back_prompt,
)
from rag_app.schemas.rag import StrategyChoice

load_dotenv(ENV_FILE, override=True)
llm = ChatGroq(model=MODEL, temperature=0)

strategy_chain = selector_prompt | llm.with_structured_output(StrategyChoice)


@traceable(name="select_retrieval_strategy")
def select_strategy(question: str) -> str:
    return strategy_chain.invoke({"question": question}).strategy


def parse_queries(text: str) -> list[str]:
    queries = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
        if line:
            queries.append(line)
    return queries


@traceable(name="generate_rag_fusion_queries")
def generate_fusion_queries(question: str) -> list[str]:
    result = (fusion_prompt | llm | StrOutputParser()).invoke({"question": question})
    return parse_queries(result)[:4]


@traceable(name="generate_decomposition_queries")
def generate_subquestions(question: str) -> list[str]:
    result = (decomposition_prompt | llm | StrOutputParser()).invoke({"question": question})
    return parse_queries(result)[:3]


@traceable(name="generate_step_back_query")
def generate_step_back_query(question: str) -> str:
    return (step_back_prompt | llm | StrOutputParser()).invoke({"question": question}).strip()


@traceable(name="generate_hypothetical_document")
def generate_hypothetical_document(question: str) -> str:
    return (hyde_prompt | llm | StrOutputParser()).invoke({"question": question}).strip()