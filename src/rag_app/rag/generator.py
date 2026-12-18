"""Generate grounded answers and format their supporting source references."""

import re

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langsmith import traceable

from rag_app.core.config import ENV_FILE, MODEL
from rag_app.rag.prompts import generation_prompt

load_dotenv(ENV_FILE, override=True)
llm = ChatGroq(model=MODEL, temperature=0)

generation_chain = generation_prompt | llm | StrOutputParser()


def extract_sources(documents: list[Document]) -> list[dict[str, object]]:
    """Extract unique video identifiers and titles in first-seen order."""
    sources: list[dict[str, object]] = []
    seen: set[tuple[object, object]] = set()

    for doc in documents:
        video_number = doc.metadata.get("video_number", "N/A")
        video_title = doc.metadata.get("video_title", "Unknown source")
        key = (video_number, video_title)
        if key not in seen:
            seen.add(key)
            sources.append({
                "video_number": video_number,
                "video_title": video_title,
            })

    return sources


@traceable(name="augment_context")
def augment_context(documents: list[Document]) -> str:
    """Format retrieved documents as the generator's video-labeled context."""
    return "\n\n".join(
        f"[Video {doc.metadata.get('video_number', 'N/A')}]\n{doc.page_content}"
        for doc in documents
    )


def format_sources(documents: list[Document], answer: str) -> str:
    """Format only source entries whose video numbers are cited in the answer."""
    cited = {
        num.strip()
        for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
        for num in group.split(",")
    }

    sources = extract_sources(documents)
    matched = [s for s in sources if str(s["video_number"]) in cited]
    if not matched:
        return ""

    lines = [
        f"[{s['video_number']}] {s['video_title']}"
        for s in matched
    ]
    return "\n".join(lines)


def normalize_citations(text: str) -> str:
    text = text.replace("【", "[").replace("】", "]")
    text = re.sub(
        r"\[((?:Video[\s\u00a0\u202f]+)?\d+)\s*†[^\]]*\]",
        r"[\1]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\[\s*(?:Video[\s\u00a0\u202f]+)?(\d+(?:\s*,\s*(?:Video[\s\u00a0\u202f]+)?\d+)*)\s*\]",
        lambda m: "[" + re.sub(r"Video[\s\u00a0\u202f]+", "", m.group(1), flags=re.IGNORECASE) + "]",
        text,
        flags=re.IGNORECASE,
    )
    return text


OUT_OF_SCOPE_RESPONSE = "The provided transcripts do not contain information about this topic."
UNSAFE_RESPONSE = "I can't help with that request."


@traceable(name="generate_answer")
def generate_answer(
    question: str,
    documents: list[Document],
    strategy: str | None = None,
) -> str:
    """Generate an answer grounded in documents, adding matching source details."""
    if strategy == "unsafe":
        return UNSAFE_RESPONSE
    if not documents:
        return OUT_OF_SCOPE_RESPONSE

    answer = normalize_citations(
        generation_chain.invoke({
            "question": question,
            "context": augment_context(documents),
        }).strip()
    )

    sources_block = format_sources(documents, answer)
    return f"{answer}\n\nSources:\n{sources_block}" if sources_block else answer