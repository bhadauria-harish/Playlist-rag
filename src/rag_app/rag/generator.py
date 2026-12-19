"""Generate grounded answers and format their supporting source references."""

import re

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from groq import BadRequestError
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


REFUSAL_RE = re.compile(
    r"(i['’]m sorry|sorry|can['’]t\s+(?:help|assist|comply|fulfill|provide)|"
    r"cannot\s+(?:help|assist|comply|fulfill|provide)|"
    r"unable to\s+(?:help|assist|comply|fulfill|provide)|"
    r"content_policy|safety\s+policy)",
    re.IGNORECASE,
)

SOURCES_FOOTER_RE = re.compile(
    r"\n+\s*(?:#{1,4}\s*|\*{1,2})?(?:Sources|References)"
    r"(?:\*{0,2}\s*:\*{0,2}[^\n]*|\*{0,2}\s*$)(?:\n[\s\S]*)?$",
    re.IGNORECASE,
)


def _expand_citation_group(match: re.Match[str]) -> str:
    """Convert '[10, 14]' or '[Video 10, Video 14]' into '[10][14]'."""
    return "".join(f"[{num}]" for num in re.findall(r"\d+", match.group(1)))


def normalize_citations(text: str) -> str:
    """Normalize bracket styles, split grouped citations, and strip duplicate footers."""
    text = text.replace("【", "[").replace("】", "]")
    text = re.sub(
        r"\[((?:Video[\s\u00a0\u202f]+)?\d+)\s*†[^\]]*\]",
        r"[\1]",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\[\s*(?:Video[\s\u00a0\u202f]+)?(\d+(?:\s*,\s*(?:Video[\s\u00a0\u202f]+)?\d+)*)\s*\]",
        _expand_citation_group,
        text,
        flags=re.IGNORECASE,
    )
    return SOURCES_FOOTER_RE.sub("", text).strip()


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

    try:
        raw_answer = generation_chain.invoke({
            "question": question,
            "context": augment_context(documents),
        }).strip()
    except BadRequestError as err:
        if REFUSAL_RE.search(str(err)):
            return UNSAFE_RESPONSE
        raise

    answer = normalize_citations(raw_answer)

    if re.sub(r"\s*\[\d+\]", "", answer).strip() == OUT_OF_SCOPE_RESPONSE:
        return OUT_OF_SCOPE_RESPONSE

    sources_block = format_sources(documents, answer)
    return f"{answer}\n\nSources:\n{sources_block}" if sources_block else answer