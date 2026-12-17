"""Remove duplicate content and boundary overlaps from retrieved chunks."""

import re
from difflib import SequenceMatcher

from langchain_core.documents import Document
from langsmith import traceable

from rag_app.core.config import MAX_OVERLAP_CHARS, MIN_OVERLAP_CHARS


def _normalize_ws(text: str) -> str:
    """Collapse whitespace and trim the input text."""
    return re.sub(r"\s+", " ", text).strip()


def _source_key(doc: Document) -> str:
    """Return the metadata value used to limit overlap checks to one source."""
    meta = doc.metadata or {}
    return str(
        meta.get("video_id")
        or meta.get("source")
        or meta.get("title")
        or "unknown"
    )


def _find_suffix_prefix_overlap(
    left: str,
    right: str,
    min_overlap: int = MIN_OVERLAP_CHARS,
    max_overlap: int = MAX_OVERLAP_CHARS,
) -> int:
    """Return the longest exact suffix of ``left`` matching a prefix of ``right``."""
    limit = min(len(left), len(right), max_overlap)
    for size in range(limit, min_overlap - 1, -1):
        if left[-size:] == right[:size]:
            return size
    return 0


def _is_contained(smaller: str, larger: str, threshold: float = 0.85) -> bool:
    """Return True if `smaller` is already covered by a higher-priority chunk."""
    s_norm = _normalize_ws(smaller).lower()
    l_norm = _normalize_ws(larger).lower()
    if not s_norm:
        return True
    if s_norm in l_norm:
        return True
    if len(s_norm) >= len(l_norm) * 0.7:
        return SequenceMatcher(None, s_norm, l_norm).ratio() >= threshold
    return False


@traceable(name="remove_chunk_overlaps")
def remove_chunk_overlaps(
    docs: list[Document],
    min_overlap: int = MIN_OVERLAP_CHARS,
    max_overlap: int = MAX_OVERLAP_CHARS,
) -> list[Document]:
    """
    Two-step post-retrieval overlap filter:
    1. Drop lower-priority chunks already contained in higher-priority chunks.
    2. Trim boundary prefix/suffix overlaps from lower-priority chunks while
       preserving FlashRank priority order.
    """
    if len(docs) <= 1:
        return docs

    kept: list[Document] = []

    for doc in docs:
        text = (doc.page_content or "").strip()
        if not text:
            continue

        src = _source_key(doc)

        for existing in kept:
            if _source_key(existing) != src:
                continue

            ex_text = existing.page_content

            if _is_contained(text, ex_text):
                text = ""
                break

            prefix_overlap = _find_suffix_prefix_overlap(
                ex_text, text, min_overlap=min_overlap, max_overlap=max_overlap
            )
            if prefix_overlap > 0:
                text = text[prefix_overlap:].lstrip()

            if text:
                suffix_overlap = _find_suffix_prefix_overlap(
                    text, ex_text, min_overlap=min_overlap, max_overlap=max_overlap
                )
                if suffix_overlap > 0:
                    text = text[:-suffix_overlap].rstrip()

            if len(text) < min_overlap:
                text = ""
                break

        if text:
            kept.append(Document(page_content=text, metadata=dict(doc.metadata)))

    return kept