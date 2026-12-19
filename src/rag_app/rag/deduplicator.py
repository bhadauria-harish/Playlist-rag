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
    """Return the metadata value used to limit overlap checks to one video."""
    meta = doc.metadata or {}
    if meta.get("video_number") is not None:
        return f"video:{meta['video_number']}"
    return str(
        meta.get("source_file")
        or meta.get("video_id")
        or meta.get("video_title")
        or "unknown"
    )


def _split_header(doc: Document) -> tuple[str, str]:
    """Strip the exact 'Lecture: <video_title>\\n' prefix using chunk metadata."""
    text = (doc.page_content or "").strip()
    video_title = (doc.metadata or {}).get("video_title", "")
    if video_title:
        prefix = f"Lecture: {video_title}\n"
        if text.startswith(prefix):
            return prefix, text[len(prefix):].lstrip()
    return "", text


def _stitch_bodies(
    left_body: str,
    right_body: str,
    min_overlap: int = MIN_OVERLAP_CHARS,
    max_overlap: int = MAX_OVERLAP_CHARS,
) -> str:
    """Merge chronologically adjacent chunk bodies, removing shared overlap once."""
    overlap = _find_suffix_prefix_overlap(
        left_body,
        right_body,
        min_overlap=min_overlap,
        max_overlap=max_overlap,
    )
    if overlap > 0:
        return f"{left_body}{right_body[overlap:]}"
    return f"{left_body} {right_body}"


@traceable(name="remove_chunk_overlaps")
def remove_chunk_overlaps(
    docs: list[Document],
    min_overlap: int = MIN_OVERLAP_CHARS,
    max_overlap: int = MAX_OVERLAP_CHARS,
) -> list[Document]:
    """
    Metadata-gated Option B deduplication & stitching:
    1. Skip exact duplicates (same video_number & covered chunk_index).
    2. Stitch chronologically adjacent chunks (chunk_index ± 1) from the same video,
       trimming the shared overlap window once while preserving higher FlashRank rank.
    """
    if len(docs) <= 1:
        return docs

    kept: list[dict] = []

    for doc in docs:
        header, body = _split_header(doc)
        if not body:
            continue

        meta = dict(doc.metadata or {})
        src = _source_key(doc)
        idx = meta.get("chunk_index")
        has_idx = isinstance(idx, int)

        if has_idx:
            # 1. Exact duplicate already covered by a kept span
            if any(
                item["src"] == src
                and item["start_idx"] is not None
                and item["start_idx"] <= idx <= item["end_idx"]
                for item in kept
            ):
                continue

            left_pos = next(
                (
                    i
                    for i, item in enumerate(kept)
                    if item["src"] == src and item["end_idx"] == idx - 1
                ),
                None,
            )
            right_pos = next(
                (
                    i
                    for i, item in enumerate(kept)
                    if item["src"] == src and item["start_idx"] == idx + 1
                ),
                None,
            )

            # 2a. Bridges two existing spans (e.g., kept has [1.1, 1.3], now 1.2 arrives)
            if left_pos is not None and right_pos is not None:
                merged_body = _stitch_bodies(
                    kept[left_pos]["body"], body, min_overlap, max_overlap
                )
                merged_body = _stitch_bodies(
                    merged_body, kept[right_pos]["body"], min_overlap, max_overlap
                )
                keep_pos = min(left_pos, right_pos)
                drop_pos = max(left_pos, right_pos)
                kept[keep_pos]["body"] = merged_body
                kept[keep_pos]["start_idx"] = kept[left_pos]["start_idx"]
                kept[keep_pos]["end_idx"] = kept[right_pos]["end_idx"]
                kept.pop(drop_pos)
                continue

            # 2b. Immediately follows an existing span
            if left_pos is not None:
                kept[left_pos]["body"] = _stitch_bodies(
                    kept[left_pos]["body"], body, min_overlap, max_overlap
                )
                kept[left_pos]["end_idx"] = idx
                continue

            # 2c. Immediately precedes an existing span
            if right_pos is not None:
                kept[right_pos]["body"] = _stitch_bodies(
                    body, kept[right_pos]["body"], min_overlap, max_overlap
                )
                kept[right_pos]["start_idx"] = idx
                continue
        else:
            if any(
                item["src"] == src and _is_contained(body, item["body"])
                for item in kept
            ):
                continue

        kept.append(
            {
                "src": src,
                "header": header,
                "body": body,
                "start_idx": idx if has_idx else None,
                "end_idx": idx if has_idx else None,
                "meta": meta,
            }
        )

    result: list[Document] = []
    for item in kept:
        meta = item["meta"]
        if item["start_idx"] is not None and item["start_idx"] != item["end_idx"]:
            meta["merged_chunk_range"] = f"{item['start_idx']}-{item['end_idx']}"
        result.append(
            Document(
                page_content=f"{item['header']}{item['body']}",
                metadata=meta,
            )
        )

    return result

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