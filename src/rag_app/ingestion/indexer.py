import hashlib
import os
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_app.core.config import (
    CHROMA_DB_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    TRANSCRIPTS_DIR,
)

INDEX_SCHEMA_VERSION = "cp4_ctx_headers_v1"


def get_file_hash(file_path) -> str:
    """Return SHA-256 hash of transcript content plus active indexing config."""
    hasher = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            hasher.update(block)

    config_sig = f"|v={INDEX_SCHEMA_VERSION}|cs={CHUNK_SIZE}|co={CHUNK_OVERLAP}"
    hasher.update(config_sig.encode("utf-8"))
    return hasher.hexdigest()


def extract_video_number(filename: str, fallback_number: int) -> int:
    """Extract playlist number from filenames like 001_Title.txt."""
    match = re.match(r"^(\d+)[_-]", filename)
    return int(match.group(1)) if match else fallback_number


def clean_local_title(raw_title: str) -> str:
    """Normalize a local transcript title and strip trailing channel suffixes."""
    cleaned = re.sub(r"\s*\|\s*CampusX\s*$", "", raw_title, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" \"'")
    return cleaned or raw_title.strip()


def extract_video_metadata(file_path, fallback_number: int) -> tuple[str, dict]:
    """Extract video number, title, ID, and session key from a transcript file."""
    with open(file_path, "r", encoding="utf-8-sig") as file:
        content = file.read()

    video_no_match = re.search(r"^Video_no:\s*(\d+)\s*$", content, re.MULTILINE)
    video_number = (
        int(video_no_match.group(1))
        if video_no_match
        else extract_video_number(file_path.name, fallback_number)
    )

    title_match = re.search(r"^Title:\s*(.+)$", content, re.MULTILINE)
    video_title = title_match.group(1).strip() if title_match else file_path.stem

    video_id_match = re.search(
        r"(?:youtube\.com/watch\?v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        content,
    )
    video_id = video_id_match.group(1) if video_id_match else ""

    content = re.sub(
        r"^(?:Video_no:.*|Title:.*|URL:.*|Transcript Language:.*|"
        r"Transcript method:.*|=+)\s*$",
        "",
        content,
        flags=re.MULTILINE,
    ).strip()

    metadata = {
        "video_number": video_number,
        "video_title": video_title,
        "video_id": video_id,
        "source_file": file_path.name,
        "session_key": f"video_{video_number:03d}",
    }

    return content, metadata


def main() -> None:
    embedding = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    if not TRANSCRIPTS_DIR.exists():
        raise FileNotFoundError(f"Transcript folder not found: {TRANSCRIPTS_DIR}")

    transcript_files = sorted(TRANSCRIPTS_DIR.glob("*.txt"))

    if not transcript_files:
        raise FileNotFoundError(
            f"No .txt transcript files found in: {TRANSCRIPTS_DIR}"
        )

    print(f"Found {len(transcript_files)} transcript files.")

    os.makedirs(CHROMA_DB_DIR, exist_ok=True)

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DB_DIR),
        embedding_function=embedding,
    )

    existing_data = vectorstore.get(include=["metadatas"])
    existing_metadata = existing_data.get("metadatas") or []

    stored_hashes: dict[str, str] = {}
    existing_sources: set[str] = set()
    for metadata in existing_metadata:
        if not metadata:
            continue
        source_file = metadata.get("source_file")
        if source_file:
            existing_sources.add(source_file)
            file_hash = metadata.get("file_hash")
            if file_hash:
                stored_hashes[source_file] = file_hash

    current_files = {file_path.name for file_path in transcript_files}
    stale_files = sorted(existing_sources - current_files)
    for stale_file in stale_files:
        vectorstore.delete(where={"source_file": stale_file})
        print(f"Removed orphaned chunks for deleted/renamed file: {stale_file}")

    added_count = 0
    skipped_count = 0
    failed_files: list[str] = []

    for fallback_number, file_path in enumerate(transcript_files, start=1):
        print(f"\nProcessing: {file_path.name}")

        try:
            current_hash = get_file_hash(file_path)
            source_file = file_path.name

            if stored_hashes.get(source_file) == current_hash:
                print("Unchanged transcript. Skipping.")
                skipped_count += 1
                continue

            if source_file in existing_sources:
                vectorstore.delete(where={"source_file": source_file})
                print("Removed outdated chunks.")

            text, metadata = extract_video_metadata(file_path, fallback_number)

            if not text:
                print("Transcript contains no usable text.")
                failed_files.append(file_path.name)
                continue

            metadata["file_hash"] = current_hash
            header = f"Lecture: {metadata['video_title']}\n"

            document = Document(page_content=text, metadata=metadata)
            chunks = text_splitter.split_documents([document])

            if not chunks:
                print("No chunks created.")
                failed_files.append(file_path.name)
                continue

            for chunk_index, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = chunk_index
                chunk.page_content = f"{header}{chunk.page_content}"

            vectorstore.add_documents(chunks)

            stored_hashes[source_file] = current_hash
            existing_sources.add(source_file)
            added_count += 1

            print(f"Video number: {metadata['video_number']}")
            print(f"Title: {metadata['video_title']}")
            print(f"Session key: {metadata['session_key']}")
            print(f"Chunks added: {len(chunks)}")

        except Exception as error:
            print(f"Failed: {file_path.name} | {error}")
            failed_files.append(file_path.name)

    print("\n" + "=" * 50)
    print("VECTOR DATABASE UPDATE COMPLETE")
    print(f"Transcript folder: {TRANSCRIPTS_DIR}")
    print(f"Vector database: {CHROMA_DB_DIR}")
    print(f"Files added/updated: {added_count}")
    print(f"Files skipped: {skipped_count}")
    print(f"Stale files purged: {len(stale_files)}")
    print(f"Failed files: {len(failed_files)}")

    if failed_files:
        print("\nFiles requiring attention:")
        for filename in failed_files:
            print(f"- {filename}")


if __name__ == "__main__":
    main()