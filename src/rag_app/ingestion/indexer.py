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


def get_file_hash(file_path):
    """Return SHA-256 hash of a transcript file."""
    hasher = hashlib.sha256()

    with open(file_path, "rb") as file:
        for block in iter(lambda: file.read(8192), b""):
            hasher.update(block)

    return hasher.hexdigest()


def extract_video_number(filename, fallback_number):
    """Extract playlist number from filenames like 001_Title.txt."""
    match = re.match(r"^(\d+)[_-]", filename)

    if match:
        return int(match.group(1))

    return fallback_number


def extract_video_metadata(file_path, fallback_number):
    """Extract video title, number, ID, and session key."""
    video_number = extract_video_number(file_path.name, fallback_number)

    with open(file_path, "r", encoding="utf-8-sig") as file:
        content = file.read()

    title_match = re.search(r"^Title:\s*(.+)$", content, re.MULTILINE)
    video_title = title_match.group(1).strip() if title_match else file_path.stem

    video_id_match = re.search(
        r"(?:youtube\.com/watch\?v=|youtu\.be/)([A-Za-z0-9_-]{11})",
        content,
    )
    video_id = video_id_match.group(1) if video_id_match else ""

    content = re.sub(
        r"^(?:Title:.*|URL:.*|Transcript Language:.*|"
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

    stored_hashes = {}
    for metadata in existing_metadata:
        if not metadata:
            continue
        source_file = metadata.get("source_file")
        file_hash = metadata.get("file_hash")
        if source_file and file_hash:
            stored_hashes[source_file] = file_hash

    added_count = 0
    skipped_count = 0
    failed_files = []

    for fallback_number, file_path in enumerate(transcript_files, start=1):
        print(f"\nProcessing: {file_path.name}")

        try:
            current_hash = get_file_hash(file_path)
            source_file = file_path.name

            if stored_hashes.get(source_file) == current_hash:
                print("Unchanged transcript. Skipping.")
                skipped_count += 1
                continue

            if source_file in stored_hashes:
                vectorstore.delete(where={"source_file": source_file})
                print("Removed outdated chunks.")

            text, metadata = extract_video_metadata(file_path, fallback_number)

            if not text:
                print("Transcript contains no usable text.")
                failed_files.append(file_path.name)
                continue

            metadata["file_hash"] = current_hash

            document = Document(page_content=text, metadata=metadata)
            chunks = text_splitter.split_documents([document])

            if not chunks:
                print("No chunks created.")
                failed_files.append(file_path.name)
                continue

            for chunk_index, chunk in enumerate(chunks):
                chunk.metadata["chunk_index"] = chunk_index

            vectorstore.add_documents(chunks)

            stored_hashes[source_file] = current_hash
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
    print(f"Failed files: {len(failed_files)}")

    if failed_files:
        print("\nFiles requiring attention:")
        for filename in failed_files:
            print(f"- {filename}")


if __name__ == "__main__":
    main()