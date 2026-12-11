from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

# Root directory: Playlist-rag/
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# src/
SRC_DIR = PROJECT_ROOT / "src"

# src/rag_app/
PACKAGE_DIR = PROJECT_ROOT / "src" / "rag_app"

# Root support folders
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
TESTS_DIR = PROJECT_ROOT / "tests"

# ==========================================
# YOUTUBE / TRANSCRIPT SETTINGS
# ==========================================

PLAYLIST_URL = "https://youtube.com/playlist?list=PLEneLIDJFpcA"

WHISPER_MODEL = "base"

START_FROM_VIDEO = 1

# ==========================================
# ARTIFACTS, TRANSCRIPT & CACHE PATHS
# ==========================================

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

TRANSCRIPTS_DIR = ARTIFACTS_DIR / "transcripts"

CHROMA_DB_DIR = ARTIFACTS_DIR / "chroma_db"

RERANK_CACHE_DIR = ARTIFACTS_DIR / "rerank_cache"

LOGS_DIR = ARTIFACTS_DIR / "logs"

# ==========================================
# EMBEDDING SETTINGS
# ==========================================

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

CHUNK_SIZE = 500

CHUNK_OVERLAP = 100

COLLECTION_NAME = "playlist_transcripts"

# ==========================================
# EVALUATION PATHS & FILES
# ==========================================

EVALS_DIR = PROJECT_ROOT / "evals"

GOLDENS_DIR = EVALS_DIR / "goldens"

REPORTS_DIR = EVALS_DIR / "reports"

RETRIEVER_GOLDENS_FILE = GOLDENS_DIR / "retriever_goldens_campusX.json"

# ==========================================
# ENVIRONMENT
# ==========================================

ENV_FILE = PROJECT_ROOT / ".env"

# ==========================================
# RAG APPLICATION SETTINGS
# ==========================================

MODEL = "openai/gpt-oss-120b"
JUDGE_MODEL = "openai/gpt-oss-120b"
RERANKER_MODEL = "BAAI/bge-reranker-base"
CANDIDATE_K = 20
FINAL_K = 5
COMPRESSION: bool = False
