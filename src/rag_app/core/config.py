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

CHUNK_SIZE = 750

CHUNK_OVERLAP = 100

COLLECTION_NAME = "playlist_transcripts"

# ==========================================
# EVALUATION PATHS & FILES
# ==========================================

EVALS_DIR = PROJECT_ROOT / "evals"

GOLDENS_DIR = EVALS_DIR / "goldens"

REPORTS_DIR = EVALS_DIR / "reports"

RETRIEVER_GOLDENS_FILE = GOLDENS_DIR / "golden_dataset.json"

# ==========================================
# ENVIRONMENT
# ==========================================

ENV_FILE = PROJECT_ROOT / ".env"

# ==========================================
# RAG APPLICATION SETTINGS
# ==========================================

MODEL = "openai/gpt-oss-120b"
ROUTER_MODEL = "openai/gpt-oss-20b"
JUDGE_MODEL = "openai/gpt-oss-120b"
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"

CANDIDATE_K: int = 20
MAX_RERANK_CANDIDATES: int = 28
MAX_CANDIDATES_PER_VIDEO: int = 5
FINAL_K: int = 5
MAX_TOP_K: int = 5
RERANK_SCORE_THRESHOLD: float = 0.60
GRAY_ZONE_THRESHOLD: float = 0.35
MIN_CHUNK_SCORE: float = 0.15
RELATIVE_SCORE_RATIO: float = 0.50
MIN_RELEVANCE_SCORE: float = 0.05

MIN_OVERLAP_CHARS: int = 10
MAX_OVERLAP_CHARS: int = 160

# ==========================================
# PIPELINE FEATURE TOGGLES (ABLATION CONTROLS)
# ==========================================

ROUTING: bool = True
HYBRID_SEARCH: bool = True
RERANKING: bool = True
DEDUPLICATION: bool = True
COMPRESSION: bool = False
DEFAULT_STRATEGY: str = "direct"

TEST_GOLDENS: int | None = None