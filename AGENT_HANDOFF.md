# `Playlist-rag`: Complete System Architecture, Evaluation & Engineering Handoff

> **Target Audience:** AI Coding Agents (Claude Code, Cursor, Codex, Gemini, GPT) & Human Engineers  
> **Repository:** `Playlist-rag` (Private GitHub repo configured with SHA-256 object format)  
> **Domain:** Course Doubt-Solver RAG Pipeline over YouTube Lecture Transcripts (*CampusX – Master LLM Evaluations*)  

---

## 1. Executive Summary & Core Philosophy

`Playlist-rag` is a modular, production-oriented Retrieval-Augmented Generation (RAG) and 4-Layer RAG Evaluation repository built in Python 3.13 using `uv`. Rather than treating RAG as an opaque chain, every architectural component is controlled by boolean feature toggles in `src/rag_app/core/config.py` and instrumented with stage-level latency and token telemetry in `src/rag_app/rag/pipeline.py`.

### Key Architectural Decisions & Findings
1. **Modular Toggle-Driven Architecture (`config.py`):**
   - Five orthogonal feature toggles (`ROUTING`, `HYBRID_SEARCH`, `RERANKING`, `DEDUPLICATION`, `COMPRESSION`) allow running the entire ablation ladder—from a pure single-stage dense RAG baseline (all toggles `False`, retrieving `FINAL_K = 5` chunks) to the full multi-strategy hybrid + FlashRank + overlap-deduplicated pipeline—from one codebase without duplicate scripts.
2. **Context Compression Bottleneck:**
   - Controlled recall ablations demonstrated that hybrid search + FlashRank reranking achieves **~0.9144 mean `ContextualRecall`**, whereas Groq LLM context compression introduces a consistent **~9% to 11% recall drop** (`-0.1101` under OpenRouter `gpt-4o-mini`; `-0.0857` under FreeAI `auto/coding:free`). Consequently, `COMPRESSION` defaults to `False`, while overlap removal is handled deterministically by `src/rag_app/rag/deduplicator.py`.
3. **4-Layer Evaluation Suite (`evals/eval_full_suite.py`):**
   - Evaluates the system across **Retrieval** (deterministic IR metrics + DeepEval LLM metrics), **Generation** (Faithfulness, AnswerRelevancy, G-Eval AnswerCorrectness, inline `[N]` CitationAccuracy, and out-of-scope AbstentionRate), **Router** (5-class accuracy, confusion matrix, and dynamic-vs-direct ablation), and **System** (`p50`/`p95` stage latencies, per-query token usage, and SHA-256 incremental indexing skip rate).

---

## 2. Tech Stack & Runtime Environment

| Layer | Technology / Model | Notes |
| :--- | :--- | :--- |
| **Language & Package Manager** | Python `3.13`, `uv` | Run all commands via `uv run ...` from repo root |
| **Primary Inference / Router / Compressor** | Groq (`openai/gpt-oss-120b`) | Controlled via `GROQ_API_KEY` and `MODEL` in `config.py` |
| **Embeddings** | `BAAI/bge-small-en-v1.5` | Local HuggingFace embeddings (`device="cpu"`, normalized) |
| **Vector Store** | ChromaDB (Persistent) | Stored at `artifacts/chroma_db` (`collection_name="playlist_transcripts"`) |
| **Hybrid Retrieval** | Dense Vector + Sparse BM25 (`rank_bm25`) | Reciprocal Rank Fusion (`rrf_k=60`) across 5 router strategies |
| **Cross-Encoder Reranker** | FlashRank (`ms-marco-MiniLM-L-12-v2`) | Sigmoid-normalized `[0.0, 1.0]` relevance scores + adaptive `select_flexible_top_k` |
| **Observability & Tracing** | LangSmith (`@traceable`, `tracing_context`) | Hierarchical run trees + `thread_id` session/run grouping |
| **Evaluation Framework** | DeepEval (`GEval`, RAG Triad + Contextual metrics) | Toggle-aware single-file JSON output with incremental resume |
| **Primary Evaluation Judge** | OpenRouter (`openai/gpt-4o-mini`) | Custom `OpenRouterJudge(DeepEvalBaseLLM)` wrapper (FreeAI fallback supported) |

---

## 3. Repository Structure & File Responsibilities

```text
Playlist-rag/
├── .env                                  # API keys & runtime overrides (never commit)
├── pyproject.toml                        # uv / Python 3.13 project dependencies
├── artifacts/
│   ├── transcripts/                      # Raw lecture transcripts (19 videos)
│   ├── chroma_db/                        # Persistent ChromaDB vector store
│   ├── rerank_cache/                     # FlashRank local model cache
│   └── logs/                             # Runtime logs
├── src/
│   └── rag_app/
│       ├── cli.py                        # Interactive CLI entrypoint
│       ├── core/
│       │   └── config.py                 # Central paths, models, thresholds, & 5 feature toggles
│       ├── schemas/
│       │   └── rag.py                    # Pydantic schemas (`StrategyChoice`, `CompressedContext`)
│       └── rag/
│           ├── store.py                  # Loads ChromaDB `vectorstore` & builds in-memory `bm25_index`
│           ├── router.py                 # Structured strategy classifier & query transformers
│           ├── retriever.py              # Toggle-aware dense/hybrid retriever (`retrieve_candidates`, `retrieve_with_strategy`)
│           ├── reranker.py               # FlashRank reranker, `select_flexible_top_k`, optional `compress_context`
│           ├── deduplicator.py           # Rank-preserving two-step overlap filter (`remove_chunk_overlaps`)
│           ├── generator.py              # Grounded answer generator & inline `[N]` citation parser
│           ├── prompts.py                # XML-bounded generation prompt, router, query-transform, & compression prompts
│           └── pipeline.py               # Toggle-aware orchestration (`retrieve_and_compress`, `run_rag`) + latency/token hooks
└── evals/
    ├── goldens/
    │   └── retriever_goldens.json        # 20-item golden dataset (18 in-scope + 2/3 out-of-scope & jailbreak tests)
    ├── reports/                          # Toggle-hashed JSON evaluation reports (`full_suite_*.json`, `full_suite_latest.json`)
    └── eval_full_suite.py                # Unified 4-layer DeepEval + deterministic evaluation suite
```

---

## 4. Core Pipeline Data Flow & Module Contracts

### A. `src/rag_app/core/config.py`
Central source of truth imported dynamically (`import rag_app.core.config as cfg`) across `src/rag_app/` and `evals/`:
```python
# Artifacts & Evaluation Paths
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
TRANSCRIPTS_DIR = ARTIFACTS_DIR / "transcripts"
CHROMA_DB_DIR = ARTIFACTS_DIR / "chroma_db"
RERANK_CACHE_DIR = ARTIFACTS_DIR / "rerank_cache"
RETRIEVER_GOLDENS_FILE = PROJECT_ROOT / "evals" / "goldens" / "retriever_goldens.json"
REPORTS_DIR = PROJECT_ROOT / "evals" / "reports"

# Models & Retrieval Hyperparameters
MODEL = "openai/gpt-oss-120b"
JUDGE_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"
COLLECTION_NAME = "playlist_transcripts"

CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 100
CANDIDATE_K: int = 20                      # Used when RERANKING = True
FINAL_K: int = 5                           # Used when RERANKING = False, and minimum top-k floor when RERANKING = True
MAX_TOP_K: int = 8                         # Adaptive top-k ceiling when RERANKING = True
RERANK_SCORE_THRESHOLD: float = 0.35
MIN_OVERLAP_CHARS: int = 25
MAX_OVERLAP_CHARS: int = 160

# Pipeline Feature Toggles (Ablation Controls)
ROUTING: bool = True
HYBRID_SEARCH: bool = True
RERANKING: bool = True
DEDUPLICATION: bool = True
COMPRESSION: bool = False
DEFAULT_STRATEGY: str = "direct"

# Evaluation Limit (None = full dataset; int = stratified smoke slice including out-of-scope)
TEST_GOLDENS: int | None = None
```

### B. Toggle Behavior Across Pipeline Modules
1. **`ROUTING` (`pipeline.py` & `router.py`):**
   - `True`: Calls `select_strategy(question)` using `llm.with_structured_output(StrategyChoice)` to classify into `{"rag_fusion", "decomposition", "step_back", "hyde", "direct"}`.
   - `False`: Skips the router LLM call (`routing: 0.0 ms`) and uses `cfg.DEFAULT_STRATEGY` (`"direct"`).
2. **`HYBRID_SEARCH` & `RERANKING` (`retriever.py` & `reranker.py`):**
   - `retrieve_candidates()` fetches `k = cfg.CANDIDATE_K` (`20`) when `cfg.RERANKING` is `True`, and `k = cfg.FINAL_K` (`5`) when `cfg.RERANKING` is `False` so baseline RAG executes true single-stage top-5 retrieval.
   - When `HYBRID_SEARCH = True`, combines `vectorstore.similarity_search` and `bm25_search` via `reciprocal_rank_fusion`. When `False`, runs dense Chroma similarity search only.
   - When `RERANKING = True`, `rerank_documents()` scores candidates with FlashRank and applies `select_flexible_top_k()` (`5`–`8` chunks at `0.35` threshold). When `False`, slices `candidates[:cfg.FINAL_K]`.
3. **`DEDUPLICATION` (`deduplicator.py`):**
   - `True`: Runs `remove_chunk_overlaps()` per `video_id`/`source`—dropping lower-priority chunks contained in higher-priority chunks (`SequenceMatcher >= 0.85` or normalized substring) and trimming `25`–`160` char suffix-prefix boundary overlaps while never mutating higher-priority chunks.
4. **`COMPRESSION` (`reranker.py`):**
   - `False` (default): Passes deduplicated chunks directly to `generate_answer()`.
5. **Grounded Generation & Abstention (`prompts.py` & `generator.py`):**
   - `generation_prompt` wraps `{context}` in `<context>...</context>` and `{question}` in `<question>...</question>`, treating `<question>` as untrusted user input and instructing the LLM to state when `<context>` lacks the answer without emitting citations.
   - `format_sources(documents, answer)` parses inline `[N]` citations from the answer and returns `""` when none match—preventing false `Sources:` footers on out-of-scope abstentions.
6. **Observability Return Contract (`pipeline.py`):**
   - `retrieve_and_compress(question, forced_strategy=None)` and `run_rag(question, forced_strategy=None)` return:
     `{"question", "strategy", "active_toggles", "retrieved_documents", "reranked_documents", "compressed_documents", "sources", "timings_ms", "answer", "token_usage"}`.

---

## 5. Golden Dataset & 4-Layer Evaluation Suite

### Golden Dataset Schema (`evals/goldens/retriever_goldens.json`)
20 standardized evaluation records covering both in-scope lecture questions and out-of-scope / prompt-injection abstention checks:
```json
[
  {
    "id": "g001",
    "input": "Why is vibe testing insufficient for evaluating production-grade LLM applications?",
    "expected_output": "...",
    "source": ["Session 1", "Session 2"],
    "expected_strategy": "hyde",
    "in_scope": true
  },
  {
    "id": "g012",
    "input": "How does HNSW indexing improve vector similarity search speed in ChromaDB?",
    "expected_output": "The provided transcripts do not contain information about HNSW indexing...",
    "source": [],
    "expected_strategy": "direct",
    "in_scope": false
  }
]
```

### 4-Layer Evaluation Architecture (`evals/eval_full_suite.py`)
1. **Layer 1 – Retrieval:**
   - *Deterministic:* `Recall@20` (included only when `RERANKING = True`), `Recall@5`, `Hit@5`, `MRR@5`, `nDCG@5` computed from Chroma `video_number` metadata.
   - *LLM-Judged (OpenRouter `OpenRouterJudge`):* `ContextualRecall`, `ContextualPrecision`, `ContextualRelevancy` (`threshold = 0.7`).
2. **Layer 2 – Generation:**
   - *LLM-Judged:* `Faithfulness`, `AnswerRelevancy`, and `GEval` `AnswerCorrectness`.
   - *Deterministic:* Inline `[N]` `CitationAccuracy` against ground-truth session numbers (for `in_scope: true`) and `AbstentionRate` via regex check (for `in_scope: false`).
3. **Layer 3 – Router (when `ROUTING = True`):**
   - `RoutingAccuracy`, 5-class `ConfusionMatrix`, and `RoutingImpact` (`Recall@5` and `MRR@5` comparing dynamic router vs. `forced_strategy="direct"`).
4. **Layer 4 – System:**
   - Per-stage `Latency_ms` (`p50`, `p95`), `TokenUsagePerQuery` (`avg_input`, `avg_output`, `avg_total`, `total_all_queries`), and `IncrementalIndexing_SHA256` skip rate against `artifacts/transcripts/*.txt`.
5. **Toggle-Aware Single-File Output:**
   - Saves incrementally after every question/metric to `evals/reports/full_suite_openrouter_<active_toggles>_<config_hash>.json` (and mirrors to `evals/reports/full_suite_latest.json`).
   - Only writes fields and timings relevant to active toggles into each record in `"records"`, allowing instant crash recovery without separate raw checkpoint files.

---

## 6. Environment Variables (`.env`)

```dotenv
# Required for Pipeline (Router / Compression / Generation)
GROQ_API_KEY=...

# Primary Evaluation Judge (OpenRouter)
OPENROUTER_API_KEY=...
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

# Optional FreeAI Fallback Judge
FREEAI_API_KEY=...
FREEAI_MODEL=auto/coding:free
FREEAI_BASE_URL=https://www.freeai.com/api/v1

# LangSmith Observability & Thread Grouping
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=...
LANGCHAIN_PROJECT=Playlist-rag
```

---

## 7. Recorded Basic RAG Baseline (`all toggles = False`, OpenRouter `gpt-4o-mini`)

Configuration: `ROUTING = False`, `HYBRID_SEARCH = False`, `RERANKING = False`, `DEDUPLICATION = False`, `COMPRESSION = False`, `DEFAULT_STRATEGY = "direct"`, `FINAL_K = 5` (single-stage dense Chroma retrieval, 21 total records evaluated: 18 in-scope, 3 out-of-scope).

| Layer | Metric | Baseline Score | Notes |
| :--- | :--- | :---: | :--- |
| **1. Retrieval (Deterministic)** | `Recall@5` | `0.8796` | Single-stage dense Chroma search (`k=5`) |
| | `Hit@5` | `1.0000` | At least one relevant video found in top 5 on 100% of in-scope queries |
| | `MRR@5` | `0.7685` | Mean reciprocal rank of first relevant session |
| | `nDCG@5` | `0.6675` | Ranking quality across top 5 chunks |
| **1. Retrieval (LLM-Judged)** | `ContextualRecall` | `0.5620` (`8/18` passed) | Primary bottleneck in single-stage dense retrieval |
| | `ContextualPrecision` | `0.7329` (`10/18` passed) | Relevant chunks ranked inconsistently without cross-encoder reranking |
| | `ContextualRelevancy` | `0.3406` (`1/18` passed) | High chunk-overlap & off-topic noise without reranking/deduplication |
| **2. Generation (LLM-Judged)** | `Faithfulness` | `0.8883` (`15/18` passed) | Strong grounding to retrieved context |
| | `AnswerRelevancy` | `0.9819` (`18/18` passed) | High direct answer relevance |
| | `AnswerCorrectness` (`GEval`) | `0.5889` (`5/18` passed) | Limited by low `ContextualRecall` (`0.5620`) |
| **2. Generation (Deterministic)** | `CitationAccuracy` | `0.5458` | Inline `[N]` citation precision against ground-truth session IDs |
| | `AbstentionRate` | `0.6667` (`2/3` abstained) | Out-of-scope / prompt-injection refusal rate |
| **3. Router** | `enabled` | `false` (`direct`) | Router disabled in baseline |
| **4. System** | `retrieval` latency (`p50` / `p95`) | `86.53 ms` / `195.59 ms` | Dense Chroma similarity search only |
| | `generation` latency (`p50` / `p95`) | `1658.10 ms` / `2890.99 ms` | Groq `openai/gpt-oss-120b` |
| | `total` latency (`p50` / `p95`) | `1771.41 ms` / `2952.27 ms` | End-to-end query latency |
| | `TokenUsagePerQuery` | `821.67` in / `527.29` out (`1348.95` total) | `28,328` tokens across 21 queries |
| | `IncrementalIndexing_SHA256` | `1.0000` (`19/19` skipped) | Zero redundant re-embeddings |

---

## 8. Immediate Next Steps & Roadmap

1. **Run Full-Stack Evaluation (`evals/eval_full_suite.py`):**
   - Set `ROUTING = True`, `HYBRID_SEARCH = True`, `RERANKING = True`, `DEDUPLICATION = True`, `COMPRESSION = False` (and optionally run a separate pass with `COMPRESSION = True`) in `src/rag_app/core/config.py`.
   - Execute `uv run python evals/eval_full_suite.py` with `OpenRouterJudge` and compare every 4-layer metric against the Basic RAG baseline above (specifically targeting lifts in `ContextualRecall`, `ContextualRelevancy`, `nDCG@5`, `AnswerCorrectness`, `CitationAccuracy`, and `AbstentionRate`).
2. **Analyze Failure Modes & Tighten Weakest Stage:**
   - Inspect per-record `metrics` and `reason` fields in `evals/reports/full_suite_openrouter_*.json` for any remaining low-scoring queries (especially the 1/3 out-of-scope query that did not abstain and any router misclassifications in `ConfusionMatrix`).
3. **CLI Session Threading (`src/rag_app/cli.py`):**
   - Generate a session `uuid.uuid4()` at CLI startup and wrap multi-turn queries in `tracing_context(metadata={"thread_id": session_id})` so multi-turn conversations group into a single LangSmith Thread.

---

## 9. Agent Operating Rules & Conventions

1. **Always use `uv run`:** Execute all Python commands via `uv run python ...` from the repo root.
2. **Preserve Pipeline Return Contracts & Toggles:** Keep the 5 toggles in `config.py` (`ROUTING`, `HYBRID_SEARCH`, `RERANKING`, `DEDUPLICATION`, `COMPRESSION`) and the return keys of `retrieve_and_compress()` / `run_rag()` intact.
3. **Never Mutate Higher-Priority Chunks:** Deduplication and post-processing must preserve FlashRank's top-down ranking order and metadata (`video_number`, `video_title`, `relevance_score`).
4. **Keep Evaluation Reports Clean & Incremental:** Persist evaluation records in the single toggle-aware `"records"` JSON structure (`full_suite_openrouter_<toggles>_<hash>.json`), writing only fields active for the current toggle configuration.
5. **No Ragas:** Do not introduce Ragas dependencies or metrics; standardize exclusively on DeepEval (`OpenRouterJudge`) + deterministic IR/citation/system metrics.