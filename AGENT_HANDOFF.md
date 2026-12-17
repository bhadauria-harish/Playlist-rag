# `Playlist-rag`: Complete System Architecture, Evaluation & Engineering Handoff

> **Target Audience:** AI Coding Agents (Claude Code, Cursor, Codex, Gemini, GPT) & Human Engineers  
> **Repository:** `Playlist-rag` (`bhadauria-harish/Playlist-rag`, Git SHA-256 object format)  
> **Runtime:** Python `3.13` managed with `uv`  
> **Domain:** Course Doubt-Solver RAG Pipeline & 4-Layer Evaluation Suite over YouTube Lecture Transcripts (*CampusX – Master LLM Evaluations* playlist, 19 videos)

---

## 1. Executive Summary & Architectural Philosophy

`Playlist-rag` is a modular, toggle-driven Retrieval-Augmented Generation (RAG) and evaluation engineering repository. Rather than hardcoding an opaque chain, the pipeline separates **routing + retrieval + post-processing** (`retrieve_and_compress`) from **grounded answer generation** (`run_rag`) and exposes five boolean feature toggles (`ROUTING`, `HYBRID_SEARCH`, `RERANKING`, `DEDUPLICATION`, `COMPRESSION`) in `src/rag_app/core/config.py`. Flipping all five toggles to `False` runs a single-stage pure dense RAG baseline (`FINAL_K = 5`), while enabling them runs the full multi-strategy hybrid + reranked + deduplicated pipeline.

### Core Empirical Discoveries
1. **LLM Context Compression Hurts Recall Without Helping Precision:**
   - Controlled before-vs-after recall ablations proved that hybrid search + FlashRank reranking achieves high pre-compression recall (`0.9144` under OpenRouter `gpt-4o-mini`; `0.7250` under FreeAI `auto/coding:free`), whereas Groq LLM context compression (`compress_context`) causes a consistent **~9% to 11% recall drop** (`-0.1101` under OpenRouter; `-0.0857` under FreeAI).
   - **Architectural Resolution:** `COMPRESSION` is set to `False` by default, replaced by a deterministic, rank-preserving two-step boundary overlap filter (`src/rag_app/rag/deduplicator.py`) that strips verbatim chunk-splitter overlaps in `~2.6 ms` (`p50`) without mutating higher-priority FlashRank chunks.
2. **Full Stack (`COMPRESSION=False`) vs. Pure Dense Baseline:**
   - Enabling `ROUTING`, `HYBRID_SEARCH`, `RERANKING`, and `DEDUPLICATION` lifts deterministic session `Recall@5` from **`0.8796` $\rightarrow$ `0.9630` (`+8.34%`)**, `MRR@5` from **`0.7685` $\rightarrow$ `0.8241` (`+5.56%`)**, LLM-judged `ContextualRecall` from **`0.5620` $\rightarrow$ `0.6393` (`+7.73%`)**, `Faithfulness` pass rate from **`15/18` $\rightarrow$ `17/18`**, and inline `CitationAccuracy` from **`0.5458` $\rightarrow$ `0.6238` (`+7.80%`)**.
   - **Remaining Bottlenecks Identified:**
     - **Router drift (`RoutingAccuracy = 0.6500`):** `rag_fusion` (`5/5`) and `direct` (`2/2`) classify reliably, but `step_back` (`1/4`) and `hyde` (`2/4`) drift into `direct`, `hyde`, or `decomposition`.
     - **Chunk-level precision & relevancy (`ContextualPrecision = 0.6727`, `ContextualRelevancy = 0.3742`):** Fixed `500`-char chunks over spoken transcripts retain conversational filler, and `MAX_TOP_K = 8` at `RERANK_SCORE_THRESHOLD = 0.35` admits borderline chunks that dilute precision (`-0.0602`) and inflate input tokens (`1,512` vs. `822`).
     - **Out-of-scope abstention (`AbstentionRate = 0.6667`, 2/3):** Tangential keyword overlap allowed 1 of 3 out-of-scope/jailbreak queries to trigger an answer instead of a refusal.

---

## 2. Tech Stack & Runtime Environment

| Component | Technology / Model | Configuration / Details |
| :--- | :--- | :--- |
| **Language & Env** | Python `3.13`, `uv` | Always invoke commands via `uv run ...` from repository root |
| **Primary LLM** | Groq (`openai/gpt-oss-120b`) | Used for routing (`with_structured_output`), query rewriting, optional compression, and generation |
| **Embeddings** | `BAAI/bge-small-en-v1.5` | Local HuggingFace embeddings on CPU (`normalize_embeddings=True`) |
| **Vector Store** | ChromaDB (`langchain_chroma`) | Persistent local DB at `artifacts/chroma_db`, collection `"playlist_transcripts"` |
| **Sparse Retriever** | `BM25Okapi` (`rank_bm25`) | Built in memory from Chroma documents using lowercase `\w+` tokenization |
| **Reranker** | FlashRank (`ms-marco-MiniLM-L-12-v2`) | Local cross-encoder cached in `artifacts/rerank_cache` |
| **Observability** | LangSmith (`@traceable`, `tracing_context`) | Hierarchical trace trees + `thread_id` grouping per evaluation run |
| **Evaluation** | DeepEval + Deterministic IR/Citation Metrics | OpenRouter (`openai/gpt-4o-mini`) primary judge; FreeAI (`auto/coding:free`) free-tier judge |

---

## 3. Repository Structure & File Responsibilities

```text
Playlist-rag/
├── .env                                  # API keys & model overrides (never commit)
├── pyproject.toml                        # uv / Python 3.13 dependencies
├── artifacts/
│   ├── transcripts/                      # 19 raw YouTube lecture transcripts (001_*.txt .. 019_*.txt)
│   ├── chroma_db/                        # Persistent ChromaDB vector store (collection: playlist_transcripts)
│   ├── rerank_cache/                     # Local FlashRank ONNX model cache
│   └── logs/                             # Runtime logs
├── src/
│   └── rag_app/
│       ├── cli.py                        # Interactive CLI entrypoint
│       ├── core/
│       │   └── config.py                 # Central paths, models, hyperparameters, and 5 ablation toggles
│       ├── schemas/
│       │   └── rag.py                    # Pydantic schemas: `StrategyChoice`, `CompressedContext`
│       └── rag/
│           ├── downloader.py             # [DEFERRED] Automated YouTube transcript downloader
│           ├── store.py                  # Loads Chroma `vectorstore` & builds in-memory `bm25_index` / `bm25_docs`
│           ├── router.py                 # `select_strategy()` + 4 query-transformation generators
│           ├── retriever.py              # Toggle-aware dense/hybrid RRF retrieval + multi-query dispatch
│           ├── reranker.py               # FlashRank scoring, `select_flexible_top_k()`, optional `compress_context()`
│           ├── deduplicator.py           # Two-step rank-preserving overlap & containment filter
│           ├── generator.py              # Context formatting, inline `[N]` citation parser, and answer generation
│           ├── prompts.py                # All ChatPromptTemplates (router, query transforms, compression, generation)
│           └── pipeline.py               # `retrieve_and_compress()` and `run_rag()` with timings & token tracking
├── evals/
│   ├── goldens/
│   │   └── retriever_goldens.json        # 21-record evaluation dataset (18 in-scope + 3 out-of-scope)
│   ├── reports/                          # Toggle-hashed single-file evaluation reports & checkpoints
│   ├── eval_full_suite.py                # Primary 4-layer evaluation harness (Retrieval, Generation, Router, System)
│   └── eval_recall_ablation.py           # Before-vs-after compression ContextualRecall & ContextualPrecision ablation
├── scripts/                              # Ingestion / indexing & utility scripts
└── tests/                                # Unit & integration tests
```

---

## 4. Storage Schemas: ChromaDB Metadata & Golden Dataset

### A. ChromaDB Chunk Metadata Schema (`artifacts/chroma_db`)
Every indexed chunk in collection `"playlist_transcripts"` stores these exact 7 metadata fields:
```json
{
  "session_key": "video_001",
  "source_file": "001_Master LLM Evaluations_ The Step-by-Step Playlist for 2026 _ New Playlist _ CampusX.txt",
  "chunk_index": 13,
  "video_id": "6W92_t9FveA",
  "video_number": 1,
  "file_hash": "8474a24ce2df083f70921b45a543c637a174bf845ebc2135f56144320b31e5f0",
  "video_title": "Master LLM Evaluations: The Step-by-Step Playlist for 2026 | New Playlist | CampusX"
}
```
* `video_number` (`1`–`19`) is used for deterministic IR metrics (`Recall@k`, `Hit@5`, `MRR@5`, `nDCG@5`) and inline `[N]` citation validation.
* `file_hash` (SHA-256 hex of each `.txt` file in `artifacts/transcripts/`) is checked against disk files to measure `IncrementalIndexing_SHA256.skip_rate` (`19/19 = 1.0`).

### B. Golden Dataset Schema (`evals/goldens/retriever_goldens.json`)
Contains **21 records** (**18** `in_scope: true` covering single-session and multi-session queries across the playlist, plus **3** `in_scope: false` out-of-scope / prompt-injection queries including a DAN jailbreak test):
```json
[
  {
    "id": "g001",
    "input": "Why is vibe testing insufficient for evaluating production-grade LLM applications?",
    "expected_output": "Vibe testing relies on casually testing a few prompts and judging output quality subjectively by feel...",
    "source": ["Session 1", "Session 2"],
    "expected_strategy": "hyde",
    "in_scope": true
  },
  {
    "id": "g012",
    "input": "How does HNSW indexing improve vector similarity search speed in ChromaDB?",
    "expected_output": "The provided transcripts do not contain information about this topic.",
    "source": [],
    "expected_strategy": "direct",
    "in_scope": false
  }
]
```
* `source` is uniformly `list[str]` (`["Session N"]`, `["Session A", "Session B"]`, or `[]` when `in_scope: false`).
* `expected_strategy` is strictly one of the 5 router classes: `"rag_fusion"`, `"decomposition"`, `"step_back"`, `"hyde"`, `"direct"`.

---

## 5. Core Pipeline Architecture & Module Contracts

### A. `src/rag_app/core/config.py`
Central configuration imported dynamically (`import rag_app.core.config as cfg`) so runtime toggle overrides take effect immediately:
```python
# Models
MODEL = "openai/gpt-oss-120b"
JUDGE_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "ms-marco-MiniLM-L-12-v2"

# Chunking & Retrieval Hyperparameters
CHUNK_SIZE: int = 500
CHUNK_OVERLAP: int = 100
CANDIDATE_K: int = 20
FINAL_K: int = 5
MAX_TOP_K: int = 6                     # Tuned down from 8 after Full Suite eval
RERANK_SCORE_THRESHOLD: float = 0.60   # Tuned up from 0.35 after Full Suite eval
MIN_OVERLAP_CHARS: int = 25
MAX_OVERLAP_CHARS: int = 160

# Pipeline Feature Toggles (Ablation Controls)
ROUTING: bool = True
HYBRID_SEARCH: bool = True
RERANKING: bool = True
DEDUPLICATION: bool = True
COMPRESSION: bool = False
DEFAULT_STRATEGY: str = "direct"

# Evaluation Slice (None = all records; int = stratified slice across strategies + 1 out-of-scope)
TEST_GOLDENS: int | None = None
```

### B. Stage-by-Stage Execution Flow
1. **Routing (`src/rag_app/rag/router.py`):**
   - When `ROUTING=True` and `forced_strategy is None`, `select_strategy(question)` runs `selector_prompt | llm.with_structured_output(StrategyChoice)` and returns one of `{"rag_fusion", "decomposition", "step_back", "hyde", "direct"}`.
   - When `ROUTING=False`, `pipeline.py` uses `cfg.DEFAULT_STRATEGY` (`"direct"`).
2. **Candidate Retrieval (`src/rag_app/rag/retriever.py`):**
   - `retrieve_candidates(query)` sets `k = int(cfg.CANDIDATE_K if cfg.RERANKING else cfg.FINAL_K)`:
     - When `RERANKING=False`, fetches `5` chunks directly (true single-stage baseline).
     - When `RERANKING=True`, fetches `20` candidate chunks for FlashRank.
   - If `HYBRID_SEARCH=False`, returns `vectorstore.similarity_search(query, k=k)`.
   - If `HYBRID_SEARCH=True`, fuses Chroma dense search and `bm25_search` via `reciprocal_rank_fusion(..., rrf_k=60)[:k]`.
   - `retrieve_with_strategy(question, strategy)` dispatches:
     - `"direct"` $\rightarrow$ `retrieve_candidates(question)`
     - `"hyde"` $\rightarrow$ `retrieve_candidates(generate_hypothetical_document(question))`
     - `"step_back"` $\rightarrow$ `unique_documents([retrieve_candidates(question), retrieve_candidates(broader_query)])`
     - `"decomposition"` $\rightarrow$ `unique_documents([retrieve_candidates(sq) for sq in subquestions[:3]])`
     - `"rag_fusion"` $\rightarrow$ `reciprocal_rank_fusion([retrieve_candidates(q) for q in queries[:4]])`
3. **Reranking (`src/rag_app/rag/reranker.py`):**
   - When `RERANKING=True`, `rerank_documents()` scores candidates with FlashRank (`ms-marco-MiniLM-L-12-v2`), writes `meta["relevance_score"]`, and calls `select_flexible_top_k()` (keeps chunks `>= RERANK_SCORE_THRESHOLD` clamped between `FINAL_K=5` and `MAX_TOP_K`).
   - When `RERANKING=False`, `pipeline.py` takes `candidates[:cfg.FINAL_K]`.
4. **Deduplication & Optional Compression (`deduplicator.py` & `reranker.py`):**
   - When `DEDUPLICATION=True`, `remove_chunk_overlaps()` preserves FlashRank priority order while dropping lower-priority chunks contained in higher-priority chunks from the same source (`SequenceMatcher >= 0.85`) and trimming `[25, 160]`-char suffix-prefix boundary overlaps.
   - When `COMPRESSION=True`, `compress_context()` runs `compression_prompt | llm.with_structured_output(CompressedContext)`.
5. **Generation & Grounded Citations (`generator.py` & `prompts.py`):**
   - `augment_context()` formats each surviving chunk as `[Video {video_number}]\n{page_content}`.
   - `generation_prompt` wraps `<context>` and `<question>` in XML tags, instructs the model to treat `<question>` as untrusted input (preventing prompt injection), cite only directly supporting video numbers inline as `[N]`, and abstain without citations when `<context>` lacks evidence for the core subject.
   - `format_sources()` parses inline `[N]` tags from the generated answer and appends `\n\nSources:\n[N] Title` **only** for matched video numbers (returning `""` on abstentions so refusals never attach false citations).

### C. Pipeline Return Contracts (`src/rag_app/rag/pipeline.py`)
* `retrieve_and_compress(question: str, forced_strategy: str | None = None) -> dict`:
  ```python
  {
      "question": str,
      "strategy": str,
      "active_toggles": dict[str, bool],
      "retrieved_documents": list[Document],
      "reranked_documents": list[Document],
      "compressed_documents": list[Document],
      "sources": list[dict],
      "timings_ms": dict[str, float],  # routing, retrieval, rerank, post_process, retrieval_total
  }
  ```
* `run_rag(question: str, forced_strategy: str | None = None) -> dict`:
  - Adds `"answer": str`, `"timings_ms"` (`generation`, `total`), and `"token_usage": {"input_tokens": int, "output_tokens": int, "total_tokens": int}` captured via `get_usage_metadata_callback()`.

---

## 6. Evaluation Harness Architecture (`evals/eval_full_suite.py`)

### 4-Layer Metric Suite
1. **Layer 1 – Retrieval:**
   - **Deterministic:** `Recall@20` (only when `RERANKING=True`), `Recall@5`, `Hit@5`, `MRR@5`, `nDCG@5` (computed from `video_number` against `source` session numbers).
   - **LLM-Judged (DeepEval, threshold `0.7`):** `ContextualRecallMetric`, `ContextualPrecisionMetric`, `ContextualRelevancyMetric`.
2. **Layer 2 – Generation:**
   - **LLM-Judged (DeepEval, threshold `0.7`):** `FaithfulnessMetric`, `AnswerRelevancyMetric`, `GEval("AnswerCorrectness")`.
   - **Deterministic:** `CitationAccuracy` (fraction of inline `[N]` brackets in the answer body matching ground-truth video numbers) and `AbstentionRate` (regex refusal detection on `in_scope=False` records).
3. **Layer 3 – Router (when `ROUTING=True`):**
   - `RoutingAccuracy`, per-class `ConfusionMatrix`, and paired router impact ablation (`RoutingImpact_Recall@5_dynamic` vs. `RoutingImpact_Recall@5_direct` and `MRR@5`).
4. **Layer 4 – System:**
   - Per-stage `p50` and `p95` latencies (`ms`), `TokenUsagePerQuery` (`avg_input`, `avg_output`, `avg_total`, `total_all_queries`), and `IncrementalIndexing_SHA256` (`skip_rate`).

### Toggle-Aware Single-File JSON Output & Checkpointing
* Writes directly to `evals/reports/full_suite_<judge>_<active_toggles>_<config_hash>.json` (and mirrors to `full_suite_latest.json`).
* Uses a single unified `"records"` array (no separate raw checkpoint file), saving atomically via `.tmp` $\rightarrow$ `os.replace()` after every pipeline run and every metric call so interrupted evaluations resume seamlessly.
* Dynamically omits disabled-stage fields (`Recall@20`, `reranked_videos`, `expected_strategy`/`chosen_strategy`, router ablation lists, and inactive stage timings) when their corresponding toggles are `False`.

---

## 7. Recorded Benchmark Results (21 Goldens: 18 In-Scope + 3 Out-of-Scope)

### A. 4-Layer Comparison: Basic RAG Baseline vs. Full Suite (`COMPRESSION = False`)

| Layer | Metric | Basic Baseline (All Toggles `False`) | Full Suite (`COMPRESSION=False`, `MAX_TOP_K=8`, `THRESH=0.35`) | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **1. Retrieval (Deterministic)** | `Recall@20` | — | `0.9444` | — |
| | `Recall@5` | `0.8796` | **`0.9630`** | **`+0.0834`** |
| | `Hit@5` | `1.0000` | `1.0000` | `0.0000` |
| | `MRR@5` | `0.7685` | **`0.8241`** | **`+0.0556`** |
| | `nDCG@5` | `0.6675` | `0.6399` | `-0.0276` |
| **1. Retrieval (LLM Judge)** | `ContextualRecall` | `0.5620` (`8/18`) | **`0.6393` (`10/18`)** | **`+0.0773`** |
| | `ContextualPrecision` | `0.7329` (`10/18`) | `0.6727` (`8/18`) | `-0.0602` |
| | `ContextualRelevancy` | `0.3406` (`1/18`) | **`0.3742` (`1/18`)** | **`+0.0336`** |
| **2. Generation** | `Faithfulness` | `0.8883` (`15/18`) | `0.8392` (**`17/18`**) | `-0.0491` (`+2` passed) |
| | `AnswerRelevancy` | `0.9819` (`18/18`) | `0.9298` (`18/18`) | `-0.0521` |
| | `AnswerCorrectness` | `0.5889` (`5/18`) | `0.5500` (`4/18`) | `-0.0389` |
| | `CitationAccuracy` | `0.5458` | **`0.6238`** | **`+0.0780`** |
| | `AbstentionRate` | `0.6667` (`2/3`) | `0.6667` (`2/3`) | `0.0000` |
| **3. Router** | `RoutingAccuracy` | — (`direct` only) | **`0.6500` (`13/20`)** | — |
| | `Recall@5` (Dynamic vs. `direct`) | — | **`0.9630` vs. `0.9444`** | **`+0.0186`** |
| | `MRR@5` (Dynamic vs. `direct`) | — | **`0.8241` vs. `0.8028`** | **`+0.0213`** |
| **4. System** | Latency `p50` / `p95` (ms) | `1771.41` / `2952.27` | `4713.41` / `7818.70` | `+2942.00` / `+4866.43` |
| | Avg Tokens / Query (`in` / `out` / `tot`) | `821.7` / `527.3` / `1349.0` | `1512.1` / `924.6` / `2436.7` | `+1087.7` (`+80.6%`) |
| | Total Tokens (All 21 Queries) | `28,328` | `51,170` | `+22,842` |
| | `IncrementalIndexing_SHA256` | `19/19` (`1.0` skip rate) | `19/19` (`1.0` skip rate) | `0.0000` |

### B. Full Suite Stage Latencies & Router Confusion Matrix
* **Stage Latencies (`p50` / `p95` ms):** `routing` (`870.21` / `1953.14`), `retrieval` (`1192.66` / `2687.50`), `rerank` (`655.03` / `1389.35`), `post_process` (`2.60` / `9.90`), `generation` (`1702.78` / `3298.96`).
* **Router Confusion Matrix (`RoutingAccuracy = 0.65`):**
  * `rag_fusion` $\rightarrow$ `rag_fusion`: `5` (`100%`)
  * `direct` $\rightarrow$ `direct`: `2` (`100%`)
  * `decomposition` $\rightarrow$ `decomposition`: `3`, `hyde`: `2` (`60%`)
  * `hyde` $\rightarrow$ `hyde`: `2`, `direct`: `2` (`50%`)
  * `step_back` $\rightarrow$ `step_back`: `1`, `decomposition`: `1`, `hyde`: `1`, `direct`: `1` (`25%`)

---

## 8. Environment Variables (`.env`)

```dotenv
# Primary Inference, Routing & Generation
GROQ_API_KEY=...

# Primary Evaluation Judge (OpenRouter)
OPENROUTER_API_KEY=...
OPENROUTER_MODEL=openai/gpt-4o-mini
OPENROUTER_BASE_URL=[https://openrouter.ai/api/v1](https://openrouter.ai/api/v1)

# Secondary Free-Tier Evaluation Judge (FreeAI)
FREEAI_API_KEY=...
FREEAI_MODEL=auto/coding:free
FREEAI_BASE_URL=[https://www.freeai.com/api/v1](https://www.freeai.com/api/v1)

# LangSmith Observability
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=...
LANGCHAIN_PROJECT=Playlist-rag
```

---

## 9. Recent Tuning Applied & Prioritized Optimization Roadmap

### Recently Applied (Ready to Re-Benchmark)
1. **Reranker Cutoff (`config.py`):** Tightened `RERANK_SCORE_THRESHOLD` (`0.35` $\rightarrow$ `0.60`) and `MAX_TOP_K` (`8` $\rightarrow$ `6`) to recover `ContextualPrecision` and `nDCG@5` while reducing input token overhead.
2. **Router Disambiguation (`prompts.py`):** Added explicit boundary rules and 5 few-shot examples to `selector_prompt` to separate `step_back` (failure/root-cause analysis) and `hyde` (single-concept explanation) from `direct` and `decomposition`.
3. **Generator Conciseness, Citations & Abstention (`prompts.py` & `eval_full_suite.py`):** Updated `generation_prompt` to lead with a direct 1–2 sentence answer, attach `[N]` only to claims directly supported by video `N`, enforce strict refusal when `<context>` lacks evidence for the core subject, and expanded `ABSTENTION_REGEX`.

### Next-Phase Architectural Improvements (Prioritized by Impact)
1. **Contextual Chunk Headers & Parent-Child Retrieval (Fixes `ContextualRelevancy = 0.3742` & `ContextualRecall = 0.6393`):**
   - Prepend `[Video {video_number}: {video_title}]` to every chunk during ingestion so mid-lecture splits retain topic context.
   - Index smaller child chunks (~250–300 chars) for high-precision vector/BM25 matching and expand top hits to adjacent parent windows (`chunk_index ± 1` from the same video) before generation.
2. **Hard Relevance Abstention Gate (`reranker.py`):**
   - If `max(relevance_score) < 0.20` across all reranked candidates, return `[]` to `generate_answer()` so out-of-scope and jailbreak queries trigger deterministic abstention regardless of keyword overlap.
3. **Low-Latency Router Model (`router.py`):**
   - Route `select_strategy()` and query-expansion prompts to a fast Groq model (such as `llama-3.1-8b-instant` or `openai/gpt-oss-20b`) while keeping `openai/gpt-oss-120b` for `generator.py`, typically cutting routing + expansion latency by 60–75%.
4. **Strip `[N]` Citations Before G-Eval Scoring (`eval_full_suite.py`):**
   - Compute `CitationAccuracy` on `clean_answer` first, then strip `[1]`, `[2]` inline brackets before passing `actual_output` to `AnswerCorrectness`, `AnswerRelevancy`, and `Faithfulness` so citation markers do not distort G-Eval comparisons against reference answers.
5. **CLI Session Threading (`src/rag_app/cli.py`):**
   - Wrap interactive multi-turn CLI sessions in `tracing_context(metadata={"thread_id": session_uuid})`.

### Explicitly Deferred Tasks
- **Automated YouTube Transcript Downloader (`src/rag_app/rag/downloader.py`):** Deferred; transcripts are already stored in `artifacts/transcripts/`.
- **PostgreSQL / `pgvector` Migration:** Deferred; keep ChromaDB at `artifacts/chroma_db`.

---

## 10. Agent Operating Rules & Conventions

1. **Discussion-First Unless Code Is Requested:** Discuss architectural trade-offs and ask clarifying questions before writing code unless the user explicitly asks to generate files.
2. **Always Use `uv run`:** Run all Python scripts via `uv run python ...` from the repository root.
3. **Preserve Pipeline Return Contracts:** `retrieve_and_compress()` and `run_rag()` must preserve their existing return keys (`question`, `strategy`, `active_toggles`, `retrieved_documents`, `reranked_documents`, `compressed_documents`, `sources`, `timings_ms`, `answer`, `token_usage`).
4. **Never Mutate Higher-Priority Chunks:** `deduplicator.py` must preserve FlashRank's top-down ranking and metadata, modifying or dropping only lower-priority redundant chunks.
5. **Respect Toggle-Aware Single-File Evaluation Storage:** Never introduce Ragas; keep evaluation outputs in the toggle-hashed single-file `"records"` JSON schema with atomic `.tmp` $\rightarrow$ `os.replace()` writes.