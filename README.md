# Playlist-RAG

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![Package manager](https://img.shields.io/badge/Package-uv-6B4FBB)
![Vector database](https://img.shields.io/badge/Vector%20Store-ChromaDB-4A90E2)
![Evaluation](https://img.shields.io/badge/Evaluation-DeepEval%20%2B%20Deterministic-16A085)

**Playlist-RAG** is a modular Retrieval-Augmented Generation (RAG) system for indexing YouTube lecture transcripts and answering questions with inline, video-level citations. It combines dense and sparse retrieval, adaptive query routing, cross-encoder reranking, overlap removal, and a resumable evaluation suite.

Repository: [bhadauria-harish/Playlist-rag](https://github.com/bhadauria-harish/Playlist-rag)

---

## Why This Project

General-purpose chat models cannot reliably answer questions grounded in a specific lecture playlist. Playlist-RAG provides a focused, auditable retrieval pipeline that:

- Searches only the configured transcript collection.
- Routes questions to the most suitable retrieval strategy.
- Combines semantic and keyword search.
- Reranks candidates with a local cross-encoder.
- Removes duplicate and overlapping context.
- Generates concise answers with inline citations.
- Abstains when a request is outside the indexed material or unsafe.

## Key Features

### Adaptive Retrieval

The router selects among:

| Strategy | Intended use |
| --- | --- |
| `direct` | Straightforward questions with a clear search phrase |
| `hyde` | Conceptual questions that benefit from a hypothetical answer |
| `step_back` | Questions requiring a broader principle or abstract context |
| `decomposition` | Questions that need multiple smaller subquestions |
| `rag_fusion` | Ambiguous questions that benefit from several reformulations |

Routing also identifies out-of-scope and unsafe requests.

### Hybrid Search

- Dense retrieval: ChromaDB with `BAAI/bge-small-en-v1.5`
- Sparse retrieval: in-memory BM25
- Fusion: reciprocal-rank fusion
- Candidate diversity: configurable limits per video
- Reranking: FlashRank with `ms-marco-MiniLM-L-12-v2`

### Grounded Answer Generation

Answers are generated with Groq and return sources such as:

```text
[12] Evaluating RAG - Testing the Generator & Full Pipeline with the RAG Triad
```

Only source videos cited in the answer are included.

### Incremental Indexing

The indexer:

- Tracks transcript changes using SHA-256 file hashes.
- Skips unchanged transcripts.
- Removes chunks for deleted or renamed transcripts.
- Reindexes modified transcripts.
- Stores video title, number, ID, source file, and chunk metadata.

### Evaluation and Experimentation

The repository includes deterministic and LLM-judged evaluation for:

- Recall, hit rate, MRR, and nDCG
- Contextual recall and precision
- Contextual relevancy
- Faithfulness and answer relevancy
- Inline citation accuracy
- Out-of-scope abstention
- Router accuracy
- Retrieval-stage and generation-stage latency
- Token usage

Pipeline features are controlled by five toggles, making retrieval ablations straightforward.

---

## Architecture

```text
YouTube Playlist
      │
      ▼
Transcript Downloader / Whisper Fallback
      │
      ▼
Transcript Files
      │
      ├── SHA-256 change detection
      ├── Metadata extraction
      ├── Header-aware chunking
      └── Local HuggingFace embeddings
      │
      ▼
ChromaDB + in-memory BM25
      │
      ▼
Adaptive Query Router
      │
      ▼
Dense / Hybrid Candidate Retrieval
      │
      ▼
FlashRank Reranking
      │
      ▼
Overlap Removal / Optional Compression
      │
      ▼
Groq Answer Generation + Citation Formatting
```

The pipeline is implemented in [src/rag_app/](src/rag_app/) and exposes two primary operations:

- `retrieve_and_compress(question, forced_strategy=None)`
- `run_rag(question, forced_strategy=None)`

---

## Technology Stack

| Area | Technology |
| --- | --- |
| Runtime | Python 3.13 |
| Dependency management | `uv` |
| LLM | Groq via `langchain-groq` |
| Embeddings | `BAAI/bge-small-en-v1.5` |
| Vector database | ChromaDB |
| Sparse search | BM25Okapi |
| Reranking | FlashRank |
| Text splitting | LangChain text splitters |
| Structured outputs | Pydantic |
| Transcript extraction | YouTube Transcript API, `yt-dlp`, Whisper |
| Translation fallback | GoogleTranslator |
| Evaluation | DeepEval, OpenRouter/OpenAI-compatible APIs |
| Observability | LangSmith tracing |

---

## Repository Structure

```text
.
├── src/rag_app/
│   ├── cli.py                 # Interactive terminal entry point
│   ├── core/
│   │   └── config.py          # Paths, models, limits, and feature toggles
│   ├── ingestion/
│   │   ├── downloader.py      # Playlist transcript extraction
│   │   └── indexer.py         # Incremental ChromaDB indexing
│   ├── rag/
│   │   ├── pipeline.py        # End-to-end RAG orchestration
│   │   ├── router.py          # Strategy selection and query rewriting
│   │   ├── retriever.py       # Dense, sparse, hybrid, and multi-query retrieval
│   │   ├── reranker.py        # FlashRank reranking and optional compression
│   │   ├── deduplicator.py    # Overlap and duplicate removal
│   │   ├── generator.py       # Answer and source formatting
│   │   ├── prompts.py         # Router, retrieval, compression, and generation prompts
│   │   └── store.py           # ChromaDB and BM25 initialization
│   └── schemas/
│       └── rag.py             # Pydantic response schemas
├── evals/
│   ├── goldens/               # Evaluation datasets
│   ├── reports/               # Resumable evaluation reports
│   ├── reports_completed/     # Completed experiment outputs
│   ├── eval_full_suite.py     # Primary full evaluation suite
│   └── deepeval_freeai.py
├── scripts/
│   └── extract_diagnostics.py
├── artifacts/
│   ├── transcripts/           # Lecture transcript corpus
│   ├── chroma_db/             # Persistent vector database
│   ├── rerank_cache/          # Local reranker cache
│   ├── all_text.py            # Transcript text utility
│   └── logs/
├── pyproject.toml
└── uv.lock
```

---

## Prerequisites

- Python 3.13 or newer
- [`uv`](https://docs.astral.sh/uv/) package manager
- Groq API key
- Optional: OpenRouter API key for evaluation
- Optional: LangSmith credentials for tracing
- Optional: sufficient disk space for transcript, embedding, reranker, and Whisper artifacts

Check the installed versions:

```bash
python --version
uv --version
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/bhadauria-harish/Playlist-rag.git
cd Playlist-rag
```

Install project dependencies:

```bash
uv sync
```

Install evaluation dependencies if needed:

```bash
uv sync --group eval
```

---

## Configuration

Create a `.env` file in the project root:

```env
# Primary LLM provider
GROQ_API_KEY=your_groq_api_key

# Optional Google Gemini provider
GEMINI_API_KEY=your_gemini_api_key

# Optional OpenRouter evaluation provider
OPENROUTER_API_KEY=your_openrouter_api_key

# Optional FreeAI evaluation provider
FREEAI_API_KEY=your_freeai_api_key

# Optional Hugging Face model access
HUGGINGFACEHUB_API_TOKEN=your_huggingface_token

# Optional LangSmith tracing
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=project_name
LANGSMITH_AGENT_ID=......
LANGSMITH_AGENT_ENVIRONMENT=local
LANGSMITH_THREAD_ID=......
```

Do not commit `.env` or API keys.

The central settings live in [src/rag_app/core/config.py](src/rag_app/core/config.py), including:

- Playlist URL and indexing start position
- Transcript, ChromaDB, and reranker paths
- Embedding and reranker models
- Chunk size and overlap
- Candidate and final context limits
- Retrieval thresholds
- Pipeline feature toggles
- Evaluation golden-dataset limit

The default pipeline enables routing, hybrid search, reranking, and overlap deduplication. LLM context compression is disabled by default.

---

## Usage

### 1. Extract transcripts

Configure `PLAYLIST_URL` and `START_FROM_VIDEO` in [src/rag_app/core/config.py](src/rag_app/core/config.py), then run:

```bash
uv run python -m rag_app.ingestion.downloader
```

The downloader tries YouTube captions first, then Whisper transcription, and finally Hindi-caption translation. Downloaded transcript text is saved under `artifacts/transcripts/`.

### 2. Build or update the vector database

```bash
uv run python -m rag_app.ingestion.indexer
```

The indexer reads `.txt` transcripts and updates the persistent ChromaDB collection at `artifacts/chroma_db`.

### 3. Start the interactive CLI

```bash
uv run playlist-rag
```

Example session:

```text
You: What is RAG evaluation?

Strategy: direct

Answer:
RAG evaluation measures whether an application retrieves relevant context,
generates faithful responses, and answers the user's question effectively...

Sources:
[12] Evaluating RAG - Testing the Generator & Full Pipeline with the RAG Triad
```

Type `exit` or `quit` to close the CLI.

---

## Transcript Format

Indexed transcript files should contain metadata headers before the transcript body:

```text
Video_no: 12
Title: Evaluating RAG - Testing the Generator & Full Pipeline
URL: https://www.youtube.com/watch?v=VIDEO_ID
Transcript method: English YouTube captions
============================================================

Transcript text starts here...
```

Files without valid metadata can still be indexed, but title and video-number quality may be reduced.

---

## Evaluation

Run the primary suite:

```bash
uv run python evals/eval_full_suite.py
```

Useful arguments:

```bash
# Evaluate a stratified subset
uv run python evals/eval_full_suite.py --limit 10

# Run deterministic metrics only
uv run python evals/eval_full_suite.py --no-llm-metrics

# Skip the direct-strategy router ablation
uv run python evals/eval_full_suite.py --no-ablation

# Start a fresh run without using the matching cached report
uv run python evals/eval_full_suite.py --fresh
```

Other available evaluation utilities include:

```bash
uv run python evals/deepeval_freeai.py
```

Evaluation outputs are written to `evals/reports/` and `evals/reports_completed/`. Reports can include configuration fingerprints and resumable metric checkpoints.

---

## Pipeline Configuration

The feature toggles in [src/rag_app/core/config.py](src/rag_app/core/config.py) support controlled experiments:

```python
ROUTING = True
HYBRID_SEARCH = True
RERANKING = True
DEDUPLICATION = True
COMPRESSION = False
DEFAULT_STRATEGY = "direct"
```

To reproduce a dense baseline, disable routing, hybrid search, reranking, deduplication, and compression, or adjust them selectively to isolate one pipeline improvement at a time.

---

## Data and Privacy

- The project stores source transcripts and a local vector database in `artifacts/`.
- Groq receives retrieval context and user questions during answer generation.
- Optional judge providers receive evaluation inputs and outputs.
- `.env`, caches, reports, and several generated artifact directories are excluded by the repository ignore rules.
- Review provider and tracing settings before processing private or sensitive transcripts.

---

## Limitations

- The system is designed around a local transcript corpus and is not a hosted multi-tenant service.
- Index quality depends on transcript quality and metadata accuracy.
- FlashRank reranking uses a locally cached model.
- Retrieval and generation quality depend on the configured Groq and evaluation models.
- YouTube extraction may be affected by captions, network access, audio availability, and playlist restrictions.
- The current CLI is interactive and terminal-based.

---

## Contributing

Contributions are welcome. Before submitting a change:

1. Create a focused branch.
2. Follow the existing module boundaries and configuration patterns.
3. Keep API keys and generated artifacts out of commits.
4. Run the smallest relevant evaluation or validation command.
5. Add or update golden cases when changing routing or retrieval behavior.
6. Open a pull request with the motivation and verification results.

---

## License

No license file is currently present in the repository. Add an appropriate `LICENSE` file before defining reuse terms for third parties.
