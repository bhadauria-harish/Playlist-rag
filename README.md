# Playlist-RAG

A modular Retrieval-Augmented Generation (RAG) system designed to index and query YouTube lecture playlists with grounded citations, adaptive retrieval routing, reranking, and automated Ragas evaluation.

## Key Features

- **Adaptive Query Routing:** Classifies incoming queries to select the optimal retrieval strategy before fetching context.
- **Hybrid Retrieval & Reranking:** Combines dense vector search (`BAAI/bge-small-en-v1.5` in ChromaDB) with sparse keyword matching, followed by cross-encoder reranking and context compression (`CANDIDATE_K = 20` narrowed to `FINAL_K = 5`).
- **Incremental Transcript Indexing:** Tracks SHA-256 file hashes in chunk metadata so only new or modified `.txt` transcripts are re-embedded.
- **Grounded Generation with Sources:** Generates concise answers via Groq (`openai/gpt-oss-120b`) with video-level source attribution.
- **Resumable Ragas Evaluation Suite:** Evaluates both post-compression retrieval (`ContextRecall`, `ContextPrecisionWithReference`, `ContextRelevance`) and end-to-end generation (`Faithfulness`, `AnswerRelevancy`) with SHA-256 metric caching across Groq, local Ollama, and OpenRouter judges.

## Tech Stack

| Component | Technology |
| :--- | :--- |
| **Language & Packaging** | Python 3.13, `uv` (`uv_build`) |
| **LLM & Judge** | Groq (`openai/gpt-oss-120b`), Ollama (`llama3.2`), OpenRouter |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (HuggingFace) |
| **Vector Store** | ChromaDB (`langchain-chroma`) |
| **Text Splitting** | `RecursiveCharacterTextSplitter` (500 chunk size, 100 overlap) |
| **Evaluation** | Ragas (`ragas.metrics.collections`) |

## Project Structure

```text
Playlist-rag/
├── artifacts/
│   ├── chroma_db/              # Persisted ChromaDB vector store
│   ├── rerank_cache/           # Local reranker model cache
│   └── transcripts/            # Cleaned .txt lecture transcripts
├── evals/
│   ├── goldens/                # Golden evaluation datasets (JSON)
│   ├── reports/                # Evaluation outputs and metric checkpoints
│   ├── eval_groq.py            # Ragas evaluation using Groq judge
│   ├── eval_retriever.py       # Ragas evaluation using OpenRouter judge
│   └── evals_ollama.py         # Ragas evaluation using local Ollama judge
├── src/
│   └── rag_app/
│       ├── core/
│       │   └── config.py       # Centralized paths, models, and hyperparameters
│       ├── ingestion/
│       │   └── indexer.py      # SHA-256 incremental ChromaDB indexer
│       ├── rag/
│       │   ├── generator.py    # Answer generation with source formatting
│       │   ├── pipeline.py     # End-to-end retrieval, compression, and RAG orchestration
│       │   ├── prompts.py      # System and routing prompt templates
│       │   ├── reranker.py     # Candidate document reranking
│       │   ├── retriever.py    # Strategy-based dense/hybrid retrieval
│       │   ├── router.py       # Query strategy selector
│       │   └── store.py        # ChromaDB and document store interface
│       ├── schemas/
│       │   └── rag.py          # Pydantic schemas for structured outputs
│       └── cli.py              # Interactive CLI entry point
├── .env                        # API keys (ignored by Git)
├── .gitignore
└── pyproject.toml
```

## Setup & Installation

### 1. Prerequisites
- Python 3.13+
- [`uv`](https://docs.astral.sh/uv/) package manager
- A [Groq API key](https://console.groq.com/) (and optionally [Ollama](https://ollama.com/) or an OpenRouter API key for running evaluations)

### 2. Install Dependencies
```bash
# Install core package dependencies
uv sync

# Install evaluation dependencies (optional)
uv sync --group eval
```

### 3. Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here

# Optional: needed only if running evals/eval_retriever.py or custom Ollama host
OPENROUTER_API_KEY=your_openrouter_api_key_here
OLLAMA_BASE_URL=http://localhost:11434
```

## Usage

### 1. Index Transcripts
Place `.txt` transcripts in `artifacts/transcripts/` (with `Title:` and `URL:` headers) and build or update the ChromaDB collection:
```bash
uv run python -m rag_app.ingestion.indexer
```

### 2. Run the Interactive RAG CLI
```bash
uv run playlist-rag
```

### 3. Run Ragas Evaluations
Each evaluation script supports `EVAL_STAGE` (`"compression"` for retrieval-only or `"both"` for retrieval + generation) and saves incremental progress to `evals/reports/` so interrupted runs resume automatically:

```bash
# Evaluate using Groq (openai/gpt-oss-120b)
uv run python evals/eval_groq.py

# Evaluate using local Ollama (llama3.2:latest)
uv run python evals/evals_ollama.py

# Evaluate using OpenRouter
uv run python evals/eval_retriever.py
```

## Planned Improvements

- Migrate the vector storage layer in `src/rag_app/rag/store.py` from ChromaDB to PostgreSQL (`pgvector`).
- Integrate automated YouTube playlist and single-video transcript fetching (`downloader.py`) into `src/rag_app/ingestion/`.