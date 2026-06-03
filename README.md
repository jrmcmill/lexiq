# LexIQ

LexIQ is a local-first legal research assistant for U.S. case law, statutes, regulations, and textbooks. It runs against a local Ollama model, stores embeddings and metadata in ChromaDB, and exposes a Streamlit web UI with search, chat, document uploads, and evaluation workflows.

This README documents how to get started, configure the system, ingest data, run the Streamlit app, and contribute to the project.

**Quick links**

- Run the app: `make app`
- Install dependencies: `make install`
- Full data ingestion: `make setup` or `make setup-full`
- Tests: `make test`

## Table of contents

- Prerequisites
- Quick start
- Configuration
- Data ingestion
- Running the app
- Development: tests & linting
- Repository structure
- Troubleshooting
- Contributing
- License & legal note

## Prerequisites

- Python 3.11 or newer (the package declares `python_requires=">=3.11"` in `setup.py`).
- Recommended: a machine with sufficient RAM and a local Ollama installation for the chosen model.
- Install Ollama (https://ollama.com/) and ensure `ollama` is on your `PATH`.
- Optional: GPU support depends on your Ollama model and host setup.

## Quick start

1. Clone the repo and create the virtualenv + install dependencies:

```bash
make install
```

2. Copy the example environment file and edit values as needed:

```bash
cp .env.example .env
```

3. Start Ollama (use the model in `.env` or change `OLLAMA_MODEL`):

```bash
# pull the recommended model if you haven't already (example)
ollama pull qwen3:14b-q4_K_M
ollama serve
```

4. Ingest a small dataset (or run the full ingestion):

```bash
make setup
# or for the full scripted ingestion
make setup-full
```

5. Run the app:

```bash
make app
# or
source .venv/bin/activate
streamlit run streamlit_app.py
```

## Configuration

Environment variables are used to configure runtime behavior. Copy `.env.example` to `.env` and edit values.

Important variables (also shown in `.env.example`):

- `OLLAMA_MODEL`, `OLLAMA_BASE_URL` — Ollama model name and base URL.
- `CHROMA_PERSIST_DIR` — directory for ChromaDB persistence (default: `./chroma_db`).
- `EMBED_MODEL`, `RERANK_MODEL` — embedding and reranker model names.
- `COURTLISTENER_API_KEY`, `GOVINFO_API_KEY`, `CONGRESS_API_KEY` — optional keys used for fetching corpora.
- Logging and tuning variables: `LOG_LEVEL`, `MAX_DOCS_PER_TOOL`, `RERANK_TOP_K`, etc.

The project loads configuration through `src.config.Config`; check that file for the full list of supported settings and defaults.

## Data ingestion & indexing

- `make setup` will run the default ingest pipeline (CourtListener, U.S. Code if GOVINFO key present, eCFR, preprocessing, and indexing).
- `make setup-citation-graph` rebuilds the citation graph from existing raw/processed data.
- `make setup-textbooks` processes local textbook PDFs (place PDFs under `data/raw/textbooks/` or consult `scripts/setup_textbooks.py`).
- For large or custom-sized corpora, use the `setup-custom` make target. Example:

```bash
make setup-custom CASES=2000 GRANULES=1000 ECFR_TITLES=20
```

Under the hood the ingestion scripts live in `scripts/` and the per-source CLI modules under `src/data/`.

Generated or rebuildable artifacts:

- `chroma_db/` — ChromaDB persistence (embeddings + metadata).
- `data/raw/` and `data/processed/` — raw downloads and processed chunks.
- `logs/` — runtime and benchmark logs.

## Running the Streamlit app

- The UI is provided by `streamlit_app.py` and the per-page handlers in `pages/`.
- The app shows which sources were `USED` in the prompt vs `RETRIEVED` and provides pages for case explorer, document workspace (uploads), statute/regulation lookup, evaluation dashboard, and data refresh.
- Use the sidebar to toggle optional runtime flags like Qwen3 thinking mode.

Notes on usage:

- Keep `ollama serve` running while using the app.
- Uploaded documents appear in session state only; ingest textbooks or add files to the `data/` folders for persistent indexing.

## Development: tests & linting

- Run unit tests:

```bash
make test
# or
.venv/bin/pytest -q
```

- Run lint and format checks (requires `ruff`):

```bash
make lint
```

- Run specific test modules under `tests/` when iterating on features.

## Repository structure

Key folders and modules:

```text
src/
  config.py                 # Environment settings and defaults
  observability/logger.py   # Structured JSON logging
  data/                     # CourtListener, GovInfo, eCFR, preprocessing
  rag/                      # Embedder, reranker, indexer, retriever, citation graph
  agent/                    # Routing, retrieval orchestration, citations
  documents/                # Upload parsing, session store, comparison
  evaluation/               # Judge, benchmarks, metrics
streamlit_app.py            # Main chat UI
pages/                      # Streamlit multi-page handlers
scripts/                    # High-level ingestion and maintenance scripts
tests/                      # Unit tests
```

## Implementation details

- Configuration: runtime settings and feature flags are centralized in `src/config.py` (environment-driven `Config` dataclass). Key toggles include HyDE, IRAC formatting, citation-graph expansion, jurisdiction detection, and retrieval thresholds.
- Logging: structured JSON logging with rotating file output is provided by `src/observability/logger.py`.
- Ingestion & preprocessing: `src/data/preprocessor.py` and modules under `src/data/` parse raw CourtListener, U.S. Code, and eCFR inputs, chunk long documents with a context-aware chunker, OCR textbook PDFs when needed, and emit parquet files under `data/processed/`.
- Indexing: `src/rag/indexer.py` builds ChromaDB collections (cases, statutes, regs, textbooks, titles) and constructs BM25 indexes via `src/rag/bm25_index.py`. The `Indexer` upserts documents in batches, embeds chunks with `Embedder`, and persists BM25 pickles alongside Chroma.
- Embeddings & reranking: semantic embeddings use `src/rag/embedder.py` (SentenceTransformers) and reranking uses a CrossEncoder in `src/rag/reranker.py`. The system normalizes and blends semantic, BM25, title, citation-graph, and authority scores in `src/rag/retriever.py`.
- Retrieval pipeline: `src/rag/retriever.py` orchestrates hybrid retrieval (semantic + BM25 + title search), optional HyDE pseudo-passages, citation-graph expansion (`src/rag/citation_graph.py`), jurisdiction/freshness adjustments, and final reranking. The Retriever exposes family-specific methods: `retrieve_cases`, `retrieve_statutes`, `retrieve_regulations`, `retrieve_textbooks`, and `retrieve_session_docs`.
- Citation graph: `src/rag/citation_graph.py` builds a node/edge graph from indexed chunks and raw case JSON, resolves aliases, extracts treatment signals (overruled/criticized/followed) via `src/rag/treatment_extractor.py`, and persists a JSON graph for expansion during retrieval.
- Agent orchestration: the entrypoint `src/agent/graph.py` runs a compact pipeline implemented in `src/agent/nodes.py` that 1) classifies which families are needed, 2) retrieves candidate sources (via `src/agent/tools.py` → Retriever), 3) groups/deduplicates by parent document, 4) assembles a prioritized SOURCES block, 5) generates answers via the local Ollama model (`src/agent/nodes.py` → `_call_ollama`) and 6) performs grounding verification.
- Grounding & repair: after an LLM draft, LexIQ validates inline `[Source: ...]` citations against the exact retrieved TEXT blocks (conservative n-gram checks). If unsupported attributions are detected it runs a strict grounding repair prompt or targeted rewrites to force citations and quoted support.
- Attribution scoring: optional sentence-level attribution is implemented in `src/agent/attribution.py`, which embeds answer sentences and compares them to source embeddings to label sentences as `grounded`, `partial`, or `unsupported`.
- Prompting & answer policy: the system uses an IRAC-focused prompt when enabled (`Config.ENABLE_IRAC_FORMAT`) and enforces MUST-lines (e.g., inline source references, authority hierarchy, when to include statutory interaction). The prompt and repair passes are assembled in `src/agent/nodes.py`.
- Streamlit UI: `streamlit_app.py` provides the chat UX, upload handling via `src/documents/parser.py`, session-scoped document collections, IRAC rendering, and display of `USED` vs `RETRIEVED` sources.

## Key features (developer-focused)

- Hybrid retrieval: semantic embeddings + BM25 lexical fallback + title search + citation-graph expansion with tunable blend weights and authority profiles.
- Conservative grounding: per-sentence n-gram checks and an automated repair flow to reduce hallucinated citations.
- Retrieval confidence gating: retries with aggressive query rewrite/HyDE when average retrieval scores fall below source-family thresholds.
- Source grouping: de-duplicates chunks by parent document and prefers one representative chunk per parent (reduces prompt duplication).
- Citation treatment signals: uses automated treatment extraction to downweight or flag possibly overruled/criticized authorities.
- Session documents: per-session Chroma collections for uploaded materials (`Indexer.create_session_collection`) so uploads can be searched without polluting global indices.
- Developer tools: `make` targets for `install`, `setup`/`setup-full`, `setup-citation-graph`, `setup-textbooks`, `app`, `test`, `lint`, and `clean` wrap common workflows.


## Troubleshooting

- Ollama errors: ensure `ollama serve` is running and `OLLAMA_BASE_URL` is set correctly in `.env`.
- If U.S. Code ingestion is skipped, check `GOVINFO_API_KEY` in `.env`.
- If the index is corrupted or stale, run:

```bash
make clean && make setup
```

- If imports fail after environment changes, recreate the virtualenv:

```bash
rm -rf .venv
make install
```

## Contributing

- Open issues for bugs or feature requests.
- Run tests and linters before submitting pull requests.
- Keep changes focused and add tests for new behavior when possible.

## License & Legal note

- LexIQ is provided for research purposes and is not legal advice.

If you plan to redistribute or deploy a modified version for production use, ensure you review licenses for bundled models and datasets.

