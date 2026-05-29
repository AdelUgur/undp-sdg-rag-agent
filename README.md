# 🌍 UNDP SDG Document Intelligence Agent

A **Retrieval-Augmented Generation (RAG)** agent that answers natural-language questions over UNDP and SDG policy documents. Built with LangChain, ChromaDB, and a free-tier LLM — motivated by UNDP ICPSD's work on Agentic AI for sustainable development.

---

## Architecture

```
PDF Documents
     │
     ▼
┌─────────────┐    chunk     ┌──────────────────────┐    embed    ┌─────────────┐
│  PyPDF      │ ──────────► │ RecursiveCharacter    │ ──────────► │  ChromaDB   │
│  Loader     │             │ TextSplitter          │             │ (persisted) │
└─────────────┘             └──────────────────────┘             └──────┬──────┘
                                                                         │
User Question                                                            │ MMR retrieval
     │                                                                   │ (top-4 chunks)
     ▼                                                                   ▼
┌─────────────┐   retrieve  ┌──────────────────────┐    prompt   ┌─────────────┐
│  FastAPI    │ ──────────► │  LangChain            │ ──────────► │  LLM        │
│  /query     │             │  RetrievalQA Chain    │             │  (Groq/GPT) │
└─────────────┘             └──────────────────────┘             └──────┬──────┘
                                                                         │
                                                                         ▼
                                                               Answer + Source Docs
```

**Key design decisions:**
- **Local embeddings** (`all-MiniLM-L6-v2` via HuggingFace) — no embedding API costs
- **MMR retrieval** — Maximum Marginal Relevance reduces redundant chunks in context
- **ChromaDB persistence** — ingest once, query many times without re-processing
- **Groq free tier** — LLaMA 3 via Groq API for zero-cost LLM inference

---

## Tech Stack

| Component | Library | Purpose |
|-----------|---------|---------|
| Orchestration | `LangChain 0.2` | RAG chain, prompt templates, retriever |
| Workflow graph | `LangGraph` | (see `notebooks/` for multi-agent extension) |
| Vector store | `ChromaDB` | Embedding storage and semantic search |
| Embeddings | `HuggingFace sentence-transformers` | Local, free embeddings |
| LLM | `Groq` (LLaMA 3) / OpenAI (GPT-3.5) | Answer generation |
| API | `FastAPI` + `Uvicorn` | REST interface |
| PDF loading | `PyPDF` | Document ingestion |

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/AdelUgur/undp-sdg-rag-agent.git
cd undp-sdg-rag-agent
pip install -r requirements.txt
```

### 2. Set up your API key

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
# Free key at: https://console.groq.com
```

### 3. Add documents

Drop any PDF(s) into the `data/` folder.

> **Tip:** Start with a public UNDP report. Good options:
> - [UNDP Strategic Plan 2022-2025](https://www.undp.org/publications/undp-strategic-plan-2022-2025)
> - [SDG Finance Taxonomy](https://sdgfinance.undp.org/)

### 4. Ingest documents (build the vector store)

Run all commands **from the project root** (paths resolve relative to the repo root, not your current folder):

```bash
python -m app.agent --ingest
```

### 5. Run the API

```bash
uvicorn app.api:app --reload
# Open http://localhost:8000/docs for interactive Swagger UI
```

### 6. Query via the API

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are UNDPs four strategic objectives?"}'
```

Or use the interactive docs at `http://localhost:8000/docs`.

### 7. CLI mode (no server)

```bash
python -m app.agent
# Type questions directly in the terminal
```

### 8. Run with Docker (optional)

```bash
docker compose up --build      # starts the API on http://localhost:8000
# Then trigger ingestion once the container is up:
curl -X POST http://localhost:8000/ingest
```

The `data/`, `chroma_db/`, and the HuggingFace model cache are mounted as volumes so they persist across restarts.

---

## Development

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q        # run the test suite (no API key or network required)
ruff check .     # lint
```

CI runs lint + tests on every push and PR via GitHub Actions (`.github/workflows/ci.yml`).

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Check if vector store is ready |
| `POST` | `/ingest` | Load PDFs and build vector store (async) |
| `POST` | `/query` | Ask a question, get answer + sources |
| `GET` | `/docs` | Interactive Swagger UI |

**Example response from `/query`:**
```json
{
  "question": "What does UNDP's Sustainable Finance Hub do?",
  "answer": "UNDP's Sustainable Finance Hub supports partners in promoting financing for the SDGs by mobilizing, aligning, and deploying finance at scale for national priorities...",
  "sources": ["data/undp_strategic_plan.pdf"]
}
```

---

## Notebook

`notebooks/rag_walkthrough.ipynb` walks through the full pipeline step-by-step — ideal for understanding each stage or presenting as a demo. Works in Jupyter or Google Colab.

---

## Extending This Project

This is intentionally a lean, readable foundation. Possible extensions:

- **Multi-agent workflow (LangGraph):** Add a planning agent that decomposes complex questions into sub-queries before retrieval
- **Web ingestion:** Replace the PDF loader with a web scraper to index live UNDP pages
- **Evaluation:** Add RAGAS scoring to measure retrieval faithfulness and answer relevance
- **Streaming:** Add `StreamingResponse` to FastAPI for real-time token-by-token output

---

## Project Structure

```
undp-sdg-rag-agent/
├── app/
│   ├── __init__.py       # Package marker
│   ├── config.py         # Central config + .env loading (root-relative paths)
│   ├── agent.py          # Core RAG logic (ingest + query)
│   └── api.py            # FastAPI REST wrapper
├── tests/
│   ├── test_agent.py     # Unit tests for RAG logic
│   └── test_api.py       # API tests (FastAPI TestClient)
├── data/                 # Drop your PDFs here (gitignored)
├── chroma_db/            # Persisted vector store (gitignored)
├── notebooks/
│   └── rag_walkthrough.ipynb   # Step-by-step demo notebook
├── .github/workflows/ci.yml    # Lint + test pipeline
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── pyproject.toml        # pytest + ruff config
├── .env.example
├── .gitignore
└── README.md
```

---

## Motivation

Built to demonstrate practical Agentic AI skills relevant to UNDP ICPSD's [SDG AI Lab](https://www.undp.org/istanbul) work on autonomous systems for sustainable development — specifically the use of RAG pipelines to make development knowledge bases queryable by AI agents.

---

## License

MIT
