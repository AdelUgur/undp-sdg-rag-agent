"""
Centralized configuration.

Loads environment variables from a project-root .env file (via python-dotenv)
and resolves all paths relative to the project root so the app behaves the same
no matter which directory it is launched from.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Project root = the directory that contains the `app/` package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load .env from the project root (no-op if the file is absent).
load_dotenv(PROJECT_ROOT / ".env")

# ── Paths (root-relative, CWD-independent) ──────────────────────────────────
CHROMA_DIR = os.getenv("CHROMA_DIR", str(PROJECT_ROOT / "chroma_db"))
DATA_DIR = os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))

# ── Models ──────────────────────────────────────────────────────────────────
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3-8b-8192")

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# ── Retrieval ─────────────────────────────────────────────────────────────────
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "4"))
RETRIEVAL_FETCH_K = int(os.getenv("RETRIEVAL_FETCH_K", "10"))

# ── Secrets ───────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
