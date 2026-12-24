from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INDEX_DIR = DATA_DIR / "index"
CACHE_DIR = DATA_DIR / "cache"
EVAL_DIR = DATA_DIR / "eval"
DEMO_CHUNKS = DATA_DIR / "demo" / "chunks.json"
DEMO_EVAL = DATA_DIR / "demo" / "eval.json"
DEMO_QUESTIONS = DATA_DIR / "demo" / "questions.json"
WEB_DIR = ROOT / "web"

for path in (DATA_DIR, RAW_DIR, INDEX_DIR, CACHE_DIR, EVAL_DIR):
    path.mkdir(parents=True, exist_ok=True)

SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT",
    "FinRAG/0.1 (personal research project; finrag.local@example.com)",
)
SEC_RATE_LIMIT_SECONDS = 0.15

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "16384"))
OLLAMA_PREVIOUS_NUM_CTX = int(os.getenv("OLLAMA_PREVIOUS_NUM_CTX", "2048"))

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
QUESTION_RULES = os.getenv("FINRAG_QUESTION_RULES", "").strip().lower() in {"1", "true", "yes", "on"}
TOP_K_RETRIEVE = 40
TOP_K_RERANK = 8
CHUNK_TARGET_CHARS = 1400
CHUNK_OVERLAP_CHARS = 180
