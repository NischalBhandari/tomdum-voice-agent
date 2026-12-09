"""Shared settings and helpers for the indexer and the search API."""
import os
from pathlib import Path

import requests

HERE = Path(__file__).parent


def load_env(path: Path = HERE / ".env") -> None:
    """Read KEY=value lines from .env into os.environ (no extra library needed)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_env()
DB_URL = os.environ.get("TOMDUM_SEARCH_DB", "postgresql://tomdum_search@localhost:5432/tomdum")
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MODEL = os.environ.get("EMBED_MODEL", "bge-m3")
SITE_URL = os.environ.get("SITE_URL", "https://tomdum.com").rstrip("/")
API_KEY = os.environ.get("SEARCH_API_KEY", "")


def embed(texts: list[str]) -> list[list[float]]:
    """Ask Ollama to turn each text into a vector (a list of 1024 numbers for bge-m3)."""
    r = requests.post(f"{OLLAMA}/api/embed", json={"model": MODEL, "input": texts}, timeout=600)
    r.raise_for_status()
    return r.json()["embeddings"]


def to_pgvector(vec: list[float]) -> str:
    """pgvector accepts vectors written as text: '[0.12,-0.03,...]'."""
    return "[" + ",".join(f"{x:.6f}" for x in vec) + "]"
