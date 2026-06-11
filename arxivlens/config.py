"""Central configuration for ArxivLens.

All tunable settings live here so the rest of the code stays clean and
experiments (different models, chunk sizes, etc.) are easy.
"""

from pathlib import Path

# --- Paths ---
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CHROMA_DIR = DATA_DIR / "chroma"  # where the vector DB persists to disk

# --- Ollama models (run fully local, no API key) ---
EMBED_MODEL = "nomic-embed-text"   # turns text into vectors
LLM_MODEL = "qwen2.5:7b"           # generates the final answer

# --- Retrieval / chunking ---
CHUNK_SIZE = 800        # approx. words per chunk
CHUNK_OVERLAP = 150     # words shared between neighbouring chunks
TOP_K = 5               # how many chunks to retrieve per question

# --- Vector DB ---
COLLECTION_NAME = "arxiv_papers"
