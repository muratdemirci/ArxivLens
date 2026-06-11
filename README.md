# 🔬 ArxivLens

![ArxivLens](thumbnail.png)

> Your local AI research assistant. Ask questions about academic papers and get **cited, source-backed answers** — fully offline, powered by [Ollama](https://ollama.com).

ArxivLens fetches papers from [arXiv](https://arxiv.org), indexes them in a local
vector database, and answers your questions using **Retrieval-Augmented
Generation (RAG)**. Every answer is grounded in real papers and cites its
sources, so the model can't make things up.

No API keys. No cloud. No cost. Everything runs on your machine.

## Why this exists

LLMs don't know about the latest research, and they hallucinate when asked about
things outside their training data. RAG solves both: instead of trusting the
model's memory, ArxivLens **retrieves the relevant papers first** and asks the
model to answer *only* from them, with citations.

## How it works

```
  arXiv API → chunk → embed → ChromaDB (vector store)
                                   │
  your question → embed → similarity search ──┘
                              │
                  [relevant chunks + question] → LLM → cited answer
```

| Stage | What happens | Tool |
|-------|--------------|------|
| **Fetch** | Search arXiv, grab titles + abstracts | `arxiv` |
| **Chunk** | Split text into overlapping pieces | custom |
| **Embed** | Turn text into meaning vectors | Ollama `nomic-embed-text` |
| **Store** | Save vectors + paper metadata | ChromaDB |
| **Retrieve** | Find the most relevant chunks | ChromaDB (cosine) |
| **Generate** | Answer grounded in sources | Ollama `qwen2.5:7b` |

## Setup

```bash
# 1. Install Ollama (https://ollama.com) and pull the models
ollama pull nomic-embed-text
ollama pull qwen2.5:7b

# 2. Create a virtual environment and install deps
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

### Web UI

```bash
streamlit run app.py
```

Search a topic in the sidebar to index papers, then ask questions and get
cited answers in the main panel.

### Command line

```bash
# Fetch and index papers on a topic
python -m arxivlens.cli fetch "diffusion models" --max 20

# Ask a question — get a cited answer
python -m arxivlens.cli ask "What are the latest advances in diffusion models?"

# Check how many chunks are indexed
python -m arxivlens.cli status
```

## Evaluation

Measuring quality is what separates a toy from an engineered system. ArxivLens
ships a label-free evaluation harness:

```bash
python -m arxivlens.cli eval --sample 10            # retrieval quality
python -m arxivlens.cli eval --sample 10 --answers  # + answer citation rate
```

- **Retrieval (known-item search):** build a query from each indexed paper's
  title and check whether retrieval finds *that same paper* near the top.
  Reports **Recall@k** and **MRR** — no manual labelling required.
- **Answer quality:** run questions through the full pipeline and measure the
  **citation rate** (do answers stay grounded in sources?).

## Testing

```bash
pytest
```

Unit tests cover the pure logic (chunking, evaluation metrics) and run in
under a second with no network or model required.

## Tech stack

- **Python 3.13**
- **Ollama** — local LLM + embeddings
- **ChromaDB** — local vector database
- **arxiv** — paper retrieval

## License

MIT
