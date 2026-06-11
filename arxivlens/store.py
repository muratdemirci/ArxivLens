"""Step 4 — persist and query vectors with ChromaDB.

ChromaDB is a local vector database. We store each chunk together with its
embedding and metadata (which paper it came from) so retrieval can return
cited sources.
"""

import chromadb

from .config import CHROMA_DIR, COLLECTION_NAME, TOP_K
from .chunk import chunk_text
from .embed import embed_texts, embed_query
from .fetch import Paper


def _collection():
    """Open (or create) the persistent Chroma collection."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},  # cosine similarity for text
    )


def index_papers(papers: list[Paper]) -> int:
    """Chunk, embed and store a list of papers. Returns chunks added."""
    collection = _collection()

    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []

    for paper in papers:
        for i, chunk in enumerate(chunk_text(paper.text)):
            ids.append(f"{paper.arxiv_id}:{i}")
            documents.append(chunk)
            metadatas.append(
                {
                    "arxiv_id": paper.arxiv_id,
                    "title": paper.title,
                    "authors": paper.authors,
                    "url": paper.url,
                    "published": paper.published,
                }
            )

    if not documents:
        return 0

    embeddings = embed_texts(documents)
    collection.upsert(
        ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas
    )
    return len(documents)


def query(question: str, top_k: int = TOP_K) -> list[dict]:
    """Return the `top_k` most relevant chunks for a question.

    Each result has the chunk text plus its source metadata.
    """
    collection = _collection()
    q_vec = embed_query(question)
    res = collection.query(query_embeddings=[q_vec], n_results=top_k)

    hits: list[dict] = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({"text": doc, "meta": meta, "distance": dist})
    return hits


def count() -> int:
    """How many chunks are currently indexed."""
    return _collection().count()


def all_papers() -> list[dict]:
    """Return unique indexed papers (one entry per arxiv_id) with metadata.

    Useful for evaluation, where we sample known papers and check whether
    retrieval can find them again.
    """
    collection = _collection()
    res = collection.get()  # all chunks
    seen: dict[str, dict] = {}
    for meta in res["metadatas"]:
        seen.setdefault(meta["arxiv_id"], meta)
    return list(seen.values())
