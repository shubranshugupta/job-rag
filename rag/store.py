"""STEP 4: Store and search.

The "vector database" here is a NumPy matrix (one row per chunk) saved to
disk next to a JSON file with the chunk texts. Searching is:

    scores = all_vectors @ query_vector   # cosine similarity, vectors are unit length
    best   = top k scores

That is exactly what Chroma, pgvector or Pinecone do, just with indexes
that stay fast at millions of rows. Swap this file out when you scale.
"""
import json
from pathlib import Path

import numpy as np

from .embed import MiniLMEmbedder, TfidfEmbedder


class VectorStore:
    def __init__(self, vectors: np.ndarray, chunks: list[dict], embedder):
        self.vectors = vectors
        self.chunks = chunks
        self.embedder = embedder

    def search(self, query: str, k: int = 4) -> list[dict]:
        query_vec = self.embedder.embed([query])[0]
        scores = self.vectors @ query_vec
        top = np.argsort(-scores)[:k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in top]

    def save(self, folder: str) -> None:
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors)
        (out / "chunks.json").write_text(json.dumps(self.chunks, indent=1), encoding="utf-8")
        meta = {"embedder": self.embedder.name}
        if isinstance(self.embedder, TfidfEmbedder):
            (out / "tfidf.json").write_text(self.embedder.to_json(), encoding="utf-8")
        (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, folder: str) -> "VectorStore":
        path = Path(folder)
        if not (path / "meta.json").exists():
            raise SystemExit(f"No index in '{folder}'. Run: python -m rag.jobs")
        meta = json.loads((path / "meta.json").read_text())
        if meta["embedder"] == "tfidf":
            embedder = TfidfEmbedder.from_json((path / "tfidf.json").read_text())
        else:
            embedder = MiniLMEmbedder()
        vectors = np.load(path / "vectors.npy")
        chunks = json.loads((path / "chunks.json").read_text(encoding="utf-8"))
        return cls(vectors, chunks, embedder)
