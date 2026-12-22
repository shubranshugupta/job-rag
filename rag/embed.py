"""STEP 3: Embed.

An embedding turns text into a vector (a list of numbers) so that texts
with similar meaning end up close together. Two options:

* "minilm" - sentence-transformers all-MiniLM-L6-v2. A real neural
  embedding model (384 dimensions). It understands that "sign in" and
  "login" mean the same thing. Downloads ~90 MB the first time.
* "tfidf"  - a classic keyword-weighting method written by hand below
  in ~30 lines of NumPy. No download, no GPU. It only matches words that
  literally appear, which makes it a good baseline to compare against.

Both return vectors normalised to length 1, so cosine similarity is just
a dot product (see store.py).
"""
import json
import math
import re
from collections import Counter

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


def normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, vocab: dict[str, int] | None = None, idf: list[float] | None = None):
        self.vocab = vocab or {}
        self.idf = np.array(idf or [], dtype=np.float32)

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        doc_freq = Counter()
        for text in texts:
            doc_freq.update(set(tokenize(text)))
        self.vocab = {word: i for i, word in enumerate(sorted(doc_freq))}
        n = len(texts)
        # Rare words get a high weight, common words ("the") a low one.
        self.idf = np.array(
            [math.log((1 + n) / (1 + doc_freq[w])) + 1 for w in sorted(doc_freq)],
            dtype=np.float32,
        )
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for row, text in enumerate(texts):
            for word, count in Counter(tokenize(text)).items():
                col = self.vocab.get(word)
                if col is not None:
                    vectors[row, col] = (1 + math.log(count)) * self.idf[col]
        return normalize(vectors)

    def to_json(self) -> str:
        return json.dumps({"vocab": self.vocab, "idf": self.idf.tolist()})

    @classmethod
    def from_json(cls, data: str) -> "TfidfEmbedder":
        d = json.loads(data)
        return cls(d["vocab"], d["idf"])


class MiniLMEmbedder:
    name = "minilm"
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        from sentence_transformers import SentenceTransformer  # heavy import, load lazily
        self.model = SentenceTransformer(self.model_name)

    def fit(self, texts: list[str]) -> "MiniLMEmbedder":
        return self  # pretrained, nothing to fit

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=32, show_progress_bar=len(texts) > 64)
        return normalize(np.asarray(vectors, dtype=np.float32))
