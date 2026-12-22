"""Build the index: load -> chunk -> embed -> save.

    python ingest.py                       # neural embeddings (MiniLM)
    python ingest.py --embedder tfidf      # keyword baseline, no download
    python ingest.py --chunk-size 150 --overlap 30
"""
import argparse
import time

from rag.chunk import chunk_pages
from rag.embed import MiniLMEmbedder, TfidfEmbedder
from rag.load import load_documents
from rag.store import VectorStore


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data", help="folder with your PDFs / .txt / .md files")
    p.add_argument("--index", default="index", help="where to save the index")
    p.add_argument("--embedder", choices=["minilm", "tfidf"], default="minilm")
    p.add_argument("--chunk-size", type=int, default=300, help="words per chunk")
    p.add_argument("--overlap", type=int, default=50, help="words shared by neighbouring chunks")
    args = p.parse_args()

    t0 = time.time()
    pages = load_documents(args.data)
    print(f"1. Loaded {len(pages)} pages from {len({pg['source'] for pg in pages})} files")

    chunks = chunk_pages(pages, args.chunk_size, args.overlap)
    print(f"2. Split into {len(chunks)} chunks of up to {args.chunk_size} words")
    print(f"   Example chunk #0 ({chunks[0]['source']} p{chunks[0]['page']}):")
    print("   " + chunks[0]["text"][:200].replace("\n", " ") + "...")

    embedder = TfidfEmbedder() if args.embedder == "tfidf" else MiniLMEmbedder()
    texts = [c["text"] for c in chunks]
    vectors = embedder.fit(texts).embed(texts)
    print(f"3. Embedded with {embedder.name}: matrix shape {vectors.shape} (chunks x dimensions)")

    VectorStore(vectors, chunks, embedder).save(args.index)
    print(f"4. Saved index to ./{args.index}/  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
