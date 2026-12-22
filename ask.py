"""Ask a question: search the index, then (optionally) ask Claude.

    python ask.py "How does login work?"
    python ask.py "How does login work?" --k 6 --show-prompt
    python ask.py "How does login work?" --no-llm      # retrieval only, no API key needed
    python ask.py                                       # interactive mode
"""
import argparse

from rag.generate import answer, build_prompt
from rag.store import VectorStore


def run(store, question, k, no_llm, show_prompt):
    hits = store.search(question, k=k)
    print(f"\nTop {k} chunks:")
    for i, h in enumerate(hits, start=1):
        preview = h["text"][:110].replace("\n", " ")
        print(f"  [{i}] score={h['score']:.3f}  {h['source']} p{h['page']}  | {preview}...")
    if show_prompt:
        print("\n----- prompt sent to the model -----\n" + build_prompt(question, hits) + "\n-----")
    if not no_llm:
        print("\nAnswer:\n" + answer(question, hits))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?")
    p.add_argument("--index", default="index")
    p.add_argument("--k", type=int, default=4, help="how many chunks to retrieve")
    p.add_argument("--no-llm", action="store_true", help="only show retrieved chunks")
    p.add_argument("--show-prompt", action="store_true", help="print the full prompt")
    args = p.parse_args()

    store = VectorStore.load(args.index)
    if args.question:
        run(store, args.question, args.k, args.no_llm, args.show_prompt)
        return
    print("Ask a question (empty line to quit).")
    while q := input("\n> ").strip():
        run(store, q, args.k, args.no_llm, args.show_prompt)


if __name__ == "__main__":
    main()
