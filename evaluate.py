"""STEP 6: Evaluate.

RAG fails in two different places, so we score them separately:

1. Retrieval hit rate - did one of the top-k chunks come from the right
   document AND contain the expected keyword? If not, the LLM never had
   a chance. Fix with chunk size, overlap, embedder, k.
2. Answer accuracy - does the final answer contain the expected keyword?
   If retrieval hit but the answer missed, fix the prompt or model.

The last question ("capital of France") is not in the documents: a good
RAG system should say it doesn't know instead of answering from memory.

Change ONE thing at a time, re-run, and compare:

    python evaluate.py --no-llm                  # retrieval only, free
    python evaluate.py                           # retrieval + answers
"""
import argparse
import json

from rag.generate import answer
from rag.store import VectorStore


def contains_any(text: str, keywords: list[str]) -> bool:
    t = text.lower().replace("\u2019", "'")
    return any(k.lower() in t for k in keywords)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", default="index")
    p.add_argument("--questions", default="eval/questions.json")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--no-llm", action="store_true")
    args = p.parse_args()

    store = VectorStore.load(args.index)
    questions = json.load(open(args.questions, encoding="utf-8"))
    retrieval_hits = answer_hits = scored = 0

    for q in questions:
        hits = store.search(q["question"], k=args.k)
        if q["source"]:
            scored += 1
            ok = any(h["source"] == q["source"] and contains_any(h["text"], q["keywords"]) for h in hits)
            retrieval_hits += ok
            r_mark = "HIT " if ok else "MISS"
        else:
            r_mark = " -- "  # unanswerable question, nothing to retrieve

        line = f"[retrieval {r_mark}]"
        if not args.no_llm:
            reply = answer(q["question"], hits)
            a_ok = contains_any(reply, q["keywords"])
            answer_hits += a_ok
            line += f" [answer {'OK  ' if a_ok else 'FAIL'}]"
        print(f"{line} {q['question']}")

    print(f"\nRetrieval hit rate: {retrieval_hits}/{scored} = {retrieval_hits / scored:.0%}  (k={args.k})")
    if not args.no_llm:
        print(f"Answer accuracy:    {answer_hits}/{len(questions)} = {answer_hits / len(questions):.0%}")


if __name__ == "__main__":
    main()
