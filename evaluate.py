"""Task 10: measure how good the matching is.

    python evaluate.py --label     # 1. mark jobs as a good fit or not
    python evaluate.py             # 2. precision@10 for every setup

Add --no-llm to either command to leave out the two setups that call Gemini.

precision@10 = how many of a setup's top 10 jobs you labelled a good fit, out of 10.

Step 1 collects the top 10 jobs of every setup and shows them in random order,
without rank, score or setup, so those can't influence you. Labels are saved
after every answer in eval/labels.json. Run it again after changing a setting:
it asks only about jobs you haven't labelled.
Step 2 adds its table to eval/results.md, so you can compare runs.
"""

import argparse
import hashlib
import json
import random
import sys
import textwrap
from datetime import datetime
from pathlib import Path

from google.genai import errors

from match import TOP, build_query, load_prefs, load_profile
from rag.rerank import MODEL, make_client, private_profile, rerank
from rag.search import hybrid_search, load_stores

K = 10
LABELS_FILE = "eval/labels.json"
RESULTS_FILE = "eval/results.md"
AI_QUERY_FILE = "output/ai_query.json"     # comes from your profile, so it stays out of git

QUERY_PROMPT = """Write a search query that finds job listings suited to this candidate.
One line, at most 60 words: job titles first, then years of experience, then the strongest skills.
Use only facts in the profile. Reply with the query only."""


# ---------- files ----------

def load_json(path: str) -> dict:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_json(data: dict, path: str) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(out)


# ---------- the setups ----------

def ai_query(profile: str, prefs: dict, model: str) -> str | None:
    """The search query written by Gemini. Saved, so the same profile is only asked about once."""
    prompt = (f"{QUERY_PROMPT}\n\nRoles the candidate wants: {', '.join(prefs['roles'])}\n\n"
              f"<profile>\n{private_profile(profile)}\n</profile>")
    fingerprint = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:16]
    saved = load_json(AI_QUERY_FILE)
    if saved.get("fingerprint") == fingerprint:
        return saved["query"]
    client = make_client()      # keep it in a variable: an unnamed client is closed before the call
    try:
        response = client.models.generate_content(model=model, contents=prompt)
    except errors.APIError as e:
        print(f"  Gemini error {e.code}: {e.message}")
        return None
    query = " ".join((response.text or "").split())
    if query:
        save_json({"fingerprint": fingerprint, "query": query}, AI_QUERY_FILE)
    return query or None


def run_setups(profile: str, prefs: dict, use_ai: bool, model: str) -> dict[str, list[dict]]:
    """{setup name: its top K jobs}. From 'Hybrid' to 'AI rerank', each row adds one thing."""
    stores = load_stores()
    query = build_query(profile, prefs)
    print(f"Query built by code: {query}")

    def search(q: str = query, **settings) -> list[dict]:
        return hybrid_search(q, prefs, stores=stores, **settings)

    fresh = search()                            # what "python match.py --no-llm" shows
    setups = {
        "Vector only": search(fresh=False, filters=False, methods=("vector",)),
        "Keyword only": search(fresh=False, filters=False, methods=("keyword",)),
        "Hybrid (RRF)": search(fresh=False, filters=False),
        "Hybrid + filters": search(fresh=False),
        "Hybrid + filters + freshness": fresh,
    }
    if use_ai:
        scored = rerank(fresh[:TOP], profile, prefs, model)      # what "python match.py" shows
        if all(job["fit"] for job in scored):
            setups["Hybrid + filters + freshness + AI rerank"] = scored
        else:
            print("  Left out the AI rerank: some jobs weren't scored. Run this again later.")
        written = ai_query(profile, prefs, model)
        if written:
            print(f"Query written by AI: {written}")
            setups["Hybrid + filters + freshness, AI-written query"] = search(written)
        else:
            print("  Left out the AI-written query: Gemini didn't return one. Run this again later.")
    return {name: jobs[:K] for name, jobs in setups.items()}


# ---------- 1. label ----------

def show_job(job: dict, number: int, total: int) -> None:
    low, high = job["min_years"], job["max_years"]
    years = "not given" if low is None else f"{low}+" if high is None else f"{low}-{high}"
    print(f"\n{'-' * 80}\n[{number}/{total}] {job['title']} at {job['company']}")
    print(f"  Location: {job['location']}\n  Years:    {years}\n  Skills:   {', '.join(job['skills']) or '-'}")
    print(f"  Link:     {job['url']}")


def label_jobs(setups: dict[str, list[dict]]) -> None:
    labels = load_json(LABELS_FILE)
    pool = {job["id"]: job for jobs in setups.values() for job in jobs}
    todo = [job for job_id, job in pool.items() if job_id not in labels]
    random.shuffle(todo)
    print(f"\n{len(pool)} different jobs in all the top {K}s, {len(todo)} still to label.")
    print("Would you really apply?  y = yes, n = no, d = show the description, s = skip, q = stop")
    for number, job in enumerate(todo, 1):
        show_job(job, number, len(todo))
        while True:
            try:
                answer = input("  Good fit? [y/n/d/s/q] ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                answer = "q"
            if answer == "d":
                print(textwrap.fill(job["description"], 100, initial_indent="  ", subsequent_indent="  "))
            elif answer in {"y", "n", "s", "q"}:
                break
        if answer == "q":
            break
        if answer != "s":
            labels[job["id"]] = {"good": answer == "y", "title": job["title"], "company": job["company"]}
            save_json(labels, LABELS_FILE)
    print(f"\n{len(labels)} labels in {LABELS_FILE}, {sum(x['good'] for x in labels.values())} of them good.")
    print("Next: python evaluate.py")


# ---------- 2. measure ----------

def precision_at_k(jobs: list[dict], labels: dict) -> tuple[float, int]:
    """(precision@K, how many of the top K have no label). No label counts as not good."""
    top = jobs[:K]
    good = sum(labels[job["id"]]["good"] for job in top if job["id"] in labels)
    return good / K, sum(job["id"] not in labels for job in top)


def report(setups: dict[str, list[dict]]) -> None:
    labels = load_json(LABELS_FILE)
    if not labels:
        raise SystemExit("No labels yet. Run: python evaluate.py --label")
    lines = [f"| Setup | Precision@{K} | Not labelled |", "|---|---|---|"]
    missing = 0
    for name, jobs in setups.items():
        precision, unlabelled = precision_at_k(jobs, labels)
        missing += unlabelled
        lines.append(f"| {name} | {precision:.2f}{' or more' if unlabelled else ''} | {unlabelled} |")
    table = "\n".join(lines)
    good = sum(x["good"] for x in labels.values())
    print(f"\n{len(labels)} labels, {good} good\n\n{table}\n")
    if missing:
        print("Some jobs have no label, so those rows may be too low. Run: python evaluate.py --label")

    out = Path(RESULTS_FILE)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        f.write(f"## {datetime.now():%Y-%m-%d %H:%M} ({len(labels)} labels, {good} good)\n\n"
                f"Changed: (write the setting you changed)\n\n{table}\n\n")
    print(f"Added to {RESULTS_FILE}. Write there which setting you changed.")


# ---------- main ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Measure precision@10 for each search setup")
    parser.add_argument("--label", action="store_true", help="label jobs as a good fit or not")
    parser.add_argument("--no-llm", action="store_true", help="leave out the setups that call Gemini")
    parser.add_argument("--model", default=MODEL, help="Gemini model")
    parser.add_argument("--profile", default="profile.md")
    parser.add_argument("--prefs", default="prefs.json")
    args = parser.parse_args()
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")       # odd characters in a listing must not crash a Windows terminal

    setups = run_setups(load_profile(args.profile), load_prefs(args.prefs), not args.no_llm, args.model)
    if args.label:
        label_jobs(setups)
    else:
        report(setups)


if __name__ == "__main__":
    main()
