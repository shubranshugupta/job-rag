"""Task 8: narrow the job index down to the best few, with no AI call.

  1. filter on metadata: city or remote, years of experience, age, title words
  2. vector search (MiniLM): the same meaning in different words
  3. keyword search (TF-IDF): exact names such as "Kafka"
  4. fuse the two rankings with reciprocal rank fusion (RRF)
  5. give fresh listings a small boost
"""

import re
from datetime import date

import numpy as np

from rag.jobs import INDEX_DIR, TFIDF_DIR, find_cities
from rag.store import VectorStore

PER_METHOD = 100          # results taken from each search
KEEP = 50                 # results kept after fusion
RRF_K = 60                # the usual RRF constant: softens the lead of rank 1 over rank 2
FRESH_BOOST = 0.2         # a listing posted today scores up to 20% higher
FRESH_HALF_LIFE = 14      # days until that boost is halved

INDIA_RE = re.compile(r"\bindia\b", re.IGNORECASE)
REMOTE_WORD_RE = re.compile(r"\bremote\b", re.IGNORECASE)
# Words a location can hold and still mean "remote from any country".
OPEN_REMOTE_RE = re.compile(
    r"\b(?:remote|fully|friendly|first|only|anywhere|global|worldwide|work from home|wfh|apac|asia)\b",
    re.IGNORECASE)


# ---------- 1. filters ----------

def age_days(job: dict) -> int | None:
    if not job["posted_at"]:
        return None
    return max(0, (date.today() - date.fromisoformat(job["posted_at"])).days)


def _open_remote(location: str) -> bool:
    """'Remote' or 'Remote - APAC' is open to India; 'Remote - US' or 'San Francisco' is not."""
    if not OPEN_REMOTE_RE.search(location):
        return False
    return not re.search(r"[^\W\d_]", OPEN_REMOTE_RE.sub("", location))    # no other words left


def location_ok(job: dict, prefs: dict) -> bool:
    wanted = {city for name in prefs.get("cities", []) for city in (find_cities(name) or [name])}
    if not wanted:                              # no cities in prefs.json: any location is fine
        return True
    if wanted & set(job["cities"]):
        return True
    location = job["location"]
    if INDIA_RE.search(location):
        if REMOTE_WORD_RE.search(location):     # "Remote - India"
            return bool(prefs.get("remote"))
        return not job["cities"]                # just "India": the city is unknown, so keep it
    return bool(prefs.get("remote")) and job["remote"] and _open_remote(location)


def years_ok(job: dict, prefs: dict) -> bool:
    """Do the job's range and yours overlap? A job that names no years is kept."""
    if job["min_years"] is None:
        return True
    job_max = job["max_years"] if job["max_years"] is not None else 99
    return job["min_years"] <= prefs.get("max_years", 99) and job_max >= prefs.get("min_years", 0)


def age_ok(job: dict, prefs: dict) -> bool:
    age, limit = age_days(job), prefs.get("max_age_days")
    return not limit or age is None or age <= limit


def title_ok(job: dict, prefs: dict) -> bool:
    """False if the title has a word or phrase from "exclude_titles" (whole words, any case)."""
    return not any(re.search(rf"(?<!\w){re.escape(words)}(?!\w)", job["title"], re.IGNORECASE)
                   for words in prefs.get("exclude_titles", []))


FILTERS = {"location": location_ok, "years": years_ok, "age": age_ok, "title": title_ok}


def filter_jobs(jobs: list[dict], prefs: dict) -> list[int]:
    """Row numbers of the jobs that pass every filter. Prints how many each one leaves."""
    rows = list(range(len(jobs)))
    counts = [f"{len(rows)} listings"]
    for name, passes in FILTERS.items():
        rows = [i for i in rows if passes(jobs[i], prefs)]
        counts.append(f"{len(rows)} after {name}")
    print("Filters: " + " -> ".join(counts))
    return rows


# ---------- 2-5. search and fuse ----------

def _ranks(store: VectorStore, query: str, rows: list[int]) -> dict[int, int]:
    """{row: rank}, best = 1, for the top PER_METHOD of the given rows."""
    scores = store.vectors[rows] @ store.embedder.embed([query])[0]
    order = [i for i in np.argsort(-scores)[:PER_METHOD] if scores[i] > 0]   # 0 = nothing in common
    return {rows[i]: rank for rank, i in enumerate(order, 1)}


def load_stores() -> dict[str, VectorStore]:
    """Both job indexes. They must hold the same jobs in the same order."""
    stores = {"vector": VectorStore.load(INDEX_DIR), "keyword": VectorStore.load(TFIDF_DIR)}
    if [j["id"] for j in stores["vector"].chunks] != [j["id"] for j in stores["keyword"].chunks]:
        raise SystemExit("The two job indexes don't match. Rebuild them: python -m rag.jobs")
    return stores


def hybrid_search(query: str, prefs: dict, fresh: bool = True, filters: bool = True,
                  methods: tuple = ("vector", "keyword"), stores: dict | None = None) -> list[dict]:
    """The best KEEP jobs, each with its vector_rank, keyword_rank and score.
    evaluate.py switches parts off with filters and methods, and loads the stores only once."""
    stores = stores or load_stores()
    jobs = stores["vector"].chunks

    rows = filter_jobs(jobs, prefs) if filters else list(range(len(jobs)))
    if not rows:
        return []
    vector_ranks = _ranks(stores["vector"], query, rows) if "vector" in methods else {}
    keyword_ranks = _ranks(stores["keyword"], query, rows) if "keyword" in methods else {}

    results = []
    for row in vector_ranks.keys() | keyword_ranks.keys():
        job = jobs[row]
        # A job missing from one list gets nothing from that list.
        score = sum(1 / (RRF_K + ranks[row]) for ranks in (vector_ranks, keyword_ranks) if row in ranks)
        age = age_days(job)
        if fresh and age is not None:
            score *= 1 + FRESH_BOOST * 0.5 ** (age / FRESH_HALF_LIFE)
        results.append({**job, "vector_rank": vector_ranks.get(row), "keyword_rank": keyword_ranks.get(row),
                        "score": score, "age_days": age})
    return sorted(results, key=lambda j: (-j["score"], j["id"]))[:KEEP]
