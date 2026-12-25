"""Task 5: fetch job listings from official job-board APIs that need no key.

Sources: Greenhouse, Lever and Ashby company boards. The boards to fetch are
listed in prefs.json:

    {"max_age_days": 30,
     "watched": [{"platform": "greenhouse", "board": "stripe"},
                 {"platform": "lever", "board": "...", "company": "Nice Name"}]}

The board name is in the company's careers page address:
    job-boards.greenhouse.io/<board>   jobs.lever.co/<board>   jobs.ashbyhq.com/<board>
"company" is optional; without it the board name is used.
"max_age_days" is optional: listings posted longer ago than this are not saved.

Every listing is saved in one shared format, one JSON object per line, to
data/jobs/jobs.jsonl:
    id, source, title, company, location, remote, posted_at, url, description

The description is kept as the API returns it (often HTML). Cleaning is Task 6.

    python scripts/fetch_jobs.py
    python scripts/fetch_jobs.py --prefs prefs.json --out data/jobs/jobs.jsonl
"""

import argparse
import html
import json
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 30
REMOTE_WORDS = ("remote", "work from home", "wfh", "anywhere")


# ---------- shared helpers ----------

def _date(value) -> str | None:
    """Any API date -> 'YYYY-MM-DD'. Handles ISO strings and epoch milliseconds (Lever)."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).strftime("%Y-%m-%d")
    except ValueError:
        return str(value)[:10]


def _is_remote(*texts) -> bool:
    joined = " ".join(t for t in texts if t).lower()
    return any(w in joined for w in REMOTE_WORDS)


def _job(source, board, company, raw_id, title, location, remote, posted_at, url, description) -> dict:
    """The one shared format every source is mapped into."""
    return {
        "id": f"{source}:{board}:{raw_id}",      # unique across sources and boards
        "source": source,
        "title": (title or "").strip(),
        "company": company,
        "location": (location or "").strip(),
        "remote": bool(remote),
        "posted_at": posted_at,
        "url": url or "",
        "description": description or "",
    }


def _get(url: str, params: dict | None = None):
    response = requests.get(url, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


# ---------- one function per source ----------

def fetch_greenhouse(board: str, company: str | None) -> list[dict]:
    if not company:                              # the board info holds the company's display name
        try:
            company = _get(f"https://boards-api.greenhouse.io/v1/boards/{board}").get("name")
        except requests.RequestException:
            pass
    company = company or board
    data = _get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs", {"content": "true"})
    jobs = []
    for j in data.get("jobs", []):
        location = (j.get("location") or {}).get("name", "")
        jobs.append(_job(
            "greenhouse", board, company, j["id"], j.get("title"), location,
            _is_remote(location, j.get("title")),
            _date(j.get("first_published") or j.get("updated_at")),
            j.get("absolute_url"),
            html.unescape(j.get("content") or ""),   # Greenhouse escapes its HTML: &lt;p&gt;
        ))
    return jobs


def fetch_lever(board: str, company: str | None) -> list[dict]:
    company = company or board
    data = _get(f"https://api.lever.co/v0/postings/{board}", {"mode": "json"})
    jobs = []
    for j in data:
        cat = j.get("categories") or {}
        location = cat.get("location") or ", ".join(cat.get("allLocations") or [])
        # The requirements are in "lists" (e.g. "What you'll need"), not in "description".
        parts = [j.get("description") or ""]
        for block in j.get("lists") or []:
            parts.append(f"<h3>{block.get('text', '')}</h3><ul>{block.get('content', '')}</ul>")
        parts.append(j.get("additional") or "")
        jobs.append(_job(
            "lever", board, company, j["id"], j.get("text"), location,
            j.get("workplaceType") == "remote" or _is_remote(location, j.get("text")),
            _date(j.get("createdAt")),
            j.get("hostedUrl"),
            "\n".join(p for p in parts if p),
        ))
    return jobs


def fetch_ashby(board: str, company: str | None) -> list[dict]:
    company = company or board
    data = _get(f"https://api.ashbyhq.com/posting-api/job-board/{board}")
    jobs = []
    for j in data.get("jobs", []):
        if j.get("isListed") is False:
            continue
        others = [x.get("location", "") for x in j.get("secondaryLocations") or []]
        location = ", ".join(x for x in [j.get("location", "")] + others if x)
        jobs.append(_job(
            "ashby", board, company, j["id"], j.get("title"), location,
            j.get("isRemote") or str(j.get("workplaceType", "")).lower() == "remote"
            or _is_remote(location, j.get("title")),
            _date(j.get("publishedAt")),
            j.get("jobUrl") or j.get("applyUrl"),
            j.get("descriptionHtml") or j.get("descriptionPlain") or "",
        ))
    return jobs


FETCHERS = {"greenhouse": fetch_greenhouse, "lever": fetch_lever, "ashby": fetch_ashby}


# ---------- main ----------

def load_prefs(prefs_path: Path) -> dict:
    if not prefs_path.exists():
        raise SystemExit(
            f"{prefs_path} not found. Create it with the boards to fetch, for example:\n"
            '{"watched": [{"platform": "greenhouse", "board": "<board>"},\n'
            '             {"platform": "lever", "board": "<board>"},\n'
            '             {"platform": "ashby", "board": "<board>"}]}')
    prefs = json.loads(prefs_path.read_text(encoding="utf-8"))
    if not prefs.get("watched"):
        raise SystemExit(f'{prefs_path} has no "watched" boards.')
    return prefs


def drop_old(jobs: list[dict], max_age_days: int | None) -> list[dict]:
    """Keep listings posted in the last max_age_days. A listing with no date is kept."""
    if not max_age_days:
        return jobs
    cutoff = (date.today() - timedelta(days=max_age_days)).isoformat()
    kept = [j for j in jobs if not j["posted_at"] or j["posted_at"] >= cutoff]
    print(f"\nDropped {len(jobs) - len(kept)} listings posted before {cutoff} (max_age_days={max_age_days})")
    return kept


def fetch_all(watched: list[dict]) -> list[dict]:
    jobs, seen = [], set()
    for w in watched:
        platform = str(w.get("platform", "")).lower()
        board = w.get("board", "")
        fetch = FETCHERS.get(platform)
        if not fetch or not board:
            print(f"  skip {w}: platform must be one of {', '.join(FETCHERS)}, with a board")
            continue
        try:
            found = fetch(board, w.get("company"))
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else "?"
            hint = " (wrong board name?)" if code == 404 else ""
            print(f"  {platform}/{board}: HTTP {code}{hint}, skipping")
            continue
        except (requests.RequestException, ValueError) as e:   # network error or bad JSON
            print(f"  {platform}/{board}: failed ({e.__class__.__name__}), skipping")
            continue
        new = [j for j in found if j["id"] not in seen]
        seen.update(j["id"] for j in new)
        jobs += new
        print(f"  {platform}/{board}: {len(found)} listings")
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch job listings from Greenhouse, Lever and Ashby boards")
    parser.add_argument("--prefs", default=str(ROOT / "prefs.json"))
    parser.add_argument("--out", default=str(ROOT / "data" / "jobs" / "jobs.jsonl"))
    args = parser.parse_args()

    prefs = load_prefs(Path(args.prefs))
    jobs = drop_old(fetch_all(prefs["watched"]), prefs.get("max_age_days"))
    if not jobs:
        raise SystemExit("No listings to save; the old file (if any) was left as it was.")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    tmp.replace(out)                              # a failed run never leaves a half-written file

    by_source = Counter(j["source"] for j in jobs)
    print(f"\nWrote {len(jobs)} listings to {out}")
    print("By source:", ", ".join(f"{s} {n}" for s, n in by_source.items()))
    if len(by_source) < 2:
        print("Task 5 wants at least 2 sources: add a board from another platform to prefs.json.")


if __name__ == "__main__":
    main()
