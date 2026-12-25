"""Find the jobs that fit your profile.

    python match.py                   # Task 9: the top 20 jobs, scored by Gemini
    python match.py --show-query      # Task 7: print the search query
    python match.py --no-llm          # Task 8: print the top 20 jobs, no AI call
    python match.py --no-llm --no-fresh   # the same, without the boost for new listings

Task 7: turn profile.md + prefs.json into one short search query. The whole
profile is too long and too varied to be a good query.
Task 8: filter the job index and search it two ways (see rag/search.py).
Task 9: let Gemini score the top 20 against the profile (see rag/rerank.py).
"""

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

from rag.jobs import find_skills
from rag.rerank import MODEL, rerank
from rag.search import hybrid_search

TOP = 20                  # jobs shown, and sent to the AI in Task 9
MAX_SKILLS = 15
HALF_LIFE_YEARS = 2       # work that ended 2 years ago counts half as much as work today
EXPERIENCE_WEIGHT = 3     # a skill used in a job counts as much as in 3 projects
PROJECT_WEIGHT = 1
LISTED_WEIGHT = 0.5       # only named in the Skills section, with no work to back it up
UNDATED_WEIGHT = 0.5      # an item with no dates

DATES_RE = re.compile(r"\((\d{4}-\d{2})(?: to (\d{4}-\d{2}|Present))?\)")


# ---------- read the inputs ----------

def load_prefs(path: str = "prefs.json") -> dict:
    p = Path(path)
    prefs = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    if not prefs.get("roles"):
        raise SystemExit(f'Add the job titles you want to {p}, e.g. "roles": ["Backend Engineer"]')
    return prefs


def load_profile(path: str = "profile.md") -> str:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found. Run: python -m rag.profile")
    return p.read_text(encoding="utf-8")


def split_sections(profile: str) -> dict[str, str]:
    """{'Experience': '...', 'Projects': '...', ...} from the '## ' headings."""
    parts = re.split(r"^## (.+)$", profile, flags=re.MULTILINE)
    return {name.strip(): body for name, body in zip(parts[1::2], parts[2::2])}


def split_items(section: str) -> list[dict]:
    """One dict per '- [E1] ...' item: its text, start and end month ('YYYY-MM' or None)."""
    items = []
    for text in re.split(r"^(?=- \[[A-Z]+\d+\])", section, flags=re.MULTILINE):
        if not text.startswith("- ["):
            continue
        dates = DATES_RE.search(text.splitlines()[0])
        start = dates[1] if dates else None
        end = (dates[2] or dates[1]) if dates else None
        if end == "Present":
            end = date.today().strftime("%Y-%m")
        items.append({"text": text, "start": start, "end": end})
    return items


# ---------- Task 7: the query ----------

def _month_number(month: str) -> int:
    year, mon = month.split("-")
    return int(year) * 12 + int(mon)


def _recency(end: str | None) -> float:
    """1.0 for work that ended this month, 0.5 after HALF_LIFE_YEARS, 0.25 after twice that."""
    if not end:
        return UNDATED_WEIGHT
    today = date.today()
    age_years = max(0, today.year * 12 + today.month - _month_number(end)) / 12
    return 0.5 ** (age_years / HALF_LIFE_YEARS)


def rank_skills(profile: str) -> list[tuple[str, float]]:
    """Every skill in the profile with a score, strongest first.
    Each job or project that uses a skill adds points; recent work adds more."""
    sections = split_sections(profile)
    scores: dict[str, float] = {}
    for name, weight in (("Experience", EXPERIENCE_WEIGHT), ("Projects", PROJECT_WEIGHT)):
        for item in split_items(sections.get(name, "")):
            for skill in find_skills(item["text"]):
                scores[skill] = scores.get(skill, 0) + weight * _recency(item["end"])
    for skill in find_skills(sections.get("Skills", "")):
        scores[skill] = scores.get(skill, 0) + LISTED_WEIGHT
    return sorted(scores.items(), key=lambda pair: -pair[1])


def years_of_experience(profile: str) -> int:
    """Whole years worked. Months are kept in a set, so overlapping jobs count once."""
    months: set[int] = set()
    for item in split_items(split_sections(profile).get("Experience", "")):
        if item["start"]:
            months.update(range(_month_number(item["start"]), _month_number(item["end"]) + 1))
    return len(months) // 12


def build_query(profile: str, prefs: dict) -> str:
    """'Backend Engineer, Java Developer. 3 years of experience. Java, Spring Boot, ...'"""
    skills = [skill for skill, _ in rank_skills(profile)[:MAX_SKILLS]]
    years = years_of_experience(profile)
    parts = [", ".join(prefs["roles"])]
    if years:
        parts.append(f"{years} year{'s' if years != 1 else ''} of experience")
    parts.append(", ".join(skills))
    return ". ".join(p for p in parts if p) + "."


# ---------- Task 8: show the results ----------

def print_results(jobs: list[dict]) -> None:
    print("\n  #  vector  keyword   score  job")
    for i, job in enumerate(jobs, 1):
        vector, keyword = job["vector_rank"] or "-", job["keyword_rank"] or "-"
        print(f"{i:3}  {vector:>6}  {keyword:>7}  {job['score']:.4f}  {job['title']} at {job['company']}")
        low, high = job["min_years"], job["max_years"]
        years = "years not given" if low is None else f"{low}+ years" if high is None else f"{low}-{high} years"
        age = "date unknown" if job["age_days"] is None else f"{job['age_days']} days old"
        print(f"{'':29}{job['location']} | {years} | {age}")
        print(f"{'':29}{job['url']}")


# ---------- Task 9: show the scored jobs ----------

def print_matches(jobs: list[dict]) -> None:
    for i, job in enumerate(jobs, 1):
        fit = job["fit"]
        score = f"{fit['fit_score']}/100" if fit else "not scored"
        print(f"\n{i:3}. [{score}] {job['title']} at {job['company']} ({job['location']})")
        if fit:
            for reason in fit["reasons"]:
                print(f"       - {reason}")
            print(f"       Missing: {', '.join(fit['missing_skills']) or 'nothing'}")
            if fit["dropped"]:
                print(f"       ({len(fit['dropped'])} wrong claims removed, see output/matches.json)")
        print(f"       Apply: {job['url']}")


# ---------- main ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Match your profile against the job index")
    parser.add_argument("--profile", default="profile.md")
    parser.add_argument("--prefs", default="prefs.json")
    parser.add_argument("--show-query", action="store_true", help="print the search query and stop")
    parser.add_argument("--no-llm", action="store_true", help="search only, without the AI rerank")
    parser.add_argument("--model", default=MODEL, help="Gemini model used for scoring")
    parser.add_argument("--no-fresh", action="store_true", help="don't boost new listings")
    args = parser.parse_args()
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")   # odd characters in a title must not crash a Windows terminal

    profile, prefs = load_profile(args.profile), load_prefs(args.prefs)
    if args.show_query:
        print(build_query(profile, prefs))
        print("\nSkill scores:")
        for i, (skill, score) in enumerate(rank_skills(profile), 1):
            print(f"  {i:2}. {skill:22} {score:.2f}{'' if i <= MAX_SKILLS else '   (not in the query)'}")
        return

    query = build_query(profile, prefs)
    print(f"Query: {query}\n")
    results = hybrid_search(query, prefs, fresh=not args.no_fresh)
    if not results:
        raise SystemExit("No listing passed the filters. Loosen cities, years or max_age_days in prefs.json.")
    if args.no_llm:
        print_results(results[:TOP])
    else:
        print_matches(rerank(results[:TOP], profile, prefs, args.model))


if __name__ == "__main__":
    main()
