"""Task 4: build one profile document.

Merges every record from Tasks 1-3 (LinkedIn, resume, brag, other, GitHub) into
profile.md. Part B turns it into a search query (Task 7) and sends it whole to
the AI when scoring matches (Task 9).

    python -m rag.profile              # writes profile.md
    python -m rag.profile --force      # overwrite an existing profile.md

What it does, following the Task 4 hints:
  1. Groups records into sections: Header, Summary, Experience, Projects, Skills,
     Education, Certifications, Achievements, Other.
  2. Gives every item a short ID (E1, P1, ED1, C1, A1, O1) the AI can cite.
  3. Sorts Experience and Projects newest first and keeps their dates
     (GitHub projects use "Last pushed").
  4. Removes duplicates: one job = same company + overlapping dates, one project =
     same name. Only the longer description is kept.
  5. Keeps the first ~150 words of each GitHub README, not the whole README.
  6. Prints the profile's size.

It does NOT decide which source is right when they disagree (two different
numbers, two end dates). Read profile.md and fix those by hand: every later
step trusts it.
"""

import argparse
import re
from datetime import date
from difflib import SequenceMatcher
from pathlib import Path

from rag.load import DATE_RE, _first_date, load_all

GITHUB_FILE = "data/github/github_projects.txt"
README_WORDS = 150
SUMMARY_WORDS = 150
OTHER_WORDS = 200
MIN_LANG_PCT = 5
MAX_TECH = 8
TODAY = date.today().strftime("%Y-%m")

LABEL_RE = re.compile(r"^\[[^\]]*\]\s*")
LINK_RE = re.compile(r"\s*[|–-]?\s*\(?\bLink\b\)?\.?\s*$")
ONGOING_RE = re.compile(r"\b(present|current|now|till date)\b", re.IGNORECASE)
ORG_STOP = {"the", "pvt", "private", "ltd", "limited", "inc", "llc", "corp", "company",
            "technologies", "technology", "solutions", "services", "software", "india"}


# ---------- small helpers ----------

def _key(text: str) -> str:
    """Letters and digits only, lowercase: used to compare names."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _dates(text: str) -> list[str]:
    """Every date in the text as 'YYYY-MM', in order."""
    found = (_first_date(m.group(0)) for m in DATE_RE.finditer(text))
    return [d for d in found if d]


def _strip_dates(text: str) -> str:
    text = ONGOING_RE.sub("", DATE_RE.sub("", text))
    text = re.sub(r"(\s*[|–-]\s*){2,}", " | ", text)          # "a |  –  | b" -> "a | b"
    return re.sub(r"\s{2,}", " ", text).strip(" |–-,")


def _overlap(a_start, a_end, b_start, b_end) -> bool:
    """Do two date ranges overlap? A missing end means 'still going'."""
    if not a_start or not b_start:
        return False
    return a_start <= (b_end or TODAY) and b_start <= (a_end or TODAY)


def _span(start, end, ongoing=False) -> str:
    if start and end and end != start:
        return f"{start} to {end}"
    if start and ongoing:
        return f"{start} to Present"
    return start or end or ""


def _trim_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def _size(lines: list[str]) -> int:
    return sum(len(x) for x in lines)


def _parts(rec: dict) -> tuple[list[str], list[str]]:
    """Split a record's text into (heading lines, bullet texts)."""
    lines = rec["text"].splitlines()
    if lines:
        lines[0] = LABEL_RE.sub("", lines[0])
    head, bullets = [], []
    for raw in lines:
        s = LINK_RE.sub("", raw.strip())
        if not s:
            continue
        if raw.startswith("  - ") and bullets:          # sub-bullet from Task 2
            bullets[-1] += "; " + s[2:]
        elif s[0] in "•➣▪●":
            bullets += [b.strip() for b in re.split(r"[•➣▪●]", s) if b.strip()]
        elif s.startswith(("- ", "* ")):
            bullets.append(s[2:])
        elif bullets:                                    # wrapped line
            bullets[-1] += " " + s
        else:
            head.append(s)
    return head, bullets


def _all_lines(rec: dict) -> list[str]:
    head, bullets = _parts(rec)
    return head + bullets


def _org_in(org: str, text: str) -> bool:
    """Is the company named in this text? 'Oracle Financial Services' vs 'ORACLE (OFSS)'."""
    words = [w for w in re.findall(r"[a-z0-9]+", org.lower()) if w not in ORG_STOP]
    k = _key(text)
    return bool(words) and (_key(org) in k or (len(words[0]) >= 3 and words[0] in k))


def _same_name(a: str, b: str) -> bool:
    """'Authentication System' vs repo 'authentication'."""
    ka, kb = _key(a), _key(b)
    return bool(ka and kb) and (ka == kb or (min(len(ka), len(kb)) >= 6 and (ka in kb or kb in ka)))


# ---------- GitHub (the file from scripts/scrape_github.py) ----------

def load_github(path: str = GITHUB_FILE) -> list[dict]:
    p = Path(path)
    if not p.exists():
        print("No GitHub projects file found, skipping")
        return []
    projects = []
    text = p.read_text(encoding="utf-8")
    for name, body in re.findall(r"=== PROJECT: (.+?) ===\n(.*?)\n=== END PROJECT ===", text, re.DOTALL):
        fields, _, readme = body.partition("README:")
        info = {}
        for line in fields.splitlines():
            k, sep, v = line.partition(":")
            if sep:
                info[k.strip().lower()] = v.strip()
        projects.append({"name": name.strip(), "url": info.get("url", ""),
                         "description": info.get("description", ""), "tech": info.get("tech", ""),
                         "topics": info.get("topics", ""), "created": info.get("created", ""),
                         "pushed": info.get("last pushed", ""), "readme": readme.strip()})
    return projects


def _langs(tech: str) -> list[str]:
    """'Java 66%, TypeScript 28%, HTML 4%' -> ['Java', 'TypeScript']"""
    out = []
    for part in tech.split(","):
        m = re.match(r"\s*(.+?)\s+(\d+)%\s*$", part)
        if m and int(m.group(2)) >= MIN_LANG_PCT:
            out.append(m.group(1))
    return out


def _readme_summary(md: str, n: int = README_WORDS) -> str:
    """First n words of prose: skips headings, code, tables, HTML, images, front matter."""
    md = re.sub(r"<!--.*?-->", "", md.lstrip("\ufeff"), flags=re.DOTALL)
    if md.startswith("---") and md.count("---") >= 2:
        md = md.split("---", 2)[2]
    words, in_code = [], False
    for line in md.splitlines():
        s = line.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s or s.startswith(("#", "<", "|", "![", "[![", ">")) or re.fullmatch(r"[-=*_\s]+", s):
            continue
        s = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", s)        # [text](url) -> text
        words += s.replace("`", "").replace("**", "").split()
        if len(words) > n:
            break
    return _trim_words(" ".join(words), n)


# ---------- sections ----------

def _header(records: list[dict]) -> tuple[str, str, str]:
    """(name, 'headline · location', summary) from the LinkedIn profile record."""
    for r in records:
        if r["source"] == "linkedin" and r["section"] == "header":
            head, _ = _parts(r)
            sub, about = [], []
            for line in head[1:]:
                if line.startswith("Location:"):
                    sub.append(line.split(":", 1)[1].strip())
                elif line.startswith("Industry:"):
                    continue
                elif not sub:
                    sub.append(line)          # headline
                else:
                    about.append(line)        # About / Profile Summary
            return head[0], " · ".join(sub), _trim_words(" ".join(about), SUMMARY_WORDS)
    names = [r["title"] for r in records if r["section"] == "header"]
    summary = [" ".join(_all_lines(r)) for r in records if r["section"] == "summary"]
    return (names[0].title() if names else "Profile"), "", _trim_words(" ".join(summary[:1]), SUMMARY_WORDS)


def _groups(records: list[dict], sources: tuple, section: str) -> list[list[dict]]:
    """Task 2 makes one record per bullet; put one job's (or project's) records back together."""
    groups: dict[tuple, list[dict]] = {}
    for r in records:
        if r["source"] in sources and r["section"] == section:
            groups.setdefault((r.get("file"), r["title"]), []).append(r)
    return list(groups.values())


def _experience(records: list[dict]) -> list[dict]:
    items = []
    for r in records:                       # LinkedIn first: cleanest company names and dates
        if r["source"] == "linkedin" and r["section"] == "experience":
            _, bullets = _parts(r)
            org = r["title"].partition(" at ")[2]
            items.append({"title": r["title"], "org": org, "start": r.get("date"),
                          "end": r.get("end_date"), "ongoing": not r.get("end_date"), "lines": bullets})
    for recs in _groups(records, ("resume", "brag"), "experience"):
        head, _ = _parts(recs[0])
        head_text = " ".join(head)
        ds = _dates(head_text)
        start, end = (ds[0] if ds else None), (ds[1] if len(ds) > 1 else None)
        lines = [b for r in recs for b in _parts(r)[1]]
        # Same company + overlapping dates = the same job: keep the longer description.
        match = next((it for it in items if _overlap(it["start"], it["end"], start, end)
                      and (it["start"] == start or _org_in(it["org"] or it["title"], head_text))), None)
        if match:
            if _size(lines) > _size(match["lines"]):
                match["lines"] = lines
        else:
            title = " · ".join(t for t in (_strip_dates(h) for h in head[:2]) if t)
            items.append({"title": title, "org": "", "start": start, "end": end,
                          "ongoing": end is None and bool(ONGOING_RE.search(head_text)), "lines": lines})
    return sorted(items, key=lambda it: it["start"] or "", reverse=True)


def _projects(records: list[dict], github: list[dict]) -> list[dict]:
    items = []

    def add(new: dict) -> None:
        links = " ".join(new["lines"]).lower()
        match = next((it for it in items if _same_name(it["name"], new["name"])
                      or re.search(rf"github\.com/[\w-]+/{re.escape(it['name'].lower())}\b", links)), None)
        if not match:
            items.append(new)
            return
        if new["human_name"]:               # "Lung Tumor Segmentation" beats the repo slug
            match["name"], match["human_name"] = new["name"], True
        match["tech"] += new["tech"]
        starts = [d for d in (match["start"], new["start"]) if d]
        match["start"] = min(starts) if starts else ""
        match["end"] = max(match["end"], new["end"])           # "" when missing
        if _size(new["lines"]) > _size(match["lines"]):     # keep the longer description
            match["lines"] = new["lines"]

    for g in github:
        url = g["url"].rstrip("/").split("/")
        if len(url) >= 2 and url[-1].lower() == url[-2].lower():
            continue                        # github.com/<user>/<user> is the profile README
        text = " ".join(x for x in (g["description"], _readme_summary(g["readme"])) if x)
        add({"name": g["name"], "human_name": False, "start": g["created"][:7], "end": g["pushed"][:7],
             "tech": _langs(g["tech"]) + [t.strip() for t in g["topics"].split(",") if t.strip()],
             "lines": [text] if text else []})
    for r in records:
        if r["source"] == "linkedin" and r["section"] == "project":
            head, bullets = _parts(r)
            desc = [h for h in head[1:] if not h.startswith(("From ", "http"))]
            add({"name": r["title"], "human_name": True, "start": r.get("date") or "",
                 "end": r.get("end_date") or "", "tech": [], "lines": desc + bullets})
    for recs in _groups(records, ("resume", "brag"), "project"):
        head, _ = _parts(recs[0])
        first = re.split(r"\||🔗", head[0]) if head else [recs[0]["title"]]
        name, colon, desc = first[0].partition(": ")      # "Name: what it does"
        name = _strip_dates(name)
        tech = [t.strip() for p in first[1:] for t in _strip_dates(p).split(",")
                if t.strip() and t.strip().lower() not in {"github", "link", "demo", "code"}]
        ds = _dates(" ".join(head))
        add({"name": name.title() if name.isupper() else name, "human_name": True,
             "start": ds[0] if ds else "", "end": ds[1] if len(ds) > 1 else "", "tech": tech,
             "lines": ([desc] if colon else []) + head[1:] + [b for r in recs for b in _parts(r)[1]]})

    for it in items:
        seen = set()
        it["tech"] = [t for t in it["tech"] if _key(t) and not (_key(t) in seen or seen.add(_key(t)))][:MAX_TECH]
        it["start"], it["end"] = it["start"] or None, it["end"] or None
    return sorted(items, key=lambda it: it["end"] or it["start"] or "", reverse=True)


def _skills(records: list[dict]) -> list[str]:
    found = []
    for r in records:
        if r["section"] == "skills" and r["source"] != "other":
            head, bullets = _parts(r)
            lines = head[1:] if r["source"] == "linkedin" else head + bullets   # drop "53 skills"
            for line in lines:
                if line.isupper():          # a heading like "TOOLS / PLATFORM"
                    continue
                line = re.sub(r"^[^:,]{2,30}:\s*", "", line)    # "Languages: Java" -> "Java"
                line = re.sub(r"^[A-Z][A-Z /&]{4,}(?=[A-Z][a-z])", "", line)   # "TOOLS / FRAMEWORK ReactJS"
                found += [s.strip() for s in re.split(r"[,•|]", line)]
        elif r["section"] == "language" and r["source"] == "linkedin":
            found += _parts(r)[0][1:]       # spoken languages
    seen, skills = set(), []
    for s in found:
        k = _key(re.sub(r"\(.*?\)", "", s))    # "Pandas (Software)" == "Pandas"
        if k and k not in seen and len(s.split()) <= 5:
            seen.add(k)
            skills.append(s)
    return skills


def _education(records: list[dict]) -> list[dict]:
    items = []
    for r in records:
        if r["source"] == "linkedin" and r["section"] == "education":
            head, bullets = _parts(r)
            items.append({"title": r["title"], "start": r.get("date"), "end": r.get("end_date"),
                          "lines": [h for h in head[1:] if not h.startswith("From ")] + bullets})
    if not items:                           # no LinkedIn: fall back to the resume
        for r in records:
            if r["source"] == "resume" and r["section"] == "education":
                head, bullets = _parts(r)
                ds = _dates(" ".join(head))
                items.append({"title": _strip_dates(head[0]) if head else r["title"],
                              "start": ds[0] if ds else None, "end": ds[1] if len(ds) > 1 else None,
                              "lines": head[1:] + bullets})
                break                       # one resume is enough
    return sorted(items, key=lambda it: it["start"] or "", reverse=True)


def _certifications(records: list[dict]) -> list[dict]:
    items = [{"title": r["title"], "date": r.get("date")}
             for r in records if r["source"] == "linkedin" and r["section"] == "certification"]

    def words(t: str) -> set[str]:
        return set(re.findall(r"[a-z0-9]+", t.lower())) - {"the", "of", "and", "in", "certification", "certified"}

    for r in records:
        if r["source"] in ("resume", "brag") and r["section"] == "certification":
            for name in _all_lines(r):
                w = words(name)
                if w and not any(len(w & words(it["title"])) >= 0.75 * min(len(w), len(words(it["title"])) or 1)
                                 for it in items):
                    items.append({"title": name, "date": None})
    return sorted(items, key=lambda it: it["date"] or "", reverse=True)


def _achievements(records: list[dict]) -> list[dict]:
    found = []
    for r in records:
        if r["source"] != "other" and r["section"] in {"achievement", "honor", "test", "award"}:
            head, bullets = _parts(r)
            if head:                        # LinkedIn test score / honor, or a brag heading
                rest = [h for h in head + bullets if not re.match(r"(tested on|issued)\b", h, re.IGNORECASE)]
                found.append({"text": "; ".join(rest), "date": r.get("date")})
            else:
                found += [{"text": b, "date": r.get("date")} for b in bullets]
    items = []
    for a in found:                         # near-identical text = the same achievement: keep the longer
        match = next((it for it in items
                      if SequenceMatcher(None, _key(it["text"]), _key(a["text"])).ratio() >= 0.8), None)
        if not match:
            items.append(a)
        elif len(a["text"]) > len(match["text"]):
            match["text"] = a["text"]
    return sorted(items, key=lambda it: it["date"] or "", reverse=True)


def _other(records: list[dict]) -> list[dict]:
    by_file: dict[str, list[str]] = {}
    for r in records:
        if r["source"] == "other":
            by_file.setdefault(r.get("file", "other"), []).extend(_all_lines(r))
    items = [{"title": Path(f).stem, "text": _trim_words(" ".join(lines), OTHER_WORDS)}
             for f, lines in by_file.items()]
    for r in records:
        if r["source"] != "other" and r["section"] in {"volunteering", "publication", "course"}:
            ds = _dates(r["text"])
            rest = [x for x in _all_lines(r)[1:] if not x.startswith("From ")]
            items.append({"title": r["title"] + (f" ({_span(ds[0], ds[1] if len(ds) > 1 else None)})" if ds else ""),
                          "text": _trim_words(" ".join(rest), 60)})
    return items


# ---------- output ----------

def build_profile(data_dir: str = "data", github_file: str = GITHUB_FILE) -> str:
    records = load_all(data_dir)
    name, sub, summary = _header(records)

    out = [f"# {name}"] + ([sub] if sub else [])
    out += ["", "## Summary", summary]

    out += ["", "## Experience"]
    for i, it in enumerate(_experience(records), 1):
        when = _span(it["start"], it["end"], it["ongoing"])
        out.append(f"- [E{i}] {it['title']}" + (f" ({when})" if when else ""))
        out += [f"  - {x}" for x in it["lines"]]

    out += ["", "## Projects"]
    for i, it in enumerate(_projects(records, load_github(github_file)), 1):
        when = _span(it["start"], it["end"])
        out.append(f"- [P{i}] {it['name']}" + (f" ({when})" if when else "")
                   + (f" · {', '.join(it['tech'])}" if it["tech"] else ""))
        out += [f"  - {x}" for x in it["lines"]]

    out += ["", "## Skills", ", ".join(_skills(records))]

    out += ["", "## Education"]
    for i, it in enumerate(_education(records), 1):
        when = _span(it["start"], it["end"])
        out.append(f"- [ED{i}] {it['title']}" + (f" ({when})" if when else ""))
        out += [f"  - {x}" for x in it["lines"]]

    out += ["", "## Certifications"]
    out += [f"- [C{i}] {c['title']}" + (f" · {c['date']}" if c["date"] else "")
            for i, c in enumerate(_certifications(records), 1)]

    out += ["", "## Achievements"]
    out += [f"- [A{i}] {a['text']}" + (f" · {a['date']}" if a["date"] else "")
            for i, a in enumerate(_achievements(records), 1)]

    out += ["", "## Other"]
    for i, o in enumerate(_other(records), 1):
        out.append(f"- [O{i}] {o['title']}")
        if o["text"]:
            out.append(f"  {o['text']}")
    return "\n".join(out).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build profile.md from data/")
    parser.add_argument("--data", default="data")
    parser.add_argument("--github", default=GITHUB_FILE)
    parser.add_argument("--out", default="profile.md")
    parser.add_argument("--force", action="store_true", help="overwrite an existing profile.md")
    args = parser.parse_args()

    out = Path(args.out)
    if out.exists() and not args.force:     # it may hold your hand fixes
        raise SystemExit(f"{out} already exists. Use --force to overwrite it, or --out to write elsewhere.")

    text = build_profile(args.data, args.github)
    out.write_text(text, encoding="utf-8")
    words = len(text.split())
    print(f"Wrote {out}: {words} words (~{round(words * 1.33)} tokens)")


if __name__ == "__main__":
    main()
