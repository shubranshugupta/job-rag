import csv
import io
import zipfile
from pathlib import Path
from datetime import datetime

LINKEDIN_FILES = {
    "Profile.csv": "First Name",
    "Positions.csv": "Company Name",
    "Education.csv": "School Name",
    "Skills.csv": "Name",
    "Certifications.csv": "Name",
    "Projects.csv": "Title",
    "Languages.csv": "Name",
    "Honors.csv": "Title",
    "Courses.csv": "Name",
    "Publications.csv": "Name",
    "Volunteering.csv": "Company Name",
    "Profile Summary.csv": "Profile Summary",
    "TestScores.csv": "Tested On",
}

SECTION_LABELS = {
    "header": "Profile", "experience": "Experience", "education": "Education",
    "skills": "Skills", "certification": "Certification", "project": "Project",
    "language": "Languages", "honor": "Honor", "course": "Courses",
    "publication": "Publication", "volunteering": "Volunteering", "summary": "Summary", 
    "test": "Test Scores"
}

# ---------- small helpers ----------

def _parse_date(value: str) -> datetime | None:
    value = (value or "").strip()
    for fmt in ("%b %Y", "%b %d, %Y", "%Y-%m-%d", "%Y"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    return None


def _iso(value: str) -> str | None:
    """'Jul 2023' -> '2023-07' (None if empty or unknown)."""
    d = _parse_date(value)
    return d.strftime("%Y-%m") if d else None


def _span(start: str, end: str) -> str:
    """'From Jul 2023 to Present.' style line, or '' if no dates."""
    start, end = (start or "").strip(), (end or "").strip()
    if not start and not end:
        return ""
    if start and not end:
        return f"From {start} to Present."
    if not start:
        return f"Until {end}."
    return f"From {start} to {end}."


def _join(*parts: str, sep: str = " ") -> str:
    """Join only the non-empty parts."""
    return sep.join(p.strip() for p in parts if p and p.strip())


def _record(section: str, title: str, lines: list[str], date: str | None = None) -> dict:
    head = f"[LinkedIn · {SECTION_LABELS[section]}] {title}"
    body = [line for line in lines if line and line.strip()]
    return {
        "text": "\n".join([head, *body]),
        "source": "linkedin",
        "section": section,
        "date": date,
        "title": title,
    }

def _role_at(role: str, company: str) -> str:
    return f"{role} at {company}" if role and company else _join(role, company)

def _read_csv(zf: zipfile.ZipFile, name: str, expected_col: str) -> list[dict]:
    """Read a CSV from the ZIP, skipping any 'Notes:' lines above the header."""
    with zf.open(name) as f:
        rows = list(csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig")))
    for i, row in enumerate(rows):
        if expected_col in row:
            header = [h.strip() for h in row]
            return [
                {k: (v or "").strip() for k, v in zip(header, r)}
                for r in rows[i + 1:]
                if any(c.strip() for c in r)
            ]
    print(f"  ! {name}: header with '{expected_col}' not found, skipping")
    return []

# ---------- one formatter per file (rows -> records) ----------

def _profile(rows):
    out = []
    for r in rows:
        name = _join(r.get("First Name", ""), r.get("Last Name", ""))
        lines = [
            r.get("Headline", ""),
            f"Location: {r['Geo Location']}" if r.get("Geo Location") else "",
            f"Industry: {r['Industry']}" if r.get("Industry") else "",
            r.get("Summary", ""),
        ]
        # Address, Birth Date, Zip Code etc. are left out on purpose.
        out.append(_record("header", name or "Profile", lines))
    return out


def _positions(rows):
    out = []
    for r in rows:
        title = _role_at(r.get("Title", ""), r.get("Company Name", ""))
        heading = f"{title} ({r['Location']})" if r.get("Location") else title
        rec = _record(
            "experience", heading,
            [_span(r.get("Started On"), r.get("Finished On")), r.get("Description", "")],
            _iso(r.get("Started On")),
        )
        rec["title"] = title                      # title without the location
        rec["end_date"] = _iso(r.get("Finished On"))
        out.append(rec)
    return out


def _education(rows):
    out = []
    for r in rows:
        title = _join(r.get("Degree Name", ""), r.get("School Name", ""), sep=", ")
        rec = _record(
            "education", title,
            [
                _span(r.get("Start Date"), r.get("End Date")),
                r.get("Notes", ""),
                f"Activities: {r['Activities']}" if r.get("Activities") else "",
            ],
            _iso(r.get("Start Date")),
        )
        rec["end_date"] = _iso(r.get("End Date"))
        out.append(rec)
    return out


def _skills(rows):
    names = [r["Name"] for r in rows if r.get("Name")]
    if not names:
        return []
    return [_record("skills", f"{len(names)} skills", [", ".join(names)])]


def _certifications(rows):
    out = []
    for r in rows:
        title = _join(r.get("Name", ""), f"({r['Authority']})" if r.get("Authority") else "")
        issued = f"Issued {r['Started On']}." if r.get("Started On") else ""
        expires = f"Expires {r['Finished On']}." if r.get("Finished On") else ""
        out.append(_record(
            "certification", title,
            [_join(issued, expires), r.get("Url", "")],   # License Number left out
            _iso(r.get("Started On")),
        ))
    return out


def _projects(rows):
    out = []
    for r in rows:
        rec = _record(
            "project", r.get("Title", ""),
            [_span(r.get("Started On"), r.get("Finished On")),
             r.get("Description", ""), r.get("Url", "")],
            _iso(r.get("Started On")),
        )
        rec["end_date"] = _iso(r.get("Finished On"))
        out.append(rec)
    return out


def _languages(rows):
    items = [f"{r['Name']} ({r['Proficiency']})" if r.get("Proficiency") else r["Name"]
             for r in rows if r.get("Name")]
    return [_record("language", f"{len(items)} languages", [", ".join(items)])] if items else []


def _honors(rows):
    return [
        _record("honor", r.get("Title", ""),
                [f"Issued {r['Issued On']}." if r.get("Issued On") else "", r.get("Description", "")],
                _iso(r.get("Issued On")))
        for r in rows
    ]


def _courses(rows):
    items = [_join(r.get("Name", ""), f"({r['Number']})" if r.get("Number") else "") for r in rows]
    items = [i for i in items if i]
    return [_record("course", f"{len(items)} courses", [", ".join(items)])] if items else []


def _publications(rows):
    return [
        _record("publication", r.get("Name", ""),
                [_join(r.get("Publisher", ""), r.get("Published On", ""), sep=", "),
                 r.get("Description", ""), r.get("Url", "")],
                _iso(r.get("Published On")))
        for r in rows
    ]


def _volunteering(rows):
    return [
        _record("volunteering", _role_at(r.get("Role", ""), r.get("Company Name", "")),
                [_span(r.get("Started On"), r.get("Finished On")),
                 f"Cause: {r['Cause']}" if r.get("Cause") else "",
                 r.get("Description", "")],
                _iso(r.get("Started On")))
        for r in rows
    ]

def _profile_summary(rows):
    return [
        _record("summary", "Profile Summary", [r.get("Profile Summary", "")])
        for r in rows
    ]

def _test_scores(rows):
    return [
        _record("test", r.get("Name", ""),
                [f"Tested On {r['Tested On']}." if r.get("Tested On") else "",
                 f"Score: {r['Score']}" if r.get("Score") else ""],
                _iso(r.get("Tested On")))
        for r in rows
    ]

FORMATTERS = {
    "Profile.csv": _profile,
    "Positions.csv": _positions,
    "Education.csv": _education,
    "Skills.csv": _skills,
    "Certifications.csv": _certifications,
    "Projects.csv": _projects,
    "Languages.csv": _languages,
    "Honors.csv": _honors,
    "Courses.csv": _courses,
    "Publications.csv": _publications,
    "Volunteering.csv": _volunteering,
    "Profile Summary.csv": _profile_summary,
    "TestScores.csv": _test_scores,
}

def load_linkedin(folder: str) -> list[dict]:
    """Read the LinkedIn export ZIP in `folder` into text records.

    Reads straight from the ZIP (nothing is extracted to disk) and only
    the files in LINKEDIN_FILES. Missing files are skipped.

    Args:
        folder (str): Path to the folder containing the LinkedIn zip file.
    """
    zips = sorted(Path(folder).glob("*.zip"))
    if not zips:
        print(f"No LinkedIn ZIP found in {folder}, skipping")
        return []

    records = []
    with zipfile.ZipFile(zips[-1]) as zf:
        by_base = {name.split("/")[-1]: name for name in zf.namelist()}
        for key, value in LINKEDIN_FILES.items():
            if key in by_base:
                rows = _read_csv(zf, by_base[key], value)
                records.extend(FORMATTERS[key](rows))
    return records

if __name__ == "__main__":
    import sys
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    records = load_linkedin(folder)
    # print(records)
    for r in records:
        print(f"{r['section']}: {r['title']} ({r['date']})")
        print(r['text'])
        print("-" * 40)