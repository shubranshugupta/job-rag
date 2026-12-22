"""STEP 1: Load documents.

Tasks 1-2: turn every source in data/ into short text records.

    data/linkedin/*.zip      -> load_linkedin   (rag/utils/linkedinutils.py)
    data/resume/             -> load_resume
    data/brag/   (optional)  -> load_brag
    data/other/  (optional)  -> load_other

Every record is a dict with at least:
    text, source, section, date, title, file, page

Run:  python -m rag.load            (uses ./data)
      python -m rag.load path/to/data
"""
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

from rag.chunk import chunk_text
from rag.utils.linkedinutils import load_linkedin

SUPPORTED = {".pdf", ".txt", ".md", ".docx"}
MAX_WORDS = 250

SOURCE_LABELS = {"resume": "Resume", "brag": "Brag", "other": "Other"}
DEFAULT_SECTION = {"resume": "header", "brag": "achievement", "other": "other"}

SECTION_ALIASES = {
    "summary": "summary", "profile": "summary", "about": "summary", "aboutme": "summary",
    "objective": "summary", "professionalsummary": "summary",
    "experience": "experience", "workexperience": "experience",
    "professionalexperience": "experience", "employment": "experience",
    "internships": "experience", "internship": "experience",
    "projects": "project", "project": "project", "personalprojects": "project",
    "academicprojects": "project",
    "skills": "skills", "technicalskills": "skills", "skillset": "skills",
    "education": "education",
    "certification": "certification", "certifications": "certification",
    "certificates": "certification", "licensesandcertifications": "certification",
    "achievements": "achievement", "achievement": "achievement", "awards": "achievement",
    "honors": "achievement", "honorsandawards": "achievement",
    "publications": "publication", "volunteering": "volunteering",
    "volunteerexperience": "volunteering", "courses": "course", "coursework": "course",
    "languages": "language", "links": "links", "contact": "links",
}
SKIP_SECTIONS = {"links"}

BULLET_RE = re.compile(r"^\s*(?:[•●▪■‣∙]|[-*–](?=\s))\s*")
SUB_BULLET_RE = re.compile(r"^\s*(?:[◦○]|o(?=\s))\s*")

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MONTH = (r"(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
          r"Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
DATE_RE = re.compile(
    _MONTH + r"\.?\s*,?\s*'?(\d{4})\b"
    r"|\b(\d{4})-(\d{2})\b"
    r"|\b(\d{1,2})/(\d{4})\b"
)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE_RE = re.compile(r"\+?\d[\d\s().-]{8,}\d")


# ---------- reading files ----------
def _read_file(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for one file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(path)
        return [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    if suffix in {".txt", ".md"}:
        return [(1, path.read_text(encoding="utf-8", errors="ignore"))]
    if suffix == ".docx":
        try:
            import docx
        except ImportError:
            print(f"  ! {path.name}: install python-docx to read .docx, skipping")
            return []
        return [(1, "\n".join(p.text for p in docx.Document(path).paragraphs))]
    return []


# ---------- cleaning ----------
def _redact(text: str) -> str:
    """Drop e-mails and phone numbers: they don't belong in the index."""
    text = EMAIL_RE.sub("", text)
    return PHONE_RE.sub(lambda m: "" if sum(c.isdigit() for c in m.group()) >= 10 else m.group(), text)


def _clean_line(line: str) -> str:
    line = line.replace("\u00a0", " ")
    line = re.sub(r"\b([B-HJ-Z]) ([a-z]{2,})", r"\1\2", line)
    return re.sub(r"[ \t]+", " ", _redact(line)).strip()


def _section_of(line: str) -> str | None:
    key = re.sub(r"[^a-z]", "", line.lower())
    return SECTION_ALIASES.get(key) if len(line) <= 40 else None


def _first_date(text: str) -> str | None:
    """First date in the text as 'YYYY-MM', or None."""
    m = DATE_RE.search(text)
    if not m:
        return None
    if m.group(1):
        month, year = MONTHS[m.group(1)[:3].lower()], int(m.group(2))
    elif m.group(3):
        year, month = int(m.group(3)), int(m.group(4))
    else:
        month, year = int(m.group(5)), int(m.group(6))
    if not (1 <= month <= 12 and 1950 <= year <= 2100):
        return None
    return f"{year:04d}-{month:02d}"


# ---------- splitting a document into achievement-sized pieces ----------
def _append(lines: list[str], line: str) -> None:
    """Add a wrapped line to the last one, joining 'gener-' + 'ation'."""
    if lines and lines[-1].endswith("-") and line[:1].islower():
        lines[-1] = lines[-1][:-1] + line
    elif lines:
        lines[-1] = f"{lines[-1]} {line}"
    else:
        lines.append(line)


def _looks_like_heading(line: str, bullet: list[str]) -> bool:
    """Inside a bullet, does this line start a new job/project instead of continuing it?"""
    if DATE_RE.search(line) or "|" in line:
        return True
    letters = [c for c in line if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        return True
    ends_sentence = bool(bullet) and bullet[-1].rstrip().endswith((".", "!", "?"))
    return ends_sentence and line[:1].isupper() and len(line.split()) <= 8


def _split_bullets(lines: list[tuple[int, str]], section: str) -> list[dict]:
    """For resume-style text: one piece per bullet, carrying its heading
    (company, role, dates) so each piece makes sense alone."""
    pieces = []
    header: list[str] = []
    header_used = False
    bullet: list[str] | None = None
    page = 1

    def emit(body: list[str]) -> None:
        pieces.append({"section": section, "header": list(header), "body": body, "page": page})

    def flush_bullet() -> None:
        nonlocal bullet
        if bullet:
            emit(bullet)
        bullet = None

    for pg, raw in lines:
        line = _clean_line(raw)
        if not line:
            continue
        new_section = _section_of(line)
        if new_section:
            flush_bullet()
            if header and not header_used:   # a block with no bullets (skills, education...)
                emit([])
            section, header, header_used = new_section, [], False
            continue
        if BULLET_RE.match(line):
            flush_bullet()
            page = pg
            bullet, header_used = ["• " + BULLET_RE.sub("", line, count=1)], True
        elif SUB_BULLET_RE.match(line) and bullet is not None:
            bullet.append("  - " + SUB_BULLET_RE.sub("", line, count=1))
        elif bullet is not None and not _looks_like_heading(line, bullet):
            _append(bullet, line)
        else:
            flush_bullet()
            if header_used:                 # previous job is finished: start a new heading
                header, header_used = [], False
            if not header:
                page = pg
            header.append(line)
    flush_bullet()
    if header and not header_used:
        emit([])
    return pieces


def _split_entries(lines: list[tuple[int, str]], section: str) -> list[dict]:
    """For text with blank lines between entries (a typical brag doc):
    one piece per entry, first line as its heading."""
    pieces, block = [], []
    for pg, raw in lines + [(0, "")]:
        if raw.strip():
            block.append((pg, raw))
            continue
        if not block:
            continue
        cleaned = [(p, _clean_line(r)) for p, r in block]
        cleaned = [(p, line) for p, line in cleaned if line]
        block = []
        if cleaned and _section_of(cleaned[0][1]):
            section = _section_of(cleaned[0][1])
            cleaned = cleaned[1:]
        if not cleaned:
            continue
        pieces.append({
            "section": section,
            "header": [cleaned[0][1]],
            "body": [line for _, line in cleaned[1:]],
            "page": cleaned[0][0],
        })
    return pieces


def _split_document(pages: list[tuple[int, str]], source: str) -> list[dict]:
    lines = [(pg, line) for pg, text in pages for line in text.splitlines()]
    text = "\n".join(line for _, line in lines)
    section = DEFAULT_SECTION[source]
    if len([b for b in re.split(r"\n\s*\n", text) if b.strip()]) >= 3:
        return _split_entries(lines, section)
    return _split_bullets(lines, section)


def _to_records(pieces: list[dict], source: str, path: Path) -> list[dict]:
    records = []
    for p in pieces:
        if p["section"] in SKIP_SECTIONS:
            continue
        header, body = p["header"], p["body"]
        if not header and not body:
            continue
        label = f"[{SOURCE_LABELS[source]} · {p['section'].title()}]"
        if header:
            title = header[0][:100]
            label = f"{label} {header[0]}"
            full = "\n".join(header[1:] + body)
        else:
            title = body[0].lstrip("• ")[:100]
            full = "\n".join(body)
        if len((title + " " + full).split()) < 6:
            continue
        date = _first_date(" ".join(header)) or _first_date(full)
        parts = chunk_text(full, MAX_WORDS, 30) if len(full.split()) > MAX_WORDS else [full]
        for part in parts:
            records.append({
                "text": f"{label}\n{part}".strip(),
                "source": source,
                "section": p["section"],
                "date": date,
                "title": title,
                "file": path.name,
                "page": p["page"],
            })
    return records


# ---------- loaders ----------
def _load_folder(folder: Path, source: str, missing_note: str) -> list[dict]:
    files = sorted(f for f in folder.rglob("*") if f.suffix.lower() in SUPPORTED) \
        if folder.is_dir() else []
    if not files:
        print(missing_note)
        return []
    records = []
    for path in files:
        pages = _read_file(path)
        if not any(text.strip() for _, text in pages):
            print(f"  ! {path.name}: no text found (scanned PDF?), skipping")
            continue
        records.extend(_to_records(_split_document(pages, source), source, path))
    return records


def load_resume(data_dir: str = "data") -> list[dict]:
    return _load_folder(Path(data_dir) / "resume", "resume", "No resume found, skipping")


def load_brag(data_dir: str = "data") -> list[dict]:
    return _load_folder(Path(data_dir) / "brag", "brag", "No brag doc found, skipping")


def load_other(data_dir: str = "data") -> list[dict]:
    root = Path(data_dir)
    folder = root / "other" if (root / "other").is_dir() else root / "others"
    return _load_folder(folder, "other", "No other files found, skipping")


def load_all(data_dir: str = "data") -> list[dict]:
    """Call every loader and return one list of records."""
    records = []
    records += load_linkedin(str(Path(data_dir) / "linkedin"))
    records += load_resume(data_dir)
    records += load_brag(data_dir)
    records += load_other(data_dir)
    return records

if __name__ == "__main__":
    import sys

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    records = load_all(data_dir)
    print(f"\n{len(records)} records")
    print("by source: ", dict(Counter(r["source"] for r in records)))
    print("by section:", dict(Counter(r["section"] for r in records)))
    print("with date: ", sum(1 for r in records if r.get("date")))
    for r in records:
        print("-" * 60)
        print(f"{r['source']} | {r['section']} | {r.get('date')} | {r.get('file', '')}")
        print(r["text"])