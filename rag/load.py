"""STEP 1: Load documents.

Turn every file in a folder into plain text "pages". Each page remembers
where it came from (file name + page number) so answers can cite sources.
"""

from pathlib import Path
from pypdf import PdfReader
from rag.utils.linkedinutils import load_linkedin

def load_linkedin_documents(folder: str) -> list[dict]:
    return load_linkedin(folder)

def load_documents(folder: str) -> list[dict]:
    pages = []
    for path in sorted(Path(folder).rglob("*")):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            reader = PdfReader(path)
            for i, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages.append({"source": path.name, "page": i, "text": text})
        elif suffix in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                pages.append({"source": path.name, "page": 1, "text": text})
    return pages
