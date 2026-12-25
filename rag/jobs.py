"""Task 6: clean the job listings and build a searchable job index.

    python -m rag.jobs

Reads data/jobs/jobs.jsonl (from scripts/fetch_jobs.py) and then:
  1. cleans the HTML out of descriptions and normalises cities
  2. extracts metadata: remote, years of experience, skills
  3. merges duplicates: same company + same city + nearly the same title
  4. embeds ONE vector per listing (listings are not chunked)
  5. saves two indexes over the same listings, in the same order:
         index/jobs/        MiniLM vectors   (meaning)
         index/jobs_tfidf/  TF-IDF vectors   (exact words)
     Task 8 searches both and fuses the results.
"""

import argparse
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

from bs4 import BeautifulSoup

from rag.embed import MiniLMEmbedder, TfidfEmbedder
from rag.store import VectorStore

JOBS_FILE = "data/jobs/jobs.jsonl"
INDEX_DIR = "index/jobs"
TFIDF_DIR = "index/jobs_tfidf"
EMBED_WORDS = 300          # words of the description used in the embedded text
SAME_TITLE = 0.9           # SequenceMatcher ratio above this = the same title
MAX_YEARS = 20             # "30 years of experience" describes the company, not the job

# Every spelling on the right becomes the city on the left.
CITIES = {
    "Bengaluru": ["bengaluru", "bangalore"],
    "Pune": ["pune"],
    "Hyderabad": ["hyderabad"],
    "Mumbai": ["mumbai", "bombay", "navi mumbai", "thane"],
    "Delhi": ["delhi", "new delhi"],
    "Gurugram": ["gurugram", "gurgaon"],
    "Noida": ["noida", "greater noida"],
    "Chennai": ["chennai", "madras"],
    "Kolkata": ["kolkata", "calcutta"],
    "Ahmedabad": ["ahmedabad"],
    "Jaipur": ["jaipur"],
    "Kochi": ["kochi", "cochin"],
}

# Skill name -> spellings to look for (whole words, any case).
SKILLS = {
    "Python": ["python"], "Java": ["java"], "JavaScript": ["javascript"],
    "TypeScript": ["typescript"], "C++": ["c++", "c++", "cpp"], "C#": ["c#"], "Rust": ["rust"],
    "Kotlin": ["kotlin"], "Scala": ["scala"], "Ruby": ["ruby"], "PHP": ["php"], "SQL": ["sql"],
    "Spring Boot": ["spring boot", "springboot", "spring framework"],
    "Hibernate": ["hibernate"], "Django": ["django"], "Flask": ["flask"], "FastAPI": ["fastapi"],
    "Node.js": ["node.js", "nodejs"], "Angular": ["angular"], "Vue": ["vue", "vue.js", "vuejs"],
    "Next.js": ["next.js", "nextjs"], "HTML": ["html", "html5"], "CSS": ["css", "css3"],
    "PostgreSQL": ["postgresql", "postgres"], "MySQL": ["mysql"], "MongoDB": ["mongodb"],
    "Redis": ["redis"], "Cassandra": ["cassandra"], "Elasticsearch": ["elasticsearch"],
    "Oracle Database": ["oracle database", "oracle db", "pl/sql"], "Snowflake": ["snowflake"],
    "Kafka": ["kafka"], "RabbitMQ": ["rabbitmq", "rabbit mq"], "Hadoop": ["hadoop"], "Airflow": ["airflow"],
    "AWS": ["aws", "amazon web services"], "GCP": ["gcp", "google cloud", "google cloud platform"], "Azure": ["azure"],
    "Docker": ["docker"], "Kubernetes": ["kubernetes", "k8s"], "Terraform": ["terraform"],
    "Ansible": ["ansible"], "Jenkins": ["jenkins"], "CI/CD": ["ci/cd"], "Linux": ["linux", "unix"],
    "Git": ["git"], "REST API": ["rest api", "rest apis", "restful"], "GraphQL": ["graphql"],
    "gRPC": ["grpc"], "Microservices": ["microservices", "microservice"],
    "Distributed Systems": ["distributed systems", "distributed system"],
    "Data Structures": ["data structures"], "System Design": ["system design"],
    "Machine Learning": ["machine learning"], "Deep Learning": ["deep learning"],
    "NLP": ["nlp", "natural language processing"], "Computer Vision": ["computer vision"],
    "LLM": ["llm", "llms", "large language models"], "RAG": ["retrieval-augmented generation"],
    "PyTorch": ["pytorch"], "TensorFlow": ["tensorflow"], "scikit-learn": ["scikit-learn", "sklearn"],
    "Pandas": ["pandas"], "NumPy": ["numpy"], "JUnit": ["junit"], "Selenium": ["selenium"]
}


def _words_re(spellings: list[str]) -> re.Pattern:
    """Match any spelling as a whole word. Plain \\b fails on names like 'C++'."""
    longest_first = sorted(spellings, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, longest_first)) + r")(?!\w)", re.IGNORECASE)


CITY_RES = {city: _words_re(names) for city, names in CITIES.items()}
SKILL_RES = {skill: _words_re(names) for skill, names in SKILLS.items()}
# These are also ordinary English words, so capitals (and for Go, its neighbours) matter.
SKILL_RES["React"] = re.compile(r"\bReact(?:\.?[Jj][Ss])?\b|\breactjs\b")
SKILL_RES["Spark"] = re.compile(r"\bSpark\b|\b[Pp]y[Ss]park\b")
SKILL_RES["Go"] = re.compile(r"\b[Gg]olang\b|\bGo(?=\s*[,/)]|\s+(?:and|or)\s+[A-Z])")

REMOTE_RE = re.compile(r"\bremote\b|\bwork from home\b|\bwfh\b", re.IGNORECASE)

# "3-5 years", "3 to 5 yrs", "5+ years", "5 years"
YEARS_RE = re.compile(
    r"(?P<upto>\bup to\s+)?\b(?P<low>\d{1,2})\s*\+?\s*"
    r"(?:(?:-|–|—|to)\s*(?P<high>\d{1,2})\s*\+?\s*)?(?:years?|yrs?)\b", re.IGNORECASE)

# "10+ years in software", "5+ years designing websites": experience, without using that word.
YEARS_OF_WORK_RE = re.compile(
    r"\s+(?:in(?!\s+(?:the\s+)?(?:business|industry|market|operation))|as|working|building|designing"
    r"|developing|leading|managing)\b", re.IGNORECASE)

# Titles that differ in one of these are different jobs, however similar they look.
LEVEL_WORDS = {"i", "ii", "iii", "iv", "v", "1", "2", "3", "4", "5", "intern", "junior", "jr",
               "associate", "senior", "sr", "staff", "principal", "lead", "manager", "director", "head"}


# ---------- 1. clean ----------

def clean_html(text: str) -> str:
    """HTML -> plain text on one line."""
    return " ".join(BeautifulSoup(text or "", "html.parser").get_text(" ").split())


def find_cities(location: str) -> list[str]:
    """'Bangalore / Pune, India' -> ['Bengaluru', 'Pune']"""
    return [city for city, pattern in CITY_RES.items() if pattern.search(location)]


# ---------- 2. extract metadata ----------

def find_years(text: str) -> tuple[int | None, int | None]:
    """The first experience range in the text, as (min, max).
    '3-5 years' -> (3, 5), '5+ years' -> (5, None), nothing found -> (None, None)."""
    for m in YEARS_RE.finditer(text):
        nearby = text[max(0, m.start() - 60): m.end() + 80].lower()
        of_work = "+" in m[0] and YEARS_OF_WORK_RE.match(text, m.end())
        if "experience" not in nearby and not of_work:   # "a 10 year old company", "4 years degree"
            continue
        low = int(m["low"])
        high = int(m["high"]) if m["high"] else None
        if m["upto"] and high is None:
            low, high = 0, low
        if low > MAX_YEARS or (high is not None and high < low):
            continue
        return low, high
    return None, None


def find_skills(text: str) -> list[str]:
    return [skill for skill, pattern in SKILL_RES.items() if pattern.search(text)]


def clean_job(raw: dict) -> dict:
    """One raw listing -> the same listing, cleaned, with metadata added."""
    title = clean_html(raw.get("title", ""))
    location = clean_html(raw.get("location", ""))
    description = clean_html(raw.get("description", ""))
    cities = find_cities(location)
    min_years, max_years = find_years(description)
    return {
        **raw,
        "title": title,
        "location": location,
        "description": description,
        "city": cities[0] if cities else location,
        "cities": cities,                      # a listing can name several
        "remote": bool(raw.get("remote")) or bool(REMOTE_RE.search(f"{title} {location}")),
        "min_years": min_years,
        "max_years": max_years,
        "skills": find_skills(f"{title} {description}"),
    }


# ---------- 3. de-duplicate ----------

def _title_words(title: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", title.lower())


def same_title(a: str, b: str) -> bool:
    wa, wb = _title_words(a), _title_words(b)
    if set(wa) & LEVEL_WORDS != set(wb) & LEVEL_WORDS:      # "Engineer II" is not "Engineer III"
        return False
    return SequenceMatcher(None, " ".join(wa), " ".join(wb)).ratio() > SAME_TITLE


def dedupe(jobs: list[dict]) -> list[dict]:
    """Merge listings with the same company, the same city and nearly the same title.
    The one with the longer description is kept; the others' ids go in 'merged_ids'."""
    groups: dict[tuple, list[dict]] = {}       # only compare inside one company + city
    for job in jobs:
        company = re.sub(r"[^a-z0-9]", "", job["company"].lower())
        place = "|".join(job["cities"]) or job["location"].lower()
        kept = groups.setdefault((company, place), [])
        i = next((i for i, k in enumerate(kept) if same_title(k["title"], job["title"])), None)
        if i is None:
            kept.append({**job, "merged_ids": []})
            continue
        old = kept[i]
        if len(job["description"]) > len(old["description"]):
            kept[i] = {**job, "merged_ids": old["merged_ids"] + [old["id"]]}
        else:
            old["merged_ids"].append(job["id"])
    return [job for group in groups.values() for job in group]


# ---------- 4. embed + save ----------

def embed_text(job: dict) -> str:
    """The text that represents a listing: title, skills, start of the description."""
    start = " ".join(job["description"].split()[:EMBED_WORDS])
    return f"{job['title']}\nSkills: {', '.join(job['skills'])}\n{start}"


def load_jobs(path: str = JOBS_FILE) -> list[dict]:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found. Run: python scripts/fetch_jobs.py")
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the job listings and build the job index")
    parser.add_argument("--jobs", default=JOBS_FILE)
    args = parser.parse_args()

    raw = load_jobs(args.jobs)
    print(f"1. Read {len(raw)} listings")

    cleaned = [clean_job(r) for r in raw]
    jobs = dedupe(cleaned)
    if not jobs:
        raise SystemExit("No listings to index.")
    print(f"2. Merged {len(cleaned) - len(jobs)} duplicates, {len(jobs)} listings left")
    print(f"   with a known Indian city: {sum(bool(j['cities']) for j in jobs)}"
          f" | remote: {sum(j['remote'] for j in jobs)}"
          f" | with years: {sum(j['min_years'] is not None for j in jobs)}"
          f" | with skills: {sum(bool(j['skills']) for j in jobs)}")

    for job in jobs:
        job["text"] = embed_text(job)          # the starter's stores expect a "text" field
    texts = [job["text"] for job in jobs]

    tfidf = TfidfEmbedder().fit(texts)
    VectorStore(tfidf.embed(texts), jobs, tfidf).save(TFIDF_DIR)
    print(f"3. Saved keyword index to {TFIDF_DIR}/ ({len(tfidf.vocab)} words)")

    minilm = MiniLMEmbedder()
    VectorStore(minilm.embed(texts), jobs, minilm).save(INDEX_DIR)
    print(f"4. Saved vector index to {INDEX_DIR}/")
    print(f"Indexed {len(jobs)} listings")


if __name__ == "__main__":
    main()
