# Job RAG: find jobs that fit your real experience

Job RAG builds one profile from your resumes, LinkedIn export and GitHub, collects open jobs from company
job boards, and ranks them against that profile. An AI then scores the best matches, and each reason
points to the item in your profile that supports it.

It is written in plain Python with no RAG framework, so every step can be read and changed. It is a
command-line tool for one person, and a learning step towards Rizzume, a resume-tailoring web app.

```
resumes, LinkedIn, GitHub ──► profile.md ──► search query ──┐
                                                            ▼
job boards ──► clean ──► index ──────────► filter ──► hybrid search ──► AI scoring ──► top 20 jobs
```

## Setup

You need Python 3.11 or later.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

This installs PyTorch, so the download is large. The embedding model is downloaded on first use.

Create a `.env` file in the project folder:

```
GEMINI_API_KEY=your-key
GITHUB_TOKEN=your-token
```

- `GEMINI_API_KEY` is needed only for AI scoring. Get a free one at <https://aistudio.google.com/apikey>.
- `GITHUB_TOKEN` is optional. It raises GitHub's request limit.

## Add your data

| Folder | What to put there |
|---|---|
| `data/resume/` | Your resumes |
| `data/linkedin/` | The ZIP from LinkedIn's "Get a copy of your data" |
| `data/brag/` | Optional: notes on your achievements |
| `data/other/` | Optional: other work documents |

Resumes, notes and documents can be PDF, DOCX, TXT or MD. Scanned PDFs are skipped because they contain
no text.

Then edit `prefs.json` to describe the job you want:

| Setting | Meaning |
|---|---|
| `watched` | Company boards to fetch: `platform` (`greenhouse`, `lever` or `ashby`), `board`, and an optional `company` name |
| `max_age_days` | Ignore jobs posted longer ago than this |
| `roles` | Job titles to search for |
| `looking_for` | Your situation in a sentence, such as job type and start date. The AI reads this |
| `cities`, `remote` | Where you can work |
| `min_years`, `max_years` | The experience range you want |
| `exclude_titles` | Hide jobs with these words in the title |

The board name is in the address of a company's careers page, for example
`job-boards.greenhouse.io/<board>`, `jobs.lever.co/<board>` or `jobs.ashbyhq.com/<board>`.

## Run it

Run these from the project folder, in this order:

```bash
python scripts/scrape_github.py <github-username>   # 1. save your GitHub projects
python -m rag.profile                               # 2. build profile.md
python scripts/fetch_jobs.py                        # 3. download jobs
python -m rag.jobs                                  # 4. clean and index the jobs
python match.py                                     # 5. show and score the top 20
```

**Read `profile.md` after step 2 and correct any mistakes.** Every later step trusts it. Running step 2
again with `--force` replaces the file, including your corrections.

For new jobs, repeat steps 3 to 5. If you change `watched` or `max_age_days`, do the same. After any other
change to `prefs.json`, only step 5 is needed.

Options for `match.py`:

| Option | What it does |
|---|---|
| `--show-query` | Print the search query and stop |
| `--no-llm` | Search only: no AI call and no key needed |
| `--no-fresh` | Don't favour newer jobs |
| `--model NAME` | Use another Gemini model |
| `--profile FILE`, `--prefs FILE` | Use other input files |

## Measure the matching

```bash
python evaluate.py --label     # answer y or n: would you apply for this job?
python evaluate.py             # precision@10 for each search setup
```

Precision@10 is how many of the top 10 jobs you marked as a good fit. Labels are saved in
`eval/labels.json` and each result table is added to `eval/results.md`. Add `--no-llm` to both commands to
test only the setups that need no key.

## How it works

1. **Profile.** Records from all sources are merged and duplicates removed. Each item gets a short ID, such
   as `E1` for a job or `P2` for a project.
2. **Jobs.** Listings from the three platforms are saved in one format. The code then removes HTML and
   duplicates, and picks out cities, years of experience and skills.
3. **Filter.** Jobs with the wrong location, experience range, age or title are removed.
4. **Hybrid search.** Vector search (MiniLM) finds similar meaning, and keyword search (TF-IDF) finds exact
   words. Reciprocal rank fusion joins the two lists, and newer jobs get a small boost.
5. **AI scoring.** Gemini gives each top job a score, reasons and missing skills. The code drops any reason
   that cites an ID not in the profile, and any "missing" skill the profile already has. Scores are saved,
   so an unchanged job isn't scored twice.

## Files

```
match.py                    builds the query, searches and prints the matches
evaluate.py                 compares search setups using your labels
prefs.json                  the jobs you want
scripts/scrape_github.py    GitHub projects → data/github/
scripts/fetch_jobs.py       job boards → data/jobs/jobs.jsonl
rag/load.py                 reads resumes, LinkedIn and other documents
rag/utils/linkedinutils.py  reads the LinkedIn ZIP
rag/chunk.py                splits long text
rag/profile.py              merges everything into profile.md
rag/jobs.py                 cleans and indexes the jobs
rag/embed.py                MiniLM and TF-IDF vectors
rag/store.py                saves and searches vectors with NumPy
rag/search.py               filters and hybrid search
rag/rerank.py               Gemini scoring and checks
```

## Privacy

- `data/`, `profile.md`, `index/`, `output/` and `.env` are ignored by git. `prefs.json` is **not**, so
  don't put private details in it.
- AI scoring sends your profile to Google. The name at the top and all links are removed first, but
  employers, projects and education are sent. On Gemini's free tier, Google may use this data to improve
  its products. Use `--no-llm` to keep your profile on your computer.

## Limits

- The city list covers India, and the skill list covers software. For other places or professions, edit
  `CITIES` and `SKILLS` in `rag/jobs.py` and the remote-job rules in `rag/search.py`.
- Only companies on Greenhouse, Lever or Ashby can be fetched.
- Match quality hasn't been measured yet. The next step is to label 30 to 50 jobs by hand and check how
  many of the top 10 are good matches.

## Common problems

| Problem | Fix |
|---|---|
| `No module named 'rag'` | Run the command from the project folder, using `python -m` where shown |
| Gemini error 503 | Google's servers are busy. Try again later, or use `--no-llm` |
| Few or no matches | Widen `cities`, the years range or `max_age_days`, or add more boards |
