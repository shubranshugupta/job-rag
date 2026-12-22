# RAG starter: learn Retrieval-Augmented Generation from scratch

A tiny RAG system in about 300 lines of plain Python, with no framework, so you
can see every step. It ships with the four Rizzume PDFs in `data/` as sample
data, plus 18 test questions about them.

```
question ──► embed ──► search index ──► top-k chunks ──► prompt + Claude ──► answer with [citations]
                          ▲
data/*.pdf ──► load ──► chunk ──► embed ──► index/   (built once by ingest.py)
```

## Setup (5 minutes)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Credentials for the Claude step (Step 5). Either:
ant auth login                       # browser sign-in to the Claude Console, no key to copy
# or
export ANTHROPIC_API_KEY=sk-ant-...  # key from https://platform.claude.com
```

Steps 1 to 4 and retrieval-only evaluation need no API key at all.

## Run it

```bash
python ingest.py                                   # build the index from data/
python ask.py "How does login work in Rizzume?"    # search + answer with citations
python ask.py                                      # interactive mode
python evaluate.py                                 # score the whole system
```

Useful flags: `ask.py --no-llm` (retrieval only, free), `ask.py --show-prompt`
(see exactly what Claude receives), `--k 6` (retrieve more chunks).

## Learn it step by step

Read each file, run the command next to it, and look at the output before
moving on.

| Step | File | What to learn | Try this |
|---|---|---|---|
| 1. Load | `rag/load.py` | PDFs become text pages that remember their file and page number | `python -c "from rag.load import load_documents as l; p=l('data'); print(len(p)); print(p[0]['text'][:500])"` |
| 2. Chunk | `rag/chunk.py` | Long text is cut into overlapping windows small enough to match one question | `python ingest.py --chunk-size 100` vs `--chunk-size 800`, then open `index/chunks.json` |
| 3. Embed | `rag/embed.py` | Text becomes a vector; similar meaning means nearby vectors | Compare `--embedder tfidf` (keyword matching, written by hand) with the default `minilm` (neural) |
| 4. Search | `rag/store.py` | Search is a dot product plus a sort; a vector DB is this, made fast | `python ask.py "Who can use the server's Gemini key?" --no-llm` and read the scores |
| 5. Generate | `rag/generate.py` | Retrieved chunks are pasted into a prompt with "answer only from this context" | `python ask.py "What is the capital of France?" --show-prompt` should say it doesn't know |
| 6. Evaluate | `evaluate.py` | Score retrieval and answers separately, so you know which half to fix | Change one setting, re-run, compare numbers |

## Experiments worth doing

Run `python evaluate.py --no-llm` after each change (it's free). Our results
with the keyword embedder, as a baseline to beat:

| Setting | Retrieval hit rate |
|---|---|
| `--embedder tfidf --chunk-size 300 --overlap 50` | 13/17 (76%) |
| `--embedder tfidf --chunk-size 100 --overlap 20` | 10/17 (59%) |
| `--embedder tfidf --chunk-size 600 --overlap 20` | 11/17 (65%) |
| `--embedder minilm` (default) | run it and fill this in |

Then try:

1. **Raise k**: `python evaluate.py --no-llm --k 8`. More chunks means more hits, but a longer, costlier prompt.
2. **Break the prompt**: delete the "say you don't know" rule in `rag/generate.py` and ask about France again.
3. **Add your own data**: drop resumes, notes or `.md`/`.txt` files into `data/`, re-run `ingest.py`, and write questions about them in `eval/questions.json`.
4. **Look at the misses**: for each MISS, run that question with `ask.py --no-llm` and ask why the right chunk lost. Usually the question uses different words than the document ("frontend framework" vs "React + TypeScript"), which is exactly what neural embeddings and hybrid search fix.

## What comes next (after you understand this)

1. **Real vector store**: replace `rag/store.py` with pgvector in PostgreSQL (Rizzume already uses it) or Chroma.
2. **Better retrieval**: hybrid search (keyword plus vector scores), metadata filters (by source or date), and a reranker on the top 20.
3. **Smarter chunking**: split on headings and paragraphs instead of fixed word counts.
4. **Many users**: put it behind a Django or FastAPI endpoint with AuthCore login, store a `user_id` on every chunk, and always filter searches by it so users only see their own data. Run ingestion as a background job.
5. **Frameworks**: only now look at LlamaIndex or LangChain, and you'll recognise every piece they hide.

## Files

```
data/                  your documents (Rizzume PDFs included as samples)
eval/questions.json    test questions with the expected source document and keywords
rag/load.py            Step 1
rag/chunk.py           Step 2
rag/embed.py           Step 3 (TF-IDF by hand + MiniLM)
rag/store.py           Step 4 (NumPy "vector database")
rag/generate.py        Step 5 (Claude, model claude-opus-5-5)
ingest.py              runs steps 1 to 4 and saves index/
ask.py                 asks one question, or interactive mode
evaluate.py            Step 6
```

Note: the Claude call uses server-side refusal fallbacks (`fallbacks="default"`),
so if a safety check declines a request it is retried on another model
automatically. Rizzume itself uses Gemini; only `rag/generate.py` would change
to swap providers.
