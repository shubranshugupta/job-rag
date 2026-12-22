"""STEP 2: Chunk.

An embedding of a whole 20-page PDF is too blurry to match a specific
question, so we cut the text into small overlapping windows.

We count words, not tokens, to keep it simple (1 token ~= 0.75 words,
so 300 words ~= 400 tokens). Overlap means a sentence that falls on a
boundary still appears whole in at least one chunk.

Experiment: try chunk_size 100, 300, 800 and watch evaluate.py's scores.
"""


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    words = text.split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        window = words[start:start + chunk_size]
        chunks.append(" ".join(window))
        if start + chunk_size >= len(words):
            break
    return chunks


def chunk_pages(pages: list[dict], chunk_size: int = 300, overlap: int = 50) -> list[dict]:
    chunks = []
    for page in pages:
        for piece in chunk_text(page["text"], chunk_size, overlap):
            chunks.append({
                "id": len(chunks),
                "source": page["source"],
                "page": page["page"],
                "text": piece,
            })
    return chunks
