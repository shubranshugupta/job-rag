"""STEP 5: Generate.

Retrieval found the relevant chunks. Now we paste them into a prompt and
ask Claude to answer ONLY from that context and cite sources. This is
the "augmented generation" part of RAG.

Experiment: change SYSTEM_PROMPT, or drop the "say you don't know" rule,
and see how often the model starts making things up.
"""
import anthropic

MODEL = "claude-opus-5-5"

SYSTEM_PROMPT = """You answer questions using only the numbered context passages you are given.
Rules:
- Use only facts from the context. If the context does not contain the answer, say "I don't know based on these documents."
- After each claim, cite the passage number(s) in square brackets, like [2].
- Keep the answer short and direct."""


def build_prompt(question: str, chunks: list[dict]) -> str:
    passages = []
    for i, c in enumerate(chunks, start=1):
        passages.append(f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}")
    context = "\n\n".join(passages)
    return f"<context>\n{context}\n</context>\n\nQuestion: {question}"


def answer(question: str, chunks: list[dict]) -> str:
    # Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile.
    client = anthropic.Anthropic()
    try:
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            output_config={"effort": "low"},  # simple lookup task: low effort is fast and cheap
            # If a safety classifier declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": build_prompt(question, chunks)}],
        )
    except (TypeError, anthropic.AuthenticationError) as e:
        raise SystemExit(
            f"Could not call Claude ({e}).\n"
            "Sign in with `ant auth login` or set ANTHROPIC_API_KEY, "
            "or add --no-llm to see retrieval only."
        )
    if response.stop_reason == "refusal":
        return "(The model declined to answer this question.)"
    return "".join(block.text for block in response.content if block.type == "text")
