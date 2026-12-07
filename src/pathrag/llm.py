"""Ollama client, guard-railed prompts and answer parsing.

Guardrail design (healthcare domain):
  * The model never sees the query image, only descriptions of retrieved similar cases.
  * It must answer ONLY from those cases. If they do not clearly support an answer it
    must reply exactly "NOT FOUND". Abstaining is always acceptable, guessing is not.
  * Temperature 0 (deterministic), short outputs, no outside medical knowledge.
  * The UI adds a non-removable warning that output is not a diagnosis.
"""
import re

import ollama

from . import config

QA_SYSTEM = f"""You are a cautious pathology education assistant.
You CANNOT see the query image. You only get text descriptions of reference cases whose images were found to be visually similar to it. Similar cases often, but not always, share findings with the query image.

Rules:
1. Use ONLY the reference cases. Do not use outside medical knowledge.
2. If the reference cases do not clearly support an answer, reply exactly: {config.NOT_FOUND}
3. Never guess. Answering {config.NOT_FOUND} is always acceptable and is better than a wrong answer.
4. If the question is a yes/no question, reply with exactly one word: yes, no, or {config.NOT_FOUND}.
5. Otherwise reply with a short phrase of 1-5 words taken from the reference cases, or {config.NOT_FOUND}.
6. Output only the answer, with no explanation."""

DESCRIBE_SYSTEM = f"""You are a cautious pathology education assistant.
You CANNOT see the query image. You only get text descriptions of reference cases whose images were found to be similar to the query.

Write a short summary (at most 5 bullet points) of findings that are reported in the reference cases.
Rules:
1. Use ONLY facts stated in the reference cases. No outside medical knowledge, no new findings.
2. Cite the supporting case numbers for every bullet, e.g. "(cases 1, 3)".
3. Prefer findings that several cases agree on. If the cases disagree or describe unrelated tissue, say so plainly.
4. Never state a diagnosis for the query image as fact. Phrase findings as "similar cases show ...".
5. If the cases contain nothing useful, reply exactly: {config.NOT_FOUND}"""

NO_CONTEXT_NOTE = "No reference cases were retrieved."


def format_cases(hits: list[dict], max_chars_per_case: int = 1200) -> str:
    if not hits:
        return NO_CONTEXT_NOTE
    blocks = []
    for i, h in enumerate(hits, 1):
        desc = h["description"]
        if len(desc) > max_chars_per_case:
            desc = desc[:max_chars_per_case].rsplit(" ", 1)[0] + " ..."
        blocks.append(f"[Case {i} | similarity {h['score']:.3f}]\n{desc}")
    return "\n\n".join(blocks)


def qa_prompt(question: str, hits: list[dict]) -> str:
    return f"Reference cases:\n{format_cases(hits)}\n\nQuestion about the query image: {question}\nAnswer:"


def describe_prompt(hits: list[dict], user_query: str | None = None) -> str:
    extra = f"\n\nThe user searched for: {user_query}" if user_query else ""
    return f"Reference cases:\n{format_cases(hits)}{extra}\n\nSummary of findings in similar cases:"


def chat(model: str, system: str, user: str, max_tokens: int = 32) -> str:
    client = ollama.Client(host=config.OLLAMA_HOST)
    kwargs = dict(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        options={"temperature": 0, "num_predict": max_tokens, "num_ctx": 4096, "seed": 0},
        keep_alive="30m",
    )
    try:
        resp = client.chat(think=False, **kwargs)  # qwen3:8b is a "thinking" model: turn it off
    except ollama.ResponseError as e:
        if "think" not in str(e).lower():
            raise
        resp = client.chat(**kwargs)  # model without a thinking switch
    text = resp["message"]["content"]
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def answer_question(model: str, question: str, hits: list[dict]) -> str:
    return chat(model, QA_SYSTEM, qa_prompt(question, hits), max_tokens=24)


def describe_cases(model: str, hits: list[dict], user_query: str | None = None) -> str:
    return chat(model, DESCRIBE_SYSTEM, describe_prompt(hits, user_query), max_tokens=300)


def installed_models() -> list[str]:
    try:
        return [m["model"] for m in ollama.Client(host=config.OLLAMA_HOST).list()["models"]]
    except Exception:
        return []


# ---------- answer normalisation / metrics ----------

def normalize(text: str) -> str:
    t = text.lower().strip()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\b(a|an|the)\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_abstain(pred: str) -> bool:
    return "not found" in pred.lower() or not pred.strip()


def parse_yes_no(pred: str) -> str | None:
    """'yes' / 'no' / None (abstained or unparseable)."""
    if is_abstain(pred):
        return None
    first = normalize(pred).split(" ")[0] if normalize(pred) else ""
    return first if first in {"yes", "no"} else None


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return 0.0
    common = sum(min(p.count(w), g.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def contains_match(pred: str, gold: str) -> bool:
    p, g = normalize(pred), normalize(gold)
    return bool(p) and bool(g) and (g in p or p in g)
