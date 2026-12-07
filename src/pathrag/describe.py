"""Turn PathVQA question-answer pairs into declarative sentences.

PathVQA has no captions, only QA pairs. Each unique image's QA pairs are rewritten
into short sentences and joined into one "description" that is stored in the
vector DB and shown to the LLM. The rewrite is rule-based (no LLM), so it is
deterministic and cannot invent findings. Questions that match no rule fall back
to the readable form "Question? Answer."
"""
import re

YES_NO = {"yes", "no"}
BE_VERBS = {"is", "are", "was", "were"}
PRONOUN_SUBJECTS = {"this", "these", "that", "those", "it", "there", "they"}
ARTICLES = {"the", "a", "an"}

# (regex on the lower-cased question without "?", template using {a} for the answer)
OPEN_TEMPLATES = [
    (re.compile(r"^what does (this|the) (image|picture|photo|slide|section) (show|depict|demonstrate|illustrate)$"),
     "This image shows {a}."),
    (re.compile(r"^what (is|are) (shown|present|seen|visible|illustrated|depicted|noted)$"),
     "{A} {v1} {v2}."),
    (re.compile(r"^what (is|are) (shown|present|seen|visible|illustrated|depicted|noted) (in|on) (this|the) (image|picture|section|slide)$"),
     "{A} {v1} {v2} in this image."),
    (re.compile(r"^how (is|are) (.+)$"),
     "{S} {v1} {a}."),
]

# "where are X (located|found|seen)?" -> "X are located: <answer>."
WHERE_RE = re.compile(r"^where (is|are|was|were) (.+?)(?: (located|found|seen|present|situated))?$")


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def _clean_q(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip()).rstrip("?").strip()


def yes_no_sentence(question: str, answer: str) -> str:
    q = _clean_q(question)
    words = q.split()
    neg = answer.strip().lower() == "no"
    if len(words) >= 3 and words[0].lower() in BE_VERBS:
        aux = words[0].lower()
        if words[1].lower() in PRONOUN_SUBJECTS:
            subj, rest = words[1:2], words[2:]
        elif words[1].lower() in ARTICLES:
            subj, rest = words[1:3], words[3:]
        else:
            subj, rest = None, None
        if subj and rest:
            middle = f"{aux} not" if neg else aux
            return f"{_cap(' '.join(subj))} {middle} {' '.join(rest)}."
    # fallback keeps the original question so nothing is lost or distorted
    return f"{_cap(q)}? {'No' if neg else 'Yes'}."


def open_sentence(question: str, answer: str) -> str:
    q = _clean_q(question)
    ql = q.lower()
    a = answer.strip()
    m = WHERE_RE.match(ql)
    if m:
        verb, subj, part = m.groups()
        return f"{_cap(subj)} {verb} {part or 'located'}: {a}."
    for pattern, template in OPEN_TEMPLATES:
        m = pattern.match(ql)
        if not m:
            continue
        g = m.groups()
        return template.format(
            a=a, A=_cap(a),
            v1=g[0] if g else "", v2=g[1] if len(g) > 1 else "",
            S=_cap(g[1]) if len(g) > 1 else "",
        )
    return f"{_cap(q)}? {_cap(a)}."


def qa_to_sentence(question: str, answer: str) -> str:
    if answer.strip().lower() in YES_NO:
        return yes_no_sentence(question, answer)
    return open_sentence(question, answer)


def build_description(qa_pairs: list[dict]) -> list[str]:
    """Return de-duplicated sentences (order preserved) for one image's QA pairs."""
    seen, sentences = set(), []
    for qa in qa_pairs:
        s = qa_to_sentence(qa["question"], qa["answer"])
        key = s.lower()
        if key not in seen:
            seen.add(key)
            sentences.append(s)
    return sentences
