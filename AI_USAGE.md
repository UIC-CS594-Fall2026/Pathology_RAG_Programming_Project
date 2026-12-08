# AI Usage Disclosure

AI tools were used in this project, both for ideation and to write the implementation. The instructor
confirmed in class that having Claude Code write code from the student's own design is allowed. Each use is
listed below with what was asked, what it affected, and how the output was checked.

## 1. Claude (claude.ai chat), model not recorded

| Date | What I asked | What Claude produced | Effect on the project |
|---|---|---|---|
| 1 Nov 2026 | Pasted the project description; asked what could be experimental beyond "retrieve similar images and descriptions". | Suggested: build descriptions from each image's QA pairs (PathVQA has no captions); evaluate with held-out test QA pairs; baselines (no-context LLM, random neighbours, oracle); index sweep Flat vs HNSW vs IVF-PQ; abstention; cross-modal search; encoder comparison; near-duplicate check. | Ideas I then chose from. Adopted: QA→description, held-out QA evaluation, no-context and random-neighbour baselines, index comparison, near-duplicate check. Not adopted: IVF-PQ, oracle baseline, risk–coverage curve, patch-level retrieval, encoder comparison. |
| 1 Nov 2026 | Asked for a build-plan document and whether Claude Code could build it. | A build plan (architecture, stack, phases, repo layout, risks) and advice to review every diff and check the course AI policy. | Used as a reference only; the final stack differs (Milvus Lite + FAISS instead of FAISS/Qdrant; Streamlit instead of Gradio). |
| 1 Nov 2026 | How to set up Claude Code in VS Code. | Installation steps. | Environment only. |
| 1 Nov 2026 | Difference between PLIP and CLIP. | Concept explanation (PLIP = CLIP fine-tuned on pathology). | Understanding only. |
| 16 Nov 2026 | My own ideas: multiple embedders, an extra dataset, post-retrieval reranking. | Comments: fusion mainly helps recall; suggested ARCH / Quilt-1M; reranking options. | Not implemented (time). |

## 2. Claude Code (VS Code extension), model Claude Opus 5.5, 6–7 Dec 2026

**Design decisions made by me** (given to Claude Code as instructions): QA pairs rewritten as sentences;
train split in the DB and a test subset for evaluation; one vector per unique image; PLIP with images and text in
one space and typed text queries in the UI; Milvus Lite as the database plus FAISS for comparing FLAT, HNSW and
IVF; k = 5 and 10 compared; qwen3 4B and 8B selectable in the UI; a strict guardrail (answer `NOT FOUND` when not
supported, no hallucination, show similar cases with a warning); end-to-end evaluation with the test image's own
QA pairs within a 1–2 hour budget; Streamlit UI.

**What Claude Code did:**
- **Repository and environment:** explained the course requirements from the assignment PDF, cloned the course
  repository, created the virtual environment, installed dependencies (chose CPU-only PyTorch to save disk), wrote
  `pyproject.toml`, `requirements.txt` and the `.gitignore` additions.
- **Implementation (all code in `src/pathrag/`, `scripts/`, `app/`, `tests/`)** written by Claude Code from my
  decisions above. Implementation-level choices it proposed, which I accepted:
  - grouping images by MD5 of their bytes,
  - the specific sentence-rewrite rules,
  - averaging per-sentence text embeddings because of CLIP's 77-token limit,
  - the Milvus schema fields,
  - HNSW / IVF parameter values and sweeps,
  - the wording of the guardrail prompts,
  - the weak-match threshold (5th percentile of test top-1 similarity),
  - the near-duplicate threshold (0.98),
  - the evaluation sample size (75 yes/no + 75 open questions) and the run plan; for qwen3:8b, a 40 + 40
    subset of the same questions after timing showed 30–50 s per call (I approved this change),
  - the extra "answer recall" retrieval metric and the yes/no majority baseline.
- **Debugging during the session:**
  - a wrong "where is X located" sentence rule, caught in the data output and fixed, with unit tests added;
  - Milvus returning fewer than k results for IVF with small `nprobe` (handled and reported);
  - the Milvus Lite single-process file lock (documented, with a clearer error in the app);
  - a deprecated Streamlit argument.
- **Documentation:** drafted `README.md`, `docs/architecture.md`, `docs/evaluation.md` and this file.

**How the output was verified:**
- unit tests (`pytest`) for the sentence rules and the answer scoring;
- manually inspected generated descriptions, retrieved neighbours and LLM answers on sample test images;
- headless tests of the Streamlit app (image and text queries);
- checked that the results are plausible (for example that HNSW recall rises with `ef`, that random neighbours score
  far below PLIP neighbours, and that the no-context run abstains);
- all numbers in the documentation come from files in `results/` produced by the scripts.

_TODO (Vipul): add anything else, e.g. edits you made yourself after reviewing the code, and any other AI tools you used._
