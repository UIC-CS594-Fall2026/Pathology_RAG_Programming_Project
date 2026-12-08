# AI Usage Disclosure

## Tools

| Tool | Model | Used for |
|---|---|---|
| Claude chat (claude.ai, Anthropic) | Claude (model not recorded) | Brainstorming experiment ideas, a build-plan draft, concept questions (PLIP vs CLIP), VS Code setup (1 and 16 Nov 2026) |
| Claude Code, VS Code extension (Anthropic) | Claude Opus 5.5 | Explaining the assignment requirements, repo and environment setup, writing the code from my design, debugging, running and summarising experiments, documentation drafts, git command suggestions (6–7 Dec 2026) |

The instructor confirmed in class that having Claude Code write code from the student's own design is allowed.

Note: PLIP (`vinid/plip`), Milvus Lite, FAISS, Ollama and qwen3 are components of the system, not tools used to develop it.

## Usage summary

| Area | What the AI did | Files affected | How I verified / modified it |
|---|---|---|---|
| Ideation (Claude chat) | Suggested: QA pairs as descriptions, held-out QA as the judge, no-context / random baselines, an index sweep, abstention, near-duplicate check; commented on my own ideas (multiple embedders, extra datasets, reranking) | none (ideas only) | I chose what to use. Adopted: QA→description, held-out QA evaluation, no-context and random baselines, index comparison, near-duplicate check. Not adopted: IVF-PQ, oracle baseline, risk–coverage curve, patch retrieval, encoder comparison, reranking |
| Setup | Read the assignment PDF and explained requirements; cloned the course repo; created the venv; installed dependencies (CPU-only PyTorch to save disk) | `pyproject.toml`, `requirements.txt`, `.gitignore` | I confirmed the environment, dataset and models loaded |
| Data preparation | Grouped PathVQA rows by image (MD5), wrote the rule-based QA→sentence converter, kept test QA in a separate JSON, saved images | `src/pathrag/describe.py`, `src/pathrag/data.py`, `scripts/01_prepare_data.py`, `tests/` | I checked the generated descriptions; a wrong "where is X located" rule was found in the output and fixed; unit tests pass |
| Embeddings + vector DB | PLIP image/text encoding (mean of sentence vectors because of the 77-token limit), Milvus Lite schema and HNSW index, near-duplicate check (cosine ≥ 0.98) | `src/pathrag/embed.py`, `src/pathrag/milvus_store.py`, `scripts/02_build_index.py` | I checked row counts (2,599) and sample retrievals |
| RAG + guardrail | Ollama client, guard-railed prompts (use only the cases, else `NOT FOUND`), weak-match threshold (5th percentile of test top-1 similarity), answer scoring | `src/pathrag/llm.py`, `src/pathrag/rag.py`, `src/pathrag/config.py` | I tested answers and NOT FOUND cases on test images; the guardrail behaviour follows my requirement |
| Evaluation | FAISS + Milvus Lite FLAT/HNSW/IVF benchmark, retrieval "answer recall" check, end-to-end RAG eval (resumable), plots; proposed sample sizes and, after timing, a 40 + 40 subset for qwen3:8b | `scripts/03_benchmark_retrieval.py`, `scripts/04_eval_rag.py`, `scripts/05_make_plots.py`, `results/` | I approved the run plan and the 8B subset; all numbers in the docs come from `results/` |
| Frontend | Streamlit app: image and text queries, model and k selection, disclaimer, weak-match and NOT FOUND messages, similar-case gallery | `app/streamlit_app.py` | Headless app tests by Claude Code; I tested it in my browser while recording the demo |
| Debugging | Milvus returning fewer than k hits for IVF with small `nprobe`; Milvus Lite single-process file lock (added a clear error message); deprecated Streamlit argument | the files above | Fixes re-run and re-tested |
| Documentation | Drafted the README (including the Mermaid architecture diagram), `docs/architecture.md`, `docs/evaluation.md`, this file, and a video script | `README.md`, `docs/`, `AI_USAGE.md` | I reviewed and edited the wording; limitations are stated in `docs/evaluation.md` |
| Git / GitHub | Suggested commit commands and messages | none | I ran every commit and push myself |

## My own work

- **Design decisions** (given to Claude Code as instructions):
  - descriptions from QA pairs rewritten as sentences;
  - train split in the DB, test subset for evaluation, test QA never in the DB;
  - one vector per unique image;
  - PLIP with images and text in one space, with text queries in the UI;
  - Milvus Lite as the database, plus FAISS to compare FLAT / HNSW / IVF;
  - top-k = 5 vs 10;
  - qwen3 4B and 8B selectable in the UI;
  - a strict guardrail (say NOT FOUND, no hallucination, show similar cases with a warning);
  - held-out QA as the end-to-end evaluation;
  - Streamlit as the UI.
- **Running and reviewing:** I reviewed the code and results, approved changes to the plan, made all commits, and recorded and presented the video demonstration.
- **Implementation code:** written by Claude Code from these decisions.
