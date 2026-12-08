# PathVQA RAG: Vector Database + Retrieval-Augmented Generation for Pathology Images

**CS 594: Vector Databases, UIC, Fall 2026 (Instructor: A. Asudeh)**

📹 **Video demonstration:** _TODO: add Google Drive link ("Anyone with the link" can view)_

> ⚠️ Research / education prototype. Not a medical device. Outputs are generated from descriptions of *similar
> textbook cases* and are **not** a diagnosis of the query image.

---

## 1. Team

| Member | Contributions |
|---|---|
| **Vipul Patil** (solo) | Problem framing and all design decisions (QA→sentence descriptions; train-in-DB / test-for-eval split; one vector per unique image; PLIP joint image+text space; Milvus Lite as the app DB plus FAISS for the index comparison; FLAT/HNSW/IVF; k = 5 vs 10; qwen3 4B vs 8B selectable in the UI; strict "NOT FOUND" guardrail with similar-case warnings; held-out QA as the end-to-end evaluation; Streamlit UI), running and checking experiments, review of all code, documentation and video. Implementation was written with Claude Code from these decisions (with instructor permission); see [AI_USAGE.md](AI_USAGE.md). |

## 2. Project description

Pathology images carry rich visual information but rarely come with descriptive text. This project asks:
**can we produce useful descriptive information about an undescribed pathology image by finding visually similar
images that *do* have descriptions, and letting an LLM summarise only what those similar cases say?**

The system:

1. builds a text description for every training image from its PathVQA question–answer pairs,
2. embeds images and descriptions with **PLIP** (pathology CLIP) into one 512-d space,
3. stores them in a **Milvus Lite** vector database (HNSW, cosine),
4. for a query image (or text), retrieves the top-k similar cases,
5. asks a local LLM (**qwen3 4B or 8B via Ollama**) to describe findings or answer a question using **only**
   those cases, answering `NOT FOUND` instead of guessing,
6. shows the similar cases, their similarity scores, and safety warnings in a **Streamlit** app.

Main functionality: image→image search, text→image (cross-modal) search, text→description search,
"describe from similar cases", "ask a question", model and k selection, weak-match warnings.

## 3. Dataset and assumptions

**PathVQA** ([flaviagiammarino/path-vqa](https://huggingface.co/datasets/flaviagiammarino/path-vqa)): pathology
images from textbooks and PEIR, each with several QA pairs (yes/no and open-ended).

| | QA rows | unique images | role |
|---|---|---|---|
| train | 19,654 | **2,599** | inserted into the vector DB (images + descriptions) |
| test | 6,719 | **858** | queries for evaluation; QA pairs kept in `data/test_qa.json`, **never inserted** |
| validation | 6,259 | 832 | not used |

Assumptions and data decisions:
- **No captions exist**, so a description = the image's QA pairs rewritten as sentences by deterministic rules
  (`src/pathrag/describe.py`), e.g. `is the lesion malignant? → no` becomes *"The lesion is not malignant."*.
  Questions no rule covers become *"Question? Answer."* so no information is lost or invented.
  Median: 7 sentences / 296 characters per image.
- **One vector per unique image.** PathVQA repeats each image once per question; rows are grouped by the MD5 of the
  image bytes so an image cannot fill the top-k with copies of itself.
- **Leakage check:** 0 test images are byte-identical to a train image, but **22 are near-duplicates**
  (PLIP cosine ≥ 0.98 to a train image). They are excluded from evaluation.
- The test image's own QA pairs are the ground truth; the system only ever sees *other* images' descriptions.

## 4. System architecture

```mermaid
flowchart TB
    subgraph OFF["🗂️ OFFLINE: build the database (scripts 01-02)"]
        direction LR
        DS[("PathVQA<br/>train split<br/>19,654 QA rows")]
        GRP["Group rows by image<br/>(MD5 of image bytes)<br/>→ 2,599 unique images"]
        DESC["QA pairs → sentences<br/>(rule-based, no LLM)"]
        PI1["PLIP image encoder<br/>→ image_vec 512-d"]
        PT1["PLIP text encoder<br/>mean of sentence vectors<br/>→ text_vec 512-d"]
        DS --> GRP
        GRP -->|images| PI1
        GRP -->|QA pairs| DESC --> PT1
    end

    DB[("🗄️ Milvus Lite · collection pathvqa_train<br/>id · image_vec · text_vec · description · image_path<br/>HNSW index · cosine")]
    TEST[("PathVQA test split<br/>858 images + QA pairs<br/>never in the DB")]

    subgraph ON["⚡ ONLINE: answer a query (Streamlit app / eval)"]
        direction LR
        QI["🖼️ Query image"]
        QT["🔤 Query text"]
        PE["PLIP encoder<br/>image or text"]
        SRCH["Top-k search<br/>k = 5 / 10"]
        CHK["⚠️ Weak-match check<br/>top-1 cosine vs threshold"]
        LLM["🤖 qwen3 4B / 8B<br/>via Ollama<br/>use only the cases,<br/>else NOT FOUND"]
        UI["🖥️ Streamlit UI<br/>answer + similar cases<br/>+ warnings"]
        QI --> PE
        QT --> PE
        PE --> SRCH --> CHK --> LLM --> UI
    end

    OFF ==>|insert vectors + metadata| DB
    DB <==>|similarity search| ON
    TEST -.->|queries + ground truth| ON

    classDef store fill:#e8f0fe,stroke:#2a6fdb,color:#000;
    classDef model fill:#fff4e5,stroke:#e07b39,color:#000;
    classDef guard fill:#fdecea,stroke:#c62828,color:#000;
    class DS,DB,TEST store;
    class PI1,PT1,PE,LLM model;
    class CHK guard;
```

Details: [docs/architecture.md](docs/architecture.md).

## 5. Implementation details

| Component | Choice | Why |
|---|---|---|
| Embedder | PLIP `vinid/plip` (CLIP ViT-B/32 fine-tuned on pathology image–text pairs), 512-d, L2-normalised | pathology-specific; images and text share one space, so text queries work too |
| Description vector | mean of per-sentence PLIP text vectors, renormalised | CLIP text input is capped at 77 tokens; one long string would silently drop most sentences |
| Vector DB (app) | **Milvus Lite** (`pymilvus` 3.0, `milvus-lite` 3.2), one collection, two vector fields | real vector DB with schema, metadata fields and ANN indexes, runs from a local file |
| Index (app) | HNSW, M=16, efConstruction=200, ef=64, COSINE | recall@10 = 0.9999 vs exact search in our benchmark |
| Index comparison | **FAISS** (Flat / HNSW / IVF-Flat) and **Milvus Lite** (FLAT / HNSW / IVF_FLAT) | see the effect of approximate search on recall and latency |
| LLM | `qwen3:4b-instruct` and `qwen3:8b` via Ollama, temperature 0, thinking disabled | local, free, selectable in the UI |
| Guardrail | system prompt: use only the reference cases, no outside knowledge, reply exactly `NOT FOUND` when unsupported, short answers; UI warning banner; weak-match warning when the top-1 similarity is below the 5th percentile of real test queries | healthcare domain: abstaining is better than a confident wrong answer |
| UI | Streamlit | quick interactive demo |

Milvus schema: `id` INT64 (PK), `image_vec` FLOAT_VECTOR(512), `text_vec` FLOAT_VECTOR(512), `description` VARCHAR,
`image_path` VARCHAR, `split` VARCHAR, `n_qa` INT64.

Code layout:

```
src/pathrag/   config.py  describe.py  data.py  embed.py  milvus_store.py  llm.py  rag.py
scripts/       01_prepare_data.py  02_build_index.py  03_benchmark_retrieval.py  04_eval_rag.py  05_make_plots.py
app/           streamlit_app.py
tests/         unit tests for the QA→sentence rules and answer scoring
results/       all numbers and figures reported below
```

## 6. Installation and execution

Tested on Ubuntu, Python 3.12, CPU for PLIP, a 2 GB NVIDIA GPU for Ollama (optional). About 3 GB of disk
(dataset cache + images + PLIP); the qwen3 models are 2.5 GB and 5.2 GB.

```bash
git clone https://github.com/UIC-CS594-Fall2026/Pathology_RAG_Programming_Project.git
cd Pathology_RAG_Programming_Project
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

# LLMs (install Ollama from https://ollama.com first)
ollama pull qwen3:4b-instruct
ollama pull qwen3:8b

python scripts/01_prepare_data.py        # download PathVQA, build descriptions + test QA JSON   (~2 min)
python scripts/02_build_index.py         # PLIP embeddings + Milvus Lite collection               (~6 min on CPU)
python scripts/03_benchmark_retrieval.py # FAISS vs Milvus index benchmark + retrieval quality    (~1 min)
python scripts/04_eval_rag.py            # end-to-end RAG eval (resumable)                         (~2 h on our hardware)
python scripts/05_make_plots.py          # figures in results/
pytest                                   # unit tests

streamlit run app/streamlit_app.py       # the demo UI
```

Notes:
- Milvus Lite allows **one process per DB file**. Stop the Streamlit app before running scripts 02/04, and vice versa.
- Configuration lives in `src/pathrag/config.py`; paths, the PLIP model, the Milvus index type and the Ollama host
  can be overridden with environment variables (`PATHRAG_DATA`, `PATHRAG_MILVUS_DB`, `PATHRAG_MILVUS_INDEX`,
  `OLLAMA_HOST`, ...).
- `python scripts/04_eval_rag.py --n-per-type 20 --models qwen3:4b-instruct` gives a quick, smaller run.

## 7. Evaluation

Full methodology, tables and discussion: [docs/evaluation.md](docs/evaluation.md).

**Headline results**

- **Retrieval finds relevant cases.** For 67% of test images, at least one held-out open-ended answer appears in
  the descriptions of the top-5 PLIP neighbours (random neighbours: 20%). At k=10: 74% vs 36%.
- **Approximate indexes cost almost nothing at this scale.** HNSW reaches recall@10 ≥ 0.998 with ef ≥ 32 in
  both FAISS and Milvus Lite; IVF is sensitive to `nprobe` (0.47–0.56 at nprobe=1, ≥ 0.98 at nprobe=16).
- **The no-context guardrail holds.** Without retrieved cases both LLMs answered `NOT FOUND` for 100% of questions.
- **End to end (qwen3:4b, 75 yes/no + 75 open test questions):**
  - yes/no answers are high-precision but low-coverage: 37 of 37 answers correct across k=5 and k=10, but only 23–27% of questions answered, below the "always yes" baseline (57%) on overall accuracy;
  - open-ended "contains" accuracy is 32% with PLIP neighbours vs 1% with random cases;
  - k=10 vs k=5 gives fewer but more precise open answers (exact match when answered 29% vs 22%).
- **qwen3:8b** (shared subset of 40 + 40) was not clearly better than 4B and was much slower.
- **Main weakness:** given *irrelevant* (random) cases, the 4B model still answered 60% of open questions wrongly instead of abstaining. The prompt guardrail stops answers without evidence but not answers from wrong evidence, so the app adds similarity-based warnings and always shows the cases.

Details: [docs/evaluation.md](docs/evaluation.md#4-end-to-end-rag-evaluation).

![retrieval](results/retrieval_answer_recall.png)
![index benchmark](results/index_benchmark.png)
![rag results](results/rag_results.png)

**Limitations (summary):** descriptions are built from QA pairs, not real captions; PathVQA questions are often
image-specific, so neighbours rarely support a yes/no answer and the strict guardrail lowers coverage; PLIP
text→image matching is weak compared with text→text; the dataset is small (2.6k vectors), so the index
benchmark says little about large-scale behaviour; string-match scoring of open answers misses synonyms; the
LLM runs mostly on CPU here. See [docs/evaluation.md](docs/evaluation.md#6-limitations).

## 8. AI usage disclosure

See [AI_USAGE.md](AI_USAGE.md).
