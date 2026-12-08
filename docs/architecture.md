# System architecture

## Components

| Module | Role |
|---|---|
| `src/pathrag/data.py` | Loads PathVQA from Hugging Face with raw image bytes, groups QA rows by image MD5, writes `data/train_records.jsonl` (DB rows) and `data/test_qa.json` (held-out eval data), saves image files for the UI. |
| `src/pathrag/describe.py` | Deterministic QA→sentence rules. Yes/no questions with a *be* verb and a clear subject are turned into statements (*"Is this a tumor?" + no → "This is not a tumor."*); common open patterns (*what does this image show*, *what is present*, *where is X*, *how is X*) use templates; everything else becomes *"Question? Answer."*. Duplicate sentences are removed. |
| `src/pathrag/embed.py` | PLIP (`vinid/plip`) image and text encoders via Hugging Face `transformers`; all vectors are L2-normalised so cosine = inner product. Description vectors are the normalised mean of per-sentence vectors (77-token CLIP limit). |
| `src/pathrag/milvus_store.py` | Milvus Lite schema, index creation (FLAT / IVF_FLAT / HNSW, COSINE), batch insert, search. |
| `src/pathrag/llm.py` | Ollama client, the guard-railed system prompts (question answering and description), answer parsing and scoring metrics. |
| `src/pathrag/rag.py` | `PathRAG`: retrieve by image / text / vector, then `ask` or `describe`, plus the weak-match check. Shared by the app and the evaluation. |
| `app/streamlit_app.py` | UI: image tab (held-out test image or upload) and text tab (text→image or text→description), model and k selection, warnings, similar-case gallery. |

## Data flow

**Offline indexing**
1. `01_prepare_data.py`: 19,654 train rows → 2,599 unique images, each with a description; 858 unique test images with their QA pairs.
2. `02_build_index.py`: PLIP image embeddings (train + test), PLIP description embeddings (train), near-duplicate check (test vs train cosine ≥ 0.98), insert 2,599 rows into the Milvus Lite collection `pathvqa_train`.

**Online query**
1. The query image (or text) is encoded with PLIP.
2. Milvus searches `image_vec` (image→image, text→image) or `text_vec` (text→text) with HNSW (ef=64), returning the top-k rows with cosine scores, descriptions and image paths.
3. The weak-match check compares the top-1 cosine with a threshold: for image queries the 5th percentile of real test→train top-1 similarity (0.876), for text→image 0.25, for text→text 0.80. The PLIP cross-modal scale is much lower than image–image.
4. The LLM receives the numbered cases with their similarity and either a question (answer: yes / no / short phrase / `NOT FOUND`) or a request to summarise findings with case citations.
5. The UI always shows the disclaimer, the weak-match warning when triggered, a clear "Not found" box on abstention, and the similar cases so the user can check the evidence.

## Guardrail design

The LLM never sees the query image, only text about *other* images. The prompts therefore:
- restrict the model to the reference cases (no outside medical knowledge),
- make `NOT FOUND` the required output when the cases do not clearly support an answer, and say that abstaining is always acceptable,
- ask for short answers, or bullet points with case citations for descriptions,
- forbid stating a diagnosis of the query image as fact ("similar cases show ...").

Decoding is deterministic (temperature 0, fixed seed), and qwen3's "thinking" mode is disabled for speed.

## Why both Milvus Lite and FAISS

Milvus Lite is the application database: a schema with metadata fields, two vector fields and persistent storage in one local file. FAISS is an in-process library, which makes it a clean way to measure the pure index trade-offs (recall vs latency vs build time) of Flat, HNSW and IVF. The same sweep is repeated in Milvus Lite to see how the database behaves, including its fixed per-query overhead.
