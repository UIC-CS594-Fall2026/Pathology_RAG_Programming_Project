# Evaluation

All numbers come from files in [`results/`](../results), produced by `scripts/03_benchmark_retrieval.py`,
`scripts/04_eval_rag.py` and `scripts/05_make_plots.py`.

## 1. Setup

| | |
|---|---|
| Database | 2,599 unique PathVQA **train** images (image vector + description vector + description) in Milvus Lite |
| Queries | PathVQA **test** images (858 unique). 22 near-duplicates of train images (PLIP cosine ≥ 0.98) are excluded, leaving 836 |
| Ground truth | the test image's own QA pairs, never stored in the DB |
| Hardware | Ubuntu laptop, CPU for PLIP/FAISS/Milvus, NVIDIA MX450 (2 GB) shared with CPU for Ollama (≈60% of each model on CPU) |
| LLM decoding | temperature 0, seed 0, thinking disabled, ≤ 24 output tokens for QA |

Three questions are evaluated:
1. Does PLIP retrieval find cases that are actually relevant to the query image? (no LLM)
2. What do approximate indexes (HNSW, IVF) cost in recall and gain in latency, in FAISS and in Milvus Lite?
3. End to end: can the guard-railed LLM answer the test image's questions from its neighbours' descriptions?
   How do k = 5 vs 10 and qwen3 4B vs 8B change that?

## 2. Retrieval quality (no LLM)

For each of the 836 test images, its open-ended gold answers (≥ 3 characters, about yes/no excluded) are
searched verbatim in the concatenated descriptions of its k nearest train images. Two numbers per k:
*any answer hit* = share of test images with at least one gold answer in the context; *answer recall* = mean
share of a test image's gold answers found in the context. The control uses k random train images.

| method | k=1 any hit | k=5 any hit | k=10 any hit | k=5 answer recall | k=10 answer recall |
|---|---|---|---|---|---|
| PLIP image→image | 0.490 | **0.670** | **0.735** | **0.503** | **0.551** |
| random train images | 0.057 | 0.198 | 0.359 | 0.104 | 0.194 |

![answer recall](../results/retrieval_answer_recall.png)

**Takeaway:** PLIP neighbours are far more informative than random ones (3.4× at k=5). At k=5 the answer is
available in the context for about two thirds of the test images, which is an upper bound for what the LLM
can do. Going from 5 to 10 neighbours adds less (+6.5 points) than it doubles the prompt.

## 3. Index benchmark: FLAT vs HNSW vs IVF in FAISS and Milvus Lite

Base: 2,599 train image vectors; queries: 858 test image vectors issued one at a time; ground truth: exact
top-10 by inner product on normalised vectors (= cosine). Selected rows (full table:
[`results/index_benchmark.md`](../results/index_benchmark.md)):

| engine | index | params | recall@10 | ms / query | build (s) |
|---|---|---|---|---|---|
| FAISS | FLAT | exact | 1.000 | 0.27 | 0.002 |
| FAISS | HNSW | M=16, efSearch=10 | 0.952 | 0.04 | 0.51 |
| FAISS | HNSW | M=16, efSearch=64 | 0.9999 | 0.09 | 0.51 |
| FAISS | IVF_FLAT | nlist=64, nprobe=1 | 0.556 | 0.02 | 0.08 |
| FAISS | IVF_FLAT | nlist=64, nprobe=8 | 0.976 | 0.11 | 0.08 |
| FAISS | IVF_FLAT | nlist=64, nprobe=16 | 0.997 | 0.08 | 0.08 |
| Milvus Lite | FLAT | exact | 1.000 | 16.0 | 1.57 |
| Milvus Lite | HNSW | M=16, ef=10 | 0.953 | 9.6 | 1.61 |
| Milvus Lite | HNSW | M=16, ef=64 (**used by the app**) | 0.9999 | 9.3 | 1.61 |
| Milvus Lite | IVF_FLAT | nlist=64, nprobe=1 | 0.471 (31 queries got < 10 results) | 9.3 | 1.56 |
| Milvus Lite | IVF_FLAT | nlist=64, nprobe=16 | 0.986 | 9.4 | 1.56 |

![index benchmark](../results/index_benchmark.png)

**Takeaways**
- **HNSW** is the best trade-off. ef ≥ 32 gives recall ≥ 0.998 in both engines; the recall curves of FAISS and
  Milvus Lite match almost exactly, which shows Milvus Lite really builds an HNSW graph.
- **IVF** needs enough `nprobe`. With nlist=64, nprobe=1 searches about 1/64 of the data, and recall drops to
  0.47–0.56. In Milvus Lite, 31 queries even returned fewer than 10 results because their single probed cluster
  was too small.
- **Latency is dominated by the engine, not the index.** FAISS runs in-process in microseconds; Milvus Lite
  adds about 9 ms of client/server overhead per query regardless of index. At 2.6k vectors exact search is
  already fast, so approximate indexes matter here only for their recall cost. Their speed benefit would appear
  at much larger scale.
- Because the app uses HNSW ef=64 (recall 0.9999), approximate search has a negligible effect on the RAG results.

## 4. End-to-end RAG evaluation

**Sample:** 75 yes/no + 75 open-ended test questions, at most one per test image and type, from non-near-duplicate
images (seed 42, [`results/eval_questions.json`](../results/eval_questions.json)). Yes/no gold labels: 43 yes,
32 no. Open questions are dominated by generic questions: 32 × "what is present?" (organ system / entity),
11 × "what does this image show?", 9 × "where is this (from)?".

**Conditions:** `no_context` (same prompt, no cases), `random_k5` (5 random train cases, a control),
`rag_k5`, `rag_k10`. qwen3:4b-instruct ran all conditions on all 150 questions. Because the 8B model needed
30–50 s per call on this laptop, qwen3:8b ran no_context / rag_k5 / rag_k10 on the **first 40 + 40 questions**
of the same sample, and the model comparison below uses only that shared subset.

**Metrics:** *coverage* = share answered (not `NOT FOUND`); *accuracy (all)* counts abstentions as wrong;
*accuracy (answered)* = precision of the given answers. For open questions: normalised exact match (EM),
*contains* (gold ⊂ prediction or prediction ⊂ gold), token F1, and *gold in context* (the gold answer appears in
the retrieved descriptions, the best the LLM could do with verbatim answers).

### 4a. qwen3:4b-instruct, all 150 questions ([`results/rag_summary.md`](../results/rag_summary.md))

**Yes/no (n = 75)**

| condition | coverage | accuracy (all) | accuracy (answered) |
|---|---|---|---|
| no_context | 0.000 | 0.000 | n/a |
| random_k5 | 0.080 | 0.067 | 0.833 |
| rag_k5 | 0.227 | 0.227 | **1.000** (17/17) |
| rag_k10 | 0.267 | 0.267 | **1.000** (20/20) |
| *majority baseline, always "yes" (no LLM)* | 1.000 | 0.573 | 0.573 |

**Open-ended (n = 75)**

| condition | coverage | EM (answered) | contains (answered) | contains (all) | token F1 (all) | gold in context |
|---|---|---|---|---|---|---|
| no_context | 0.000 | n/a | n/a | 0.000 | 0.000 | n/a |
| random_k5 | 0.600 | 0.000 | 0.022 | 0.013 | 0.005 | 0.160 |
| rag_k5 | 0.840 | 0.222 | 0.381 | **0.320** | **0.274** | 0.520 |
| rag_k10 | 0.693 | 0.288 | **0.404** | 0.280 | 0.242 | 0.613 |

### 4b. qwen3:4b-instruct vs qwen3:8b, shared subset 40 + 40 ([`results/rag_summary_subset40.md`](../results/rag_summary_subset40.md))

| model | condition | yes/no coverage | yes/no acc. (answered) | open coverage | open EM (answered) | open contains (answered) |
|---|---|---|---|---|---|---|
| 4B | rag_k5 | 0.300 | **1.000** | 0.875 | 0.114 | 0.314 |
| 4B | rag_k10 | 0.325 | **1.000** | 0.675 | **0.259** | **0.333** |
| 8B | rag_k5 | 0.350 | 0.929 | 0.850 | 0.147 | 0.294 |
| 8B | rag_k10 | 0.375 | 0.933 | 0.850 | 0.176 | 0.294 |

Both models abstained on 100% of questions without context. Majority baseline on this subset: 0.600.

![rag results](../results/rag_results.png)

### Examples (4B, rag_k5)

| question | gold | prediction |
|---|---|---|
| what is present? | gastrointestinal | gastrointestinal ✅ |
| what is present? | cardiovascular | Cardiovascular is present. ✅ |
| what is present? | medulloblastoma | Brain Medulloblastoma ✅ |
| what is present? | ovary | Intrauterine contraceptive device ❌ |
| what is present? | vasculature | Cardiovascular ❌ (near miss) |
| *random_k5*: what is present? | oral | esophagus, gastrointestinal, hepatobiliary ... ❌ |

## 5. Discussion

**What worked**
- **Retrieval is meaningful.** PLIP image neighbours carry the held-out answer for 67% of test images at k=5, vs 20% for random images.
- **Retrieval drives the answers.** Open-ended "contains" accuracy goes from 1% with random cases to 32% with PLIP neighbours, using the same prompt and model.
- **The no-context guardrail works perfectly.** Both models answered `NOT FOUND` to all questions without evidence instead of falling back on prior medical knowledge.
- **Yes/no answers are high-precision.** When the 4B model does answer, it was right 37 of 37 times across k=5 and k=10.
- **k = 10 vs k = 5 trades coverage for precision.** With more context the answer is more often present (gold in context 52% → 61%), but the 4B model abstains more on open questions (84% → 69% coverage). The answers it does give are more precise (EM 22% → 29%), and yes/no coverage rises slightly (23% → 27%).

**What did not work / surprises**
- **Low yes/no coverage.** PathVQA yes/no questions are usually about one image ("does this show X with Y?"). Similar cases rarely state that exact fact, so the strict guardrail correctly abstains about 75% of the time. As a result, *accuracy (all)* (0.23–0.27) is below the trivial "always yes" baseline (0.57). That is the expected price of "never guess", but it means the system is not a yes/no classifier.
- **The guardrail does not stop answers from irrelevant context.** With *random* cases the 4B model still answered 60% of open questions, almost always wrongly. Instead of saying `NOT FOUND`, it copies a plausible-looking phrase from whatever cases it is given. The prompt-only guardrail protects against no evidence, but not against wrong evidence. This is why the app also shows a weak-match warning based on similarity and always displays the retrieved cases.
- **8B is not clearly better than 4B here, and it is much slower.** It answers slightly more yes/no questions but makes errors (93% vs 100% precision). At k=10 it does not become more cautious the way 4B does, so its open-ended precision is lower. With n = 40 per type, these differences are within noise.
- **Text→image search is weak.** In the app, the query "liver cirrhosis" with text→image search returns spleen cases (cosine ≈ 0.30), while text→description search returns liver cases. PLIP's cross-modal alignment is much weaker than image–image similarity on these textbook figures.

## 6. Limitations

- **Descriptions are not captions.** They are rewritten QA pairs: uneven, sometimes awkward ("What are stained here ...? Bile duct cells."), and limited to what the question authors asked.
- **Small, skewed sample.** 150 questions for 4B and 80 for 8B. Open questions are dominated by "what is present?", which mostly asks for an organ system. Confidence intervals are wide (±~10 points), and results for rarer question types are not reliable.
- **String-match scoring.** EM / contains / F1 miss synonyms ("vasculature" vs "cardiovascular") and reward verbose answers. An LLM or human judge would be fairer but was out of scope.
- **Small index.** 2.6k vectors make every index fast. The benchmark shows the recall behaviour but not the large-scale latency benefit of ANN.
- **Similarity scale.** PLIP image–image cosines are compressed (median top-1 0.93, 5th percentile 0.88), so the weak-match threshold is a statistical rule, not a calibrated confidence. Text→image cosines (≈ 0.3) are on a different scale and need their own threshold.
- **Near-duplicates.** Leakage was checked with a single PLIP cosine threshold (0.98). Other near-duplicates (crops, different stains of the same specimen) may remain.
- **Latency numbers for the LLM** are from a 2 GB GPU with most layers on the CPU and reflect this laptop, not the models.
- **Not for clinical use.** PathVQA comes from textbook/educational images, and the system never sees the query image when generating text.
