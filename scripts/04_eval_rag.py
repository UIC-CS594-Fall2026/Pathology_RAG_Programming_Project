"""Step 4: end-to-end RAG evaluation using the held-out TEST QA pairs as ground truth.

For each sampled test question, the test image is embedded, its k nearest TRAIN images are
retrieved from Milvus, and the LLM answers using ONLY their descriptions. The test image's
own QA pairs are never in the DB, so a correct answer must come from similar cases.

Conditions
  no_context : same guard-railed prompt with no cases (shows what the LLM does alone)
  random_k5  : 5 random train cases (control: is it retrieval or just "any pathology text"?)
  rag_k5     : 5 nearest neighbours
  rag_k10    : 10 nearest neighbours

Results are appended to results/rag_runs.jsonl (resumable); run with --summarize to
produce results/rag_summary.csv/.md from whatever has finished.
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

from pathrag import config, llm
from pathrag.data import load_train_records
from pathrag.rag import PathRAG

RUNS = config.RESULTS_DIR / "rag_runs.jsonl"
QUESTIONS = config.RESULTS_DIR / "eval_questions.json"
DEFAULT_PLAN = {
    "qwen3:4b-instruct": ["no_context", "random_k5", "rag_k5", "rag_k10"],
    "qwen3:8b": ["no_context", "rag_k5", "rag_k10"],
}


def sample_questions(n_per_type: int, seed: int = 42) -> list[dict]:
    if QUESTIONS.exists():
        return json.loads(QUESTIONS.read_text())
    test = json.loads(config.TEST_QA.read_text())
    eligible = [i for i, r in enumerate(test) if not r.get("near_dup_in_train")]
    rng = random.Random(seed)
    out = []
    for qtype in ("yes_no", "open"):
        imgs = eligible[:]
        rng.shuffle(imgs)
        for i in imgs:
            pool = [qa for qa in test[i]["qa"]
                    if (qa["answer"].lower() in {"yes", "no"}) == (qtype == "yes_no")]
            if pool:
                qa = rng.choice(pool)
                out.append({"qid": f"{qtype}_{len([q for q in out if q['type'] == qtype]):03d}",
                            "type": qtype, "test_index": i, "test_id": test[i]["test_id"],
                            "question": qa["question"], "gold": qa["answer"]})
            if sum(q["type"] == qtype for q in out) >= n_per_type:
                break
    QUESTIONS.write_text(json.dumps(out, indent=1))
    return out


def done_keys() -> set:
    if not RUNS.exists():
        return set()
    return {(r["model"], r["condition"], r["qid"]) for r in map(json.loads, RUNS.open())}


def subset(qs: list[dict], max_per_type: int | None) -> list[dict]:
    """First `max_per_type` questions of each type (qids are numbered in sampling order)."""
    if not max_per_type:
        return qs
    return [q for q in qs if int(q["qid"].rsplit("_", 1)[1]) < max_per_type]


def run(plan: dict, n_per_type: int, max_per_type: int | None = None):
    qs = subset(sample_questions(n_per_type), max_per_type)
    test_emb = np.load(config.EMB_DIR / "test_image.npy")
    train_emb = np.load(config.EMB_DIR / "train_image.npy")
    train = load_train_records()
    rag = PathRAG()
    rng = random.Random(0)

    # retrieve once per test image (k=10, k=5 is its prefix)
    neigh = {q["test_index"]: rag.retrieve_by_vector(test_emb[q["test_index"]], 10) for q in qs}
    rand = {}
    for q in qs:
        ids = rng.sample(range(len(train)), 5)
        rand[q["qid"]] = [{"id": j, "description": train[j]["description"],
                           "score": float(test_emb[q["test_index"]] @ train_emb[j])} for j in ids]

    def hits_for(q, cond):
        return {"no_context": [], "random_k5": rand[q["qid"]],
                "rag_k5": neigh[q["test_index"]][:5], "rag_k10": neigh[q["test_index"]][:10]}[cond]

    done = done_keys()
    with RUNS.open("a") as f:
        for model, conds in plan.items():  # model-major order: avoids reloading models
            for cond in conds:
                todo = [q for q in qs if (model, cond, q["qid"]) not in done]
                for q in tqdm(todo, desc=f"{model} {cond}"):
                    hits = hits_for(q, cond)
                    t0 = time.time()
                    pred = llm.answer_question(model, q["question"], hits)
                    ctx = " ".join(h["description"] for h in hits)
                    f.write(json.dumps({
                        "model": model, "condition": cond, "qid": q["qid"], "type": q["type"],
                        "question": q["question"], "gold": q["gold"], "pred": pred,
                        "latency_s": round(time.time() - t0, 2),
                        "top1_sim": hits[0]["score"] if hits else None,
                        "gold_in_context": llm.normalize(q["gold"]) in llm.normalize(ctx)
                        if q["type"] == "open" and hits else None,
                    }) + "\n")
                    f.flush()


def score_row(r: dict) -> dict:
    abst = llm.is_abstain(r["pred"])
    if r["type"] == "yes_no":
        p = llm.parse_yes_no(r["pred"])
        return {"answered": p is not None, "correct": p == r["gold"].lower()}
    return {"answered": not abst,
            "correct": (not abst) and llm.normalize(r["pred"]) == llm.normalize(r["gold"]),
            "contains": (not abst) and llm.contains_match(r["pred"], r["gold"]),
            "f1": 0.0 if abst else llm.token_f1(r["pred"], r["gold"])}


def summarize(max_per_type: int | None = None):
    """Summarise all runs; with max_per_type, only the shared subset (written to rag_summary_subsetN.*)."""
    keep = {q["qid"] for q in subset(json.loads(QUESTIONS.read_text()), max_per_type)}
    rows = [r for r in map(json.loads, RUNS.open()) if r["qid"] in keep]
    suffix = f"_subset{max_per_type}" if max_per_type else ""
    df = pd.DataFrame([{**r, **score_row(r)} for r in rows])
    out = []
    for (model, cond, qtype), g in df.groupby(["model", "condition", "type"]):
        ans = g[g["answered"]]
        rec = {"model": model, "condition": cond, "type": qtype, "n": len(g),
               "coverage": g["answered"].mean(),
               "accuracy_all": g["correct"].mean(),                 # abstain counted as wrong
               "accuracy_answered": ans["correct"].mean() if len(ans) else float("nan"),
               "latency_s": g["latency_s"].mean()}
        if qtype == "open":
            rec.update({"contains_all": g["contains"].mean(),
                        "contains_answered": ans["contains"].mean() if len(ans) else float("nan"),
                        "token_f1_all": g["f1"].mean(),
                        "gold_in_context": g["gold_in_context"].dropna().mean()
                        if g["gold_in_context"].notna().any() else float("nan")})
        out.append(rec)
    s = pd.DataFrame(out)
    order = {"no_context": 0, "random_k5": 1, "rag_k5": 2, "rag_k10": 3}
    s = s.sort_values(["type", "model", "condition"], key=lambda c: c.map(order) if c.name == "condition" else c)
    s.to_csv(config.RESULTS_DIR / f"rag_summary{suffix}.csv", index=False)
    (config.RESULTS_DIR / f"rag_summary{suffix}.md").write_text(s.round(3).to_markdown(index=False))
    print(s.round(3).to_string(index=False))
    # yes/no majority baseline (no LLM): always answer the most common gold label
    qs = subset(json.loads(QUESTIONS.read_text()), max_per_type)
    yn = [q["gold"].lower() for q in qs if q["type"] == "yes_no"]
    if yn:
        maj = max(set(yn), key=yn.count)
        print(f"\nyes/no majority baseline: always '{maj}' -> accuracy {yn.count(maj) / len(yn):.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-type", type=int, default=75)
    ap.add_argument("--models", nargs="*", default=list(DEFAULT_PLAN))
    ap.add_argument("--max-per-type", type=int, default=None,
                    help="only run/summarise the first N questions of each type (e.g. 40 for the 8B model)")
    ap.add_argument("--summarize", action="store_true", help="only summarise existing runs")
    a = ap.parse_args()
    if not a.summarize:
        run({m: DEFAULT_PLAN[m] for m in a.models}, a.n_per_type, a.max_per_type)
    summarize(a.max_per_type)
