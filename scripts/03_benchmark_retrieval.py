"""Step 3: retrieval experiments (no LLM).

A) Index benchmark: FLAT vs HNSW vs IVF in FAISS and in Milvus Lite.
   Base = 2,599 train image vectors, queries = 858 test image vectors.
   Ground truth = exact top-10 (FAISS IndexFlatIP on normalised vectors == cosine).
   Reports recall@10, mean per-query latency and build time for a sweep of search params.

B) Retrieval quality: does PLIP image->image search find cases whose descriptions contain the
   test image's (held-out) open-ended answers? "answer recall@k" = share of a test image's
   open-ended gold answers that appear verbatim in its k neighbours' descriptions, compared
   with k random train images. Near-duplicate test images are excluded.
"""
import json
import random
import time

import faiss
import numpy as np
import pandas as pd

from pathrag import config, llm, milvus_store
from pathrag.data import load_test_records, load_train_records

K = 10
BENCH_DB = config.DATA_DIR / "milvus_bench.db"


def recall_at_k(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean([len(set(p) & set(g)) / len(g) for p, g in zip(pred, gt)]))


def timed_search(search_one, queries) -> tuple[list, float]:
    """Returns per-query id lists (may hold < K ids, e.g. IVF with tiny nprobe) and mean ms/query."""
    ids = []
    t0 = time.perf_counter()
    for q in queries:  # one query at a time = interactive/app latency
        ids.append([int(i) for i in search_one(q) if i != -1])  # FAISS pads missing hits with -1
    return ids, (time.perf_counter() - t0) / len(queries) * 1000


def faiss_bench(xb, xq, gt) -> list[dict]:
    d, rows = xb.shape[1], []

    def add(name, params, build_s, index, setter=None, values=(None,)):
        for v in values:
            if setter:
                setter(v)
            ids, ms = timed_search(lambda q: index.search(q[None], K)[1][0], xq)
            rows.append({"engine": "faiss", "index": name, "params": params(v), "recall@10": recall_at_k(ids, gt),
                         "latency_ms": ms, "build_s": build_s,
                         "short_results": sum(len(x) < K for x in ids)})

    t = time.perf_counter(); flat = faiss.IndexFlatIP(d); flat.add(xb)
    add("FLAT", lambda v: "exact", time.perf_counter() - t, flat)

    for M in (16, 32):
        t = time.perf_counter()
        h = faiss.IndexHNSWFlat(d, M, faiss.METRIC_INNER_PRODUCT); h.hnsw.efConstruction = 200; h.add(xb)
        add("HNSW", lambda v, M=M: f"M={M}, efSearch={v}", time.perf_counter() - t, h,
            lambda v, h=h: setattr(h.hnsw, "efSearch", v), (10, 16, 32, 64, 128))

    nlist = 64
    t = time.perf_counter()
    quant = faiss.IndexFlatIP(d)
    ivf = faiss.IndexIVFFlat(quant, d, nlist, faiss.METRIC_INNER_PRODUCT); ivf.train(xb); ivf.add(xb)
    add("IVF_FLAT", lambda v: f"nlist={nlist}, nprobe={v}", time.perf_counter() - t, ivf,
        lambda v: setattr(ivf, "nprobe", v), (1, 2, 4, 8, 16, 32))
    return rows


def milvus_bench(xb, xq, gt, records) -> list[dict]:
    c = milvus_store.client(BENCH_DB)
    sweeps = {"FLAT": [{}], "HNSW": [{"ef": e} for e in (10, 16, 32, 64, 128)],
              "IVF_FLAT": [{"nprobe": p} for p in (1, 2, 4, 8, 16, 32)]}
    rows = []
    for itype, params_list in sweeps.items():
        name = f"bench_{itype.lower()}"
        t = time.perf_counter()
        milvus_store.create_collection(c, name=name, index_type=itype, with_text=False)
        milvus_store.insert_records(c, records, xb, None, name=name)
        c.load_collection(name)
        build_s = time.perf_counter() - t
        for sp in params_list:
            def one(q):
                r = c.search(name, data=[q.tolist()], anns_field="image_vec", limit=K,
                             search_params={"metric_type": "COSINE", "params": sp}, output_fields=[])
                return [h["id"] for h in r[0]]
            ids, ms = timed_search(one, xq)
            p = ", ".join(f"{k}={v}" for k, v in {**milvus_store.INDEX_PARAMS[itype], **sp}.items()) or "exact"
            rows.append({"engine": "milvus-lite", "index": itype, "params": p,
                         "recall@10": recall_at_k(ids, gt), "latency_ms": ms, "build_s": build_s,
                         "short_results": sum(len(x) < K for x in ids)})
        c.drop_collection(name)
    return rows


def answer_recall(test, test_emb, train, train_emb, ks=(1, 5, 10), seed=0) -> pd.DataFrame:
    rng = random.Random(seed)
    descs = [llm.normalize(r["description"]) for r in train]
    sims = test_emb @ train_emb.T
    order = np.argsort(-sims, axis=1)[:, :max(ks)]
    rows = []
    for i, r in enumerate(test):
        if r.get("near_dup_in_train"):
            continue
        golds = {llm.normalize(qa["answer"]) for qa in r["qa"] if qa["answer"].lower() not in {"yes", "no"}}
        golds = {g for g in golds if len(g) >= 3}
        if not golds:
            continue
        rand = rng.sample(range(len(train)), max(ks))
        for k in ks:
            for method, ids in (("plip_image", order[i, :k]), ("random", rand[:k])):
                ctx = " ".join(descs[j] for j in ids)
                rows.append({"method": method, "k": k, "answer_recall": np.mean([g in ctx for g in golds]),
                             "any_hit": any(g in ctx for g in golds)})
    df = pd.DataFrame(rows)
    return df.groupby(["method", "k"]).agg(answer_recall=("answer_recall", "mean"),
                                           any_answer_hit=("any_hit", "mean"),
                                           n_test_images=("any_hit", "size")).reset_index()


def main():
    xb = np.load(config.EMB_DIR / "train_image.npy").astype("float32")
    xq = np.load(config.EMB_DIR / "test_image.npy").astype("float32")
    train, test = load_train_records(), load_test_records()

    gt = faiss.IndexFlatIP(xb.shape[1]); gt.add(xb)
    gt_ids = gt.search(xq, K)[1]

    bench = pd.DataFrame(faiss_bench(xb, xq, gt_ids) + milvus_bench(xb, xq, gt_ids, train))
    bench.to_csv(config.RESULTS_DIR / "index_benchmark.csv", index=False)
    (config.RESULTS_DIR / "index_benchmark.md").write_text(bench.round(4).to_markdown(index=False))
    print(bench.round(4).to_string(index=False))

    ar = answer_recall(test, xq, train, xb)
    ar.to_csv(config.RESULTS_DIR / "retrieval_answer_recall.csv", index=False)
    (config.RESULTS_DIR / "retrieval_answer_recall.md").write_text(ar.round(4).to_markdown(index=False))
    print("\n", ar.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
