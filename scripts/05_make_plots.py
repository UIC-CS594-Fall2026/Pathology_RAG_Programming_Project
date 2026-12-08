"""Step 5: figures for the README / video from the CSVs written by steps 3 and 4."""
import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pathrag import config  # noqa: E402

R = config.RESULTS_DIR
COLORS = {"FLAT": "#2a6fdb", "HNSW": "#e07b39", "IVF_FLAT": "#3a9d5d"}


def index_plot():
    df = pd.read_csv(R / "index_benchmark.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, eng in zip(axes, ["faiss", "milvus-lite"]):
        d = df[df.engine == eng]
        for idx, g in d.groupby("index"):
            if idx == "HNSW" and eng == "faiss":
                for M, gm in g.groupby(g.params.str.extract(r"M=(\d+)")[0]):
                    ax.plot(gm.latency_ms, gm["recall@10"], "o-", color=COLORS[idx],
                            alpha=1 if M == "16" else .5, label=f"HNSW M={M}")
            else:
                ax.plot(g.latency_ms, g["recall@10"], "o-", color=COLORS[idx], label=idx)
        ax.set_title(f"{eng}: recall@10 vs latency (2,599 vectors)")
        ax.set_xlabel("mean latency per query (ms)")
        ax.grid(alpha=.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("recall@10 vs exact search")
    fig.tight_layout()
    fig.savefig(R / "index_benchmark.png", dpi=150)


def answer_recall_plot():
    df = pd.read_csv(R / "retrieval_answer_recall.csv")
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for m, g in df.groupby("method"):
        ax.plot(g.k, g.any_answer_hit, "o-", label=f"{m}: >=1 answer in context")
        ax.plot(g.k, g.answer_recall, "s--", label=f"{m}: answer recall")
    ax.set_xlabel("k (retrieved train images)")
    ax.set_ylabel("share of test images")
    ax.set_title("Do neighbours' descriptions contain\nthe held-out open-ended answers?")
    ax.set_xticks([1, 5, 10]); ax.set_ylim(0, 1); ax.grid(alpha=.3); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(R / "retrieval_answer_recall.png", dpi=150)


def rag_plot():
    s = pd.read_csv(R / "rag_summary_subset40.csv")  # same 80 questions for both models
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, qtype in zip(axes, ["yes_no", "open"]):
        d = s[s.type == qtype].copy()
        d["label"] = d.model.str.replace("qwen3:", "") + "\n" + d.condition
        x = range(len(d))
        ax.bar([i - .2 for i in x], d.coverage, .4, label="coverage (answered)", color="#9bb7e0")
        ax.bar([i + .2 for i in x], d.accuracy_answered.fillna(0), .4,
               label="accuracy when answered" if qtype == "yes_no" else "exact match when answered",
               color="#2a6fdb")
        ax.set_xticks(list(x)); ax.set_xticklabels(d.label, fontsize=7)
        ax.set_ylim(0, 1); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8)
        ax.set_title(f"{qtype} questions (shared subset, n={int(d.n.max())})")
    fig.tight_layout()
    fig.savefig(R / "rag_results.png", dpi=150)


if __name__ == "__main__":
    index_plot()
    answer_recall_plot()
    if (R / "rag_summary.csv").exists():
        rag_plot()
    print("figures written to", R)
