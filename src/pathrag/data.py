"""Load PathVQA, group QA rows by unique image, and write the train/test artifacts.

PathVQA has one row per QA pair, so the same image appears many times. Images are
identified by the MD5 of their raw bytes, giving ONE record per unique image.

Outputs:
  data/train_records.jsonl  unique TRAIN images + descriptions (inserted into the DB)
  data/test_qa.json         unique TEST images + raw QA pairs (evaluation only, never in the DB)
  data/images/{train,test}/ image files, used by the UI and for embedding
"""
import hashlib
import json
from collections import OrderedDict

from datasets import Image as HFImage
from datasets import load_dataset
from tqdm import tqdm

from . import config
from .describe import build_description


def _ext(b: bytes) -> str:
    if b[:2] == b"\xff\xd8":
        return ".jpg"
    if b[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    return ".img"


def group_split(ds, split: str) -> "OrderedDict[str, dict]":
    """Group a split's rows by image hash -> {'bytes', 'qa': [{question, answer}]}."""
    groups: OrderedDict[str, dict] = OrderedDict()
    for row in tqdm(ds, desc=f"grouping {split}"):
        b = row["image"]["bytes"]
        h = hashlib.md5(b).hexdigest()
        g = groups.setdefault(h, {"bytes": b, "qa": []})
        g["qa"].append({"question": row["question"].strip(), "answer": str(row["answer"]).strip()})
    return groups


def _save_image(b: bytes, split: str, rid: str) -> str:
    out_dir = config.IMAGES_DIR / split
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{rid}{_ext(b)}"
    if not path.exists():
        path.write_bytes(b)
    return str(path.relative_to(config.DATA_DIR))


def prepare() -> dict:
    ds = load_dataset(config.HF_DATASET)
    ds = ds.cast_column("image", HFImage(decode=False))  # raw bytes: fast hashing, no re-encoding

    train = group_split(ds["train"], "train")
    test = group_split(ds["test"], "test")

    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.TRAIN_RECORDS, "w") as f:
        for i, (h, g) in enumerate(train.items()):
            sentences = build_description(g["qa"])
            rec = {
                "id": i,
                "md5": h,
                "split": "train",
                "image_path": _save_image(g["bytes"], "train", f"train_{i:05d}"),
                "n_qa": len(g["qa"]),
                "sentences": sentences,
                "description": " ".join(sentences),
            }
            f.write(json.dumps(rec) + "\n")

    train_hashes = set(train)
    test_records = []
    for i, (h, g) in enumerate(test.items()):
        test_records.append({
            "test_id": f"test_{i:05d}",
            "md5": h,
            "image_path": _save_image(g["bytes"], "test", f"test_{i:05d}"),
            # exact byte-level duplicate of a train image -> retrieval would trivially find its own answers
            "exact_dup_in_train": h in train_hashes,
            "qa": g["qa"],
        })
    with open(config.TEST_QA, "w") as f:
        json.dump(test_records, f)

    stats = {
        "train_rows": len(ds["train"]), "train_unique_images": len(train),
        "test_rows": len(ds["test"]), "test_unique_images": len(test),
        "test_exact_dups_in_train": sum(r["exact_dup_in_train"] for r in test_records),
    }
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "data_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_train_records() -> list[dict]:
    with open(config.TRAIN_RECORDS) as f:
        return [json.loads(line) for line in f]


def load_test_records() -> list[dict]:
    with open(config.TEST_QA) as f:
        return json.load(f)
