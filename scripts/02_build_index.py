"""Step 2: PLIP-embed train images, train descriptions and test images; load train rows into Milvus Lite.

Also flags NEAR-duplicate test images (cosine >= threshold to some train image), because
re-encoded/cropped copies would let retrieval "find the answer" by memorisation.
"""
import argparse
import json

import numpy as np
from PIL import Image
from tqdm import tqdm

from pathrag import config, milvus_store
from pathrag.data import load_test_records, load_train_records
from pathrag.embed import encode_descriptions, encode_images


def embed_image_files(paths, batch=32):
    out = []
    for i in tqdm(range(0, len(paths), batch), desc="images"):
        ims = [Image.open(config.DATA_DIR / p) for p in paths[i:i + batch]]
        out.append(encode_images(ims, batch_size=batch))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default=config.MILVUS_INDEX, choices=list(milvus_store.INDEX_PARAMS))
    ap.add_argument("--near-dup", type=float, default=0.98, help="cosine threshold for near-duplicates")
    ap.add_argument("--reuse-embeddings", action="store_true")
    args = ap.parse_args()

    train, test = load_train_records(), load_test_records()
    config.EMB_DIR.mkdir(parents=True, exist_ok=True)
    f_img, f_txt, f_test = (config.EMB_DIR / n for n in ("train_image.npy", "train_text.npy", "test_image.npy"))

    if args.reuse_embeddings and f_img.exists():
        train_img, train_txt, test_img = np.load(f_img), np.load(f_txt), np.load(f_test)
    else:
        train_img = embed_image_files([r["image_path"] for r in train])
        print("embedding descriptions ...")
        train_txt = encode_descriptions([r["sentences"] for r in train])
        test_img = embed_image_files([r["image_path"] for r in test])
        np.save(f_img, train_img); np.save(f_txt, train_txt); np.save(f_test, test_img)

    # near-duplicate check (test vs train, image space)
    sims = test_img @ train_img.T
    best = sims.max(axis=1)
    for r, s, j in zip(test, best, sims.argmax(axis=1)):
        r["max_train_sim"] = float(s)
        r["nearest_train_id"] = int(j)
        r["near_dup_in_train"] = bool(s >= args.near_dup)
    with open(config.TEST_QA, "w") as f:
        json.dump(test, f)

    c = milvus_store.client()
    milvus_store.create_collection(c, index_type=args.index)
    milvus_store.insert_records(c, train, train_img, train_txt)
    n = c.get_collection_stats(config.COLLECTION)["row_count"]

    stats = {
        "milvus_index": args.index, "milvus_rows": n,
        "test_near_dups": int(sum(r["near_dup_in_train"] for r in test)),
        "near_dup_threshold": args.near_dup,
        "test_to_train_top1_sim": {q: float(np.quantile(best, p)) for q, p in
                                   [("p05", .05), ("p25", .25), ("median", .5), ("p75", .75), ("p95", .95)]},
    }
    (config.RESULTS_DIR / "index_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
