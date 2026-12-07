"""Milvus Lite collection holding one row per unique TRAIN image.

Schema
  id           INT64 primary key
  image_vec    FLOAT_VECTOR(512)  PLIP image embedding
  text_vec     FLOAT_VECTOR(512)  PLIP embedding of the description (mean of sentence vectors)
  description  VARCHAR            QA pairs rewritten as sentences (context for the LLM)
  image_path   VARCHAR            path under data/, shown in the UI
  split        VARCHAR            always "train" here (test data never enters the DB)
  n_qa         INT64              number of QA pairs behind the description

Both vectors are L2-normalised and indexed with the COSINE metric.
"""
import numpy as np
from pymilvus import DataType, MilvusClient

from . import config

INDEX_PARAMS = {
    "FLAT": {},
    "IVF_FLAT": {"nlist": 64},
    "HNSW": {"M": 16, "efConstruction": 200},
}
SEARCH_PARAMS = {
    "FLAT": {},
    "IVF_FLAT": {"nprobe": 8},
    "HNSW": {"ef": 64},
}
OUTPUT_FIELDS = ["id", "description", "image_path", "n_qa"]


def client(db_path=None) -> MilvusClient:
    return MilvusClient(str(db_path or config.MILVUS_DB))


def create_collection(c: MilvusClient, name: str = config.COLLECTION,
                      index_type: str = config.MILVUS_INDEX, with_text: bool = True) -> None:
    if c.has_collection(name):
        c.drop_collection(name)
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("image_vec", DataType.FLOAT_VECTOR, dim=config.EMBED_DIM)
    if with_text:
        schema.add_field("text_vec", DataType.FLOAT_VECTOR, dim=config.EMBED_DIM)
    schema.add_field("description", DataType.VARCHAR, max_length=16384)
    schema.add_field("image_path", DataType.VARCHAR, max_length=512)
    schema.add_field("split", DataType.VARCHAR, max_length=16)
    schema.add_field("n_qa", DataType.INT64)

    ip = c.prepare_index_params()
    ip.add_index("image_vec", index_type=index_type, metric_type="COSINE",
                 params=INDEX_PARAMS[index_type])
    if with_text:
        ip.add_index("text_vec", index_type=index_type, metric_type="COSINE",
                     params=INDEX_PARAMS[index_type])
    c.create_collection(name, schema=schema, index_params=ip)


def insert_records(c: MilvusClient, records: list[dict], image_vecs: np.ndarray,
                   text_vecs: np.ndarray | None = None, name: str = config.COLLECTION,
                   batch: int = 500) -> None:
    rows = []
    for i, r in enumerate(records):
        row = {
            "id": int(r["id"]),
            "image_vec": image_vecs[i].tolist(),
            "description": r["description"][:16000],
            "image_path": r["image_path"],
            "split": r["split"],
            "n_qa": int(r["n_qa"]),
        }
        if text_vecs is not None:
            row["text_vec"] = text_vecs[i].tolist()
        rows.append(row)
    for i in range(0, len(rows), batch):
        c.insert(name, rows[i:i + batch])
    c.flush(name)


def search(c: MilvusClient, query_vecs: np.ndarray, k: int, field: str = "image_vec",
           name: str = config.COLLECTION, index_type: str = config.MILVUS_INDEX,
           output_fields=OUTPUT_FIELDS) -> list[list[dict]]:
    """Return, per query, a list of hits: {'id', 'score' (cosine), **output_fields}."""
    q = np.atleast_2d(query_vecs).astype("float32").tolist()
    res = c.search(name, data=q, anns_field=field, limit=k,
                   search_params={"metric_type": "COSINE", "params": SEARCH_PARAMS[index_type]},
                   output_fields=list(output_fields))
    out = []
    for hits in res:
        rows = []
        for h in hits:
            ent = dict(h.get("entity", {}))
            ent["id"] = h["id"]
            ent["score"] = float(h["distance"])  # COSINE metric: larger = more similar
            rows.append(ent)
        out.append(rows)
    return out
