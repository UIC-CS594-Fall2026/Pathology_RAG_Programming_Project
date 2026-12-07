"""Central paths and settings. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("PATHRAG_ROOT", Path(__file__).resolve().parents[2]))
DATA_DIR = Path(os.environ.get("PATHRAG_DATA", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("PATHRAG_RESULTS", ROOT / "results"))

IMAGES_DIR = DATA_DIR / "images"            # images/train/<id>.jpg, images/test/<id>.jpg
TRAIN_RECORDS = DATA_DIR / "train_records.jsonl"  # one line per unique TRAIN image (goes into the DB)
TEST_QA = DATA_DIR / "test_qa.json"          # held-out TEST images + QA pairs (never inserted into the DB)
EMB_DIR = DATA_DIR / "embeddings"            # cached .npy embeddings
MILVUS_DB = Path(os.environ.get("PATHRAG_MILVUS_DB", DATA_DIR / "milvus_pathvqa.db"))

HF_DATASET = "flaviagiammarino/path-vqa"
PLIP_MODEL = os.environ.get("PATHRAG_PLIP", "vinid/plip")
EMBED_DIM = 512

COLLECTION = "pathvqa_train"
MILVUS_INDEX = os.environ.get("PATHRAG_MILVUS_INDEX", "HNSW")  # FLAT | IVF_FLAT | HNSW

LLM_MODELS = ["qwen3:4b-instruct", "qwen3:8b"]
DEFAULT_LLM = LLM_MODELS[0]
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

TOP_K_OPTIONS = [5, 10]
NOT_FOUND = "NOT FOUND"
