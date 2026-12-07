"""End-to-end RAG: query (image or text) -> PLIP vector -> Milvus top-k -> guard-railed LLM."""
import json
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import config, llm, milvus_store
from .embed import encode_images, encode_texts


def low_similarity_threshold(kind: str) -> float:
    """Top-1 cosine below this is flagged as a weak match.

    For image queries it is the 5th percentile of test->train top-1 similarity
    (computed in 02_build_index.py), i.e. the query is less similar to its best
    match than 95% of real test images are. PLIP text->image cosines live on a
    different, much lower scale, so text queries use a separate fixed value.
    """
    if kind == "image":
        try:
            stats = json.loads((config.RESULTS_DIR / "index_stats.json").read_text())
            return stats["test_to_train_top1_sim"]["p05"]
        except Exception:
            return 0.87
    return 0.25 if kind == "text->image" else 0.80


@dataclass
class RAGResult:
    hits: list[dict]
    answer: str | None = None
    low_similarity: bool = False
    threshold: float = 0.0
    abstained: bool = False
    extra: dict = field(default_factory=dict)


class PathRAG:
    def __init__(self, db_path=None, index_type: str = config.MILVUS_INDEX):
        self.client = milvus_store.client(db_path)
        self.index_type = index_type
        self.client.load_collection(config.COLLECTION)

    # ---- retrieval ----
    def retrieve_by_vector(self, vec: np.ndarray, k: int, field: str = "image_vec") -> list[dict]:
        return milvus_store.search(self.client, vec, k, field=field, index_type=self.index_type)[0]

    def retrieve_by_image(self, image: Image.Image, k: int) -> list[dict]:
        return self.retrieve_by_vector(encode_images([image])[0], k, "image_vec")

    def retrieve_by_text(self, text: str, k: int, field: str = "image_vec") -> list[dict]:
        """field='image_vec': text->image (cross-modal); field='text_vec': text->description."""
        return self.retrieve_by_vector(encode_texts([text])[0], k, field)

    # ---- generation ----
    def _wrap(self, hits, answer, kind) -> RAGResult:
        thr = low_similarity_threshold(kind)
        low = (not hits) or hits[0]["score"] < thr
        return RAGResult(hits=hits, answer=answer, low_similarity=low, threshold=thr,
                         abstained=answer is not None and llm.is_abstain(answer))

    def ask(self, hits: list[dict], question: str, model: str, kind: str = "image") -> RAGResult:
        return self._wrap(hits, llm.answer_question(model, question, hits), kind)

    def describe(self, hits: list[dict], model: str, kind: str = "image",
                 user_query: str | None = None) -> RAGResult:
        return self._wrap(hits, llm.describe_cases(model, hits, user_query), kind)
