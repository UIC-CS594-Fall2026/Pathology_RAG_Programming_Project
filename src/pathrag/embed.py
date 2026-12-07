"""PLIP image and text encoder (a CLIP model fine-tuned on pathology image-text pairs).

Images and texts are projected into the same 512-d space and L2-normalised, so
inner product == cosine similarity and image->image, text->image and text->text
search all work with one metric.
"""
from functools import lru_cache

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from . import config


@lru_cache(maxsize=1)
def _load():
    model = CLIPModel.from_pretrained(config.PLIP_MODEL).eval()
    proc = CLIPProcessor.from_pretrained(config.PLIP_MODEL)
    return model, proc


def _norm(x: torch.Tensor) -> np.ndarray:
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return x.cpu().numpy().astype("float32")


def _features(out) -> torch.Tensor:
    # transformers may return a tensor or a model-output object depending on version
    return out if isinstance(out, torch.Tensor) else out.pooler_output


@torch.no_grad()
def encode_images(images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
    model, proc = _load()
    outs = []
    for i in range(0, len(images), batch_size):
        batch = [im.convert("RGB") for im in images[i:i + batch_size]]
        inputs = proc(images=batch, return_tensors="pt")
        outs.append(_norm(_features(model.get_image_features(**inputs))))
    return np.concatenate(outs) if outs else np.zeros((0, config.EMBED_DIM), "float32")


@torch.no_grad()
def encode_texts(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Encode short texts. CLIP's text encoder is limited to 77 tokens, longer input is truncated."""
    model, proc = _load()
    outs = []
    for i in range(0, len(texts), batch_size):
        inputs = proc(text=texts[i:i + batch_size], return_tensors="pt",
                      padding=True, truncation=True, max_length=77)
        outs.append(_norm(_features(model.get_text_features(**inputs))))
    return np.concatenate(outs) if outs else np.zeros((0, config.EMBED_DIM), "float32")


def encode_descriptions(sentence_lists: list[list[str]]) -> np.ndarray:
    """One vector per description = normalised mean of its sentence embeddings.

    A full description is usually longer than 77 tokens, so embedding it as one
    string would silently drop most sentences. Averaging per-sentence vectors
    keeps every sentence's contribution.
    """
    flat, owner = [], []
    for i, sents in enumerate(sentence_lists):
        for s in sents or [""]:
            flat.append(s)
            owner.append(i)
    vecs = encode_texts(flat)
    owner = np.asarray(owner)
    out = np.zeros((len(sentence_lists), vecs.shape[1]), "float32")
    np.add.at(out, owner, vecs)
    out /= np.linalg.norm(out, axis=1, keepdims=True).clip(1e-12)
    return out
