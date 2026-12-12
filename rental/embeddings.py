"""Local sentence embeddings (BAAI/bge-small-en-v1.5 through fastembed / ONNX Runtime).

Runs on CPU with no API key, so indexing and search work offline and in CI. bge models expect
an instruction prefix on queries but not on passages; fastembed's query_embed/passage_embed
apply the right one.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMENSIONS = 384


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=MODEL_NAME)


def embed_passages(texts: list[str]) -> np.ndarray:
    return np.array(list(_model().passage_embed(texts, batch_size=64)), dtype=np.float32)


def embed_query(text: str) -> np.ndarray:
    return np.array(next(iter(_model().query_embed(text))), dtype=np.float32)
