"""
Sentence-embedding model singleton (sentence-transformers).
Loaded once at first use; reused across the session.
"""

from __future__ import annotations

import numpy as np

import config as cfg

_instance: "EmbeddingModel | None" = None


class EmbeddingModel:
    """
    Wraps SentenceTransformer with a simple encode() interface.
    Uses all-MiniLM-L6-v2 by default (22M params, fast on CPU).
    """

    def __init__(self, model_name: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required: pip install sentence-transformers"
            ) from e

        name = model_name or cfg.EMBEDDING_MODEL
        self._model = SentenceTransformer(name)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return a 2-D array of shape (len(texts), embedding_dim)."""
        return self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)


def get_embedding_model(model_name: str | None = None) -> EmbeddingModel:
    """
    Return the process-level singleton EmbeddingModel, creating it on first call.
    Subsequent calls return the same instance regardless of *model_name*.
    """
    global _instance
    if _instance is None:
        _instance = EmbeddingModel(model_name)
    return _instance
