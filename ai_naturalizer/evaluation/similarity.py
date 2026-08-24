"""
Pairwise semantic similarity using sentence-transformers.
"""

from __future__ import annotations

import numpy as np

from models.embeddings import EmbeddingModel


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two 1-D vectors."""
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def compute_similarity(original: str, rewritten: str, model: EmbeddingModel) -> float:
    """Return cosine similarity between two texts."""
    vecs = model.encode([original, rewritten])
    return round(cosine_similarity(vecs[0], vecs[1]), 4)


def compute_pairwise_similarity(
    originals: list[str],
    rewritten: list[str],
    model: EmbeddingModel,
) -> list[float]:
    """Batch cosine similarity for lists of equal length."""
    if not originals:
        return []
    all_texts = originals + rewritten
    vecs = model.encode(all_texts)
    n = len(originals)
    return [
        round(cosine_similarity(vecs[i], vecs[n + i]), 4)
        for i in range(n)
    ]


def aggregate_similarity(scores: list[float]) -> dict:
    """Descriptive statistics over a list of similarity scores."""
    if not scores:
        return {}
    import statistics
    return {
        "mean": round(statistics.mean(scores), 4),
        "min": round(min(scores), 4),
        "max": round(max(scores), 4),
        "stdev": round(statistics.stdev(scores), 4) if len(scores) > 1 else 0.0,
    }
