"""
Quality control: semantic similarity and length-ratio guards.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import config as cfg
from evaluation.similarity import compute_similarity
from models.embeddings import EmbeddingModel


@dataclass
class QualityResult:
    passed: bool
    similarity: float
    length_ratio: float        # rewritten / original word count
    issues: list[str] = field(default_factory=list)


def check_similarity(original: str, rewritten: str, model: EmbeddingModel) -> float:
    """Return cosine similarity between original and rewritten texts."""
    return compute_similarity(original, rewritten, model)


def check_length_ratio(original: str, rewritten: str) -> float:
    """Return rewritten/original word-count ratio."""
    orig_len = max(len(original.split()), 1)
    rew_len = len(rewritten.split())
    return round(rew_len / orig_len, 3)


def run_quality_check(
    original: str,
    rewritten: str,
    model: EmbeddingModel,
    similarity_threshold: float | None = None,
    min_length_ratio: float = 0.5,
    max_length_ratio: float = 1.8,
) -> QualityResult:
    """
    Run all quality checks on a rewritten paragraph.

    A result is *passed* when:
    - cosine similarity ≥ similarity_threshold (default: cfg.SIMILARITY_OK)
    - length ratio is within [min_length_ratio, max_length_ratio]
    - rewritten text is not empty
    """
    threshold = similarity_threshold if similarity_threshold is not None else cfg.SIMILARITY_OK
    issues: list[str] = []

    # Guard: empty output
    if not rewritten.strip():
        return QualityResult(passed=False, similarity=0.0, length_ratio=0.0,
                             issues=["Empty output from model"])

    similarity = check_similarity(original, rewritten, model)
    ratio = check_length_ratio(original, rewritten)

    if similarity < threshold:
        issues.append(
            f"Semantic similarity {similarity:.3f} is below threshold {threshold}"
        )
    if ratio < min_length_ratio:
        issues.append(
            f"Rewritten text is too short (ratio {ratio:.2f} < {min_length_ratio})"
        )
    if ratio > max_length_ratio:
        issues.append(
            f"Rewritten text is too long (ratio {ratio:.2f} > {max_length_ratio})"
        )

    return QualityResult(
        passed=len(issues) == 0,
        similarity=similarity,
        length_ratio=ratio,
        issues=issues,
    )
