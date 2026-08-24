"""
Core rewriting pipeline.

Provides:
  rewrite_paragraph()  – single paragraph with retry loop
  rewrite_document()   – generator that yields one RewriteResult per paragraph
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generator

import config as cfg
from models.llm import LlamaCppLLM
from models.embeddings import EmbeddingModel
from rewriting.humanizer import humanize
from rewriting.prompts import build_rewrite_prompt
from rewriting.quality_control import run_quality_check, QualityResult


@dataclass
class RewriteResult:
    original: str
    rewritten: str
    attempts: int
    quality: QualityResult
    style: str = "academic"


def rewrite_paragraph(
    paragraph: str,
    llm: LlamaCppLLM,
    embedding_model: EmbeddingModel,
    style: str = "academic",
    max_retries: int | None = None,
) -> RewriteResult:
    retries = max_retries if max_retries is not None else cfg.MAX_RETRIES
    prompt = build_rewrite_prompt(paragraph, style)

    # Rule-based pass — always produces a meaningfully different baseline
    rule_based = humanize(paragraph)

    best: tuple[str, QualityResult] | None = None

    for attempt in range(1, retries + 2):
        raw = llm.generate(prompt)

        # Strip residual prefixes the model may echo
        for prefix in ("REWRITTEN:", "Rewritten:", "rewritten:", "Here is", "Here's"):
            if raw.lower().startswith(prefix.lower()):
                raw = raw[len(prefix):].lstrip(": \n")
                break

        # Apply rule-based humanizer on top of LLM output for best result
        raw = humanize(raw)

        if not raw.strip() or len(raw.split()) < 3:
            raw = rule_based

        qc = run_quality_check(paragraph, raw, embedding_model)

        if qc.passed:
            return RewriteResult(
                original=paragraph,
                rewritten=raw,
                attempts=attempt,
                quality=qc,
                style=style,
            )

        if best is None or qc.similarity > best[1].similarity:
            best = (raw, qc)

    # All LLM attempts failed — evaluate rule-based output
    rb_qc = run_quality_check(paragraph, rule_based, embedding_model)

    # Pick whichever output changed the text more (lower similarity = more change)
    llm_text, llm_qc = best  # type: ignore[misc]
    if rb_qc.similarity <= llm_qc.similarity and rule_based.strip():
        final_text, final_qc = rule_based, rb_qc
    else:
        final_text, final_qc = llm_text, llm_qc

    return RewriteResult(
        original=paragraph,
        rewritten=final_text,
        attempts=retries + 1,
        quality=final_qc,
        style=style,
    )


def rewrite_document(
    paragraphs: list[str],
    llm: LlamaCppLLM,
    embedding_model: EmbeddingModel,
    style: str = "academic",
    max_retries: int | None = None,
) -> Generator[RewriteResult, None, None]:
    """
    Generator that rewrites each paragraph in *paragraphs* and yields a
    RewriteResult as soon as it finishes.

    This powers the Gradio streaming UI: the caller can display each result
    immediately rather than waiting for the full document.
    """
    for paragraph in paragraphs:
        yield rewrite_paragraph(
            paragraph,
            llm,
            embedding_model,
            style=style,
            max_retries=max_retries,
        )
