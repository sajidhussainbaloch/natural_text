"""
Batch evaluation script for Dataset A / B / C comparison.

Usage:
    python scripts/batch_evaluate.py \\
        --dataset-a data/input/human/ \\
        --dataset-b data/input/ai_generated/ \\
        --dataset-c data/input/ai_naturalized/ \\
        --model     data/models/model.gguf \\
        --style     academic \\
        --output    data/output/batch_results.csv

Each dataset folder should contain .txt files.
The script rewrites Dataset B → produces Dataset C automatically if
--dataset-c is not supplied.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Resolve project root so imports work when called from scripts/
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

import config as cfg
from processing.document_loader import load_txt
from processing.preprocessing import clean_text, split_paragraphs
from models.llm import get_llm
from models.embeddings import get_embedding_model
from rewriting.rewriter import rewrite_document
from evaluation.statistics import compare_documents, init_db, save_run, export_csv
from evaluation.grammar import GrammarChecker


def process_folder(
    folder: Path,
    llm=None,
    embed=None,
    style: str = "academic",
    do_rewrite: bool = False,
) -> list[dict]:
    """
    Process all .txt files in *folder*.
    If *do_rewrite* is True, run the naturalisation pipeline.
    Returns a list of per-paragraph dicts with metrics.
    """
    grammar = GrammarChecker() if cfg.GRAMMAR_ENABLED else None
    rows: list[dict] = []

    txt_files = sorted(folder.glob("*.txt"))
    if not txt_files:
        print(f"  [warn] No .txt files found in {folder}")
        return rows

    for fpath in txt_files:
        print(f"  Processing {fpath.name}…")
        raw = load_txt(fpath)
        cleaned = clean_text(raw)
        paragraphs = split_paragraphs(cleaned)

        if do_rewrite and llm and embed:
            results = list(rewrite_document(paragraphs, llm, embed, style=style))
            for r in results:
                gram_orig = grammar.check(r.original).error_count if grammar else None
                gram_rew = grammar.check(r.rewritten).error_count if grammar else None
                rows.append({
                    "file": fpath.name,
                    "dataset": folder.name,
                    "original": r.original,
                    "rewritten": r.rewritten,
                    "similarity": r.quality.similarity,
                    "attempts": r.attempts,
                    "grammar_errors_orig": gram_orig,
                    "grammar_errors_rew": gram_rew,
                })
        else:
            for para in paragraphs:
                gram = grammar.check(para).error_count if grammar else None
                rows.append({
                    "file": fpath.name,
                    "dataset": folder.name,
                    "original": para,
                    "rewritten": None,
                    "similarity": None,
                    "attempts": None,
                    "grammar_errors_orig": gram,
                    "grammar_errors_rew": None,
                })

    if grammar:
        grammar.close()

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch evaluation: Dataset A / B / C")
    parser.add_argument("--dataset-a", type=Path, required=True, help="Human-written .txt folder")
    parser.add_argument("--dataset-b", type=Path, required=True, help="AI-generated .txt folder")
    parser.add_argument("--dataset-c", type=Path, default=None,
                        help="Pre-naturalized .txt folder (optional; if omitted, B is rewritten)")
    parser.add_argument("--model", type=str, default=None, help="Path to GGUF model file")
    parser.add_argument("--style", default="academic", choices=cfg.STYLE_MODES)
    parser.add_argument("--output", type=Path, default=cfg.OUTPUT_DIR / "batch_results.csv")
    args = parser.parse_args()

    if args.model:
        cfg.MODEL_PATH = str(Path(args.model).resolve())

    print("Loading LLM and embedding model…")
    llm = get_llm()
    embed = get_embedding_model()

    all_rows: list[dict] = []

    print(f"\n[Dataset A] Human-written — {args.dataset_a}")
    all_rows += process_folder(args.dataset_a, do_rewrite=False)

    print(f"\n[Dataset B] AI-generated — {args.dataset_b}")
    all_rows += process_folder(args.dataset_b, do_rewrite=False)

    if args.dataset_c:
        print(f"\n[Dataset C] Pre-naturalized — {args.dataset_c}")
        all_rows += process_folder(args.dataset_c, do_rewrite=False)
    else:
        print(f"\n[Dataset C] Naturalizing Dataset B with style='{args.style}'…")
        # Process B again but with rewriting
        b_rows = process_folder(args.dataset_b, llm=llm, embed=embed,
                                style=args.style, do_rewrite=True)
        for r in b_rows:
            r["dataset"] = "C_naturalized"
        all_rows += b_rows

    df = pd.DataFrame(all_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_csv(df, args.output)
    print(f"\n✓ Results saved to {args.output}")
    print(df.groupby("dataset")[["similarity", "grammar_errors_orig"]].describe())


if __name__ == "__main__":
    main()
