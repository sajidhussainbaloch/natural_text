"""
Aggregate metrics into DataFrames and persist runs to SQLite.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from evaluation.readability import compute_readability
from evaluation.lexical_metrics import compute_lexical_metrics


def compare_texts(original: str, rewritten: str, similarity: float | None = None) -> pd.DataFrame:
    """
    Return a DataFrame comparing readability + lexical metrics for a
    single original/rewritten pair.

    Columns: metric | original | rewritten | delta
    """
    orig_r = compute_readability(original)
    rew_r = compute_readability(rewritten)
    orig_l = compute_lexical_metrics(original)
    rew_l = compute_lexical_metrics(rewritten)

    # Flatten scalar metrics only (skip list-valued ones like repeated_ngrams)
    scalar_keys_r = list(orig_r.keys())
    scalar_keys_l = [k for k in orig_l if not isinstance(orig_l[k], list)]

    rows = []
    for key in scalar_keys_r + scalar_keys_l:
        o_val = orig_r.get(key) if key in orig_r else orig_l.get(key)
        r_val = rew_r.get(key) if key in rew_r else rew_l.get(key)
        try:
            delta = round(float(r_val) - float(o_val), 3)
        except (TypeError, ValueError):
            delta = None
        rows.append({"metric": key, "original": o_val, "rewritten": r_val, "delta": delta})

    if similarity is not None:
        rows.append({
            "metric": "semantic_similarity",
            "original": None,
            "rewritten": similarity,
            "delta": None,
        })

    return pd.DataFrame(rows)


def compare_documents(
    original_paragraphs: list[str],
    rewritten_paragraphs: list[str],
    similarities: list[float] | None = None,
) -> pd.DataFrame:
    """
    Aggregate metrics across all paragraph pairs in a document.
    Returns one row per metric with mean values.
    """
    frames = []
    for i, (orig, rew) in enumerate(zip(original_paragraphs, rewritten_paragraphs)):
        sim = similarities[i] if similarities else None
        frames.append(compare_texts(orig, rew, sim))

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames)
    # Average numeric metrics
    numeric = combined[combined["original"].apply(lambda x: isinstance(x, (int, float)))]
    summary = (
        numeric.groupby("metric")[["original", "rewritten", "delta"]]
        .mean()
        .round(3)
        .reset_index()
    )
    return summary


# ── SQLite persistence ────────────────────────────────────────────────────────

def _get_conn(db_path: str | Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db(db_path: str | Path) -> None:
    """Create tables if they don't exist."""
    conn = _get_conn(db_path)
    with conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT    NOT NULL,
                model     TEXT,
                style     TEXT,
                input_file TEXT
            );

            CREATE TABLE IF NOT EXISTS paragraphs (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id     INTEGER NOT NULL REFERENCES runs(id),
                original   TEXT,
                rewritten  TEXT,
                similarity REAL,
                attempts   INTEGER
            );

            CREATE TABLE IF NOT EXISTS metrics (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id         INTEGER NOT NULL REFERENCES runs(id),
                metric_name    TEXT,
                original_value REAL,
                rewritten_value REAL
            );
        """)
    conn.close()


def save_run(
    db_path: str | Path,
    model: str,
    style: str,
    input_file: str,
    paragraph_results: list[dict],
    metrics_df: pd.DataFrame,
) -> int:
    """
    Persist a completed run.  Returns the new run id.

    Each entry in *paragraph_results* must have keys:
        original, rewritten, similarity, attempts
    """
    init_db(db_path)
    conn = _get_conn(db_path)
    with conn:
        cur = conn.execute(
            "INSERT INTO runs (timestamp, model, style, input_file) VALUES (?,?,?,?)",
            (datetime.utcnow().isoformat(), model, style, input_file),
        )
        run_id = cur.lastrowid

        conn.executemany(
            "INSERT INTO paragraphs (run_id, original, rewritten, similarity, attempts) "
            "VALUES (?,?,?,?,?)",
            [
                (run_id, p["original"], p["rewritten"], p["similarity"], p["attempts"])
                for p in paragraph_results
            ],
        )

        for _, row in metrics_df.iterrows():
            conn.execute(
                "INSERT INTO metrics (run_id, metric_name, original_value, rewritten_value) "
                "VALUES (?,?,?,?)",
                (run_id, row["metric"], row.get("original"), row.get("rewritten")),
            )

    conn.close()
    return run_id


def export_csv(df: pd.DataFrame, path: str | Path) -> None:
    df.to_csv(str(path), index=False)
