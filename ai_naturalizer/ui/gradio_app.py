"""
Gradio UI for AI Text Naturalizer — redesigned for usability.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import gradio as gr
import pandas as pd

import config as cfg
from processing.document_loader import load_text
from processing.preprocessing import clean_text, split_paragraphs
from models.embeddings import get_embedding_model
from models.llm import get_llm
from rewriting.rewriter import rewrite_document
from evaluation.statistics import compare_texts
from evaluation.grammar import GrammarChecker

# ── Lazy singletons ───────────────────────────────────────────────────────────
_llm = None
_embed = None
_grammar: GrammarChecker | None = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = get_llm()
    return _llm


def _get_embed():
    global _embed
    if _embed is None:
        _embed = get_embedding_model()
    return _embed


def _get_grammar():
    global _grammar
    if _grammar is None and cfg.GRAMMAR_ENABLED:
        _grammar = GrammarChecker()
    return _grammar


# ── Helpers ───────────────────────────────────────────────────────────────────

def _word_count(text: str) -> int:
    return len(text.split()) if text.strip() else 0


def _stats_line(original: str, rewritten: str) -> str:
    orig_w = _word_count(original)
    rew_w  = _word_count(rewritten)
    diff   = rew_w - orig_w
    sign   = "+" if diff >= 0 else ""
    return f"Original: {orig_w} words  →  Rewritten: {rew_w} words  ({sign}{diff})"


# ── Core streaming function ───────────────────────────────────────────────────

def naturalize(text_input: str, file_input, style: str, progress=gr.Progress(track_tqdm=False)):
    """Generator: yields (rewritten, side_by_side, stats_line, metrics_df, status) per paragraph."""
    raw_text = ""
    if file_input is not None:
        raw_text = load_text(file_input.name)
    elif text_input.strip():
        raw_text = text_input
    else:
        yield "", _make_comparison("", ""), "—", pd.DataFrame(), "⚠ Please enter text or upload a file."
        return

    cleaned    = clean_text(raw_text)
    paragraphs = split_paragraphs(cleaned)

    if not paragraphs:
        yield "", _make_comparison("", ""), "—", pd.DataFrame(), "⚠ No processable paragraphs found."
        return

    llm     = _get_llm()
    embed   = _get_embed()
    grammar = _get_grammar()

    orig_parts: list[str] = []
    rew_parts:  list[str] = []
    all_metrics: list[pd.DataFrame] = []
    total = len(paragraphs)
    progress(0, desc="Starting…")

    for i, result in enumerate(rewrite_document(paragraphs, llm, embed, style=style)):
        orig_parts.append(result.original)
        rew_parts.append(result.rewritten)

        grammar_orig = grammar_rew = 0
        if grammar:
            grammar_orig = grammar.check(result.original).error_count
            grammar_rew  = grammar.check(result.rewritten).error_count

        para_df = compare_texts(result.original, result.rewritten, similarity=result.quality.similarity)
        grammar_rows = pd.DataFrame([{
            "metric": "grammar_errors",
            "original": grammar_orig,
            "rewritten": grammar_rew,
            "delta": grammar_rew - grammar_orig,
        }])
        para_df = pd.concat([para_df, grammar_rows], ignore_index=True)
        all_metrics.append(para_df)

        combined = pd.concat(all_metrics)
        agg = (
            combined[combined["original"].apply(lambda x: isinstance(x, (int, float)))]
            .groupby("metric")[["original", "rewritten", "delta"]]
            .mean().round(3).reset_index()
        )

        full_orig = "\n\n".join(orig_parts)
        full_rew  = "\n\n".join(rew_parts)
        qc_icon   = "✅" if result.quality.passed else "⚠️"
        status    = (
            f"{qc_icon} Paragraph {i+1}/{total}  |  "
            f"Similarity: {result.quality.similarity:.0%}  |  "
            f"Attempts: {result.attempts}"
        )

        progress((i + 1) / total, desc=f"Paragraph {i+1}/{total}")

        yield (
            full_rew,
            _make_comparison(full_orig, full_rew),
            _stats_line(full_orig, full_rew),
            agg,
            status,
        )


def _make_comparison(orig: str, rew: str) -> str:
    """Format side-by-side as simple labelled blocks for the single textbox."""
    if not orig and not rew:
        return ""
    lines = []
    o_paras = orig.split("\n\n") if orig else [""]
    r_paras = rew.split("\n\n")  if rew  else [""]
    for idx, (o, r) in enumerate(zip(o_paras, r_paras), 1):
        lines.append(f"── Paragraph {idx} ──────────────────────────")
        lines.append(f"ORIGINAL:\n{o.strip()}")
        lines.append(f"\nNATURALIZED:\n{r.strip()}")
        lines.append("")
    return "\n".join(lines)


def create_download(rewritten_text: str):
    if not rewritten_text.strip():
        return None
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".txt", mode="w", encoding="utf-8")
    tmp.write(rewritten_text)
    tmp.close()
    return tmp.name


def clear_all():
    return "", None, "academic", "", "", "—", pd.DataFrame(), "Ready."


# ── Build the Gradio interface ────────────────────────────────────────────────

def build() -> gr.Blocks:
    with gr.Blocks(title="AI Text Naturalizer") as demo:

        # ── Header ────────────────────────────────────────────────────────────
        gr.Markdown("""
# 🖊️ AI Text Naturalizer
**Transform AI-generated text into natural, human-sounding writing — 100% local, no API keys.**
> Paste your text, choose a style, and click **Naturalize**. Results stream paragraph-by-paragraph.
""")

        # ── Main layout ───────────────────────────────────────────────────────
        with gr.Row(equal_height=False):

            # LEFT: Input panel
            with gr.Column(scale=1, min_width=320):
                gr.Markdown("### 📥 Input")
                text_input = gr.Textbox(
                    label="Paste your AI-generated text here",
                    placeholder="e.g. It is important to note that machine learning utilizes large datasets...",
                    lines=12,
                    max_lines=30,
                )
                file_input = gr.File(
                    label="Or upload a file (.txt / .docx / .pdf)",
                    file_types=[".txt", ".docx", ".pdf"],
                )

                gr.Markdown("### ⚙️ Options")
                style_dd = gr.Dropdown(
                    label="Writing Style",
                    choices=[
                        ("Academic — formal but natural", "academic"),
                        ("General — everyday conversational",  "general"),
                        ("Plain   — simple short sentences",   "plain"),
                    ],
                    value="academic",
                )

                with gr.Row():
                    run_btn   = gr.Button("✨ Naturalize", variant="primary", scale=3)
                    clear_btn = gr.Button("🗑 Clear",       variant="secondary", scale=1)

                status_box = gr.Textbox(
                    label="Status",
                    value="Ready.",
                    interactive=False,
                    lines=2,
                )

            # RIGHT: Output panel
            with gr.Column(scale=2, min_width=480):
                gr.Markdown("### 📤 Output")
                stats_line = gr.Textbox(
                    label="Word count",
                    value="—",
                    interactive=False,
                    lines=1,
                )

                with gr.Tabs():
                    with gr.TabItem("✏️ Naturalized Text"):
                        rew_out = gr.Textbox(
                            label="Rewritten text (editable)",
                            lines=18,
                            max_lines=40,
                        )
                        with gr.Row():
                            download_btn  = gr.Button("💾 Download .txt", scale=2)
                            download_file = gr.File(
                                label="Download",
                                interactive=False,
                                scale=1,
                                visible=True,
                            )

                    with gr.TabItem("🔍 Side-by-Side Comparison"):
                        comparison_out = gr.Textbox(
                            label="Original vs Naturalized",
                            lines=22,
                            max_lines=50,
                            interactive=False,
                        )

                    with gr.TabItem("📊 Quality Metrics"):
                        metrics_table = gr.Dataframe(
                            label="Average metrics across all paragraphs",
                            interactive=False,
                            wrap=True,
                        )

        # ── How to use ────────────────────────────────────────────────────────
        with gr.Accordion("ℹ️ How to use", open=False):
            gr.Markdown("""
**Steps:**
1. Paste your AI-generated text in the left box (or upload a `.txt`, `.docx`, or `.pdf`)
2. Choose a writing style:
   - **Academic** — keeps scholarly tone but removes robotic phrasing
   - **General** — conversational, natural everyday English
   - **Plain** — short sentences, simple vocabulary
3. Click **Naturalize** — results appear paragraph by paragraph
4. Edit the output freely in the **Naturalized Text** tab
5. Click **Download .txt** to save

**What it changes:**
- Removes phrases like *"it is important to note"*, *"delve into"*, *"furthermore"*, *"utilize"*
- Replaces verbose constructions: *"in order to"* → *"to"*, *"due to the fact that"* → *"because"*
- Varies sentence openers and transitions
- Uses the local TinyLlama model for additional paraphrasing
""")

        # ── Wiring ────────────────────────────────────────────────────────────
        run_btn.click(
            fn=naturalize,
            inputs=[text_input, file_input, style_dd],
            outputs=[rew_out, comparison_out, stats_line, metrics_table, status_box],
        )

        clear_btn.click(
            fn=clear_all,
            inputs=[],
            outputs=[text_input, file_input, style_dd, rew_out, comparison_out,
                     stats_line, metrics_table, status_box],
        )

        download_btn.click(
            fn=create_download,
            inputs=[rew_out],
            outputs=[download_file],
        )

    return demo

