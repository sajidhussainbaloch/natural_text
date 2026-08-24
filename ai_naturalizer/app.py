"""
Entry point for AI Text Naturalizer.

Usage:
    python app.py
    python app.py --model data/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
    python app.py --port 7861 --share
"""

import argparse
import sys
from pathlib import Path

import gradio as gr

# Add the project root to sys.path so all subpackages resolve correctly
sys.path.insert(0, str(Path(__file__).parent))

import config as cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Text Naturalizer")
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Path to GGUF model file. "
            "Overrides MODEL_PATH in config.py. "
            "Example: data/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
        ),
    )
    parser.add_argument("--port", type=int, default=cfg.GRADIO_PORT)
    parser.add_argument(
        "--share",
        action="store_true",
        default=cfg.GRADIO_SHARE,
        help="Generate a public Gradio share link.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Override config if model path provided via CLI
    if args.model:
        cfg.MODEL_PATH = str(Path(args.model).resolve())

    # Import UI here so lazy singletons pick up any config overrides above
    from ui.gradio_app import build
    demo = build()
    demo.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())


if __name__ == "__main__":
    main()
