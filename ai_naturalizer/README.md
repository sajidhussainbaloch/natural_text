# AI Text Naturalizer

A local Gradio application that rewrites AI-generated text into clearer, more natural English. It runs locally with a quantized TinyLlama GGUF model and does not require an API key.

## Features

- Rewrite pasted text or upload `.txt`, `.docx`, and `.pdf` files
- Choose academic, general, or plain-English style
- Process documents paragraph by paragraph
- Compare original and naturalized text
- Review similarity, readability, lexical, and grammar metrics
- Download the rewritten text as a `.txt` file
- Rule-based cleanup removes common AI-style phrases even when the small local model produces little variation

## Requirements

- Python 3.10 or newer
- Enough RAM for the local GGUF model
- Java runtime if grammar checking is enabled

## Setup

From the repository root:

```powershell
cd ai_naturalizer
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The included model should be located at:

```text
ai_naturalizer/data/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
```

If the model is stored elsewhere, update `MODEL_PATH` in `ai_naturalizer/config.py` or pass a path with `--model`.

## Run

```powershell
cd ai_naturalizer
python app.py --port 7861
```

Open `http://127.0.0.1:7861` in a browser.

Useful options:

```text
python app.py --help
python app.py --model data/models/your-model.gguf --port 7862
python app.py --port 7861 --share
```

## How It Works

1. Text is loaded and split into paragraphs.
2. TinyLlama generates a paraphrase using the selected style.
3. A deterministic humanizer removes common robotic phrases and verbose constructions.
4. Semantic similarity, length, readability, lexical, and grammar checks are calculated.
5. Results stream into the Gradio interface as each paragraph finishes.

## Project Layout

```text
ai_naturalizer/
├── app.py                  # Application entry point
├── config.py               # Local model and processing settings
├── models/                 # LLM and embedding backends
├── processing/             # File loading and text preprocessing
├── rewriting/              # Prompts, humanizer, rewriting, quality control
├── evaluation/             # Readability, grammar, similarity, and statistics
├── ui/                     # Gradio interface
├── data/models/            # Local GGUF model files
└── scripts/                # Batch evaluation utilities
```

## Notes

This project is designed for local experimentation. A small 1.1B parameter model may preserve wording or produce limited paraphrases; the rule-based humanizer provides a reliable baseline transformation. For stronger rewriting quality, configure a larger instruction-tuned GGUF model in `config.py`.
