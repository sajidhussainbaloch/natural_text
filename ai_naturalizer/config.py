"""
Central configuration for AI Text Naturalizer.
Edit these values to match your local setup.
"""

from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
INPUT_DIR = DATA_DIR / "input"
OUTPUT_DIR = DATA_DIR / "output"
MODELS_DIR = DATA_DIR / "models"
DB_PATH = DATA_DIR / "results.db"

# Ensure directories exist
for _d in (INPUT_DIR, OUTPUT_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ── LLM backend ───────────────────────────────────────────────────────────────
# Path to your downloaded .gguf file, e.g.:
#   data/models/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
#   data/models/qwen2.5-1.5b-instruct-q4_k_m.gguf
MODEL_PATH: str = str(MODELS_DIR / "tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf")

# llama.cpp parameters
LLM_N_CTX: int = 2048          # context window
LLM_N_GPU_LAYERS: int = 0       # 0 = CPU only; set higher if you have a GPU
LLM_VERBOSE: bool = False

# Generation parameters
MAX_NEW_TOKENS: int = 768
TEMPERATURE: float = 0.75
TOP_P: float = 0.92
REPEAT_PENALTY: float = 1.18

# ── Rewriting ─────────────────────────────────────────────────────────────────
MAX_RETRIES: int = 3            # max regeneration attempts per paragraph

# Style modes available in the UI
STYLE_MODES = ["academic", "general", "plain"]

# ── Semantic similarity thresholds ────────────────────────────────────────────
# Cosine similarity between original and rewritten paragraph embeddings.
# These are experimental starting points, not universal rules.
SIMILARITY_HIGH: float = 0.88   # "very similar"
SIMILARITY_OK: float = 0.65     # accept rewrites that change phrasing substantially
# Below SIMILARITY_OK → quality check fails → trigger retry

# ── Embedding model ───────────────────────────────────────────────────────────
# Lightweight 22M-param model; works well on CPU.
EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

# ── Grammar checking ──────────────────────────────────────────────────────────
# language-tool-python automatically downloads and manages the LanguageTool
# Java server on first run.  Set to False to skip grammar checking entirely.
GRAMMAR_ENABLED: bool = True
GRAMMAR_LANGUAGE: str = "en-US"

# ── UI ────────────────────────────────────────────────────────────────────────
GRADIO_PORT: int = 7860
GRADIO_SHARE: bool = False      # set True to get a public link
