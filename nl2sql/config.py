"""Shared constants. Every condition reads its limits from here so the setups stay identical."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = PROJECT_ROOT / "results"

# --- Dataset -------------------------------------------------------------------------------
HF_DATASET = "birdsql/bird_mini_dev"
# Pinned revision of the HF repo (2026-10-27). It holds both the reviewed 2026 annotations
# (data/) and the original 2025 release (archive/), so both can be loaded reproducibly.
HF_REVISION = "5b256b5a9c17478f06ed6912612e9a14d17065c8"
HF_FILES = {
    "2026": "data/mini_dev_sqlite.jsonl",
    "2025": "archive/bird_mini_dev_2025-07-04/data/mini_dev_sqlite-00000-of-00001.json",
}
DEFAULT_VERSION = "2025"  # the release the plan's difficulty counts (148/250/102) refer to
DB_ZIP_URL = "https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip"

# --- Models --------------------------------------------------------------------------------
MODELS = {
    "9b": {"ollama": "qwen3.5:9b", "hf": "Qwen/Qwen3.5-9B"},
    "4b": {"ollama": "qwen3.5:4b", "hf": "Qwen/Qwen3.5-4B"},
}
OLLAMA_URL = "http://localhost:11434"
VLLM_URL = "http://localhost:8000/v1"

# --- Decoding (identical for every condition) ----------------------------------------------
TEMPERATURE = 0.0
SEED = 42
NUM_CTX = 32768          # Ollama's default context is small; set it explicitly or the schema is truncated silently
MAX_OUTPUT_TOKENS = 1024
PRESENCE_PENALTY = 0.0   # raise (e.g. 0.3) if the pilot shows repetition loops

# --- Agent / executor limits ---------------------------------------------------------------
MAX_STEPS = 8            # LLM calls per agent episode
ROW_CAP = 20             # rows returned by run_query / sample_rows
DISTINCT_CAP = 50        # values returned by distinct_values
QUERY_TIMEOUT_S = 10.0   # agent tool queries and the retry check in condition B
SCORE_TIMEOUT_S = 60.0   # executing the final prediction for scoring (2025 gold q518 alone takes ~40 s)
GOLD_TIMEOUT_S = 300.0   # gold queries are run once and cached (2025 q701 takes ~220 s)
MAX_RESULT_ROWS = 100_000  # hard cap when fetching full results for scoring
CELL_CHARS = 200         # truncate long cells in tool output

CONDITIONS = ("A", "B", "C")
CONDITION_NAMES = {"A": "single-shot", "B": "single-shot+retry", "C": "agent"}
