#!/bin/bash
# One-time setup on the cluster. Run from the repository root, in an interactive CPU session
# (or on the login node if that session has no internet access):
#
#   salloc -A <project> -p cpu -c 4 --mem 16G -t 02:00:00
#   bash slurm/setup.sh
#
# Safe to re-run: every step skips what is already there.
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env.sh
mkdir -p "$NL2SQL_SCRATCH" "$OLLAMA_MODELS" logs

echo "== 1. uv + Python environment"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
[ -d .venv ] || uv venv .venv -p 3.12
uv pip install -p .venv -r requirements.txt
source .venv/bin/activate

echo "== 2. databases, questions, tokenizers, gold results"
python -m nl2sql.prepare

echo "== 3. Ollama $OLLAMA_VERSION (user-space install, no root needed)"
if [ ! -x "$OLLAMA_DIR/bin/ollama" ]; then
    mkdir -p "$OLLAMA_DIR"
    curl -fL "https://github.com/ollama/ollama/releases/download/v$OLLAMA_VERSION/ollama-linux-amd64.tar.zst" \
        | zstd -d | tar -x -C "$OLLAMA_DIR"
fi
ollama --version || true

echo "== 4. model weights"
export OLLAMA_HOST="127.0.0.1:$((20000 + RANDOM % 20000))"
ollama serve > "$NL2SQL_SCRATCH/ollama-setup.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 60); do curl -sf "http://$OLLAMA_HOST/api/tags" >/dev/null && break; sleep 1; done
ollama pull qwen3.5:9b
ollama pull qwen3.5:4b
ollama list

echo "== 5. tests (no GPU or model needed)"
python -m pytest -q tests

echo "Setup done. Next: sbatch slurm/run_eval.sbatch --question-ids 1505 --tag cluster-smoke"
