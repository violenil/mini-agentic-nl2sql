#!/bin/bash
#SBATCH --job-name=nl2sql
#SBATCH --account=sedar
#SBATCH --partition=gpu
#SBATCH --gpus=rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/nl2sql_%A_%a.out
#SBATCH --error=logs/nl2sql_%A_%a.err

# One array task per model (0 = 9b, 1 = 4b), each on its own RTX 3090 with its own Ollama
# server. All arguments are passed to `python -m nl2sql.run_eval` (except --models), e.g.
#
#   sbatch slurm/run_eval.sbatch --pilot --interleave --tag cluster-pilot
#   sbatch --array=0 slurm/run_eval.sbatch --interleave --tag cluster-full     # 9b only
#
# Submit from the repository root (logs/ must exist). Runs resume: resubmitting the same command
# skips the questions already done. --account, --time etc. can be overridden on the sbatch line.

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1       # everything was cached by slurm/setup.sh; nodes may be offline

MODELS=(9b 4b)
MODEL=${MODELS[${SLURM_ARRAY_TASK_ID:-0}]}
declare -A OLLAMA_TAG=([9b]=qwen3.5:9b [4b]=qwen3.5:4b)

echo "job $SLURM_JOB_ID (task ${SLURM_ARRAY_TASK_ID:-0}) on $(hostname), model $MODEL, $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

# A private Ollama server for this job. Jobs on the same node share the network, so each job
# uses its own port.
export OLLAMA_HOST="127.0.0.1:$((20000 + SLURM_JOB_ID % 20000))"
OLLAMA_LOG="logs/ollama_${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}.log"
ollama serve > "$OLLAMA_LOG" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 120); do curl -sf "http://$OLLAMA_HOST/api/tags" >/dev/null && break; sleep 1; done
curl -sf "http://$OLLAMA_HOST/api/tags" >/dev/null || { echo "Ollama did not start"; cat "$OLLAMA_LOG"; exit 1; }

# Warm up through the same client and request options as the run. The prompts must be long:
# the first long prompt of a job pays a one-time GPU setup (~35 s in the smoke test, even with
# the model loaded), which a short prompt does not trigger.
python - <<PY
import time
from nl2sql.llm import make_client
from nl2sql.tools import TOOL_SPECS
llm = make_client("$MODEL", "ollama", "http://$OLLAMA_HOST", count_tokens=False)
filler = "CREATE TABLE t (id INTEGER PRIMARY KEY, name TEXT, value REAL);\n" * 120   # ~2k tokens
for i, tools in enumerate([None, TOOL_SPECS, None]):
    t = time.perf_counter()
    r = llm.chat([{"role": "user", "content": filler + f"Warm-up {i}. Say hi."}], tools=tools)
    print(f"warm-up {i + 1}: {time.perf_counter() - t:.1f}s (prompt eval {r.prompt_eval_s}s, "
          f"load {r.load_s}s, {r.prompt_tokens} prompt tokens), error {r.error}")
PY
ollama ps
grep -iE "inference compute|offload" "$OLLAMA_LOG" | tail -3 || true   # must say CUDA, all layers on GPU

# SQLite over NFS is slow (and its file locking unreliable): copy the databases (1.4 GB) to the
# node's local disk, as the Idiap docs recommend. Slurm deletes $TMPDIR when the job ends.
DB_SRC=$(python -c "from nl2sql.data import find_db_root; print(find_db_root())")
DB_LOCAL="${TMPDIR:-/tmp}/dev_databases"
echo "copying databases to $DB_LOCAL ..."
cp -r "$DB_SRC" "$DB_LOCAL"
du -sh "$DB_LOCAL"

python -m nl2sql.run_eval --models "$MODEL" --base-url "http://$OLLAMA_HOST" --db-root "$DB_LOCAL" "$@"
echo "done $(date)"
