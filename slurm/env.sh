# Shared settings for the cluster scripts. Sourced by slurm/setup.sh and slurm/run_eval.sbatch.
# Large files (Ollama, model weights, caches) go to /idiap/temp (1 TB, not backed up), because the
# home directory has a 20 GB quota. Code, data and results stay in the repository checkout.

# Ollama release; keep it equal to your laptop's `ollama --version` while comparing runs.
export OLLAMA_VERSION="${OLLAMA_VERSION:-0.40.19}"

export NL2SQL_SCRATCH="${NL2SQL_SCRATCH:-/idiap/temp/$USER/nl2sql}"
export OLLAMA_DIR="$NL2SQL_SCRATCH/ollama-$OLLAMA_VERSION"    # binary + CUDA libraries
export OLLAMA_MODELS="$NL2SQL_SCRATCH/ollama-models"          # model weights (~12 GB for both)
export HF_HOME="$NL2SQL_SCRATCH/huggingface"                  # dataset + tokenizers
export UV_CACHE_DIR="$NL2SQL_SCRATCH/uv-cache"
export PATH="$OLLAMA_DIR/bin:$HOME/.local/bin:$PATH"
# CUDA's compiled-kernel cache (default ~/.nv, 256 MB): bigger and on scratch, kept across jobs
export CUDA_CACHE_PATH="$NL2SQL_SCRATCH/cuda-cache"
export CUDA_CACHE_MAXSIZE=4294967296

# Keep the model loaded for the whole job; one request at a time (sequential runs, clean timing).
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=1
export OLLAMA_MAX_LOADED_MODELS=1

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
