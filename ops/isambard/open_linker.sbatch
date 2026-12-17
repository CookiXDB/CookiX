#!/bin/bash
#SBATCH --job-name=cookix-open-linker
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=cookix-open-linker-%j.out
#
# Phase 18's decisive measurement, on open weights we already hold — no API key,
# no per-call cost, and the weights are pinned so the published number is
# reproducible by anyone with the same checkpoint.
#
# The question: does a model-assisted entity linker clear the ~70% link accuracy
# that flips CookiX's end-to-end result from a loss to a win? Measured position:
# surface linker at 57.2% gives CookiX 0.366 against BM25's 0.413 and dense's
# 0.400. Oracle-linked it scores 0.578, so the entire gap is entity linking.
#
#   MODEL=$SCRATCH/models/gpt-oss-20b EVAL_LIMIT=500 \
#     sbatch --account=brics.<proj> ops/isambard/open_linker.sbatch
#
set -uo pipefail
source /opt/cray/pe/lmod/lmod/init/bash 2>/dev/null || true
[[ -n "${SCRATCH:-}" ]] || { echo "error: \$SCRATCH unset" >&2; exit 1; }

REPO="${REPO:-$HOME/CookiX}"
MODEL="${MODEL:-$SCRATCH/models/gpt-oss-20b}"
DATASET="${DATASET:-${PROJECTDIR:-$SCRATCH}/datasets/2wiki/dev.json}"
EVAL_LIMIT="${EVAL_LIMIT:-500}"
EVAL_K="${EVAL_K:-10}"
PORT="${PORT:-8000}"
RESULTS="${RESULTS:-$SCRATCH/cookix-runs/open-linker-${SLURM_JOB_ID:-manual}}"
mkdir -p "$RESULTS"

export PIP_CACHE_DIR="$SCRATCH/.cache/pip" XDG_CACHE_HOME="$SCRATCH/.cache"
export TMPDIR="${LOCALDIR:-$SCRATCH/tmp}"
mkdir -p "$TMPDIR" 2>/dev/null || export TMPDIR="$SCRATCH/tmp"
export HF_HOME="$SCRATCH/.cache/huggingface"

module load cray-python
source "$SCRATCH/venvs/cookix/bin/activate"
python -m pip install --quiet -e "$REPO" 2>&1 | tail -1
cd "$REPO"

[[ -d "$MODEL" ]]    || { echo "error: no model at $MODEL" >&2; exit 1; }
[[ -f "$DATASET" ]]  || { echo "error: no dataset at $DATASET" >&2; exit 1; }

echo "=============================================================="
echo "job ${SLURM_JOB_ID:-manual} on $(hostname)"
echo "model:   $MODEL ($(du -sh "$MODEL" | cut -f1))"
echo "dataset: $DATASET · limit ${EVAL_LIMIT} · k=$EVAL_K"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed 's/^/gpu:     /'
echo "=============================================================="

# ---- serve the model locally ------------------------------------------------ #
python "$REPO/ops/isambard/serve_open_model.py" --model "$MODEL" --port "$PORT" \
    > "$RESULTS/serve.log" 2>&1 &
SERVE_PID=$!
cleanup() { kill "$SERVE_PID" 2>/dev/null || true; }
trap cleanup EXIT

echo "waiting for the model to load (a 20B checkpoint takes a few minutes)…"
READY=0
for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then READY=1; break; fi
    kill -0 "$SERVE_PID" 2>/dev/null || { echo "server died:"; tail -20 "$RESULTS/serve.log"; exit 1; }
    sleep 5
done
(( READY )) || { echo "server never became ready:"; tail -20 "$RESULTS/serve.log"; exit 1; }
grep -aE "on cuda|CUDA NOT AVAILABLE|ready on" "$RESULTS/serve.log" | sed 's/^/  /'

export COOKIX_OPEN_BASE_URL="http://127.0.0.1:$PORT/v1"
export COOKIX_OPEN_MODEL="$(basename "$MODEL")"

# ---- the comparison --------------------------------------------------------- #
# All linkers side by side plus the oracle ceiling, dense scored in each, so the
# open-model figure is read against what we already know rather than alone.
for linker in surface open; do
    echo "--- linker: $linker ---"
    python -m cookix eval --dataset 2wiki --path "$DATASET" --k "$EVAL_K" \
        --limit "$EVAL_LIMIT" --no-oracle --linker "$linker" --dense \
        > "$RESULTS/endtoend-$linker.md" 2>&1 \
        && grep -aE "^\| (bm25|dense|cookix)|recovered the gold" "$RESULTS/endtoend-$linker.md" | head -6 \
        || { echo "  FAILED:"; tail -6 "$RESULTS/endtoend-$linker.md"; }
    echo
done

echo "--- oracle (the ceiling) ---"
python -m cookix eval --dataset 2wiki --path "$DATASET" --k "$EVAL_K" \
    --limit "$EVAL_LIMIT" --dense > "$RESULTS/oracle.md" 2>&1 \
    && grep -aE "^\| (bm25|dense|cookix)" "$RESULTS/oracle.md" | head -4

echo "--- results in $RESULTS ---"
