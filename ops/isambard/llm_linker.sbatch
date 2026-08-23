#!/bin/bash
#SBATCH --job-name=cookix-llm-linker
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=cookix-llm-linker-%j.out
#
# Phase 18's decisive measurement: does an LLM-assisted entity linker clear the
# ~70% link accuracy that flips the end-to-end result from a loss to a win?
#
# Current position, measured: with the surface linker at 57.2% link accuracy,
# CookiX scores 0.366 end-to-end against BM25's 0.413 and dense's 0.400 — a loss.
# Oracle-linked it scores 0.578. The entire gap is entity linking, so this run
# decides whether the product's central claim holds outside the oracle setting.
#
# Requires ANTHROPIC_API_KEY in the environment. It is read by the anthropic SDK
# directly and never written to a file or a log by this script.
#
#   ANTHROPIC_API_KEY=... EVAL_LIMIT=500 sbatch ops/isambard/llm_linker.sbatch
#
# Cost: one API call per evaluable example, each with a 20-entity shortlist and
# max_tokens=64. Start with EVAL_LIMIT=500 to size it before running the full
# 2,000-example dev split; the headline number should come from the full run.
set -uo pipefail
source /opt/cray/pe/lmod/lmod/init/bash 2>/dev/null || true

[[ -n "${SCRATCH:-}" ]] || { echo "error: \$SCRATCH unset" >&2; exit 1; }
if [[ -z "${ANTHROPIC_API_KEY:-}" ]]; then
    echo "error: ANTHROPIC_API_KEY is not set — nothing to run." >&2
    echo "  Export it in the submitting shell; --export=ALL carries it here." >&2
    exit 1
fi

REPO="${REPO:-$HOME/CookiX}"
DATASET="${DATASET:-${PROJECTDIR:-$SCRATCH}/datasets/2wiki/dev.json}"
EVAL_LIMIT="${EVAL_LIMIT:-}"
EVAL_K="${EVAL_K:-10}"
RESULTS="${RESULTS:-$SCRATCH/cookix-runs/llm-linker-${SLURM_JOB_ID:-manual}}"
mkdir -p "$RESULTS"

export PIP_CACHE_DIR="$SCRATCH/.cache/pip" XDG_CACHE_HOME="$SCRATCH/.cache"
export TMPDIR="${LOCALDIR:-$SCRATCH/tmp}"
mkdir -p "$TMPDIR" 2>/dev/null || export TMPDIR="$SCRATCH/tmp"

module load cray-python
source "$SCRATCH/venvs/cookix/bin/activate"
python -m pip install --quiet -e "$REPO[dev,llm]" 2>&1 | tail -2
cd "$REPO"

[[ -f "$DATASET" ]] || { echo "error: no dataset at $DATASET" >&2; exit 1; }
echo "=============================================================="
echo "job ${SLURM_JOB_ID:-manual} on $(hostname) · dataset $(du -h "$DATASET" | cut -f1)"
echo "limit: ${EVAL_LIMIT:-full split} · k=$EVAL_K"
echo "=============================================================="

# The three linkers side by side, so the LLM number is read against the two we
# already have rather than in isolation.
for linker in surface bm25 llm; do
    echo "--- linker: $linker ---"
    python -m cookix eval --dataset 2wiki --path "$DATASET" --k "$EVAL_K" \
        ${EVAL_LIMIT:+--limit "$EVAL_LIMIT"} \
        --no-oracle --linker "$linker" --dense \
        > "$RESULTS/endtoend-$linker.md" 2>&1 \
        && { grep -aE "^\| (bm25|dense|cookix)|recovered the gold" "$RESULTS/endtoend-$linker.md" | head -6; } \
        || { echo "  FAILED — tail:"; tail -5 "$RESULTS/endtoend-$linker.md"; }
    echo
done

# Oracle run for the ceiling, so the gap is visible in one place.
echo "--- oracle (the ceiling) ---"
python -m cookix eval --dataset 2wiki --path "$DATASET" --k "$EVAL_K" \
    ${EVAL_LIMIT:+--limit "$EVAL_LIMIT"} --dense \
    > "$RESULTS/oracle.md" 2>&1 \
    && grep -aE "^\| (bm25|dense|cookix)" "$RESULTS/oracle.md" | head -4

echo "--- results in $RESULTS ---"
