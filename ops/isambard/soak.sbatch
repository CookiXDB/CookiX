#!/bin/bash
#SBATCH --job-name=cookix-soak
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=02:30:00
#SBATCH --output=cookix-soak-%j.out
#
# Phase 13 exit gate: "sustained X req/s for Y hours, flat memory, zero data loss
# across induced crashes, reproducible from the shipped harness."
#
# Three stages, in that order:
#   1. a long soak under concurrent clients, watching memory for a leak
#   2. a 10^6-object run, the memory-heavy case
#   3. induced-crash fault injection against the durable backend
#
# The soak duration is deliberately a variable: state the number you actually
# ran rather than claiming "hours" from a ten-minute test.
#
#   SOAK_SECONDS=7200 sbatch --account=brics.<proj> ops/isambard/soak.sbatch
#
set -uo pipefail
source /opt/cray/pe/lmod/lmod/init/bash 2>/dev/null || true

[[ -n "${SCRATCH:-}" ]] || { echo "error: \$SCRATCH unset" >&2; exit 1; }
REPO="${REPO:-$HOME/CookiX}"
SOAK_SECONDS="${SOAK_SECONDS:-7200}"
SOAK_WORKERS="${SOAK_WORKERS:-16}"
SOAK_OBJECTS="${SOAK_OBJECTS:-100000}"
BIG_OBJECTS="${BIG_OBJECTS:-1000000}"
RESULTS="${RESULTS:-$SCRATCH/cookix-runs/soak-${SLURM_JOB_ID:-manual}}"
mkdir -p "$RESULTS"

export PIP_CACHE_DIR="$SCRATCH/.cache/pip" XDG_CACHE_HOME="$SCRATCH/.cache"
export TMPDIR="${LOCALDIR:-$SCRATCH/tmp}"
mkdir -p "$TMPDIR" 2>/dev/null || export TMPDIR="$SCRATCH/tmp"
export OMP_NUM_THREADS=1

module load cray-python
source "$SCRATCH/venvs/cookix/bin/activate"
python -m pip install --quiet -e "$REPO[dev,server]" 2>&1 | tail -2
cd "$REPO"

echo "=============================================================="
echo "soak ${SLURM_JOB_ID:-manual} on $(hostname) · $(uname -m)"
echo "stage 1: ${SOAK_SECONDS}s · $SOAK_WORKERS clients · $SOAK_OBJECTS objects"
echo "=============================================================="

# ---- stage 1: the long soak ------------------------------------------------- #
echo "--- stage 1: sustained load (leak watch) ---"
python -m cookix loadtest --objects "$SOAK_OBJECTS" --workers "$SOAK_WORKERS" \
    --duration "$SOAK_SECONDS" --port 18931 > "$RESULTS/soak-long.md" 2>&1 \
    && tail -20 "$RESULTS/soak-long.md" \
    || { echo "  STAGE 1 FAILED"; tail -20 "$RESULTS/soak-long.md"; }

# ---- stage 2: the memory-heavy case ---------------------------------------- #
echo "--- stage 2: ${BIG_OBJECTS} objects under load ---"
python -m cookix loadtest --objects "$BIG_OBJECTS" --workers 8 \
    --duration 300 --port 18932 > "$RESULTS/soak-1m.md" 2>&1 \
    && tail -20 "$RESULTS/soak-1m.md" \
    || { echo "  STAGE 2 FAILED"; tail -20 "$RESULTS/soak-1m.md"; }

# ---- stage 3: induced crashes, zero data loss ------------------------------ #
echo "--- stage 3: induced-crash fault injection ---"
python "$REPO/ops/isambard/crash_inject.py" \
    --path "$TMPDIR/crashtest" --rounds 20 --writes 500 \
    2>&1 | tee "$RESULTS/crash-injection.txt" | tail -15

echo "--- results in $RESULTS ---"
ls -1 "$RESULTS"
