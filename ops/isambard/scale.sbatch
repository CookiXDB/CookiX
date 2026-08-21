#!/bin/bash
#SBATCH --job-name=cookix-scale
#SBATCH --partition=workq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=cookix-scale-%j.out
#SBATCH --error=cookix-scale-%j.out
#
# CookiX scale ladder on Isambard-AI (GH200 nodes, aarch64).
#
# What this measures: how ingest cost, query latency and memory grow as the
# in-memory backend goes from 10**3 to 10**6 objects. The point is to retire the
# "Handles 10**5 objects" line in docs/paper/CLAIMS.md, which currently reads
# "5*10**4 measured".
#
# Why this machine: not the GPUs — the workload is single-threaded pure Python
# and touches no CUDA. It is the RAM. A quarter node is ~115 GiB, which is the
# headroom 10**6 objects needs and a laptop does not have. The allocated GH200
# sits idle; --gpus=1 is simply the smallest schedulable unit here (MIG is off).
#
# Submit from a scratch directory (the Slurm log lands in the submit dir, and
# Slurm does not expand $SCRATCH inside #SBATCH lines):
#
#   cd $SCRATCH/cookix-runs && sbatch ~/CookiX/ops/isambard/scale.sbatch
#
# Override the ladder without editing this file:
#   SIZES=1000,10000,50000 sbatch ops/isambard/scale.sbatch
#
# The job also regenerates the sheaf-probe result, which every previously
# reported --sheaf-probe number predates: those numbers were computed while the
# per-token projection came from hash() on a str, so they depended on the
# process that produced them. That needs the 2WikiMultiHopQA dev split, which is
# not vendored (~56 MB). Put it somewhere durable and point DATASET at it:
#
#   DATASET=$PROJECTDIR/datasets/2wiki/dev.json sbatch ops/isambard/scale.sbatch
#
# Without it the probe stage is skipped and the scale ladder still runs.

set -euo pipefail

# `module` is a login-shell function and is undefined in a batch script.
source /opt/cray/pe/lmod/lmod/init/bash

# Fail fast and legibly: `set -u` would otherwise abort with a bare "unbound
# variable" before any work starts. $SCRATCH is set on Isambard login/compute
# nodes; if this job is run somewhere else, say so plainly.
if [[ -z "${SCRATCH:-}" ]]; then
    echo "error: \$SCRATCH is not set — this script expects an Isambard-style" >&2
    echo "  environment. Set SCRATCH=/path/to/scratch and re-run." >&2
    exit 1
fi

REPO="${REPO:-$HOME/CookiX}"
SIZES="${SIZES:-1000,10000,50000,200000,1000000}"
VENV="${VENV:-$SCRATCH/venvs/cookix}"
RESULTS="${RESULTS:-$SCRATCH/cookix-runs/scale-${SLURM_JOB_ID:-manual}}"
# The 2Wiki dev split for the sheaf probe. Not vendored; see the header.
DATASET="${DATASET:-${PROJECTDIR:-$SCRATCH}/datasets/2wiki/dev.json}"
PROBE_DIM="${PROBE_DIM:-32}"   # the dim docs/paper/README.md cites

# Keep every cache off $HOME. Home is 100 GiB with a ~10M inode cap, and a full
# home breaks SSH login outright — pip's cache alone can exhaust the inodes.
export PIP_CACHE_DIR="$SCRATCH/.cache/pip"
export XDG_CACHE_HOME="$SCRATCH/.cache"
export TMPDIR="${LOCALDIR:-$SCRATCH/tmp}"
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR" "$RESULTS"

# The benchmark is single-threaded; stop numpy opening 288 BLAS threads on a
# 288-core node and adding scheduler noise to wall-clock timings.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

module load cray-python

# Idempotent venv on scratch (not $HOME — a venv is thousands of small files).
if [[ ! -x "$VENV/bin/python" ]]; then
    echo "creating venv at $VENV"
    python3 -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"

# Core + dev only. The topology extra (ripser) needs a C++/Cython source build
# on aarch64 and the scale benchmark does not use it — mode is "graph" throughout.
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -e "$REPO[dev]"

echo "=============================================================="
echo "job ${SLURM_JOB_ID:-manual} on $(hostname) · $(uname -m)"
echo "cores allocated: ${SLURM_CPUS_PER_TASK:-?} · results: $RESULTS"
python -c "import cookix; print('cookix', cookix.__version__)"
echo "=============================================================="

# Confirm the suite is green on aarch64 before trusting any timing from it.
# Linux-ARM is not in the CI matrix (which covers x86 Linux, Windows, macOS-ARM),
# so this doubles as the platform-validation run.
echo "--- pytest (aarch64 platform validation) ---"
# Strict gate: any failure withholds the benchmark. Linux-ARM is not in the CI
# matrix (x86 Linux, Windows, macOS-ARM), so this is also the platform
# validation run — no timing is worth publishing off a red build.
cd "$REPO" && python -m pytest -q || {
    echo "FAIL: suite is red on aarch64 — benchmark numbers withheld"
    exit 1
}
# Which BLAS numpy linked, for the record: it sets how reproducible the
# sheaf residuals are (test_ablation_is_deterministic allows rel=1e-9 because
# LAPACK reduction order is not stable across BLAS implementations).
python -c "import numpy; numpy.show_config()" 2>/dev/null | grep -iA2 "blas" | head -6 || true

echo "--- scale ladder ---"
python "$REPO/ops/isambard/scale_run.py" \
    --sizes "$SIZES" \
    --avg-degree 4 \
    --seed 0 \
    --n-queries 200 \
    --max-hops 4 \
    --out-dir "$RESULTS"

echo "--- sheaf probe (regenerating the number the hash() bug invalidated) ---"
if [[ ! -f "$DATASET" ]]; then
    echo "SKIPPED: no dataset at $DATASET"
    echo "  The probe needs the 2WikiMultiHopQA dev split (~56 MB, not vendored)."
    echo "  Re-run with: DATASET=/path/to/dev.json sbatch $0"
    echo "  The fixture in tests/ cannot stand in — at 4 training edges it reports"
    echo "  degenerate=True / UNRELIABLE, which is not a result."
else
    echo "dataset: $DATASET ($(du -h "$DATASET" | cut -f1))"

    # Run it twice under deliberately different hash seeds. Identical output is
    # the evidence that the BLAKE2b token seed actually fixed cross-process
    # reproducibility — on real data and on this platform's BLAS, neither of
    # which the unit tests cover. Before the fix these two would disagree.
    for hs in 0 424242; do
        PYTHONHASHSEED="$hs" python -m cookix eval --sheaf-probe \
            --path "$DATASET" --dim "$PROBE_DIM" --seed 0 \
            > "$RESULTS/sheaf-probe.hashseed-$hs.md"
    done

    if diff -q "$RESULTS/sheaf-probe.hashseed-0.md" \
               "$RESULTS/sheaf-probe.hashseed-424242.md" >/dev/null; then
        echo "REPRODUCIBLE: identical under PYTHONHASHSEED 0 and 424242"
        cp "$RESULTS/sheaf-probe.hashseed-0.md" "$RESULTS/sheaf-probe.md"
    else
        echo "WARNING: output still depends on PYTHONHASHSEED — a source of"
        echo "  nondeterminism remains beyond the token seed. Both files kept;"
        echo "  treat the numbers as provisional until this is understood."
        diff "$RESULTS/sheaf-probe.hashseed-0.md" \
             "$RESULTS/sheaf-probe.hashseed-424242.md" | head -40 || true
    fi

    # A second seed: the verdict is the claim, so it should not hinge on one RNG
    # draw. This is a different question from the reproducibility check above.
    python -m cookix eval --sheaf-probe --path "$DATASET" \
        --dim "$PROBE_DIM" --seed 1 > "$RESULTS/sheaf-probe.seed-1.md"
    echo "second seed written to sheaf-probe.seed-1.md (compare verdicts by hand)"
fi

echo "--- results ---"
cat "$RESULTS/scale.md"
if [[ -f "$RESULTS/sheaf-probe.md" ]]; then
    echo
    cat "$RESULTS/sheaf-probe.md"
fi
