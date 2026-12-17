#!/bin/bash
# Submit the scale ladder with the correct Slurm account.
#
# The account is the easiest thing to get wrong here: the Isambard docs show
# "<proj>.aip2.isambard", but the live Slurm account is "brics.<proj>". Rather
# than hardcode either, derive it.
#
#   ./ops/isambard/submit.sh                      # full ladder, 10**3 … 10**6
#   SIZES=1000,10000 ./ops/isambard/submit.sh     # quick shakedown first
#
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

ACCOUNT="${ACCOUNT:-$(sacctmgr -nP show user "$USER" withassoc format=account | head -1)}"
if [[ -z "$ACCOUNT" ]]; then
    echo "error: could not derive a Slurm account. Check with:" >&2
    echo "  sacctmgr -nP show user \$USER withassoc format=account" >&2
    echo "then re-run as: ACCOUNT=brics.<proj> $0" >&2
    exit 1
fi

SUBMIT_DIR="${SUBMIT_DIR:-$SCRATCH/cookix-runs}"
mkdir -p "$SUBMIT_DIR"

echo "account:    $ACCOUNT"
echo "repo:       $REPO"
echo "ladder:     ${SIZES:-1000,10000,50000,200000,1000000}"
echo "submit dir: $SUBMIT_DIR"

cd "$SUBMIT_DIR"
# Slurm's --export list is itself comma-separated, so a comma-containing value
# is silently split: --export=ALL,SIZES=1000,10000,50000 sets SIZES=1000 and
# treats the rest as separate export items. That truncated the ladder to a
# single rung. Export into this shell instead and let --export=ALL carry it.
export REPO
export SIZES="${SIZES:-}"
sbatch --account="$ACCOUNT" --export=ALL "$HERE/scale.sbatch"
