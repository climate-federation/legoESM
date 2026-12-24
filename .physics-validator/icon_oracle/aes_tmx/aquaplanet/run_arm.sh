#!/bin/bash
#SBATCH --account=glab --partition=short --time=12:00:00 --cpus-per-task=8 --mem=12G
#SBATCH -J tmx_cmp
# One run of the ICON TMX aquaplanet comparison (settings: run_arm.py).
#   sbatch -o <log> run_arm.sh <job worktree> <commit> <arm> <member> <output root> <days per link> <last day>
# The run lives in <output root>/<arm>_m<member> and is made of links of equal length, because the driver counts
# --days per process and refuses a directory written with another configuration. A job runs link after link. Submit
# the same line again after a time-out or a node failure: it goes on from the newest checkpoint that ends a link.
set -uo pipefail
W=$1; S=$2; ARM=$3; M=$4; ROOT=$5; DAYS=$6; LAST=$7
cd "$W" || exit 2
case "$(git rev-parse HEAD)" in "$S"*) ;; *) echo "PREFLIGHT FAIL: HEAD $(git rev-parse --short=10 HEAD) is not $S"; exit 3;; esac
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "PREFLIGHT FAIL: tree not clean"; exit 3; }
[ $((LAST % DAYS)) -eq 0 ] || { echo "PREFLIGHT FAIL: $LAST days are not a whole number of $DAYS-day links"; exit 3; }
export PATH=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin:$PATH
export PYTHONPATH=$W/src:$W$(printf ':%s' $W/packages/*) JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
OUT=$ROOT/${ARM}_m$M; mkdir -p "$OUT"
DONE=$LAST; CK=
# a job killed while writing leaves a file that cannot be read back
whole() { python -c 'import sys, zipfile; sys.exit(zipfile.ZipFile(sys.argv[1]).testzip() is not None)' "$1" 2> /dev/null; }
TS=$OUT/timeseries.npz                                   # the driver writes it after the last checkpoint of a link
while [ "$DONE" -gt 0 ]; do                              # newest whole checkpoint that ends a link
  CK=$(printf '%s/checkpoint_day_%04d.npz' "$OUT" "$DONE")
  whole "$CK" && { [ "$DONE" -lt "$LAST" ] || { [ ! "$TS" -ot "$CK" ] && whole "$TS"; }; } && break
  DONE=$((DONE - DAYS)); CK=
done
echo "node $(hostname) job $SLURM_JOB_ID cpus $SLURM_CPUS_PER_TASK sha $(git rev-parse HEAD) run $OUT"
while [ "$DONE" -lt "$LAST" ]; do
  echo "== link from day $DONE, $DAYS days, last day $LAST, $(date)"
  python .physics-validator/icon_oracle/aes_tmx/aquaplanet/run_arm.py "$ARM" "$M" "$OUT" "$DAYS" ${CK:+--restart-from "$CK"}; E=$?
  [ "$E" -eq 0 ] || { echo "EXIT=$E"; exit "$E"; }
  DONE=$((DONE + DAYS)); CK=$(printf '%s/checkpoint_day_%04d.npz' "$OUT" "$DONE")
  whole "$CK" || { echo "no whole checkpoint of day $DONE"; echo "EXIT=5"; exit 5; }
done
echo "run at day $DONE"; echo "EXIT=0"
