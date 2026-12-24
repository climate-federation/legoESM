#!/bin/bash
#SBATCH --account=glab --partition=short --time=12:00:00 --cpus-per-task=8 --mem=16G
#SBATCH -J tmx_cmp
# One run of the ICON TMX aquaplanet comparison, or its next link (settings: run_arm.py).
#   sbatch -o <log> run_arm.sh <job worktree> <commit> <arm> <member> <output root> <days of this link> <last day>
# The run lives in <output root>/<arm>_m<member>. If it already has checkpoints, this job continues from the newest
# one; a run whose newest checkpoint is <last day> ends at once. All links of one run must have the same length
# (the driver refuses a directory written with another configuration).
set -uo pipefail
W=$1; S=$2; ARM=$3; M=$4; ROOT=$5; DAYS=$6; LAST=$7
cd "$W" || exit 2
case "$(git rev-parse HEAD)" in "$S"*) ;; *) echo "PREFLIGHT FAIL: HEAD $(git rev-parse --short=10 HEAD) is not $S"; exit 3;; esac
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "PREFLIGHT FAIL: tree not clean"; exit 3; }
export PATH=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin:$PATH
export PYTHONPATH=$W/src:$W$(printf ':%s' $W/packages/*) JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
OUT=$ROOT/${ARM}_m$M; mkdir -p "$OUT"
CK=$(ls "$OUT"/checkpoint_day_[0-9][0-9][0-9][0-9].npz 2>/dev/null | tail -1)
DONE=0; RESTART=()
if [ -n "$CK" ]; then DONE=$((10#$(basename "$CK" .npz | tail -c 5))); RESTART=(--restart-from "$CK"); fi
echo "node $(hostname) job $SLURM_JOB_ID cpus $SLURM_CPUS_PER_TASK sha $(git rev-parse HEAD) run $OUT day $DONE of $LAST"
if [ "$DONE" -ge "$LAST" ]; then echo "already at day $DONE"; echo "EXIT=0"; exit 0; fi
if [ $((DONE + DAYS)) -gt "$LAST" ]; then echo "a link of $DAYS days passes day $LAST"; echo "EXIT=4"; exit 4; fi
python .physics-validator/icon_oracle/aes_tmx/aquaplanet/run_arm.py "$ARM" "$M" "$OUT" "$DAYS" "${RESTART[@]}"; E=$?
echo "EXIT=$E"; exit $E
