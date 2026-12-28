#!/bin/bash
#SBATCH --account=glab
#SBATCH -p glab1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 72:00:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/era5_recompress_%x_%A_%a.out
# Run from a pinned worktree root. CMD=init|copy|verify|swap, SRC=store. copy as array: task N = variable N of attrs["variables"].
#   sbatch --export=ALL,CMD=init,SRC=$S scripts/cluster/landbench/era5_recompress.sbatch
#   sbatch --array=0-7 --dependency=afterok:<init> --export=ALL,CMD=copy,SRC=$S ...
cd "${SLURM_SUBMIT_DIR:?}"
: "${CMD:?}" "${SRC:?}"
export PYTHONPATH="$(ls -d packages/*/ src | tr "\n" ":")scripts/data/landbench/download"
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
if [ "$CMD" = copy ]; then
  VAR=$($PY -c "import zarr,sys; print(zarr.open_group(sys.argv[1], mode='r').attrs['variables'][int(sys.argv[2])])" "$SRC" "${SLURM_ARRAY_TASK_ID:?}")
  $PY scripts/data/landbench/download/era5_recompress.py copy --src "$SRC" --var "$VAR"
else
  $PY scripts/data/landbench/download/era5_recompress.py "$CMD" --src "$SRC"
fi
