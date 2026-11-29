#!/bin/bash
# Draw the parameter sets and submit the batches of the simulation-based inference.
#   bash /work/bb1596/b384036/b384036/jax_marbl/jax_offline/submit_sbi4.sh NAME N BSIZE CONC
#   NAME   name of the experiment (default sbi1)
#   N      number of members (default 1024)
#   BSIZE  members per GPU job, from the speed test (default 32)
#   CONC   GPU jobs running at the same time (default 3)
set -euo pipefail
NAME=${1:-sbi1}; N=${2:-1024}; BSIZE=${3:-32}; CONC=${4:-3}
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
CTL=$D/output/jaxglobal_cesm2_4deg_sbi4ctl_restart.npz
[ -f "$CTL" ] || { echo "the control state $CTL is missing: run $D/run_sbi4_spinup_gpu.sh first"; exit 1; }
if [ ! -f "$D/output/sbi/$NAME/design.npz" ]; then
    $PY $D/sbi4.py design --name $NAME --n $N
else
    echo "using the existing design $D/output/sbi/$NAME/design.npz"
fi
NB=$(( (N + BSIZE - 1) / BSIZE ))
export NAME BSIZE
J=$(sbatch --parsable --array=0-$((NB - 1))%$CONC $D/run_sbi4_block_gpu.sh)
echo "submitted $NB batches of $BSIZE members as job $J ($CONC at a time)"
echo "progress:  ls $D/output/sbi/$NAME/block_????.npz | wc -l     (of $NB)"
echo "when done: $PY $D/sbi4.py collect --name $NAME"
