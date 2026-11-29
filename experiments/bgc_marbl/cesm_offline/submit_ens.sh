#!/bin/bash
# Submit the calibration ensemble: design, control member, the other members, then the fit.
#   bash /work/bb1596/b384036/b384036/jax_marbl/jax_offline/submit_ens.sh ens1 40 4 2003
# arguments: name (ens1), number of members besides the control (40), members running at once (4),
#            first scored year (2003; the last is 2014)
set -euo pipefail
NAME=${1:-ens1}; N=${2:-40}; CONC=${3:-4}; export Y0=${4:-2003}
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
SRC=$D/output/jaxglobal_cesm2_1deg_full4_restart.npz
YEAR=$($PY -c "import numpy as np; print(int(np.load('$SRC')['year']))")
[ "$YEAR" = "2014" ] || { echo "the reference run full4 has not finished (restart is at year $YEAR, need 2014)"; exit 1; }
[ -f $D/output/ens/$NAME/design.json ] || $PY $D/ensemble.py design --name $NAME --n $N
J0=$(sbatch --parsable --array=0 --export=ALL,NAME=$NAME,Y0=$Y0 $D/run_ens_gpu.sh)
J1=$(sbatch --parsable --array=1-$N%$CONC --dependency=afterok:$J0 --export=ALL,NAME=$NAME,Y0=$Y0 $D/run_ens_gpu.sh)
J2=$(sbatch --parsable --dependency=afterany:$J1 --export=ALL,NAME=$NAME,Y0=$Y0 $D/run_ens_fit_gpu.sh)
echo "scored years $Y0-2014; control member: $J0   members 1-$N: $J1 ($CONC at a time)   fit: $J2"
