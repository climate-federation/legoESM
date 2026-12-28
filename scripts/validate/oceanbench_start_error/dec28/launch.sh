#!/bin/bash
# launch.sh <reviewed commit>: training in three links (exact resume), scoring of the start, 26 Dec and final parameters with the new model, one-year runs with the final parameters, both scores. Needs the file GO, written by hand once the three launch conditions of prereg.txt were read.
set -euo pipefail
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0='*'
H=/work/bb1596/b381103/diffESM/oceanbench_retrain; N=$H/dec28; W=/scratch/b/b381103/wt_obcorr_run
test -s "$N/GO"; test "$(git -C $W status --porcelain | wc -l)" -eq 0; test -z "$(env | grep '^OWB_\|^PROBE_\|^TWIN_' || true)"
S=$(git -C $W rev-parse HEAD); test "$S" = "${1:?reviewed commit}"; ROOT=$H/${S:0:10}; test ! -e "$ROOT"
cd $N
export OB_REPO=$W ENERGY_EXPECTED_SHA=$S ENERGY_RUN_ROOT=$ROOT
j() { sbatch --parsable --export=ALL "$@"; }
t1=$(j -J ob28_train1 train.sbatch); t2=$(j -J ob28_train2 --dependency=afterany:$t1 train.sbatch); t3=$(j -J ob28_train3 --dependency=afterany:$t2 train.sbatch)
b=$(j -J ob28_before --dependency=after:$t1+150 eval.sbatch before); o=$(j -J ob28_oldpar --dependency=afterok:$b eval.sbatch oldparams)
f=$(j -J ob28_final --dependency=afterok:$t3:$b eval.sbatch final); y=$(j -J ob28_ynew --dependency=afterok:$t3 year.sbatch new)
h=$(j --dependency=afterok:$f:$o heldout.sbatch); q=$(j --dependency=afterany:$y score.sbatch)
echo "$(date '+%F %H:%M') DEC28 sha $S root $ROOT train $t1 $t2 $t3 before $b oldparams $o final $f year new $y held-out score $h year score $q" | tee -a $H/jobs.txt
