#!/bin/bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=2
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --constraint=a100_80
#SBATCH --time=01:00:00
#SBATCH --chdir=/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
A=$1; : "${ENERGY_EXPECTED_SHA:?}" "${ENERGY_RUN_ROOT:?}"
r() { CUDA_VISIBLE_DEVICES=$1 bash one.sh $A $2 > run_${A}_$2.log 2>&1 || echo "FAILED $A $2"; }
r 0 2010-01-01 & r 1 2010-07-01 &
wait; grep -H '\[ens\]\|YEAR_\|RUN_ENDED' run_${A}_*.log
# stop rule: the control run blew up (TRUNCATED: a non-finite day, also on day 1) or ran away, so the training of the same model is cancelled
if test "$A" = old && grep -q 'YEAR_FAIL\|TRUNCATED' run_old_*.log; then echo "STOP RULE: cancelling $STOP_JOBS"; scancel $STOP_JOBS; fi
test "$(grep -l RUN_ENDED run_${A}_*.log | wc -l)" -eq 2
