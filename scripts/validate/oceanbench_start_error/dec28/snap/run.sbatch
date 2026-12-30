#!/bin/bash
#SBATCH --job-name=ob28_snap
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --chdir=/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/snap
#SBATCH --output=/work/bb1596/b381103/diffESM/oceanbench_retrain/logs/%x_%j.out
# one arm, both dates, one socket each
taskset -c 0-63 bash one.sh $1 2019-07-06 > $1_2019-07-06.log 2>&1 &
taskset -c 64-127 bash one.sh $1 2020-12-29 > $1_2020-12-29.log 2>&1 &
wait; tail -n 3 $1_*.log
test "$(grep -l RUN_ENDED $1_*.log | wc -l)" -eq 2
