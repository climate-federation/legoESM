#!/bin/bash
#SBATCH --account=glab
#SBATCH -p glab1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 72:00:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/open_dl_%x_%j.out
# Run from a pinned worktree root. SRC=esacci_sm|caravan|nwis_camels|snotel|uscrn (EXTRA e.g. "--source grdc_caravan", "--network SCAN"), OUT=dir, EXTRA="args".
#   sbatch --export=ALL,SRC=snotel,OUT=/burg/glab/projects/LandBench/raw/snotel scripts/cluster/landbench/open_downloads.sbatch
cd "${SLURM_SUBMIT_DIR:?}"
: "${SRC:?}" "${OUT:?}"
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python "scripts/data/landbench/download/$SRC.py" --out "$OUT" $EXTRA
