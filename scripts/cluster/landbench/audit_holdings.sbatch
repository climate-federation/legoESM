#!/bin/bash
#SBATCH --account=glab
#SBATCH -p short
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 04:00:00
#SBATCH -o /burg/glab/users/pg2328/landbench_inv/audit_%j.out
# Run from the repo (worktree) root: sbatch scripts/cluster/landbench/audit_holdings.sbatch
cd "${SLURM_SUBMIT_DIR:?}"
/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python scripts/data/landbench/audit_holdings.py docs/landbench/holdings_manifest.json
