#!/bin/bash
# GCB2026 quick-look baseline (user 2026-12-04): stage CLM-format CRU-JRA v2.5 2001-2023,
# surfdata, 2 deg soil IC (Zenodo) and the published land carbon IC (org GitHub release).
# Usage (repo root): sbatch scripts/cluster/gcb2026/fetch_lmip_baseline_inputs.sbatch
#SBATCH --job-name=fetch_lmip_base
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=12:00:00
#SBATCH --output=/work/bb1596/b381103/diffESM/data/gcb2026/logs/%x_%j.out
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:?}; cd "$REPO"
YARGS=(); for y in $(seq 2001 2023); do YARGS+=(--year "$y"); done
./scripts/data/download_lmip_data.sh "${YARGS[@]}"
mkdir -p data/land_carbon_ic
gh release download land-carbon-ic-v1 -R climate-federation/legoESM \
    -p 'global_carbon_ic.npz' -p 'SHA256SUMS' -D data/land_carbon_ic --skip-existing
( cd data/land_carbon_ic && sha256sum -c --ignore-missing SHA256SUMS )
du -shL data/crujra data/land_carbon_ic data/lmip_soil_ic data/*.nc
echo COMPLETED
