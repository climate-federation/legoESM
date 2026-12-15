#!/bin/bash
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --job-name=fv3_usecond_oracle
#SBATCH --nodes=1
#SBATCH --ntasks=6
#SBATCH --time=03:00:00
#SBATCH --output=use_cond_oracle_%j.log
# DKRZ Levante wrapper of run_use_cond_oracle.sh (the -DUSE_COND FV3 oracle:
# build + 2x3 decks + parity score; runbook docs/atmosphere/fv3_duo_use_cond.md
# "Cluster oracle run").  CPU only, 6 MPI ranks, ~1-2 h (build dominates).
#
# Submit from the legoESM checkout at the PR head:
#   sbatch --export=ALL,ORACLE_SITE_ENV=$HOME/fv3_usecond_oracle.env,ORACLE_REPO_SHA=$(git rev-parse HEAD) \
#          scripts/cluster/fv3_native/use_cond_oracle.levante.sbatch
# ORACLE_SITE_ENV must export FV3_SRC FV3_DRV FMS_LIB FMS_INC FMS_SRC_INC
# FV3_ORACLE_ROOT PY OUT_DIR (see run_use_cond_oracle.sh; NETCDF_* and the
# compiler/launcher are set below from the loaded modules).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}" || exit 2
REPO=$(git rev-parse --show-toplevel) || exit 2
ENVF=${ORACLE_SITE_ENV:-$HOME/fv3_usecond_oracle.env}
[ -f "$ENVF" ] || { echo "site env $ENVF missing"; exit 2; }
# gfortran + OpenMPI + netCDF built with them (the build flags are
# gfortran's).  VERIFY the exact module versions with `module avail gcc
# openmpi netcdf` -- Levante's spack names carry the compiler suffix.
module purge || exit 2
module load gcc openmpi netcdf-c netcdf-fortran || { echo "module load failed"; exit 2; }
source "$ENVF" || { echo "site env $ENVF failed"; exit 2; }
export REPO ORACLE_SITE=levante
export FC=${FC:-mpif90}
export MPIRUN=${MPIRUN:-srun -n 6}
export NETCDF_C=${NETCDF_C:-$(nc-config --prefix)}
export NETCDF_FORTRAN=${NETCDF_FORTRAN:-$(nf-config --prefix)}
[ -d "$NETCDF_C/lib" ] && [ -d "$NETCDF_FORTRAN/include" ] || { echo "netCDF prefixes not found"; exit 2; }
exec bash "$REPO/scripts/cluster/fv3_native/run_use_cond_oracle.sh"
