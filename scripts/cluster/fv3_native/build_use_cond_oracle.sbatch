#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --job-name=usecondorc
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=6
#SBATCH --mem=24G
#SBATCH --exclude=g055,g083,g210,g161,g203,g013,g132,g086
#SBATCH --output=/burg-archive/glab/users/pg2328/fv3_duo_gaps/use_cond_oracle_%j.log
# DRAFT -- NOT YET SUBMITTED (needs user approval; never run by the author).
# Ginsburg, decks only.  The site-agnostic build + decks + SCORE job (Derecho,
# Levante wrappers) is run_use_cond_oracle.sh.
#
# THE -DUSE_COND ORACLE for the duo port's condensate-loading lane
# (docs/atmosphere/fv3_duo_use_cond.md).  Two pieces:
#
#  1. a binary from the SAME pinned tree and GFS-constants stack as
#     build_hydro_gfsconst (dyncore_stage_oracle.sbatch's FMS/netcdf),
#     compiled with DEFS += -DUSE_COND -DMOIST_CAPPA.  Both defines,
#     because in this tree NH q_con is formed ONLY under MOIST_CAPPA
#     (fv_dynamics.F90:303-305) -- USE_COND alone leaves NH q_con stale;
#  2. warm-started 1-step decks, hydrostatic and NH, from the existing
#     zero-step restarts, with adiabatic=.F. (zvir != 0), nwat=4
#     (moist_cv/moist_cp case(4): q_con = liq_wat + rainwat), a
#     field_table carrying rainwat, and a NONZERO liq_wat written by
#     write_tracer_oracle_ic.py (so q_con is not a zero being perturbed).
#
# The parity harness (full_step_oracle_parity.py) then scores the port's
# FV3DuoConfig(moist=True, use_cond=True, cond_nwat=3) against these decks
# (port cond_nwat=3 IS Fortran nwat case(4): FV3_WATER_SPECIES prefix).
#
# OPEN BEFORE SUBMISSION (each must be checked against the cluster tree):
#   * the field_table edit below assumes the source deck lists sphum and
#     liq_wat; rainwat is appended as a prognostic tracer.
#   * the NH deck reuses the HYDRO zero-step tracer IC (same grid, same
#     sphum IC, so the same face map) -- confirm against the NH restart.
#   * nwat/adiabatic are asserted from the run's OWN logfile (as in
#     build_nh_moist_oracle.sbatch); a deck that resolves otherwise is
#     refused, never published.
set -uo pipefail
export TMPDIR=/burg-archive/glab/users/pg2328/fv3_duo_gaps/tmp_${SLURM_JOB_ID:-manual}
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
MPI=/burg/opt/openmpi-4.1.1_ucx_cuda_11.0.3_support
export PATH=$MPI/bin:$PATH
export LD_LIBRARY_PATH=$MPI/lib:/burg/opt/netcdf-fortran-4.6.2/lib:/burg/opt/netcdf-c-4.9.3/lib:${LD_LIBRARY_PATH:-}
NCF=/burg/opt/netcdf-fortran-4.6.2
PIN=/burg-archive/glab/users/pg2328/fv3_oracle_pinned
SRC=$PIN/atmos_cubed_sphere-symmetryclean
DRV=/burg-archive/glab/users/pg2328/fv3_recon/duo_model/atmos_drivers
FMSB=/burg-archive/glab/users/pg2328/fv3_recon/fms_sentinel_work/build_gfs
FMSSRC=/burg-archive/glab/users/pg2328/fv3_recon/fms_sentinel_work/fms-src
FMSLIB=$(find $FMSB -name "libfms_r8.a" | head -1)
FMSINC=$FMSB/include_r8
REPO=${REPO:-/burg-archive/glab/users/pg2328/legoESM_fv3cond}
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
export PYTHONPATH=$REPO/packages/core:$REPO/packages/atmosphere:$REPO/src
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
[ -f "$SRC/model/fv_dynamics.F90" ] || { echo "PINNED TREE MISSING"; exit 1; }

# ---------------- 1. build ------------------------------------------
B=$PIN/build_usecond_gfsconst
rm -rf $B && mkdir -p $B && cd $B
FF="-O2 -fdefault-real-8 -fdefault-double-8 -fcray-pointer -ffree-line-length-none -fno-range-check -fdec -cpp"
DEFS="-DSPMD -Duse_libMPI -Duse_netCDF -DINTERNAL_FILE_NML -DUSE_COND -DMOIST_CAPPA"
INC="-I$FMSINC -I$NCF/include -I$SRC/tools -I$FMSSRC/include"
echo "DEFS=$DEFS"
FILES=$(ls $SRC/tools/global_grid/*.F90 $SRC/tools/*.F90 $SRC/model/*.F90 \
          $SRC/driver/solo/*.F90 $DRV/solo/atmos_model.F90)
prev=999
for pass in $(seq 1 12); do
  remaining=""; n_ok=0
  for f in $FILES; do
    o=$(basename ${f%.F90}).o
    [ -f $o ] && { n_ok=$((n_ok+1)); continue; }
    if mpif90 $FF $DEFS $INC -I$B -c $f -o $o 2> ${o%.o}.err; then n_ok=$((n_ok+1))
    else remaining="$remaining $f"; fi
  done
  cur=$(echo $remaining | wc -w); echo "pass $pass: ok=$n_ok remaining=$cur"
  [ -z "$remaining" ] && break
  [ "$cur" = "$prev" ] && { echo "FIXPOINT STALL"; for f in $remaining; do head -12 $(basename ${f%.F90}).err; done; exit 1; }
  prev=$cur
done
mpif90 $FF -o fv3_solo_usecond.exe *.o $FMSLIB -L$NCF/lib -lnetcdff \
  -L/burg/opt/netcdf-c-4.9.3/lib -lnetcdf || { echo "LINK_FAILED"; exit 1; }
EXE=$B/fv3_solo_usecond.exe
EXE_SHA=$(sha256sum $EXE | cut -d' ' -f1)
echo "BUILD_DONE exe_sha256=$EXE_SHA"

# ---------------- 2. decks ------------------------------------------
TRIC=/burg-archive/glab/users/pg2328/fv3_duo_gaps/use_cond_ic_${SLURM_JOB_ID:-manual}
"$PY" $REPO/scripts/validate/fv3_native/write_tracer_oracle_ic.py \
    --zerostep-run $PIN/run_hydro_zerostep_consv_gfs --out-dir "$TRIC" \
    || { echo "IC WRITER FAILED"; exit 7; }
# The response twin's tracers: the SAME files with liq_wat zeroed, so the
# twin differs from the scored deck in condensate alone.  rainwat is not
# touched: the harness requires it zero in the IC (inert, dnats=1) and
# re-checks liq_wat/rainwat zero and sphum identical from the twin's INPUT.
TRIC0=${TRIC}_noliq
mkdir -p "$TRIC0" && cp "$TRIC"/fv_tracer.res.tile*.nc "$TRIC0/" || exit 7
"$PY" - "$TRIC0" <<'PY' || { echo "TWIN TRACER ZEROING FAILED"; exit 7; }
import glob, sys
import netCDF4
fs = sorted(glob.glob(sys.argv[1] + "/fv_tracer.res.tile*.nc"))
assert len(fs) == 6, fs
for f in fs:
    with netCDF4.Dataset(f, "r+") as d:
        d["liq_wat"][:] = 0.0
PY

run_deck () {  # name source-deck zero-step-restart-dir minutes(""=keep) tracer-ic(""=restart's own)
  local W=$PIN/$1 SRCD=$2 ZS=$3 MIN=$4 TR=$5 STAGE=$PIN/$1.staging.$$
  if [ -e "$W/PROVENANCE" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "REFUSING to overwrite $W"; exit 9; fi
  rm -rf "$STAGE"; mkdir -p "$STAGE/RESTART" "$STAGE/INPUT" || exit 8
  cp "$SRCD"/{input.nml,diag_table,field_table} "$STAGE/" || exit 8
  [ -d "$SRCD/INPUT" ] && cp -r "$SRCD/INPUT/." "$STAGE/INPUT/"
  cp "$ZS"/RESTART/* "$STAGE/INPUT/" || exit 8
  if [ -n "$TR" ]; then cp "$TR"/fv_tracer.res.tile*.nc "$STAGE/INPUT/" || exit 8; fi
  cd "$STAGE" || exit 8
  if [ -n "$MIN" ]; then
    NM=$(grep -cE '^ *minutes *= *[0-9]+' input.nml)
    [ "$NM" = 1 ] || { echo "nml: $NM 'minutes = <int>' lines (need exactly 1)"; exit 8; }
    sed -i "s/^\( *minutes *= *\)[0-9]*/\1$MIN/" input.nml || exit 8
  fi
  sed -i 's/^\( *warm_start *= *\)\.F\./\1.T./' input.nml || exit 8
  sed -i 's/^\( *adiabatic *= *\)\.T\./\1.F./' input.nml || exit 8
  sed -i 's/^\( *nwat *= *\)[0-9]*/\14/' input.nml || exit 8
  grep -q '"rainwat"' field_table || cat >> field_table <<'FT'
 "TRACER", "atmos_mod", "rainwat"
           "longname",     "rain water mixing ratio"
           "units",        "kg/kg"
       "profile_type", "fixed", "surface_value=0" /
FT
  mpirun -np 6 "$EXE" > run_out.txt 2>&1; local RC=$?
  local FAIL=""
  [ "$RC" -eq 0 ] || FAIL="mpirun rc=$RC"
  grep -q "FMSConstants: GFS" logfile.000000.out || FAIL="$FAIL; not GFS"
  grep -qiE "^ *ADIABATIC *= *F" logfile.000000.out || FAIL="$FAIL; adiabatic not F"
  grep -qiE "^ *NWAT *= *4" logfile.000000.out || FAIL="$FAIL; nwat not 4"
  grep -qiE "^ *WARM_START *= *T" logfile.000000.out || FAIL="$FAIL; warm_start not T"
  for t in 1 2 3 4 5 6; do [ -s RESTART/fv_core.res.tile$t.nc ] || FAIL="$FAIL; tile$t"; done
  [ -n "$FAIL" ] && { echo "RUN FAILED $1 ($FAIL)"; head -20 run_out.txt; cd /; rm -rf "$STAGE"; exit 7; }
  { echo "generated_by scripts/cluster/fv3_native/build_use_cond_oracle.sbatch"
    echo "slurm_job ${SLURM_JOB_ID:-none}"; echo "defines $DEFS"
    echo "exe_sha256 $EXE_SHA"; echo "source_deck $SRCD"; echo "restart_from $ZS"
    echo "repo_sha $(git -C $REPO rev-parse HEAD)"
    echo "tracer_ic ${TR:-restart_from own fv_tracer.res}"
    echo "minutes ${MIN:-source deck}"
    grep -iE "^ *(HYDROSTATIC|ADIABATIC|NWAT|NPZ|K_SPLIT|N_SPLIT|WARM_START) " logfile.000000.out | head -10
  } > PROVENANCE
  cd "$PIN"; rm -rf "$W" && mv "$STAGE" "$W"; echo "published $W"
}
# Per arm: the zero-step IC the parity harness reads, the one-step deck,
# and its liq_wat-free twin (same binary, q_con = 0) for the condensate
# RESPONSE gate (full_step_oracle_parity.py --use-cond).
for A in hydro nh; do
  if [ $A = hydro ]; then ZSD=$PIN/run_hydro_zerostep_consv_gfs; else ZSD=$PIN/run_nh_zerostep_moist_gfs; fi
  run_deck run_${A}_zerostep_usecond_gfs     $PIN/run_${A}_1step_gfs $ZSD 0 "$TRIC"
  run_deck run_${A}_1step_usecond_gfs        $PIN/run_${A}_1step_gfs $ZSD "" "$TRIC"
  run_deck run_${A}_1step_usecond_noliq_gfs  $PIN/run_${A}_1step_gfs $ZSD "" "$TRIC0"
done
echo USE_COND_ORACLE_DONE
