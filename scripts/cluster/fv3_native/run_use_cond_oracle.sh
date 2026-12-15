#!/bin/bash
# Site-agnostic -DUSE_COND oracle job: BUILD + DECKS + SCORE.
#
# The certification run for the duo port's condensate-loading lane
# (FV3DuoConfig(use_cond=True), dycore.fv3_duo_use_cond, PR #2758;
# runbook docs/atmosphere/fv3_duo_use_cond.md "Cluster oracle run").
# Called by the per-site wrappers (all set the variables below):
#   use_cond_oracle.derecho.pbs     NCAR Derecho (PBS Pro)
#   use_cond_oracle.levante.sbatch  DKRZ Levante (Slurm)
#   build_use_cond_oracle.sbatch    Columbia Ginsburg (Slurm; the original)
#
#  1. build fv3_solo from the PINNED atmos_cubed_sphere tree against a
#     GFS-constants libfms_r8 with DEFS += -DUSE_COND -DMOIST_CAPPA (both:
#     in this tree NH q_con is formed ONLY under MOIST_CAPPA,
#     fv_dynamics.F90:303-305);
#  2. warm-started 1-step decks, hydrostatic and NH, from the pinned
#     zero-step restarts: adiabatic=.F. (zvir != 0), nwat=4 (moist_cv /
#     moist_cp case(4): q_con = liq_wat + rainwat), rainwat appended to the
#     field_table, a NONZERO liq_wat IC (write_tracer_oracle_ic.py), plus the
#     liq_wat-free response twin of each;
#  3. score the JAX lane against them with full_step_oracle_parity.py
#     --use-cond (both arms), gated at MAX_REL_HYDRO / MAX_REL_NH.
#
# REQUIRED environment (no defaults -- a wrapper that forgets one fails here):
#   FV3_SRC          pinned atmos_cubed_sphere tree (model/ tools/ driver/)
#   FV3_DRV          atmos_drivers checkout holding solo/atmos_model.F90
#   FMS_LIB          libfms_r8.a built with GFS constants (cmake -DCONSTANTS=GFS
#                    -D64BIT=ON); the run is refused unless the logfile says
#                    "FMSConstants: GFS"
#   FMS_INC          FMS r8 module/include dir (include_r8)
#   FMS_SRC_INC      FMS source include dir (fms-src/include)
#   NETCDF_FORTRAN   netcdf-fortran prefix (include/, lib/)
#   NETCDF_C         netcdf-c prefix (lib/)
#   FV3_ORACLE_ROOT  directory holding the BASE decks copied from the pinned
#                    archive (run_hydro_1step_gfs, run_nh_1step_gfs,
#                    run_hydro_zerostep_consv_gfs, run_nh_zerostep_moist_gfs;
#                    see the runbook for the rsync); the new decks are
#                    published here, which is where the harness reads them
#   REPO             legoESM checkout at the PR head being certified
#   PY               python with the legoESM deps + netCDF4
#   OUT_DIR          logs / JSON destination
#   ORACLE_REPO_SHA  the full commit to certify, captured AT SUBMISSION
#                    (qsub -v / sbatch --export ORACLE_REPO_SHA=$(git rev-parse HEAD))
# Optional:
#   FC               MPI Fortran compiler wrapper  (default mpif90)
#   MPIRUN           6-rank launcher command        (default "mpirun -np 6")
#   FFLAGS_SITE      extra compiler flags            (default empty)
#   MAX_REL_HYDRO    hydro gate, may only TIGHTEN the fixed 2e-9 ceiling
#   MAX_REL_NH       NH gate,    may only TIGHTEN the fixed 3e-6 ceiling
#   FORCE=1          overwrite already-published decks
#   SKIP_BUILD=1     reuse $FV3_ORACLE_ROOT/build_usecond_gfsconst (only if
#                    its BUILD_MANIFEST matches the current sources/flags/exe)
#   SKIP_DECKS=1     score existing decks only
#   EXPECT_FV3_TREE_SHA256  the approved pinned tree's fv3_tree_sha256 (the
#                    job prints it); WITHOUT a match the run scores but is
#                    NOT certified (exit 18)
set -uo pipefail
for v in FV3_SRC FV3_DRV FMS_LIB FMS_INC FMS_SRC_INC NETCDF_FORTRAN NETCDF_C \
         FV3_ORACLE_ROOT REPO PY OUT_DIR; do
  [ -n "${!v:-}" ] || { echo "MISSING required env $v"; exit 2; }
done
# Path-valued inputs are made ABSOLUTE before anything changes directory
# (build, decks and scoring all cd): a relative value would silently
# change meaning mid-run.
for v in FV3_SRC FV3_DRV FMS_LIB FMS_INC FMS_SRC_INC NETCDF_FORTRAN NETCDF_C \
         FV3_ORACLE_ROOT REPO; do
  a=$(realpath -e -- "${!v}") || { echo "$v does not exist (${!v})"; exit 2; }
  printf -v "$v" '%s' "$a"; export "$v"
done
OUT_DIR=$(realpath -m -- "$OUT_DIR") || { echo "bad OUT_DIR"; exit 2; }
# PY: absolute WITHOUT resolving the executable symlink (a venv's
# bin/python must stay the venv's, PEP 405); a bare name is looked up in
# PATH ONCE, here, before any cd (a relative PATH entry would otherwise
# resolve differently later)
case "$PY" in */*) ;; *) PY=$(command -v -- "$PY") || { echo "PY not found in PATH"; exit 2; };; esac
case "$PY" in
  /*) ;;
  */*) PY=$(cd -- "$(dirname -- "$PY")" && pwd)/$(basename -- "$PY") || { echo "PY dir does not exist"; exit 2; };;
esac
[ -x "$PY" ] || { echo "PY not executable ($PY)"; exit 2; }
export OUT_DIR PY
FC=${FC:-mpif90}
MPIRUN=${MPIRUN:-mpirun -np 6}
PIN=$FV3_ORACLE_ROOT
SRC=$FV3_SRC
export FV3_ORACLE_ROOT
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
if [ -z "${USE_COND_ORACLE_SNAP:-}" ]; then
  # PROLOGUE (runs from the submitting checkout): this invocation's own
  # score directory (never pre-existing, so no report or snapshot from an
  # earlier run can satisfy the gate) and an ISOLATED export of the
  # recorded commit -- `git archive` of REPO_SHA: no working-tree edits,
  # no untracked files.  Then RE-EXEC this script FROM THE EXPORT, so the
  # deck generation, harness flags, thresholds and verdict below are the
  # recorded commit's, never a dirty checkout's.
  # the commit is pinned AT SUBMISSION (the wrappers' submit lines pass
  # ORACLE_REPO_SHA=$(git rev-parse HEAD)), never read from a checkout
  # that may have moved while the job was queued
  [[ "${ORACLE_REPO_SHA:-}" =~ ^[0-9a-f]{40}$ ]] \
    || { echo "ORACLE_REPO_SHA (40-hex commit, set at submission) missing"; exit 2; }
  REPO_SHA=$(git -C "$REPO" rev-parse --verify "$ORACLE_REPO_SHA^{commit}") \
    && [ "$REPO_SHA" = "$ORACLE_REPO_SHA" ] || { echo "ORACLE_REPO_SHA is not a commit of $REPO"; exit 2; }
  RUN_ID=${PBS_JOBID:-${SLURM_JOB_ID:-manual}}_$(date +%Y%m%dT%H%M%S)_$$
  OUT_DIR=$OUT_DIR/use_cond_oracle_$RUN_ID
  mkdir -p "$(dirname "$OUT_DIR")" && mkdir "$OUT_DIR" || { echo "cannot create fresh $OUT_DIR"; exit 2; }
  SNAP=$OUT_DIR/legoesm_$REPO_SHA
  mkdir "$SNAP" || exit 2
  git -C "$REPO" archive --format=tar "$REPO_SHA" | tar -x -C "$SNAP"
  PS=("${PIPESTATUS[@]}")
  [ "${PS[0]}" = 0 ] && [ "${PS[1]}" = 0 ] || { echo "snapshot export failed"; exit 2; }
  ME=$SNAP/scripts/cluster/fv3_native/run_use_cond_oracle.sh
  [ -f "$ME" ] || { echo "recorded commit lacks $ME"; exit 2; }
  export USE_COND_ORACLE_SNAP=$SNAP USE_COND_ORACLE_SHA=$REPO_SHA OUT_DIR
  exec bash "$ME" "$@"
fi
# BODY (runs from the export): refuse anything but the prologue's export
SNAP=$USE_COND_ORACLE_SNAP
REPO_SHA=${USE_COND_ORACLE_SHA:?prologue did not record REPO_SHA}
[ "$(realpath -e -- "$0")" = "$SNAP/scripts/cluster/fv3_native/run_use_cond_oracle.sh" ] \
  || { echo "body must run from the snapshot $SNAP, not $0"; exit 2; }
[ "$SNAP" = "$OUT_DIR/legoesm_$REPO_SHA" ] || { echo "snapshot/OUT_DIR mismatch"; exit 2; }
# The markers are only environment variables, so the body PROVES what it
# runs from instead of trusting them: the run directory holds nothing
# but the export (fresh), and the export is byte-for-byte a fresh
# `git archive` of REPO_SHA (no edited, added or missing file).
[ "$(ls -A -- "$OUT_DIR")" = "legoesm_$REPO_SHA" ] \
  || { echo "run directory $OUT_DIR is not fresh"; exit 2; }
[ "$(git -C "$REPO" rev-parse --verify "$REPO_SHA^{commit}" 2>/dev/null)" = "$REPO_SHA" ] \
  || { echo "REPO_SHA $REPO_SHA is not a commit of $REPO"; exit 2; }
VER=$(mktemp -d) || exit 2
git -C "$REPO" archive --format=tar "$REPO_SHA" | tar -x -C "$VER"
PS=("${PIPESTATUS[@]}")
[ "${PS[0]}" = 0 ] && [ "${PS[1]}" = 0 ] || { rm -rf "$VER"; echo "verification export failed"; exit 2; }
diff -r --no-dereference -q "$VER" "$SNAP" >/dev/null
DRC=$?
rm -rf "$VER"
[ $DRC = 0 ] || { echo "snapshot $SNAP differs from git archive $REPO_SHA (edited export?)"; exit 2; }
# snapshot package dirs ONLY, colon-joined with no empty entry (an empty
# entry would put the current directory on sys.path)
PYTHONPATH=$(ls -d "$SNAP"/packages/*/ | paste -sd: -) || { echo "snapshot has no packages/"; exit 2; }
case ":$PYTHONPATH:" in *::*) echo "empty PYTHONPATH entry"; exit 2;; esac
export PYTHONPATH
[ -f "$SRC/model/fv_dynamics.F90" ] || { echo "PINNED TREE MISSING ($SRC)"; exit 1; }
[ -f "$FMS_LIB" ] || { echo "FMS_LIB not a file ($FMS_LIB)"; exit 1; }
for d in run_hydro_1step_gfs run_nh_1step_gfs run_hydro_zerostep_consv_gfs \
         run_nh_zerostep_moist_gfs; do
  [ -d "$PIN/$d" ] || { echo "BASE DECK MISSING $PIN/$d (rsync it, see runbook)"; exit 1; }
done
echo "repo_sha $REPO_SHA (scored from $SNAP)  fv3_src $SRC"
# ONE job at a time per oracle root: the executable, the tracer IC and the
# published decks live at fixed paths the harness reads by name, so a
# second job could swap any of them between hashing/checking and scoring.
# The lock is held (fd 9) for the whole build -> publish -> score run.
command -v flock >/dev/null || { echo "flock not available"; exit 2; }
exec 9>"$PIN/.use_cond_oracle.lock" || { echo "cannot open lock"; exit 2; }
flock -n 9 || { echo "another use_cond oracle job holds $PIN/.use_cond_oracle.lock"; exit 3; }
# PRIVATE SOURCE COPY (under the lock, fixed path so the build cache
# fingerprint is stable): the FV3 tree's model/ tools/ driver/ and the
# solo atmos_model.F90 are copied ONCE; the identity digest, the build-
# input manifest and the compiler all read THIS copy, so an rsync into
# the live tree mid-job cannot change what is compiled vs what is gated.
# FMS (lib + both include trees) is copied the same way; the netCDF
# prefixes are site modules, hashed in place (see the runbook).
COPY=$PIN/src_usecond_copy
rm -rf "$COPY" && mkdir -p "$COPY/fv3" "$COPY/solo" "$COPY/fms_inc" "$COPY/fms_src_inc" \
  || { echo "cannot create $COPY"; exit 2; }
cp -rL "$SRC/model" "$SRC/tools" "$SRC/driver" "$COPY/fv3/" \
  && cp -L "$FV3_DRV/solo/atmos_model.F90" "$COPY/solo/" \
  && cp -L "$FMS_LIB" "$COPY/libfms_r8.a" \
  && cp -rL "$FMS_INC/." "$COPY/fms_inc/" \
  && cp -rL "$FMS_SRC_INC/." "$COPY/fms_src_inc/" \
  || { echo "copying the FV3/FMS sources failed"; exit 1; }
SRC=$COPY/fv3
DRV_SOLO=$COPY/solo/atmos_model.F90
FMS_LIB=$COPY/libfms_r8.a FMS_INC=$COPY/fms_inc FMS_SRC_INC=$COPY/fms_src_inc
# site flags may not add search paths the manifest does not hash
case " ${FFLAGS_SITE:-} " in *" -I"*|*" -L"*|*" -B"*|*"-isystem"*|*"-J"*)
  echo "FFLAGS_SITE may not add -I/-L/-B/-J/-isystem search paths"; exit 2;; esac

# ---------------- 1. build ------------------------------------------
B=$PIN/build_usecond_gfsconst
EXE=$B/fv3_solo_usecond.exe
DEFS="-DSPMD -Duse_libMPI -Duse_netCDF -DINTERNAL_FILE_NML -DUSE_COND -DMOIST_CAPPA"
FF="-O2 -fdefault-real-8 -fdefault-double-8 -fcray-pointer -ffree-line-length-none -fno-range-check -fdec -cpp ${FFLAGS_SITE:-}"
FILES=$(ls $SRC/tools/global_grid/*.F90 $SRC/tools/*.F90 $SRC/model/*.F90 \
          $SRC/driver/solo/*.F90 $DRV_SOLO) \
  || { echo "source list incomplete"; exit 1; }
# What the binary is built FROM.  Written beside the executable at build
# time; SKIP_BUILD=1 reuses a cached executable only if this fingerprint
# and the recorded exe hash both match.  Inputs: the WHOLE pinned tree
# (model/ tools/ driver/: F90 + every include the -I$SRC/tools search can
# resolve), the solo driver, FMS_LIB, the FMS module/include trees, the
# netCDF include tree and the libnetcdf* linked.  Symlinks are followed
# (find -L); every enumeration and every hash is status-checked.
list_inputs () {
  find -L "$SRC/model" "$SRC/tools" "$SRC/driver" -type f || return 1
  echo "$DRV_SOLO"; echo "$FMS_LIB"
  find -L "$FMS_INC" -type f || return 1
  find -L "$FMS_SRC_INC" -type f || return 1
  find -L "$NETCDF_FORTRAN/include" -type f || return 1
  find -L "$NETCDF_FORTRAN/lib" "$NETCDF_C/lib" -maxdepth 1 \
       \( -name 'libnetcdf*.so*' -o -name 'libnetcdf*.a' \) || return 1
}
INPUTS=$(list_inputs) || { echo "cannot enumerate build inputs"; exit 1; }
INPUTS=$(echo "$INPUTS" | LC_ALL=C sort -u)
[ -n "$INPUTS" ] || { echo "no build inputs found"; exit 1; }
HASHES=$(while IFS= read -r f; do sha256sum "$f" || exit 1; done <<< "$INPUTS") \
  || { echo "hashing build inputs failed"; exit 1; }
SRC_SHA=$(echo "$HASHES" | sha256sum | cut -d' ' -f1)
[ ${#SRC_SHA} = 64 ] || { echo "hashing build inputs failed"; exit 1; }
# identity of the compiled FV3 sources ALONE -- the pinned tree's model/
# tools/ driver/ (paths relative to it) AND the solo atmos_model.F90 --
# from the private copy, comparable across sites: a certificate requires
# it to equal EXPECT_FV3_TREE_SHA256, the reference sources' value
TREE_SHA=$( { (cd "$SRC" && find -L model tools driver -type f -print0 | LC_ALL=C sort -z \
                | xargs -0 -r sha256sum) && (cd "$COPY/solo" && sha256sum atmos_model.F90); } \
           | sha256sum | cut -d' ' -f1) \
  || { echo "hashing the FV3 sources failed"; exit 1; }
[[ "$TREE_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "hashing the FV3 tree failed"; exit 1; }
echo "fv3_tree_sha256 $TREE_SHA"
FC_ID=$($FC --version 2>/dev/null | head -1)
fingerprint () {
  echo "inputs_sha256 $SRC_SHA"; echo "fc $FC ($FC_ID)"; echo "fflags $FF"
  echo "netcdf $NETCDF_FORTRAN $NETCDF_C"
  echo "defines $DEFS"
}
if [ "${SKIP_BUILD:-0}" != "1" ]; then
  rm -rf "$B" && mkdir -p "$B" && cd "$B" || exit 1
  INC="-I$FMS_INC -I$NETCDF_FORTRAN/include -I$SRC/tools -I$FMS_SRC_INC"
  echo "FC=$FC DEFS=$DEFS"
  prev=999
  # module dependencies are resolved by fix-point passes (no Makefile in
  # the pinned tree): compile what compiles, repeat until nothing is left
  for pass in $(seq 1 12); do
    remaining=""; n_ok=0
    for f in $FILES; do
      o=$(basename ${f%.F90}).o
      [ -f $o ] && { n_ok=$((n_ok+1)); continue; }
      if $FC $FF $DEFS $INC -I$B -c $f -o $o 2> ${o%.o}.err; then n_ok=$((n_ok+1))
      else remaining="$remaining $f"; fi
    done
    cur=$(echo $remaining | wc -w); echo "pass $pass: ok=$n_ok remaining=$cur"
    [ -z "$remaining" ] && break
    [ "$cur" = "$prev" ] && { echo "FIXPOINT STALL"; for f in $remaining; do head -12 $(basename ${f%.F90}).err; done; exit 1; }
    prev=$cur
  done
  [ -z "$remaining" ] || { echo "BUILD INCOMPLETE after 12 passes:$remaining"; exit 1; }
  $FC $FF -o "$EXE" *.o "$FMS_LIB" -L$NETCDF_FORTRAN/lib -lnetcdff \
    -L$NETCDF_C/lib -lnetcdf || { echo "LINK_FAILED"; exit 1; }
  NEW_SHA=$(sha256sum "$EXE" | cut -d' ' -f1)
  [[ "$NEW_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "hashing the new executable failed"; exit 1; }
  { fingerprint; echo "exe_sha256 $NEW_SHA"; } > "$B/BUILD_MANIFEST" || exit 1
fi
[ -x "$EXE" ] || { echo "NO EXECUTABLE $EXE"; exit 1; }
EXE_SHA=$(sha256sum "$EXE" | cut -d' ' -f1)
[[ "$EXE_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "hashing $EXE failed"; exit 1; }
# the cached (or just-built) binary must be the one this fingerprint built
[ "$(cat "$B/BUILD_MANIFEST" 2>/dev/null)" = "$(fingerprint; echo "exe_sha256 $EXE_SHA")" ] \
  || { echo "BUILD_MANIFEST missing or does not match this source/flags/exe (rebuild without SKIP_BUILD)"; exit 1; }
echo "BUILD_DONE exe_sha256=$EXE_SHA"

# ---------------- 2. decks ------------------------------------------
run_deck () {  # name source-deck zero-step-restart-dir minutes(""=keep) tracer-ic
  local W=$PIN/$1 SRCD=$2 ZS=$3 MIN=$4 TR=$5 STAGE=$PIN/$1.staging.$$
  if [ -e "$W/PROVENANCE" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "REFUSING to overwrite $W (FORCE=1 to redo)"; exit 9; fi
  rm -rf "$STAGE" || exit 8
  mkdir -p "$STAGE/RESTART" "$STAGE/INPUT" || exit 8
  cp "$SRCD"/{input.nml,diag_table,field_table} "$STAGE/" || exit 8
  if [ -d "$SRCD/INPUT" ]; then cp -r "$SRCD/INPUT/." "$STAGE/INPUT/" || exit 8; fi
  cp "$ZS"/RESTART/* "$STAGE/INPUT/" || exit 8
  cp "$TR"/fv_tracer.res.tile*.nc "$STAGE/INPUT/" || exit 8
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
  $MPIRUN "$EXE" > run_out.txt 2>&1; local RC=$?
  local FAIL=""
  [ "$RC" -eq 0 ] || FAIL="launcher rc=$RC"
  grep -q "FMSConstants: GFS" logfile.000000.out || FAIL="$FAIL; not GFS"
  grep -qiE "^ *ADIABATIC *= *F([^[:alnum:]_]|$)" logfile.000000.out || FAIL="$FAIL; adiabatic not F"
  grep -qiE "^ *NWAT *= *4([^[:alnum:]_]|$)" logfile.000000.out || FAIL="$FAIL; nwat not 4"
  grep -qiE "^ *WARM_START *= *T([^[:alnum:]_]|$)" logfile.000000.out || FAIL="$FAIL; warm_start not T"
  for t in 1 2 3 4 5 6; do [ -s RESTART/fv_core.res.tile$t.nc ] || FAIL="$FAIL; tile$t"; done
  [ -n "$FAIL" ] && { echo "RUN FAILED $1 ($FAIL)"; head -20 run_out.txt; cd /; rm -rf "$STAGE"; exit 7; }
  { echo "generated_by scripts/cluster/fv3_native/run_use_cond_oracle.sh"
    echo "site ${ORACLE_SITE:-unknown} job ${PBS_JOBID:-${SLURM_JOB_ID:-none}}"
    echo "defines $DEFS"
    echo "exe_sha256 $EXE_SHA"; echo "source_deck $SRCD"; echo "restart_from $ZS"
    echo "repo_sha $REPO_SHA"
    echo "tracer_ic $TR"
    echo "minutes ${MIN:-source deck}"
    grep -iE "^ *(HYDROSTATIC|ADIABATIC|NWAT|NPZ|K_SPLIT|N_SPLIT|WARM_START) " logfile.000000.out | head -10
  } > PROVENANCE || exit 9
  # content hashes of EVERY file the harness may read (all but the two
  # bookkeeping files), so a partial recopy cannot pass check_deck
  find . -type f ! -path ./PROVENANCE ! -path ./CONTENT.sha256 -print0 \
    | LC_ALL=C sort -z | xargs -0 sha256sum > CONTENT.sha256 \
    && [ -s CONTENT.sha256 ] || { echo "content manifest failed $1"; exit 9; }
  cd "$PIN" || exit 9
  # publication must not fail open: a stale deck left behind by a failed
  # rm/mv would otherwise be scored as this job's
  { rm -rf "$W" && mv "$STAGE" "$W"; } || { echo "PUBLISH FAILED $W"; exit 9; }
  check_deck "$W" || exit 9
  echo "published $W"
}
# A deck is THIS job's only if its PROVENANCE names this executable and
# the USE_COND defines (re-checked before scoring, also under SKIP_DECKS).
check_deck () {
  local P=$1/PROVENANCE
  # the deck itself must be a real directory at exactly this path (a
  # symlinked deck could point into another, differently locked root)
  [ ! -L "$1" ] && [ "$(realpath -e -- "$1")" = "$1" ] \
    || { echo "DECK $1 is a symlink or not at its canonical path"; return 1; }
  [ -f "$P" ] || { echo "DECK $1 has no PROVENANCE"; return 1; }
  grep -qxF "exe_sha256 $EXE_SHA" "$P" || { echo "DECK $1 not built by exe $EXE_SHA"; return 1; }
  grep -qxF "defines $DEFS" "$P" || { echo "DECK $1 defines differ from $DEFS"; return 1; }
  [ -s "$1/CONTENT.sha256" ] || { echo "DECK $1 has no CONTENT.sha256"; return 1; }
  ( cd "$1" && sha256sum --quiet --strict -c CONTENT.sha256 ) \
    || { echo "DECK $1 content differs from its manifest"; return 1; }
  # the manifest's path set is EXACTLY the deck's: no symlink, no
  # duplicate entry, no unlisted file
  [ -z "$(cd "$1" && find . -type l)" ] || { echo "DECK $1 contains symlinks"; return 1; }
  local have list
  have=$(cd "$1" && find . ! -type d ! -path ./PROVENANCE ! -path ./CONTENT.sha256 | LC_ALL=C sort) || return 1
  list=$(sed 's/^[0-9a-f]\{64\}  //' "$1/CONTENT.sha256" | LC_ALL=C sort) || return 1
  [ "$list" = "$(echo "$list" | LC_ALL=C sort -u)" ] || { echo "DECK $1 manifest has duplicate entries"; return 1; }
  [ "$have" = "$list" ] || { echo "DECK $1 file set differs from its manifest"; return 1; }
}
if [ "${SKIP_DECKS:-0}" != "1" ]; then
  TRIC=$PIN/use_cond_ic
  rm -rf "$TRIC" "${TRIC}_noliq"
  cd "$SNAP" || exit 7     # python's cwd/script dir = the snapshot
  "$PY" "$SNAP/scripts/validate/fv3_native/write_tracer_oracle_ic.py" \
      --zerostep-run "$PIN/run_hydro_zerostep_consv_gfs" --out-dir "$TRIC" \
      || { echo "IC WRITER FAILED"; exit 7; }
  # the response twin's tracers: the SAME files with liq_wat zeroed, so
  # the twin differs from the scored deck in condensate alone (the harness
  # re-checks liq_wat/rainwat zero and sphum identical from its INPUT)
  TRIC0=${TRIC}_noliq
  mkdir -p "$TRIC0" && cp "$TRIC"/fv_tracer.res.tile*.nc "$TRIC0/" || exit 7
  "$PY" - "$TRIC0" <<'PYZ' || { echo "TWIN TRACER ZEROING FAILED"; exit 7; }
import glob, sys
import netCDF4
fs = sorted(glob.glob(sys.argv[1] + "/fv_tracer.res.tile*.nc"))
assert len(fs) == 6, fs
for f in fs:
    with netCDF4.Dataset(f, "r+") as d:
        d["liq_wat"][:] = 0.0
PYZ
  # NH reuses the hydro zero-step tracer IC (same grid and sphum IC, so
  # the same face map); the harness checks sphum against the NH IC deck.
  for A in hydro nh; do
    if [ $A = hydro ]; then ZSD=$PIN/run_hydro_zerostep_consv_gfs; else ZSD=$PIN/run_nh_zerostep_moist_gfs; fi
    run_deck run_${A}_zerostep_usecond_gfs     $PIN/run_${A}_1step_gfs $ZSD 0  "$TRIC"
    run_deck run_${A}_1step_usecond_gfs        $PIN/run_${A}_1step_gfs $ZSD "" "$TRIC"
    run_deck run_${A}_1step_usecond_noliq_gfs  $PIN/run_${A}_1step_gfs $ZSD "" "$TRIC0"
  done
fi

# ---------------- 3. score ------------------------------------------
# The harness defaults resolve run_{arm}_{zerostep,1step}_usecond_gfs and
# the _noliq twin under FV3_ORACLE_ROOT; p_floor_width = 0 (the Fortran
# hard SIM1 floor) is set by --use-cond itself.
for A in hydro nh; do
  for D in zerostep_usecond 1step_usecond 1step_usecond_noliq; do
    check_deck "$PIN/run_${A}_${D}_gfs" || { echo USE_COND_ORACLE_NOT_CERTIFIED; exit 12; }
  done
done
# The certification ceilings are FIXED (hydro 2e-9 = the vapour moist
# arm's, NH 3e-6 = the NH arm's).  MAX_REL_* may only TIGHTEN them; a
# looser value runs and is reported but can never print CERTIFIED.
CEIL_H=2e-9 CEIL_N=3e-6
MR_H=${MAX_REL_HYDRO:-$CEIL_H} MR_N=${MAX_REL_NH:-$CEIL_N}
LOOSE=$("$PY" -c "import sys; h,n,ch,cn=map(float,sys.argv[1:]); print(int(not (0 < h <= ch and 0 < n <= cn)))" \
        "$MR_H" "$MR_N" "$CEIL_H" "$CEIL_N") || { echo "bad MAX_REL_*"; exit 2; }
cd "$SNAP" || exit 1
H=scripts/validate/fv3_native/full_step_oracle_parity.py
"$PY" $H --backend jax --moist --tracers --tracer2 modulated --use-cond \
    --max-rel "$MR_H" --json "$OUT_DIR/use_cond_hydro.json" \
    2>&1 | tee "$OUT_DIR/use_cond_hydro.log"; PS=("${PIPESTATUS[@]}")
RC_H=${PS[0]}; [ "${PS[1]}" = 0 ] || { echo "score log write failed"; RC_H=14; }
"$PY" $H --backend jax --moist --tracers --tracer2 modulated --use-cond --nh \
    --max-rel "$MR_N" --json "$OUT_DIR/use_cond_nh.json" \
    2>&1 | tee "$OUT_DIR/use_cond_nh.log"; PS=("${PIPESTATUS[@]}")
RC_N=${PS[0]}; [ "${PS[1]}" = 0 ] || { echo "score log write failed"; RC_N=14; }
for J in use_cond_hydro use_cond_nh; do
  [ -s "$OUT_DIR/$J.json" ] || { echo "missing $OUT_DIR/$J.json"; RC_H=15; }
done
echo "SCORE hydro rc=$RC_H (max-rel $MR_H) nh rc=$RC_N (max-rel $MR_N); 0 = within"
RC=0
[ "$RC_H" = 0 ] && [ "$RC_N" = 0 ] || RC=11
[ "$LOOSE" = 0 ] || { echo "MAX_REL_* looser than the ceilings ($CEIL_H/$CEIL_N): report only"; RC=13; }
# The certificate covers the DYCORE lane (FV3DuoConfig use_cond, both
# arms).  The Kessler-side thickness (fv_compute_p_z) has no Fortran
# Kessler oracle; it is gated by the literal transcription test only.
if [ "${EXPECT_FV3_TREE_SHA256:-}" != "$TREE_SHA" ]; then
  echo "FV3 tree $TREE_SHA is not the approved EXPECT_FV3_TREE_SHA256=${EXPECT_FV3_TREE_SHA256:-unset}: report only"
  [ $RC = 0 ] && RC=18
fi
VERDICT=USE_COND_ORACLE_NOT_CERTIFIED
[ $RC = 0 ] && VERDICT=USE_COND_ORACLE_CERTIFIED_DYNAMICS
# the build record travels with the scores
cp -- "$B/BUILD_MANIFEST" "$OUT_DIR/BUILD_MANIFEST" \
  && printf '%s\n' "$HASHES" > "$OUT_DIR/BUILD_INPUTS.sha256" \
  || { echo "cannot copy the build record"; echo USE_COND_ORACLE_NOT_CERTIFIED; exit 17; }
BM_SHA=$(sha256sum < "$OUT_DIR/BUILD_MANIFEST" | cut -d' ' -f1)
[[ "$BM_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo "hashing BUILD_MANIFEST failed"; echo USE_COND_ORACLE_NOT_CERTIFIED; exit 17; }
# provenance is written LAST, after every check; each deck digest and the
# write itself must succeed (and read back complete) before any
# certificate is printed
DECK_LINES=""
for A in hydro nh; do for D in zerostep_usecond 1step_usecond 1step_usecond_noliq; do
  DG=$(sha256sum < "$PIN/run_${A}_${D}_gfs/CONTENT.sha256" | cut -d' ' -f1)
  [ ${#DG} = 64 ] || { echo "deck digest failed run_${A}_${D}_gfs"; echo USE_COND_ORACLE_NOT_CERTIFIED; exit 17; }
  DECK_LINES="${DECK_LINES}deck run_${A}_${D}_gfs $DG"$'\n'
done; done
PROV="repo_sha $REPO_SHA
fv3_tree_sha256 $TREE_SHA (expected ${EXPECT_FV3_TREE_SHA256:-unset})
build_inputs_sha256 $SRC_SHA
build_manifest_sha256 $BM_SHA
exe_sha256 $EXE_SHA
rc_hydro $RC_H rc_nh $RC_N
max_rel $MR_H $MR_N
ceilings $CEIL_H $CEIL_N
${DECK_LINES}verdict $VERDICT"
printf '%s\n' "$PROV" > "$OUT_DIR/SCORE_PROVENANCE" \
  && [ "$(cat "$OUT_DIR/SCORE_PROVENANCE")" = "$PROV" ] \
  || { echo "SCORE_PROVENANCE write failed"; echo USE_COND_ORACLE_NOT_CERTIFIED; exit 17; }
echo "$VERDICT"
exit $RC
