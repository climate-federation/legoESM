# FV3 duo: `-DUSE_COND` condensate loading (work/fv3-use-cond)

Opt-in port of FV3's condensate loading into the JAX duo dycore.
`FV3DuoConfig(moist=True, use_cond=True, cond_nwat=3|5|6)`; default OFF.
Driver switch: `dycore.fv3_duo_use_cond` / `run_amip --fv3-duo-use-cond`
(default False; needs `--microphysics kessler` on the hydrostatic closed
lane).  It STAYS OFF in every deck until the cluster oracle run below
certifies the lane.

## Status

* **Oracle certification: PENDING.** No Fortran compiler on the
  development machine; the `-DUSE_COND -DMOIST_CAPPA` build + warm-start
  decks are DRAFTED in `scripts/cluster/fv3_native/build_use_cond_oracle.sbatch`
  (not submitted; needs approval).  The extracts `fv3_geopk_pgrad_extract.F90`
  and `fv3_dsw{1,2,5}_duo_extract.F90` keep their `#ifdef USE_COND` blocks, so
  per-kernel oracles need only a driver that feeds a nonzero `q_con`.
* Until then every arm is gated against literal NumPy transcriptions of the
  Fortran loops (`tests/grids/test_fv3_use_cond.py`).
* Default program: bitwise unchanged (76 output leaves, hydro/NH x dry/moist,
  2 steps, C12 L10, vs upstream/main eaa8084f9a).  Re-proved after the
  debt close-out merge (vs upstream/main 9f3c135222): see "Debt close-out
  2026-12-14" below.

## Pairing: USE_COND needs MOIST_CAPPA on the NH arm

In this tree NH `q_con` is diagnosed at `fv_dynamics` entry ONLY inside
`#ifdef MOIST_CAPPA` (fv_dynamics.F90:303-305); with `USE_COND` alone the NH
`pt*(1-q_con)` conversion (:402) reads a stale `q_con`.  So the NH arm is
USE_COND + MOIST_CAPPA; MOIST_CAPPA touches no hydrostatic site.

## Sites ported

| Fortran | JAX |
|---|---|
| moist_cp/moist_cv `qd`, `cvm` (fv_mapz.F90:3579-3733) | `fv3_native_physics_coupling.fv3_q_con`, `moist_cv_fv3` |
| entry q_con, cappa, NH pkz (fv_dynamics.F90:281-345) | `fv3_dynamics.fv_dynamics_step` (use_cond block) |
| pt = T(1+dp1)(1-q_con)/pkz (:402) | `fv3_dynamics.pt_to_theta_v(q_con=)` |
| ext_scalar q_con / cappa (:484-498), dyn_core :1340-1345 | `fv_dynamics_step._n_map`, `acoustic_substep_3d` |
| geopk peg/pkg (dyn_core.F90:2721-2773), both call sites (:533, :1401) | `fv3_pgrad.geopk(use_cond=True)`, C/D pressure phases |
| Riem_Solver_C peg pm2, cappa (nh_utils.F90:355-383) | `fv3_nh_core.riem_solver_c(q_con=, cappa=)` |
| Riem_Solver3 peg/pelng pm2, cappa (nh_core.F90:91-131) | `fv3_nh_core.riem_solver3(q_con=, cappa=)` |
| SIM1 MOIST_CAPPA (nh_utils.F90:1209-1317) | `fv3_nh_core.sim1_solver(gm2=, cp2=)` |
| d_sw1 q_con fv_tp_2d, slot 3 (sw_core.F90:941-955) | `fv3_duo_sw_core.d_sw1_duo(q_con=)` |
| d_sw2 q_con update (:1111-1129) + d_sw5 /delp (:1628-1633) | `fv3_duo_sw_core.d_sw2_duo(q_con=)` |
| remap NH pre/post cappa, q_con (fv_mapz.F90:221-227, :463-470) | `fv3_mapz.lagrangian_to_eulerian(use_cond=True)` |
| remap last_step NH (:978-982) | same |
| physics-side hydrostatic thickness `fv_compute_p_z` peg/dlg (driver/coupled/atmosphere.F90:1203-1225) | `kessler_forcing.kessler_tendencies_sixface_jax(use_cond=)` via `fv3_native_physics_coupling.fv3_condensate_free_dlnp` |
| driver switch + checkpoint contract | `dycore.fv3_duo_use_cond`; `_use_cond`/`_cond_nwat`/`_moist_cappa` stamps |

Not USE_COND (GAS_HYDRO_P, dead code that references an undefined `du`):
the `(1-q_con)` factors in nh_p_grad/split_p_grad (dyn_core.F90:2204-2330).
Nested/regional BC sites, fast_sat_adj and inline MP are outside the duo lane.

## Debt close-out 2026-12-14 (merge of upstream/main 9f3c135222)

Audit items, each re-checked against the pinned Fortran tree:

1. **Driver never sets use_cond** -- now a config switch,
   `dycore.fv3_duo_use_cond` (CLI `--fv3-duo-use-cond`), default False.
   `validate_strict` pins it to `discretization='fv3_duo'`, the closed lane
   (`column_lane` refuses it by name: the column model reads `pt` as T
   without the condensate close-out) and `microphysics='kessler'` (the
   only moist deck; Kessler trio = FV3 nwat case 4 -> `cond_nwat=3`).
   The factory passes `use_cond`/`cond_nwat` ONLY when on (the model
   config is otherwise exactly the pre-switch one) and logs an
   UNCERTIFIED warning.  Kessler stays hydrostatic-only in the driver, so
   the NH (MOIST_CAPPA) arm is reachable from `FV3DuoConfig` only.
2. **No restart flag** -- the checkpoint writer stamps `_use_cond`,
   `_cond_nwat`, `_moist_cappa` (= use_cond and NH) ONLY when on, so a
   default checkpoint keeps its exact pre-#2758 key set; the loader
   treats absent as off and refuses a mismatch either way
   ("condensate-loading mismatch").
3. **"(1-q_con) missing" in Kessler T / nh_p_grad / fast_sat_adj** --
   verified per site:
   * Kessler temperature: NOT missing.  The bridge reads `pt` as T, and on
     the use_cond lane the close-out divides by `(1+r_vir q_v)(1-q_con)`
     (V1), so T is exact.  The real USE_COND site on the physics side is
     the LAYER THICKNESS: `fv_compute_p_z` integrates the hydrostatic
     height over the condensate-free `peg` (atmosphere.F90:1203-1225),
     `dz = rrg*pt_fv3*(1+zvir q_v)*log(peg(k+1)/peg(k))`, with
     `pt_fv3 = T*(1-qd)` (qd from the post-dynamics TRACERS: Fortran's
     hydrostatic close-out output, vote V7 below) in `tvm`, while `peg`
     uses the transported `q_con` CARRY.  Ported (opt-in),
     with FV3's column-mass density `den = delp/(grav*dz)`
     (fast_sat_adj.F90:167-169; :163-165 is the same column mass on the
     hydrostatic arm) so `rho*dz == delp/grav` stays exact
     and the sedimented rain is exactly the mass `fv_update_phys` removes
     (no fixer; test asserts it).  `q_con` is FV3's own input, the
     `Atm%q_con` carry the dynamics leave behind (atmosphere.F90:1086-1093
     passes it to fv_compute_p_z), carried in the bundle as
     `state["q_con"]` when use_cond is on (V6, closed 2026-12-15).  On
     the HYDROSTATIC arm (consv_te = 0) it is the d_sw-transported field
     of the last acoustic loop (sw_core.F90:941-955, 1111-1129, halo by
     ext_scalar :484-498), which fv_mapz.F90 neither remaps nor
     re-diagnoses (its q_con sites are NH-only, :221-227 / :463-470, or
     inside the consv_te energy block :669-674, refused here) -- so it
     is NOT the remapped tracers' qd (measured: ~2 % max gap after a
     1-day C12 L5 Kessler run).  On the NH MOIST_CAPPA arm it is the
     re-diagnosis from the remapped tracers (:463-470).  Physics never
     updates it (fv_update_phys.F90 has no q_con), and the next
     fv_dynamics call re-diagnoses it at entry (:281-345), so the carry
     is physics-facing only: the step ignores its input value (test).
     The `fv3duo_ckpt_v1_usecond` checkpoint persists it as
     `state_q_con` and refuses a file without it; the default bundle and
     `fv3duo_ckpt_v1` carry no such leaf.  Tests:
     `test_q_con_carry_is_the_field_fv3_hands_physics` (hydro = last
     d_sw field bitwise and != qd; NH = qd bitwise),
     `test_use_cond_thickness_is_fv_compute_p_z_literal` (the literal
     reads a carry != qd), `test_kessler_bridge_and_checkpoint_contract`
     (driver passes the carry through, round-trip, missing refused).
     Temperature in the thickness (vote V7, 2026-12-15): the Fortran
     hydrostatic arm hands physics `pt = T*(1-qd)` (its close-out,
     fv_mapz.F90:973-976, divides by `(1+r_vir q_v)` only; qd the moist_cp condensate of the remapped
     tracers), so its `tvm = rrg*pt*(1+zvir*q_v)` over `peg` counts the
     condensate twice, as its geopk does.  The port's V1 close-out hands
     the bridge the completed T, so the bridge rebuilds Fortran's exact
     input `pt = T*(1-qd)` (qd = `fv3_q_con` of the post-dynamics
     tracers, the same qd the close-out divided by) for the thickness
     only; the Kessler thermodynamics keep the V1 T.  So the physics
     geometry is Fortran's, term for term; V1 stays the one departure.
   * nh_p_grad / split_p_grad: NOT a USE_COND site.  The only `(1-q_con)`
     there is under `#ifdef GAS_HYDRO_P` (dyn_core.F90:2204-2206,
     2219-2221, 2311-2313, 2329-2331) and assigns `dul`/`dvl` from an
     undefined `du`/`dv` that nothing reads -- dead in every build.  The
     faithful port carries no factor.
   * fast_sat_adj: its MOIST_CAPPA `(1-qpz)` / `(1-q_con)` sites
     (fast_sat_adj.F90:149-153, 637-641) belong to a scheme the duo lane
     does not run: `lagrangian_to_eulerian` refuses `do_sat_adj`
     (fv3_mapz.py:1429-1433, "the fast saturation-adjustment and inline-MP
     blocks ... are NOT ported").  No
     factor can be missing from an unported routine; porting fast_sat_adj
     is a separate scheme port.
4. **No NH moist production-lane test** -- added
   `test_nh_moist_use_cond_production_segment`: `make_segment_fn` (the
   one-compile scan the driver segments run) over 4 x 900 s, C12 L10,
   live q_v + q_c + q_r: segment == repeated step (1e-11 of peak),
   finite, global air and water mass to 1e-12, and moisture in buoyancy
   (condensate response 13 % and vapour response 5 % of the |w| peak).

Byte identity, MEASURED 2026-12-14 (probe of `dtype/shape/sha256` of
every leaf, run once on a checkout of upstream/main 9f3c135222 -- which
has the core use_cond dynamics path but no driver switch, Kessler-bridge
use_cond or q_con carry -- and once on this branch; re-measured
2026-12-15 after the q_con carry): 131/131 leaves
identical, 0 differing.  Covered: hydro/NH x dry/moist
`FV3DuoDynamicsModel` 2 x 900 s at C12 L10 (moist with live q_c/q_r),
the default Kessler bridge on the hydro-moist output, and a 1-day
`ModelDriver` run (dry and Kessler, C12 L5) incl. the checkpoint key set
and every checkpoint array except `_git_sha`.  The
config dumps (`experiment_config_to_dict`, run manifests) are unchanged
too: the appended `dycore.fv3_duo_use_cond` key is written only when ON
(a missing key loads as False).  The yaml_to_experiment goldens are NOT
regenerated here: they already fail on main 9f3c135222 (2/15, stale on
fields this branch does not touch), so folding them in would hide that.

## Cluster oracle run (certification; user-submitted)

One job builds the `-DUSE_COND -DMOIST_CAPPA` fv3_solo, runs the six
decks (hydro/NH x zero-step IC / 1-step / liq_wat-free twin) and scores
the JAX lane with `full_step_oracle_parity.py --use-cond` (both arms):

* core: `scripts/cluster/fv3_native/run_use_cond_oracle.sh` (site-agnostic;
  every path from the environment, fails closed on a missing one, refuses
  a non-GFS-constants or non-nwat=4 run, never overwrites a published deck
  without `FORCE=1`);
* Derecho: `qsub -v ORACLE_SITE_ENV=$HOME/fv3_usecond_oracle.env,ORACLE_REPO_SHA=$(git rev-parse HEAD)
  scripts/cluster/fv3_native/use_cond_oracle.derecho.pbs`;
* Levante: `sbatch --export=ALL,ORACLE_SITE_ENV=$HOME/fv3_usecond_oracle.env,ORACLE_REPO_SHA=$(git rev-parse HEAD)
  scripts/cluster/fv3_native/use_cond_oracle.levante.sbatch`
  (the commit is pinned at submission; the job refuses to run without it);
* Ginsburg: the original `build_use_cond_oracle.sbatch` (decks only).

Before submitting on a new cluster:

1. `rsync` from the Ginsburg pinned archive
   (`/burg-archive/glab/users/pg2328/fv3_oracle_pinned`) to
   `$FV3_ORACLE_ROOT`: the source tree `atmos_cubed_sphere-symmetryclean`
   and the base decks `run_hydro_1step_gfs`, `run_nh_1step_gfs`,
   `run_hydro_zerostep_consv_gfs`, `run_nh_zerostep_moist_gfs` (with their
   `INPUT/`, `RESTART/`, `PROVENANCE`), plus `atmos_drivers` (solo
   `atmos_model.F90`).
2. Build FMS (the release of the Ginsburg `fms-src`) with GFS constants
   and r8: `cmake -DCONSTANTS=GFS -D64BIT=ON -DOPENMP=OFF`, same gfortran +
   MPI + netCDF modules the wrapper loads.
3. Write `$HOME/fv3_usecond_oracle.env` exporting `FV3_SRC FV3_DRV FMS_LIB
   FMS_INC FMS_SRC_INC FV3_ORACLE_ROOT PY OUT_DIR` (`PY` = a python with
   the legoESM deps + netCDF4); check the wrapper's `module load` line
   against `module avail` and its account line.
4. Pin the FV3 source identity (the pinned tree's model/ tools/ driver/
   AND the solo `atmos_model.F90`): on the Ginsburg pinned archive run
   `{ (cd atmos_cubed_sphere-symmetryclean && find -L model tools driver -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum) && (cd atmos_drivers/solo && sha256sum atmos_model.F90); } | sha256sum`
   and export the digest as `EXPECT_FV3_TREE_SHA256` in the env file.
   The job copies those sources ONCE (under its lock) to
   `$FV3_ORACLE_ROOT/src_usecond_copy` and hashes and compiles that copy
   only; it prints its own `fv3_tree_sha256`; without a match it still
   scores but is NOT certified (exit 18).
5. Submit from the legoESM checkout at the PR head (the job re-execs
   itself from a `git archive` export of HEAD and verifies that export
   byte-for-byte; `tests/grids/test_use_cond_oracle_job_snapshot.py`).

Pass = `USE_COND_ORACLE_CERTIFIED_DYNAMICS`: both arms within the FIXED
ceilings (hydro 2e-9 = the vapour moist arm's, NH 3e-6 = the NH arm's;
`MAX_REL_HYDRO`/`MAX_REL_NH` may only tighten them -- a looser value is
report-only and exits 13), and all six scored decks' PROVENANCE name this
job's executable sha256 and the USE_COND defines AND their files match
their CONTENT.sha256 manifests with no extra file (exit 12 otherwise; a
failed publication exits 9 instead of leaving a stale deck to be scored).
Integrity rules of the job: one job per oracle root (flock); the
executable is reused (`SKIP_BUILD=1`) only if its BUILD_MANIFEST matches
the hash of every build input (whole pinned tree, FMS lib + includes,
netCDF includes + libs, compiler id, flags, defines); the FV3 tree,
solo driver and FMS lib/includes are copied once under the lock and only
the copy is hashed and compiled (`FFLAGS_SITE` may not add search
paths); the netCDF prefixes are site modules hashed in place (KNOWN
LIMIT: an in-place netCDF reinstall during the build is not excluded;
the exe hash in every deck's PROVENANCE still pins the binary); path inputs are
made absolute before any `cd`; the job script itself, after a short
prologue (env checks, export), RE-EXECS from a `git archive` export of
the recorded HEAD, so the IC writer, harness, port AND the deck
generation, thresholds and verdict logic are all the recorded commit's
(a dirty checkout cannot change them), inside a fresh per-run directory
`$OUT_DIR/use_cond_oracle_<job>_<time>_<pid>/`, which also receives the
JSON/logs and, LAST, `SCORE_PROVENANCE` (repo sha, exe sha, rc, ceilings,
deck manifest hashes, verdict); a failed provenance write exits 17
without a certificate.

SCOPE of the certificate: the DYCORE lane (`FV3DuoConfig(use_cond=True)`,
hydro + NH, dynamics only -- the decks run no physics).  It does NOT
exercise the Kessler-side thickness/density (fv_compute_p_z port): there
is no Fortran FV3+Kessler oracle; that site is gated by the literal
transcription test (`test_use_cond_thickness_is_fv_compute_p_z_literal`)
and the column water-mass closure test only.  So after a pass: record the
residuals + JSON here; flipping `dycore.fv3_duo_use_cond` on in a Kessler
deck is a SEPARATE reviewed decision that must state this physics-side
gap (and the doc's open condensate gate probes, MOIST_PENDING).  A fail
is a port bug until shown otherwise (localise with `--save-fields`).

## Departure one: hydrostatic last-step close-out

Fortran (this tree AND GFDL main, "use_cond not implemented") closes the
hydrostatic arm with `pt/(1+r_vir q_v)` only, so T leaves each call as
`T(1-q_con)` -- a cooling of `T*q_con` per call.  The port completes it as
the NH arm does: `pt/((1+r_vir q_v)(1-q_con))`, q_con of the remapped tracers.

## KNOWN DIFFERENCE: smoothed moist SIM1 pressure floor (RULE 5)

Owner ruling 2026-12-02 ("yes but only slightly"): the MOIST_CAPPA SIM1
dz back-out floor `max(p_fac*pm, p1+pm)` (nh_utils.F90:1306-1317) is
smoothed; the dry SIM1 keeps its hard floor.

* Form (vote author/codex/GLM A/A/A): `legoesm.core.smooth.max_c1` with
  band `w*pm` above the floor.  Bitwise the Fortran value once `p1+pm`
  clears the floor by more than `w*pm`; exactly the floor at or below
  it; C1 and never below the floor in between (at most `4/27*w*pm`
  under `p1+pm`).
* Field `FV3DuoConfig.sim1_p_floor_width`, default `1e-3` (vote A/A/A),
  `0` = the Fortran hard floor, validated finite in [0, 0.5].  Only the
  NH use_cond lane reads it.  Oracle parity is scored at `0`.
* Measured gap at the default: SIM1 test column, max |dz| change
  2.45e-5 / 1.15e-5 relative in the two columns with a cell in the band,
  0 elsewhere (pe, w untouched).  Energy: the floor is a limiter and
  conserves energy in neither form; the smoothing changes the test
  column's total energy (geopotential + internal; w and so kinetic
  energy untouched) by -7.2e-8 / +2.3e-10 relative, 0 in columns
  without a cell in the band, 0 in the production C12 step.  One 900 s NH use_cond step, C12 L10,
  q_c = 1e-3: 0.0 in every state field (no cell enters the band).

## Gate probes (C12 L10, Kessler slots, ratio / cos; pass = 0.9-1.1, >=0.98)

| arm | vapour | condensate q_c (=q_r) | mixed |
|---|---|---|---|
| hydro, faithful | u,v 0.9999/1.0 | u,v 1.78/0.999 | u .32/.26, v .53/.27 |
| NH, faithful | u 1.00, v 0.99, w 0.95/0.80 | u .66/.99, v .73/.99, w 1.06/.16 | u 1.33/.95 |

Decomposition (diagnostic monkeypatches, not shipped):
* hydro with the condensate-free `peg` replaced by full pressure: all legs 1.000/1.000.
  GFDL's hydrostatic geopk counts the condensate twice ((1-q_con) in pt AND in pkg).
* NH with `peg` -> full pressure AND constant kappa: all legs 1.000/1.000
  (plumbing verified end-to-end).  `peg` alone costs ~0.3 of the loading;
  MOIST_CAPPA alone changes the one-step w response (moist heat capacity
  changes the acoustic adjustment of the not-exactly-balanced IC), w cos 0.2-0.8.
* So the faithful port does NOT pass the gate; MOIST_PENDING entries stay.

## Conservation

* Air mass (global area-weighted delp), C12 L10, 20 x 900 s, q_c = 1e-3:
  relative change 0.0 on all four arms (hydro/NH x use_cond off/on);
  water mass (delp*(q_v+q_c)) <= 1.8e-16.
* Hydrostatic total energy (vapour TE integral) over the same 5 h:
  -2.16e-6 (vapour only) vs -1.94e-6 (use_cond).  NH energy: not measured
  (no NH energy integral is ported).
* Condensate seam flux (DEPARTURE two, vote V5 re-run 2026-12-02): the duo
  Fortran leaves q_con's seam flux (allflux slot 3) un-averaged between
  faces (dyn_core.F90:856), so the in-step condensate mass
  sum(area*delp*q_con) drifts -3.20e-6 relative per call (C12 L10).  The
  port averages it like delp's flux (`fv3_dsw_phase_3d._average_q_con_slot`);
  the same step then closes to round-off (test asserts <= 1e-13).
* q = 0 (use_cond, hydrostatic): bitwise equal to the vapour-only moist
  step.  Since #2761 the vapour-only NH arm with q = 0 is bitwise the dry
  run.  NH use_cond with q = 0 is NOT bitwise to dry (delp 7.6e-11 Pa,
  w 1.2e-12 m/s after one step): cappa(q=0) equals akap bitwise, but the
  MOIST_CAPPA algebra re-associates the same quantities (SIM1 t1g =
  2*dt*dt with gm2 vs gama*2*dt*dt; remap cappa/(1-cappa) vs
  rdgas/(cp-rdgas)), exactly as the Fortran's #ifdef arms do.

## Votes (codex, Inkling local model, author; GLM unavailable this session)

| # | choice | codex | Inkling | author | result |
|---|---|---|---|---|---|
| V1 | hydrostatic close-out: complete with (1-q_con) vs literal Fortran | B | A | A | A (departure) |
| V2 | use_cond default | False | -- | False | False (opt-in) |
| V3 | NH: single flag pairs USE_COND with MOIST_CAPPA | yes | -- | yes | yes |
| V4 | d_sw5 division done in the d_sw2 port (bit-identical) | B | A | A | A |
| V5 | keep q_con seam flux un-averaged (faithful) | A | A | A | A |
| V7 | bridge thickness temperature: Fortran's input T*(1-qd) (B) vs the V1-completed T (A) | B (r7: "reproduce the Fortran geometry input, or approve a 2nd departure") | -- | B | B (faithful geometry; V1 thermodynamics unchanged) |
| V6 | Kessler-bridge q_con on the hydro arm: tracer qd (A, consistent with the V1 close-out) vs carry the Fortran Atm%q_con through the bundle (B) | A (r4) / B (r6) | -- | A, then B | B (CLOSED 2026-12-15: faithful carry, use_cond-only; default bundle/checkpoint byte-identical) |
