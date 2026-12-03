# FV3 duo: `-DUSE_COND` condensate loading (work/fv3-use-cond)

Opt-in port of FV3's condensate loading into the JAX duo dycore.
`FV3DuoConfig(moist=True, use_cond=True, cond_nwat=3|5|6)`; default OFF.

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
  2 steps, C12 L10, vs upstream/main eaa8084f9a).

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

Not USE_COND (GAS_HYDRO_P, dead code that references an undefined `du`):
the `(1-q_con)` factors in nh_p_grad/split_p_grad (dyn_core.F90:2204-2330).
Nested/regional BC sites, fast_sat_adj and inline MP are outside the duo lane.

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
