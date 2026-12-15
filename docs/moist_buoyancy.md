# Moisture in buoyancy — dycore audit and fixes (2026-12-01)

User rule (project-wide): **moisture always enters buoyancy** in every dycore,
hydrostatic and nonhydrostatic — virtual / density temperature (or moist
`theta_m` / moist EOS), plus condensate loading where the reference carries it,
in the PGF, buoyancy, geopotential and EOS, faithful to each core's reference.
A dynamics path that keeps moisture passive is a bug.  Correctness fix: on by
default.

Branch `work/moist-buoyancy` (base `upstream/main` 635112fa93).  ICON-NH
(PR #2754, already compliant) and SPEEDY (PR #2755) are handled elsewhere and
not touched here.  Ocean and shallow-water cores: out of scope.

## Audit (read off the code, before this branch)

| core | before | reference treatment | verdict before | after |
|---|---|---|---|---|
| spectral PE (`spectral_pe`, production Gaussian) | dry `T` in Phi, PGF `R_d T grad ln p`, `kappa T omega/p`; `p_s` total | CAM-EUL (Collins et al. 2004, TN-464 eqs. 3.5, 3.8-3.9, 3.14): `T_v` in Phi, PGF and conversion (+ the rule's condensate loading) | VIOLATION | **fixed** (density temperature `T_rho`) |
| spectral column wrapper | runs the spectral PE impl | as core | inherits | fixed via core |
| lat-lon C-grid PE, default `as83` | dry `theta` in AS83 Phi / PGF `c_p theta_f grad pi` | CAM-FV-like: `T_v` / `theta_v` (+ loading) | VIOLATION | **fixed** (`theta_rho` + energy-exact moist conversion) |
| lat-lon PE `sb81_theta`, `legacy` | dry `T` | CAM: `T_v` (+ loading) | VIOLATION | **fixed** (`T_rho`) |
| lat-lon column wrapper | runs the core impl | as core | inherits | fixed via core |
| MPAS PE, default `legacy` (+ `sb81_theta`, `as83`, `ppm` T lane) | dry `T` (ppm remaps `T_v` but returns the dry `kappa T F/p`: measured wet-dry = 1e-18 at constant q) | CAM-like `T_v` | VIOLATION | **fixed** |
| MPAS NH (`compressible_euler_mpas`) | EOS `pi(rho_d theta)`, PGF `c_p theta grad pi`, buoyancy `g theta'/theta_0`; tracers passive | MPAS (Skamarock et al. 2012, eqs. 2-5): EOS on `theta_m = theta(1+R_v/R_d q_v)`, PGF `-c_p theta_m/(1+q_t) grad pi` | VIOLATION | **fixed** (`theta_m`, `1+q_t` loading) |
| spectral NH (`spectral_nh`) | dry EOS / PGF / buoyancy; rho is the TOTAL density (its moist ICs weight `J rho q` with the total rho) | moist EOS `p = rho R_d T_rho` | VIOLATION | **fixed** (`theta_rho` in EOS, PGF, buoyancy) |
| FV3 duo hydrostatic / NH | `theta_v` via `zvir` when `FV3DuoConfig.moist` (default `False`; the factory sets `True` with moist physics); NO condensate loading (no `q_con`: USE_COND not in the pinned build); NH zero-water moist arm != dry arm at 1e-11 (moist arm recomputes `pkz`) | FV3 `moist_phys=.true.` + `USE_COND` `q_con` | PARTIAL (vapour only; gate fails the condensate legs) | **NOT fixed** — open item 1 |
| FV3 duo column wrapper | factory `moist=True` with physics | FV3 | compliant | unchanged |
| plane compressible (CRM/LES) + halo + spectral-plane wrapper + column LES | dry EOS/PGF; SAM-style anelastic buoyancy add-on `g(eps_v q_v' - q_cond')` (slots 1-5), ON by default (`moist_buoyancy`, `acoustic_moist_buoyancy`) | SAM: `b = g(T'/T0 + 0.61 q_v' - q_n' - q_p')` | compliant (SAM form) | unchanged — open item 3 |
| spectral LES (Boussinesq) | `theta_v` buoyancy only if `moist=True` (default `False`: water passive when carried); loading `q_c + q_r` only | Boussinesq `theta_v` with all condensate | VIOLATION (passive default) | **fixed** (`moist=None` auto; all condensate slots) |
| pseudo-incompressible plane (LEX) | `theta_rho = theta(1+q_v/eps)/(1+q_v)` only if `moist=True` (default `False`) | LEX `theta_rho` | VIOLATION (passive default; no condensate) | **fixed** (`moist=None` auto; `1+q_t`) |
| CRM (`crm/`) | no dynamics of its own (setup / fixers / reductions) | — | n/a | — |
| tracer-transport, ML emulators, SCM drivers | no dynamics | — | n/a | — |

## Fixes

* **Hydrostatic cores use the density temperature** `T_rho = T (1 +
  (R_v/R_d - 1) q_v - q_cond)` (shared `thermo.density_temperature` via
  `primitive_eq_generic.moist_density_temperature`; water species are mass
  fractions of the moist air, `p_s` total: exact).  Below, "`T_v`" means
  this `T_rho`.
* **Spectral PE** — `T_v` in the SB81 geopotential, the PGF
  (`T_v - T_ref` on sigma, `T_v` on hybrid) and `kappa T_v omega/p` +
  `kappa T_v v.grad ln p`.  The semi-implicit linear operator keeps `T_ref`
  (the moist difference is in the explicit residual, as CAM-EUL).
* **Shared hydrostatic core** (`primitive_eq_generic`, lat-lon + MPAS):
  `sb81_theta` — `T_v` in Phi, PGF, `kappa T_v omega_ps/p`,
  `kappa T_v v.grad L`, plus `kappa (T_v-T) F/p` for the vertical part held
  inside the theta-form transport (`theta_form_vertical_conversion`).
  `as83` / `as83_logmean` — Phi and PGF on `theta_v = T_v/pi`; the moist
  conversion is the `delta = theta_v - theta` part of each AS83 energy pair:
  horizontal `div(X pi_bar) - pi div(X)` (`X = F_f delta_f`, summation by
  parts against the face PGF), interface work `F delta_{k+1/2}(pi_{k+1}-pi_k)`
  split at `P_{k+1/2}` (codex r1), and `delta dpi/dp_s dp_s/dt`.  The moving
  lid work (sigma) and the lat-lon energy fixer's lid window use `T_v`.
* **Lat-lon legacy, MPAS legacy** — same `T_v` substitutions; MPAS `ppm`
  lane gets the moist vertical conversion through the conservative pair.
* **MPAS NH** — shared `compressible_euler.moist_theta_factors(density="dry")`
  (+ `thermo.modified_moist_potential_temperature`): `pi` from
  `rho_d theta_m`, PGF coefficient `theta_m/(1+q_t)` (horizontal and
  vertical), acoustic buoyancy `g(theta' + theta_m/(1+q_t) - theta)/theta_0`.
* **Spectral NH** — same helper, `density="total"` (this core's rho is the
  moist density): `theta_eos = theta_pgf = theta_rho`.
  Water slots are explicit config (`water_vapour_slot=0`,
  `condensate_slots=(1..5)`, the microphysics layout; `None` declares
  passive dyes).  Dry `theta` stays prognostic (`theta_m` diagnosed).
* **Spectral LES** — `moist=None` default: moist whenever water tracers are
  carried; `theta_v` loads all condensate slots carried.  An explicit `moist=False` declares carried tracers passive (vote V-c);
  `moist=None` with water and no buoyancy is refused.
* **Pseudo-incompressible** — `moist=None` default (moist iff
  `n_tracers >= 1`); `theta_rho` denominator `1 + q_t`.  `moist=False` = passive tracers.
* **NH physics** — MPAS-NH microphysics and radiation, and the matrix
  Kessler callback (MPAS-NH and spectral NH tc3), take `p` and
  `T = theta pi` from the same moist EOS as the dynamics (vote V-a); with
  the dry EOS they sat 3 % / 2.7 K low at `q_v = 0.014`.

## Votes (detail choices; codex + author, majority)

| # | choice | codex | author | result |
|---|---|---|---|---|
| D1 | dry `c_p` in the conversion (CAM-EUL tech note has `c_p*`) — model energy, physics MSE and fixers are `c_pd T`; energy identity exact | A (keep dry) | A | dry `c_p` |
| D2 | vapour-only `T_v` in the CAM-like hydrostatic cores (CAM-EUL/FV carry no loading) | A | A | superseded by D2' |
| D2' | condensate loading (`T_rho`) in the hydrostatic cores (user rule + strict gate) | A | A | loading |
| W1 | pseudo-incompressible `theta_rho` denominator `1 + q_t` (LEX eq. 3 has condensate) | A | A | adopted |
| F1 | FV3 `moist` default: keep `False` (A) / flip to `moist_phys=.true.` with the IC choice split (B) | B | A | split vote; no change in this branch (FV3 not touched) — open item 1 |
| F2 | FV3 `q_con` loading: dedicated port with a USE_COND oracle build (A) / now without oracle (B) | A | A | deferred |
| P1 | plane compressible core's SAM-form anelastic buoyancy add-on is compliant | A | A | compliant |
| D3 | AS83 moist conversion as the `delta` part of each energy pair | consistent (after the `P_half` split) | yes | adopted |
| D4 | theta-form minus plain advection on `T_v - T` for the vertical conversion | yes | yes | adopted |
| D5 | MPAS ppm: add the moist vertical conversion (measured missing) | withheld r1 → supports column result r3 | add | added; local stratified-q ppm behaviour pre-existing (open item 2) |
| V1 | NH water layout ON by default, `None` = passive | A | A | ON |
| N1 | diagnose `theta_m` from prognostic dry `theta` (MPAS prognoses `rho_d theta_m`) | faithful in the continuum; different discretisation | yes | adopted, recorded |

Review round 2026-12-02 (author + codex + GLM, majority of three):

| # | choice | author | codex | GLM | result |
|---|---|---|---|---|---|
| V-a | NH physics (MPAS-NH microphysics + radiation, matrix Kessler callback) read the dycore's moist EOS now (A) / follow-up (B) / revert NH moist EOS (C) | A | A | (confirmed defect) | A: fixed |
| V-b | P3 rime slots (`q_s` = rime mass inside `q_i`, `q_g` = rime volume) counted as condensate: scheme declares its condensate-mass species (A) / special-case P3 (B) / record, fix later (C) | C | A | A | A — pending user scope ruling (also changes the water budgets) |
| V-c | LES refusal scope: refuse any carried tracers off-buoyancy (A) / explicit `moist=False` = passive allowed, refuse only `moist=None` without buoyancy (B) / no refusals (C) | A | B | B | B |
| V-d | NH physics uses the standard water slots (A, the physics already hard-codes them) / thread the dycore slot config (B) | A | A | B | A |

## Strict gate probes (work/dycore-gate-moist `moist_buoyancy_probes`, run against this branch)

Ratio / cos of the moist response vs the dry-equivalent response (pass:
0.9-1.1, cos >= 0.98); every core zero-water bitwise = dry configuration.

| core | vapour | condensate legs | mixed | zero-water bitwise |
|---|---|---|---|---|
| spectral PE | 1.0000 / 1.0000 | q_c..q_g 1.0000 / 1.0000 | 1.0000 | yes |
| lat-lon PE | 1.0000 | 1.0000 | 1.0000 | yes |
| MPAS PE | 1.0000 | 1.0000 | 1.0000 | yes |
| spectral NH | div 1.0009, w 0.9979 / 0.9999 | 1.001 / 0.9979 | 1.0023 / 0.9976 | yes |
| MPAS NH | u 1.0002, w 0.9996 | w 0.9978 / 0.9997 | 1.0002 / 0.9996 | yes |
| plane / plane spectral | 1.0032 | 1.0032 | 1.0037 | yes |
| FV3 hydrostatic | 0.9999 | 0 (no q_con) | 1.88 / cos 0.78 | yes |
| FV3 NH | 0.9999 | 0 (no q_con) | u 1.88, w -0.27 | NO (1e-11, pkz) |

## Evidence (fp64)

* **q = 0 bitwise**: 102 output arrays (lat-lon 4 forms x sigma/hybrid,
  MPAS PE legacy/sb81/as83, one MPAS NH step) and 20 spectral NH arrays (2
  steps, explicit + semi-implicit acoustics) and 16 spectral PE tendency
  arrays: dry (no tracer) and zero-water runs are bitwise equal to the
  pre-change code.
* **Moist response** (each test fails on the pre-change code): spectral PE
  `d(div)/dt` = `-lap(dPhi)` of the SB81 `T_v` increment and
  `dT/dt` = `kappa (T_v-T) omega/p`; lat-lon (sb81, legacy, as83) and MPAS
  (legacy, sb81) momentum = `-grad(dPhi)`; MPAS NH and spectral NH
  equal-p, equal-T moist column `dw/dt = g((1+q_v R_v/R_d)/(1+q_t) - 1)`
  (vapour lifts 0.055 m/s^2 at q_v = 15 g/kg, condensate 4 g/kg cuts it to
  0.016); LES defaults moist with water carried.
* **Energy**: AS83 moist semi-discrete `dE/dt` = 2e-13 (lat-lon hybrid),
  1e-13 (logmean), 3.6e-13 (sigma, with the moist lid work), 1e-14 (MPAS) of
  the gross work; dropping any one of the three moist pairs fails the test.
* **Mass**: dry-mass continuity untouched in every core (NH: dry `rho'`;
  hydrostatic: total `p_s`, water re-weighting unchanged).

## Quick matrix before / after (fp64, `--quick`, field-level compare of every case's snapshots)

| grid | cases | before | after | changed cases |
|---|---|---|---|---|
| spectral | 26 | 26 PASS | 26 PASS | NH tc3 (moist squall line): max w 0.019 -> 0.073 m/s; NH tc1 / tc2 (dry, one zero tracer slot) differ at round-off (2.7e-11 / 1.6e-13 relative, a recompiled graph); 23 bitwise |
| lat-lon | 23 | 23 PASS | 23 PASS | none: all 23 bitwise (no lat-lon matrix case carries water; the matrix "amip" row is the dry Held-Suarez lane) |
| icosahedral | 26 | 26 PASS | 26 PASS | NH tc3: max w 7.12 -> 8.12 m/s; 25 bitwise |
| cubed sphere | — | not rerun | — | FV3 untouched |

The moist changes are the expected sign: TC3's humid boundary layer is now
buoyant (vapour lightens it; the ICs are balanced on the dry reference), so
the squall-line updraft strengthens.  Mass drift unchanged (round-off).

## Tests

All new tests pass and fail on the pre-change code.  Existing suites on the
touched cores: 12 failures on the final tree, 11 identical on the
pre-change tree (pre-existing); the 12th (MPAS positivity test assuming a
column at rest with nonuniform `q_v` and uniform `T`) is a premise change,
fixed by a virtually isothermal rest state.  LES suites: two fixtures that
carried water passively updated; `les_suite/test_scm_runner.py` moist
failures (4) and `test_run_rce_mpi_long_driver_defaults` (3) +
`test_run_rcemip_long_cross_grid_moist_smoke[cubed_sphere]` are
pre-existing.

## Open items

1. **FV3 duo (not fixed here)** — (a) condensate loading needs the FV3
   `USE_COND` path: `q_con` from `moist_cp` (`nwat` species), `pt` built
   as `T(1+dp1)(1-q_con)/pkz` (fv_dynamics.F90:402), the partial pressure
   `peg` in `geopk` (dyn_core.F90:2748) and the Riemann solvers
   (nh_utils.F90), the `(1-q_con)` PGF factors (dyn_core.F90:2205-2330),
   the `q_con` remap (fv_mapz.F90) — 82 `#ifdef USE_COND` sites, usually
   with `MOIST_CAPPA`; the JAX twin is certified against a build WITHOUT
   USE_COND, so this needs a USE_COND oracle build (vote F2).  (b) NH
   zero-water moist arm differs from the dry arm by 6.4e-11 Pa (delp):
   the moist arm recomputes `pkz` from the state each call
   (fv_dynamics.F90:299-322, as Fortran does on BOTH NH arms) while the
   dry arm keeps the carried `pkz`.  (c) `moist` default `False` (also
   selects the dry DCMIP16 IC); FV3's `moist_phys` default is `.true.`.
2. **MPAS ppm** (opt-in; production uses `sb`) — its `T_v` remap with
   stratified `q_v` differs locally from the `sb` lane by up to 7.6e-5 K/s
   before and after this change (pre-existing).
3. **Plane compressible core** — buoyancy is the SAM-style anelastic add-on
   on a dry EOS/PGF; `acoustic_moist_global_mean=False` makes the horizontal
   mean rank-local under MPI.
4. NH acoustic loops hold the stage water fixed (standard split-explicit);
   the spectral NH semi-implicit tridiagonal bands stay dry (moist forcing in
   the explicit RHS).  No finite-step moist acoustic-mode check yet.
5. A passive dye in an NH core's slot 0 is now buoyant unless the run sets
   `water_vapour_slot=None`.
6. Spectral NH water convention: the probe and the ICs use total-density
   mass fractions; the TC3 IC fills `q_v` from a saturation MIXING ratio
   (codex r5 MEDIUM: verify the IC / physics interfaces).
7. **P3 rime slots** (vote V-b A, not implemented): P3 stores rime mass
   (already inside `q_i`) in `q_s` and rime volume in `q_g`; the dycores'
   `T_rho` and the repo's water-mass budgets sum both as condensate.
