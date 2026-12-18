# ICON 2026.10 non-orographic GWD (mo_gwd_wms) -> ifs_wms.py: ForTress rules

Oracle: ICON 7de853356c `src/atm_phy_schemes/mo_gwd_wms.f90` (gwdrag_wms),
`data_gwd.f90` (sugwwms), and the call + post-processing of
`atm_phy_nwp/mo_nwp_gw_interface.f90:234-275`, compiled with gfortran 8.5
`-O0 -ffp-contract=off` (no `-fdefault-real-8`: every real literal in the two
modules is kind-suffixed), called through `oracle_wrapper.f90` (BIND(C)) on
fresh copies; INTENT(IN) arrays checked unchanged.  Shims: `mo_cuparameters`
(lhook off), `mo_nwp_tuning_config` (tune_gfluxlaun 2.5e-3, tune_gcstar 1, set
per call by the wrapper), `mo_atm_phy_nwp_config` (icpl_gwd_prec 0).

Port: the repo's OpenIFS 49r1 WMS port `gravity_wave_drag/ifs_wms.py` (vote G1:
extend, no new module).  The ICON routine is the 49r1 one with the differences
below (code diff of the two sources, comments and kinds stripped); everything
else, including the operation order, is identical, so `wms_drag` serves both.

## Rules (Fortran pattern -> guard -> JAX emission)

| id | ICON construct | guard | emission |
|---|---|---|---|
| G-R1 | `incdim = 20`, `zcimin = 0.25` | static PARAMETER / local constant | `IFSWMSConfig.n_phase_speeds`, `c_min_m_s` -> `_spectrum(n, c_min)` (CPython libm exp, glibc as gfortran) and the critical-speed seed |
| G-R2 | `zfluxlaun = gfluxlaun` (lozpr = F) | icpl_gwd_prec = 0 (ICON default) | `launch_flux_mode = "constant"`: launch flux broadcast, no grid-size factor, no Gaussian |
| G-R3 | `IF (lozpr)` ngauss 1 / 2 / 4 | icpl_gwd_prec > 0 only | NOT PORTED (vote G4); no field selects it |
| G-R4 | `sugwwms` klaunch from `ppref` (> 45000 Pa rule) | same rule as SUGWWMS 49r1 | `wms_launch_level` on the lane's standard pressures (vote G8) |
| G-R5 | `0.125_vp*ddt_u_gwd(:,1)` | static | `top_layer_factor` multiply, before the cap (ICON order) |
| G-R6 | `SIGN(MIN(0.05_vp,ABS(x)),x)` | traced state | `smooth_max_c1(smooth_min_c1(x, cap, w*cap), -cap, w*cap)`, `w = tendency_cap_rel_width` (0.01, votes G5, G14): exact outside the band, exact zero; w = 0 -> `minimum` / `maximum`, bitwise (incl. -0.0) |
| G-R7 | `ptstep = tcall_gwd` | dt_gwd rounded up to a multiple of dt when `MOD > 10 dbl_eps` (mo_atm_phy_nwp_config isModulo / roundToNextMultiple) | `wms_call_interval(dt, call_interval_s)`; lane kernel recomputes on that interval (vote G7) |
| G-R8 | `rd`, `cpd`, `grav` from mo_physical_constants (287.04, 1004.64, 9.80665) | oracle comparison only | passed as `R_d`, `c_pd`, `g` from the oracle's own values; the lane passes the repo's constants (as for ifs_wms) |

The four 49r1 RULE 5 switches (N^2 floor, critical speed, critical level,
saturation, deposition cap; vote V7 of the IFS port) are shared unchanged.

## Not ported / KNOWN DIFFERENCES

1. Frictional heating: ICON NWP applies none; `icon_wms` keeps the repo's
   energy-exact WMS heating (vote G6, B: energy closure over fidelity).
   ICON's dT = 0; the port's dT = -(u du + v dv + dt/2 (du^2 + dv^2))/c_pd.
2. Launch level from standard pressures, not ICON's height-based pref (G8): the
   index can differ by one where the two references straddle 450 hPa.
3. lozpr branches (precipitation / Gaussian launch flux) not ported (G4).
4. SPPT perturbation of the tendencies (itype_stoch_phys 2-4) not ported.
5. RULE 5 smoothing at the default widths (the four 49r1 widths of vote V7 unchanged,
   ICON's cap at 0.01 x 0.05 m/s2): per fixture column, max over the six output arrays of
   |smooth - hard| / max|hard| (`tests/atmosphere/icon_wms_smooth_gaps.json`).  At ICON's
   default arms (1200 / 3600 s, 2.5e-3 Pa): all widths 6.1e-2 (L137), 4.4e-2 (L32),
   1.0e-2 (STRESS), from the critical-speed and saturation widths; N^2 floor 8.6e-10,
   deposition 0 (limiter not binding), cap 0 (not reached).  Synthetic STRESS arm
   (86400 s, 4 Pa): all 0.61 (speed width), deposition 1.4e-2, cap 0 (its 69 capped cells lie
   beyond the band).  The C1 cap (G14) is exact outside |x -+ 0.05| < 2.5e-4 m/s2; the band
   fixture (L137 column 3, 86400 s, 1.09231 Pa; votes G15-G19) puts a pre-cap tendency at
   0.0498999535 m/s2 inside it: cap-width gap 4.5e-4 there (about 2e-5 m/s2), all widths
   4.5e-2 (job 11797789).  The cap's hard limit is oracle-tested (cap mutant 76/78); its
   stored gap and check_grads now run on the band column (no skip).
   Hard limit (every width 0) = ICON bitwise.

## Votes (author / GLM / codex -> majority)

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| G1 | extend ifs_wms.py vs new module | A | A | A | A (extend) |
| G2 | IFSWMSConfig fields (defaults = IFS) + `icon_wms_config()` preset | A | A | A | A |
| G3 | scheme name `icon_wms` in dispatch / validate_strict / run_amip; arm deck `amip_production_icon_wms.yaml` (+ test) | A | A | A | A |
| G4 | lozpr not ported, recorded | A | A | A | A |
| G5 | smooth tendency cap, `tendency_cap_rel_width` 0.01, hard at 0 | A | A | A | A |
| G6 | keep the IFS energy-exact heating for icon_wms (departure) | B | B | B | B |
| G7 | recompute every `call_interval_s` (ICON dt_gwd 1200 s), passed as ptstep | A | A | A | A |
| G8 | launch level from the lane's standard pressures | A | A | A | A |
| G9 | compiled ICON oracle, hard form bitwise in x64; IFS outputs preserved | A | A | A | A |

| G10 | fixtures: four (ptstep, flux) arms incl. a synthetic STRESS arm; superadiabatic layer near 200 hPa in the STRESS group | A | A | A | A |
| G11 | a switch still at zero gap is reported UNCOVERED, not iterated | A | A | A | A |
| G12 | banked fixtures here, gaps json + tests in tests/atmosphere/ | A | A | A | A |
| G13 | STRESS arm launch flux 1.0 -> 4.0 Pa (1.0 Pa left the cap unreached, max 0.0457 m/s2) | A | A | A | A |
| G15 | cap-band fixture: one single-column fixture = an existing L137 column at 86400 s, launch flux f* bisected on the hard port (B whole new arm; C scale winds) | A | A | A | A |
| G16 | target pre-cap |x| = 0.05 - 1e-4 (inside band, below the cap) (B 0.05; C 0.05 + 1e-4) | A | A | A | A |
| G17 | column = the L137 column of 2-4 with the smallest f* (col 3) | A | A | A | A |
| G18 | bisection stop |peak - target| < 1e-7 m/s2, bracket [1, 4] Pa, <= 60 halvings | A | A | A | A |
| G19 | f* rounded to 6 significant digits, landed value re-measured in band (A full float64) | B | B | B | B |
| G14 | tendency cap form (codex review 1): A keep `smooth_clamp` (logaddexp; zero maps to ~2e-47 m/s2 at the default, ~3e-3 at width 0.5); B the repo's C1 band forms (exact zero, bitwise away from the cap, as the other ICON ports' limiters), gaps re-measured | A | B | B (review 1 recommendation) | B |

G3 detail: the arm deck composes `mcfarlane+icon_wms`, as `amip_ifs49r1.yaml`
composes `mcfarlane+ifs_wms` (production's orographic member kept).

## Evidence (job 11797789, worktree ff643d4601; banked/manifest.txt)

Band fixture search: `compare_port.py --band-flux` (job 11797783): columns 0-1 never bracket
the target (pre-cap ~1e-17); f* 1.3058 / 1.0923 / 1.1627 Pa for columns 2 / 3 / 4; column 3
at 1.09231 Pa gives 0.049899953510139664 m/s2, and the oracle's banked value is the same
double.  The 12 earlier fixtures re-ran byte-identical arrays.
Codex vote log: `/burg/glab/users/pg2328/_icon_oracle_build/gwd_band/codex_vote.txt`.
Non-vacuity (job 11797803, throwaway worktree at 718a4617cb): the cap replaced by a hard
`jnp.clip` that ignores its width fails both band tests, the stored gap (line 112) and the
gradient-differs-from-hard check (line 144). Tests at 718a4617cb (job 11797799): contracts +
icon_wms oracle + param-spec 273 passed, 0 skipped.

- Oracle vs coverage build: 91/91 output arrays bitwise (13 fixtures x 7 outputs).
- A, hard port vs oracle (XLA SSE4_2, no algsimp, jit, x64): 78/78 arrays bitwise
  (raw tendencies, both fluxes, post-processed tendencies), launch level = ICON's klaunch
  on all 13 fixtures.  No libm hooks needed: the hard path's exp/cos/sin run in CPython's
  math module (glibc), as in gfortran.
- C, mutants: `nc` (21 phase speeds) 0/78 bitwise; `cap` (cap removed) 76/78 bitwise
  (exit 4: two post-processed tendency arrays of the 4 Pa / 86400 s arm differ; 69 oracle
  cells sit at |0.05|, none in the STRESS column group, whose raw maxima are top-layer and
  fall to 0.025 after the x0.125).
- Coverage (gcov, banked/coverage.txt): every line ICON's settings can reach is executed.
  UNCOVERED by configuration: nslope -1 / 0 launch spectra, gptwo = 3 saturation,
  the lozpr branches (ngauss 1 / 2 / 4), sugwwms's icpl_gwd_prec > 0 and ksmax
  branches, dr_hook.  Traced-state MAX/MIN: N^2 floor and deposition cap: nonzero gaps above (aggregate evidence,
  they include the shared ZCRT fallback; no separate activation count);
  the tendency cap's hard clip is reached (69 cells) and its C1 band by the band fixture.

Per-width gaps: switching any one of the four 49r1 widths on also leaves the port's shared
hard branch (`hard` = those four widths 0: the ZCRT eps fallback of vote V7), so their
per-width gaps and gradients are aggregate evidence including that fallback; the `all_default` row is the production setting.  The lane kernel still
requires the cell area for `icon_wms` though ICON's constant launch flux never reads it
(the MPAS lane supplies it; not changed).

Recorded, not changed (codex review 2): `tendency_cap_rel_width` is not range-checked; above 2
the two C1 bands overlap and zero maps off zero (codex estimate, not measured: 1.7e-3 m/s2 at 4; the default 0.01 is
exact). The factory test checks retention for the standalone schemes only, as for ifs_wms.
The standalone comparators accept a matching subset: the pytest gate requires 72/72, while
the oracle job only logs the build comparison count (84/84 observed, job 11794635) and gates
on exit status; the cap mutant is gated on exit 4, not on WHERE it differs (observed: the two
post-processed arrays of the 4 Pa arm); no dedicated cap-knee, signed-zero or factor/cap
order unit test (the 72/72 hard match covers the 69 capped cells and the top layer), and no
1800 s `ptstep` check through the production composite (the factory test checks 1200 s at
300 s standalone). These are "no test". The one test that skipped at 866f1b9ef7-e25608b54c,
`test_gradient_at_the_default[tendency_cap_rel_width]` (no fixture in the cap's C1 band), now
runs on the band fixture. Also recorded: ctypes `restype` and input-shape checks, the STRESS layer
index and raw-N^2 assertions in run_oracle.py; IFS-worded error messages in the lane kernel.

## Review record

- Round 1 (head 36e9e55eed / 6efc909fdd): GLM FIX: composite of both WMS schemes (already
  refused; test added), heating from capped tendencies (it is: `wms_heating(du, dv)`),
  `floor(a/b+1)` (ICON's own form, kept), mutant wording. Codex FIX: deck interval resolves
  to 1800 s (documented), per-width hard-branch confound (documented; all-default gradient
  test added), cap form (vote G14), factory test for `icon_wms` / `mcfarlane+icon_wms`
  (added), exact 72/72 count in the hard test, IFS interval asserted on fixed values,
  bitwise claim scoped to the fixture kernel. Not changed: ctypes shape checks and the
  area requirement (LOW).
- Round 2 (head 2b817d7c21): GLM SHIP (round 3, after the lane heating test). Codex FIX:
  cap-width range, composite retention, comparator subsets (recorded above); heating test
  made sign-exact; contract and coverage wording scoped.
- Round 3 (head 7f30db191d): GLM SHIP. Codex FIX: mutant localisation and the job's 84/84
  gate (record corrected, deferred), contract wording (both components), aggregate-gap wording.
- Round 4 (head 866f1b9ef7, review of the fix diff 7f30db191d..866f1b9ef7): **codex SHIP**
  (log /burg/glab/users/pg2328/_icon_oracle_build/gwd_review/codex_r4_out.txt), **GLM SHIP** (MCP reply transcribed to /burg/glab/users/pg2328/_icon_oracle_build/glm_final_review_866f1b9ef7_f344149b98.txt; GLM's
  previous SHIPs: rounds 3 at 2b817d7c21 and the 7f30db191d confirmation). Tests at
  866f1b9ef7: test_icon_wms_oracle.py 22 passed, 1 skipped; contract / param-spec ratchets
  pass (job 11795124, 272 passed, 1 skipped).
- Round 5 (head ee1874269c): GLM, asked directly by the coordinator on 7f30db191d..866f1b9ef7,
  gave FIX: the contract's unqualified "conserves": ["momentum"] does not hold for icon_wms's
  tendencies against its returned fluxes. ee1874269c qualifies it in sign_convention (the gate
  admits only a list for "conserves" and rejects extra keys) and names the one skipped test.
  Diff reviewed: **GLM SHIP** (MCP, no log kept; non-blocking: optionally repeat the caveat at
  the icon_wms entry point), **codex SHIP** (`/burg/glab/users/pg2328/_icon_oracle_build/gwd_review/codex_r5_out.txt`).
  Tests at ee1874269c: contracts + icon_wms oracle + param-spec 272 passed, 1 skipped (job
  11797140).
- Round 6 (cap-band fixture, coordinator decision 2026-12-17): fix diff e25608b54c..7a462377cc
  reviewed once each: **GLM SHIP** (MCP, no log; note: the -0.05 side of the band is not
  exercised), **codex SHIP** (`/burg/glab/users/pg2328/_icon_oracle_build/gwd_band/codex_review.txt`).
  Later commits change only this record.

## ICON Cariolle ozone (aes_cariolle_ozone): dropped

User decision 2026-12-17 (via the coordinator): ICON's Cariolle scheme is not ported; the
repo's IFS Cariolle is used. The 7 tracker entries keep every flag false with the note
"dropped by user 2026-12-17; repo IFS Cariolle is used".
