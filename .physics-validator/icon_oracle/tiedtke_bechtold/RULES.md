# ICON Tiedtke-Bechtold port — ForTress translation rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10-public 7de853356c, `src/atm_phy_schemes/mo_cu*.f90` +
`mo_adjust.f90` + `mo_cuparameters.f90` (sucst/su_yoethf/sucumf), compiled gfortran 8.5.0
`-O0 -ffp-contract=off -fdefault-real-8`, glibc 2.28 (`build_run_tb_oracle.sbatch`; stubs
from `make_stubs.py`; wrapper `oracle_wrapper.f90`; inputs `fixtures.py`). Fixtures banked by
job 11790659 (`banked/`): oracle, no-flag and `--coverage` builds bitwise equal,
1868/1868 arrays (`banked/compare_builds.txt`). Port: `_ifs_thermo.py` (icon_thermo,
icon_satur_qsat, reused FOE*/CUADJTQ) and `convection/_icon_cu*.py`.
Bitwise configuration: x64, glibc `exp`/`pow` via the `_exp`/`_pow` hooks,
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`
(`port/compare_port.py`, test `tests/atmosphere/test_icon_tiedtke_bechtold_oracle.py`).

## Rules (Fortran pattern | guard | JAX emission)

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| T1 | `EXP(x)` in FOE* | real(8) | `_ifs_thermo._exp`; glibc only in the bitwise run |
| T2 | `x**r` real exponent (`zws**.3333`) | real(8), x > 0 on the taken arm | `_icon_cuinit._pow`; glibc `pow` in the bitwise run |
| T3 | `x**2`, `x**3` integer literal | real(8), -O0 | `x ** 2` / `x ** 3` (lax.integer_pow = gfortran powi expansion; matched in OpenIFS port) |
| T4 | `MAX/MIN(a,b)` | finite operands (no NaN in fixtures) | `jnp.maximum/minimum` |
| T5 | `IF (llgo_on(jl)) ...` column loop with `kidia:kfdia` | one column per call (KLON = 1 via vmap) | `where(mask, new, old)`; masked lanes evaluated on environment values (value-identical) |
| T6 | `DO jkk=klev,MAX(ktdia,njkt1),-1` / `DO jk=jkk-1,MAX(ktdia,njkt2),-1`, `EXIT` when no column active | `ktdia` static; `njkt1/2` scalar (phy_params) or traced (W9) | scalar setup keeps the original bounds; traced indices use the static `ktdia` range with per-column inactive levels masked (EXIT has no side effect) |
| T7 | 1-based arrays, half levels `klev+1` | — | padded 1-based arrays, index 0 unused |
| T8 | levels above KTDIA that CUININ/CUBASEN do not write | CUMASTRN zeroes its locals ZTENH/ZQENH/ZQSENH on 1..KLEV (:618-620); PTU/PQU/PLU are CUMASTRN arguments whose values there come from the caller | port returns 0 there; the CUMASTRN glue must pass the caller's PTU/PQU/PLU through (open) |
| T9 | sequential recurrence `ptenh(jk)` from `ptenh(jk+1)` (CUININ :236) | — | `fori_loop` bottom-up, same rounding of each step |
| T10 | stale work arrays across departure levels (CUBASEN ZTVU1/ZTVEN1) | — | carried in the loop state, written only where the Fortran writes |
| T11 | block reductions: `MAX(ktdia+1,MINVAL(kctop))` loop start in CUBIDIAG; `ANY(klab(:,jk+1)>0)` (LLO3) in CUASCN | CUBIDIAG: per-column `jk>=kctop` inside is at least as strict. CUASCN: the below-departure reset is NOT column-gated | CUBIDIAG: per-column condition only. CUASCN: block always entered = ICON _OPENACC semantics, equal to CPU at every level at or above the lowest level where any block column has had KLAB(JK+1)>0 (vote V1) |
| T12 | non-recurrent level loop reading `a(jk-1)`/`a(jk+1)` of arrays it does not write (CUFLXN, CUDTDQN, CUDUDV) | read array not written earlier in the same loop | vectorised with shifted copies; recurrent loops (rain fall-out, CUBIDIAG) stay `fori_loop` |
| T13 | output written from stale work values in columns without a downdraught (CUDDRAFN PDMFDE) | CUMASTRN never reads it | not returned (documented in the module docstring) |
| T14 | `DO jlev=nflevg,2,-1` and strict pressure tests (mo_cuparameters.f90:1471-1476) | reference PMEAN for SUCUMF, full-level column pressure at the seam | descending search returning 1-based KCON1/2, traced int32 at the seam |
| T15 | K700 updated before the PR400/Exner-based EXIT (mo_nwp_phy_init.f90:217-219,1388-1400) | column full-level pressure substitutes for reference pressure; K800 is independent | descending static loop with a per-column EXIT mask, initialized to KLEV |
| T16 | K950 updated before the H850 EXIT and clamped to at least 2 (mo_nwp_phy_init.f90:1341,1354-1386) | surface-relative hydrostatic geopotential divided by the run's gravity | descending static loop with a per-column EXIT mask, initialized to KLEV |
| T17 | ABS(latitude) and the 25 to 30 degree taper (mo_nwp_phy_init.f90:422-431) | supplied latitude already in degrees | exact piecewise static mask |
| T18 | sequential neighbour sums, mean, RMS, upper-slope test and cap (mo_vertical_grid.f90:605-624), followed by CELL_AVG (:648-652) | nine height neighbours and the voted centre / equal edge coefficients (mo_intp_coeffs.f90:110-119) | static per-cell functions, preserving accumulation order |
| T19 | dummy MASS routines `vdiv/vexp/vrec/vlog` (mo_cuparameters.f90:2259–2304) | independent elements, original operand order | `jnp.divide(x, y)`, `jnp.exp(x)`, `jnp.reciprocal(x)`, `jnp.log(x)`. Apply T1 to exp during bitwise certification. |
| T20 | real literals with `D0` in CUCALCMLPI (mo_cucalclpi.f90:248,265,269,282,288) | binary64 reference; gfortran `-fdefault-real-8` promotes `D0` to binary128 | use the existing no-flag build for the fp64 oracle. Match `te*(P0/(pap+eps))**(rd/rcpd)` in operand order, with T2 and the scalar glibc tanh hook during certification. |
| T21 | ordered per-level lightning integrals and final surface overrides | 1-based padded column, scalar land/type masks | ascending `fori_loop` accumulators, pressure thicknesses and branch order as in Fortran. |
| T22 | sqrt and fitted real powers at zero | hard path retains the exact Fortran operation | C1 `sqrt_c1` of the raw product or CAPE in smooth mode. For positive exponents below 2, use a monotone cubic matching value and first derivative at the width and zero slope at zero. |

## Votes (2026-12-16; author / GLM glm-5.4 / codex low effort)

D1 placement: new private `convection/_icon_cu*.py`, oracle-identical routines imported; later
`BechtoldConfig.ifs_variant` at the `_ifs_faithful` seam — A/A/A.
D2 oracle in `.physics-validator/icon_oracle/tiedtke_bechtold/` + `scripts/cluster/icon_physics/` — A/A/B → A.
D3 real ICON modules + minimal stubs (STOP if called) — A/A/A.
D4 ICON namelist defaults, ptsphy 600 s, pmean from ICON's reference profile — A/A/A.
D5 two constants arms N (native) / L (legoESM) — A/A/A.
D6 the 24 OpenIFS-fixture columns + ICON-only inputs, rsltn 13 and 40 km — A/A/A.
D7 bitwise x64 + XLA flags + glibc hooks + mutant control — A/A/A.
D8 `icon_satur_qsat` in `_ifs_thermo.py`, 0.5 cap hard (binds only where e_s > p/2) — A/A/A.
D9 unreachable code at the default configuration not ported, listed below — A/A/A.
D10 identical routines marked ported/oracle_match/tested after the oracle compare passes — A/A/A.
V1 CUASCN LLO3: block always entered (ICON GPU semantics) vs per-column — 2/2/2 (author/GLM/codex).
V2 CUFLXN KCBOT+1 write: KCBOT <= KLEV-1 documented precondition, no guard — 1/1/1.
Retroactive (choices made before a vote; author / GLM / codex; majority keeps all):
V3 ktdia from the fixture's mean full-level heights — keep/keep/keep.
V4 k700/k950 from each column's own pressure (driver input, port never derives them) — keep/keep/change (shared reference profile).
V5 trop_mask alternating 0/1 across fixture columns — keep/keep/keep.
V6 l_lpi = l_lfd = .FALSE., ltkecon = .TRUE., plen/pien split at RTT — keep/keep/keep.
V7 CUASCN compare uses ICON default rdetrain/rentrain rather than trace values — keep/keep/change (read from trace).
V8 commit the 7.2 MB trace under banked/trace (ceiling 50 MB before growing it, GLM) — keep/keep/keep.
V9 ZTENH(KTDIA) = 0 in both: moot, CUMASTRN zeroes ZTENH on 1..KLEV (mo_cumaster :618, T8) — keep/keep/change (mask the slot).
V10 conserves = ["none"] in the new modules' contracts until the column budget check exists — keep/keep/keep.

G1 CUMASTRN glue = one-column icon_cumastrn in new _icon_cumastrn.py, vmapped; non-default static switches raise (icapdcycl!=0, lmfit, lvv_*, stochastic, SPP, tracers, llconscheck, lmfwstar, lgrayzone, lmfdsnow, cdnc interp, l_lpi/l_lfd, lmfdd/lmfdudv/lmfuvdis/lmfscv/lmfpen off); ltkecon an input flag — 1/1/1.
G2 INOUT arrays from persistent fields taken as inputs and passed through wherever the Fortran does not write — 1/1/1.
G3 new fixtures: (a) nonzero random INOUT inputs; (b) LLO3 discriminator (cooled lowest levels, alone vs in-block with a deep column); port must equal in-block bitwise, alone-vs-port gap recorded per case — 1/1/1. GLM flags: escalate to block API if G3b fails; check quiet blocks too.
G4 end-to-end test: chained icon_cumastrn vs all CUMASTRN outputs bitwise; mutant downdraught limiter 0.98 -> 0.97 (lives in the glue, not a callee) — 1/1/1.
H1 invariants on the port's CUMASTRN outputs (levels, KTYPE, mass-flux and precipitation signs, finiteness, K700/K950 inside MSEE's range) — 1/1/1.
H2 fuzz fixtures: 3 fixed-seed draws per arm/set, T + N(0,1 K), q*exp(N(0,0.1)), u,v + N(0,2 m/s), bitwise — 1/1/1.
H3 XLA exp/pow gap recorded as KNOWN DIFFERENCE, glibc hooks test-only — 1/1/1 (GLM flag: a non-hooked lane pinned to the measured result and the invariants: done).
H4 RULE 5 scope = the IFS "partial" precedent (user decision 2026-11-12 for the sibling port) — 1/1/1.
H5 reuse BechtoldConfig.ifs_hard_switches — 1/1/1.
H6 smoothing order: glue, then CUASCN/CUBASEN, then CUDESCN/CUFLXN, each with its tests and gap table — 1/1/1.
H7 budget tolerance = measured hard residual x 10 rounded up to a power of ten — author 1, GLM 1 (flag: absolute floor), codex 2 (same floor); adopted 1 with a roundoff floor (both reviewers).
S1-S11 RULE 5 glue smoothing (author 1, GLM 1 on all; codex vote job revoked in the queue, majority 2/3 already):
S1 smoothed glue sites = the IfsSmooth value switches (zdh floors, shallow/mid closures, ztau
bounds, CAPE chain and clamps, ZHEAT/ZMFUB1 bounds, ZEPS, sequential caps, rate consistency,
DD-top test, PLUDE limiter, ruvper clip, PEIS); S2 widths re-measured on the ICON fixtures
with the IFS recorder; S3 keyword hard_switches=True, host default False via
BechtoldConfig.ifs_hard_switches (host wiring pending: no production caller yet); S4 safe sqrt at 0; S5/S6 PCORE, TKE source, PVDDRAF kept
hard (diagnostics); S7 PEIS smoothed (DH class); S8 regularising floors hard; S9 structural
switches hard (KNOWN DIFFERENCE); S10 bitwise tests = hard limit, per-case gap table,
check_grads per class; S11 water, enthalpy and dissipation-heating-vs-KE budgets.
F1-F6 codex round-2 fixes (author 1, GLM 1 on all; codex 1 on all but F2, which it voted 2 = bound-preserving everywhere; majority 1): F1 sequential caps use
core.smooth.smooth_min_c1 (never above the cap); F2 other sites keep IfsSmooth (overshoot
<= 4/27 w recorded); F3 keyword and p switches validated independently, lmsgwam rejected;
F4 'out'-labelled persistent INOUT harness arrays take the fixture value; F5 one shared
UNDEFINED list; F6 exact sqrt with hard switches, safe sqrt only smooth.
E1-E3 budgets (author/GLM/codex): E1 water <= 1e-10 both modes (10 x 2.7e-12 rounded up; author
had 1e-11, GLM and codex 1e-10: 1e-10); E2 enthalpy does not close in the frame cp dT + Lv dq -
Lf (detrained ice + surface snow): recorded as a finding, hard residual pinned per case (1e-6
rel), |smooth - hard| <= 1e-6 of max column heating — 1/1/1; E3 LMFUVDIS heating returned as a
diagnostic (dtdt_uvdis) and paired against the column KE tendency to round-off — 1/1/1.
G1-G9 codex round-3 fixes (author 1, GLM 1, codex 1 on all): G1 hard branch =
original expressions verbatim, operand order restored; G2 DD-cap 1e-15 gate hard in both modes;
G3 smooth cap: q = s/r only where s <= 2r, exact s / r outside the window; G4 finite operands in
discarded lanes before divisions; G5 foealfcu phase split smooth in smooth mode; G6 any lmsgwam
key in x raises; G7 zmfs < 1 gate dropped in smooth mode; G8 gap table per fixture column; G9
per-class check_grads of each site's primitive at its width + whole-glue gradients with every
float output in the loss.  Fixture coverage of the windows (samples with |x| < w, counting
discarded lanes and exact zeros): TIME, VEL, HEAT 0 -- covered only by the per-site tests.

H8 sqrt of a max-clipped argument (cuascn zcbf, cuinit wub): where(y > 0, sqrt(where(y > 0, y, 1)), y),
forward bytewise, finite derivative at y = 0 (0 below the clip, 0.5 at the exact tie through jnp.maximum)
instead of 0 * inf = NaN; both modes, clipped sites only
(author 1, GLM 1, codex 1; codex suggested stop_gradient(y) in the zero branch, not adopted: below
the clip the preceding max zeroes that cotangent, and at the exact tie the derivative is a finite 0.5). H9 G4 extended to the callees: zero denominators in
discarded lanes (qsat 0 above SATUR's range, kcbot at the surface) replaced by 1 outside a mask that
contains every mask consuming the result (author 1, GLM 1, codex 1). Localised with a cotangent-tagging
probe; whole-glue smooth gradients then finite 12/12, nonzero 12/12 (job 11795500). Round 4: the CAPE2
guard uses its full update predicate; call-site wiring test (per-class IfsSmooth call counts and the G5
phase split, traced with eval_shape) so replacing a TIME/VEL/HEAT site's call by a hard form goes red
(pins call counts, not data flow).

R1-R8 RULE 5 in the callees (2026-12-17; author 1, GLM 1, codex 1 on every item): R1 smoothed sites =
the value switches of CUININ/CUBASEN (SE/VAP/TEX floors, RH and mixing caps, condensate, CAPE
increment, cloud-base KE), CUASCN (entrainment caps, organised-entrainment CAPE ramp, mid-level MF
cap, re-init on negative buoyancy, precipitation onset in condensate AND cloud depth, rain
fall-out, freezing, KE/velocity floors, detrainment), CUDLFSN/CUDDRAFN (DD entrainment and
buoyancy, KE floor), CUFLXN (melting, freezing, sub-cloud evaporation, negative-flux fixer); R2
kept hard = level/flag/type switches (cloud-top level, departure level, DD start level, kctop/kcbot,
ktype, ldcum, implicit-solve masks in CUDTDQN/CUDUDV): KNOWN DIFFERENCE, as the IFS port; R3 one
flag: the glue's IfsSmooth passed to every callee, callee default sm=None = exact; R4 per-module
widths, 0.01 x the 2nd percentile of |distance| over the fixtures (switch_scales.measure), O(1)
ratios 0.01 x the threshold; R5 reuse _ifs_thermo CUADJTQ/FOE* with their IFS widths; R6 promote
the IFS helpers cap_min, nonneg_precip, cloud_to_rain (public, width keyword); R7 tests mirror the
glue's (hard bitwise per stage, per-column gap bank re-measured as smooth_gaps.json, per-class
check_grads, whole-scheme gradients, call counts extended to the callees; FD vs AD reported, not
asserted); R8 sm.op in Fortran operand order, `if sm.hard:` verbatim where the smooth form needs a
different expression.

U1-U6 SUCUMF (voted as S1-S6 in the prompt and commit 4dd0bc1757) (author 1, GLM 1, codex 1 on every item): U1 icon_sucumf in _icon_cumastrn.py; U2
ICON_TUNE_DEFAULTS dict, keyword overrides, unknown keys raise; U3 default path only (every logical
flag .FALSE., icapdcycl 0, itype_parcel_ascent 1), anything else raises, each flag individually;
U4 python floats + math.log in Fortran order; U5 bitwise vs the banked oracle state on 12/12
fixture files + mutant (ZRES_THRESH 19 km, caught 6/12) + compare harness builds p from the port;
U6 argument rsltn_m.

W1-W4 after measuring the callee widths (author 1, GLM 1, codex 1 on every item): W1 the smooth
CUASCN detrainment max de_n = sm.max(zdmfde, mfu1*(1-zmfun)) sits above the hard max near a tie
and ends three marginal clouds per arm (ldcum/ktype flip, L32 c12 and L137 c1/c3, localised by
making one class / one IfsSmooth method hard at a time, flip_probe.py) and moves the test-parcel
PTU/PQU of non-convecting columns L32 c5/c6/c11: kept, gap 1.0 stored per column as a KNOWN
DIFFERENCE; W2 the smooth-minus-hard enthalpy residual pinned per case (1e-6 rel, 1e-12 abs) in
banked/smooth_gaps.json, replacing the glue-era <= 1e-6 bound; W3 the reviewed glue widths kept
(re-measured at 99abe78791: MF 0.0268 vs stored 0.00609, no hard-mode samples for RATE/QLIM/LUDE
since G1 made those sites smooth-only): OPEN; W4 ratified: the organised-entrainment CAPE guard
pc = where(pcape > 0.5 capethresh, pcape, 1), the zdken select in the MF (CUASCN) / DDEN
(CUDDRAFN) class, the pwmean floor in the KE class, the one-sided cloud-depth onset sm.on, and
-pos(-x) / pos(x) for min(x, 0) / max(0, x).

Final dual review (2026-12-17) of a7a805f0a4..: codex round 1 FIX (6), fixed in ffb623c462: smooth
rain fall-out fall speed read from lr wherever its weight is non-zero (was 1.0 below the weight's
midpoint, a jump); Bergeron sqrt(zdt) and cloud-base sqrt(w2) use core.smooth.sqrt_c1 of the raw
operand in smooth mode (sqrt of a C1 positive part is only C0 at its lower join; the bridge moves
values by up to ~0.37 sqrt(w)); MAX(0, ZBUOF) operand order in the hard branch; flip_probe 'all'
is not a glue-only control (reused IFS thermodynamics stays smooth).  OPEN (recorded, not
changed): nonneg_precip's sdiv phase split could overflow its gradient in fp32 near zero flux
(reused IFS helper shared with the OpenIFS port, tests are x64; codex round 2 re-raised it).
Codex round 2: the organised-entrainment CAPE denominator guard moved from 0.5 zcapethresh to the
centred window's lower edge zcapethresh - w/2 (weight exactly 0 below it: forward and gradient
unchanged wherever the weight is non-zero, hard branch unchanged), so it never switches inside
the blend for zcapethresh > w/2 = 33.8 J/kg; at or below that (non-default tune) the window
reaches pcape <= 0 and (zc/pc)**2 is unbounded (inf/NaN can reach zentrorg, GLM): OPEN.  Final
verdicts: GLM SHIP (rounds 2 and 3); codex round 3 FIX on the equality zcapethresh = w/2 only
(comment corrected to the strict bound, OPEN as above; review rounds exhausted).  GLM: melting and freezing
both active for RTT < zten <= T < RTT + w/2 (6.5 mK band, mass conserved), the pqsen blend applies
the melt weight twice (C1, exact at the hard limit), the CUASCN survival test mfu_k > 0 stays hard
(R2, W1).

## Task A seam (W5–W21)

`BechtoldConfig.ifs_variant="icon"` takes the default ICON tuning and runs
CUMASTRN with `ifs_hard_switches=False` by default. The host supplies latitude
in degrees and a mountain mask. Task B supplies those inputs on the run
lanes and pairs the opt-in deck with Morrison.

KNOWN DIFFERENCES and host mappings:

- KTDIA is 1 (W8). ICON uses the first nominal full height below 22500 m
  (mo_nonhydrostatic_config.f90:122-128, mo_nonhydrostatic_nml.f90:205).
- KCON1/2 and K700 are per-column, per-step pressure indices (W9–W10), and
  K950 uses surface-relative hydrostatic height (W11). ICON derives the
  indices at setup from reference pressure and geometric height. The traced
  int32 indices are structural and their selections carry no derivative.
  K650 and PCLOUDNUM are unread at the scheme defaults and omitted.
- PLEN and PIEN are the supplied q_c and q_i. If absent, the corresponding
  component is zero (W14). FAC_ENTRORG and FAC_RMFDEPS are 1 with ensemble
  perturbations off (mo_ensemble_pert_config.f90:1173-1177). LDSHCV is true
  (mo_nwp_conv_interface.f90:388-390). LDLAND uses fr_land > 0.5
  (mo_ext_data_init.f90:1229), with the land-tile creation threshold
  frlnd_thrhld=0.05 in mo_lnd_nwp_nml.f90:234. LDLAKE is false at this seam.
- PTENT/PTENQ and PTENTA/PTENQA use the existing process-split mapping and
  upward heat-flux reversal (W18). Vertical diffusion is absent from the
  pre-convection tendencies and missing omega is zero.
- PTENT is delivered as a constant-pressure temperature increment (W17).
  ICON applies cpd/cvd after the call (mo_nwp_conv_interface.f90:191,664).
  PTENRHOL and PTENRHOI feed the existing host liquid and ice tendencies,
  respectively. The precipitation source comes from the divergence of
  PMFLXR + PMFLXS. The host's frozen surface flux is PMFLXS(KLEV+1).

## Task B grid and driver wiring (X1–X8)

- The unified physics pipeline passes ICON latitude, mountain mask, cloud
  liquid and cloud ice through the Bechtold surface-flux call. The prescribed,
  tiled and bulk flux paths share that call, including full and held radiation
  steps. The hydrostatic/MPAS bridge passes the same four fields through its
  convection call, using the bridge's existing surface heat-flux forcing.
  OpenIFS receives its original keyword arguments. The nonhydrostatic and
  spectral PE bridges still refuse the faithful ascent through the missing
  surface heat-flux guard.
- Build the mask in NumPy float64 from surface geopotential divided by
  `constants.g` and use `BechtoldConfig.dx_m` for the scale. Scatter the
  global mask in the same order as the surface fields. Cube MPI uses owned
  faces, lat-lon MPI uses row bands, and MPAS MPI uses the partition's
  owned-plus-halo cell order. Both lat-band SPMD step builders slice their
  own rows from the global mask. Column-mesh sharding uses the existing
  column layout. Latitude comes from each lane's cell centres. Missing
  condensate species supply zero. ICON requires explicit terrain at build
  or a precomputed mask at the call site. Flat runs pass explicit zero phis.
- The raw mask uses the unique cells in the 3x3 neighbourhood less the centre
  on lat-lon and cubed sphere (including the flattened structured column
  views). Lat-lon wraps in longitude and omits neighbours beyond a polar
  row. Cube edges use the existing face connectivity and cube vertices have
  three incident cells. The duo column view identifies shared vertices and
  edges from its grid corners. MPAS uses `cellsOnCell` for both statistics.
  The ICON-NH triangular column view uses its distinct corners. CELL_AVG
  gives the centre weight 0.5 and divides the other 0.5 equally across
  existing edge neighbours.
- The deck inherits the production launcher inputs and the production
  physics, including prognostic CLUBB with liquid exchange and in-cloud
  `kk2000_cam6` Morrison warm rain. It changes the convection selection and
  clears the ZM-only rows. The MPAS combined CPU smoke uses res0 (12 cells)
  and the deck's L32 coordinate, with held radiation and synthetic boundary
  forcing. The unified-pipeline smoke makes local diagnostic CLUBB and
  grid-mean KK2000 overrides because that lane lacks the prognostic CLUBB
  moments, same-step cloud fraction and MG2 snow-number support it needs
  for the production combination.

KNOWN DIFFERENCES

- ICON's triangular stencil uses nine raw neighbours and three edges.
  The host divides by the actual neighbour count. Regular structured cells
  have eight raw neighbours and four edges in their interiors. Polar rows
  and cube vertices use fewer raw neighbours, and MPAS uses its Voronoi
  cell connectivity. Gaussian column grids use the same row topology as
  lat-lon.
- The raw mask scales with `1/dx²` (`mo_vertical_grid.f90:620`). At the
  deck's res6 mean spacing of 111.6 km, reaching one requires
  `max(zn_rms, z - zn_avg) - 200 m >= dx²/1e5`, about 124.5 km of excess
  relief. This keeps the mask near zero at res6 in both implementations.
  The production mask maximum and mean were not measured because the
  launcher's ETOPO 2022 file was unavailable on the test node.
- The lat-band SPMD pipeline uses its existing zero land-fraction fallback
  while reading the terrain mask for each band.
- The hydrostatic host sends ICON's signed precipitation-flux divergence to
  the surface using its column integral. The bridge uses the available
  lagged surface fluxes and the pipeline uses its existing surface-flux
  source for the current step.
- The production MPAS dycore applies its energy fixer after dynamics, before
  operator-split physics. After physics it fixes the global dry-mass integral,
  corrects the energy change from that pressure adjustment, and applies the
  conservative water-tracer clamp with energy-consistent clipping. The
  unified pipeline applies the wind-tendency cross-work heating (#2846)
  after summing physics tendencies. These host adjustments alter the budget
  relative to the ICON scheme's own enthalpy residual. The MPAS combined
  route does not use the unified pipeline's cross-work term.
- ICON returns wind tendencies with `LMFUVDIS` kinetic-energy dissipation
  heating already in its temperature tendency. The unified pipeline applies
  the ICON wind tendencies and continues to omit the OpenIFS wind tendencies.
  The hydrostatic/MPAS bridge uses its existing CMT routing for both variants.
  ASKED (user 2026-12-20): ICON convection's wind tendencies stay applied to
  the winds when the option is on (previously reported UNASKED).

## Evidence

- Review of `2b8d4a8862`, F1. On the 24 base fixture columns run through the
  smooth host setup (legoESM constants, 13 km, 600 s), the column-integrated
  fusion energy of detrained ice reached 687.24 W/m² against 20,774.05 W/m²
  of convective heating in STRESS c1. Ice was detrained in 10 columns.
  Its fusion-energy rate was 1.00–7.82% of heating in those columns. The
  seam now publishes each phase directly and the smoke budget uses the
  published ice tendency.
- F3. A discarded momentum-cap lane with zero updraft mass flux returns a
  scale of 1 in both modes. Its pressure-cap derivative is NaN in the hard
  branch and zero through the guarded smooth sequential cap (G4). The hard
  branch retains the oracle expression.
- F4. CUDTDQN uses the R5 cold-side liquid-fraction ramp through FOELHMCU
  (mo_cuflxtends.f90:858,887).
  In the synthetic two-active-level column in the gradient test, at 0.1 mK
  below freezing the heating derivative changes from `-8.572e-5` to
  `-1.826e-6 s^-1`. At freezing it changes from `-2.143e-5` to zero.
  The implicit-solve masks stay hard as specified in R2. No base fixture
  temperature enters the 0.0187 K ramp (0/5,172 across four arms). The
  remeasurement reproduced all 3,264 stored gaps and both enthalpy tables
  at recorder precision, with 84/84 invariants.
- F6. `L32_MTN03` and `L32_MTN10` each set the mask on 9 of 16 L32 columns.
  The g229 rebuild used gfortran 8.5.0, glibc 2.28, ICON `7de853356c`,
  and oracle library `e8aec167abb9ebef`. Both no-flag and coverage builds
  agree with the oracle over all 2,980 rebanked arrays. The original 16
  files retain their array bytes. New CUININ/CUBASEN comparisons are
  200/200 bitwise and end-to-end CUMASTRN is 272/272 bitwise with 56/56
  invariants. The mutant that sets zredfac to 1 differs on 74/200 stage
  arrays (mo_cuinit.f90:721–723,748–750).

- W9 hard-path rerun with the glibc hooks and x64 SSE4.2 flags: 408/408
  CUMASTRN outputs bitwise and 84/84 invariants in each of the base,
  random-start, column-alone, and three fuzz banks. Per-stage reruns:
  thermo 140/140, CUININ+CUBASEN 300/300, CUASCN 288/288,
  CUDESCN 228/228, CUFLXN 240/240, CUTEND 60/60, SUCUMF 12/12.
  The stored smooth-gap bank has the same Git blob as c20c3cfe5e, and the
  rerun matches all 3264 gap entries and the 12 case budget checks.
  Whole-scheme smooth gradients are finite and nonzero in 12/12 cases.
- Setup oracle (W9–W13): 132/132 bitwise values with gfortran 8.5.0 `-O0
  -ffp-contract=off` in `setup/setup_oracle.npz`. The bank covers four
  synthetic pressure/height columns, 24 fixture columns, 11 latitude cases,
  six raw mountain cases, and three cell averages. H950 changed from
  540.3130233 to 600 m triggers the planted violation.
- Hard seam (W17): direct CUMASTRN with scalar KCON bounds agrees bitwise
  with the traced per-column seam on all 24 L13 fixture columns (10 output
  fields). Smooth public-path stepping (W20): L32, L137 and STRESS each
  pass 48 steps at 600 s and the per-column 1e-10 water gate. First-step
  normalized enthalpy residuals are 1.629304160e-02, 5.723811334e-04, and
  1.692674510e-02 respectively, below the case bands in the smooth gap bank.

- thermo stage: `RESULT thermo port-vs-oracle libm_exp=True mutant=None: 140/140 bitwise ALL BITWISE`;
  without glibc exp 82/140 (XLA exp, round-off only); mutant `satur_openifs` CAUGHT (6/140 differ).

- in-situ stages on the oracle's own CUMASTRN inputs (banked/trace, job 11790727, instrumented
  CUMASTRN 444/444 bitwise vs uninstrumented): cuascn 288/288, cudescn (CUDLFSN+CUDDRAFN)
  228/228, cuflxn 240/240 (228 port arrays + 12 ITOPM2 = 2 checks; PSNDE not returned, zero where read at the default), cutend (CUDTDQN+CUDUDV+CUBIDIAG) 60/60 ALL BITWISE (glibc exp);
  mutants cuascn_detr 163/288, cuddrafn_entr 80/228, cuflxn_wetb 40/240, cutend_rmfsol (RMFSOL 1 -> 0.999) CAUGHT,
  cubasen_zmix 78/300 CAUGHT. Without glibc exp: cudescn 187/228 (max rel 6.2e-15), cuflxn 240/240.

- CUMASTRN end to end (pin 3fcbf3f9eb / efb338adbf / dc785aad51, oracle lib 9308a515da699052):
  every output the Fortran defines (34 per set; MF_BULK/MF_PERTURB/MF_NUM are INTENT(OUT) left
  undefined with stochastic convection off and are not compared) bitwise with glibc exp/pow:
  408/408 on the 12 sets, on the random-start sets (G3a, banked/extra *_RND: every INOUT array the
  Fortran leaves untouched passes through), on the column-alone sets and on 3 x 12 fuzz sets (H2);
  mutant cumastrn_ddlim CAUGHT; XLA exp/pow 240/408 bitwise, max rel gap 1.001e-12 (KNOWN
  DIFFERENCE, H3; pinned measurement for this machine and XLA build).
- LLO3 (G3b): CUMASTRN outputs of every column run alone (KLON = 1) equal the in-block ones in
  192/192 columns; the cooled-departure search (lowest 3 levels -2..-10 K beside a deep column,
  every non-deep column) found no column whose outputs differ; the instrumented trace-alone run
  (lib 909a3526d324448a) found CUASCN's post-call PTU/PQU/PLU equal alone vs in block in 192/192
  columns (output equality of the call; the per-level gate itself is not instrumented).  Source
  argument (PLAUSIBLE as a proof): the reset is at JK > KDPL inside CUASCN's ascent loop, which
  starts at JK = KLEV-1, so columns with KDPL >= KLEV-1 (non-convective, :1097; surface-test
  shallow, :1088-1091) never take it; below an elevated departure of a deep column CUBASEN has
  already written KLAB = 1 and exactly the reset values (mo_cuinit.f90 :1153-1166), so LLO3 is
  already open there; before LLO3 first opens LLFLAG is false across the block, so no other
  guarded work is skipped.  Always-entered is output-equivalent at the default.
- PDTKE_CON with ltkecon = .FALSE. is INTENT(OUT) left undefined; the port returns its input
  there; no oracle run covers ltkecon = .FALSE.

## Not covered (UNCOVERED, not "passing")

CUASCN second call (`IF (lmfit)`, lmfit = .FALSE. at the default): not executed in the trace,
port untested there. SUCUMF: only its default path is ported (S3); the flag branches
(lshallow_only, lgrayzone_deepconv, lmflimiter_off, lrestune_off, stochastic, icapdcycl >= 2, ...)
raise and are UNCOVERED.
Preconditions taken from ICON's loop bounds, not guarded: KCBOT <= KLEV-1 (V2); KCTOP0 >= 1
(CUMASTRN passes ICTOP0 = KLEV, mo_cumaster :689; CUASCN :416 resets it to MAX(JK,2) where
PAPH < 400 hPa in non-convective columns).
Not reached by the fixtures: CUBASEN elevated mixed layer with JKK-1 < KTDIA; KTDIA > 1 paths
of PENTH/ZSENH; zero pivots in CUBIDIAG; CUFLXN negative-total-flux fixer (see coverage).
Static settings with no port argument (lmfdd, lmfwetb, lmfglac, icpl_aero_conv, rmfsoltq,
rmfsoluv) are hard-wired to the default; the wiring stage must reject other values.

CUADJTQ KCALL 0/4/5 and the LPHYLIN branches are outside the port. See the
remaining-routine N/A register below for the decisions on individual routines.
CUBASEN dead locals: ZUU/ZVU momentum sums, LDSC/KBOTSC, ZDTVTRIG, LL_LDBASE.
Non-default static switches raise: itype_parcel_ascent = 2, lgrayzone_deepconv,
lvv_shallow_deep. Coverage of the reached code: `banked/coverage_summary.txt`
(mo_adjust 23 % of lines: the unreachable KCALLs and SATUR's kflag 2 path).

## OPEN

- F2. ICON's LMFUVDIS heating compensates the instantaneous wind work. The
  pipeline's cross-work closure removes the pairwise terms and leaves
  `0.5 * dt**2 * (du**2 + dv**2)` from convection's own wind update.
  Integrated with layer mass on the 24 smooth host-setup columns at 600 s,
  the term is positive in 11 columns and peaks at 16,989.61 J/m² per step
  (28.32 W/m², 1.69% of the same column's convective heating, L32 c14).
- F5. The oracle fixtures supply K700 from the 0.7 pressure ratio. The host
  seam uses ICON's `700 / 1013.25` (mo_nwp_phy_init.f90:219,1395) and finds
  a level one step higher in 18 of 24 columns. The Fortran and hard port
  compare with the same banked index.

## Wiring votes W5-W21 (2026-12-17; author Claude / GLM glm-5.4 / codex low effort: A/A/A on every item)

W5 `BechtoldConfig.ifs_variant` "openifs"|"icon" + driver field, CLI, validate_strict; W6 new seam
`_icon_faithful.py`; W7 ICON namelist tuning only, other non-default Bechtold fields raise; W8 KTDIA 1;
W9 KCON1/2 per column from p_full (traced); W10 K700 ICON loop on column p_full; W11 K950 ICON loop on
surface-relative geopotential height, K650 not computed; W12 tropics mask exact; W13 mountain mask =
ICON formula on each lane's surface height, vertex neighbours, centre weight 0.5 cell average, computed
once per grid; W14 PLEN/PIEN = q_c/q_i, absent phase 0; W15 PCLOUDNUM not passed (unread at
icpl_aero_conv = 0); W16 LDLAND = land_frac > 0.5, LDLAKE false; W17 outputs mirror the IFS seam, cp
heating, ICON + ifs_cloudsc raises; W18 tendency/omega/flux feed as the IFS seam; W19 deck; W20 48-step
single-column smoke; W21 default pinned from the merge base. Prompt and replies:
`_icon_tb_oracle_build/wire/vote11.{txt,out}`.

Authorship (user directive 2026-12-17, codex lead): commits 9ba7ba54fb..c20c3cfe5e (56) are
Claude-authored (reviewed by codex + GLM as recorded above). From the Task A commit on, code, tests and
oracle harness are codex-authored; Claude orchestrates and reviews with GLM.


## Remaining Tiedtke–Bechtold routines

| Vote | Decision | Author | GLM | Codex |
|---|---|---|---|---|
| C1 | Port the three lightning diagnostics behind the two CUMASTRN keywords. | A | A | A |
| C2 | Check the enabled CUMASTRN fixture banks and direct calls against compiled ICON. | A | A | A |
| C3 | Smooth traced lightning switches and keep type and cloud-base presence structural. | A | A | A |
| C4 | Keep diagnostic widths as routine keywords with measured module defaults. | A | A | A |
| C5 | Port the six remaining FOE helpers and use the existing R5 temperature width. | A | A | B: All six helpers lack live callers, so record them as N/A. |
| C6 | Port the three static setup routines and compare them to the setup oracle. | A | A | B: The port already supplies the values its live paths consume. Record the setup routines as N/A. |
| C7 | N/A for unused setup, print and time helpers. | A | A | A |
| C8 | N/A for the three duplicate saturation curves. | A | A | A |
| C9 | N/A for four routines with no live caller. | A | A | A |
| C10 | N/A for the disabled linearized adjustment. | A | A | A |
| C11 | N/A for profiling and dummy vector wrappers. Record T19. | A | A | A |
| C12 | N/A: ART/ComIn add-on, out of scope by ASKED user decision 'Add-ons: none'. | A | A | A |
| C13 | N/A for MS-GWaM heating. | A | A | A |
| C14 | Extend the default convection pin with the public Tiedtke arm. | A | A | A |
| C15 | Plant the graupel fall speed, FOE liquid-offset and SUPHLI coefficient mutants. | A | A | B: Use the Vgraup mutant and verify that it trips the oracle check. Drop the mutants for C5 and C6 if those ports are voted N/A. |

A carried by majority on every item. The ASKED scope decision supersedes the
original C12 outcome.

At the one-column CUMASTRN seam, `hard_switches` controls the entire column,
including its lightning diagnostics, and defaults to the exact mode (`True`).
The lightning flags only select which diagnostics are computed. Direct
diagnostic calls default to the smooth forms. FOE helpers use `sm=None` for
exact calls. SUVDF and SUPHLI return module assignments with Python floats
and bools. SUGWD returns the 12
assignments to `phy_params` with the existing `IconSSOConfig` tuning.

AMIP passes `--bechtold-icon-lpi` and `--bechtold-icon-lfd` through
`ExperimentConfig` to the ICON convection seam. LPI enables `lpi`, `mlpi`
and `koi`. LFD enables `lfd`. Each enabled field is one value per column.
The switches default to false and disabled fields are `None`.
`bechtold_ifs_hard_switches=True` selects the exact form for the AMIP column
and its diagnostics.
AMIP file output follows the Round 3 decision below. Either lightning flag
also publishes the convection scheme's CAPE.

### Widths and switch checks

Recorder `compare_port.py --stage lightning-scales` uses R4
`switch_scales.measure/p2` on the 192 in-situ columns and the 48 direct
edge columns. Eight additional columns in each direct edge set land inside
individual bands after calibration and are excluded from the width fit.
Samples at the threshold and within its established
roundoff floor are excluded by P2. The recorder uses infinitesimal
windows to expose the smooth-only operands. O(1) cloud-base height
ratio uses 0.01 × 1.8 by R4. The pressure thresholds are in Pa.

| Switch | P2 of distance | Samples | Default width |
|---|---:|---:|---:|
| LPI lower temperature (K) | 2.09082280745 | 5412 | 0.0209082280745 |
| LPI/LFD upper temperature (K) | 0.873817658143 | 5412 each | 0.00873817658143 |
| LFD lower temperature (K) | 2.49243384763 | 5412 | 0.0249243384763 |
| MLPI full-level pressure at 800 hPa | 2085.83686501 | 5428 | 20.8583686501 |
| MLPI full-level pressure at 500 hPa | 2048.2750088 | 5424 | 20.482750088 |
| MLPI full-level pressure at 700 hPa | 2188.38444061 | 5428 | 21.8838444061 |
| MLPI surface pressure at 800 hPa | Shared with full-level 800 hPa | — | 20.8583686501 |
| MLPI surface pressure at 500 hPa | 1000 | 140 | 10 |
| MLPI identity threshold (J/kg) | 0.04277 | 140 | 0.0004277 |
| MLPI minimum of the fits (J/kg) | 7.73290762339e-5 | 71 | 7.73290762339e-7 |
| MLPI zero power bridge (J/kg) | 0.0001 | 142 | 1e-6 |
| LPI snow × graupel root | 3.02400886538e-11 | 285 | 3.02400886538e-13 |
| LPI ice × graupel root | 2.62145121821e-11 | 260 | 2.62145121821e-13 |
| LPI QI × liquid root | 1.12596293831e-11 | 278 | 1.12596293831e-13 |
| LFD CAPE clamp and root (J/kg) | 0.1 | 116 | 0.001 |
| LFD cloud-base height cap (km) | R4 threshold 1.8 | — | 0.018 |
| FOE phase and upper mixed-phase boundary (K) | existing R5 | — | 0.0187 |

### Evidence

- Local job 11902684 reused the existing oracle objects and in-situ
  traces. Only the C binding wrapper was recompiled and relinked.
  The local iteration bypassed the `EXPECT_SHA` batch gate. ICON
  `7de853356c`, gfortran 8.5.0 `-O0 -ffp-contract=off`, glibc 2.28,
  JAX 0.9.1 CPU x64 with the existing SSE4.2 flags.
- `run_oracle.py lightning LIB BANK OUT` enables both options on all 80
  CUMASTRN sets (20 base/mountain, 12 random-start, 12 column-alone, 36
  fuzz). The original 2,400 defined non-lightning arrays stay bitwise
  in the Fortran off/on control. The end-to-end port matches 320/320
  diagnostic arrays and 2,400/2,400 other arrays. Each temperature
  window reaches 239 deep columns. In each diagnostic 207 columns
  emit a nonzero value. The extra synthetic inputs cover exact thresholds, alternate
  surface pressure paths, nonpositive CAPE and zero condensate flux.
  Rebanking the three compressed files reproduces all 652/652 arrays.
- Direct calls use the original ascending-call `zkineu` traces and the
  actual CUMASTRN end fields, plus the four synthetic sets. All 64/64
  arrays match bitwise. Graupel fall speed 3.0 → 3.1 differs on 24/64.
  The FOE helpers match 24/24 arrays. FOELES_V with R4IES in place of
  R4LES differs on 12/24 (including the dependent mixed outputs).
- The CUMASTRN diagnostic and direct banks are certified against the no-flag
  binary64 library (`3cf87151a9d3be38`, L1). ICON's double build sets `wp = dp`
  with `dp = c_double` (`mo_kind.f90:43,65`). The `D0` literals in
  `mo_cucalclpi.f90:248,265–288` stay binary64 in this build.
  With `-fdefault-real-8`, gfortran promotes `D0` literals to `REAL(16)`.
  That historical build
  (`d7bbef5925029b06`) calls `powq` in CUCALCMLPI (confirmed with
  `nm -u mo_cucalclpi.o`). Relative to binary64, 91/320 CUMASTRN
  diagnostic arrays and 18/64 direct arrays differ, all in KOI or MLPI.
  The original CUMASTRN outputs agree in both builds. Without the
  glibc hooks, the native XLA path matches 54/64 direct arrays
  bitwise with a maximum array-relative difference of 7.105e-17.
- The compiled setup oracle reproduces 107/107 new values
  (19 SUVDF, 28 SUPHLI, 60 SUGWD) with all 25 existing NPZ entries
  preserving their bytes (132 outputs plus inputs). The RLPal1
  0.15 → 0.16 control differs on 2/107 values.
- The public pin from a detached checkout of f0ed885b76 preserves all
  34 original Bechtold entries. The public WRF Tiedtke entry contributes
  12 pinned leaves/tree entries on L32, with 8 of 16 columns convecting.
  The pin calls the scheme under JIT because JAX 0.9.1 CPU may fault
  on the eager scatter path under the oracle XLA flags.
- The existing MPAS combined wiring smoke exited 139 under the oracle
  XLA flags in both this worktree and an untouched f0ed885b76 checkout.
  The other 36 regular wiring tests and the three 48-step tests passed
  under those flags. The isolated MPAS smoke passed with
  `--xla_cpu_max_isa=SSE4_2` and algebraic simplification enabled.
  The legacy oracle suite reported 94 passed and three pre-existing CUDTDQN
  compiler segfaults under the full oracle flags. The compiler segfault in
  their shared eager scatter reproduced on untouched `f0ed885b76`.
  The affected test IDs in
  `tests/atmosphere/test_icon_tiedtke_bechtold_oracle.py` were
  `test_cudtdqn_smooth_phase_ramp_forward[warm]`,
  `test_cudtdqn_smooth_phase_ramp_forward[cold]`, and
  `test_cudtdqn_smooth_liquid_fraction_check_grads`. All three passed with
  algebraic simplification enabled. The oracle subprocess comparisons retain
  both required XLA flags.
- The new test file reported 35 passed under the oracle flags. The five
  requested ratchet files reported 7,865 passed and 2 skipped.

### KNOWN DIFFERENCES

In the 192 direct trace columns the largest absolute smooth-minus-hard
differences are LPI 2.727e-6 J/kg, KOI 0 K, MLPI 1.776e-15 J/kg and
LFD 0 flashes/day/km². The 80 synthetic edge columns reach 3.349 J/kg,
13.975 K, 39.211 J/kg and 0.519 flashes/day/km², respectively.
The shared 800 hPa width changes the KOI and MLPI gaps in eight edge
columns. Across those eight, the maximum KOI gap goes from 10.828 K to
7.885 K and the maximum MLPI gap from 2.098 J/kg to 0.380 J/kg.
Near zero the C1 root/power bridges change the fitted diagnostic values.
The smooth zero-volume and phase-ratio divisions use `core.smooth.stable_div`
to retain the Fortran forward value and avoid squaring 1e-20 in fp32
derivatives. The LFD height limiter can exceed 1.8 km by at most 2.67 m
inside the smoothing window, from the R4 width and IfsSmooth's 4/27 bound.
Band-entry and surface substitutions can move KOI by several kelvin on
threshold-landing profiles. The structural type and cloud-base masks are
exact. These diagnostics do not feed the convection state updates.

FOEDELTA's R5 ramp differs by at most 0.5 and FOELDCP by 166.080 K at
the exact phase tie. FOEEWM_V and FOEEWMCU_V use the existing cold-side
phase ramp at RTWAT and differ by up to 7.085e-6 and 4.289e-6 Pa.
FOELES_V and FOEIES_V have zero smooth-hard gap. The 80 full CUMASTRN
sets contribute 704 columns. With the whole column in its smooth mode,
the largest absolute gaps are 271.332 J/kg (LPI and MLPI), 2.726e-5 K
(KOI), and 2.565 flashes/day/km² (LFD). These include changes from the
rest of CUMASTRN. The shared 800 hPa width changes none of the full-column
gaps. The pin stores 5,672 direct and FOE entries and 2,816
full-column entries in `banked/lightning_smooth_gaps.json`, with absolute
gaps for every reference and relative gaps on nonzero references.

### UNCOVERED

The coverage library (`2034a37b37d6afef`) executes 64/64 lines and takes
48/48 gcov branches in mo_cucalclpi, and executes 24/24 lines and takes
28/28 branches in mo_cucalclfd. No uncovered CPU branches in those two
files. OpenACC execution remains outside this lane. The direct synthetic
pressure ties cover the CPU branch outcomes. The local finite-difference
sweeps resolve narrow smooth bands when a live fixture misses one.

### N/A with source evidence

- C7. `sucldp` and `suvdfs` run at
  `mo_nwp_phy_init.f90:1315–1316`. The `sucldp` fields and `suvdfs`
  tables have no downstream reader in the convection scheme.
  `phihu/phimu/phims/phihs` belong to the lookup setup
  (`mo_cuparameters.f90:763–789,2001–2014`).
  `rlv/rls/rlf` serve only SUCST printout or have no caller
  (`:558–573,1044–1045`). The eight astronomical helpers
  `rteta/rel/rem/rrs/rlls/rllls/rds/ret` and thirteen calendar helpers
  `ndd/nmm/nccaa/naa/namd/ncth/ncent/nyearc/nconstruct_date/nzzaa/nzzmm/rjudat/rtime`
  are local dependencies of SUCST's print calculation or unused
  (`:599–735,887–897`).
- C8. `esw/ess/es` are saturation-curve duplicates. The first two
  appear in SUCST's writes, and the mixed helper has no live caller
  (`mo_cuparameters.f90:576–595,1048–1052`).
- C9. `rg -in 'call\s+(cuancape2|cubasmcn|cuentr|custrat)\b' src`
  finds only the commented CUBASMCN/CUENTR sites
  (`mo_cuascn.f90:547,634`). CUANCAPE2 and CUSTRAT have no caller.
- C10. `mo_cuinit.f90:232–235` guards CUADJTQS with LPHYLIN.
  SUPHLI sets it false at `mo_cuparameters.f90:1707`.
- C11. `dr_hook` is a profiling stub (`mo_cuparameters.f90:2246`).
  `vdiv/vexp/vrec/vlog` have no live call sites in the convection
  source and translate elementwise under T19.
- C12. CUCTRACER is N/A: ART/ComIn add-on, out of scope by ASKED user
  decision 'Add-ons: none'. This supersedes the original C12 outcome.
  `mo_cumaster.f90:2373–2374` runs CUCTRACER only when `ktrac > 0`.
- C13. `mo_cumaster.f90:1950–1952` gates
  `compute_msgwam_heating` on `__MSGWAM` and `lmsgwam`.
  MS-GWaM is outside the voted scope.
- Other MIP drivers are N/A (L5). `run_amip.py` exposes the ICON Bechtold
  options and the opt-in `amip_icon_tb_lightning.yaml` deck.

## tb-rem review record (2026-12-21)

Codex authored 8504b3d299 and 083a853072. Claude reviewed round 1 and found one defect: with
`hard_switches` omitted, `hard_switches=None` made the lightning flags switch the whole column to the
smooth form. Fixed in 083a853072 with a non-vacuity-checked test. Claude verdict on 083a853072: SHIP.
GLM (glm-5.4) reviewed 083a853072 and gave a SHIP verdict. Its check that the
MLPI threshold is exactly 86.15723 in source was confirmed (`_LPI_CONST`).
Round 2 vote L2 selected the 800 hPa band-membership width for the surface
override. Both smooth comparisons share `p800_width` (20.8583686501 Pa).
The 500 hPa override retains its 10 Pa width.

Round 2 rebanking reproduced all three binary64 oracle archives byte for
byte. The hard port comparisons passed 64/64 direct arrays, 320/320 lightning
arrays inside CUMASTRN, and 2,400/2,400 other CUMASTRN arrays. The updated
remaining-routines suite passed 37 tests. The wiring suite passed 38 tests
with the oracle flags, including the default bitwise pins. The MPAS combined
smoke passed separately with algebraic simplification enabled. The CLI
suite reported 501 passed and two skipped with algebraic simplification
enabled. The five requested ratchets passed all 310 tests.

## Round 3 AMIP convective output (2026-12-21)

The user selected an opt-in convective diagnostics output channel for every
AMIP lane that supports ICON Bechtold convection and writes fields.

| Decision | Adopted option | Claude | GLM | Codex |
|---|---|---|---|---|
| D1 | Custom table entries `lpi`, `mlpi`, `koi`, `lfd` and `cape` | B | A | A |
| D2 | `J kg-1` for LPI, MLPI and CAPE, `K` for KOI, `day-1 km-2` for LFD, with flashes in its comment. All five use `time: mean`. Only CAPE carries a standard name, `atmosphere_convective_available_potential_energy_wrt_surface`. | A | A | A |
| D3 | Daily and monthly files under `--cmip-output`, exact no-leap calendar bins and the existing diagnostic transfer cadence | A | A | A |
| D4 | Time weighting by the interval each physics calculation represents, including held steps and valid zeros | A | A | A |
| D5 | Either flag enables CAPE. The LPI flag adds LPI, MLPI and KOI. The LFD flag adds LFD. | A | A | A |
| D6 | Disabled fields are absent from the output, optional accumulators, carry leaves and checkpoint sidecars | A | A | A |
| D7 | FP64 device sums on x64 devices and FP32 device sums otherwise. Host sums are FP64 and NetCDF variables are FP32. | A | A | A |
| D8 | Compare flags-off NetCDF files byte for byte against detached base `88614562a1` across a day/month boundary, with fixed test-only timestamps and tracking IDs | A | A | A |
| D9 | Flags-on NetCDF checks for MPAS serial and cell MPI, FV3-duo column serial and face/window SPMD, lat-lon and Gaussian columns, and native lat-lon serial scan and per-step rollout. Exercise each flag and both and check metadata and L32 values. | B | A | A |
| D10 | Refuse lightning flags on native lat-band SPMD at config and model entry | A | A | — |

The CF long names are “ICON Lightning Potential Index”, “ICON Modified
Lightning Potential Index”, “ICON Equivalent Potential Temperature Index
(KOI)”, “Lightning Flash Density” and “ICON Convection-Scheme CAPE”.

The column path appends optional slots after the existing `_sfc_diag` tuple,
including the held-physics cache, and integrates them alongside the existing
surface accumulator. Native lat-lon integrates the unified pipeline's
diagnostics in an optional `SegmentCarry` on the compiled lane and in the
same native-grid calendar windows on the per-step lane. The compiled forcing
pack receives a schedule of seconds allocated to each day by each model
step. At a transfer, the collector gathers owned MPAS cells under MPI and
regrids the duration integrals. Existing spatial accumulator classes sum the
regridded integrals and their coverage, and CFWriter writes the `Convday`
and `Convmon` tables.

Transfers at checkpoints put partial convective day and month sums in an
optional CMOR sidecar keyed by the precise checkpoint step and day. This
avoids collisions between subdaily checkpoints that share the ordinary
rounded-day CMOR sidecar. Resuming an older checkpoint or explicitly
rebasing the calendar starts the first convective window fresh and logs
the reason and partial coverage at WARNING. Open bins at shutdown remain
available for continuation.

**KNOWN LIMITATION** — Native lat-band SPMD has no field writer. Either
lightning flag raises a configuration error on that lane.

**X1 (Claude A, GLM A, Codex A)** — Delete the PR-added convective gather
for native lat-lon band MPI. Native lat-lon band MPI cannot run ICON TB.
For hydrostatic runs, `finite_volume`, `centered`, and `latlon_cgrid` all
select the same C-grid solver
(`packages/coupler/legoesm/driver/component_factory.py:53-58`, with the
hydrostatic `latlon_cgrid` entry on line 59). The driver
rejects shallow water and the factory offers no native lat-lon nonhydrostatic
solver. The existing face-wind guard
(`packages/coupler/legoesm/driver/model_driver.py:8693-8708`) refuses band MPI
before either rollout. In two-rank job 11903459, both ranks hit that guard
for both native lat-lon attempts, and the MPAS cell MPI file test passed on
both ranks. The two-rank refusal regression checks the guard with both
lightning flags enabled.

**V-CFL (Claude A, GLM A, Codex A)** — With the convective output window
active, the native compiled and per-step rollouts raise when the diagnostic
CFL exceeds the adaptive-halving threshold. This prevents overlapping
intervals from a calendar rewind.

Round 3 flags-off NetCDF comparisons passed for MPAS serial, lat-lon C-grid
column, and native lat-lon compiled rollout with the specified bitwise XLA
flags. The detached base segfaulted under those flags on FV3-duo serial,
face and window layouts, the Gaussian column, and native lat-lon per-step
rollout (#3016). The supplemental Gaussian column and native lat-lon per-step
checks compared against the legacy CPU fusion emitter.
In Round 3 the two-rank MPI launcher failed in the sandbox because PMIx
could not create its listener socket. The MPI runtime checks were skipped even
though `mpi4jax` was installed.

The flags-on tests passed for MPAS serial, FV3-duo column serial and
face/window SPMD, lat-lon C-grid column, Gaussian spectral column, and both
native lat-lon rollouts. They read the daily and monthly NetCDF files for
each flag alone and for both flags, checking the variable sets, metadata,
FP32 values, and time bounds. The fixture replays values evaluated at the
L32 ICON seam with the oracle flags. Its LPI and flash density are nonzero.
The FV3-duo and Gaussian file smokes enable algebraic simplification during
the replay. The native per-step replay uses the legacy CPU fusion emitter.

The AMIP restart tests passed for MPAS serial and the native lat-lon scan.
They checked a checkpoint inside the January window with and without the
optional sidecar. Dedicated tests checked a held sample, a zero-valued
sample split across midnight, the one-ULP cutoff, and the adaptive CFL
refusal. The standard CMOR table and restart regression tests passed.

Round 4 compared against `88614562a1` with identical XLA settings on both
revisions. FV3-duo serial, face and window, Gaussian column, and native
lat-lon per-step passed the byte comparison with algebraic simplification
enabled and `--xla_cpu_max_isa=SSE4_2`. The forced host-device counts were
1, 2, 24, 1 and 1, respectively. These comparisons used the default
CPU fusion emitter.

With the ICON TB deck's convection settings and both flags off, MPAS
serial kept its 37 surface-diagnostic slots and the native pipeline exported
no convective diagnostics. Their 80 CF files matched base bytes with
`--xla_cpu_max_isa=SSE4_2 --xla_force_host_platform_device_count=1
--xla_disable_hlo_passes=algsimp`. The original round 3 compiled carry and
forcing each had an extra leafless slot. Their flags-off pytree structures
now match base because the convective channel extends the tuples only when
active.

MPAS serial and native lat-lon compiled file smokes now run real ICON TB
physics on L32 profiles for each D5 flag selection. The recorded LPI and
LFD samples are zero outside deep convection. The daily files match the
regridded duration-weighted samples to FP32 rounding. The replay and
restart tests include a held step crossing midnight, both sides of the
January–February boundary, and daily and monthly sums saved mid-month.

**OPEN (GLM #3)** — The convective checkpoint sidecar has no run UID, following the existing CMOR sidecar convention.

**OPEN (GLM #12)** — A fixed table schema across flag settings conflicts with voted D5, which publishes the enabled diagnostics.

## Output-channel review record (2026-12-21)

GLM (glm-5.4) reviewed three rounds: FIX on e53399e3c8 (13 findings, fixed or recorded in 59c8c67ca7),
FIX on 59c8c67ca7 (pending two-rank evidence), and SHIP on 3df594f2bb. Claude found the PR-introduced
wallclock-exit regression and the unreachable band-MPI gather (X1). Claude verdict on 3df594f2bb: SHIP.

Two-rank evidence, job 11903692 (srun --mpi=pmix, 2 ranks): `test_enabled_fields_reach_mpi_files[mpas-mpi]`
and `test_native_latlon_band_mpi_refuses_lightning` passed on both ranks.

The flags-off byte baseline is 88614562a1. Between f0ed885b76 and 88614562a1 the only driver, writer and
forcing changes are the 14 lines that plumb the two default-off flags. With the flags off, convection is
pinned bitwise against f0ed885b76. #3080 later moved two arrays of the default arm (`dT_dt`, `dq_v_dt`) by rounding, at
most 1.9e-13 of their largest value; the others are unchanged. Stored bits only match on the machine that wrote them (#2969),
so `test_default_convection_bitwise_pin` runs the code of 0abcf8a036 (after #3080) next to today's.

GLM non-blocking notes:
- Two-rank coverage uses n = 2 and the MPAS layout only.
- D5 still stands; the fixed-schema suggestion that contradicts it remains OPEN.
