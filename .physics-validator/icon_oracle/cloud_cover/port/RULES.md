# ICON NWP cloud cover port — ForTress rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10-public 7de853356c, `mo_cldcov_koe.f90::cldcov_koe` through
`mo_cldcov_koe_public.f90` (`cldcov_koe_public_init`, `cldcov_koe_public`),
`mo_cover_cosmo.f90::cover_cosmo` (the branch `mo_nwp_cldcov_interface` CASE 3 calls:
`icldm_rad = 3`, `itype_wcld = 2`, `lprog_qi`, `p0 = 0`), `mo_cloud_cover.f90::cloud_cover_simple`
(cases 0 and 5), with `mo_granules_phys` constants after `init_satpres_coeffs` (itype 1 and 2).
gfortran 8.5.0 `-O0 -ffp-contract=off -fdefault-real-8`, plus a no-flag control build and a
`--coverage` build, all three bitwise equal on every banked output (jobs 11790677, 11790698,
11790734: 142/142 arrays each; job 11791254 after review round 1: 150/150). Wrapper `../oracle_wrapper.f90`; build and gates
`scripts/cluster/icon_physics/build_run_cloud_cover_oracle.sbatch`.
Port: `packages/atmosphere/legoesm/atmosphere/physics/clouds/icon_cloud_cover.py`.
Bitwise configuration: x64, glibc `exp` / `log` / `pow` via the `_exp` / `_log` / `_pow` hooks,
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`.

## Rules

The graupel ports' tables (`../../graupel_1mom/port/RULES.md` R1-R16,
`../../aes_muphys/port/RULES.md` A1-A6) apply unchanged, with:

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| C1 | `(ztt - c4les)**2` (integer literal) in `dqsdt` | real(8), -O0 | `d * d` (R3); mutant `exp(2 log d)` fails the compare. glibc `pow(d, 2)` is exact, so it is NOT a control |
| C2 | `deltaz**3` | -O0 `__powidf2` | `x * (x * x)` (R4) |
| C3 | `rd`, `alv`, `grav` from `mo_granules_phys` | ICON values differ from `legoesm.constants` | module `_ICON_*` constants; `rv`, `cpd`, `tmelt` are the repo's (equal) |
| C4 | tuning values entering divisions (`tune_*`, `taudecay`) | non-power-of-two divisors | traced through `icon_cloud_cover_constants` (R6, GLM note) |
| C5 | `cldcov_koe_init(first_init=.FALSE.)` | EPS re-init copies only `tune_box_liq`, `tune_box_liq_asy`, `tune_thicklayfac` | `icon_koe_config_update`; oracle variant `koe_reinit` re-inits with `tune_sgsclifac = -1` in the input, not copied |
| C6 | `clc_con = 0` before the column loop | whole array | zeroed whole (vote W6); other INOUT arrays kept outside `istartrad:iendparrad`, `kstart:ke` |
| C7 | `kctop(i) - 1`, `kcbot(i) + 1` neighbour reads | fixtures `2 <= kctop <= ke-1` | indices clipped (vote W3); edge UNCOVERED |
| C8 | presence test `q > floor` | traced | `sw.pres`: C1 ramp over `floor < q < floor + presence_width` |
| C9 | absence test `q < floor`, `q <= floor` | traced | `sw.le("presence_width", ..., q - floor, 1)` = 1 - presence band; exactly 1 at `q <= floor`. Repair: job 11790677 ramped it on the threshold side and gave 0.97 cloud cover to a cell with no condensate |
| C10 | inclusive comparison `a <= b` | traced | `sw.le(comparison, ..., a - b, |a| + |b|)`: exactly the hard value at the tie. Repair: `pgeo/g <= zsc_top` ties exactly at the inversion level, and the strict form dropped the stratocumulus enhancement there (gap 0.24 in cc_tot) |
| C11 | integer / logical inputs (`ktype`, `kcinv`, `kctop`, masks) | state-independent selections | not smoothed (vote V9) |

## Evidence

- Hard limit vs oracle: 21 fixtures (15 cldcov_koe config / call variants incl. distinct decay
  times, 3 cover_cosmo, 3 cloud_cover_simple) BITWISE, jobs 11790677, 11790698, 11790734 (20),
  11791254 (21, banked). Mutant controls `pow`
  (`x**y` as `exp(y log x)`) and `dqsdt` (C1): NOT bitwise, rc 4.
- Coverage (gcov -b -c, `banked/coverage.txt`): every line of `mo_cldcov_koe.f90` and
  `mo_cldcov_koe_public.f90` executed. UNCOVERED arms (never taken by the fixtures):
  mo_cldcov_koe.f90 :354 (one `ktype` / `peis` arm of the shallow-cumulus regime), :377, :450,
  :471, :507, :541 (one arm of a MIN/MAX each), :417 (one arm).
  `mo_cover_cosmo.f90`: every `icldm_rad` branch except 3 (not called by ICON NWP, vote V2:
  lines 261-345, 466-528 never executed), the anvil test :225, the thin-cirrus test :441 and
  the stability test :498 one arm each, `kctop` at the column edge (C7). `luse_core` paths (vote V3) not ported.
  Lines listed by gcov for subroutine headers are array-descriptor branches, not source arms.

## KNOWN DIFFERENCES

1. RULE 5 smooth default vs hard limit, per fixture column, stored in
   `tests/atmosphere/clouds/unit/icon_cloud_cover_smooth_gaps.json` (job 11790734).
   Gap = max over output arrays of max |soft - hard| / max |hard| over the fixture.
   Largest per field (job 11791254; `smooth_gaps.py` prints the cell): presence 0.56
   (`simple_gridscale` cc_tot: qc = 0, qi = 1.046e-8, i.e. 0.46e-9 above zcldlim inside the
   1e-9 band; hard 1, smooth 0.44); temperature 0.19 (`cosmo_*` clc_sgs on a constructed
   column with the surface theta jump inside 0.1 K); positive part 0.026 (`koe_shallow_cu`
   qi_tot); comparison 0.019 (`koe_turb_clc2` ttend_clcov); limiter 4.6e-3 (cc_tot 0.9997 vs
   0.9951). All fields at default: 568 columns with a gap, max 0.56. The fixtures are built
   to put cells inside every band; the size on real ICON input is not measured (vote V7).
   In the differentiable mode cc_tot also passes a smooth min with 1 (the smooth max
   overshot 1 by up to limiter_rel_width/4; vote Y1). The strict absence test `qc < zeps`
   gives 1 at an exact tie in the smooth mode (hard 0).
   Hard limit recovered by `ICON_CLOUD_COVER_HARD_LIMIT` (all five width fields 0).
2. Not wired into `compute_cloud_properties`: `cldcov_koe` needs the turbulence scheme's
   saturation-deficit variance `rcld`, convective detrainment / updraft / core fields, EIS,
   the inversion index, droplet number and (default `lsgs_cond`) the carried `qc_sgs`;
   `cover_cosmo` needs `rcld`, the convective top / base and the ground temperature. No lane
   produces them; wiring is an open user question.

## Votes (2026-12-16; author / GLM glm-5.4 / codex low effort; files in
`/burg/glab/users/pg2328/_icon_oracle_build/cloudcover_votes/`)

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| V1 | one module `clouds/icon_cloud_cover.py` for all three routines | A | A | A | A |
| V2 | cover_cosmo: only the branch ICON NWP calls (icldm_rad 3) | A | A | A | A |
| V3 | KOE namelist branches static config; drop `luse_core` | A | A | A | A |
| V4 | `qc_sgs` explicit in/out argument, no state field | A | A | A | A |
| V5 | ICON saturation formulas / constants in-module | A | A | A | A |
| V6 | reuse the five icon_switches widths and defaults | A | A | A | A |
| V7 | synthetic fixtures on every branch + config variants, no ICON input | A | A | A | A |
| V8 | bitwise with glibc hooks + XLA flags, subnormal exception | A | A | A | A |
| V9 | integer inputs not smoothed | A | A | A | A |
| V10 | `pow` base guarded with `sw.safe` | A | A | A | A |
| V11 | RULE 5 tests per width field x per fixture column | A | A | A | A |
| V12 | INOUT outputs unchanged above `kstart` | A | A | A | A |
| W1 | `itype_satpres` config {1, 2}, default 1, fixtures both | A | A | A | A |
| W2 | constants as traced pytree | A | A | A | A |
| W3 | clip `kctop` neighbour indices; fixtures interior; edge UNCOVERED | A | A | A | A |
| W4 | static `iv_start` / `iv_end` | A | A | A | A |
| W5 | `icon_koe_config_update` + oracle double-init variant | A | A | A | A |
| W6 | `clc_con` zeroed whole | A | A | A | A |
| X1 | absence tests as 1 - presence band (rule C9) | A | A | A | A |
| X2 | inclusive comparisons with the `le` step (rule C10) | A | A | A | A |
| Y1 | differentiable mode: cc_tot through smooth min with 1 | A | A | A | A |
| Y2 | extra KOE variant with distinct decay times (1200/1800/2400 s) | A | A | A | A |
| Y3 | document "inputs finite everywhere" (vs safe operands in inactive cells) | A | A | B | A |
| Y4 | document double-build parity for REAL(vp) outputs | A | A | A | A |
| Y5 | thin bottom layers in the synthetic grid (vs separate cover_cosmo fixture) | A | A | B | A |
| Z1 | config raises when tune_cu_alfa > 0 and tune_cu_cdnc <= 50e6 (ICON divides by tune_cu_cdnc - 50e6) | A | A | A | A |
| R1 | (retroactive; was UNASKED) cover_cosmo fixture columns 4-7 surface theta jumps -0.02/-0.05/-0.08/-0.15 K (three inside the 0.1 K band, one outside) | A keep | A | A | A |
| R2 | (retroactive; was UNASKED) oracle build directories per Slurm job instead of one shared folder | A keep | A | A | A |

## Review record

- Round 1 (head d0aad9219a): codex FIX (11 findings), GLM FIX (12). Fixed: ice-diag-2 sqrt
  adjoint at qni = 0; shallow-cumulus inactive arm literal 0; cover_cosmo temperature band on
  the unweighted jump; cc_tot overshoot (Y1); compare shape / bool / empty checks; non-finite
  fixtures fail; byte-exact INTENT(IN) incl. cfg; finite hard side in the gaps; omitted-widths
  test; distinct decay times (Y2); non-bottom sigma > 0.95 arm covered (Y5); docs (Y3, Y4, tie).
  Rejected with evidence (GLM agreed): pow base never Inf (deltaq >= dq1 tune_box_liq qlsat > 0);
  fraction sign tests use an absolute 0.01 band (scale 1), not a relative one; zdthdz is a layer
  theta difference in K; safe() is the identity in hard mode; positive_part_rel(0) = 0 exactly.
  Into the wiring question: index inputs (kcinv, kctop, ktype) come from state-dependent
  selections once wired; EIS, inversion index, ground T and CDNC are derivable or config, the
  missing producers are the turbulence saturation-deficit variance and the convective fields.
- Round 2 (head 01b6a66218): codex FIX (6), GLM FIX (3 blocking). Fixed: Z1 config error;
  hard compare requires equal dtypes and compares `lstratocumulus` as booleans; tests for
  variant configs differing from the default, finite VJP w.r.t. qni / rho / deltaz with
  qni = 0 (ice diag 2), finite gradients of the cc_tot combination at (0,0), (1,1), band
  edges, cc_tot in [0, 1] on every KOE fixture; convective factor moved to the COSMO block.
  Rejected: GLM 0/0 in smooth max at a = b = 0 (core.smooth._unit_ramp divides only inside the
  band, double where; test added); GLM width -> 0 form mismatch (hard mode is the same
  Switches path with fmax / fmin; the extra min only exists when a width is > 0); codex writes
  to the wrapper's converted integer / logical copies (they are passed to INTENT(IN) dummies,
  which gfortran refuses to assign at compile time).
- Round 3 (head 7c348c59aa): GLM SHIP. codex FIX (3): the cc_tot interval test checked the
  caller's sentinel outside the computed range (pytest on deb956da89: 1 failed, 415 passed;
  now checks the range and that the sentinel is kept); decay-time variant now asserts each
  convection type detrains and changes the oracle cover; smooth-mode compare keeps the
  boolean-vs-numeric check for every field but `lstratocumulus`. All fixed.
- Round 4 (head b7b9ed547e): codex FIX (2). Fixed: build directories per job (concurrent
  jobs shared `_icon_oracle_build/build/cldcov_*`). Not fixed, recorded in the docstring:
  with the stratocumulus enhancement active (non-default `tune_sc_eis`), `2 - sc_exp < 1` and
  ICON's own signed power `|zaux|**(2 - sc_exp)` has an infinite slope at `zaux = 0`; the port
  gives a zero derivative at that point. It is ICON's function, not a switch, so RULE 5's
  width fields do not cover it; smoothing it would be a new side decision (open).
