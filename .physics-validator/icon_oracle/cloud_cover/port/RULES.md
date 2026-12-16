# ICON NWP cloud cover port — ForTress rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10-public 7de853356c, `mo_cldcov_koe.f90::cldcov_koe` through
`mo_cldcov_koe_public.f90` (`cldcov_koe_public_init`, `cldcov_koe_public`),
`mo_cover_cosmo.f90::cover_cosmo` (the branch `mo_nwp_cldcov_interface` CASE 3 calls:
`icldm_rad = 3`, `itype_wcld = 2`, `lprog_qi`, `p0 = 0`), `mo_cloud_cover.f90::cloud_cover_simple`
(cases 0 and 5), with `mo_granules_phys` constants after `init_satpres_coeffs` (itype 1 and 2).
gfortran 8.5.0 `-O0 -ffp-contract=off -fdefault-real-8`, plus a no-flag control build and a
`--coverage` build, all three bitwise equal on every banked output (jobs 11790677, 11790698,
11790734: 142/142 arrays each). Wrapper `../oracle_wrapper.f90`; build and gates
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

- Hard limit vs oracle: 20 fixtures (14 cldcov_koe config / call variants, 3 cover_cosmo,
  3 cloud_cover_simple) BITWISE, jobs 11790677, 11790698, 11790734. Mutant controls `pow`
  (`x**y` as `exp(y log x)`) and `dqsdt` (C1): NOT bitwise, rc 4.
- Coverage (gcov -b -c, `banked/coverage.txt`): every line of `mo_cldcov_koe.f90` and
  `mo_cldcov_koe_public.f90` executed. UNCOVERED arms (never taken by the fixtures):
  mo_cldcov_koe.f90 :354 (one `ktype` / `peis` arm of the shallow-cumulus regime), :377, :450,
  :471, :496, :507, :541 (one arm of a MIN/MAX each), :390, :417 (one arm each).
  `mo_cover_cosmo.f90`: every `icldm_rad` branch except 3 (not called by ICON NWP, vote V2:
  lines 261-345, 377-382, 466-528 never executed), the anvil test :225 and the `clc_con` floor
  :230 one arm each, `kctop` at the column edge (C7). `luse_core` paths (vote V3) not ported.
  Lines listed by gcov for subroutine headers are array-descriptor branches, not source arms.

## KNOWN DIFFERENCES

1. RULE 5 smooth default vs hard limit, per fixture column, stored in
   `tests/atmosphere/clouds/unit/icon_cloud_cover_smooth_gaps.json` (job 11790734).
   Gap = max over output arrays of max |soft - hard| / max |hard| over the fixture.
   Largest per field (fixture): presence 0.56 (`simple_*`: the constructed cell qc = qi = 5e-9,
   whose sum sits in the band above zcldlim), 0.37 (`koe_ice_diag2`); temperature 0.26
   (`cosmo_*`: the four constructed columns with the surface theta jump inside 0.1 K);
   comparison 0.031 (`cosmo_*`); positive part 0.023; limiter 3.5e-3. All fields at default:
   536 columns with a gap, max 0.56. These are fixtures built to put cells inside every band;
   the size on real ICON input is not measured (no ICON input fixture, vote V7).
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
