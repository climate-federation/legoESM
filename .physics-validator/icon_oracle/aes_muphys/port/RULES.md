# ICON AES muphys graupel port — ForTress rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10-public 7de853356c, `mo_aes_graupel.f90::graupel_run`,
`mo_aes_thermo.f90` (`qsat_rho`, `qsat_ice_rho`, `internal_energy`,
`T_from_internal_energy`, `saturation_adjustment` for the sequence-gap oracle only),
`mo_cloud_mig.f90::cloud_mig`; gfortran 8.5.0 `-O0 -ffp-contract=off -fdefault-real-8`
(the NWP harness flags), plus a no-flag control build and a `--coverage` build, all three
bitwise equal on every banked output (job 11774351: 117/117 arrays each).
Port: `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_aes_graupel.py`.
Bitwise configuration: x64, glibc `exp` / `log` / `pow` via the `_exp` / `_log` / `_pow`
hooks, `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`.

## Rules

The NWP port's table (`../../graupel_1mom/port/RULES.md`, R1-R16) applies unchanged, with:

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| A1 | `x ** 2.0_wp`, `** 3.0_wp`, `** 4.0_wp`, `** 0.5`, any REAL exponent | real(8), -O0 | `_pow(x, y)`: gfortran calls glibc `pow` for every REAL exponent, also integer-valued ones (checked on -O0 assembly with a `selected_real_kind(12,307)` probe; `kind(1.d0)` under `-fdefault-real-8` is real(16) and calls `powq`, not used here). NWP R3/R4 (`x*x`, `__powidf2`) are for INTEGER literals only. |
| A2 | `LOG(x)` in `vm`, `cloud_to_rain`, `rain_to_vapor` | real(8) | `_log` hook (glibc) in the bitwise run |
| A3 | PARAMETER folds (`tmelt**(-b)`, `ami**(-1/3)`, `SQRT(v0s/nu)`, `(x3+1)**2.0`) | compile time (MPFR) | host Python with glibc `pow` / `math.sqrt` (`icon_aes_graupel_constants`); bitwise confirmed by the oracle compare |
| A4 | `qnc(ivstart)` in `cloud_to_rain` | every column | `fields.qnc[iv_start]` (fixture `qnc_varying` with ivstart 2 checks it) |
| A5 | `kmin` from the ORIGINAL state, `k >= MINVAL(kmin)` | phase 1 before phase 2 | cumulative OR over levels from `k_start` of the input presence |
| A6 | gfortran `SUM(sx2x(iqx,:))` | -O0 | `0.0 + a1 + ... + a6` in index order (`_fsum`) |
| R16 | subnormal values | XLA CPU FTZ+DAZ | real-input fixture: 4 cells where port and oracle are both subnormal; compare reports them by name, every other cell bitwise (vote V15) |

## Evidence

- Hard limit vs oracle (job 11780976, head b49ddad034; again job 11781917, head 81b379498b): `base`, `dt180`, `cia_half`, `subdomain`,
  `qnc_varying` BITWISE; `icon_input` (real ICON input, 160x70) BITWISE except 4 subnormal-only
  cells. Mutant control (`pow` as `exp(y log x)`): NOT bitwise on every fixture (the compare can fail).
- Coverage (gcov -b -c, job 11774351; `banked/coverage.txt`, re-parsed in review round 3 because
  the parser missed gcov -c's `taken 0` lines and had reported no untaken branch). Every line of
  `mo_aes_graupel.f90` and `mo_cloud_mig.f90` executed except `graupel_init` / `graupel_finalize`
  (print-only). UNCOVERED branch arms (the fixtures never take them, so the bitwise result does not
  cover them): mo_aes_graupel.f90:293 (`sink > stot` with `q <= qmin`), :444 (vm CASE DEFAULT),
  the MIN/MAX arms at :491, :567, :634, :731, :733 (`evap_max` never binds), :823; mo_cloud_mig.f90
  :227-232 (the `-q/dt` arm of the tendency MAX never binds). The other listed lines (subroutine
  headers mo_aes_graupel :100-101, :377, mo_cloud_mig :28-49) are gfortran's array-descriptor
  branches, not source arms. UNCOVERED in `mo_aes_thermo.f90`: `potential_temperature`, `dewpoint_temperature`,
  `specific_humidity`, `dqsatdT`, `dqsatdT_ice`, `vaporization_energy`, `sublimation_energy`
  (never called by graupel_run / cloud_mig; not ported). Untaken arms in `mo_aes_thermo.f90`:
  :145 (the `0.0` arm of `qce = MAX(qve + qce - qx, 0)` in `saturation_adjustment`, the
  adjustment cloud_mig runs; not ported, replaced by the repo adjustment, so no port code
  depends on it), :253 and :262 (inside `dewpoint_temperature`, never called), :63 (subroutine
  header, array-descriptor branch).

- check_grads exemptions, FD step sweep (`port/grad_sweep.py`, round 4): the cotangent projection
  check_grads uses (same RandomState(0) tangent and cotangent), central FD vs the VJP, x64.
  FD converges to the VJP in every exempted case. Large eps (1e-2 .. 1e-5, and 1e-7 for AES)
  cross band edges and are non-monotone; from 1e-8 to 1e-11 the error falls 10x per decade (O(eps)
  truncation at C1 edges) until round-off. check_grads' single eps 1e-7 therefore cannot certify
  these fields; AES comparison asserts the convergence instead (vote V23), NWP keeps its exemption.

  | eps | AES comparison (56e22f0f0b) | NWP comparison (main 3e01f2fcd4) | NWP presence (main) |
  |---|---|---|---|
  | <t, VJP(c)> (value) | 41.868211730 | 51.443648726 | 29.972753387 |
  | 1e-6 | 2.2e-2 | 1.2e-2 | 3.4 |
  | 1e-7 | 2.2e-1 | 1.2e-3 | 3.4e-1 |
  | 1e-8 | 5.1e-2 | 1.2e-4 | 3.4e-2 |
  | 1e-9 | 5.1e-3 | 1.1e-5 | 3.4e-3 |
  | 1e-10 | 5.1e-4 | 9.8e-7 | 3.4e-4 |
  | 1e-11 | 4.8e-5 | 2.8e-5 (round-off) | 4.3e-5 |
  | 1e-12 | 6.9e-7 | 2.3e-4 (round-off) | 1.1e-4 (round-off) |

  Three more directions (RandomState seeds 1-3, GLM r4): AES comparison reaches 7.8e-6, 1.1e-4,
  9.7e-6 at eps 1e-11 (10x per decade from 1e-8); NWP comparison 2.0e-6, 1.3e-5, 7.8e-7 by 1e-9..1e-10
  (logs port_logs/sweep2_{aes,nwp}_cmp.out). No eps-independent floor in any direction.
  (relative difference |<FD(t), c> - <t, VJP(c)>| / |<t, VJP(c)>|; eps 1e-2..1e-5 cross band
  edges and differ by O(1); logs port_logs/sweep_{aes_cmp,nwp_cmp,nwp_pres}.out)

## Reuse (user 2026-12-15: no redundancy)

- No NWP physics kernel is bitwise-reusable: the AES code is a separate rewrite (different
  process functions, constants, cv heating); NWP inlines its processes.
- Reused: the RULE 5 switch primitives and width fields (moved unchanged from `icon_graupel.py`
  to the public `icon_switches.py`); ICON's density-based saturation humidity as one shared
  `icon_switches.qsat_rho` (NWP had it inline twice, AES needs it for qsat_rho / qsat_ice_rho,
  vote V10; NWP stays bitwise); the repo saturation adjustment `saturation_adjustment_gsam`
  and its three config fields, as the NWP option (vote V42 Q1); the NWP synthetic fixtures.
- ICON's AES `saturation_adjustment` and `dqsatdT_rho`: not ported — replaced by the repo
  saturation adjustment (user 2026-12-15).

## KNOWN DIFFERENCES

1. RULE 5 smooth default vs hard limit (per-column gaps stored in
   `tests/atmosphere/microphysics/unit/icon_aes_graupel_smooth_gaps.json`, job 11781917, after votes V17-V19).
   Gap = max over arrays of max |soft - hard| / max |hard| over the fixture.
   Real ICON input, all fields at default: T 1.1e-3 K, qv 2.9e-8, qc 1.7e-11, qi 2.0e-7
   (3 % of its max), qr 1.7e-6 (11 %), qg 1.5e-6 (3 %), surface rain 8e-12 kg/m2/s.
   The gap metric reaches 4.7e3 on surface graupel flux only because ICON's maximum there is
   4.4e-18 kg/m2/s (port 2e-14). Synthetic fixtures (cells placed on every threshold):
   presence 0.64, temperature 0.60, limiter 5.0e-2 (dt180), positive part 1.3e-3,
   comparison 2.1e-5. Hard limit recovered by
   `ICON_AES_GRAUPEL_HARD_LIMIT` (all five width fields 0).
2. Sequence (`port/sequence_gap.py`, job 11780976): the scheme vs ICON's cloud_mig
   (ICON satad -> graupel -> satad), same inputs. Real ICON input: max |dT| 0.021 K per 30 s;
   relative to ICON's largest tendency: dT 1.73, dqv 2.73, dqc 1.64 (tendencies are small
   there), precipitation 3e-9 (hard) / 3.7e-6 (default). Synthetic: up to 13.4 K, all from the
   adjustment (repo adjustment alone vs ICON's: 13.4 K). ICON's adjustment holds density and
   internal energy fixed; the repo's holds pressure and uses c_pd, with a 5000 Pa gate.
3. Differentiable mode, structural (votes V17-V19): the sink limiter scales every row by
   stot / MAX(stot, tot) (ICON: only IF tot > stot), the sink is the row sum for every species
   (ICON gates i/s/g on is_sig_present; their rows are 0 there), and updated mixing ratios and
   the tendencies are not clipped at 0 (the limiter keeps them >= 0 to round-off). Before the
   change the default created or destroyed water (`port/cell_closure.py`, job 11781822): cell
   up to 3.3e-3 of max total water (synthetic), 1.2e-7 (real input); column 1.2e-3. Hard form
   and, after the change, default: per-column closure <= 1e-12 (test_column_water_closes).
4. Sedimentation in the presence band (vote V20): wherever the cumulative presence weight `run`
   is fractional (it is 1 - prod(1 - p) over the species' presence weights from kstart down, so
   it stays fractional below a level with a hydrometeor in the presence band until a weight
   reaches 1), T, pflx and eflx are blended by `run` separately from the species update:
   pflx = run * flux + (1 - run) * input pflx. Water closes (linearity); internal energy does
   not exactly. Not measured.
5. CLOSED 2026-12-16: the repo saturation adjustment condensed 2.78e-8 kg/kg in every
   sub-saturated cell at its smooth defaults (negative vapour in dry air).  Its excess and floor
   are now one-sided C1, so it condenses nothing at or below saturation (user: "this should not
   be possible").  `../../graupel_1mom/port/dry_column_probe.py` on this option: the old code
   reached min q_v -2.5e-7 and 1.2e-6 kg/m^2 of precipitation from a fully dry column over 1000
   60 s calls; the new code leaves it exactly dry.

## Votes (2026-12-15; author / GLM glm-5.4 / codex low effort)

| id | question | author | GLM | codex | result |
|---|---|---|---|---|---|
| V1 | fixtures cia 0.5 and varying qnc with ivstart 2 | a keep | a | a | keep |
| V2 | branch coverage by a gcov build checked bitwise vs the -O0 oracle | a | a | a | keep |
| V3 | constant-volume heating ported exactly, no cp option | a | a | a | no option |
| V4 | width defaults = NWP's | a | a | a | reuse |
| V5 | cia excluded from trainables (as NWP tune_*) | a | a | a | exclude |
| V6 | smooth scales: sign split |prefactor|(|qv|+|qsat|); dvsw+qc |qv+qc|+|qsat|; clip_q |q|+|dq dt| | a | a | a | these |
| V7 | cloud_mig tendency MAX((new-old)/dt, -old/dt) as (positive_part(new) - old)/dt | a | a | a | this |
| V8 | sedimentation k >= kmin as cumulative OR of presence | a | a | a | this |
| V9 | melt gate t > MAX(tmelt, tmelt - tx dvsw0) as AND of two T steps | a | a | a | this |
| V10 | shared public qsat_rho helper (NWP's 2 inline sites + AES) | a | a | a | factor |
| V11 | precipitation = rain+ice+snow+graupel; pre_gsp not returned | a | a | a | this |
| V12 | gradient tests: FD ladder + check_grads order 1 rev (NWP exemptions if needed) | a | a | a | this |
| V13 | jit parity rtol 1e-9 atol 1e-18 | a | a | a | keep |
| V14 | sequence gap on the banked cloud_mig fixtures | a | a | a | this |
| V15 | real-input fixture kept in the bitwise test, subnormal-only cells reported | a | a | a | keep |
| V16 | sign-gated branches on one-sided weights (NWP dep_pos/dep_neg), band inside the valid side | a | a | a | one-sided |
| V17 | smooth sink limiter: NWP pattern, stot / smooth MAX(stot, tot) on every row | a | a | a | NWP pattern |
| V18 | smooth sink = row sum for every species (no sig gate) | a | a | a | row sum |
| V19 | no clip of updated q / tendency in the differentiable mode | a | a | a | no clip |
| V20 | sedimentation run-blend energy: record as known difference, no fix | a | a | a | record |
| V21 | per-column water closure test tolerance 1e-12, hard and default | a | a | a | 1e-12 |
| V22 | temperature gradient test at cells on T thresholds (C1 band edge, FD error 10x/decade): accept first-order convergence, no check_grads there | a | b (shift T inside band) | a | a |
| V23 | comparison-field check_grads replaced by an asserted FD sweep on its own projection: min r <= 1e-3 and >= 5x drops 1e-8 -> 1e-10 | b | b | a | b |

## Stage 4 (2026-12-20): unused mo_aes_thermo helpers mapped to repo equivalents (vote Q10 author a / GLM a / codex c -> a; graupel_init/finalize Q11 a/a/a)

The seven unused helpers are mapped in `docs/icon_port/icon_inventory.json` (commit `0154ae3780`). The mappings identify existing implementations for future callers. ICON AES `graupel_init` and `graupel_finalize` have no state and only print messages (`mo_aes_graupel.f90:89–97`).

| ICON AES helper in `mo_aes_thermo.f90` | Repository equivalent | Constants, formula and guards |
|---|---|---|
| `potential_temperature` (226–237) | `thermodynamics.potential_temperature_from_temperature` | Both evaluate `T * (p_ref / p) ** (R_d / c_pd)`. The repo uses a power and ICON uses exp/log. The repo uses dry gas constant 287.05 versus ICON's 287.04 J/(kg K). Both use 100,000 Pa and 1004.64 J/(kg K) for reference pressure and dry heat capacity. The repo floors temperature at 50 K and clips pressure to 1–20,000,000 Pa. ICON uses the inputs directly. |
| `dewpoint_temperature` (241–264) | `thompson_wrf._t_dew` | WRF liquid fit uses mixing ratio with a `1e-8` offset and epsilon 0.622 to compute vapour pressure before the log fit. ICON uses specific humidity and the liquid or ice Tetens coefficients according to ambient temperature. ICON caps the result at ambient temperature. WRF takes no ambient temperature argument. |
| `specific_humidity` (268–281) | `thermo._specific_humidity_from_esat_cam` | Both use `epsilon * e / (p - (1 - epsilon) * e)` in the uncapped limit. The repo uses the shared epsilon from its gas constants and the CAM cap at vapour pressure equal to total pressure (smooth by default, exact with infinite sharpness). ICON uses its gas constants and the uncapped ratio. |
| `dqsatdT` (345–353) | `thermo.saturation_specific_humidity_dT` | The repo differentiates the Bolton liquid fit and its specific-humidity conversion with a JVP (Bolton uses 611.2 Pa and 17.67 where ICON Tetens uses 610.78 Pa and 17.269), including the 150 K temperature floor, softplus denominator floor and smooth mixing-ratio cap. ICON takes precomputed saturation specific humidity and evaluates the analytic slope of its liquid Tetens fit directly. |
| `dqsatdT_ice` (357–365) | `thermo.nemo_si3_dq_sat_dt_ice` | The repo takes temperature and pressure and uses the NEMO Goff–Gratch ice curve, its constants and evaluates the slope at the temperature floored to 180 K. ICON takes precomputed saturation specific humidity and evaluates its ice Tetens slope without a temperature floor. |
| `vaporization_energy` (369–377) | `icon_graupel.icon_latent_heats(variable=True)`, first result | Same temperature-linear internal-energy form once ICON AES's `cvv = cpv - rv` is substituted. The repo uses the ICON NWP vapour heat capacity 1850 versus AES 1869.46 J/(kg K). The reference latent heat and liquid heat capacity agree. Both evaluate the linear expression directly. |
| `sublimation_energy` (381–389) | `icon_graupel.icon_latent_heats(variable=True)`, second result | Same temperature-linear internal-energy form with the `-rv*T` term. The repo uses vapour heat capacity 1850 versus AES 1869.46 J/(kg K). The reference latent heat and ice heat capacity agree. Both evaluate the linear expression directly. |

## Stage 5 (2026-12-21, stream small-rem): mo_aes_thermo helpers ported; Stage 4 mapping withdrawn

The Stage 4 repo mappings are not equivalent (different constants and guards, table above), so they cannot count as mappings with an equivalence test. Votes in `/burg-archive/glab/users/pg2328/_codex_icon_review/small-rem/vote1.txt` (Claude / GLM glm-5.4 / codex, codex job 11902664):

| vote | decision | Claude | GLM | codex |
|---|---|---|---|---|
| Q1 | port the 7 helpers bitwise into `icon_aes_graupel.py` with ICON AES constants; oracle = new BIND(C) entries in this wrapper; Stage 4 table kept as "not equivalent" cross-reference | a | a | a |
| Q2 | `dewpoint_temperature` smooth default: phase `TK > tmelt` C1 step over `temperature_width_K`; `MIN(TK, td)` via `smooth_min_c1` with `limiter_rel_width`; widths 0 = ICON | a | a | a |
| Q3 | fixtures: deterministic T/p/qv grid incl. tmelt and tmelt±0.1, plus the real 160x70 `icon_input`; 0 ULP eager and jit | a | a | a |
| Q4 | two mutants: potential temperature via power; dewpoint with c3les/c3ies swapped | a | a | a |
| Q5 | `saturation_adjustment`, `dqsatdT_rho` stay not ported, replaced by `saturation_adjustment_gsam` (user 2026-12-15); no equivalence test | a | a | a |
| Q12 | `graupel_init` / `graupel_finalize` stay N/A (print-only) | a | a | a |

Votes Q13 (oracle compiles a copy of `mo_aes_thermo.f90` with the single line `PUBLIC :: dqsatdT, dqsatdT_ice`; both helpers are PRIVATE and uncalled in ICON 2026.10) and Q14 (Cariolle mutant `pi*lat/180`): Claude a / GLM a / codex a.

Evidence (pinned oracle job 11902824 at `06989124c7`, banked here; pinned pytest job 11902926 at `73ce12141a`): all 7 helpers 0 ULP eager and jit on the synthetic grid (900 points, incl. tmelt and tmelt±0.1) and the real 160x70 input; both mutants fail; the 10 existing fixtures and `meta.json` are byte-identical under the patched build; oracle/noflag/cov 131/131 bitwise; gcov: every line of the 7 helpers executed and both dewpoint branches taken (`banked/coverage.txt`, `banked/mo_aes_thermo_visibility.diff`).

KNOWN DIFFERENCE (default widths, `tests/atmosphere/microphysics/unit/icon_aes_thermo_helpers_smooth_gaps.json`, 1e-6 rel / 1e-12 abs): `dewpoint_temperature` phase blend over [tmelt, tmelt+0.1 K] max 2.218691 K (synthetic; 0 on real input), smooth MIN max 0.478764 K synthetic / 0.685131 K real. Widths 0 recover ICON.

Review (final head): Claude SHIP; GLM SHIP on the helper diff, FIX on one point (prove `test_no_saturation_reimpl[_icon_2mom.py]` pre-existing) resolved: it fails identically on main `f0ed885b76`; this branch does not touch that file. Gemini unavailable (403); GLM full-diff prompts timed out twice, so GLM reviewed the diff in two parts.
