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
5. Repo saturation adjustment at its smooth defaults (excess and qc-floor sharpness 1e4, the
   NWP option's values), measured in one cell (280 K, 1000 hPa, no condensate; review round 3):
   it condenses 2.78e-8 kg/kg cloud water and warms 6.9e-5 K in a sub-saturated cell, so vapour
   below 2.78e-8 kg/kg ends negative (qv 0 -> -2.78e-8). The default path passes the adjusted
   state through unclipped, as the merged NWP option does (vote V19); the hard path keeps
   cloud_mig's MAX(-q/dt) clip. A property of the shared repo function, not changed here.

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
