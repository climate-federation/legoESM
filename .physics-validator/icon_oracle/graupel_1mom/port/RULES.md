# ICON graupel port — ForTress translation rules (CLAUDE.md RULE 6)

Oracle: ICON release-2026.10-public 7de853356c, `gscp_graupel.f90::graupel`,
`gscp_data.f90::gscp_set_coefficients` (igscp=2), `mo_granules_phys.f90::init_satpres_coeffs`;
compiled gfortran 8.5.0 `-O0 -ffp-contract=off -fdefault-real-8`, glibc 2.28, Xeon Gold 6226R
(`liboracle.so`, fixtures banked by job 11729941). Port:
`packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_graupel.py`.
Bitwise configuration: x64, glibc `exp` via the `_exp` hook (host callback),
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`.

## Rules (Fortran pattern | guard | JAX emission)

| id | Fortran pattern | guard (where claimed correct) | JAX emission |
|---|---|---|---|
| R1 | `EXP(x)` | real(8); runtime arg | `_exp(x)`; bitwise only when `_exp` = glibc exp (XLA CPU exp ≠ glibc) |
| R2 | `MAX(a,b,...)` / `MIN(a,b,...)` | real(8), gfortran 8 -O0 | `_fmax/_fmin`: m=a; per b: `where((b>m)\|isnan(m), b, m)` (`<` for MIN) |
| R3 | `x**2` | real, integer literal 2 | `x*x` (gfortran inlines) |
| R4 | `x**3`, `x**4` | real, integer literal, -O0 | `_powi3` = x*(x*x); `_powi4` = (x*x)*(x*x) (libgcc `__powidf2`) |
| R5 | `LOG`, `SQRT` | real(8) | `jnp.log`, `jnp.sqrt` (bitwise with glibc, measured) |
| R6 | `a / const` | const not a power of two | const passed TRACED (XLA folds `x/lit` to `x*(1/lit)`) |
| R7 | `a*b+c` | any | no FMA: ISA cap SSE4_2 in the bitwise run |
| R8 | `A/(B/C)`, `(A/B)/C` | any | Fortran order kept in source; algsimp disabled in the bitwise run (XLA reassociates) |
| R9 | `IF (cond) THEN x = e` | cond on traced state | `x = where(cond, e, x_prev)`; both arms evaluated, the unselected arm's NaN/Inf never selected |
| R10 | `DO k = kstart, ke` with carried `zpk*, zprv*, zvz*` | k-outer (no `__LOOP_EXCHANGE`) | `lax.scan` over levels top→bottom; carry = sedimentation fluxes/speeds, previous-level state; `x_dn` = level k+1 INPUT |
| R11 | 1-based `ivstart:ivend`, `kstart:ke` | inclusive Fortran bounds | 0-based `iv_start = ivstart-1`, `iv_end = ivend` (exclusive), `k_start = kstart-1` |
| R12 | `GAMMA`, `**` real, `EXP/LOG` of constants in `gscp_set_coefficients` | host side, real(8) | Python + glibc via ctypes (`tgamma`, `pow`, `exp`, `log`); MPFR compile-time folds equal glibc for every folded argument (mpmath check: gamma(3.5), gamma(2.75), 273.15**-1.94, 130**(-1/3), log 10, log 0.5, exp(0.304*23)) |
| R13 | `INTENT(OUT) ddt_tend_*`, `INTENT(INOUT)` state | harness passes zero buffers | input arrays returned unchanged outside the computed range / when the diag flag is off |
| R14 | `make_normalized(v)` | non-OpenACC build (identity) | dropped (identity) |
| R15 | `lvariable_rain_n0`, `ithermo_water`, `use3dcdnc`, `ldass_lhn`, `l_cv`, diag flags | static per call | Python `if` on static flag (not traced) |
| R16 | subnormal operands/results | any | NO RULE POSSIBLE on XLA CPU: execution runs with FTZ+DAZ, no flag; recorded KNOWN DIFFERENCE, fixtures without subnormals only |

## Audit records

- R1 — source: all `EXP(` in gscp_graupel.f90 lines 641-1455. Evidence: `RESULT exp jit vs libm: 514441/600000 bitwise equal` (primitives_probe.py). Failure: default path differs (banked gap).
- R2 — source: e.g. :757 `MAX(MIN(tg-t0,0),-40)`, :1170 three-argument MAX. Evidence: `-fdump-tree-original` of fortran_lowering_probe.f90: `if (D.3777 < M.0 || M.0 unord M.0) M.0 = D.3777;` (MIN) and the `>` form for MAX; unit test `test_gfortran_minmax_rule`. Failure: signed-zero/NaN ties if order swapped.
- R3/R4 — source: :1304 `temp_c**2`, :1038 `(1-hlp)**3`, :1041 `**4`. Evidence: tree dump `__builtin_powi`; mutant D (`_powi4 = x*x*x*x`) must break bitwise (job log).
- R5 — evidence: `400000/400000 bitwise equal` (log, sqrt).
- R6 — evidence: `x/3.7 jit vs numpy: 68977/200000`. All non-exact constants are in the traced `coefs` pytree.
- R7 — evidence: default ISA `a*b+c 149987/200000`; SSE4_2 `200000/200000 bitwise equal`.
- R8 — found by counterexample (localize.py, base fixture, stage 1, `zzag = zqgk/zdtdh + ...` 1 ulp at level 0, cell 0). Evidence: `RESULT a/(b/c) jit vs numpy: 65456 / 100000` (algsimp on) vs `100000 / 100000` (algsimp off), xla_division_probe.py. Vote D10.
- R9 — every IF chain of sections 2-10; coverage of arms reached by the fixtures in `banked/coverage.json`.
- R10 — :660-1455; sedimentation reads `qr(iv,k+1)` etc. before level k+1 is updated (R10 `x_dn`).
- R12 — evidence: coefficient test `test_coefficients_bitwise_vs_oracle` over all graupel fixtures (zxiconv excluded: gscp3 only).
- R13 — votes D3; evidence: `no_diag` fixture bitwise.
- R16 — found by counterexample: `icon_input_graupel_2` (real ICON input, 160x70) differs only where the oracle keeps subnormals, e.g. qc(62,40): oracle 5e-324, port 0.0; qg(40,29): oracle 3.9627e-308 (input 3.9627e-308, intermediates subnormal), port 0.0. Probe `xla_denormal_probe.py`: `x*0.5` jit vs numpy 1/5 equal, jit all 0.0. XLA_FLAGS --help lists no CPU denormal option (only `--xla_gpu_ftz`). Failure: any column with subnormal mixing ratios.

## Votes (2026-12-14; author / GLM glm-5.4 / codex)

D1 glibc-exp hook + capped-ISA subprocess bitwise test, default gap recorded not asserted — a/a/a.
D2 0-based, exclusive end — a/a/a. D3 OUT arrays as inputs, unchanged outside region — a/a/a.
D4 host-side coefficients via ctypes libm — a/a/a. D5 param spec all excluded until differentiable stage — a/a/a.
D6 ICON-only constants as module `_ICON_*` — a/a/a. D7 this table at port/RULES.md — a/a/a.
D8 tests read the tracked banked npz — a/a/a. D9 `idbg` dropped — a/a/a.
D10 disable XLA algsimp in the bitwise test only (vs optimization barriers in module) — a/a/a.

## Not covered (UNCOVERED, not "passing")

satad (`mo_satad`), igscp ≠ 2, OpenACC `make_normalized`, `__LOOP_EXCHANGE` path, the
`lsuper_coolw = .FALSE.` arm (compile-time PARAMETER .TRUE.), arms the fixtures never reach
(see coverage.json), the default XLA path (round-off gap only, `default_path_gap.json`).

## RULE 5 stage votes (2026-12-14; author / GLM glm-5.4 / codex, codex low effort)

D23 differentiable mode applies the warm-cloud and cold-ice rate limiters (and the two
sublimation floors) unconditionally; the oracle gates them with IFs whose limited rates are
0 outside the gate (hard form identical; measured qr = 614 kg/kg from the partial blend) — a/a/a.
D24 gap scale = whole-fixture max |hard| per array (per-column scale gave 1e292 ratios on
~0 arrays) — a/a/a. D25 all-fields-default gap recorded (not asserted) — a/a/a.

D26 differentiable mode adds homogeneous freezing scfrz to the cloud-water limiter sum and
scales it by zcorr (hard form identical: zcorr = 1 where scfrz is non-zero) — a/a/a.
D27 rain-evaporation gate ramps on the subsaturated side (no negative evaporation) — a/a/a.
D28 forward-identical double-where guards for zero droplet number (masked autoconversion)
and zero nuclei (ice mass cap) — author a, GLM b, codex b -> b. D29 record (no code): `>=`
gates false at exact equality, snow-deposition cap blend inside the band, final MAX(0,x)
shaving — a/a/a.

D30 check_grads order 1 rev (C1 helpers: second derivative jumps at band edges; order 2
measured 9.5 % off, -1983.5 vs FD -2191.7 at eps 1e-7, ~20 min/field; order 1 passes) — a/a/a.

D11 five width fields by switch family (presence, temperature, limiter, positive part,
comparison); the three RULE 5 tests per field — a/a/a. D12 band-limited C1 helpers of
`legoesm.core.smooth`, exact outside the band (step_rel, min_rel/max_rel,
positive_part_rel, smooth_min_c1/max_c1 for the T clamp) — a/a/a. D13 defaults: relative
widths 0.01, temperature 0.1 K — a/a/a. D14 scales: a>b -> |a|+|b|; q>floor ->
max(floor, zqmin); MAX(0,x) and sign tests on sums -> sum of |terms|; carried fall speed
== 0 -> local fall speed — a/a/a. D15 AND product, OR 1-(1-a)(1-b), NOT 1-a, IF blend
exact at 0/1 — a/a/a. D16 NaN-safe double-where only in differentiable mode (any width
> 0); all-hard code unchanged — a/a/a. D17 gap = per fixture column, one field at
default vs all-hard, default XLA path, max over OUT arrays of max_k|d|/max_k|hard|,
JSON next to the test, plus zero pattern — a/a/a. D18 one all-hard bitwise run covers
every field's hard-limit test — a/a/a. D19 check_grads order 2 rev, 4 columns with the
field's largest gaps, atol 1e-6 rtol 1e-3 — a/a/(not asked: prompt cap). D20 end-to-end
loss = surface precip + mean T over 8 base columns, central FD on zcsg, zvz0i,
icesedi_exp, zceff_min at rel 1e-4 — a/a/(not asked). D21 eager vs jit rtol 1e-9 atol
1e-18 — a/a/a. D22 width fields excluded from `__param_spec__` (numerics) — a/a/a.

Sign switches derived from a product (`sidep_c`, `ssdep_c` = positive prefactor x
(qv - qsat_ice)) use the D14 comparison scale mapped through the prefactor
(prefactor x (|qv| + |qsat_ice|)).  Inert MAX/MIN kept hard (identity on their reachable
domain): the second MAX(0, .) on qr/qs/qi/qg (input already >= 0) and the ddt_tend_q*
MAX (the updated q is >= 0, so the second operand always wins).

## Review of a28f3704a4 (codex CLI + GLM), 2026-12-14

Measured by `port/review_probe.py` (instrumented kernel; control "instrumented-column-pass-vs-module
base hard/default: BITWISE"), jobs 11736446, 11736909, 11737005.  Votes author / GLM / codex;
codex exec timed out at 400 s (UNAVAILABLE), so majority = author + GLM.

- codex C3 CONFIRMED, fixed (V1 a/a): real ICON input x64, non-finite gradient cells
  {'qc': 483, 'qr': 480}; with both double-where guards (ztau where sb = 0, cloud-water
  limiter where llqc = 0) 0, "forward bitwise vs module True".  Either guard alone leaves
  480 or 3.  Test `test_gradient_finite_at_tiny_cloud_water`; mutants M5/M6 caught.
- codex C5 CONFIRMED, fixed (V2 a/a): mismatched flag ran silently, prr_gsp max rel diff
  7.4e-2 / 8.0e-2.  Coefficients carry the flag; concrete mismatch raises (not checkable
  under tracing).  Mutant M8 caught.
- codex C6 CONFIRMED, fixed (V3 a/a): oracle ivstart = ivend + 1 and kstart = ke + 1 leave
  every INOUT array unchanged; the port now returns the fields unchanged.  Mutant M7 caught.
- codex C7 CONFIRMED (test design), fixed (V4, V5 a/a): all-default per-column gap asserted
  (re-measured job 11737316: identical to the stored JSON in all 78 entries); VJP(default)
  vs VJP(field hard) differs by 0.32 (presence) .. 1.45e3 (temperature) on the test columns.
  Mutants M9 (cold/warm band) and M10 (presence inert) caught.
- codex C8 CONFIRMED, fixed (V6 a/a): oracle job gates on the graupel probtests, harness
  self-check, fixture runs, compares and coverage; job 11737317 "ORACLE_JOB_DONE".
- codex C1 recorded (V7 a/a): snow deposition above its cap in 0 cells, 13 fixtures x
  {hard, default}.
- codex C2 recorded (V8 a/a): 0 cells with qv + qc == qsat_w exactly; fractional freezing
  weight in 2-5 cells per fixture (the intended ramp).
- codex C4 recorded (V9 a/a): 107 qv == 0 cells per synthetic fixture; gradient 0 there
  (one-sided, domain boundary), qc likewise.
- GLM F1 REFUTED: ice sink ratio (simelt + limited cold sinks) / available <= 1 in every
  cell of every fixture, incl. the 5 cold/warm-band cells ("cells R>1+1e-12: 0").  zsimax is
  itself weighted by the cold weight, so the two branches share the ice.
- GLM F2 (presence width as a training cliff): production-default choice, to the user.
- Test stage, job 11737490 (sha fa78ac873b): "RESULT port-vs-oracle (13 graupel fixtures,
  libm_exp=True): ALL BITWISE"; "5 failed, 7860 passed, 2 skipped" -- the 5 failures are the
  hardcoded-constant / inline-coefficient ratchets on other modules, the same 5 as job
  11735346 before this review.  Mutants (jobs 11737349, 11737489): M5-M10 "test FAILED".
- Not received: GLM findings after F2 (the relayed text was cut off); not reviewed here.

## Review round 2 of 38057edc3e (codex CLI FIX + GLM FIX), 2026-12-14

Measured by `port/review_probe.py` r2_* (jobs 11739002 before, 11739518 after the fixes;
control "instrumented-column-pass-vs-module base hard/default: BITWISE" in both).  Votes
author / GLM / codex (codex exec reachable this round).

- N1 CONFIRMED, fixed (V10 a/b/a -> a): coefficients as jit arguments, mismatched rain-N0
  mode ran silently, prr_gsp rel diff 7.975e-2 / 7.423e-2.  The variable mode is the key
  `rain_n0_variable` of the coefficient dict (static under jit); after: "ValueError" both
  directions.  Tests `test_rain_n0_flag_mismatch_raises_under_jit`; mutant M11.
- N2 recorded (V12 a/b/a -> a): the shared qv + qc <= qsat_w gate is 0 at exact equality
  (ramp on the subsaturated side, D27); 0 exact-equality cells, 2-5 fractional per fixture
  (job 11736909); per-column gap stored.
- N3 CONFIRMED, fixed (V11 b/b/b): qv = 1.01 qsat_ice in 238 cold cells, default: snow
  deposition above zsvmax - zsvidep in 4 cells, excess 6.298e-2 of the supersaturation
  budget (hard 0).  Differentiable mode (comparison smoothing): MIN(ssdep, MAX(cap, 0));
  after: "above cap 0 of 238".  Test `test_snow_deposition_never_above_its_cap`; M15.
- N4 REFUTED as a port defect: qnc = 0 in 30 base columns, the ORACLE returns non-finite t
  in 76 cells; hard port "NaN masks equal True"; default additionally non-finite qc 76,
  qr 65, prr 7.  Not valid ICON input; documented, no change.
- N5 recorded (V16 a/a/b -> a): zninc <= 1e-160 with qi = 0: forward finite, state
  gradients finite, d/d zninc non-finite in 8 cells (x64 square underflow); 1e-100 clean.
- N6 CONFIRMED, fixed (oracle-dictated, no vote): kstart = ke + 1 with nonzero incoming
  fluxes, the oracle zeroes prr/prs/pri/prg_gsp of the active columns; the port kept them.
  After: "port arrays differing from oracle []".  Test `test_empty_range`; mutant M12.
- N7 CONFIRMED, fixed (V13 b/b/b, then V13r a/a/a): factor 1 with lvariable_rain_n0, default
  multiplier 0.9975 (rel 2.343e-4 vs constant N0); the voted distributive form still tied at
  x >= 1 (1.0025, rel 2.185e-4, job 11739329; 43 of 3600 base cells have (300 qr)^2 >= 1).
  Now 1 where factor >= 1 (config-only, hard), else MAX(f, MIN(1, x)); after: "default:
  lvariable True vs False at factor 1: bitwise True".  Test
  `test_rain_n0_multiplier_exact_at_factor_one`; mutant M14.
- N8 CONFIRMED, fixed (V14 b/b/b, V19 b/b/b): real ICON input, default, cells with
  q_in == 0 and d(sum q_out)/dq_in == 0, before: qg 4248/4248, qc 10582/10938, qi 2520/4609,
  qr 1960/4416, qs 1960/3768 (job 11739002).  V14 (clip pass-through at empty band) fixed
  qg and qc (job 11739518); the new test then failed for qs (job 11739539): the
  sedimentation limiter MIN(zpk, zza) is a 0 == 0 tie there and the smooth MIN returned
  the second operand's derivative.  V19 keeps the first operand at that tie (gfortran's
  rule, forward identical).  After (job 11741028): "==0 0" for qc, qi, qr, qs, qg.  Test
  `test_zero_species_gradient_is_the_right_hand_one`; mutants M16, M17.
- N9 CONFIRMED, fixed (V15 a/a/a): qnc3d=None in 1-D mode raised TypeError; now runs, and
  None with use3dcdnc raises ValueError.  Test `test_qnc3d_optional_in_1d_mode`; M13.
- N10 recorded (V17 a/b/a -> a): per-column max gap kept (RULE 5 wording); the real ICON
  case stays out of the unit bitwise test (R16 FTZ, input outside the repo).
- V18 (a/a/a): gated on "any width > 0", the new forms changed the XLA graph of every
  one-field gap run (presence-only non-zero in 300 columns, max 1.4e-4 -> 2.4e-4, job
  11739328).  Each form now runs with the width field causing its defect.  Re-measured
  (job 11739517): every stored gap entry of all 6 field sets identical ("changed entries
  0"); hard "ALL BITWISE".  After V19 (job 11741027): again "changed entries 0" in all 6
  field sets, hard "ALL BITWISE".
- Mutants M11-M17 (job 11741029): every one "test FAILED (non-vacuous)".
- GLM part A 1 (water closure, 23 rate pairs) and A 2 (latent heats): no defect, LOW.  GLM
  findings after A 2 were cut off in the relay; not reviewed here.
- Test stage, job 11741075 (sha 8deaa3f6b2): "RESULT port-vs-oracle (13 graupel fixtures,
  libm_exp=True): ALL BITWISE"; "5 failed, 7867 passed, 2 skipped" -- the 5 failures are
  the same hardcoded-constant / inline-coefficient ratchets on other modules as jobs
  11735346 and 11737490.

## Review round 3 of 3bad640c36 (codex CLI FIX + GLM FIX), 2026-12-14

Measured by `port/review_probe.py` r3_* (job 11742145 before at 33ba7c8f00, job 11742340
after at 1b13f6b379; control "instrumented-column-pass-vs-module base hard/default: BITWISE"
in both).  Votes author / GLM glm-5.4 / codex (codex exec reachable, low effort, run on a
compute node).

- C1 CONFIRMED, fixed (V20 a/a/a): float32 fields with x64, default: "TypeError: scan body
  function carry input and carry output must have equal types" (dist_cldtop float32 vs
  float64); hard ran.  Bool gates combined with smooth weights now take the weights' dtype.
  After: "default: ran; t dtype float32".  Test `test_float32_state_under_x64`; mutant M18.
- C2 REFUTED: the section-7 sublimation weight `sub` is exactly 1 for ssdep <= 0 (one-sided
  step_rel), fractional only for small deposition (ssdep > 0); measured, every fixture, hard
  and default: "depletion > zssmax(1+1e-12) cells 0; max depletion/zssmax 1.000000e+00;
  fractional sub-weight cells 0".  No change.
- C3 CONFIRMED, fixed (V21 a/a/a): the warm branch counted `warm` twice; default, 5
  cold/warm-band cells per fixture, ssdep differs from the Fortran nesting in 4, sgdep in
  5, max 24.6 % of the available snow/graupel.  Now `_cold_warm_dep` (ICON nesting l4 ->
  T <= t0 -> melt -> evm).  After: "cells current != Fortran-nested 0".  Test
  `test_cold_warm_deposition_follows_icon_nesting`; mutant M19.
- C4 CONFIRMED, fixed (V22 a/a/a): no fixture cell has fractional warm3 with T >= t0 (1
  cell differs at 7.9e-31); forced (base, T > t0 + 0.2 K, qc = 1.005 zqmin, qs = 1e-4):
  1001 cells, sconsg up to 1.15e-2 qc/dt and srim + srim2 up to 0.207 qc/dt where ICON has
  0.  Now IF (T >= t0) shed ELSE sconsg inside warm3.  After: "sconsg>0 there 0 ...
  srim+srim2>0 there 0".  Test `test_no_riming_or_snow_to_graupel_while_shedding`; M20.
- C5 CONFIRMED, fixed (V23 author a, GLM b, codex a -> a): multiplier 1.00062 / 1.00202 /
  1.00245 at factor 0.995 / 0.999 / 0.9999 (default factor 1.0 exact, not a tunable).  ICON's
  MIN(1, .) applied hard to the smooth form.  After: "max multiplier 1.0000000000" at every
  factor.  Test `test_rain_n0_multiplier_never_above_one`; mutant M21.
- C6 previously recorded (V8, V12): the qv + qc <= qsat_w gate also gates below-cloud
  freezing; 0 exact-equality cells (job 11736909).  No change.
- C7 CONFIRMED, fixed (V24 a/a/a): base, default, cells q_in == 0 where d(sum ddt_tend_q)/dq_in
  != d(sum (q_out - q_in)/dt)/dq_in: qc 919/1209, qi 104/1233, qr 266/1236, qs 168/1259
  (hard mode: non-differentiable by design, D16).  Operands swapped with positive-part
  smoothing (the zero-species family, V14).  After: 0 in every species.  Test
  `test_ddt_tend_zero_tie_takes_state_branch`; mutant M22.
- C8 previously recorded (N5, V16): tiny positive zninc, non-finite d/d zninc only.  No change.
- C9 CONFIRMED (test design), fixed (V25 author a, GLM a, codex b -> a): the FD check now
  covers pr*_gsp and ddt_tend_*; zero-input directions stay covered by the exact
  zero-species and ddt-tie tests (additive FD at zero crosses presence ramps).  Mutant M23
  (diagnostic derivative zeroed, forward identical).
  With the diagnostics in, `test_gradients_at_the_default[comparison_rel_width]` failed
  check_grads (rel 1.19e-3 vs rtol 1e-3, job 11742394).  r3_C9 (job 11743078): AD vs central
  FD error falls 10x per decade of eps in every array (qc 1.47e-1 / 1.47e-2 / 1.47e-3 at eps
  1e-7 / 1e-8 / 1e-9; diagnostics <= 2e-5), O(eps) truncation at a C1 band edge, AD the limit;
  presence and limiter fields <= 4e-5 at 1e-7.  V27 (author b, GLM b, codex UNAVAILABLE
  (timeout 420 s) -> b): for that field the test asserts convergence of FD to AD (error
  shrinks >= 5x per decade 1e-6..1e-8, or is <= 1e-6) instead of check_grads; mutant M24.
- C10 CONFIRMED, fixed (V26 a/a/a): job 11737349 counted M7/M8 as killed by AttributeError
  ('numpy.ndarray' object has no attribute 'at'), not by their assertions.  The runner now
  requires the unedited -k selection to pass first (else VOID).
- Gaps re-measured (job 11742339): hard "ALL BITWISE"; 14 stored entries changed, all in the
  temperature and all-default sets (column 228 of each fixture, dt180 column 141 at rel
  3e-5), every other field set "changed 0"; maxima and pooled median unchanged.
- GLM round-3 findings: relay cut off after "[P1 cold/warm 0.1 K overl"; not reviewed here
  (UNCOVERED).  C3 above is the same cold/warm-band family.
- Mutants M18-M24 (job 11743357, sha 757c239c71; each selection passed unedited first):
  every one "test FAILED (non-vacuous)".
- Test stage, job 11743356 (sha 757c239c71): "RESULT port-vs-oracle (13 graupel fixtures,
  libm_exp=True): ALL BITWISE"; "5 failed, 7872 passed, 2 skipped" -- the 5 failures are the
  same hardcoded-constant / inline-coefficient ratchets on other modules as jobs 11735346,
  11737490 and 11741075.

## Review round 4 of 3bad640c36..26d2430087 (codex CLI + GLM), 2026-12-15

Raw: `_codex_icon_review/codex_r4.log`, `glm_r4_*.txt`.  Measured by `port/review_probe.py`
r4_* (jobs 11744448-11744453, 11744461 at 652c0991d2/69a5fc1411; 11744554 and 11744705
after); control "instrumented-column-pass-vs-module base hard/default: BITWISE".  Votes
author / GLM glm-5.4 / codex (codex exec, low effort, compute node); every vote below was
unanimous.

- A, USER DECISION 2026-12-15: the presence band 0.01 max(floor, zqmin) (1e-17 at zqmin)
  gave max |dL/dq| up to 1.2e11 per kg/kg (qs) and 0 below the band, a training cliff.
  Candidates measured (base fixture, all fields at default; presence-only gap base max /
  base median / worst fixture; max |dL/dq| over qc..qg): rel 0.01: 1.4e-4 / 0 / 6.1e-4,
  3.7e4..1.2e11; abs 1e-10: 0.113 / 1.3e-8 / 0.383, 6.2e6..8.0e7; abs 1e-9: 0.113 /
  3.4e-7 / 0.383, 4.4e5..3.1e7; abs 1e-8: 0.286 / 8.1e-5 / 0.383, 3.5e6..8.8e7; abs
  max(1e-9, rel) identical to abs 1e-9.  V28 (form a: absolute band in q's units; value b:
  1e-9; name b: `presence_width_kg_kg`).  Width 0 unchanged ICON: "ALL BITWISE".
- codex 1 CONFIRMED, fixed (V29 a; V30 threshold a 0.05): the hard MIN(1, .) on the smooth
  rain-N0 multiplier put a derivative jump of 0.206 / 0.217 / 0.090 inside the band at
  f = 0.995 / 0.999 / 0.9999.  Now 1 - MIN~(1 - f, 1 - MIN~(1, x)): f <= m <= 1, exactly 1
  for x >= 1.05, jump 0.025.  Three tests: hard limit (width 0 == ICON), bounds, gradient
  (jump < 0.05, check_grads); mutant M25.
- codex 2 + 5 CONFIRMED, fixed (V32 a, V33 a): the shedding test started at t0 + 0.5 K and
  differentiated qs + qg, in which the snow->graupel term cancels.  At old qc, base:
  conversion-only revert left qs + qg unchanged (60.27 at dT 0.025) while qs moved
  (1.812 -> 1.690); at dT 0.1 + 1e-6 current gives 0 in qs and qg, conversion revert qs
  0.691, riming revert qg 8.12.  The test now runs at dT 0.1 + 1e-6 and 0.5, qs and qg
  separately; M20 split into M27 (conversion gate) and M28 (riming gates).
- codex 3 CONFIRMED, fixed (V31 a): float32 fields with one float64 field: "TypeError: scan
  body function carry input and carry output must have equal types" (hard and default).
  Now a ValueError naming the fields (job 11744554); test `test_mixed_float_dtypes_raise`;
  mutant M26.
- codex 4 + GLM CONFIRMED, fixed (V35 c, V36 a): the FD convergence error was normalised by
  the max |AD| over all arrays (the snow flux, max |AD| 1.9e-2 vs 9.9, invisible) and had no
  final bound.  After A, presence also has O(eps) truncation (qr 5.2 / 5.2e-3 at eps 1e-7 /
  1e-10) and check_grads failed for it (job 11744639, "FAILED
  test_gradients_at_the_default[presence_width_kg_kg]").  Now every field: per array, error
  / own max |AD| over eps 1e-6..1e-10; pass if the minimum <= 1e-5 or it falls >= 5x per
  decade over the last three eps and ends <= 1e-2; check_grads kept for temperature,
  limiter, positive part.  Measured all 85 field x array rows (job 11744705).  Mutant M30
  (snow-flux derivative zeroed, forward identical).
- codex 6 CONFIRMED, fixed: the r3 C3/C4 after-fix references copied the production
  expressions; now Fortran exclusive-branch weight products (C3, weights sum checked) and
  gate products (C4): C3 default 5 band cells, rel <= 1.6e-16; C4 0; hard 0.
- codex 7 + GLM CONFIRMED, fixed (V34 a): the mutant runner counted any exit 1 as a kill and
  exited 0 when a mutant survived or was VOID.  Kill now = rc 1 + "N failed" + an `E
  AssertionError`/`E assert` line; VOID, ERROR, NOT CAUGHT, missing anchor and worktree
  failure count as bad and the job exits non-zero.  Controls C1 (exception, no assertion)
  and C2 (no-op edit) must both be reported bad.
- codex 8 REFUTED: the gap JSON was updated in f565562706.
- GLM cloud-ice limiter gate REFUTED: every fixture, hard and default: zsimax < 0 cells 0,
  zsimax == 0 with ice 0, fractional gate 0 -- the gate sits on the domain boundary.
- GLM chained snow-N0 clamps REFUTED as compounding: never outside [n0s_min, n0s_max];
  smooth above hard in 5-6 cells by <= 2.357e-3 relative, inside one limiter band (part of
  the recorded limiter gap).
- GLM rain/snow-N0 tests bounds-only: addressed by codex 1's three tests.
- GLM nesting test 1.5 ambiguous CONFIRMED, fixed (9995f0f762): distinct dyadic weights,
  value 9.25; mutants M19r (revert) and M29 (evaporation gated by NOT evm).
- GLM float32 test without fp64 comparison CONFIRMED, fixed (V37 a): measured per array
  max |f32 - f64| / max |f64|: default <= 1.42e-5, hard <= 3.42e-5 (job 11744554); bound
  1e-4, hard and default; mutant M32 (float32-only 1e-3 drift).
- GLM fall-speed presence-band spikes: the intrinsic ICON power law; bounded by A (max
  |dL/dq| above).  GLM smooth clip shaves small water: already the recorded positive-part
  KNOWN DIFFERENCE.  GLM $MOD absolute path REFUTED (relative, edit runs inside the worktree).
- Gaps re-measured (job 11744553, 76d85fba03): hard "ALL BITWISE"; presence 3772 of 3844
  entries changed (non-zero columns 943 -> 3844; base max 1.4e-4 -> 0.113, worst 6.1e-4 ->
  0.383 dt180); all-default 1208 of 3896 (pooled median 2.8e-4 -> 3.3e-4, maxima
  unchanged); limiter 7 entries of var_rain_n0 (C1 multiplier); every other set 0.
- Gradient test follow-up (V38 a/a/a): with seed-1 directions the comparison field's
  ddt_tend_t fell 10x per decade to 3.7e-5 at eps 1e-9, then hit the roundoff floor (1.8e-5
  at 1e-10) and failed "last three eps" (job 11747569; M30 VOID, job 11747570).  Now: two
  consecutive >= 5x drops anywhere on the ladder and min <= 1e-2, or min <= 1e-5.  The
  scale takes max |FD| at the smallest eps as well (GLM: with AD zeroed, a truncation-
  inflated FD(1e-6) scale could shrink the error), and AD/FD must be finite.
- Mutants (job 11747645, sha 649cfc6304; each selection passed unedited first): M25-M32 and
  M19r every one "test FAILED (non-vacuous)", "MUTANTS_DONE bad=0".
  Controls (job 11747571): "C1_exception_not_assertion: ERROR, failed without an
  assertion", "C2_noop_survives: NOT CAUGHT", "MUTANTS_DONE bad=2 (expected 2)".
- Self-review of the round-4 diff (codex CLI + GLM, findings reported, not all fixed):
  codex: rain-N0 form below f by rounding for non-dyadic f (CONFIRMED, 2.8e-17 at f 0.1;
  docstring corrected); NaN could hide behind min()/max() (fixed: finiteness asserted);
  shedding probe qc may sit below qc0 so M27 survives (REFUTED: M27 killed, qs 4.6e-3);
  near-edge shedding case keeps warmer fixture cells (resolved in #2945 maintenance below);
  runner counts an assertion in one test as a kill while another errors (resolved below);
  old R1-R3 mutant M10 anchors the removed relative band (updated below); f32 test checks flux finiteness only via
  the bound (fixed).  GLM: `presence_width_kg_kg` also bands densities q*rho [kg m-3]
  (OPEN, name voted V28; question to user); dtype guard does not check t itself (resolved below);
  runner: pytest.raises kills read as ERROR, no per-mutant timeout, no positive control,
  controls job exits 1 by design (resolved below); no flake rerun (still open).
- Test stage, job 11747644 (sha 649cfc6304): "RESULT port-vs-oracle (13 graupel fixtures,
  libm_exp=True): ALL BITWISE"; "5 failed, 7878 passed, 2 skipped" -- the same 5 ratchets
  on other modules as before.  Commits 76d85fba03 .. 649cfc6304 are the pinned states the
  jobs above ran on (kept, not squashed, so the cited SHAs resolve).
- Inventory: graupel flags already ported / oracle_match / differentiable / tested; no
  change.

## Finish-up votes (2026-12-15; author / GLM glm-5.4 / codex low effort)

V39 rename `presence_width_kg_kg` -> `presence_width`; units of the tested quantity
(kg/kg, kg/m^3, kg/m^2/s) stated in the module docstring, field comment and the
`__param_spec__` reason -- a/a/(pending at vote time).
V39-Q1 legacy_name: no alias (field never on main, excluded, not trainable; the schema
allows `legacy_name` only in `params`) -- a(reason-string text)/c/c -> c.
V39-Q2 gaps fixture key renamed in place, values unchanged -- a/a/a.
V40 wiring into the microphysics dispatch: BLOCKED, not a detail vote.  ICON runs
`satad_v_3D` (mo_satad, UNCOVERED here) in mo_nh_interface_nwp.f90:691-693 before
`nwp_microphysics`, and again after `graupel_run` when `lsatad` is true (mo_nwp_gscp_interface.f90:1010-1028).
`graupel` itself has no direct vapour -> cloud-water condensation: its cloud-water
tendency is `zqct = simelt - scau - scfrz - scac - sshed - srim - srim2`
(gscp_graupel.f90:1356), whose only source is cloud-ice melting; vapour goes to ice,
snow, graupel (deposition, nucleation) and rain (`sconr`).  A selectable scheme without
satad would lack ICON's liquid saturation adjustment.  Design question to the user
(codex review of this record: wording narrowed from "never forms cloud water").
V41 follow-up issue for the open minor items (runner, stale anchors, shedding fixture,
dtype guard on t).

## Wiring: repo satad -> graupel -> repo satad (2026-12-15)

User V40 answer: option 1 (satad -> graupel -> satad, ICON's driver order), then
override the same day: "Use our saturation adjustment - no redundancy" -- the repo's
`_warm_rain.saturation_adjustment_gsam`, reused unchanged; ICON `satad_v_3D` is NOT
ported and NOT added to the oracle (it was already compiled into liboracle.so for the
satad fixtures; `port/sequence_gap.py` only calls it to measure the KNOWN DIFFERENCE).
Driver source spans: satad #1 mo_nh_interface_nwp.f90:672-708, graupel_run
mo_nwp_gscp_interface.f90:469-510 (qnc_s :276-325, zninc Cooper :342-411), satad #2
:1010-1041.  Backend: `icon_graupel.icon_graupel_microphysics`.

V42 batch (author / GLM glm-5.4 / codex low effort):
- Q1 satad function `saturation_adjustment_gsam` (Newton state adjustment, liquid only,
  like ICON's) -- a/a/a.
- Q2 its smooth switches as three IconGraupelConfig fields with MorrisonConfig's names
  and user-approved defaults (1e4, 1e4, 100 Pa) -- a/a/a.
- Q3 graupel heat capacity (ICON passes l_cv=.TRUE.): author d (field, default False:
  cp like the repo satad), GLM c (field, default True), codex a (hard True).  No letter
  majority; per axis: field (author, GLM) vs hard (codex) -> field; default True (GLM,
  codex) vs False (author) -> True.  Result: `l_cv: bool = True`.
- Q4 qi0, qc0, ithermo_water as IconGraupelConfig fields with ICON namelist defaults
  (0, 0, 0) -- a/a/a.
- Q5 qnc = ICON cloud_num 200e6 (icpl_aero_gscp = 0) -- a/a/a.
- Q6 zninc = ICON Cooper on the post-satad-1 temperature (icpl_aero_ice = 0) -- a/a/a.
- Q7 k_start = 0, all levels (kstart_moist is a grid index the column interface does
  not carry) -- a/a/a.
- Q8 precipitation = prr + prs + pri + prg (ICON's prec_gsp_rate omits ice),
  precip_frozen = prs + pri + prg -- a/a/a.
- Q9 scheme name "icon_graupel" -- a/a/a.
- Q10 minimum tracer slots 6 -- a/a/a.
- Q11 satad #1 inside the scheme call, immediately before graupel (ICON runs
  turbulence/surface in between; KNOWN DIFFERENCE) -- a/a/a.
- Q12 p_full passed to graupel unchanged after satad #1 (ICON rescales exner and
  rediagnoses p; KNOWN DIFFERENCE) -- a/a/a.
- Q13 offer icon_graupel in run_amip (and so run_coupled, which shares the parser) and
  add it to run_coupled's _SPECTRAL_HEAVY_MICRO -- a/a/a.
- Q14 tracker denominator unchanged; ICON satad routines marked "not ported -- replaced
  by repo saturation_adjustment_gsam (user 2026-12-15)" -- a/a/a.

Measured while wiring (probe `port/scheme_closure_probe.py`, srun on g001 at the
uncommitted state; re-run in the test job):
- ICON's graupel does not close the column water budget in one call: the surface rate
  is the mean of the old and new fluxes (gscp_graupel.f90:1430,
  `prr_gsp = 0.5*(qrg*rhog*zvzr + zpkr)`).  Hard limit = the oracle bitwise on these
  fixtures: column residual / column water up to 7.3e-3 (base), 0.116 (dt180).  Hence the
  conservation test asserts that the two adjustments add nothing to graupel's own
  residual, not exact closure.
- Full call, default config, |water residual| / column water <= 1.3e-3 (1.7e-3 dt180);
  with l_cv=False the column c_pd T - L q budget closes to 6e-5 of sum c_pd T
  (2.8e-3 with ICON's l_cv=True: cv heating inside a cp budget).

### Review round 1 (2026-12-15): codex FIX (7), GLM FIX (7); votes R1-R7 (author / GLM / codex)

Measurements behind the votes (compute nodes, x64, commit 346a9d2755):
- ICON driver input (`input-data.nc`, 160 columns, driver options), graupel alone at the hard
  limit: column water residual 6e-16 of column water (closes there); synthetic `base` 7.3e-3,
  `dt180` 0.116 (the fixtures' large in-column fluxes).  Same scheme input after the repo
  adjustment: 8e-6 / 7e-6.
- Full call on the real input: c_pd energy residual / column latent exchange, median (max):
  l_cv=True 2.5e-2 (0.16), l_cv=False 1.2e-4 (1.5e-4).
- Repo adjustment at the default widths on a fully dry cell (290 K, 1000 hPa, q_v = 0):
  q_c 2.78e-8, q_v -2.78e-8, dT 6.9e-5 K.
- Sequence gap (sequence_gap.py, job 11755159): synthetic fixtures max|dT| 17.8 K from the first
  adjustment alone, located at an unphysical cell (T 196.8 K, q_v 2.3e-2, q_sat 1.6e-6; ICON's
  satad heats it 72.7 K, the repo's 55.0 K: c_vd vs c_pd); ICON driver input, adjustment alone
  max|dT| 0.022 K, q_v gap 1.0e-3.

| item | author | GLM | codex | result |
|---|---|---|---|---|
| R1 graupel heat capacity default | b (l_cv=False) | b | b | default False; True reproduces ICON |
| R2 mixed precision | a (wrapper casts dz/p/rho to T.dtype) | a | a | cast in wrapper |
| R3 dry-cell 2.8e-8 kg/kg from the smooth floor | a (record KNOWN DIFFERENCE) | a | a | docstring + PR |
| R4 tracer-slot check on hydrostatic / cube-NH adapters | a (out of scope, follow-up) | a | a | PR follow-up list |
| R5 conservation test tolerance | a (1e-12 of column water; graupel residual from its own input + each adjustment conserves q_v+q_c) | a | a | test rewritten |
| R6 super-saturation guard | a (exemption) | a | a | reason now names the 5000 Pa gate |
| R7 routines.csv note column | a | a | a | kept |

Not voted (defects, fixed): dispatch test now compares the dispatched call's numbers (the
dispatch wraps the backend, so an identity check is wrong and `callable` is vacuous);
precipitation expectation uses the wrapper's grouping; docstring no longer says precipitation is
all the water leaving the column; closure probe labels the l_cv=True arm; sequence_gap.py gains
`--driver-input` (ICON driver arguments, Cooper zninc on each side's adjusted T).

### Review round 2 (2026-12-15, head b061bff2c5): codex FIX (5), GLM FIX (7)

Measured (compute nodes, x64):
- Sequence gap with ICON's driver arguments on ICON's driver input (sequence_gap.py
  --driver-input, job 11759921), max|port - icon| / max|icon|:
  | arm | T | q_v | q_c (abs) | q_i | q_s | q_r | rain flux | max abs dT |
  |---|---|---|---|---|---|---|---|---|
  | hard (l_cv 1 both) | 7.5e-5 | 1.04e-3 | 2.7e-2 (8.7e-6) | 1.3e-2 | 1.4e-2 | 1.9e-4 | 1.2e-9 | 0.021 K |
  | default (port l_cv 0) | 7.6e-5 | 1.03e-3 | 2.8e-2 (8.9e-6) | 1.3e-2 | 1.4e-2 | 4.8e-4 | 2.9e-6 | 0.022 K |
  | first adjustment alone | 7.6e-5 | 1.03e-3 | 2.7e-2 (8.7e-6) | - | - | - | - | 0.022 K |
  The adjustment accounts for the gap; l_cv moves it little at the input's 30 s step.
  Not measured: ICON's pressure rediagnosis after satad #1, kstart_moist > 1.
- Fully dry 20-level column (220-300 K, 60 s), repeated calls at the default: water created
  7.2e-4 kg/m^2 at call 1, 1.4e-3 at call 1000 (about 7e-7 per call after the first), no
  precipitation, max|dT| 9.9e-3 K.  Source: the adjustment's smooth floor (2.8e-8 kg/kg cloud
  water, equal negative vapour) and graupel's MAX(0, qv).  Recorded (R3), not changed.

Findings: GLM 1 (default vs ICON unmeasured) -> measured above; GLM 2 (cv premise): the
scheme's adjustment is constant-pressure c_pd, so a c_vd graupel between two c_pd adjustments
is inconsistent whatever the lane; R1 stands; GLM 3 -> measured above; GLM 4 (bitwise scope):
the bitwise claim is the graupel kernel only, the sequence gap is a KNOWN DIFFERENCE; GLM 5
(fp32 tolerance test) and GLM 6 (tracer slots, R4) not adopted (no fidelity claim in fp32;
R4 voted); GLM 7 agrees.  codex 1 = R3 (recorded with the measurement); codex 2 recorded in the
probe docstring; codex 3 wording fixed (sigmoid, half weight at 5000 Pa); codex 4 finiteness and
fp64-geometry asserts added; codex 5: the per-cell relative check (an unvoted tolerance) replaced
by the voted column check, 1e-12 of column water.

### Review round 3 (2026-12-15, head 32a4291839, last round): GLM SHIP, codex FIX (3)
codex 1 exemption wording now says "at the default gate width" (a 95000 Pa width keeps 73 % of
the condensate at 1000 hPa); codex 2 the mixed-precision test also compares precip_frozen;
codex 3 sequence_gap.py fails on non-finite oracle output too.  GLM nits (linear dry-cell rate,
0.022 K not a bound) go in the PR body.  Re-review of these fixes (head 90ca6520a2, diff only):
codex SHIP, GLM SHIP (2026-12-15).

### Shared saturation adjustment fixed (2026-12-16, user: "this should not be possible")
The repo adjustment's excess and floor are now one-sided C1 (`positive_part_c1`), so it condenses
nothing at or below saturation.  Supersedes the dry-cell lines above (2.78e-8 kg/kg, R3) and the
dry-column water source (7.2e-4 kg/m^2): `dry_column_probe.py` (20 levels, 220-300 K, 60 s,
1000 calls, default widths) gives 9.0e-4 kg/m^2 created at call 1 and 1.6e-3 at call 1000 on the
old code, exactly 0 on the new; the dry cell alone gives 0.  R3 is closed.

R14 also covers `gscp_graupel.f90:101`, the `#ifdef _OPENACC` body of `make_normalized` (flushes |v| <= 2.225073858507201e-308 to 0). The CPU build compiles the identity at :112. The OpenACC body is uncovered. Vote Q11 (Claude a / GLM a / codex a, stream small-rem 2026-12-21), precedent `gscp_ice.f90:168`.


## #2945 maintenance (2026-12-24)

Historical mutant results above remain evidence for their pinned SHAs, not fresh
kill claims for current main. The runner is
`scripts/cluster/icon_physics/mutants_graupel_review.sbatch`.

- M7 now anchors the column-empty guard alone; the empty-level flux reset is M12.
  M8 now anchors the static `rain_n0_variable` key check (also exercised by M11).
- M9, M10, M16's first edit, M17, M18, and M31 target the shared
  `icon_switches.py`, where these helpers now live. M10 anchors the absolute
  `presence_width` band, not the removed `presence_rel_width` expression.
  M21 removes the current C1 rain-N0 cap, rather than an obsolete `_fmin` form.
  `test_graupel_mutant_runner.py::test_mutant_anchors` validates every current
  R1-R4 edit in memory, including multi-edit mutants; it does not certify kills.
- Both baseline and mutated pytest calls have a 1800-second timeout (TERM, then
  KILL after 10 seconds). ERROR, TIMEOUT, VOID, and survivors increment BAD;
  only assertion failures, including `pytest.raises` DID NOT RAISE, count as kills.
  Mixed assertion/error runs are rejected. The runner explicitly selects the repository's
  pytest short-traceback format for its classifier, excluding deeper NumPy ACTUAL/DESIRED details.
- CTRL now requires the planted runtime exception to be ERROR, the no-op to
  survive, and C3's wrong deposition value to be killed. A correct controls run
  exits zero with BAD=2 and CONTROL_BAD=0; setup/edit failures remain VOID.
- The shedding test sets every temperature exactly to the chosen offset and
  asserts isolation. The shared one-moment dtype guard rejects non-floating t
  before checking the other floating fields; no casts or valid-state numerics
  change. Production configuration and smooth widths are unchanged.
- Full worktree-creating mutant campaigns and flake reruns are not claimed here.
  The maintenance report records SLURM validation and its limits at
  `/scratch/b/b381103/issue_logs/campaign_2026-12-24/i2945/report.md`.
