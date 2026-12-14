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
