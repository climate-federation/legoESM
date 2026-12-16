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
| T6 | `DO jkk=klev,MAX(ktdia,njkt1),-1` / `DO jk=jkk-1,MAX(ktdia,njkt2),-1`, `EXIT` when no column active | `ktdia`, `njkt1/2` static (phy_params) | nested `fori_loop` over the full static range; inactive levels masked (EXIT has no side effect) |
| T7 | 1-based arrays, half levels `klev+1` | — | padded 1-based arrays, index 0 unused |
| T8 | locals CUMASTRN never initialises (ZTENH etc. above KTDIA) | oracle passes zero buffers | port returns 0 there (pinned initialisation in both, ForTress trap) |
| T9 | sequential recurrence `ptenh(jk)` from `ptenh(jk+1)` (CUININ :236) | — | `fori_loop` bottom-up, same rounding of each step |
| T10 | stale work arrays across departure levels (CUBASEN ZTVU1/ZTVEN1) | — | carried in the loop state, written only where the Fortran writes |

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

## Evidence

- thermo stage: `RESULT thermo port-vs-oracle libm_exp=True mutant=None: 140/140 bitwise ALL BITWISE`;
  without glibc exp 82/140 (XLA exp, round-off only); mutant `satur_openifs` CAUGHT (6/140 differ).

## Not covered (UNCOVERED, not "passing")

Not on the default convection call path, not ported: CUADJTQ KCALL 0/4/5 and LPHYLIN
branches, CUADJTQS (lphylin = .FALSE. in ICON), CUSTRAT/CUBASMCN/CUENTR (call sites commented
out), CUCTRACER (ART/ComIn tracers), compute_msgwam_heating (MS-GWaM), CUANCAPE2 and
FOEDELTA/FOELDCP/FOE*_V (no caller), mo_cuparameters astronomy/print and other schemes'
setup (suvdf, suvdfs, sugwd, suphli, sucldp, dr_hook, vdiv/vexp/vrec/vlog).
CUBASEN dead locals: ZUU/ZVU momentum sums, LDSC/KBOTSC, ZDTVTRIG, LL_LDBASE.
Non-default static switches raise: itype_parcel_ascent = 2, lgrayzone_deepconv,
lvv_shallow_deep. Coverage of the reached code: `banked/coverage_summary.txt`
(mo_adjust 23 % of lines: the unreachable KCALLs and SATUR's kflag 2 path).
