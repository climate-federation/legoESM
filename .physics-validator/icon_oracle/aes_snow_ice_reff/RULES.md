# ICON AES ice / snow effective radius (`mo_snow_ice_reff`) — ForTress rules (CLAUDE.md RULE 6)

Stage A (compiled oracle and fixtures) and stage B (hard-form JAX port of `ice_reff_moss` and `ice_x`, bitwise
against the oracle) are done; the differentiable default (stage C) does not exist yet. Read `## HANDOFF` first.

Source: ICON release 2026.10, commit 7de853356c97db40d9f57105c58e72c3bf822cb0,
`src/atm_phy_aes/mo_cloud_mig/mo_snow_ice_reff.f90` (168 lines, 8 routines). What it computes:
the effective radius of cloud ice that AES radiation uses, after Moss, Francis and Johnson (1996),
`r = 83.8 IWC^0.216` micrometres with IWC in g/m3 (`ice_reff_moss`); the mean mass of an ice crystal,
`qi / (ice_number(T, rho) + eps)` (`ice_x`); and, unused by ICON 2026.10, Fu random-hexagonal-needle
radii of ice and snow from the mean particle mass (`*_funeedles`, coefficients from `init_reff_funeedles`).

## Scope and routine table (vote D1; the coordinator has the last word, see OPEN FOR COORDINATOR)

Machine-readable copy: `docs/icon_port/schemes/aes_snow_ice_reff.json` (since stage B the two ported rows are
`ported`, `oracle_match`, `tested`; `differentiable` stays false until stage C).

| line | routine | decision | reason (checked with `grep -rn -i -w` over `src/` of the pinned ICON tree) |
|---|---|---|---|
| 28 | `init_reff_funeedles` | not applicable | called once (`mo_rte_rrtmgp_setup.f90:75`), but the two coefficient arrays it sets are read only by the Fu-needle functions below, which nobody calls |
| 65 | `snow_reff_funeedles` | not applicable | dead code: no call site |
| 75 | `snow_x` | not applicable | dead code: called only by `snow_reff_funeedles` |
| 89 | `ice_reff_funeedles` | not applicable | dead code: no call site |
| 100 | `ice_x` | port | called at `mo_interface_aes_rad.f90:131`; fills the output diagnostic `x_ice` (written to the output list only, `mo_aes_phy_memory.f90:916-917`) |
| 114 | `reff_funeedles_snow` | not applicable | dead code: PRIVATE, only caller is `snow_reff_funeedles` |
| 130 | `reff_funeedles_ice` | not applicable | dead code: PRIVATE, only caller is `ice_reff_funeedles` |
| 147 | `ice_reff_moss` | port | called at `mo_interface_aes_rad.f90:132` whenever the AES radiation interface is active (inside its start / end interval and at a radiation step, :93-95); `reff_ice` feeds the RRTMGP cloud optics |

Not rows of this scheme (they live in `mo_aes_graupel.f90`, already ported and oracle-tested):
`ice_number`, `snow_number`, `snow_lambda`. RULE 4 search: `grep -rn -i -E
'snow_ice_reff|funeedles|ice_reff_moss|reff_moss' .physics-validator scripts packages src tests docs/icon_port`
gave no hit before this work (no earlier harness, port or inventory row); the three helpers exist as
`icon_aes_graupel.ice_number` (:497; named `_ice_number` until stage B made it public, vote B2),
`_snow_number` (:451), `_snow_lambda` (:467) in
`packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_aes_graupel.py`, and the Moss constants
of ICON's NWP radius kernel as `_RRTM_QI_C1/_C2` in `microphysics/icon_effective_radius.py:142` (a
different routine: clamped, constants pre-multiplied). The port reuses `ice_number`, it does not copy it.

The oracle and the banked fixtures cover ALL eight routines (vote D2), so a later decision to port the
Fu-needle functions needs no new oracle.

## Oracle

- Harness: `oracle_wrapper.f90` (BIND(C) entries, no arithmetic: every output is the result of an ICON
  routine or a copy of an ICON module variable), `stubs.f90` (`mo_exception` with empty `message` /
  `print_value`; `mo_cloud_mig_config` needs the module to compile and calls it only in a print routine
  that is never executed; vote D3), `run_oracle.py` (fixture generator, runner, comparisons, gcov
  summary), `scripts/cluster/icon_physics/build_run_snow_ice_reff_oracle.sbatch`.
- Compiled from the pinned, clean ICON tree, whole files: `mo_kind`, `mo_granules_kind`,
  `mo_granules_phys`, `mo_physical_constants`, `mo_impl_constants_grf`, `mo_impl_constants`,
  `mo_cloud_mig_types`, `mo_cloud_mig_config`, `mo_aes_thermo`, `mo_aes_graupel`, `mo_snow_ice_reff`
  (sha256 of each in `banked/manifest.txt`).
- The module is compiled from a copy that differs from ICON's file in line 15 only: the blank line holds
  `PUBLIC :: reff_coeff_fu_ice, reff_coeff_fu_snow, reff_funeedles_snow, reff_funeedles_ice`, so the
  wrapper can read the two coefficient arrays and call the two private functions, and every line keeps
  ICON's number (votes D4, E2). The job checks this against `git show 7de853356c:<file>` and stops
  otherwise (`banked/visibility.diff`).
- Compiler gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28, Intel Xeon Gold 6226R. ICON's gcc
  configurations never pass `-fdefault-real-8` (`grep -rn fdefault-real config/` in the ICON tree: no
  hit), so the oracle build does not either (same as vote F1 of the NWP effective-radius port).
- Four builds, one job:

| build | flags | role | result (job 11922668) |
|---|---|---|---|
| oracle | `-O0 -ffp-contract=off` | the oracle | fixtures banked |
| cov | oracle + `--coverage` | must be bitwise equal; gcov | BITWISE, 68/68 arrays, 92146 values |
| r8pin | `-fdefault-real-8`, module copy with the five `1.0e-8` written `1.0e-8_4` | must be bitwise equal | BITWISE, 68/68 arrays; 12 of its 13 object files are byte-identical to the oracle's (only the wrapper differs: it reports `KIND(1.0)`, 8 here) |
| r8 | plain `-fdefault-real-8` | cannot be bitwise (see below); negative control | 6532 of 92146 values differ; every gated prediction holds |

Why a plain `-fdefault-real-8` control cannot be bitwise here: the module holds five unsuffixed literals
`1.0e-8` (lines 81, 106, 127, 143, 164). They are default REAL, i.e. single precision in ICON's build
(9.99999993922529e-09 once converted to `wp`), and become the double 1e-8 under `-fdefault-real-8`.

What each control proves:
- r8pin proves that these five literals are the ONLY dependence on the default real kind. With them
  written `1.0e-8_4` (job-checked: exactly those five lines change, each only by the suffix,
  `banked/literal_kind.diff`) the `-fdefault-real-8` build gives the same bits on every banked array,
  and every compiled object of ICON's code (11 ICON modules and the stub) is byte-identical to the
  oracle build's, so this holds for code the fixtures never reach as well. That the r8pin build really
  ran with the option is checked through the wrapper's `oracle_default_real_kind` (`KIND(1.0)`: 4 for
  oracle and cov, 8 for r8pin and r8; gate in the job).
- The plain r8 build is the negative control (`run_oracle.py r8diff`, `banked/r8_control.txt`): it shows
  that the comparison sees the literal kind. Gated without redoing ICON's arithmetic: the coefficient
  arrays and the three helper traces are bitwise; `ice_reff_moss` and the two direct Fu radius functions
  differ in exactly the else-branch cells (oracle float32(1e-8), control 1e-8) and in no other cell;
  `ice_x` differs only at `temp < tmelt` (where `eps` is read); a public Fu radius differs only where its
  mean mass differs, or is `<= 0` in both builds (then it is exactly the two literal values); `ice_x`
  (case `eps_observable`) and `snow_x` each differ in at least one cell. NOT gated, only counted: the
  size of the differences in `ice_x`, `snow_x` and in the public Fu radii where their mean mass differs
  (a cell-by-cell prediction would need ICON's arithmetic retyped in the checker).

## Translation rules (pattern, guard, emission)

Evidence at stage A is the compiler's own tree dump of the module (`banked/mo_snow_ice_reff.tree-original.txt`,
gfortran `-fdump-tree-original`, vote E3) and the control builds. "Emission" was the proposal for stage B;
what stage B confirmed, per rule, is the audit table under "Stage B". The rule tables of the earlier
ports apply too (`../graupel_1mom/port/RULES.md` R1-R16, `../aes_muphys/port/RULES.md` A1-A6,
`../effective_radius/port/RULES.md` E-R1..E-R10).

| id | Fortran pattern | guard | JAX emission | stage-A evidence |
|---|---|---|---|---|
| S1 | unsuffixed `1.0e-8` (`eps` in `snow_x` :81 and `ice_x` :106; else-branch results :127, :143, :164) | build without `-fdefault-real-8` | `float(np.float32(1.0e-8))` (the repo already has it as `_REFF_EPS`, `icon_effective_radius.py:147`; rule E-R1) | dump lines 18, 42, 66, 82, 117 all read `9.99999993922529029077850282192230224609375e-9`; plain r8 control differs exactly there |
| S2 | PARAMETER-only expressions with `SQRT`, real `**` and `GAMMA` (`init_reff_funeedles` :36-58) | every operand is a PARAMETER (`rhoi`, `a_geo_*`, `b_geo_*`, `nu`, `mu`): gfortran folds them at compile time, no libm call at run time | module constants equal to the folded values (the dump prints them exactly; `coeff.npz` holds the final arrays), NOT glibc `pow` / `tgamma` (this differs from E-R2 of the NWP port, where the operands are run-time variables) | dump of `init_reff_funeedles`: twelve constant assignments, 0 calls; `nm -u mo_snow_ice_reff.o` lists `pow` only (no `tgamma`, no `sqrt`) |
| S3 | `reff_coeff_fu_snow(1) = reff_coeff_fu_snow(1)*bf1`, `(3) = (3)*bf3` (:60-61) | the only run-time arithmetic of the init routine | one IEEE double multiplication each: `47.61769212057387... * 0.79043052394155444...`, `0.11374313166077326... * 0.70710678118654757...` | dump; banked `reff_coeff_fu_snow = [37.63847733175283, -0.25, 0.08042853971072707, -0.5, 0.5]` |
| S4 | `x**c` with a run-time REAL(wp) base (:124-125, :140-141, :162) | real(8), `-O0` | glibc `pow` through the `_pow` hook (rule A1) | dump: five `__builtin_pow` calls on three lines; `nm -u`: `pow` |
| S5 | `iwc = 1000.0_wp * qi * rho` (:160) | left to right | `(qi * 1000.0) * rho` | dump: `iwc = (*qi * 1.0e+3) * *rho` |
| S6 | `83.8_wp * iwc**0.216_wp * 1.0e-6_wp` (:162) | left to right, three separate constants | `(pow(iwc, 0.216) * 83.8) * 1.0e-6`; NOT `83.8e-6 * pow(...)` (the NWP kernel's pre-multiplied `_RRTM_QI_C1` is another routine's constant) | dump: `(__builtin_pow (D, 2.16e-1) * 8.38e+1) * 9.99999999999999954748e-7` |
| S7 | `c5 / (c1 * x**c2 + c3 * x**c4)` (:124-125, :140-141) | as written | `c5 / (c1 * pow(x, c2) + c3 * pow(x, c4))` | dump |
| S8 | `IF (x > 0._wp)`, `IF (iwc > 0._wp)`: strict; `+0`, `-0` and negative values take the else branch | scalar branch on traced state | hard form `where(x > 0, then, eps32)`; the `pow` argument of the unselected branch must be made safe (negative base gives NaN) — RULE 5 switch for stage C | gcov: both arms of each IF taken (counts below) |
| S9 | `ice_x = 0._wp; IF (temp < tmelt) ... ice_x = qi/(ncn+eps)` (:108-112) | strict `<`; `temp = tmelt` gives 0 | `where(temp < tmelt, qi / (ice_number + eps32), 0.0)`: `+0.0` at and above `tmelt` whatever the sign of `qi` | gcov line 109: 10388 / 4464; `grid` holds `tmelt` and its two neighbours |
| S10 | `snow_x`: `ncn = snow_number(temp, rho*qs)`, `ncn = ncn / snow_lambda(rho*qs, ncn)`, `snow_x = rho*qs / (ncn + eps)` (:84-86) | `rho*qs` evaluated three times (same value); the snow number is passed to `snow_lambda` before the division | same order; helpers from `icon_aes_graupel` | dump of `snow_x` |
| S11 | `ice_number`, `snow_number`, `snow_lambda` | `mo_aes_graupel`, already ported | repo `icon_aes_graupel.ice_number` (public since stage B) / `_snow_number` / `_snow_lambda` (RULE 4, not ported again); their compiled values are banked as `out_ice_number`, `out_snow_number`, `out_snow_lambda` so a mismatch can be assigned to "helper" or "new code" (vote D7) | r8 control: helper traces bitwise |
| S12 | subnormal operands or results | XLA CPU runs with flush-to-zero / denormals-are-zero (graupel rule R16) | no rule possible; all such points are in the cases `subnormal` and `fu_x_subnormal` (vote E1); stage B decides how the port is compared there | `meta.json` `subnormal_counts`: zero in the five other cases (writer refuses otherwise) |
| S13 | `reff_coeff_fu_*` are unset until `init_reff_funeedles` runs | ICON calls it once in the RRTMGP setup | constants at import; the oracle calls the init routine before anything else | wrapper `oracle_init`, called in `Oracle.__init__` |

Folded values of `init_reff_funeedles` as the compiler emitted them (dump; index 0-based there):
ice `[10.8431814001012600812146047246642410755157470703125, -0.333333333333333314829616256247390992939472198486328125, 2.1935544544784253417901709326542913913726806640625, same as [1], 0.5]`;
snow before broadening `[47.61769212057387079539694241248071193695068359375, -0.25, 0.113743131660773266755626309532090090215206146240234375, -0.5, 0.5]`,
`bf1 = 0.79043052394155444151380152106867171823978424072265625`,
`bf3 = 0.70710678118654757273731092936941422522068023681640625`.

## Fixture design (votes D6, D7, E1, E5)

All inputs are 1-D arrays; `q` is passed as `qi` to the ice functions and as `qs` to the snow functions.
Inputs are finite with `rho > 0`; ICON defines no handling of NaN / Inf or `rho <= 0`, so none is banked,
and the writer refuses a case with a non-finite output. `tmelt` is read from the compiled ICON constant
(`oracle_tmelt`), not retyped. Random draws: `numpy.random.default_rng(20261223)`, order: `random`
temp, rho, q, then `fu_x`. Files: `banked/fixtures/<case>.npz` with `in_*` (captured before the call;
`in_rho_s = rho*q` is the argument given to the snow helpers) and `out_*`, `coeff.npz`, `meta.json`.

| case | points | inputs | reaches |
|---|---|---|---|
| `grid` | 2880 | 16 temperatures (180, tmelt-60, tmelt-40 and its two neighbours, 240, tmelt-20, tmelt-10, 270, tmelt and its two neighbours, 275, 290, 310, 330 K) x 9 densities (1e-3, 1e-2, 0.05, 0.1, 0.3, 0.6, 1, 1.225, 1.5 kg/m3) x 20 q (-1e-6, -0.0, 0.0, 1e-290, 1e-200, 1e-30, 1e-18, 1e-15, 1e-13, 1e-10, 1e-9, 1e-8, 2e-7, 1e-6, 1e-5, 1e-4, 1e-3, 5e-3, 2e-2, 0.1) | every IF both ways, negative and signed-zero q, strict ties in temperature; 432 Moss else-cells |
| `random` | 4096 | temp uniform 185-305 K, rho log-uniform 0.01-1.5, q log-uniform 1e-14-1e-2, every 20th q = 0 | the physical range; 205 Moss else-cells |
| `thresholds` | 62 | `rho*q` at `qmin = 1e-15` and at `rho_s_mn = 2e-7` with one ulp either side (rho 1 and 0.5); temp at tmelt-40 and tmelt with both neighbours; temperatures around the crossing of `5 EXP(0.304 (tmelt-T))` with `nimax = 250e3` (237.5586 K, both neighbours) | the helper thresholds from both sides |
| `eps_observable` | 288 | rho in {1e2, 1e4, 1e6, 1e8, 1e10, 1e12} x 8 temperatures x 6 q | makes the kind of `eps` in `qi/(ncn+eps)` visible in most cells (210 of 288 `ice_x` values differ between single and double eps, up to 6e-9 relative) |
| `subnormal` | 100 | q in {5e-324, 1e-320, 1e-310, 2.2250738585072014e-308, 1e-300} x rho in {1e-5, 1e-3, 0.3, 1, 1.5} x temp in {200, 250, 270, 280} | subnormal q (60), `rho*q` (56), `iwc` (48), `ice_x` (37), `snow_x` (36); 4 cells with `iwc = +0` although `q > 0` |
| `fu_x` | 1004 | x in {0.0, -0.0, -1e-12, 1e-300} + 400 log-spaced + 600 random log-uniform values in 1e-18..1e-2 kg | the two private radius functions directly, 3 else-cells |
| `fu_x_subnormal` | 4 | x in {5e-324, 1e-320, 1e-315, 1e-310} | subnormal mean mass |

Total 8434 points, 68 arrays, 92146 banked values; `banked/` is 429 kB in 15 files (`du --apparent-size`).

Sanity check of the oracle against hand arithmetic (`grid`, T = tmelt-20, rho = 1, q = 1e-5): Moss radius
3.09916014655863e-05 m (83.8e-6 x 0.01^0.216 = 3.0992e-05), `ice_number` 2185.1459735919575 (= 5 e^6.08),
`ice_x` 4.576353305823e-09 kg. Over `random` the Moss radius spans 0.13 to 144 micrometres: the routine
has no clamp (ICON clamps later, see HANDOFF).

## Evidence

Logs are in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/aes_snow_ice_reff/oracle_<job>.log`.
The files in `banked/` are the output of job 11922668 (job tree at 6b8715f618, node g064), whose lines are:

- `RESULT visibility copy: differs from ICON's file in line 15 only (blank -> one PUBLIC statement)`
- `RESULT literal-kind copy: differs in lines 81 106 127 143 164  only, each by the suffix _4`
- `RESULT objects oracle vs r8pin: 12 of 13 object files byte-identical; only oracle_wrapper.o differs (default real kind probe)`
- `RESULT tree dump: 3 lines call pow/tgamma/sqrt in the whole module, 0 of them in init_reff_funeedles`
- `RESULT fixtures fix_oracle: 7 cases, 8434 points and the coefficient arrays written; refused: none; default real kind 4`
  (cov: kind 4; r8pin and r8: kind 8)
- `RESULT compare fix_oracle vs fix_cov: BITWISE; 68/68 input and output arrays equal, 92146 values`
- `RESULT compare fix_oracle vs fix_r8pin: BITWISE; 68/68 input and output arrays equal, 92146 values`
- `RESULT r8diff fix_oracle vs fix_r8: plain -fdefault-real-8 NOT bitwise, 6532 of 92146 values differ; every gated prediction holds`
- `CONTROL compare can fail: RESULT compare fix_oracle vs fix_r8: NOT BITWISE (21 arrays differ); 47/68 input and output arrays equal, 92146 values`
- `CONTROL r8diff can fail: RESULT r8diff fix_oracle vs fix_r8pin: plain -fdefault-real-8 NOT bitwise, 0 of 92146 values differ; PREDICTION FAILED`
- `RESULT compare fix_oracle vs fixtures: BITWISE; 68/68 input and output arrays equal, 92146 values`
  (this run vs the bank committed before it, which job 11922631 had produced with the first version of
  the harness at 947f15790c; the `.npz` files of the two jobs are byte-identical)
- `RESULT coverage mo_snow_ice_reff lines 1-99999: 51/51 executable lines executed, 0 never executed, 0 lines with an untaken branch`
- `RESULT coverage mo_aes_graupel lines 451-533: 20/20 executable lines executed, 0 never executed, 0 lines with an untaken branch`
- `control mo_aes_graupel: 276 never-executed lines outside lines 451-533 (code this oracle does not call)`
  (the gcov summary does see unexecuted code)
- `ORACLE_JOB_DONE /burg-archive/glab/users/pg2328/_icon2_build/aes_snow_ice_reff/out/11922668`

Earlier runs: 11922631 (947f15790c, node g064) first produced the bank; 11922637 (62493c1f6e, node g006)
rebuilt it on another node and reproduced it BITWISE (`RESULT compare fix_oracle vs fixtures: BITWISE;
68/68 input and output arrays equal, 92146 values`). In those two runs, before the wrapper got its kind
probe, the oracle and r8pin libraries had the same sha256 (14830a05...).

Job 11922675 (job tree at 169447bf5a, node g006) rebuilt everything against the committed bank:
`RESULT compare fix_oracle vs fixtures: BITWISE; 68/68 input and output arrays equal, 92146 values`,
`RESULT coverage.txt: identical to the committed report`, `RESULT r8_control.txt: identical to the
committed report`, `ORACLE_JOB_DONE .../out/11922675`.

Not shown to fire: the fixture writer's refusals (a non-finite value; a subnormal value outside the two
subnormal cases). No case violated them. The subnormal counter itself does see subnormals
(`meta.json`: 60 / 56 / 48 / 37 / 36 in the `subnormal` case).

Plain `-fdefault-real-8` control, cells that differ from the oracle (`banked/r8_control.txt`):

| case | `ice_x` | `snow_x` | `ice_reff_moss` (= else-cells) | `ice_reff_funeedles` | `snow_reff_funeedles` | direct Fu ice / snow |
|---|---|---|---|---|---|---|
| `grid` (2880) | 36 | 902 | 432 | 1360 | 1175 | |
| `random` (4096) | 8 | 192 | 205 | 1224 | 324 | |
| `thresholds` (62) | 0 | 12 | 0 | 16 | 12 | |
| `eps_observable` (288) | 210 | 0 | 0 | 227 | 0 | |
| `subnormal` (100) | 0 | 60 | 4 | 51 | 76 | |
| `fu_x` (1004) | | | | | | 3 / 3 |
| `fu_x_subnormal` (4) | | | | | | 0 / 0 |

Largest relative difference: 6.08e-9 where the literal is the result, 7.6e-13 in `snow_x`, 2.9e-16 in
`ice_x` of the physical cases (one or two units in the last place: `grid` 30 cells by one and 6 by two,
`random` 7 and 1; counted on the bit patterns of the run of job 11922668).

## Findings checked by measurement

- Batch-1 "fact" REFUTED (found by GLM, measured by the plain r8 control): it said that with physical densities
  no fixture can tell a single-precision from a double `eps` in `ice_x`. The plain r8 control shows
  `ice_x` differing by one or two ulp in 36 of 2880 `grid` cells and 8 of 4096 `random` cells. A port with a
  double 1e-8 therefore fails on the physical cases too, only rarely; `eps_observable` makes it fail in
  210 of 288 cells. The case is kept.
- codex, batch 1: the planned underflow cell `q = 1e-320, rho = 1e-5` gives `iwc` about 1e-322, not 0.
  CONFIRMED by arithmetic; the `subnormal` case uses `q = 5e-324, rho = 1e-5` and holds 4 cells with
  `iwc = +0`, `q > 0` (`meta.json`: `iwc_else = 4`).
- codex, batch 2: subnormal counts of inputs and outputs do not exclude subnormal intermediates. The
  writer therefore also counts `iwc` recomputed as `1000*q*rho` (the one intermediate of the module that
  is not an input or output); zero outside the `subnormal` case.
- GLM, batch 1: helper traces might not be bitwise under `-fdefault-real-8`. Measured: bitwise (gate).
- GLM, batch 1: points with `q <= 0` must not be dropped by the finite-output rule. Measured: no case
  refused; `grid` has 432 cells with `snow_x <= 0` and they reach the snow else-branch.

## UNCOVERED

By gcov (`banked/coverage.txt`, gcc 10.2 `gcov -b -c` over all fixture calls of the coverage build):
`mo_snow_ice_reff.f90` 51 of 51 executable lines executed, no untaken branch. Branch counts (taken / not
taken): `temp < tmelt` (:109) 10388 / 4464; `x > 0` snow (:123) 7778 / 656; `x > 0` ice (:139)
5755 / 2679; `iwc > 0` (:161) 6785 / 641. The three helpers (`mo_aes_graupel.f90:451-533`) 20 of 20
lines, `rho_s > qmin` (:485, :510) 17646 / 4632.

Not covered, and why:
- NaN / Inf inputs and `rho <= 0` (division by zero in `ice_number`): ICON defines no behaviour; no fixture.
- Calls before `init_reff_funeedles` (coefficient arrays unset in ICON): not exercised.
- OpenACC paths (`!$ACC` lines are comments in this CPU build).
- An exact tie `5 EXP(0.304 (tmelt-T)) = nimax`: not constructible in floating point; the computed
  crossing and its two neighbours are banked, 2860 points take the `nimax` arm and 4566 the other.
- `MIN` / `MAX` of the three helpers are branchless at `-O0` with gfortran 10.2, so gcov cannot see their
  arms. Counted on the banked inputs instead (points with snow, `rho_s > qmin`: 5882): temperature clamp
  of `snow_number` above tmelt 1588, below tmelt-40 1968, inside 2106, exact ties 110 + 110;
  `MAX(rho_s, rho_s_mn)` 2449 / 3411 and 22 exact ties; snow number at its cap 1e9 in 506 points.
  NOT counted (needs the formula, i.e. the port): which operand wins in `MIN(n0smx, MAX(n0smn, n0s))`
  apart from the cap, and `MAX(n0s4*y, n0s5)` (its second arm is listed as `untaken-branch mo_aes_graupel:491`
  in the graupel oracle's own coverage, `../aes_muphys/banked/coverage.txt`). These lines belong to the
  already ported graupel scheme.
- Wrapper `oracle_wrapper.f90`: 100 % of lines; untaken gcov branches there are loop / array-descriptor
  branches of gfortran, no source branch exists.
- One compiler, one glibc, one CPU type (manifest). `pow` on another libm may round differently; stage B
  compares through the glibc hooks.
- Subnormal behaviour of the port under XLA (rule S12): settled in stage B (vote B8, "KNOWN DIFFERENCE" below).

## Stage B: hard-form JAX port (2026-12-23)

Ported (vote D1): `ice_reff_moss` and `ice_x`, as `icon_aes_ice_reff_moss(consts, rho, qi)` and
`icon_aes_ice_x(consts, temp, rho, qi)` in the new module
`packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_aes_ice_reff.py` (votes B1, B3), with
`icon_aes_ice_reff_constants()` for the traced constants (vote B5). ICON's hard form only: the module
says so in its docstring and its `__physics_contract__` has `"differentiable": False` (vote B12).

RULE 4 search before writing (edit tree at 479cad2e22):
- `grep -rn -i -E 'snow_ice_reff|funeedles|ice_reff_moss|reff_moss|\bmoss\b' packages src tests scripts --include=*.py`: no hit.
- `grep -rn -E '83\.8|0\.216' packages src --include=*.py`: one relevant hit,
  `icon_effective_radius.py:142` (`_RRTM_QI_C1, _RRTM_QI_C2 = 83.8e-6, 0.216`), the Moss-type branch of
  ICON-NWP's `calculate_reff` (:596-598: the water content divided by the cloud fraction,
  `c1 * exp(c2 * log(x))`, clamped to 4-99 um): another routine with other arithmetic, not reusable
  bitwise (rule S6).
- `grep -rn -i -E 'def [a-z_0-9]*ice_number|def [a-z_0-9]*cooper' packages src --include=*.py`:
  `icon_aes_graupel.py:497 _ice_number` (mo_aes_graupel's `ice_number`: reused) and
  `icon_effective_radius.py:479 _cooper` (ICON-NWP's: capped by the caller with the NWP scheme's
  `znimax`, no division by the density; another routine).
- `grep -rn -i -E 'def [a-z_0-9]*(ice_x|x_ice|ice_mass|mean_ice|crystal_mass)' packages src --include=*.py`:
  `icon_aes_graupel._ice_mass` (`MAX(m0_ice, MIN(qi/ni, mi_max))`, a clamped mass, not `ice_x`) and
  `icon_graupel.icon_crystal_mass` (NWP): neither is `qi / (ncn + eps)` with the `tmelt` gate.

Reused, not written again: `icon_aes_graupel.ice_number` (with that module's constants dict, `Switches`
and `_exp` hook), `icon_switches.Switches`, and for the comparison the AES graupel harness's `glibc_hook`
and `stats` (`../aes_muphys/port/compare_port.py`, loaded by path as the NWP radius harness does).
The only change to existing code: `_ice_number` is renamed `ice_number` in `icon_aes_graupel.py`
(definition and its one call site, :497 and :726; vote B2), because the repository forbids importing a
private name from another module. The AES graupel port's own bitwise test still passes after the rename
(job 11922797 at d537ad036d: `2 passed in 56.16s`).

### Rules as the port uses them: audit records

Source spans are lines of `mo_snow_ice_reff.f90` at 7de853356c unless another file is named. "Compare"
is `port/compare_port.py --libm` under x64 and
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'` (job 11922794, commit
d537ad036d, node g207, jax 0.9.1); the mutants are job 11922795 at the same commit. No rule had to be
revised: the first comparison was bitwise. S12, which stage A had left open, was settled by a
measurement and vote B8.

| rule | source span | assumptions | evidence | known failure conditions |
|---|---|---|---|---|
| S1 single-precision `1.0e-8` -> `float(np.float32(1.0e-8))` (`_REFF_EPS`, key `reff_eps`) | :106 (`eps` of `ice_x`), :164 (else value of `ice_reff_moss`) | ICON built without `-fdefault-real-8`; `wp` is real64 | compare bitwise; mutant `eps64` (the double 1e-8) differs in the 432 `grid` and 205 `random` else-cells of the Moss radius and in 36 / 8 / 210 `ice_x` cells of `grid` / `random` / `eps_observable`, the counts of stage A's plain r8 control | an ICON build with `-fdefault-real-8` would need the double |
| S4 real `**` -> `_pow` hook (glibc `pow` in the compare, `jnp.power` otherwise) | :162 | real(8) base at run time, `-O0`: gfortran calls glibc `pow` | compare bitwise; mutant `powexp` (`exp(b*log(x))`) differs in 1552 of 2880 `grid` cells, by at most 146 ulp there and 210 ulp in the compared cells of `subnormal` | another libm may round differently (glibc 2.28 here). Measured, not relied on: without the hooks (job 11922796) the Moss radius is still bitwise in all five cases (the final radius; the intermediate `pow` values were not compared) |
| S5 `iwc = (1000 * qi) * rho` | :160 | left to right | compare bitwise; tree dump (stage A) | no mutant: whether `1000 * (qi * rho)` would also pass on these fixtures is not measured |
| S6 `(83.8 * pow(iwc, 0.216)) * 1.0e-6`, three separate constants | :162 | left to right | compare bitwise; mutant `premul` (`83.8e-6` as one constant) differs in 1792 of 2880 `grid` cells and 2994 of 4096 `random` cells, by at most 2 ulp | constants closed over as Python floats could be folded together by XLA when its algebraic simplifier is on; S14 keeps them out of the literals; the effect of closing over them is not measured |
| S8 `IF (iwc > 0)` -> `where(iwc > 0, ..., eps)` | :161-165 | strict; `+0`, `-0` and negative `iwc` give the else value | compare bitwise incl. the else-cells (`grid` 432 with q = -1e-6, -0.0, 0.0; `random` 205); in-process test of the else value; source mutant `>=` fails the test file (job 11922835) | subnormal `iwc` (S12). The unselected `pow` sees `iwc <= 0` (NaN for a negative base, never selected; numpy prints "invalid value encountered in pow" from the hook): no guard, vote B6, so the derivative is unusable there until stage C |
| S9 `ice_x = 0; IF (temp < tmelt) ice_x = qi / (ncn + eps)` -> `where(temp < tmelt, qi / (ice_number + eps), 0.0)` | :108-112 | strict `<`; `+0.0` at and above `tmelt` whatever the sign of `qi` | compare bitwise; `grid` holds `tmelt` and its two neighbours with negative and `-0.0` q; in-process test | subnormal `qi` or result (S12) |
| S11 `ice_number` -> repo `icon_aes_graupel.ice_number(Switches(hard), consts, temp, rho)` | `mo_aes_graupel.f90:519-531` | finite `temp`, `rho > 0`; the helper carries gfortran 8's MIN rule (its own oracle's compiler), this oracle is gfortran 10.2 | the banked `out_ice_number` is compared by itself: bitwise on all 7426 points, no exemption. Without the glibc `exp` hook it is not (job 11922796: 340 of 2880 `grid` cells, at most 3 ulp, from XLA's own `exp`) | NaN `temp`: the helper returns `nimax / rho`, gfortran 10.2 NaN (read off the two MIN rules, not measured; ICON defines no NaN handling; vote B7) |
| S12 subnormal operands and results | every operation | XLA's CPU backend treats subnormal operands as zero and flushes subnormal results (seen in probe job 11922748: `q > 0` false for q = 1e-310) | case `subnormal` (100 points): see "KNOWN DIFFERENCE" below; compared cells bitwise | the port cannot reproduce ICON where a quantity of the chain is subnormal |
| S14 (new) every non-zero literal of the two routines is a key of the traced `consts` dict (the zeros of the tests and of `ice_x` stay literals) | :106, :160-164 | a traced value is not a compile-time constant, so XLA cannot fold two of them together; this does not forbid reassociation as such | vote B5; that the evaluation order is kept is shown only for the measured configuration, by the bitwise compare | other XLA flags or versions: not measured beyond the 1e-12 check of `test_production_hooks_match_the_oracle` |

Rules S2, S3, S7, S10 and S13 concern the six routines that are not ported (vote D1). Stage B has no
evidence for them beyond stage A's.

### Comparison with the oracle (deliverables 2 to 4)

`port/compare_port.py FIXTURE_DIR --libm`: the port, under `jax.jit`, on the banked inputs of the five
temperature / density / q cases; three arrays per case (`ice_reff_moss`, `ice_x`, and `ice_number` from
the reused helper, so that a mismatch can be assigned to the helper or to the new code). Bitwise means
identical bytes including the sign of zero; the "both sides subnormal" exemption of the earlier ports
(R16) is NOT applied. The run aborts unless exactly these five cases were compared.

Job 11922794 (commit d537ad036d):
- `RESULT grid: BITWISE 3/3 arrays, 2880 points`
- `RESULT random: BITWISE 3/3 arrays, 4096 points`
- `RESULT thresholds: BITWISE 3/3 arrays, 62 points`
- `RESULT eps_observable: BITWISE 3/3 arrays, 288 points`
- `RESULT subnormal: BITWISE 3/3 arrays, 100 points` (158 of its 300 values compared, see below)
- `RESULT port-vs-oracle (hard, libm=True, mutant=''): 5 cases, 15 arrays of ported routines, 22136 values compared, 142 exempt (subnormal chain): ALL BITWISE`

Not compared, by name (vote B9): the arrays `ice_reff_funeedles`, `snow_x`, `snow_reff_funeedles`,
`snow_number`, `snow_lambda` of those five cases, the cases `fu_x` (1004 points) and `fu_x_subnormal`
(4 points), and `coeff.npz`. They belong to the six routines that are not ported. So "every banked
fixture" here means every banked array of a ported routine: 15 of 68 banked arrays, 22278 of 92146
banked values.

Controls that the comparison can fail (job 11922795, same commit; each run ends
`NOT ALL BITWISE`, exit status 4):
- `--mutant eps64`: `RESULT grid: DIFF {"ice_reff_moss": [432, 36736058, 6.08e-09], "ice_x": [36, 2, 2.9e-16]}`
  (cells, largest difference in ulp, largest relative difference), `eps_observable` `ice_x` 210 cells.
- `--mutant premul`: `ice_reff_moss` differs in 1792 / 2994 / 62 / 216 / 36 cells of `grid` / `random` /
  `thresholds` / `eps_observable` / `subnormal`, at most 2 ulp.
- `--mutant powexp`: `ice_reff_moss` differs in 1552 / 2178 / 49 / 216 / 36 cells, up to 210 ulp.
- Without the hooks (`compare_port.py` without `--libm`, job 11922796): `ice_number` and `ice_x` are not
  bitwise (`RESULT grid: DIFF {"ice_x": [280, 3, 4.4e-16], "ice_number": [340, 2, 3.5e-16]}`), the Moss
  radius is. The hooks are therefore part of the bitwise configuration.

Test file `tests/atmosphere/microphysics/unit/test_icon_aes_ice_reff.py` (vote B11), 7 tests: the
bitwise comparison with the verdict line pinned (22136 compared, 142 exempt, so the exemption cannot
grow unseen), the three mutants, the banked cases taking both arms of both IFs, and the two else-values
in process (eager and jitted). Job 11922834 (commit 058a7a3a83): `7 passed in 24.41s`.
Non-vacuity of the test file (job 11922835, throwaway tree at 058a7a3a83 with the one source edit
`iwc > 0.0` -> `iwc >= 0.0`): `3 failed, 4 passed` — the bitwise test and both in-process tests fail;
the four that pass are the three mutant tests (a mutant of a mutant is still not bitwise) and the
fixture test (it reads the bank only).

Repository rule checks at d537ad036d (job 11922798: contracts, private cross-imports, inline
coefficients, hardcoded constants, parameter specs, saturation and formula re-implementation):
`1 failed, 15400 passed, 4 skipped`; the failure is
`test_no_formula_reimpl[exner_potential_temperature]`, which fails on `main` too (files under
`idealized/dcmip*`, not touched here).

### KNOWN DIFFERENCE: subnormal numbers (rule S12, vote B8)

XLA's CPU backend treats subnormal numbers (below 2.2250738585072014e-308) as zero. ICON does not.
Stage A put every such point into the case `subnormal`; the comparison checks that the other four
cases declare none and that its own numpy masks reproduce the counts stage A banked (q 60, `iwc` 48,
`ice_x` 37), otherwise it aborts. In `subnormal` a cell is left out of the verdict iff a quantity of
that routine's own chain is subnormal in IEEE arithmetic (Moss: q, 1000 q, 1000 q rho; `ice_x`: q or
the banked `ice_x`). Measured (job 11922794):
- `ice_reff_moss`: 64 of 100 cells exempt. In 4 the port equals the oracle anyway (`iwc` underflows to
  0 in ICON as well). In the other 60 the port returns the no-ice value 9.99999993922529e-09 m where
  ICON returns a Moss radius of 1.228e-74 to 4.459e-71 m: in 48 of them `iwc` itself is subnormal, in
  the other 12 only q is (1000 q rho is normal again, but XLA has already read q as zero).
- `ice_x`: 78 of 100 cells exempt. In 41 the port equals the oracle; in the other 37 the port returns
  0.0 where ICON has a subnormal mass, 4.9e-324 to 4.0e-309 kg.
- `ice_number`: no exempt cell.
The remaining 36 + 22 + 100 = 158 values of the case are bitwise. Physical meaning: ice contents below
about 1e-308 kg/kg are "no ice" for the port. The differences are far below any cloud-optics table
range (ICON clamps `reff_ice` afterwards), but they are differences from ICON's hard form, so they are
recorded here and in the module docstring, not hidden.

### UNCOVERED by the port comparison

- The 142 exempt values above (reported, not "passing").
- The six routines not ported, their fixtures and arrays (listed above).
- NaN / Inf inputs and `rho <= 0`: no fixture (stage A); the NaN-temperature difference of S11 is read
  off the code.
- float32 state: the comparison is x64 only.
- Default XLA flags (no ISA cap, algebraic simplifier on) and `jnp.power` / XLA `exp` instead of glibc:
  not bitwise by construction; with the fixed flags and no hooks `ice_number` / `ice_x` differ by at most
  3 ulp on the banked points (job 11922796); with default flags nothing is measured.
- Derivatives: stage B is the hard form; no gradient is tested.
- The evaluation order of `1000 * qi * rho` (S5) has no mutant.

## Votes (2026-12-23; Claude / GLM glm-5.4 / codex; prompts and answers in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/aes_snow_ice_reff/vote_A*`, codex jobs 11922601, 11922611)

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| D1 | routine table: port `ice_reff_moss` and `ice_x`; the other six not applicable (A) / port all eight (B) / only `ice_reff_moss` (C). Recommendation only: the coordinator decides | A | A | A | A, pending coordinator |
| D2 | oracle and fixtures cover all eight routines (A) / only the ported ones (B) | A | A | A | A |
| D3 | `mo_exception`: two-routine stub (A) / build libfortran-support (B) | A | A | A | A |
| D4 | PRIVATE entities exposed by one PUBLIC statement in a checked build copy (A) / no source change (B) | A | A | A | A |
| D5 | default-real-kind control: coverage build bitwise + r8 with kind-pinned literals bitwise + plain r8 gated to the literal cells (A) / plain r8 listed only (B) / first two only (C) | A | A | A | A |
| D6 | fixture cases `grid`, `random`, `thresholds`, `eps_observable`, `fu_x` (A) / random only (B) | A | A | A | A, amended by E1 |
| D7 | bank the three helper traces (A) / not (B) | A | A | A | A |
| D8 | job script name `build_run_snow_ice_reff_oracle.sbatch` (A) / `build_run_aes_reff_oracle.sbatch` (B) | A | A | A | A |
| E1 | subnormal points only in the two extra cases `subnormal`, `fu_x_subnormal`, writer refuses them elsewhere; `grid` q 5e-324, 1e-300 replaced by 1e-290, 1e-200 (A) / keep them in `grid` and `fu_x` (B) / none at all (C) | A | A | A | A |
| E2 | PUBLIC statement replaces blank line 15, ICON's line numbers kept (A) / inserted line (B) | A | A | A | A |
| E3 | bank the compiler's tree dump as evidence for the folding and literal rules, report only (A) / no dump (B) | A | A | A | A |
| E4 | coverage report: whole module + helper lines 451-533 (A) / module only (B) / all of `mo_aes_graupel` (C) | A | A | A | A |
| E5 | random case and `fu_x` sweep as specified, seed 20261223 (A) / other (B) | A | A | A | A |
| E6 | report r8-with-pinned-literals as the bitwise control and plain r8 as the gated negative control, and say plainly that plain r8 is not bitwise (A) / first two comparisons only (B) | A | A | A | A |
| R1 | plain r8 gate: logic-only localisation, sizes of the remaining differences counted (A) / recompute ICON's two `eps` lines in numpy inside the checker (B) / rewording only (C) | A | A | A | A |
| R2 | proof that a build used `-fdefault-real-8`: wrapper returns `KIND(1.0)` + object-file identity gate (A) / grep the compiler's warning (B) / log the command (C) | A | A | A | A |
| R3 | a rebuild must reproduce the committed bank: hard gates (A) / report only (B) | A | A | A | A |
| R4 | coverage summary fails only on a missing or empty gcov report (and when its own control sees no unexecuted line of `mo_aes_graupel` outside the helper span, i.e. the parser is blind); unreached lines are reported and pinned through R3 (A) / fail on any unreached line (B) | A | A | A | A |
| R5 | concrete values behind the fixture design (`grid` densities, the 62 `thresholds` points, `eps_observable` temperatures and q) as banked (A) / change (B) | A | A | A | A |
| R6 | `tmelt` for the fixture generator from the compiled ICON constant (A) / from `legoesm.constants` (B) | A | A | A | A |
| R7 | bank also holds `coverage.txt`, `r8_control.txt`, the two source-copy diffs and the tree dump (A) / fixtures and manifest only (B) | A | A | A | A |

Voters' remarks that changed the harness: codex's underflow correction and subnormal-intermediate remark
(E1, the `iwc` count); GLM's request to assert that line 15 is blank and that the helper span is still
451-533 (both gates are in the job); codex's request that the five `_4` edits be compared against the
visibility copy (done). R1-R7 were voted after the fact, together with review round 2 (codex job
11922679, GLM by pasted diff): they are choices made while fixing round 1 or while turning the voted
fixture design into code. Choices made without a vote: none.

Stage B votes (2026-12-23; prompt `vote_B_body.md`, answers `vote_B_claude.md` (written before the others
were read), `vote_B_glm.out`, `vote_B_codex.out`, codex job 11922762):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| B1 | where the kernels live: in `icon_effective_radius.py` (A) / new module `microphysics/icon_aes_ice_reff.py` (B) / inside `icon_aes_graupel.py` (C) | B | B | B | B |
| B2 | how `_ice_number` becomes importable: renamed `ice_number` in place, definition and one call site (A) / a public function that calls it (B) | A | A | A | A |
| B3 | names `icon_aes_ice_reff_moss(consts, rho, qi)`, `icon_aes_ice_x(consts, temp, rho, qi)`, `icon_aes_ice_reff_constants()` (A) / ICON's bare names (B) | A | A | A | A |
| B4 | ICON's unused argument `temp` of `ice_reff_moss`: dropped (A) / kept (B) | A | B | A | A |
| B5 | constants: traced dict = the whole graupel constants dict + `reff_eps`, `moss_g_per_kg`, `moss_a_um`, `moss_b`, `moss_um_to_m` (A) / only the keys read today (B) / Python floats closed over (C) | A | A | A | A |
| B6 | hard form `where(iwc > 0, pow(iwc, b) ..., eps)` without a guard of the unselected `pow` (A) / guard now (B) | A | A | B | A |
| B7 | reuse the helper unchanged although its MIN rule is gfortran 8's; compare it with the banked trace; record the NaN case (A) / a second `ice_number` with the 10.2 rule (B) | A | A | A | A |
| B8 | case `subnormal`: exempt exactly the cells whose own chain holds an IEEE subnormal, count them, record what the port returns; no exemption anywhere else, not even R16 (A) / R16 only, stage ends not bitwise (B) / drop the case (C) | A | A | A | A |
| B9 | compare `ice_reff_moss`, `ice_x`, `ice_number`; list the Fu / snow arrays and cases as not ported (A) / port all eight routines (B) | A | A | A | A |
| B10 | controls: three built-in one-site mutants (`eps64`, `premul`, `powexp`) plus one mutant tree with a source edit (A) / one mutant (B) | A | A | A | A |
| B11 | test file `tests/atmosphere/microphysics/unit/test_icon_aes_ice_reff.py` (A) / `tests/atmosphere/test_icon_aes_ice_reff_oracle.py` (B) | A | A | A | A |
| B12 | ship `__physics_contract__` with the new module now, `differentiable: False` (A) / leave it to stage D (B) | A | A | A | A |

Remarks: codex on B6, "guard the inactive power argument to prevent NaN gradients while preserving
selected results bitwise" (outvoted for stage B; it is exactly what stage C must do); codex on B7,
"finite temperature alone does not guarantee finite exponential output" (true: an overflowing `EXP`
gives +Inf, and both MIN rules then return `nimax`). GLM answered at the third attempt (two HTTP 429).

## Review record

Round 1 (commit 17c42b227c; codex job 11922642, answer `review_A1_codex.out`; GLM by pasted code): both
VERDICT FIX. Each finding was checked before anything changed; fixes are in 6b8715f618.

| # | reviewer | finding | check | outcome |
|---|---|---|---|---|
| 1 | codex HIGH, GLM | the plain r8 gate counts but does not localise differences in `ice_x`, `snow_x` and the public Fu radii; the line "only where the literals are read" claimed more than was gated | read the gate: true | gate extended by the three localisation checks listed under "Oracle"; verdict line reworded; what stays only counted is stated |
| 2 | GLM | identical library sha256 of oracle and r8pin is also what a mislabelled rebuild would give | no gate showed that the option reached the compiler | wrapper reports `KIND(1.0)`, job checks 4 / 8 per build and object-file identity instead of the library hash |
| 3 | codex HIGH | the coverage summary cannot fail (an empty gcov file gives 0/0 and success) | true | fails when nothing is parsed; a rebuild must reproduce the committed `coverage.txt` and `r8_control.txt` byte for byte |
| 4 | codex MEDIUM | gcov / copy failures swallowed; stale files in a reused output directory | true | failures are gates; a non-empty output directory is refused |
| 5 | codex MEDIUM | coefficient arrays bypass the finite check | true | checked (finite, not subnormal) |
| 6 | codex MEDIUM | `python -O` would disable the `wp` and INTENT(IN) asserts | true | explicit raises |
| 7 | codex LOW | "one ulp" contradicts the 2.9e-16 in `r8_control.txt` | counted on the bit patterns: one or two ulp | text corrected |
| 8 | codex LOW | "every AES radiation call" ignores the guards at `mo_interface_aes_rad.f90:93-95` | read the file: true | text corrected here and in the routine table |
| 9 | codex LOW | five, not six, public elemental functions; `qmin` is at :66, the Cooper constants at :526-528 | grep: true | comments corrected |
| 10 | GLM | `snow_x` eps observability not gated | vote D5 had asked for it | gated (at least one cell) |
| 11 | GLM | `oracle_wp_ok` might be vacuous | it compares `wp` with `c_double`, which is its purpose | no change (REFUTED) |
| 12 | GLM | no coverage of `mo_aes_graupel` | the three helpers are reported (20/20 lines); the rest is the graupel scheme, not this one (vote E4) | no change |

Round 2 (commit 169447bf5a; codex job 11922679, answer `review_A2_codex.out`; GLM by pasted diff):
codex VERDICT SHIP with two wording findings, GLM VERDICT FIX with one conditional finding.

| # | reviewer | finding | check | outcome |
|---|---|---|---|---|
| 13 | codex LOW | the job script's header still said the plain r8 build "must differ exactly where the literals are read" | true (1800 cold `grid` cells, 36 differing `ice_x`) | comment reworded |
| 14 | codex LOW | the `r8diff` verdict printed "NOT bitwise" even with 0 differing values (the control line) | true | prints "bitwise" when nothing differs; the banked report is unchanged |
| 15 | GLM HIGH, conditional on the job not using `pipefail` | `fixtures ... \| tee log \|\| fail` would take tee's status and swallow a failed fixture run | the script starts with `set -euo pipefail` (line 25), so the status is python's: REFUTED | no change to the gate; a control now runs the fixture command on a missing library and requires the pipeline to fail |
| 16 | GLM LOW | failure messages of `r8diff` without case names; a hardcoded "12 of 13" | artefacts of the abridged paste: the code names case and array and counts the objects | no change (REFUTED) |
| 17 | GLM LOW | the comparison with the committed reports is skipped silently when a banked file is missing | true | the job prints a NOTE line when it skips |

Round 3 (commit a39f4e7e26; codex job 11922706, answer `review_A3_codex.out`; GLM by pasted text):
codex VERDICT SHIP, GLM VERDICT SHIP, both on a39f4e7e26. Job 11922705 ran that commit:
`CONTROL a failing fixtures run fails its pipeline: OSError: ...`, `CONTROL r8diff can fail: RESULT
r8diff fix_oracle vs fix_r8pin: plain -fdefault-real-8 bitwise, 0 of 92146 values differ; PREDICTION
FAILED`, `RESULT compare fix_oracle vs fixtures: BITWISE; 68/68 input and output arrays equal, 92146
values`, `RESULT coverage.txt: identical to the committed report`, `RESULT r8_control.txt: identical to
the committed report`, `ORACLE_JOB_DONE .../out/11922705`.

| # | reviewer | finding | outcome |
|---|---|---|---|
| 18 | codex LOW | vote R4's text did not mention that the coverage summary also fails when its control finds no unexecuted line outside the helper span | text of R4 completed (this commit) |
| 19 | codex LOW | the `r8diff` verdict line can read "bitwise ... PREDICTION FAILED" when the failure is differing inputs or shapes, which are not counted in the number of differing values; the gate itself fails correctly | OPEN, cosmetic: left as is so that the reviewed code is unchanged; fix with the next change to `run_oracle.py` |
| 20 | GLM, non-blocking | the pipeline control assumes `no_such_library.so` does not exist in the fresh output directory; a stale file could only make the control fail, never pass wrongly | no change (the job refuses a non-empty output directory) |

Commits after a39f4e7e26 change this file only.

## OPEN FOR COORDINATOR

1. Scope (vote D1, A/A/A as a recommendation): port only `ice_reff_moss` and `ice_x`; mark the six
   Fu-needle items not applicable. `init_reff_funeedles` IS called by ICON, but nothing reads what it
   sets. Also: is `ice_x` wanted at all (it only fills the output field `x_ice`)? Either answer is
   covered by the banked oracle.
2. The stage brief asks for "the -fdefault-real-8 control build bitwise equal". ICON's own source makes
   that impossible for this module (five default-kind literals). Delivered instead: `-fdefault-real-8`
   with those literals kind-pinned is bitwise on all 68 arrays (and every ICON object file is
   byte-identical), and the plain build differs in 6532 of 92146 values, with every gated prediction
   holding. Say if another control is wanted.
3. For the wiring decision later (nothing wired here): ICON clamps `reff_ice` to the cloud-optics table
   range only afterwards, in `mo_rte_rrtmgp_interface.f90:1838` (group `rte_rrtmgp`); the routine itself
   returns 1e-8 m for no ice and has no upper bound. The comment at `mo_rte_rrtmgp_radiation.f90:66`
   calls `reff_ice` "Fu needles" while the code passes the Moss radius (`mo_interface_aes_rad.f90:132`).

## HANDOFF

- Branch `feat/icon2-aes_snow_ice_reff`, pushed. Commits: 947f15790c harness and routine table;
  a555b5b4ea first bank and this file; 62493c1f6e controls; 6b8715f618 review round 1 fixes; 169447bf5a
  the bank of job 11922668; a39f4e7e26 review round 2 fixes; then this file only (see `git log`). Job ids:
  `icon_port_jobs/scope2/aes_snow_ice_reff/jobids.txt`.
- Done, with proof (lines quoted under Evidence): routine table
  (`docs/icon_port/schemes/aes_snow_ice_reff.json`, all flags false); compiled oracle of all eight
  routines; 7 fixture cases, 8434 points, 92146 values, banked (429 kB in 15 files) by job 11922668 at
  6b8715f618; coverage build and kind-pinned `-fdefault-real-8` build BITWISE; plain `-fdefault-real-8`
  differs in 6532 values with every gated prediction holding; coverage 51/51 lines and both arms of all
  four IFs of the module; four controls show the gates can fail; the bank was reproduced bitwise on a
  second node (job 11922637) and by every later job (11922675 on node g006, 11922705 on node g064).
- Review: three rounds (tables above). Round 3: codex SHIP and GLM SHIP on a39f4e7e26, the last commit
  that touches code; one cosmetic finding (19) is open. Commits after it change this file only; the
  rebuild at the branch head is the last `oracle_*.log` in the log directory and is named in the stage
  report. A finished scheme needs both reviewers' SHIP on its final commit again (stage E).
- `banked/manifest.txt` is the manifest of the job that produced the bank (11922668 at 6b8715f618); its
  `harness_sha256` lines are the harness files of that commit. Later commits changed messages, comments
  and controls only, and every later job reproduced the bank (fixtures bitwise, both reports byte for
  byte: job 11922675 at 169447bf5a, node g006).
- Next (stage B, hard port): read the rule table S1-S13. Suggested home, to be voted: add the kernels to
  `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_effective_radius.py` beside the NWP
  kernels (the scout's recommendation) and reuse `icon_aes_graupel._ice_number` (and `_snow_number`,
  `_snow_lambda` if the snow functions are ported). Compare bitwise on every banked case with x64, the
  XLA flags of the brief and the glibc `pow` / `exp` hooks (`../aes_tmx/port/compare_port.py`); expect
  the two subnormal cases to need their own treatment (S12). Mutant controls that must fail: `eps` as a
  double 1e-8 (210 of 288 `ice_x` cells of `eps_observable` change, 36 of `grid`), `83.8e-6`
  pre-multiplied (S6), `pow` replaced by `exp(c log x)`. To rebuild the oracle: `sbatch -o <log>
  --export=ALL,WT=<job tree>,EXPECT_SHA=<sha> scripts/cluster/icon_physics/build_run_snow_ice_reff_oracle.sbatch`
  (9 s); it checks that the rebuilt outputs and reports equal the committed bank.
- Stage C will need smooth forms for three traced-state switches: `iwc > 0` (the derivative of
  `iwc**0.216` is unbounded as `iwc -> 0`: use a guarded power), `x > 0`, `temp < tmelt`; the helpers'
  switches already have smooth forms in `icon_aes_graupel`.
- Open votes: none. OPEN FOR COORDINATOR: the three items above.
