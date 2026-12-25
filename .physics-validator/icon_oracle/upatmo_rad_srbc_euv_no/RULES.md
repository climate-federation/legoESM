# ICON upper-atmosphere heating by O2 (Schumann-Runge), extreme UV and NO - ForTress rules (CLAUDE.md RULE 6)

Scheme key `upatmo_rad_srbc_euv_no`. Source: ICON release-2026.10-public, commit
7de853356c97db40d9f57105c58e72c3bf822cb0, three files in `src/upatmo/physics/`: `mo_upatmo_phy_srbc.f90` (sha256 `8e5ed67f...caf02`),
`mo_upatmo_phy_euv.f90` (`3aa8617e...d40a7`), `mo_upatmo_phy_no.f90` (`9a3fb094...67dfe`).

Status: **stages A to D done**, repaired after the first independent audit (stage E): compiled oracle; a JAX port, `packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_upatmo_heating.py`, whose hard limit (ICON's
branches as they are) is bitwise equal to it under the conditions given in "The port"; a smooth differentiable default, section "The smooth default". Nothing is wired.

What the routines do. Each returns a temperature tendency [K/s] on (column, level) arrays from plain inputs:
- `srbc_heating`: absorption of sunlight by O2 in the Schumann-Runge continuum and bands (Strobel 1978, HAMMONIA coefficients), with a
  pressure-dependent efficiency for the continuum (Mlynczak and Solomon 1993);
- `euv_heating`: absorption between 5 and 105 nm by O2, N2 and O in 37 bands (EUVAC, Richards et al. 1994), efficiency 0.49;
- `no_heating`: cooling by the 5.3 um emission of nitric oxide (Kockarts 1980).

ICON uses them only when its upper-atmosphere physics is switched on (off by default), from 50, 90 and 60 km upwards
(`mo_upatmo_impl_const.f90`, `startHeightDef`).

## Scope: the routine table

`docs/icon_port/schemes/upatmo_rad_srbc_euv_no.json`, one row per routine.

| routine | file:line | decision |
|---|---|---|
| `srbc_heating` | srbc:48 | port |
| `euv_heating` | euv:153 | port; the Sun-Earth distance [AU] becomes a plain input |
| `euv_flux` (private) | euv:321 | port; the whole seconds since 1990-01-01 00 UTC become a plain input |
| `euv_flux_sq` | euv:399 | port (vote A1). No caller in the ICON source: its comment names ART, an external package |
| `no_heating` | no:28 | port |

Not part of this scheme (coordinator note): `mo_orbit.f90` and libmtime. The oracle compiles them, the port does not contain them.

Search for existing code (RULE 4), edit tree at 73fadbb1b3, 2026-12-24:
- `grep -rnIl -i -E "schumann|srbc|euvac|\beuv\b|kockarts|strobel|mlynczak|nitric|extreme.?ultra|lyman" packages src scripts tests
  --include=*.py`: no file. There is no code for these processes.
- Sun-Earth distance: `radiation/solar.py: earth_sun_distance_factor(day_of_year, orbit)` returns `(a/r)^2`, so `dist_sun` = its inverse
  square root; `packages/coupler/legoesm/driver/orbit.py` builds the orbit of a run (Berger 1978 elements, series or Newton solver for the
  Kepler equation). ICON's default VSOP87 series is not in the repository.
- Constants: `N_A_icon` and `k_B_icon` in `legoesm/constants.py` are ICON's `avo` and `ak`. ICON's `argas` = 8.314472 is missing
  (`R_gas_molar` is 8.314510): stage B added it as `R_gas_icon`, next to `N_A_icon`.
- Stage B: MAX is `icon_switches.fmax_gf10`; the glibc hooks of the comparison are those of `aes_muphys/port/compare_port.py`; the column and level masks come
  from `fixtures.expected_mask`. No other repository function computes any part of these routines.

## The oracle

| file | role |
|---|---|
| `oracle_wrapper.f90` | BIND(C) entries that forward to ICON or copy ICON constants out; no arithmetic |
| `fixtures.py` | the 17 cases (numpy only), ICON's loop ranges written out as masks, a census of the switches |
| `run_oracle.py` | `fixtures`, `sensitivity`, `compare`, `coverage` |
| `scripts/cluster/icon_physics/build_run_upatmo_rad_oracle.sbatch` | builds and runs everything; ends with `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `fixtures/<case>.npz` and `fixtures/meta.json`, `manifest.txt`, `coverage.txt`, `minmax_sites.txt`, `libm_calls.txt` |

Compiled with gfortran 10.2.0, `-O0 -ffp-contract=off`, glibc 2.28, every ICON file unmodified: the three scheme files, `mo_orbit.f90`,
`mo_upatmo_impl_const.f90`, the constants modules; iconmath a66ba16b, libmtime 9e4c2bf2 (both ICON's submodule pins), fortran-support f15d8eb5.
The band tables and `euv_flux` are private, so the wrapper reads them from a generated copy of `mo_upatmo_phy_euv.f90` that differs in
three lines (module name twice, the PRIVATE statement commented out; the job checks the diff). `euv_heating` and `euv_flux_sq` come from the
unmodified file (vote A2).

Dates: the cases pass calendar dates and orbit options to ICON as its caller does. For each extreme-UV call the bank also holds what ICON's own
`mo_orbit` and libmtime made of them: `port_dist_sun` [AU] and `port_seconds` (vote A3). These two are the port's inputs.

## Fixtures

In a file: `in_*` = arguments as passed, `out_*` = results, `port_*` = see above. Arrays are (column, level), level 0 = model top; index
arguments are 1-based. When `meta.json` lists `calls` for a case, ICON was called once per label with these changes to `in_*`, and `out_*`
and `port_*` have one row per label in that order. Every output starts as -999 (error codes -999, integer), and ICON must overwrite
all of the tendency.

| case | calls | content |
|---|---|---|
| `tables` | - | the six band tables of 37 values as compiled |
| `srbc_layer_column`, `srbc_column_above` | 5 each | 24 columns x 40 levels, 1e-6 to 100 Pa (about 420 to 48 km); the 5 solar activities; O2 column of the layer alone (what ICON's caller passes, see finding F1) and accumulated from the top |
| `srbc_edges` | 6 | 11 values of mu0 x 12 pressures x 18 columns: pressure 1 and 0.01 Pa and slant column 1e18 with both neighbouring doubles, columns 0.1 to 1e30 per cm2, mu0 1e-10 with neighbours, 1e-300, 0, -0, negative. The 5 activities with an index list of all columns, and normal activity with ICON's own search (mu0 > 0) |
| `srbc_options`, `euv_options`, `no_options` | 27, 24, 10 | 8 columns x 10 levels: level range given, half given, outside the grid, empty; column sub-range with dark and with sunlit end columns; index list with and without length, unordered, truncated, naming dark columns, of length zero; no sunlit column; with and without error code |
| `srbc_zero_column` | 5 | O2 column exactly 0: ICON's 0/0. **Hard form only** (vote A7) |
| `euv_columns` | 9 | 24 x 40; the 3 solar activities x 2 cycle options, VSOP87 and Kepler orbit, eccentricity 0.3, perpetual year, phases of the 27-day cycle of both signs |
| `euv_single_gas` | 1 | one gas heats, one gas absorbs, all 9 pairs: a mismatch names its own term |
| `euv_edges` | 2 | columns 0 to 1e30 per cm2 in three mixtures, through the range where `EXP` leaves the normal numbers; zero mixing ratios; the 11 values of mu0, with an index list of all columns and with ICON's own search |
| `euv_errors`, `euv_flux_sq_error` | 6, 2 | invalid options: error code only (vote A5) |
| `euv_flux` | 39 | 12 dates (phase 0, quarter, half, three quarters, one full cycle; before 1990; milliseconds; leap day) x 3 activities with the cycle, and without it |
| `euv_flux_sq` | 3 | minimum, maximum, mean |
| `sun` | 24 | distance and seconds for the 12 dates, both orbits |
| `no_columns` | 1 | 24 x 40 |
| `no_edges` | 1 | 7 temperatures 50 to 3000 K x 7 pressures x 6 values of O x 4 of NO, including zeros; both sides of `k10 [O] = a10` |

The profiles are smooth functions of log pressure with random offsets (fixed seeds) and are synthetic air, not a climatology. Random
inputs are rounded to 7 digits, so the bank does not depend on the processor's version of numpy's functions; edge values are exact.

Size: 19 files in `fixtures/`, 0.56 MB banked in total.

Census of the switches on state (cells below / at / above, first call of the case; the job log has it for every case): `srbc_edges`: pressure against 1 Pa
1584 / 198 / 594, against 0.01 Pa 594 / 198 / 1584, slant column against 1e18 456 / 108 / 1812, mu0 against 1e-10 1080 / 216 / 1080;
`srbc_layer_column`: 542 / 0 / 178, 362 / 0 / 358, 388 / 0 / 332, all above.

Plausibility (medians per decade of pressure over the synthetic columns, sunlit ones for the two solar routines, all for NO; normal activity; printed by
`run_oracle.py facts`): Schumann-Runge heating with the column above peaks at 126 K/day between 1e-4 and 1e-3 Pa; extreme UV gives 13 K/day at 1e-3 to
1e-2 Pa and about 3000 K/day at pressures below 1e-4 Pa; the NO tendency peaks at -25 K/day between 1e-4 and 1e-3 Pa. The extreme-UV file holds no pressure, so its
cells are sorted by the nominal pressure of the level (each column is shifted by at most 0.15 decades).

## Controls

Job 11942234, commit c0861eb3c9, node g009; log `/burg-archive/glab/users/pg2328/_icon2_build/upatmo_rad_srbc_euv_no/logs/oracle-11942234.out`,
last line `ORACLE_JOB_DONE`. "Bitwise" here means equal bytes, without any condition.

| control | decisive log line |
|---|---|
| coverage build | `compare fix_oracle vs fix_cov: 43/43 output arrays bitwise equal -> BITWISE` |
| `init` build: local variables preset (signalling NaN, -99999, .TRUE.), array bounds checked | `compare fix_oracle vs fix_init: 43/43 ... -> BITWISE`: these presets show no banked result that depends on an unset variable |
| `r8`: `-fdefault-real-8 -fdefault-double-8` | `compare fix_oracle vs fix_r8: 32/43 output arrays bitwise equal; 11 arrays differ, all of them the declared single-precision set -> SP SET MATCHES`. The 11 are the six band tables, `euv_flux` and the four extreme-UV heating arrays; largest relative change 3.1e-5. All Schumann-Runge and NO results, the distance and `euv_flux_sq` are bitwise equal |
| `r8k`: the same flags, the 222 table literals written with kind 4 | `compare fix_oracle vs fix_r8k: 43/43 ... -> BITWISE`; and `libraries: oracle and r8k are the same file, byte for byte` (`2740a5126de7b4ba`; the job checks it, and both `built` lines echo their flags). So in the compiled ICON code no other default-real literal loses anything in single precision; the one that remains, `1.463e5` (T2), is exact |
| one changed bit in one cell; oracle against r8; a truncated coverage listing | `control: the comparison sees one changed bit in one cell`, `the bitwise comparison rejects oracle vs r8`, `a truncated gcov file is rejected` |
| a failed gate stops the job | seen for real in job 11942063: `GATE FAILED: coverage`, last line `ORACLE_JOB_FAILED` |
| error codes | every call's code is compared with the one read off the Fortran (`fixtures.expected_error`); a difference stops the run |
| each real input times 1 + 1e-6, gas arrays swapped, date, orbit, column kind, level and column ranges, solar activity | `sensitivity: 37 of 37 changes are visible in the result -> ALL SEEN`. Swapping molar mass and specific heat is not in the list: they enter as a product |
| optional arguments | `srbc_options: 22 option calls equal the masked full result, zero elsewhere`, the same for `euv_options` (22) and `no_options` (10) |
| tables and flux redone in Python | `facts: band tables from the single-precision literals 6/6 bitwise, euv_flux in Python 39/39 bitwise` |
| repeated call | `srbc_layer_column: first call vs repeated as the last call: BITWISE` |
| committed bank | `compare fix_oracle vs fixtures: 43/43 ... -> BITWISE`; `banked manifest: fixture, harness and oracle library hashes agree with this run`; `banked text: 0 of 3 banked listings differ` |

The bank was made by job 11942231 (`FIRST_BANK=1`, commit 5496b92a62, node g009). An edit of a harness file needs a new bank, because the manifest holds their
hashes. The oracle library had the same hash in all seven jobs from 11942063 to 11942234 (nodes g009, g064, g085).

## Findings about ICON (facts, no change made)

- **F1 Schumann-Runge gets the O2 column of one layer.** `mo_nwp_upatmo_interface.f90:634` passes `gas_col` (the amount inside the layer,
  `mo_upatmo_phy_diag.f90:542`) as `tto2`, while the extreme-UV and non-LTE calls (:660-662, :701) pass `gas_cumcol` (accumulated from the
  model top). The routine uses it as the absorber above ("downward looking paths", srbc:190). On the synthetic columns the layer
  column gives 1.35 times the heating at 1e-4 to 1e-2 Pa and 2.3 to 2.5 times at higher pressures (medians of the `norm` call, `srbc_layer_column`
  over `srbc_column_above`, layers of 0.2 decades; `run_oracle.py facts`). That the call is a slip is PLAUSIBLE, not confirmed. The kernel takes the column as an
  input, so the port is not affected; whoever wires it has to choose.
- **F2 cancellation.** The continuum term is `(exp + exp - exp) / n2` (srbc:216-219). Against its value at 1e8 molecules per cm2 the sum of both
  terms is off by 1.5 % at 1000 per cm2, is -52 times that value at 0.1, and NaN or infinite at 0 (`run_oracle.py facts`). At 1e12 per cm2 it equals the value at 1e8 to the four digits
  printed; the smallest O2 column in the realistic cases is 1.6e12.
- **F3 invalid options.** `euv_heating` sets the error code and goes on with an unset flux index or distance (euv:276, :358); its caller
  aborts afterwards. `srbc_heating` returns zeros.
- **F4 Kepler orbit.** ICON's Kepler option divides the days since 1900 by 365 or 366 (`mo_orbit.f90:862-863`), so the phase jumps in leap years:
  0.9976 AU on 2016-06-21 against 1.0163 AU from VSOP87 (`sun.npz`). Outside this scheme (distance is an input); worth knowing before using that option.
- **F5 mu0 = 0.** `euv_heating` uses the air mass 35 / sqrt(1224 mu0^2 + 1), which is 35 at the horizon, while ICON's own search and its caller's
  list (`mo_nwp_upatmo_interface.f90:600`) take only columns with mu0 > 0: the heating drops from a finite value to 0 at the horizon. The routine itself
  does not forbid other columns: a list that names a dark column gets heating there (`euv_edges`, `idx_with_dark_columns`).

## Translation facts for stage B

Read from gfortran's own expression trees (`-fdump-tree-original`, directory `tree/` of the oracle job) and the object listings in `banked/`.

| id | Fortran pattern | guard | what the compiler evaluates |
|---|---|---|---|
| T1 | default-real literal in a table: `1.e-18_wp * (/ 1.316, ... /)`, `(/ 7.5, ... /)` | the 6 tables of 37, euv:86-136 | each literal rounded to single precision, widened, then multiplied by the double 1e-18 (so2, sn2, so) |
| T2 | `1.463e5 * f_svar(4)` | srbc:226 | exact in single precision: no literal effect |
| T3 | products of constants: `euveff * ana`, `hv * k10 * a10`, `-hv / ak`, `1 / argas`, `1/86400/27 * pi2` | PARAMETERs | folded left to right with one rounding per operation, the same as Python floats |
| T4 | `x**2` (mu0, distance) | euv:285, :280 | `x * x` |
| T5 | `a * b * c`, `a + b - c` | everywhere | left to right as written; only the two operands of a product or a sum are swapped |
| T6 | `-s * 35 / SQRT(1224 mu2 + 1)` | euv:298 | `-((s * 35) / sqrt(mu2 * 1224 + 1))` |
| T7 | `cumtte = cumtte + s1 * EXP(e)` | euv:300, 37 bands in order | a running sum from 0 in band order; not `sum()` |
| T8 | `x * (c2 + x * (c3 + c4 * x)) + c1` with `x = LOG10(p) + 1` | srbc:184-185 | Horner as written; `LOG10` is glibc's `log10`, not `log(x) / log(10)` |
| T9 | `MAX(prmu0_min, prmu0)` | srbc:174 | `maxsd` with mu0 as destination: mu0 if mu0 > 1e-10, else 1e-10 (also for a NaN) |
| T10 | `f107 * (1 + sin_27d * fact_27d)`, `SIN(fact_aux * REAL(seconds))` | euv:365-367 | glibc `sin`; only the instantaneous index f107 gets the cycle, the mean f107a does not |
| T11 | `-en_rate / (cp * rho_air)` | no:105-109 | `-(((((nd_no * C) * nd_o) * exp(B * inv_t)) / (nd_o * k10 + a10)) / (cp * rho_air))` |
| T12 | index list, level range, column range | static or a mask | the tendency is 0 outside; the list wins over mu0 <= 0 and over the column range; `nsun` without a list is ignored unless it is < 1; the level range is clamped to the grid and empty if start > end after clamping |

Run-time library calls: `exp` (srbc 4 sites, euv 1, no 1), `log10` (srbc), `sin` (euv_flux). `sqrt` is an instruction.

T1, T3 (cycle constant) and T10 are redone in plain Python by `run_oracle.py facts`: the 6 tables and all 39 rows of `euv_flux` come out bitwise.

Switches on traced state (their smooth forms: section "The smooth default"):

| switch | site | what happens at the edge in ICON |
|---|---|---|
| continuum efficiency at 1 Pa and 0.01 Pa | srbc:181-188 | the three pieces do not meet: jumps of 3.7e-5 (0.793763 to 0.7938) and 1.5e-4 (0.832153 to 0.8320) |
| band heating at n2 = 1e18 | srbc:223 | jump of 0.15 % (146520 to 146300) |
| `MAX(1e-10, mu0)` | srbc:174 | acts on every computed column; it binds for 0 < mu0 < 1e-10 and, when a list names dark columns, for mu0 <= 0 |
| sunlit, mu0 > 0 | srbc:139, euv:253 (own search), interface:600 (ICON's caller) | finding F5 for the extreme UV; a given list replaces this test |

`euv_flux`, `euv_flux_sq` and `no_heating` have no branch on state (their IFs test options and level bounds).

Subnormal numbers: XLA on the CPU sets them to 0, ICON does not. Stage B met this in 20 cells; see "The port".

## The port (stage B, hard form)

| file | role |
|---|---|
| `packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_upatmo_heating.py` | `icon_srbc_heating`, `icon_euv_heating`, `icon_euv_flux`, `icon_euv_flux_sq`, `icon_no_heating`, `IconUpatmoHeatingConfig` |
| `packages/core/legoesm/constants.py` | one new constant, `R_gas_icon = 8.314472` |
| `packages/ml/legoesm/training/param_collector.py` | one line: the module is registered in `SPEC_MODULES` (no parameter of it is trainable, vote C16) |
| `port/compare_port.py` | the comparison with the bank; `--mutants` the planted changes, `--measure` the port as shipped |
| `tests/atmosphere/test_icon_upatmo_heating_oracle.py` | runs both, pins the number of arrays, refused calls and subnormal cells of every case; options, leading dimensions, dtype |
| `port/smooth_gaps.py`, `tests/atmosphere/icon_upatmo_heating_smooth_gaps.json` | the gaps of the smooth default to the hard limit, measured and recorded |
| `tests/atmosphere/test_icon_upatmo_heating_smooth.py` | the smooth default: gaps, derivatives, sunrise, signs |
| `port/smooth_mutants.py` | 30 changes of the smooth default, each must fail the tests named with it |

Differences of interface, none of them arithmetic (votes B3 to B6):
- options are strings in `IconUpatmoHeatingConfig`, defaults as in ICON's namelist (normal activity, Lean data, 27-day cycle); an unknown option raises ValueError. That is
  stricter than ICON in three places: an unknown data set is refused at normal activity too, where ICON ignores it; an unknown cycle is refused, where ICON takes any number but 2 as "no
  cycle"; and all three options are checked by every function that takes the configuration (so `icon_euv_flux_sq` also refuses an unknown cycle), also when no column is lit or no level is asked for;
- ICON's index list of sunlit columns is a boolean mask; without it the port tests `cos_zenith > 0` like ICON;
- ICON's column range is not ported: the port computes every column it gets. The comparison puts the range into the mask, and for NO sets the columns outside to 0;
- first and last level are ICON's: static integers from 1, both included, moved into the grid.

What "bitwise" means here: the same bytes in float64, +0 and -0 different, a NaN where ICON has a NaN (payload not compared), no tolerance, under two conditions:
glibc's `exp`, `log10`, `sin` in the three hooks of the module, and `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`. One exception, vote C1: XLA on
the CPU sets subnormal numbers (below 2.2e-308) to 0. In 20 cells, all extreme UV (18 in `euv_columns`, 2 in `euv_edges`), ICON's sum over the 37 bands is subnormal and its heating, after the
scaling by about 1e15, between 1e-300 and 2e-296 K/s; the port gives 0. The comparison accepts exactly this: port +0, ICON's band sum below 2.2e-308. To show that nothing else hides there, everything runs a
second time without XLA (`no_xla`: the same functions of the module with numpy in place of `jax.numpy`, also inside the helpers of `icon_switches.py`, a Python loop in place of `lax.scan`, and Python's `math.exp`, `log10`, `sin`, which are the C
library's; no flags), and there all values are bitwise, the 20 included. Both runs replace the three hooks, so a separate test checks that the module ships with JAX's functions in them.

### Rules as applied, with their audit records

Spans are in the T table above. "Caught" = planted change of `compare_port.py --mutants` that breaks the rule and is seen by the bank.

| rule | assumption (guard) | emission | caught | fails if |
|---|---|---|---|---|
| T1 | ICON is built with 4-byte default REAL | `_single(...)`: numpy float32 array widened to float64, times 1e-18 in float64; digits copied by a script from the Fortran text | `euv: tables in double precision` | ICON is built with `-fdefault-real-8` (then the double literals are right) |
| T2 | literal exact in single precision | plain float | - (no effect) | the literal is changed |
| T3 | products of PARAMETERs folded left to right in double | module constants and static Python floats in the same order | `no: product order`; `R_gas_icon`, `k_B_icon`, `N_A_icon` enter all of `no_columns` | `euv_efficiency` traced instead of static: same order, one more operation at run time |
| T4 | `x**2` is `x*x` at `-O0` | `x * x` | `euv: distance to the first power` (power, not rounding) | - |
| T5 | no reassociation | parentheses only where Fortran has them; `algsimp` off | `srbc: product order`, `euv: division order`, `flux: product order` | XLA's algebraic simplifier is on: last bits differ |
| T6 | | `-(s * 35) / root` | `euv: division order`, `euv: sign of the exponent` | - |
| T7 | 37 bands in file order | `lax.scan` over the bands from 0 | `euv: bands summed in reverse` | - |
| T8 | pressure > 0 | Horner form, `_log10` hook, argument `fmax_gf10(p, 0.01)` (the logarithm is used only above 0.01 Pa) | `srbc: log10 as a ratio of logarithms` | XLA's `log10`: last bits |
| T9 | `maxsd` with mu0 as destination | `fmax_gf10(cos_zenith, 1e-10)` | `srbc: mu0 floor dropped`, `srbc: mu0 floor only with a list` | - |
| T10 | whole seconds, as libmtime returns them | `_sin(omega * seconds)`; only the instantaneous index gets the cycle | `flux: 27-day cycle in the mean index too` | a caller passes fractions of a second (ICON drops them) |
| T11 | temperature, pressure, molar mass, heat capacity > 0 | `-emission / (cp * density)` | `no: sign`, `no: O and NO swapped` | - |
| T12 | list without repeated columns | mask; static level mask; `if_(computed, heating, 0)` | `sunlit: given mask ignored`, `sunlit: horizon included`, `levels: last one dropped`, `levels: not moved into the grid`, and two changes of the comparison itself | - |
| T13 | strict `>` at 1 Pa, 0.01 Pa and 1e18 per cm2 | nested `if_` (`where` at width 0), both sides evaluated, all finite for n2 > 0 | the three `tie` changes | n2 = 0: 0/0 as in ICON |
| T14 (not ICON) | a product or quotient with a power of 2 is exact unless the result leaves the range | the slant column n2 is held in units of 2^60 per cm2, and every constant it meets is scaled to match (`_N2_UNIT`), the root's by 2^30 | the whole comparison (no digit moves); `slant column per cm2` of `smooth_mutants.py` for the reason | O2 columns below 1e-289 per cm2 in float64 |

### Evidence

Logs in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_rad_srbc_euv_no/`. These are the jobs of stage B: all but the rule checks ran on commit aabc5fcc22.
Stages C and D changed the module; the same comparisons on the last code commit are under HANDOFF.

| job | what | decisive line |
|---|---|---|
| 11942923 (g055) | `compare_port.py BANK --mutants`, fixed XLA flags, glibc | `RESULT jitted port-vs-oracle: 140 arrays compared, 9 calls refused as in ICON, 3 accepted without a banked result, 20 subnormal cells set to 0, 0 differences -> ALL BITWISE` |
| same | second run without XLA | `RESULT without XLA port-vs-oracle: 140 arrays compared, 9 calls refused as in ICON, 3 accepted without a banked result, 0 subnormal cells set to 0, 0 differences -> ALL BITWISE` |
| same | planted changes, one at a time | `RESULT mutants: 31 of 31 planted changes are seen -> ALL SEEN` |
| 11942924 | `compare_port.py BANK --measure`, XLA's functions, default flags | the `MEASURE as shipped` lines, table below |
| 11942925 (g209) | the test file | `44 passed` |
| 11942926 (g161) | the test file with numpy's AVX-512 loops off (stands in for GitHub's machines) | `INDICATOR np.log10(float32 2.24) = 0.350248`, `44 passed` |
| 11942815 (commit e3e7f08b54, same module) | the rule checks of the porting brief | `3 failed, 15648 passed`: physics contract and parameter spec of the new module (both come in stage C), and `test_no_canonical_formula_reimpl[exner_potential_temperature]`, known to fail on main (porting brief, section 4), not in a file of this branch |

The 140 arrays are 6 tables, 44 calls of the Schumann-Runge routine, 36 of the extreme-UV routine, 42 flux vectors (39 + 3) and 12 calls of the NO routine; the 9 refused calls are 4 + 3 + 2 with
an invalid solar option; the 3 accepted ones are extreme-UV calls of `euv_errors` with a valid solar option (two with an invalid orbit), for which ICON's tendency is undefined or not banked. ICON's banked error codes are
compared with those the Fortran text gives (`fixtures.expected_error`). The bank's `sun.npz` is not compared: distance and seconds are inputs of the port.

### The port as shipped

`compare_port.py --measure`: the hard limit with XLA's own functions, default flags, no pass or fail; every call of the bank with a defined tendency except the zero O2 column. "Relative" is the difference of a single value divided by ICON's
value, over the values that are not 0 in the port; the values that are 0 there and not in ICON are counted apart.

| cases | float64: largest relative difference | float64: values set to 0 | float32: largest relative difference | float32: values set to 0 |
|---|---|---|---|---|
| Schumann-Runge columns and options | 1.5e-12 | none | 3.5e-3 | none |
| extreme-UV columns, single gases, options | 6.6e-16 | 18, at most 2.0e-296 K/s | 6.0e-6 | 1150, at most 1.1e-23 K/s |
| NO columns, edges, options | 5.3e-16 | none | 1.9e-6 | 20, at most 6.0e-30 K/s |
| `srbc_edges` | 1.4e-12 | none | 7.5e10 (F6) | 216, at most 6.8e-3 K/s |
| `euv_edges` | 5.8e-16 | 2, at most 1.3e-298 K/s | 6.6e-6 | 180, at most 5.2e-2 K/s |

1.5e-12 is the cancellation of finding F2: it enlarges the last bit of `exp`. The edge cases hold inputs that float32 cannot carry (job 11942810 lists the lost values by column): mu0 = 1e-300 becomes 0, so that column
counts as dark in the call with ICON's own search. All 216 lost Schumann-Runge values are in it, and all lost extreme-UV values above 1e-23 K/s; the other extreme-UV ones are at most 8.1e-24 K/s.

- **F6 single precision.** In float32 the continuum term `(exp + exp - exp) / n2` loses its digits below about 1e12 molecules per cm2: up to 0.35 % in the column cases (at 1.7e12, job 11944711; their smallest column is 1.6e12),
  and wrong by orders of magnitude at the smallest columns of `srbc_edges`. The three weights add up to 0, so the same expression with `expm1` in place of `exp` has no cancellation. That changes the
  last bits against ICON: the smooth default does it (`continuum_expm1`), the hard limit does not.

## The smooth default (stage C)

Repository rule 5: every branch on model state is smooth at the default and ICON's at `ICON_UPATMO_HEATING_HARD_LIMIT` (three widths 0, `continuum_expm1` False). `icon_no_heating`, `icon_euv_flux` and
`icon_euv_flux_sq` have no branch on state: one form only.

| switch, site | ICON | smooth form at the default | field, default | largest difference to ICON |
|---|---|---|---|---|
| efficiency at 1 Pa, srbc:181 | `p > 1`: 0.7938, else the cubic | the two values blended with a one-sided C1 step from 1 to 1.0202 Pa | `comparison_rel_width` 0.01 | 1.3e-4 of the continuum (formula); recorded 1.2e-4 of the column |
| efficiency at 0.01 Pa, srbc:183 | `p > 0.01`: the cubic, else 0.8320 | the same, 0.01 to 0.010202 Pa | same | 3.9e-4 of the continuum (formula); recorded 3.8e-4 of the column |
| bands at n2 = 1e18 per cm2, srbc:223 | `n2 > 1e18`: `1 / (a n2 + b sqrt(n2))`, else 1.463e5 | the same, 1e18 to 1.0202e18 | same | 0.22 % of the bands (formula); recorded 7.3e-4 of the column |
| mu0 floor, srbc:174 | `MAX(1e-10, mu0)` | `max_rel`: C1 within 1 % of 1e-10, exact outside | `limiter_rel_width` 0.01 | slant column 0.25 % smaller (formula); recorded 1.4e-3 of the column |
| sunlit columns, srbc:139, euv:253 | `mu0 > 0` | heating times a C1 step from mu0 = 0 to 0.001 | `cos_zenith_width` 1e-3 | 100 % at the horizon, recorded 1.0; 0 from 0.001 on |

Not a branch: `continuum_expm1` (default True) writes the continuum term `5.902e23 (f3 e1 + (w f2 - f3) e2 - w f2 e3) / n2`, `ei = exp(-si n2)`, as `5.902e23 (w f2 s3 phi(s3 n2) - f3 s1 phi(s1 n2) -
(w f2 - f3) s2 phi(s2 n2))` with `phi(x) = (1 - exp(-x)) / x`. The two are equal because the three weights add up to 0. This removes the cancellation (F2, F6) and the 0/0 at a column of 0. `phi` is
`-expm1(-x) / x`, and below x = 0.003 its series to the fourth power, because the derivative of the quotient loses digits there.

What stays exact: a mask given by the caller (vote C12: ICON's list; `mu0` is not tested then, so there is no derivative through sunrise), the level range, the options. `fmax_gf10(n2, 1e18)` under the root of the band term
has no width in either form: it changes no result, since the value is used only for `n2 > 1e18`, and it keeps the derivative of the root finite at `n2 = 0` (vote C23).

Invariants at the default: both solar tendencies >= 0, exactly 0 for mu0 <= 0 without a mask; the NO tendency <= 0. None is broken. The sunrise ramp multiplies by a factor between 0 and 1; the other smooth forms can lie on either side of
ICON. At the hard limit ICON's rounding errors make 48 cells of `srbc_edges` negative, at slant columns of 0.2 per cm2 and less (F2). What the ramp costs: columns with 0 < mu0 < 0.001 are 0.1 % of the sunlit half of the Earth, and the factor is 1/2 in the mean over that range.

Recorded gaps (`port/smooth_gaps.py`): for every column of the banked calls (option calls and the zero column left out, vote C20) and six synthetic `probe` columns, one inside each band, the largest |smooth - hard| over the levels
divided by the column's largest |hard|, for each field alone and for the whole default. The table has 241 entries. Largest change in the columns of realistic pressures and gases (`srbc_layer_column`,
`srbc_column_above`, `euv_columns`): 7.5e-3 K/day where ICON has 26.3 K/day, one of 5 columns that touch a band. In `srbc_edges` the gap of `continuum_expm1` reaches 1.04, in the columns of
high sun: they hold cells with a slant column of 0.1 molecules per cm2, where ICON's own value is a rounding error (F2).

Accuracy against the formulas redone with 100 digits (test `test_values_and_derivatives_against_100_digits`, 53 points: O2 columns from 0 to 2e24 and slant columns to 2e28 per cm2, both ends and the middle of every band but the
dark end of sunrise, `phi` on both sides of its
switch, sunrise, absent gases): values within 4.4e-16 in float64 and 3.6e-7 in float32; forward and reverse derivatives within 8.8e-13 and 3.2e-4 relative, the slopes with respect
to pressure and mu0 apart where they are nearly 0 (absolute tolerance in vote C21).

The slant column is computed in units of 2^60 per cm2 (rule T14, vote D32). Per cm2, float32 cannot hold the derivative of the band heating with respect to it above about 1e26 per cm2 (sun below 2.6 degrees at the surface): it is
below 1e-38, so reverse mode returned 0 for derivatives with respect to the O2 column and mu0 that float32 can hold, 3415 of 17575 for the column in the bank (codex, round D1; job 11944711). In the other direction, the slope of the slant
column itself, `column / mu0^2`, overflowed next to the horizon and made forward-mode derivatives NaN (codex, round C1); until round D1 that slope was cut there (votes C25, C29). With the unit, both stay in range (job 11944720: none of the
17575 lost) and the cut is gone. No value changes in float64; in float32 the 456 values of `srbc_edges` that were 0 because the slant column overflowed are there now. Values, forward- and reverse-mode derivatives are finite in float32 in every
banked call of the tests (all but the option calls and the zero column), slant columns of 1e40 included, for tangents up to 1000 (`test_float32_values_and_forward_derivatives_are_finite`, `test_vjp_is_finite_in_every_banked_column`). With each
banked value as a column of its own, the slopes with respect to the gas columns and mu0 are those of float64 (`test_float32_keeps_the_slopes_of_float64`), for the Schumann-Runge routine up to slant columns of 1e34 per cm2.

What float32 still loses in reverse mode (job 11944948, each banked value as a column of its own, slopes between 1e-37 and 1e37 in float64):
- with respect to mu0 in the Schumann-Runge routine, 180 of 16272, all at slant columns of 1e40 per cm2 (an O2 column of 1e30 per cm2; the whole atmosphere has 4.5e24). They become inaccurate between 1e34 and 1e35. Next to mu0 = 1e-10 without a mask, where the
  sunrise factor is 3e-14, its product with the slope of the heating is lost earlier; the slopes there are off by at most 4.6e-18 K/s per unit of mu0 (job 11945003);
- with respect to molar mass, heat capacity, pressure, mu0 and NO, 888 in the three routines together, only where the tendency itself is at most 2.5e-30 (Schumann-Runge), 1.1e-23 (extreme UV) and 5.5e-23 K/s (NO);
- with respect to O in the NO routine, 152 of 1841 (and others are wrong), where O quenches NO completely: the slope is the difference of two nearly equal numbers. Lost slope times mixing ratio is at most 3.2e-14 K/s; the largest tendency there is 3.9e-6 K/s.

`log10(p)` is taken of `fmax_gf10(p, 0.01)`: where p <= 0.01 Pa the logarithm is not used, and at p = 0 its derivative would make the derivative of the whole column NaN. No result changes, in either form.

## UNCOVERED

The smooth default: second derivatives (the steps are C1, so the second derivative jumps at their ends); NaN inputs. No column of realistic gases lies in the band of the mu0 floor
or of the sunrise ramp: these gaps are recorded on `probe` and edge columns.

The port: extreme-UV options with an invalid orbit (the port has no orbit), the distance and the seconds (inputs), more than one block, NaN inputs, repeated entries of an index list.
float32 is measured, not compared. The oracle:

`banked/coverage.txt`: no line of the five routines is left unexecuted. The untaken branches are all compiler-made checks, not branches of the text:
- the descriptor tests of the optional index list and of the function results (srbc:49, euv:155, :321, :399);
- a second presence test gfortran puts inside `MAX(1, opt_...)` of an argument already known to be present (srbc:105, :111, euv:219, :225,
  no:73, :79; seen in the expression tree). Both clamps are reached in both directions by `levels_clamped`, `levels_above_klev`, `levels_below_1`;
- failure tests of ALLOCATE and DEALLOCATE (srbc:136, :236, euv:250, :313).

Never exercised: a NaN input; an index list naming a column twice; the tendency with invalid options in `euv_heating` (undefined in ICON). The option
`solvar_type = transient` exists in the namelist but both routines treat it as invalid.

## Votes

Stage A, 2026-12-24, one prompt (questions with the facts), Claude / GLM / codex (job 11941960), majority wins:

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| A1 `euv_flux_sq`: port (A) or "not applicable, no caller" (B) | A | B | A | A |
| A2 private items through a renamed copy without PRIVATE, only for the tables and `euv_flux` (A), or indirectly (B) | A | A | A | A |
| A3 real `mo_orbit` and libmtime, distance and seconds banked (A), or stubs (B) | A | A | A | A |
| A4 r8 control: exactly the declared arrays differ, and a second build with kind-4 literals is bitwise (A), or only a note (B) | A | A | A | A |
| A5 invalid options: extreme UV error code only, Schumann-Runge code and zeros (A), or not run (B) | A | A | A | A |
| A6 Schumann-Runge with layer and accumulated column (A), or the layer column only (B) | A | A | A | A |
| A7 zero O2 column banked as "hard form only" (A), or a stated precondition (B) | A | A | A | A |
| A8 fixture design as proposed (A), or changed (B) | A | B | B | B: added all solar-activity x data-set and activity x cycle combinations, dates at both extremes and at 0 of the cycle, both orbits, independent temperature, mass and specific heat, zero O and NO, both regimes of the NO quenching, truncated and non-contiguous index lists |
| A9 names of the job file and the directory (A) | A | A | A | A |

Open question A10, "what would let a wrong port pass": GLM asked for outputs filled before the call (done, -999) and an edge grid for `no_heating` (done); codex for
repeated calls, hashes and planted failures for swapped gas columns, distance scaling, band order and ignored list lengths. The first two are done,
the swaps are in the `sensitivity` control; the rest are mutants of the port and belong to stage B.

Stage B, 2026-12-24, questions with the facts, before the port was committed, Claude / GLM / codex (job 11942337):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| B1 one module `radiation/icon_upatmo_heating.py` (A) or three (B) | A | A | A | A |
| B2 names `icon_srbc_heating`, ..., spelled-out arguments, arrays (..., nlev) (A) | A | A | A | A |
| B3 options as strings in a config, ICON's defaults, ValueError for anything else (A), or ICON's integers (B) | A | A | A | A |
| B4 optional mask of sunlit columns that replaces the test mu0 > 0 (A), or always mu0 > 0 (B) | A | A | A | A |
| B5 level range as ICON's 1-based integers with its clamping (A), or a mask (B) | A | A | A | A |
| B6 column range not ported (A) or ported (B) | A | A | A | A |
| B7 `R_gas_icon` next to `N_A_icon` (A), other name (B) | A | A | A | A |
| B8 in the config only the extreme-UV efficiency 0.49 (A), nothing (B), also the NO rates (C) | A | A | A | A |
| B9 zero O2 column: ICON's non-finite value, no guard, stated precondition (A), or a guard now (B) | A | A | A | A |
| B10 everything else bitwise without tolerance; ValueError exactly where ICON refuses the solar option (A), or other (B) | A | A | B: name the exceptions, the port is stricter | A, and the exceptions are listed above |
| B11 the proposed planted changes (A), or more (B) | A | A | B: ignored list length, dropped end column, floor only with a list, cycle in both indices, one-bit corruption | A, with all of codex's additions |
| B12 file names (A) | A | A | A | A |
| B13 print the port as shipped in float64 and float32 (A) | A | A | A | A |

Open question B14, "what would let a wrong port pass": GLM: undefined extreme-UV tendency with an invalid option (never compared, only the refusal), mu0 between 0 and 1e-10, a list with a dark
column, exact ties (all in the bank). codex: tables compared on their own, complete cases and call labels, masks and own search both used, hooks that replace only elementary functions (all done).

Stage B, choices met while building, asked together with review round B1, Claude / GLM / codex (job 11942704):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 subnormal numbers: a cell may be 0 in the port if ICON's band sum is subnormal, counted, number pinned to 20 (A), or other (B) | A | A | A, +0 only, pinned per case | A, with both |
| C2 second run of the port with numpy in place of XLA, no exception allowed (A), or drop it (B) | A | A | A | A |
| C3 the ICON call with an unknown data set at normal activity is compared with the port's "lean" (A), or counted as refused (B) | A | A | A | A |
| C4 results have the dtype of the input arrays; distance and solar flux are converted to it (A), or other (B) | A | A | A | A |
| C5 distance and seconds are single numbers, as in ICON (A), or may vary by column (B) | A | A | A | A |
| C6 routine table: ported, oracle_match and tested true now, differentiable false (A), or all false until stage C (B) | A | A | A | A |
| C7 physics contract and parameter spec come in stage C, two rule checks are red for the new module until then (A), or now (B) | A | A | A | A |
| C8 float32 loss of the continuum term (F6): hard form stays ICON's, stage C decides about `expm1` (A), or change now (B) | A | A | A | A |
| C9 tests: random inputs with seed 0, leading dimensions against flat arrays to 1e-12 relative, each planted change stops at the first call that sees it, time limit 1500 s (A), or other (B) | A | A | A | A |

Stage C, asked before the smooth form was tested, Claude / GLM / codex (job 11943045):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C10 `comparison_rel_width` 0.01, `limiter_rel_width` 0.01, `cos_zenith_width` 1e-3, names and defaults of `icon_radheat.py` and `icon_aes_rad_host.py` (A), or 0.01 for the last (B) | A | A | A | A |
| C11 one-sided steps from ICON's threshold, `max_rel` for the floor, heating times the step for sunrise (A), or other (B) | A | A | A | A |
| C12 a mask given by the caller stays exact (A), or gets the ramp too (B) | A | A | A | A |
| C13 `continuum_expm1`, default True, hard limit False (A), or ICON's form always (B) | A | A | A | A |
| C14 O2 column of 0 allowed at the default, finite limit and derivative (A), or a precondition (B) | A | A | A | A |
| C15 `phi` with a series below x = 3e-3, private to the module (A), or switched at machine epsilon as `_expm1_over_x` of rrtmgp does (B) | A | A | A | A |
| C16 `euv_efficiency` excluded from training, "bounds pending, no driver reads this kernel yet", as in `icon_aes_droplet_number.py` (A), or tunable with a new entry in the list of unreachable parameters (B) | A | A | A | A |
| C17 gap table: each field alone and all, every banked solar column and one probe column per band, relative to the column's largest value (A), or other (B) | A | A | A | A |

Open question C18, "which other checks": GLM: hard limit through the same code path with inputs on the thresholds (`srbc_edges`, bitwise), derivatives in every band and towards a column of 0 (100-digit test), signs, darkness, level range under jit, vmap and
grad (`test_only_computed_cells_have_a_derivative`, `test_one_column_at_a_time`, `test_signs_at_the_default`, `test_sunrise`). codex: forward and reverse derivatives against a high-precision reference in both precisions, exact night,
mask and level range with their gradients, the hard limit again with planted violations. All done.

Stage C, choices met while building, asked with review round C1, Claude / GLM / codex (job 11943227):

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C19 floor of the gap table 1e-11 (A), because rounding reaches 8.0e-13 and the smallest other gap is 1.2e-10, or 1e-12 (B) | A | A | B | A (2 to 1) |
| C20 the 47 banked option calls are left out of the gap table (A; measured: no gap in any), or kept (B) | A | A | B | A (2 to 1) |
| C21 tolerances of the test file (below) (A), or other (B) | A | A | A, with more points | A, with ten points at the mu0 floor and one at a pressure of 0 |
| C22 `limiter_rel_width` >= 2 refused, as in `icon_radheat.py` (A) | A | A | A | A |
| C23 no width for `fmax_gf10(n2, 1e18)` (A) | A | A | A | A |
| C24 "differentiable" false for `euv_flux_sq` (constant data), true for the other four (A) | A | A | A | A |
| C25 (superseded by D32) slope of the slant column cut where it would overflow the dtype (A), or above 1e28 per cm2 in both dtypes (B, Claude's first proposal, refused by codex), or only documented (C) | A | A | A | A |
| C26 `log10(fmax_gf10(p, 0.01))` in both forms (A) | A | A | A | A |
| C27 absolute part of the slope tolerance for pressure and mu0 only (A) | A | A | A | A |
| C28 the settings listed after C21 (A) | A | A | A | A |
| C29 (superseded by D32) the cut detaches 1 / mu0, so the slope with respect to the column stays (A), or the whole slant column (B) | A | A (its proposal) | A | A |

codex's reasons for B: C19, rule 5 of the repository names 1e-12 (the floor only decides which columns are listed; the values themselves are compared with 1e-12 absolute); C20, the option calls would catch a regression of masks and levels
(they are compared bitwise in the oracle test, and `test_only_computed_cells_have_a_derivative` covers their derivatives).

C25 to C27 were asked in rounds C2 and C3 (codex jobs 11943405, 11943763), C28 in job 11943849 and in GLM's round C3, C29 in round C5 (codex job 11943995).

C21 in full: values against the 100-digit reference 1e-14 (float64) and 1e-6 (float32) relative, measured worst 4.4e-16 and 3.6e-7; derivatives 1e-11 and 1e-3 relative, measured worst 8.8e-13 and 3.2e-4, and for the slopes with
respect to pressure and mu0 also 1e-14 or 1e-6 of value / argument; reference = difference quotients at 100 digits with a step of 1e-20 of the argument, 1e-12 at an argument of 0; `check_grads` of order 1, eps 1e-6, atol = rtol = 1e-6 (eps 1e-4 days for
the 27-day cycle); smooth minus hard derivative in a band > 1e-3 (smallest measured 3.6e-3); random cotangents from `PRNGKey(0)`; jit against eager 1e-12 relative and 1e-290 absolute; the default is ICON from 1.021 x0 on (bands end at 1.0202 x0);
float32 at 1e12 per cm2: default within 1e-6, ICON's form off by more than 1e-4.

C28 in full: probe columns at 1.01 Pa, 0.0101 Pa, a slant column of 1.01e18, a listed mu0 of 1.002e-10, and mu0 = 4e-4 for both solar routines; the 50 points of the 100-digit test; float32 forward mode with tangents of 1000; the
slope at mu0 = 2e-10 and 4e18 per cm2 to 1e-11 in float64 (elasticity between 0.9 and 1.1), the value to 1e-6 in float32; the slope with respect to the column at mu0 = 1e-9 and 1e16 per cm2 to 1e-3 in float32; `phi` at eight points from 0 to 1e30; one column at a time and the derivative with respect to the efficiency to 1e-12.

Stage D changed some of these points and tests: D33 below.

Stage D, Claude / GLM / codex. codex answered D30 and D31 in round D1 (job 11944585), D32 and D33 in round D2 (job 11944926), D34 in round D3 (job 11945106), D35 and D36 in job 11945389; GLM D30 to D34 in round D3, D35 and D36 are its own proposals there:

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D30 `comparison_rel_width` >= 1 refused, because the step ends at x0 (1 + w) / (1 - w) (A), or allowed (B) | A | A | A | A |
| D31 the settings of the tests listed below that no earlier vote names (A), or other (B) | A | A | A | A |
| D32 slant column in units of 2^60 per cm2 in both forms, no cut of its slope (A; replaces C25 and C29), or the units of ICON with the cut and a documented loss in float32 (B) | A | A | A | A |
| D33 new points and tests: O2 column 2e24 per cm2 at mu0 = 0.002, listed slant columns 1e25 and 2e28, all in the 100-digit test (they replace the test of the cut); float32 against float64 reverse-mode slopes of the gas columns and mu0 in every banked solar call of the gradient tests, 1e-3 relative and 1e-37 absolute (A), or other (B) | A | A | A | A |
| D34 the float32 against float64 test of D33 with each banked value as a column of its own, Schumann-Runge up to slant O2 columns of 1e34 per cm2, absolute tolerance 1e-37 for the gas columns and 1e-17 K/s per unit for mu0 (A), or other (B) | A | A | A | A |
| D35 `cos_zenith_width` >= 1 refused too, because the ramp would reach the zenith (A), or allowed (B) | A | A (its proposal) | A | A |
| D36 the absolute tolerance for mu0 in D34 is 2e-17, more than four times the largest difference found (A), or 1e-17 (B) | A | A (its proposal) | A | A |

D31 in full: `test_outside_the_bands_the_default_is_icon` on four calls, eager, bitwise; `test_sunrise` at mu0 = -0.3, -1e-300, -0, 0, 1e-12, 1e-6, 2e-4, 5e-4, 9.99e-4, 1e-3, 0.02 and 1 on one banked column; `test_flux_and_efficiency_are_differentiable` at day 9634.5
and second 8.324e8; `test_eager_equals_jit` on five calls, `test_one_column_at_a_time` on two; the cancellation test at 0.1 Pa and mu0 = 1; in the oracle file the shape (2, 3, 4) and the input ranges of `test_leading_dimensions_and_dtype`, and the six
hand-made cells of the exemption test.

After the audit, Claude / GLM / codex (jobs 11946012 and, for D43, 11946068). The audit found settings of the tests that no vote named; they had been used in every job and reviewed as code. Only D42 changed something, one sentence:

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D37 background of the six probe columns, listed below (A), or other values (B) | A | A | A | A |
| D38 numbers in the test files that no vote names one by one, listed below (A), or other values (B) | A | A | A | A |
| D39 the 30 planted changes of the smooth default with their sizes, listed below (A), or others (B) | A | A | A | A |
| D40 numbers of `fixtures.py` that A8 does not name, listed below (A), or others (B) | A | A | A | A |
| D41 GLM's two harmless remarks of round C3 stay as they are (A), or are changed (B) | A | A | A | A |
| D42 the sentence "Both solar tendencies are >= 0" of the physics contract stays without "at the default", the exception being named in the docstring only (A), or is changed (B) | A | B | B | B (2 to 1), done in ecb7c7052e |
| D43 all remaining numbers and lists of the test tools as they stand, listed below (A), or a change (B) | A | A | A | A |

D37 in full (`BASE`, `PROBES` and `probe` in `port/smooth_gaps.py`; the values that put each column into its band are in C28): 0.1 Pa, mu0 = 0.5; the columns of O2, N2 and O are equal in every probe (the Schumann-Runge
routine reads that of O2 only): 5e14 molecules per cm2, but 1e9 for the mu0 floor (slant column about 1e19), 1e12 for sunrise in the Schumann-Runge routine and 1e15 for sunrise in the extreme-UV routine; specific heat 1100 J/(kg K), molar mass 26 g/mol, mixing ratios 0.15 (O2), 0.6 (N2) and 0.25 (O); distance 1 AU, second 0, normal activity, Lean data, no 27-day cycle.
Specific heat, molar mass, distance and, for Schumann-Runge, the O2 mixing ratio are factors of the whole tendency and cancel in a gap; pressure, columns and mu0 do not. `test_every_switch_has_a_recorded_gap` checks that each column lies in its own band only.

D38 in full. 100-digit test: O2 0.21, molar mass 28.5, specific heat 1050, 0.1 Pa, mu0 = 0.5, 5e14 per cm2; extreme UV: N2 0.6, O 0.19, columns 2e16 / 7e16 / 9e15 (O2 / N2 / O), 1.01 AU, second 0; NO: O 0.02, NO 1e-5, 400 K, 1e-3 Pa, 10 Pa for the
quenched case; O2 column 1e12 at sunrise (1e15 of each gas in the extreme UV) and 1e9 at the mu0 floor; the points on either side of the switch of `phi` at 0.999 and 1.001 of it. `test_only_computed_cells_have_a_derivative`: the banked calls
`levels_3_7`, `levels_empty`, `idx_unordered_with_length`, `idx_with_dark_columns`, `all_dark`. `test_sunrise`: fifth column of the banked call, 1 AU, second 0. `test_float32_keeps_the_slopes_of_float64`: both precisions start from inputs rounded to
float32. Derivative with respect to the efficiency at 0.49. `test_leading_dimensions_and_dtype`: pressure 1e-5 to 10 Pa, 180 to 900 K, mixing ratios 0.1 to 0.4 (NO 1e-4 times that), columns 1e15 to 1e19 per cm2, mu0 -0.5 to 1, molar mass 28, specific
heat 1000, 1 AU, second 1e9. The recorded gaps are compared by the shared fixture `icon_gaps` of `tests/atmosphere/conftest.py`: 1e-6 relative, 1e-12 absolute (asked with C17).

D39 in full (`MUTANTS` in `port/smooth_mutants.py`; each must fail the tests named with it): each smooth form made ICON's in turn (six); sunrise twice as wide; the ramp in spite of a mask; the step at 1 Pa moved to 0.99 Pa; the efficiency below 0.01 Pa
in place of the one above 1 Pa; one sign of the continuum; a series factor 1/5 for 1/4; no series; each of the three guards at a column of 0 or for a huge argument removed; the unit 2^60 set to 1; the derivative cut off for pressure, sun's height (two), distance, temperature
and cycle; the logarithm of a pressure of 0; the band of the MAX half as wide; `cos_zenith_width` 1e-2 by default; the width check removed; the three limits 1, 1 and 2 of the widths raised to 9.

D40 in full: seeds 1 (Schumann-Runge columns), 2 (extreme UV), 4 (NO), 11 (options), 7 (single gas), 3, 5, 6 and 9 (edge cases); synthetic air: levels shifted by up to 0.15 decades, a base of 170 to 210 K plus 75 K around 100 Pa and 300 to 1100 K towards
the top, O taking over around 10^-3.6 Pa and O2 depleted around 10^-3.2 Pa, both shifted together by up to 0.3 decades, NO from 1e-5 to 1e-4 at its peak, molar masses 32 / 28 / 16, layer mass with g = 9.5 m/s2, mu0 -0.3 to 1 with one column at 1 and one at 0; edge
cases: molar mass 16 to 32, specific heat 900 to 1500; the 12 dates and the nine extreme-UV runs as in the file (table under "Fixtures").

D43 in full, with s = -log10(pressure / Pa), L the logistic function, u a random number from 0.1 to 1 and d one from -0.3 to 0.3, both per column. Synthetic air: O = 0.9 L((s - 3.6 + d) / 0.7), O2 = 0.21 (1 - 0.97 L((s - 3.2 + d) / 0.7)), NO = 1e-8 + 1e-4 u exp(-((s - 2.8) / 0.9)^2), the 75 K
of the temperature times exp(-((s + 2) / 1.1)^2), its rise towards the top times 1 - exp(-(s - 2.2)) from s = 2.2 on, specific heat from 3.5 R (O2, N2) and 2.5 R (O). Kepler orbit: ICON's namelist defaults, and one with eccentricity 0.3 and
perihelion 100 degrees; perpetual year 1992. `sensitivity`: a change is seen if at least one cell differs; one day later; the lists of swapped inputs and of dropped levels and columns. `facts`: bins at 1e-7, 1e-4, 1e-2, 1 and 200 Pa, O2 columns
0.1, 1e3 and 1e12 against 1e8 per cm2. Oracle job: one changed bit in one cell, coverage listings cut after 300 lines, presets of the `init` build (signalling NaN, -99999, true). The 31 planted changes of the hard form as listed in
`compare_port.py` (B11 approved the plan and codex's additions), among them 0.25 for 0.5 as the share of the solar maximum. Tests: refused widths -0.01, NaN, True and the limits 1, 1 and 2 themselves; refused options `transient`, `Lean`, `27day`,
three distances or seconds instead of one; the hand-made arrays of the test for single bits. The values of the edge grids. Everything as it stands in the files at ecb7c7052e.

## Review record

Every round is listed, with the answer of each reviewer. A finding without a change says so.

Round A1 on 638b4f95a4 (codex job 11942101: FIX; GLM: SHIP with three text corrections).

| finding | by | settled |
|---|---|---|
| F5 and the switch table said that no column with mu0 <= 0 is computed and that the mu0 floor acts only for listed columns; wrong, see T12 | codex, GLM | text corrected |
| both end columns of the restricted column range were dark, and mu0 between 0 and 1e-10 was only reached through a list | codex, GLM | cases `columns_2_7`, `norm_own_search`, `own_search` added, new bank |
| the coverage gate accepted a truncated listing | codex | the listing must reach the last line of the ICON file, an unexecuted line fails, planted failure = a cut listing |
| the option walk skipped a missing label silently; error codes were only printed; a NaN counted as "changed"; not-finite values were allowed in `srbc_edges` | codex, GLM | all four are gates now |
| a failed compilation inside the library group could pass | codex | the group runs with `set -e` active |
| identity of the oracle and r8k libraries was not checked by the job; the numbers of F1, F2 and the Python checks had no script | codex | `cmp` in the job; `run_oracle.py facts` |
| "those 222 literals are all there are" overclaims (`1.463e5`) | GLM | reworded |
| `--sp` checks which arrays differ, not by how much | codex | not changed: the same 11 arrays are compared bitwise in the r8k control |
| the byte identity of r8k would also hold if its flags were missing | GLM | the `built` lines of the job log echo the flags |
| that a failed gate suppresses `ORACLE_JOB_DONE` was not shown | GLM | seen in job 11942063 (table "Controls") |
| two lines of this file contradicted each other (status against handoff) | codex | text corrected |
| wrapper, `oracle_sun`: an orbit type other than VSOP87 is run as Kepler, where ICON sets an error code | GLM | not changed: the wrapper's only calls use the two valid orbits; invalid ones go through `euv_heating` itself (`euv_errors`) |
| wrapper, `oracle_euv_flux`: it returns no error code | GLM | not changed: all 39 calls have valid options; the invalid ones are in `euv_errors` |

Round A2 on 5159618c46 (codex job 11942213: FIX, two texts; GLM: SHIP). Both found every point of round A1 settled.

| finding | by | settled |
|---|---|---|
| F2 quoted the agreement at 1.6e12 per cm2, the script evaluates 1e12 | codex | reworded |
| the plausibility medians sorted extreme-UV and NO cells by the pressure of another case and mixed dark and sunlit cells | codex | each case uses its own cells and its own sunlit mask; numbers above replaced |
| rounding to 7 digits cannot guarantee independence of the processor in principle | codex | true: a value next to a rounding tie could still flip. Observed: the inputs were bitwise the same on every node used |
| `sensitivity` counts only cells that are finite before and after, so it would not count a change from finite to infinite | GLM | not changed: it can only miss a change that is there and then reports NOT SEEN, which fails the job; all 37 are seen |
| the control with a cut coverage listing needs a listing of more than 300 lines | GLM | not changed: that of the extreme-UV file is longer; a shorter one would make the control fail, not pass |
| the pattern that reads the table literals in `run_oracle.py facts` would skip integers and `e+` exponents | GLM | not changed: the tables contain none, and a skipped one would fail the bitwise check of the six tables |

Votes of round A2 (Claude / GLM / codex): random inputs rounded to 7 digits A / A / A; sensitivity factor 1 + 1e-6 A / A / A; outputs filled with -999 before each call
A / A / A; findings F1 to F5 recorded and reported, nothing works around them A / A / A.

Round A3 on 84ddecda95 (codex job 11942255: FIX, wording of the F1 item under HANDOFF; GLM: SHIP; it named two phrases it could not check in the log, "0.15 decades", which is in `fixtures.py`, and "realistic cases", the log's "srbc column cases").
The item now names the extreme-UV and non-LTE routines and says that the factors are medians.

Round A4 on 4d48591f20, that text only, codex (job 11942290): FIX. The factor 2.5 was given for 1 to 100 Pa, the log's bin is 1 to 200 Pa. The item says "cells above 1 Pa" now.

Round A5 on 7fee0bd636, that correction only, codex (job 11942308): SHIP, no remark. Stage A ends with SHIP from codex (A5) and from GLM (A3); between the two only this item of the text changed.

Stage B, round B1 on 21d97238a4 (codex job 11942704: FIX; GLM, with the text of 41e98dd5f2, whose module and script are the same: SHIP with remarks). Both compared the port with the Fortran term by term, codex also all table digits: no
difference in digits, signs, units, thresholds or order.

| finding | by | settled |
|---|---|---|
| the quoted relative differences left out values that became 0 | codex | `--measure` counts them, gives the largest, covers all calls; docstring and table above rewritten |
| the exemption for subnormal numbers accepted -0 | codex | +0 only, with a test of that function alone (`set_to_zero`) |
| both comparison runs replace the hooks, a wrong function shipped in one would go unseen | codex | test that the module ships with `jnp.exp`, `jnp.log10`, `jnp.sin` |
| refusals were derived from the options, ICON's banked error codes never read | codex | every banked code is compared with `fixtures.expected_error` |
| a shrinking list of planted changes, or an exchanged bank, would pass | codex | "31 of 31" and the sha256 of every banked file (manifest) are pinned by the test |
| a vector of distances would be spread over the levels | codex | ValueError unless distance and seconds are single numbers |
| `icon_euv_flux_sq` formed weighted sums where ICON copies a table | codex | copies now |
| valid calls in the error cases were neither compared nor counted | GLM | counted as "accepted without a banked result" (3), pinned |
| an invalid option in another kind of case would stop the script with a KeyError | GLM | one path for all cases now |
| the run without XLA could keep an XLA operation if `icon_switches` changed; the check added for it sees only the type of the result (round B2) | GLM, codex | the script stops unless the result is a numpy array. That sees only the end of the chain; what the module calls is `jnp`, `lax.scan`, the three hooks and `fmax_gf10`, all four replaced |
| the exemption used the default efficiency, not the call's | GLM | uses the call's |
| the run without XLA stops with an error at a pressure of 0 or below | GLM | not changed: an error is not a pass, and the bank holds positive pressures only |
| `icon_euv_flux_sq` checks the cycle, which ICON's routine does not have | GLM | kept, now stated under "Differences of interface" |
| "accepted" was concluded from any ValueError that is not about an option (round B2) | codex | such an error stops the script now, with a test |
| the planted -0 changed ordinary cells too, so it did not show that the exemption refuses -0 (round B2) | codex | replaced by the test of `set_to_zero` |
| the comparison looked the activity up with `ACTIVITY[...]`, a KeyError for a number ICON does not know (round B2) | codex | such a number becomes "unknown", which the port refuses |
| a comment in the test file named an invalid orbit as the reason for all three accepted calls, one of them has valid options (round B2) | codex | comment corrected |
| the first version of this record still had placeholders for two test jobs | codex | filled in |
| a bank and a manifest exchanged together would pass (round B2) | GLM | not changed: the manifest is a reviewed file of the repository |
| a case with one column would stop the script; the glibc hook comes from another scheme's script; the measured numbers are not pinned | GLM | not changed: no such case; the same reuse as in other ports; measurements have no pass or fail |

Round B2 on e3e7f08b54: codex (job 11942816) FIX, its rows marked B2; GLM SHIP, with three remarks on wording: the table above lacked its finding on the cycle check of `icon_euv_flux_sq` (row added), the last column of the votes had no clear
name ("result" now), the float32 sentence of the docstring did not cover the edge cases (extended). Round B3 on 8d30700eb8, the difference to B2 only (script, test, records): codex (job 11943008) SHIP, two remarks: the handoff to stage C must ask
for safe denominators and a finite gradient at an O2 column of 0 (it did then; tests `O2 column 0e+00`), and the logs did not show that the failing rule check also fails without this branch (job 11945600 shows it on the commit the branch started
from). The module's code is the same in all three rounds.

Stage C, round C1 on 5da994d528 (codex job 11943227: FIX; GLM: FIX).

| finding | by | settled |
|---|---|---|
| float32: forward-mode derivative with respect to mu0 is NaN where the slant column's own derivative overflows (1e22 per cm2 at mu0 = 2e-10) | codex | slope cut before it can overflow (vote C25), test, mutants |
| float32: an infinite slant column (1e30 per cm2 at mu0 = 1e-10) gives NaN in the step at 1e18, so NaN values and derivatives; "no banked case pairs them" | GLM | does not hold: `srbc_edges` pairs every column up to 1e30 with every mu0, dark ones included; `test_vjp_is_finite_in_every_banked_column[srbc_edges/norm-float32]` and `[srbc_edges/norm_own_search-float32]` passed (job 11943253). `_unit_ramp` returns 1 for `x >= band` before it divides. The values are asserted finite now too |
| float32: a slant column above 3.4e38 gives 0 | codex | documented; the lost value is about 2e-24 K/s at most (O2 at 0.21) |
| `log10(0)` for a pressure of 0 makes derivatives NaN although ICON does not use the logarithm there | codex | argument guarded, test point and mutant added |
| the joins of the mu0 floor are not checked independently | codex | ten points against the 100-digit reference, mutant "MAX band half as wide" |
| docstring: the floor's band is 1 %, not 0.5 %; "right to rounding" says more than was measured; the test header claims every banked call | codex, GLM | corrected |
| the 0.25 % of the floor is unproven, a blend never exceeds the larger operand | GLM | `max_rel` is not a blend of the operands: at equal operands it adds a quarter of the width, 0.0025. Kept |
| the two sides of `phi` do not meet exactly at 0.003 | codex, GLM | sizes stated in the code (3e-16, slopes 6e-13) |
| the docstring said "bitwise" without naming the form | GLM | it names `ICON_UPATMO_HEATING_HARD_LIMIT` |
| "wrong sign at 0.1 per cm2" and "0.35 % at 1.6e12" are in no test | GLM | the first is asserted on the bank now; the second is a measurement (`compare_port.py --measure`), said so |
| two of 26 planted changes of the smooth default were not seen (job 11943222): the tolerance for nearly vanishing slopes hid lost digits, and one change was undone by XLA's simplifier | own | the tolerance is for pressure and mu0 only now, the change is the original form of the term |

Round C2 on c3a2aca9a7, codex only (job 11943405: FIX; the request to GLM was still waiting and was withdrawn, because the code changed). codex took back its finding on the infinite slant column.

| finding | by | settled |
|---|---|---|
| the cut of the slope at n2 = 1e28 also removes slopes float64 can represent: at mu0 = 2e-10 and 4e18 per cm2 the heating is small, its slope is not | codex | cut by dtype, where the slope itself would overflow; 100-digit point above the old cut, mutant |
| the cut protects only tangents of about 1 (a tangent of 8 can overflow) | codex | margin of 1e6; the test uses tangents of 1000 |
| the assertion on ICON's negative value would pass if it moved to another cell | codex | the cells with 0.1 per cm2 are named |
| with the slope cut no banked column needs the guard of the unused series in `phi`: one of 29 planted changes was not seen (jobs 11943406, 11943742) | own | `test_slope_of_phi_is_finite_at_any_size` needs it |

Round C3: codex (job 11943763, on 0d74360081) SHIP, one remark (the docstring wrote the cut with cos_zenith instead of the floored mu0), worked in; GLM (on a5edc15125) SHIP, three remarks:

| finding | by | settled |
|---|---|---|
| the cut also removes the slope with respect to the column, which cannot overflow | GLM | changed (e0962c9249; test, mutant); the whole cut went in stage D (D32) |
| the planted change `srbc: log10 as a ratio of logarithms` also drops the guard `fmax_gf10(pressure, 0.01)`, so it changes two things at once | GLM | not changed (D41): the guard has its own planted change, `logarithm of a pressure of 0`, and changes no value of the bank, whose pressures are positive |
| a test compares banked floats with `== 0.1` | GLM | not changed (D41): 0.1 was written exactly, the sha256 of the bank is pinned, and an empty selection fails the test |

Round C4 on a5edc15125, codex (job 11943849): SHIP, no remark. Round C5 on e0962c9249, the difference made for GLM's first remark: SHIP from codex (job 11943995) and from GLM, no finding.

Stage D, final review of the whole change by both. Before it, on 7287020ebc, everything ran again: 11944480 (140 arrays bitwise, 31 of 31), 11944478 (44 passed), 11944477 (301 passed), 11944479 (31 of 31), 11944482 (table identical), 11944486 (345 passed without
AVX-512 loops), 11944485 (1 failed, 15709 passed, 4 skipped, the failure known on main), 11944538 (oracle built again: bank reproduced bitwise, `ORACLE_JOB_DONE`). One sentence of the docstring was corrected first: 7.5e-3 K/day is the largest change
in the banked columns of realistic air, not in all banked columns (2.6 K/day of 1.4e4 K/day in `srbc_edges`).

Round D1 on be69548c11: codex (job 11944585) FIX. The request to GLM was still waiting and was withdrawn, because the code changed. codex found no difference to the Fortran in signs, units, index base, coefficients, precision of literals, MAX, logarithm, powers or order.

| finding | by | settled |
|---|---|---|
| float32: at 2e24 molecules per cm2 and mu0 = 0.002 the derivative with respect to the slant column is subnormal, so reverse mode returns 0 for derivatives with respect to mu0 and the column that float32 can hold | codex | confirmed (job 11944711: 0 instead of 3.15e-10 and -3.15e-37; 3415 slopes of the bank). Slant column in units of 2^60 per cm2 (D32, job 11944720: none lost), three points, a test over the bank, a planted change |
| "never above ICON" is true of the sunrise ramp only | codex | reworded here and in the docstring |
| 0.35 % is not located at 1.6e12 per cm2 | codex | located: 1.7e12 per cm2 (job 11944711) |
| "both ends of every band" and "all banked calls" are too broad | codex | narrowed |

Round D2 on e2c7abb3c1: codex (job 11944926) FIX, votes D32 and D33 A; it found the scaling right and exact in both dtypes. The request to GLM was still waiting and was withdrawn again.

| finding | by | settled |
|---|---|---|
| float32 reverse mode still loses the slope with respect to mu0 at an O2 column of 1e30 per cm2 and mu0 = 2e-10 | codex | confirmed (job 11944948: 0 instead of 6.3e-16), not changed: that column is 200000 times the O2 of the atmosphere. The range is stated (1e34 per cm2) here and in the docstring |
| the new test adds up the levels of a column, so a lost slope with respect to mu0 can hide | codex | each banked value is a column of its own now (D34) |
| only a part of what float32 still loses is written down | codex | full list above, from job 11944948; the sentence on the NO routine was wrong (it is not the lowest densities) |
| "no value changes in either form" is wrong for float32 | codex | corrected |

Round D3 on 7fdc91e384, code of 5ae686ceec: codex (job 11945106) SHIP, one remark; GLM (first answer of stage D, with the whole module, the Fortran and the tests) FIX for one line. GLM checked every scaled constant and every term against the Fortran: all match.

| finding | by | settled |
|---|---|---|
| `cos_zenith_width` = 2 is accepted and halves the heating even with the sun in the zenith, the case D30 closed for the other width | GLM | refused from 1 on (D35), test, planted change |
| 1e-17 is only 2.2 times the largest difference | GLM | 2e-17 (D36) |
| 4.51e-18 is not "at most 4.5e-18" | codex | 4.6e-18 |
| with D35 one of the 30 planted changes was no longer seen by a test named with it: a width of True is refused by the new limit too (job 11945381) | own | that change names the test with NaN now (7ec2691cd5, job 11945565: 30 of 30) |

Round D4 on be283799cc, the difference from there: codex (job 11945598) SHIP, one remark: `verdicts.txt` in the log directory did not exist yet (it does since). GLM (the complete difference since 5ae686ceec) SHIP, one remark: 2e-17 is not "four times" the
largest difference 4.5e-18 but 4.4 times; row D36 says "more than four times" now.

Stage E, independent audit of be283799cc. All jobs gave the same result again (listed under HANDOFF); it found no defect in the port, the tests, the bank, the oracle harness or the routine table, and these gaps in the records:

| finding | settled |
|---|---|
| rounds A4 and A5 of stage A were missing or not named as rounds | listed above |
| round C3 gave GLM one remark instead of three | corrected above, vote D41 |
| remarks of rounds A1, A2, B2 and D4 without a row | recorded in the tables or under the round; all answers of both reviewers were read again for others, recorded there too |
| the background values of the probe columns were in no vote and not listed as unasked | vote D37; the other settings of the tests, fixtures and scripts were gone through too (D38 to D40, D43) |
| the physics contract said "Both solar tendencies are >= 0" without "at the default"; ICON's own form, which the hard limit keeps, is negative in 48 banked cells of `srbc_edges`, at slant columns of at most 0.2 molecules per cm2 (job 11945801) | sentence changed (D42, ecb7c7052e) |

Round R1 on 7104d41307, the difference made for the audit (that sentence of the module, and this file): codex (job 11946112) FIX for the records, "I ship the code"; GLM SHIP, three remarks. Both found the contract sentence right; codex compared the
evidence table with the logs and found no setting left without a vote.

| finding | by | settled |
|---|---|---|
| D39: the planted change of the efficiencies puts one value in place of the other, it does not swap them | codex | corrected |
| D43: the random shift was missing in the formulas of O and O2 | codex | added |
| the remark of round B2 on the check of the run without XLA was credited to GLM alone | codex | both named |
| D37: the slant column of the floor probe is 9.98e18, not 1e19; the columns of all three gases are equal in every probe, not only in the extreme-UV one | codex, GLM | corrected |
| D39: "from 0.99 Pa" is unclear | GLM | "moved to 0.99 Pa" |
| the row on missing remarks said that all are in the tables; some are under their round | GLM | corrected |
| two phrases of the pull request ("20 subnormal values", "jit equal to eager") | codex | corrected there: the band sums are subnormal, not the heating; the tolerance is named |

Round R2 covers these corrections, in this file only; its answers are in the log directory (`verdicts.txt`) and in the pull request.

## HANDOFF

Branch `feat/icon2-upatmo_rad_srbc_euv_no` (from origin/main 73fadbb1b3). Edit tree `/burg-archive/glab/users/pg2328/_icon2_upatmo_rad_srbc_euv_no_edit`,
job tree `..._job`; logs, prompts and answers in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_rad_srbc_euv_no/` (stage D in `stageD/`, audit in `stageE/`, repair of the records in `stageR/`): `jobs.txt` holds the job ids; `ship.sh <paths>` (message on
stdin) commits, pushes and moves the job tree; `go.sh <name> "<command>"` submits a job on it; `full.sh` submits the whole verification set; `submit_oracle.sh` rebuilds the oracle.

**Stages A to D are done, and the points of the first audit are settled.** Proof on ecb7c7052e, the last commit that changes the module (one sentence), a test or a script; the oracle harness is unchanged since job 11944538:

| job on ecb7c7052e | what | decisive line |
|---|---|---|
| 11946061 | `compare_port.py BANK --mutants`, fixed XLA flags, glibc's functions | `RESULT jitted port-vs-oracle: 140 arrays compared, 9 calls refused as in ICON, 3 accepted without a banked result, 20 subnormal cells set to 0, 0 differences -> ALL BITWISE`; the same without XLA with 0 subnormal cells; `RESULT mutants: 31 of 31 planted changes are seen -> ALL SEEN` |
| 11946059 | `test_icon_upatmo_heating_oracle.py` | `44 passed` |
| 11946058 | `test_icon_upatmo_heating_smooth.py` | `336 passed` |
| 11946063 | `smooth_gaps.py`, compared byte for byte with the stored table | `GAPS_IDENTICAL`; `RESULT smallest gap above the floor 1e-11: 1.228e-10, largest one below: 7.952e-13` |
| 11946060 | `smooth_mutants.py` on a copy of the commit | `RESULT smooth mutants: 30 of 30 seen as recorded` |
| 11946067 | both test files, numpy's AVX-512 loops off | `INDICATOR np.log10(float32 2.24) = 0.350248`, `380 passed` |
| 11946062 | `compare_port.py --measure` | the `MEASURE` lines of "The port as shipped"; the only change since job 11942924 is 216 instead of 672 values lost in float32 in `srbc_edges` |
| 11946066 | rule checks of the porting brief, and `test_param_collector.py`, `test_param_bounds_agree.py` | `1 failed, 15709 passed, 4 skipped`; the failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]`, in files this branch does not touch; it fails on the commit the branch started from too (job 11945600) |
| 11946065 | `pytest --collect-only tests/atmosphere` | `12299/12353 tests collected (54 deselected)`, no error |
| 11946064 | ruff on the files of this scheme | `All checks passed!` |

The audit ran all of it on be283799cc, with the same decisive lines: 11945787 (comparison and 31 of 31), 11945784 (44), 11945782 (336), 11945790 (`GAPS_IDENTICAL`), 11945785 (30 of 30), 11945796 (380 without AVX-512 loops), 11945788 (`--measure`),
11945794 (1 failed, 15709 passed, 4 skipped), 11945793, 11945791, and 11945801 (oracle built again, bank reproduced bitwise, `ORACLE_JOB_DONE`). It also planted five errors of its own; the tests failed for each (11945800).

Next: the coordinator's second audit or merge. `verdicts.txt` in the log directory names the head both reviewers accepted and the pull request.
1. Read "The smooth default", then the module; the smooth forms are in `icon_srbc_heating` and `_computed`.
2. `port/smooth_mutants.py` rewrites the module: run it on a copy (`smoothmut.sh` in the log directory unpacks the commit in node-local scratch).
3. Say "bitwise" only with its conditions (glibc's `exp`, `log10`, `sin`, fixed XLA flags, 20 subnormal cells); the port as shipped differs by the numbers under "The port as shipped".

OPEN FOR COORDINATOR:
- F1: ICON feeds the Schumann-Runge routine the O2 column of one layer, but its extreme-UV and non-LTE routines the column from the top. Which one a legoESM
  caller passes is a wiring decision; on the synthetic columns the layer column gives more heating, in the median 2.3 times (0.01 to 1 Pa) and 2.5 times (cells
  above 1 Pa), single cells 2.0 to 3.1 times. Possibly worth a question to the ICON developers.
- A caller that passes ICON's list of sunlit columns as a mask gets no derivative through sunrise; without a mask the default has the smooth sunrise.
- A caller of the extreme-UV routine needs the Sun-Earth distance and the date. The repository's orbit code gives `(a/r)^2`; ICON's VSOP87 is not in it.

UNASKED: none.
