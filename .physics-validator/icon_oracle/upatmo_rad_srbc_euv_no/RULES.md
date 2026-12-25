# ICON upper-atmosphere heating by O2 (Schumann-Runge), extreme UV and NO - ForTress rules (CLAUDE.md RULE 6)

Scheme key `upatmo_rad_srbc_euv_no`. Source: ICON release-2026.10-public, commit
7de853356c97db40d9f57105c58e72c3bf822cb0, three files in `src/upatmo/physics/`: `mo_upatmo_phy_srbc.f90` (sha256 `8e5ed67f...caf02`),
`mo_upatmo_phy_euv.f90` (`3aa8617e...d40a7`), `mo_upatmo_phy_no.f90` (`9a3fb094...67dfe`).

Status: **stages A and B done**: compiled oracle, and a JAX port of its hard form (ICON's branches as they are),
`packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_upatmo_heating.py`, bitwise equal to it under the conditions given in "The port".
The smooth differentiable default (stage C) does not exist yet. Nothing is wired.

What the routines do. Each returns a temperature tendency [K/s] on (column, level) arrays from plain inputs:
- `srbc_heating`: absorption of sunlight by O2 in the Schumann-Runge continuum and bands (Strobel 1978, HAMMONIA coefficients), with a
  pressure-dependent efficiency for the continuum (Mlynczak and Solomon 1993);
- `euv_heating`: absorption between 5 and 105 nm by O2, N2 and O in 37 bands (EUVAC, Richards et al. 1994), efficiency 0.49;
- `no_heating`: cooling by the 5.3 um emission of nitric oxide (Kockarts 1980).

ICON uses them only when its upper-atmosphere physics is switched on (off by default), from 50, 90 and 60 km upwards
(`mo_upatmo_impl_const.f90`, `startHeightDef`).

## Scope: the routine table

`docs/icon_port/schemes/upatmo_rad_srbc_euv_no.json`, one row per routine; "differentiable" stays false until stage C.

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

Switches on traced state, for stage C:

| switch | site | what happens at the edge |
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
| `port/compare_port.py` | the comparison with the bank; `--mutants` the planted changes, `--measure` the port as shipped |
| `tests/atmosphere/test_icon_upatmo_heating_oracle.py` | runs both, pins the number of arrays, refused calls and subnormal cells of every case; options, leading dimensions, dtype |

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
second time without XLA (`no_xla`: the same functions of the module with numpy in place of `jax.numpy`, also inside `fmax_gf10`, a Python loop in place of `lax.scan`, and Python's `math.exp`, `log10`, `sin`, which are the C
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
| T8 | pressure > 0 | Horner form, `_log10` hook | `srbc: log10 as a ratio of logarithms` | XLA's `log10`: last bits |
| T9 | `maxsd` with mu0 as destination | `fmax_gf10(cos_zenith, 1e-10)` | `srbc: mu0 floor dropped`, `srbc: mu0 floor only with a list` | - |
| T10 | whole seconds, as libmtime returns them | `_sin(omega * seconds)`; only the instantaneous index gets the cycle | `flux: 27-day cycle in the mean index too` | a caller passes fractions of a second (ICON drops them) |
| T11 | temperature, pressure, molar mass, heat capacity > 0 | `-emission / (cp * density)` | `no: sign`, `no: O and NO swapped` | - |
| T12 | list without repeated columns | mask; static level mask; `where(computed, heating, 0)` | `sunlit: given mask ignored`, `sunlit: horizon included`, `levels: last one dropped`, `levels: not moved into the grid`, and two changes of the comparison itself | - |
| T13 | strict `>` at 1 Pa, 0.01 Pa and 1e18 per cm2 | nested `where`, both sides evaluated, all finite for n2 > 0 | the three `tie` changes | n2 = 0: 0/0 as in ICON |

### Evidence

Logs in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_rad_srbc_euv_no/`. All jobs but the rule checks ran on commit aabc5fcc22; since then only the module's docstring and this file changed.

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

`compare_port.py --measure`: XLA's own functions, default flags, no pass or fail; every call of the bank with a defined tendency except the zero O2 column. "Relative" is the difference of a single value divided by ICON's
value, over the values that are not 0 in the port; the values that are 0 there and not in ICON are counted apart.

| cases | float64: largest relative difference | float64: values set to 0 | float32: largest relative difference | float32: values set to 0 |
|---|---|---|---|---|
| Schumann-Runge columns and options | 1.5e-12 | none | 3.5e-3 | none |
| extreme-UV columns, single gases, options | 6.6e-16 | 18, at most 2.0e-296 K/s | 6.0e-6 | 1150, at most 1.1e-23 K/s |
| NO columns, edges, options | 5.3e-16 | none | 1.9e-6 | 20, at most 6.0e-30 K/s |
| `srbc_edges` | 1.4e-12 | none | 7.5e10 (F6) | 672, at most 6.8e-3 K/s |
| `euv_edges` | 5.8e-16 | 2, at most 1.3e-298 K/s | 6.6e-6 | 180, at most 5.2e-2 K/s |

1.5e-12 is the cancellation of finding F2: it enlarges the last bit of `exp`. The edge cases hold inputs that float32 cannot carry (job 11942810 lists the lost values by column): mu0 = 1e-300 becomes 0, so that column
counts as dark in the call with ICON's own search, and all lost values above 1e-23 K/s are in it; the others are at most 1.2e-25 (Schumann-Runge, slant columns that overflow) and 8.1e-24 K/s (extreme UV).

- **F6 single precision.** In float32 the continuum term `(exp + exp - exp) / n2` loses its digits below about 1e12 molecules per cm2: 0.35 % at the smallest O2 columns of the column cases (1.6e12),
  and wrong by orders of magnitude at the smallest columns of `srbc_edges`. The three weights add up to 0, so the same expression with `expm1` in place of `exp` has no cancellation. That changes the
  last bits against ICON, so it is a question for the smooth default (stage C), not for the hard form.

## UNCOVERED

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

## Review record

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

Round A2 on 5159618c46 (codex job 11942213: FIX, two texts; GLM: SHIP). Both found every point of round A1 settled.

| finding | by | settled |
|---|---|---|
| F2 quoted the agreement at 1.6e12 per cm2, the script evaluates 1e12 | codex | reworded |
| the plausibility medians sorted extreme-UV and NO cells by the pressure of another case and mixed dark and sunlit cells | codex | each case uses its own cells and its own sunlit mask; numbers above replaced |
| rounding to 7 digits cannot guarantee independence of the processor in principle | codex | true: a value next to a rounding tie could still flip. Observed: the inputs were bitwise the same on every node used |

Votes of round A2 (Claude / GLM / codex): random inputs rounded to 7 digits A / A / A; sensitivity factor 1 + 1e-6 A / A / A; outputs filled with -999 before each call
A / A / A; findings F1 to F5 recorded and reported, nothing works around them A / A / A.

Round A3 on 84ddecda95 (codex job 11942255: FIX, wording of the F1 item under HANDOFF; GLM: SHIP). The item now names the extreme-UV and non-LTE
routines and says that the factors are medians; its pressure range was corrected after a further look (codex job 11942290).

Stage B, round B1 on 21d97238a4 (codex job 11942704: FIX; GLM, with the text of 41e98dd5f2: SHIP with remarks). Both compared the port with the Fortran term by term, codex also all table digits: no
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
| the run without XLA could keep an XLA operation if `icon_switches` changed | GLM | the script stops unless the result is a numpy array. That sees only the end of the chain; what the module calls is `jnp`, `lax.scan`, the three hooks and `fmax_gf10`, all four replaced |
| the exemption used the default efficiency, not the call's | GLM | uses the call's |
| the run without XLA stops with an error at a pressure of 0 or below | GLM | not changed: an error is not a pass, and the bank holds positive pressures only |
| `icon_euv_flux_sq` checks the cycle, which ICON's routine does not have | GLM | kept, now stated under "Differences of interface" |
| "accepted" was concluded from any ValueError that is not about an option (round B2) | codex | such an error stops the script now, with a test |
| the planted -0 changed ordinary cells too, so it did not show that the exemption refuses -0 (round B2) | codex | replaced by the test of `set_to_zero` |
| a case with one column would stop the script; the glibc hook comes from another scheme's script; the measured numbers are not pinned | GLM | not changed: no such case; the same reuse as in other ports; measurements have no pass or fail |

Round B2 on e3e7f08b54: codex (job 11942816) FIX, the two rows marked B2; GLM SHIP, with three remarks on wording. Round B3 on 8d30700eb8, the difference to B2 only (script, test, records): codex (job 11943008)
SHIP. The module's code is the same in all of them; the remarks (float32 sentence in the docstring, items 3 and 4 of the handoff) are worked in.

## HANDOFF

Branch `feat/icon2-upatmo_rad_srbc_euv_no` (from origin/main 73fadbb1b3), no pull request yet. Edit tree `/burg-archive/glab/users/pg2328/_icon2_upatmo_rad_srbc_euv_no_edit`,
job tree `..._job`; logs, prompts and answers in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_rad_srbc_euv_no/`: `jobs.txt` holds the job ids; `ship.sh <paths>` (message on
stdin) commits, pushes and moves the job tree; `go.sh <name> "<command>"` submits a job on it; `submit_oracle.sh` rebuilds the oracle.

**Stage A is done** (job 11942234, `ORACLE_JOB_DONE`). **Stage B is done**: the hard form, its comparison, its test; the proof is the table under Evidence.

Next, stage C (smooth default, tests, records):
1. Switches on traced state: the table "Switches on traced state, for stage C" above, i.e. three in the Schumann-Runge routine (efficiency at 1 Pa and at 0.01 Pa, bands at 1e18 per cm2), the floor of mu0, and the
   sunlit test of both solar routines (the extreme UV jumps at the horizon, F5). `icon_no_heating`, `icon_euv_flux` and `icon_euv_flux_sq` have none. A given mask `sunlit` stays exact.
2. The hard form must stay reachable (`ICON_UPATMO_HEATING_HARD_LIMIT`, widths 0) and bitwise: `compare_port.py` builds its configuration in `config()`, the widths go there.
3. Derivatives of the hard form that are not finite as written: `sqrt(n2)` and `/ n2` at an O2 column of 0; for dark columns mu0 is floored at 1e-10, so `n2` is 1e10 times the column, which overflows in float32 above
   3e28 per cm2. `jnp.where` evaluates both sides: check the gradient in dark columns and at small columns.
4. F6: vote on `expm1` for the continuum term of the default (float32, and columns below about 1e12 per cm2). With it the limit at a column of 0 is finite, but the
   expression as written is still 0/0 there: a safe denominator, the limit value at 0, and a test of the gradient at exactly 0 in float64 and float32 are needed (codex, round B3).
5. `__physics_contract__` and `__param_spec__`: two rule checks are red for the new module until they exist (`test_physics_contracts.py`, `test_param_specs.py`). `param_collector.SPEC_MODULES`: insert only after
   `legoesm.atmosphere.physics.radiation.ozone_cariolle`. The one tunable field is `euv_efficiency` (0.49; 0.366 in ICON's comment for a model without explicit NO cooling).
6. Load helper scripts in tests under a unique module name, as the oracle test does.

OPEN FOR COORDINATOR:
- F1: ICON feeds the Schumann-Runge routine the O2 column of one layer, but its extreme-UV and non-LTE routines the column from the top. Which one a legoESM
  caller passes is a wiring decision; on the synthetic columns the layer column gives more heating, in the median 2.3 times (0.01 to 1 Pa) and 2.5 times (cells
  above 1 Pa), single cells 2.0 to 3.1 times. Possibly worth a question to the ICON developers.
- A caller of the extreme-UV routine needs the Sun-Earth distance and the date. The repository's orbit code gives `(a/r)^2`; ICON's VSOP87 is not in it.

UNASKED: none.
