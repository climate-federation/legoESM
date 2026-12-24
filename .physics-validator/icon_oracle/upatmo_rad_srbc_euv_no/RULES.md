# ICON upper-atmosphere heating by O2 (Schumann-Runge), extreme UV and NO - ForTress rules (CLAUDE.md RULE 6)

Scheme key `upatmo_rad_srbc_euv_no`. Source: ICON release-2026.10-public, commit
7de853356c97db40d9f57105c58e72c3bf822cb0, three files in `src/upatmo/physics/`: `mo_upatmo_phy_srbc.f90` (sha256 `8e5ed67f...caf02`),
`mo_upatmo_phy_euv.f90` (`3aa8617e...d40a7`), `mo_upatmo_phy_no.f90` (`9a3fb094...67dfe`).

Status: **stage A done** (compiled oracle, fixtures, controls, coverage). No JAX port yet. Nothing is wired.

What the routines do. Each returns a temperature tendency [K/s] on (column, level) arrays from plain inputs:
- `srbc_heating`: absorption of sunlight by O2 in the Schumann-Runge continuum and bands (Strobel 1978, HAMMONIA coefficients), with a
  pressure-dependent efficiency for the continuum (Mlynczak and Solomon 1993);
- `euv_heating`: absorption between 5 and 105 nm by O2, N2 and O in 37 bands (EUVAC, Richards et al. 1994), efficiency 0.49;
- `no_heating`: cooling by the 5.3 um emission of nitric oxide (Kockarts 1980).

ICON uses them only when its upper-atmosphere physics is switched on (off by default), from 50, 90 and 60 km upwards
(`mo_upatmo_impl_const.f90`, `startHeightDef`).

## Scope: the routine table

`docs/icon_port/schemes/upatmo_rad_srbc_euv_no.json`, one row per routine; all flags are false until the port exists.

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
  (`R_gas_molar` is 8.314510): stage B has to add it next to `N_A_icon`.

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

Possible trap, not tested yet: for exponents between -745 and -708 `EXP` returns a denormal number; `euv_edges` goes through that range, and XLA on the
CPU may flush it to zero.

## UNCOVERED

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

## HANDOFF

Branch `feat/icon2-upatmo_rad_srbc_euv_no` (from origin/main 73fadbb1b3). Edit tree `/burg-archive/glab/users/pg2328/_icon2_upatmo_rad_srbc_euv_no_edit`,
job tree `..._job`; logs, prompts and answers in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_rad_srbc_euv_no/`
(`jobs.txt` holds the job ids, `submit_oracle.sh` commits, pushes, moves the job tree and submits the oracle job).

**Stage A is done.** Proof: job 11942234 on c0861eb3c9, log `/burg-archive/glab/users/pg2328/_icon2_build/upatmo_rad_srbc_euv_no/logs/oracle-11942234.out`, last line `ORACLE_JOB_DONE`; the
decisive lines are quoted under Controls. Commits after it change RULES.md only.

Next, stage B (hard form, bitwise):
1. Vote first: module name and place (proposal: one file next to `radiation/icon_radheat.py`), function names, whether the port takes a mask
   for sunlit columns and levels, an exception or a code for invalid options, how to state "not finite where ICON is not finite" for
   `srbc_zero_column`, and the name of the constant for ICON's `argas`.
2. Inputs of the port: arrays as in ICON, `port_dist_sun` for `euv_heating`, `port_seconds` for `euv_flux`, options as Python values. The sunlit
   list and the level range are the masks of `fixtures.expected_mask`. In `srbc_edges` and `euv_edges` the first calls name every column.
3. Tables: take them mechanically from the literals (rule T1; `cmd_facts` in `run_oracle.py` shows how) and compare with `tables.npz`.
4. The comparison needs glibc hooks for `exp`, `log10` and `sin` and the fixed XLA flags; watch the denormal range in `euv_edges`.
5. Mutants the voters asked for: swapped gas columns, wrong power of the distance, bands summed in another order, list length ignored, an end
   column of a restricted range dropped, the mu0 floor applied only with a list.
6. Load helper scripts in tests under a unique module name (brief section 10, "Test helpers must not share module names").
7. `param_collector.SPEC_MODULES`: insert only after `legoesm.atmosphere.physics.radiation.ozone_cariolle`.

OPEN FOR COORDINATOR:
- F1: ICON feeds the Schumann-Runge routine the O2 column of one layer, but its extreme-UV and non-LTE routines the column from the top. Which one a legoESM
  caller passes is a wiring decision; on the synthetic columns the layer column gives more heating, in the median 2.3 times (0.01 to 1 Pa) and 2.5 times (cells
  above 1 Pa), single cells 2.0 to 3.1 times. Possibly worth a question to the ICON developers.
- A caller of the extreme-UV routine needs the Sun-Earth distance and the date. The repository's orbit code gives `(a/r)^2`; ICON's VSOP87 is not in it.
- ICON's gas constant 8.314472 has to be added to `legoesm/constants.py` in stage B (it is missing).

UNASKED: none.
