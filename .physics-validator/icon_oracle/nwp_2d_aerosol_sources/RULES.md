# ICON prognostic 2-D aerosol sources: dust, sea salt, anthropogenic, fire, SO4 nucleation, diffusion - ForTress rules (CLAUDE.md RULE 6)

Status: **stage A done** (compiled oracle and banked fixtures). No JAX code yet. Not wired to any model.

"Bitwise" said of the oracle builds means equal bytes, NaN included, without any condition.

Oracle: ICON release-2026.10-public `7de853356c`. Three files hold the scheme:
`src/atm_phy_schemes/mo_aerosol_sources.f90`, `mo_aerosol_sources_types.f90` and the four routines
`prog_aerosol_2D_anthro`, `_dust`, `_seas`, `aerosol_2D_diffusion` of `mo_aerosol_util.f90`. All three are compiled whole and
unmodified with gfortran 10.2.0 `-O0 -ffp-contract=off`; their sha256 are in `banked/manifest.txt`.

What the routines do in ICON: the optical depths at 550 nm of five aerosol species (sea salt, organics, black carbon,
sulphate, dust) are 2-D prognostic fields. Every fast-physics step each species relaxes towards a climatology or towards zero, gains a
source, loses a fraction to rain and snow, and is kept above 2.5 % of its climatology. Sources: dust from wind stress, soil
moisture, snow and plant cover per land tile (Kok et al. 2014; Shao and Lu 2000; Fecan et al. 1998; Raupach 1993), sea salt from wind and sea
temperature (Grythe et al. 2014; Jaegle et al. 2011), scaled emission fields for anthropogenic and wildfire aerosol, and a pull towards
a target for nucleated sulphate (Kerminen and Wexler 1994). The dynamics then add one diffusion step. ICON's default is
off (`i2daero_dust`, `_seas`, `_anthro`, `_fire` = 0, `mo_nwp_phy_nml.f90:319-322`) and no shipped run script sets them (grep of `run/`, scouting report).

## Scope (vote X5 of the coordinator, votes Q3, Q4, Q11; 27 rows in `docs/icon_port/schemes/nwp_2d_aerosol_sources.json`)

| routine | file:line | decision |
|---|---|---|
| `aerosol_dust_aod_source` and its 7 functions | mo_aerosol_sources.f90:85, 156, 186, 210, 241, 292, 315, 341 | port |
| `aerosol_ssa_aod_source` and its 2 functions | :359, 391, 415 | port |
| `get_time_weights` | :524 | port, as a host-side function of a date; the mtime library itself is not ported (Q3) |
| `calc_regression`, `calc_anthro_aod` | :565, 619 | port |
| `calc_so4_nucleation`, `calc_ccrit` | :636, 689 | port |
| `init_aerosol_dust_aod_source` | mo_aerosol_sources_types.f90:72 | port the values: bare-soil fraction by land-use class, clay fraction by soil type (Q4) |
| `prog_aerosol_2D_anthro`, `_dust`, `_seas`, `aerosol_2D_diffusion` | mo_aerosol_util.f90:387, 549, 638, 739 | port |
| `inquire_fire2d_data`, `aerosol2d_read_data`, `generate_filename_aerosol_data` | mo_aerosol_sources.f90:441, 494, 587 | not applicable: file names and NetCDF readers |
| `finalize_aerosol_dust_aod_source`, `init_` and `finalize_aerosol_fire_source_info` | mo_aerosol_sources_types.f90:147, 164, 197 | not applicable: allocation and file bookkeeping |

The four routines of mo_aerosol_util.f90 are marked "later unit" in `docs/icon_port/schemes/nwp_tegen_aerosol_optics.json`; this scheme's file carries them now,
the old file is unchanged. Land, snow, plant cover, tiles, land-use class and soil type are plain input arrays (user decision: no land code).

Helpers from files outside the scheme, compiled as verbatim spans and not rows of the JSON (Q11): `calc_ustar` and `rel_hum`
(`mo_util_phys.f90:116, 280`; already ported: `legoesm.atmosphere.physics.icon_nwp_util_phys.calc_ustar` and `.rel_hum`) and `nabla2_scalar`
(`mo_math_laplace.f90:362`, which calls iconmath's `nabla2_scalar_lib`).

RULE 4 search (edit tree, 2026-12-24): `grep -rnI -i -E "aerosol_sources|kok2014|kok et al|fecan|raupach|grythe|jaegl|saltation|so4_nucleation|calc_ccrit|2d.?aerosol|aerosol.?2d"
packages src/legoesm --include=*.py` has one hit, a comment on a climatology in `driver/config.py`. No emission code exists in the repo;
`microphysics/prognostic_aerosol.py` is another scheme (a number tracer with a prescribed surface flux). For the helpers,
`grep -rnIl -i -E "geofac_n2s|nabla2_scalar|def .*laplac" packages src/legoesm --include=*.py` finds `core/operators_icon.nabla2_cell`, the same
4-point sum on the repo's ICON grid: stage B reuses it and measures the difference. ICON's land-use and soil indices have no repo counterpart.

## Harness

| file | role |
|---|---|
| `extract.py` | byte-for-byte spans of the three helpers, source files pinned by sha256; span digests in `banked/extract_manifest.txt` |
| `stubs.f90` | storage-only stand-ins for the framework: `t_patch`, `t_int_state`, `nproma`, tiles and soil layers, `rcucov`, averaging levels, message level; the file reader aborts if called (it never is) |
| `oracle_wrapper.f90` | BIND(C) entries with the arguments of ICON's callers; no arithmetic |
| `fixtures.py` | the 32 cases (numpy only) and a numpy mirror that counts the two sides of each MIN/MAX/MERGE |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `aborts`, `uncovered` |
| `scripts/cluster/icon_physics/build_run_2d_aerosol_oracle.sbatch` | builds and runs everything; ends with `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `<case>.npz` (`in_*`, `out_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |

Real code besides the three files: ICON `mo_kind`, `mo_granules_kind/phys`, `mo_physical_constants`, `mo_impl_constants(_grf)`,
`mo_lookup_tables_constants`, `mo_thdyn_functions`, `mo_loopindices`; iconmath (`a66ba16b`) `mo_math_constants`, `mo_lib_loopindices`, `mo_lib_divrot`,
`mo_lib_gradients`, `mo_lib_interpolation_scalar`, `mo_lib_laplace`; fortran-support (`f15d8eb5`); libmtime (`9e4c2bf2`), each at the commit ICON pins.
`externals/mtime` is empty in the ICON checkout; the library is a clone in `/burg-archive/glab/users/pg2328/_icon2_build/nwp_2d_aerosol_sources/ext/mtime`.

Builds: `oracle` (writes the fixtures), `r8` (+ `-fdefault-real-8`), `cov` (+ `--coverage`), `chk` (+ `-fcheck=all -finit-real=snan`).
All four agree bitwise on all 540 arrays (job 11942259). mtime is built once with the plain flags and linked into all four.

- **H1 private functions (Q2).** Ten functions of mo_aerosol_sources are PRIVATE. `objcopy --globalize-symbol` makes their symbols
  callable in the very object ICON's routines use, so the intermediate values of the dust, sea-salt and nucleation sources are banked
  without a second copy of the code.
- **H2 block layouts (Q7).** Each driver case runs with one block; with one block and two slots of padding before and after; and with two
  blocks plus padding. The dust and sea-salt drivers also run with ICON's index lists in descending order. Every call, driver or point routine and in every layout, is
  made once with its outputs and the padding filled with NaN and once filled with the finite number -7e77, so that an unwritten slot shows even
  where NaN is the right answer. Padding must come back with the same bytes; the columns must agree bitwise. Arrays ICON reads at one level only (lowest model level, upper soil layer, the open-water tile) hold NaN elsewhere.
- **H3 memory of the diffusion coefficients (Q6).** `aerosol_2D_diffusion` initialises its coefficients in their declaration
  (mo_aerosol_util.f90:754-758), so Fortran keeps them between calls: after a call with a species on, a later call with it off still
  diffuses it. Each diffusion case therefore runs in its own process. `diffusion_memory` calls ICON with all species on and then with all off:
  the second result equals `diffusion_111` bitwise. The switches are constants of an ICON run, so ICON never sees this. The port will be stateless: KNOWN DIFFERENCE.
- **H4 season weight (Q3).** `get_time_weights` reads the day count of an mtime `timedelta`, which holds months and days. mtime makes the months with one month length
  and turns them back into days with another (`mtime_timedelta.c:642-880` and `390-560`), so more than one month away from mid-season the count can be one day off: 1 March gives
  -46 days instead of -45, 1 June -43 instead of -44 (Gregorian). The bank holds what ICON computes for every day of 2023 and 2024, of a 365-day and of a 360-day
  year, and for 88 instants in each of five calendar years (those four and 1900), 1896 dates in all; the mirror repeats mtime's month arithmetic and agrees exactly on all of them.

## Fixture design (synthetic, no data file)

One row per column, point or mesh cell; level 0 = model top. Species order of `aerosol`: sea salt, organics, black carbon, sulphate, dust.
`soiltyp` (0-9), `lc_class` (1-23), `kstart`, `kend`, `idx` are ICON's own numbers. Land tiles and open water are boolean masks (Q5);
tiles are added in the order 1, 2, 3. 708 kB in all.

| case | size | purpose |
|---|---|---|
| `tables` | 23, 10 | the two dust tables for both land-use index sets of ICON (GLC2000, GlobCover); ICON's constants (`const_*`) |
| `dust_random` | 512 points | dust source with every intermediate value: soil water, snow factor, moisture and roughness corrections, friction velocity, threshold, flux |
| `dust_edges` | 56 | each soil type; eight land-use classes; soil water zero, at, 1e-9 above the threshold, saturated, frozen; snow 1, 4.9999, 5, 100 cm; wind 1e-9 either side of the threshold; transfer coefficient at and either side of its floor; plant cover 0, 0.9 and outside ICON's range (below); one NaN per input |
| `ssa_random`, `ssa_edges` | 256, 27 | sea salt; 271.35 to 313.15 K, wind 0 to 60 m/s, NaN |
| `so4_random`, `so4_onelevel`, `so4_edges` | 128 x 20, 32 x 8, 24 x 5 | nucleation; averaging over 5, 1 and 3 levels; optical depth at 0, 0.5, 0.5 +- 1e-9, 1, above 1, negative; 243 K saturated air; night; NaN |
| `scalars`, `rel_hum` | 64, 64 | seasonal parabola, emission scaling, relative humidity |
| `time_weights` | 1896 dates | H4 |
| `anthro_fire0`, `_fire1`, `_fire2`, `_fire2dec` | 96 x 20 | anthropogenic driver without fire, with daily fire fields, with the seasonal fire climatology on 1 March and 20 December (season index wraps) |
| `anthro_off` | 16 x 20 | `i2daero_anthro` = 0: nothing changes |
| `anthro_edges`, `anthro_nan_probe` | 12, 26 | labelled columns; one NaN per input |
| `dust2d_random`, `_edges`, `_nan_probe` | 96, 8, 9 x 3 tiles | dust driver; empty tile, no land, zero and negative aerosol, all washed out |
| `seas_random`, `_edges`, `_nan_probe` | 96, 8, 8 | sea-salt driver; land, coast, calm, all washed out |
| `diffusion_111`, `_100`, `_010`, `_001`, `_000` | 96 cells | switches dust, sea salt, anthropogenic in that order; doubly periodic mesh of 8 x 6 x 2 triangles, coefficients `sqrt(3)/area` +- 20 %, every twelfth cell 30 times larger so that the clip at zero acts |
| `diffusion_nan_probe`, `diffusion_nan_probe_010` | 96 | NaN in two species, one coefficient and one cell area, with all switches on and with sea salt only: ICON multiplies by a zero coefficient what is switched off, so the NaN reaches it too |
| `diffusion_memory` | 96 | H3 |

Every run constant has at least two values among the cases (time step 360, 150, 900 s; `rcucov` 0.05, 0.2, 0.17; averaging levels; soil layer 0.01, 0.02, 0.05 m; index set).

Plant cover: ICON's cover is at most 0.9 (`mo_ext_data_init.f90`, land-use tables), and the source says "requires a check for plcov being smaller than 1 (<0.995)". Above
`1 - exp(-2/0.35)` = 0.99670 (between the fixture values 0.9967 and 0.9968) `1 - 0.5*lambda` is negative and the square root is NaN. The flux is then NaN: `MAX(0, NaN)` returns the NaN at that site (S2). The columns 0.995, 0.9966, 0.9967, 0.9968, 1, 1.01
record this for the hard form only (Q9).

Arm census (gcov cannot see MIN, MAX, MERGE): the mirror counts the values below, at and above each limit; the job fails if one side has none, and
checks first that the gate can fail (before the diffusion cases ran, their sites are reported missing). The counts use the mirror's own arithmetic: a value
within round-off of a limit may stand in the neighbouring column. It agrees with the compiled result, NaN slots
included, to 1e-12 of the largest value of each output (largest seen 1.1e-15). It is a check of the fixtures, not an oracle.

| site | below | at | above |
|---|---|---|---|
| soil water against Fecan's threshold | 282 | 1 | 451 |
| snow factor against 0 | 70 | 1 | 665 |
| transfer coefficient against 5e-4 | 49 | 1 | 686 |
| dust flux against 0 (emitting soil and cover) | 335 | 5 | 227 |
| critical concentration against the minimum of the levels above | 475 | 2 | 1430 |
| `4a(a-1)+1` against 1; against 0 | 565; 0 | 3; 3 | 34; 599 |
| critical-concentration factor against 1; against 0 | 347; 0 | 1; 0 | 253; 601 |
| nucleation target against the present optical depth | 500 | 1 | 99 |
| emission against its cap: OC; SO2; NH3; NOx | 313; 333; 325; 329 | 1; 1; 1; 1 | 107; 87; 95; 91 |
| fire climatology against 0: BC; OC; SO2 | 26; 23; 14 | 10; 10; 10 | 193; 196; 205 |
| floor, organics; BC; SO4; dust; sea salt | 30; 29; 28; 9; 10 | 0 | 385; 385; 387; 97; 96 |
| land mask, anthropogenic; sea salt | 174; 67 | - | 248; 45 |
| dust tile present; open water present | 170; 28 | - | 169; 84 |
| diffusion against 0: sea salt; organics; BC; SO4; dust | 18; 15; 12; 12; 15 | 3; 4; 4; 4; 4 | 735; 745; 748; 748; 737 |

Two lower sides cannot be reached by ICON's formulas: `4a(a-1)+1 = (2a-1)^2` and `2r/(r+c)` with r, c > 0 are not negative (Q8).

## Translation rules (pattern, guard, emission)

Read off the Fortran and the -O0 objects of job 11942259; to be applied and verified in stage B. "Static" = does not depend on traced model state.

| id | ICON pattern | guard | JAX emission |
|---|---|---|---|
| S1 | `x**2` is inlined as `x*x`; `sst**3`, `u10m**3`, `cosmu0**4` call libgcc `__powidf2`; `**3.5`, `**0.68`, `(ustar/ustart)**(C_a*frac)` call glibc `pow` | -O0 | `x*(x*x)`, `(x*x)*(x*x)`: the products `__powidf2` forms; `pow`, `exp`, `log` through the glibc hooks for the bitwise comparison |
| S2 | `MAX(a, b)`, `MIN(a, b)` | the operand order in the object differs per call site and decides the result for a NaN | table below |
| S3 | `PARAMETER constval = A_N*(rho_s*grav*D_0 + gamma/D_0)` | compile-time | the same expression in float64, rounded after each operation: the 8 bytes in the object equal Python's (0.07317358175625) |
| S4 | products and quotients evaluated left to right, e.g. `C_d*f_bare*f_clay*rho_a*(ustar**2 - ustart**2)/ustarst*(..)**(..)`, `dtime*washout_scale*(..)*aerosol` | - | same grouping, no refactoring |
| S5 | `MERGE(1, 0, llsm)*aercl` in the relaxation | the product is taken for sea points too, so a NaN climatology reaches them | multiply by 0 or 1, no `where` around the product |
| S6 | tables `f_bare(lc_class)`, `f_clay(soiltyp)`; soil types start at 0, classes at 1 | static | index with `soiltyp` and `lc_class - 1`; the tables are functions of ICON's five class indices |
| S7 | index lists of land tiles and open-water points | each column at most once per list | boolean masks; tiles added in the order 1..n (checked with descending lists) |
| S8 | `ccrit_min` over `kstart..kend`, starting from the first level | static levels, `kstart <= kend` | ordered running minimum with the order of S2 |
| S9 | the drivers update `aerosol` in sequence: relaxation, sources, nucleation, washout, floor | - | same sequence; the sulphate sources are three separate additions |
| S10 | sea points relax twice: towards 0 with the land-mask time scale, then towards the climatology with 5 days | `llsm` and open water may both hold (coast) | same two steps |
| S11 | `get_time_weights`: integer month arithmetic, whole days truncated towards zero, mtime's month lengths (H4) | host side, a date is never traced | integer arithmetic on the host |
| S12 | the literal 273.15 (:371) | equals ICON's `tmelt` | `constants.T_freeze` |
| S13 | Laplacian `c*g1 + n1*g2 + n2*g3 + n3*g4`, then `aerosol + (coeff*area)*laplacian`, then clip at 0 for all five species even if switched off | switches static | `operators_icon.nabla2_cell` if bitwise, else the measured difference goes to a vote |

S2, from `banked/minmax_sites.txt` (`maxsd src,dst` = `dst > src ? dst : src`): the result is `x > y ? x : y` (MIN: `x < y ? x : y`), i.e. `y` when either is NaN.
This is the repo's `icon_switches.fmax_gf10(x, y)` / `fmin_gf10(x, y)`.

| site | Fortran | x | y | a NaN in the state gives |
|---|---|---|---|---|
| soil moisture (:174) | `MAX(0, wgrav - wgravt)` | `wgrav - wgravt` | 0 | 0 |
| dust flux (:276) | `MAX(0, dust_flux)` | 0 | `dust_flux` | NaN |
| snow factor (:350) | `MAX(0, h_snow_fac)` | 0 | `h_snow_fac` | NaN |
| friction velocity (mo_util_phys:125) | `MAX(tcm, 5e-4)` | `tcm` | 5e-4 | 5e-4 |
| level minimum (:666) | `MIN(ccrit_min, ccrit)` | `ccrit` | `ccrit_min` | the minimum so far |
| `aod_fac` (:672) | `MIN(1, MAX(0, p))` | 0, then 1 | `p`, then the maximum | NaN (not observable: `p` is NaN only if `aod_so4` is, and then the last MAX returns it) |
| `ccrit_fac` (:675) | `MIN(1, MAX(0, q))` | `q`, then 1 | 0, then the maximum | 0 |
| nucleation (:679) | `MAX(aod_so4, target)` | `target` | `aod_so4` | the present optical depth |
| emission caps (mo_aerosol_util:489-492) | `MIN(emi, cap)` | `emi` | cap | the cap |
| fire climatology (:507, 509, 511) | `MAX(0, dtime*flux)` | 0 | `dtime*flux` | NaN |
| floors (:534-536, 629, 707) | `MAX(aerosol, minfrac*clim)` | `minfrac*clim` | `aerosol` | NaN stays; a NaN climatology leaves the aerosol |
| diffusion (:792-800) | `MAX(0, new)` | 0 | `new` | NaN |

## UNCOVERED (never quoted as passing)

Every executable line of the 21 routines to port runs, except two (`banked/coverage.txt`, `banked/uncovered.txt`; 94 entries in 25 routines, helpers included):
- mo_aerosol_sources_types.f90:107 and 113, `finish` calls behind allocation checks that `is_initialized` makes unreachable. The reachable `finish` (:101, a second
  initialisation) is run in a subprocess and dies with ICON's message.
- The remaining never-taken branch outcomes are compiler-generated: array descriptors at the routine heads and allocation failures.
- Not run at all because not applicable: the readers, the file-name routine, the fire-file bookkeeping.
- iconmath's hexagonal arm of `nabla2_scalar_lib` (`cell_type` = 6); ICON's atmosphere uses triangles.
- `rel_hum` with ICON's second set of saturation coefficients (`itype_satpres_coeffs` = 2): banked by the nwp_util_phys scheme, not here.
- Dates outside 1900, 2023 and 2024, and dates mtime refuses. More than one domain. OpenACC code.

## Remarks on ICON's code (no action; the hard form reproduces them)

1. H3: the diffusion coefficients survive between calls.
2. H4: the season weight is one day (1/90) off on part of the days further than one month from mid-season.
3. `aod_fac = (2a-1)^2` falls from 1 at a = 0 to 0 at a = 0.5 and rises again, capped at 1 from a = 1; the comment calls 0.5 the minimum. Above 0.5 the pull towards the target 1.5
   therefore returns: with a high sun and cold, humid air a column at 1.2 is raised.
4. Plant cover above 0.99670 gives NaN dust. ICON's own tables stay at or below 0.9.

## Votes, stage A (Claude / GLM / codex; GLM answer and codex job 11941963 of 2026-12-24)

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | (A) the three aerosol files whole, real mtime, fortran-support, iconmath, storage-only stubs, spans for three helpers; (B) spans of everything | A | A | A | A |
| Q2 | the ten private functions: (A) globalised symbols of the same object; (B) second compiled copy; (C) public entry points only | A | A | A | A |
| Q3 | `get_time_weights`: (A) in scope, banked with the real mtime; (B) its four numbers become inputs | A | A | A | A |
| Q4 | dust tables: (A) port the values for both land-use index sets, other routines of the types file not applicable; (B) inputs | A | A | A | A |
| Q5 | index lists: (A) boolean masks in the bank; (B) raw lists | A | A | A | A |
| Q6 | saved diffusion coefficients: (A) one process per case, memory banked, stateless port as a known difference; (B) memory not banked | A | A | A | A |
| Q7 | three block layouts with NaN padding, bitwise equal | A | A | A | A |
| Q8 | three control builds; mirror within 1e-12 of the largest value; both sides of each comparison reached except two that cannot be | A | A | A | A |
| Q9 | labelled inputs outside ICON's range and NaN probes, for the hard form only | A | A | A | A |
| Q10 | fixture sizes | A | A | A | A |
| Q11 | 27 rows in the JSON; the three helpers in RULES.md only | A | A | A | A |
| Q12 | file names | A | A | A | A |

The voters' extra advice: record libm, CPU and flags (GLM; in `manifest.txt`); bank the raw Laplacian and the intermediate values (codex; `out_nabla2`, `dust_*`); overlapping and empty tiles,
restricted level ranges, active clipping (codex; in the cases). GLM asked for hexadecimal copies of the outputs: not needed, `.npz` stores the raw 8 bytes and the comparison is on bytes.
GLM also expected `MAX(0, NaN) = 0` for the dust flux; the object and the fixture say NaN (S2).

UNASKED: none.

## Review of the harness, stage A

Round 1 on `093aa7c225` (codex job 11942145, GLM in two halves): both FIX. No error in the bank was found.

| finding | by | settled |
|---|---|---|
| RULES.md put the NaN limit of the plant cover at 0.9967; it is 0.99670, and the column 0.9967 is finite | codex, GLM | text corrected |
| an unwritten output slot passes where the mirror expects NaN | codex | every call runs twice, filled with NaN and with -7e77 |
| the operand order of `MAX(0, q)` in the critical-concentration factor shows in no column, because the final MAX hides it | codex, GLM | column with `aod_so4` = -0.01 and a NaN temperature |
| a port that skips the diffusion of a switched-off species passes, though ICON multiplies a NaN by zero | codex | case `diffusion_nan_probe_010` |
| the same for the climatology times the land mask: tested by the seed's luck only | GLM | the three columns are sea points on purpose |
| newly uncovered lines would not stop the job; a crash of the comparison counts as a found error | codex | the list must equal the banked one; the planted error must be named |
| the mirror groups products differently from ICON | codex | no change: it checks the fixtures to 1e-12, it is not the oracle; the census note says so |
| comment on the season weight of 1 March | codex, GLM | corrected |
| `t_patch` partly undefined; diffusion memory shaped by the first layout; only one table set told apart; "wgrav = wgravt" not exactly equal | GLM | refuted: every component has a default; the saved coefficients are scalars; the mirror checks each set with its own indices; the census counts one equal value |

Round 2 on `441cb0edb8` (codex job 11942230; GLM): GLM SHIP, codex FIX with one finding, which GLM also noted: the finite filling was used in the padded layout only, so an unwritten
slot of the two-block layout could pass where NaN is right. Every layout now runs with both fillings (job 11942259; the bank is unchanged).

Votes asked in round 2 (Claude / GLM / codex): V1 the second filling is the number -7e77: A / A / A. V2 the added columns and the added diffusion case: A / A / A. V3 the mirror's grouping stays as it is and is
documented (B: rewrite it operation by operation): A / A / A.

Votes asked after the fixtures were written, because the choices had not been put to the voters before (codex job 11942322; Claude / GLM / codex): V4 the second values of the run constants (time step 150 and 900 s,
`rcucov` 0.2 and 0.17, averaging levels 13-17, soil layer 0.02 and 0.05 m, the GLC2000 class set): A / A / A. V5 the job fails when the list of unreached code differs from the banked one, in either direction: A / A / A.

Round 3, the difference since round 2, on `353a8117cf` (codex job 11942291; GLM): SHIP / SHIP, no new finding. After it only this file changed, and origin/main was merged (below).

## HANDOFF

Branch `feat/icon2-nwp_2d_aerosol_sources` (from origin/main `73fadbb1b3`; origin/main `20e33182ee` merged once, as the coordinator allowed, to bring in the nwp_util_phys port), edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_2d_aerosol_sources_edit`,
job tree `..._job`. Prompts, answers, logs, job ids: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_2d_aerosol_sources/`
(`oracle.sh` checks the job tree out at the pushed head and submits the oracle job; `try.sh` runs the harness scripts against an existing library).

Stage A done:
- the final harness ran in job 11942259 (`oracle_11942259.log`): "RESULT fixtures 32 cases written", "RESULT arm census: both sides of all 29 sites reached",
  three times "BITWISE (540 arrays)" (r8, cov, chk), the bank reproduced from its own inputs ("banked vs replay_banked: BITWISE (540 arrays)"),
  "RESULT uncovered list equals the banked one", one bit changed on purpose reported ("DIFF dust2d_random.npz/out_aerosol", "1 arrays differ"), "ORACLE_JOB_DONE".
  The `.npz` files were first written by job 11942226 and have the same sha256 in job 11942259. Job 11942313 repeated the run after the merge of origin/main, on `05a35fb330`, with the same result; later commits change this file only.
- harness review by codex and GLM: three rounds, above; both SHIP.

Next, stage B (hard port):
1. Reuse `calc_ustar` and `rel_hum` of `legoesm.atmosphere.physics.icon_nwp_util_phys` (in this branch since the merge); do not write a second one. `rel_hum` returns percent, the driver divides by 100.
2. Measure `core/operators_icon.nabla2_cell` (it sums with `jnp.sum` over the four coefficients) against `out_nabla2` of the `diffusion_*` cases; its argument is a grid object with `geofac_n2s` and `c2e2co`
   (self first), the bank stores `in_neighbor` (0-based, 3) and `in_geofac_n2s` (4, centre first).
3. Follow the operand orders of S2 and the groupings of S4. The point cases (`dust_*`, `ssa_*`, `so4_*`, `scalars`) come before the drivers.
4. Shared-file rule: a new entry of `param_collector.SPEC_MODULES` goes directly after `legoesm.atmosphere.physics.microphysics.prognostic_aerosol`.
5. Tests load the scheme's scripts under names of their own (brief, "Test helpers must not share module names"): `fixtures.py`, `run_oracle.py` and a later `compare_port.py` exist for other schemes too.

Open votes: none. OPEN FOR COORDINATOR:
- The four "later unit" rows of `docs/icon_port/schemes/nwp_tegen_aerosol_optics.json` are carried by this scheme now; the old file is unchanged.
