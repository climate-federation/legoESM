# ICON prognostic 2-D aerosol sources: dust, sea salt, anthropogenic, fire, SO4 nucleation, diffusion - ForTress rules (CLAUDE.md RULE 6)

Status: **stage D, reviewed, audited and repaired** (compiled oracle, banked fixtures, JAX port whose hard form is bitwise, smooth differentiable default with recorded gaps). Not wired to any model.

"Bitwise" said of the oracle builds means equal bytes, NaN included, without any condition; said of the port it has the conditions named under "The port".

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
4-point sum on the repo's ICON grid: the port reuses it (rule S13). ICON's land-use and soil indices have no repo counterpart.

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
  the second result equals `diffusion_111` bitwise. The switches are constants of an ICON run, so ICON never sees this. The port is stateless: KNOWN DIFFERENCE.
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

Read off the Fortran and the -O0 objects of job 11942259, applied and verified in stage B (audit record below). "Static" = does not depend on traced model state.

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
| S13 | Laplacian `c*g1 + n1*g2 + n2*g3 + n3*g4`, then `aerosol + (coeff*area)*laplacian`, then clip at 0 for all five species even if switched off | switches static | `operators_icon.nabla2_cell` (bitwise on the bank), then the same grouping |
| S14 | values outside an index list are never read | masks static | the inputs of tiles outside `tile_mask` (soil water, soil ice, snow, plant cover, transfer coefficient, tile fraction), and the sea temperature and water fraction without open water, are set to 0 before the arithmetic (votes C12, F1): no result changes by a bit, and garbage there cannot make a derivative NaN |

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

## The port, hard form (stage B)

`packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_aerosol_2d.py`: one function per ICON routine, under ICON's name in lower case; rows are columns, level 0 = model
top. Not wired to any model. RULE 4: `calc_ustar` and `rel_hum` come from `icon_nwp_util_phys` (its hard limit), the Laplacian from `core/operators_icon.nabla2_cell`, MAX and MIN from
`icon_switches.fmax_gf10 / fmin_gf10`, the constants from `legoesm.constants` (`g_icon`, `T_freeze`; none added). No emission code exists in the repo (search of stage A, above).

"Bitwise" for the port means: identical bytes of every output array, signed zeros included, in float64, with glibc's `exp`, `log`, `pow` in place of XLA's and with
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`; a NaN counts as equal where ICON has a NaN (vote P11; 14 NaNs of the bank differ in sign or payload). Under this
condition all 89 arrays of the 32 files are bitwise equal, eager and under jit (the tables and the season weights are computed on the host in both).

As shipped (XLA's own functions and default flags), called eagerly, 79 of the 89 arrays are bitwise and the largest relative difference is 4.4e-16 (job 11944695; the hard limit). Under `jax.jit` 31 are; the rest
is round-off: at most 1.8e-8 of the dust flux, in the column whose wind is 1e-9 above the threshold, where `ustar**2 - ustart**2` cancels; 2.8e-12 of the snow factor at 4.9999 cm of snow, for the same reason; 2.6e-13 of the roughness correction, and so of the threshold, at a plant cover of 0.9967;
8.4e-14 of the optical depth after a driver or the diffusion (job 11944696). There, three optical depths that are NaN in ICON are numbers: a NaN climatology at a
sea point does not reach the aerosol (S5), as if land mask times climatology were compiled as a selection (not checked in XLA's output).

`port/compare_port.py` runs the comparison (`--jit`), the controls (`--mutants`), the operand-order sweep (`--sites`) and the measurement as shipped (`--shipped`);
`tests/atmosphere/test_icon_aerosol_2d_oracle.py` runs the comparison, the controls and the sweep, which also fails when the module gets a MAX, MIN or clip that is not one of the 14 sites. All of this is the hard limit, both widths 0.

### Audit record of the rules

Source spans: S = mo_aerosol_sources.f90, T = mo_aerosol_sources_types.f90, U = mo_aerosol_util.f90. "Control" = a one-change mutant of the port that must change exactly the files listed in `compare_port.py`.

| rule | source span | evidence beyond the bitwise comparison | known failure conditions |
|---|---|---|---|
| S1 | S:174, 197-198, 270-274, 398-401, 432, 679, 695 | controls: moisture exponent, Kok's exponent, cubic coefficient of the sea temperature (1 ulp each) | XLA's own `exp`, `log`, `pow` differ from glibc's in the last bits (above) |
| S2 | sites in the table above | sweep of the 14 call sites, one swapped at a time: 11 change a file. Not observable, so taken from the disassembly alone: both of `aod_fac` (:672) and the outer MIN of `ccrit_fac` (:675) | another compiler may choose other orders; only a NaN or a signed zero shows it |
| S3 | S:224, 230 | `dust_*` files (`ustart`) | - |
| S4 | S:273-274, 378; U:484-492, 527-532, 605, 619, 625-627, 690-699, 704 | control: washout scale (1 ulp) | an XLA pass that regroups products (`algsimp`) |
| S5 | U:482-486 | `anthro_nan_probe`: NaN climatology at three sea points | with default XLA flags under jit the NaN does not pass (above) |
| S6 | T:119-134 | `tables`: both land-use sets; ICON's ten constants equal the repo's | a class outside 1..23 or a soil type outside 0..9: ICON reads outside its tables, the port takes an entry of the table (JAX clamps the index or counts from the end). Not checked (vote W4) |
| S7 | U:608-622, 694-700 | control: tiles in reverse order | - |
| S8 | S:656-669 | `so4_*`, `anthro_*`; the MIN is a site of the sweep | - |
| S9 | U:484-536 | controls: nucleation after washout and floor, floor before washout | The order of the three sulphate precursors (:490-492) does not show in the bank: adding them in reverse changed no file (job 11942413). It is read from the source (vote W6) |
| S10 | U:687-699 | control: sea salt emitted before the relaxation to the climatology; `seas_edges` has a coastal column in both masks | - |
| S11 | S:533-557 | controls: true day count before, and after, mid-season | years outside 1900, 2023, 2024 are not banked; January, April, July, October and the months before them have the same length in every year, so no leap day enters |
| S12 | S:371 | `ssa_*` | - |
| S13 | U:762-801 | `nabla2_cell` is bitwise equal to ICON's `nabla2_scalar` on every diffusion file (`out_nabla2`), so no second Laplacian is needed; control: coefficient of black carbon (1 ulp) | the repo operator sums with `jnp.sum`; another XLA version may group the four terms differently |
| S14 | U:608-622, 694-700 | `test_values_outside_the_mask_do_not_count` in `test_icon_aerosol_2d_smooth.py`: NaN, 1 and -9.99e33 outside the masks, hard and default, all bytes equal | the wind, density and soil type of a column without land are still used in the arithmetic, not in the result |

### Differences from the routines, on purpose

1. No memory in `aerosol_2d_diffusion` (H3). `diffusion_memory` is reproduced with all switches on; with the file's own switches (all off) the port differs from ICON, and the comparison requires both (vote P12).
2. The dust and sea-salt drivers return the aerosol unchanged when their switch is 0; in ICON their caller tests it (`mo_nh_interface_nwp.f90:1391, 1404`; vote P7).
3. Settings ICON does not check raise: switches outside 0/1 (fire 0/1/2), `kstart`/`kend` outside 1..nlev or reversed, impossible dates, missing or misshapen fire fields (votes P6, P8, P9, W3).
4. The drivers take what ICON picks out of larger arrays: lowest-level wind and density, upper soil layer, open-water fraction; the fire fields share one argument per species (votes W1, W2).
   The diffusion updates every row it is given; ICON leaves out lateral boundary rows and halo cells.

These hold at every width. The differences of the smooth default are in the next section.

## The smooth default (stage C)

`IconAerosol2DConfig` has two width fields, both 0.01; `ICON_AEROSOL_2D_HARD_LIMIT` sets both to 0 and gives the hard form above. Every MAX and MIN on traced values, except the two kept exact (below), is C1 in a band around its
switch point and ICON's outside it. The helpers are those of `legoesm.core.smooth`:
`positive_part_rel` for MAX(0, x): 0 for x <= 0, `x t (2 - t)` with `t = x / (width * size)` up to t = 1, then x; `max_rel`, `min_rel` for MAX(a, b), MIN(a, b): a parabola where |a - b| < width (|a| + |b|) / 2.
The module's table `_SWITCHES` names the twelve switches; three tests each in `tests/atmosphere/test_icon_aerosol_2d_smooth.py`.

Gaps, by `port/smooth_gaps.py` (job 11944704), stored in `tests/atmosphere/icon_aerosol_2d_smooth_gaps.json`. "Bank": each switch alone, largest change over the 19 banked cases without NaN inputs, in the unit named. "Band": columns
placed at 10, 30, 50, 70, 90 % of the way through the band, whole routine, largest change relative to ICON's value. The bank files left out have no switch (`tables`, `time_weights`, `ssa_*`, `scalars`, `rel_hum`), run nothing (`anthro_off`),
repeat `diffusion_111` (`diffusion_memory`) or are the NaN probes.

| switch (field: P = positive part, L = limiter) | ICON | size that sets the band | bank | band | what the smooth form keeps or breaks |
|---|---|---|---|---|---|
| `soil_moisture` P | `MAX(0, w - wt)**0.68` | w + wt | correction 1.073 lower by 0.030; optical depth 3.8e-4 of 0.67 higher | dust +9.0 % at 12 m/s, more at weaker winds (below) | correction never above ICON's; slope 0 instead of infinite at the threshold |
| `dust_threshold` P | `MAX(0, flux)`, flux ~ u*^2 - ut^2 | u*^2 + ut^2 | emission 0.017 of 0.039 ug/m^2/s lower | -81 % at 10 %, -1 % at 90 % | no emission below the threshold; at most 15 % of the emission at the upper end of the band (u* 1 % above) |
| `snow` P | `MAX(0, 1 - 20 h)` | 1 + 20 h | factor 0.0029 of 0.0062 lower | -81 % at 10 %, -1 % at 90 % | 0 from 5 cm on; band from 4.9 to 5 cm |
| `transfer_coefficient` L | `MAX(tcm, 5e-4)` in `calc_ustar` | both | u* 5.8e-4 of 0.461 m/s higher; emission 14 % higher just above the threshold wind | dust +0.77 % at 20 m/s | never below the floor |
| `critical_level` L | `MIN` over the levels | both | optical depth 4.5e-5 of 0.025 higher | +0.17 % (two levels) | minimum not above ICON's and not 1 % below it; several equal levels add up (below) |
| `present_sulphate` L | `MIN(1, (2a-1)^2)` | both | optical depth 6.1e-4 of 0.24 lower at a = 0 | -0.25 % | factor at most 1 |
| `supersaturation` L | `MIN(1, 2r/(r+c))` | both | optical depth 1.2e-3 of 0.50 lower at 243 K, saturated | -0.25 % | factor at most 1 |
| `nucleation` L | `MAX(target, a)` | both | no banked column in the band | +0.25 % | never lowers the optical depth |
| `emission_cap` L | `MIN(emission, cap)`, four gases | both | optical depth 1.4e-6 lower | -0.25 % of what the gas adds | never above the cap |
| `fire` P | `MAX(0, parabola)` | sum of the three seasons | optical depth 3.2e-7 lower | -81 % at 10 %, -1 % at 90 % | not negative; at most 0.15 % of the sum lower |
| `floor` L | `MAX(0.025 clim, a)`, five species | both | optical depth 1.2e-5 of 0.0066 higher | +0.25 % | never below the floor |
| `diffusion` P | `MAX(0, a + K A lap)` | sum of the two magnitudes | optical depth 1.3e-4 of 0.0011 lower | -81 % at 10 %, -1 % at 90 % | not negative; up to 0.15 % of the size is lost (ICON's clip adds aerosol) |

The positive part is lower than ICON's by `x (1 - t)^2`, at most 4/27 of the band; that is the 15 % and the 0.15 %.

- Dust threshold: the positive part acts on u*^2 - ut^2 inside the product, which is the same as acting on the flux because it is homogeneous (vote C3). Where it is 0 the factor (u*/ut)^e, infinitely steep at calm for e < 1, is
  not taken. ICON's `MAX(0, flux)` stays after it and has nothing left to do.
- **Soil moisture against the wind** (vote G5). The emission contains the factor u*^2 - ut^2, so a slightly lower threshold ut counts more, relative to ICON, the nearer the wind is to the threshold wind, where ICON's emission goes to 0;
  there the relative gap has no upper limit. Scan of the dust source of the planted column (loam, soil water in the band, no snow, plant cover 0.05, transfer coefficient 2e-3, density 1.2) at 49 positions of the soil-moisture band, only this switch smooth
  (job 11945623, `probe_R1.py` in the log directory; the audit's job 11945553 found the same relative numbers):

  | wind [m/s] | 12 | 10 | 9 | 8.5 | 8 | 7.9 | 7.6 |
  |---|---|---|---|---|---|---|---|
  | largest excess, relative to ICON's emission of the same column | 9.3 % | 12 % | 15 % | 20 % | 35 % | 91 % | no limit: 7 of the 49 columns emit where ICON emits nothing |
  | largest excess, relative to ICON's largest emission at 12 m/s | 8.1 % | 3.7 % | 2.1 % | 1.5 % | 1.0 % | 0.9 % | 0.7 % |

- A column just below the threshold in ICON can emit at the default, because the moisture correction is lower and the transfer coefficient higher inside their bands.
- **Kept exact** (vote C6): the two inner `MAX(0, .)` of the nucleation. Their arguments, `(2a-1)^2` and a ratio of positive numbers, are negative by round-off at most. Also exact, because they do not depend on the state: land, tile and
  open-water masks, tables, switches, season numbers, levels.
- **Smallest critical concentration** (votes C7, F2): the minimum is taken pair by pair, in ICON's order, so equally favourable levels add up. Whole nucleation target of an isothermal saturated column at 270 K against the hard form, all
  switches smooth: +0.14, +0.36, +0.59, +0.77 % with 2, 4, 10, 40 equal levels (job 11943364; -0.09 % with one level, from the other switches). The minimum cannot fall 1 % below ICON's, because the band ends there; a test holds 40 levels to it.
- **Corners that remain** (votes C8, C9, F4): the relative band is empty where the other operand, or every term, is exactly 0. That is the floor of a species whose climatology is exactly 0 in a column where rain removes exactly all of it; the
  diffusion of an optical depth of exactly 0 with a Laplacian of exactly 0; and the fire climatology of a column whose three seasons are all exactly 0. Where all terms are 0 the value is 0 with the derivative of ICON's
  MAX(0, x), which returns x (two tests). For the fires that is the parabola's: the weight of one neighbouring season is negative, though more fire in that season alone adds nothing. Soils without clay have an empty moisture band, so their
  correction keeps ICON's infinite slope at dryness; they emit nothing, so it does not reach the dust source.
- **Signed terms** (vote F5): a scale that is 0 because terms cancel does not switch the clip off (test); no emission is negative, so this is a safeguard only.
- **NaN** (vote C11): the C1 forms pass on what ICON's MAX or MIN hides. In the probe files: soil water, soil ice, transfer coefficient; the dust climatology; the zenith angle; the emissions of organics, SO2, NH3, NOx (the test lists
  them). A NaN temperature on any of the levels means no nucleation at the default, because the kept `MAX(q, 0)` returns 0; ICON skips such a level unless it is the first (vote E3).
- Relative humidity has no switch (its formula has no MAX, MIN or branch on the state; `icon_nwp_util_phys.rel_hum`).
- **Shape checked against formulas** (vote E1): for 23 of the 26 planted columns the result is proportional to the MAX or MIN, and the recorded gap equals the formula of the smooth form, written down in the test, to 2.1e-14.
- **Edges of the bands** (vote F9): the derivative does not jump at either end of the band, tested just inside and outside for all 26 planted columns.
- **Second width** (vote E2): width 0 in a switch's own field turns it hard, 0.02 moves the result more than 1.5 times as far as 0.01.
- The widths are not trainable; the other 22 float fields are ICON's numbers and excluded in `__param_spec__`, because no model runs the scheme and a trainable field would get no gradient (vote C15).

Controls of these tests: `break_smooth.py` (log directory) breaks the port in one place at a time in a throwaway tree: each of the twelve switches made hard, and 25 other breaks; the test named for it
fails in all 37 cases (job 11944702).

## UNCOVERED (never quoted as passing)

Every executable line of the 21 routines to port runs, except two (`banked/coverage.txt`, `banked/uncovered.txt`; 94 entries in 25 routines, helpers included):
- mo_aerosol_sources_types.f90:107 and 113, `finish` calls behind allocation checks that `is_initialized` makes unreachable. The reachable `finish` (:101, a second
  initialisation) is run in a subprocess and dies with ICON's message.
- The remaining never-taken branch outcomes are compiler-generated: array descriptors at the routine heads and allocation failures.
- Not run at all because not applicable: the readers, the file-name routine, the fire-file bookkeeping.
- iconmath's hexagonal arm of `nabla2_scalar_lib` (`cell_type` = 6); ICON's atmosphere uses triangles.
- The port on a GPU, and the accuracy of the port in float32 (only its dtypes and finite derivatives are tested). Real model states: every fixture is synthetic.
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

## Votes, stage B (Claude / GLM / codex; GLM requests voteB1_1 and reviewB1_1, codex jobs 11942372 and 11942456 of 2026-12-24)

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| P1 | module `physics/microphysics/icon_aerosol_2d.py` (B: under `radiation/`) | A | A | A | A |
| P2 | ICON's function and argument names, separate arguments (B: groups as NamedTuples) | A | A | A | A |
| P3 | `init_aerosol_dust_aod_source(landuse)` returns the two tables, no default data set, unknown name raises (B: a config field with a default) | A | A | A | A |
| P4 | the config holds the switches, the saturation set and the numbers ICON sets in the drivers or calls tuning; the published fits are module constants (B: all constants; C: all fields) | A | A | A | A |
| P5 | one field each for the washout scale and the floor fraction (B: one per driver) | A | A | A | A |
| P6 | switches outside 0/1 (fire 0/1/2) raise; fire without the anthropogenic switch does nothing, as in the routine (B: raises too) | A | A | A | A |
| P7 | the dust and sea-salt drivers test their own switch (B: do not look at it, as the routines) | A | A | A | A |
| P8 | ICON's `kstart`, `kend`, from 1 and inclusive, checked (B: 0-based, half-open) | A | A | A | A |
| P9 | `get_time_weights(date, calendar)` on the host, ICON's season numbers 1-4, impossible dates and calendars raise (B: 0-based) | A | A | A | A |
| P10 | reuse `nabla2_cell` if bitwise, else an ordered sum here (B: accept a tolerance) | A | A | A | A; it is bitwise |
| P11 | a NaN counts as equal where ICON has a NaN, whatever its sign and payload (B: the NaN's bytes too) | A | A | B: stage A defines bitwise as equal bytes | A |
| P12 | `diffusion_memory`: equal with all switches on, different with its own (B: leave it out) | A | A | A | A |
| P13 | the list of controls and the operand-order sweep (B: one mutant) | A | A, plus controls of the statement order | A | A, with those controls |
| P14 | the test file and its contents | A | A | A, plus a test of the disabled drivers | A, with that test |
| P15 | `rel_hum` and `calc_ustar` from `icon_nwp_util_phys` (B: own copies) | A | A | A | A |
| W1 | one fire argument per species, `[ncol]` or `[ncol, 4]` (B: six arguments) | A | A | A | A |
| W2 | the drivers take the values ICON picks out of larger arrays (B: the full arrays) | A | A | A | A |
| W3 | missing fire fields or season and a wrong aerosol shape raise (B: no check) | A | A | A, and check the shape of the fire fields | A, with that check |
| W4 | land-use class or soil type outside the tables: not checked, stated here (B: NaN; C: factor 0) | A | A | A | A |
| W5 | the two controls of the emission caps change the cap by 1e-9 of its value; 1 ulp of the organic cap changed no file (job 11942413) | A | A | A | A |
| W6 | the order of the sulphate precursors is recorded as read from the source (B: add a fixture that shows it) | A | A | B: a column with an exact tie would show it | A |
| W7 | keep the four controls beyond the voted list (statement order three times, day count after mid-season) | A | A | A | A |
| W8 | the bank files used by the float32, switch-off and no-recompilation tests | A | A | A | A |
| W9 | `itype_satpres` is a config field, ICON's default 1; only set 1 is banked here, set 2 by the nwp_util_phys scheme (B: drop it) | A | A | A | A |
| X1 | an impossible date: hour outside 0-23, minute or second outside 0-59, millisecond outside 0-999, a day the month does not have; no limit on the year (round 2) | A | A | A, and say that the fields are integers | A |

UNASKED: none.

## Votes, stage C (Claude / GLM / codex; GLM requests voteC1_1, voteC2_1, voteC3_1, codex jobs 11942907, 11943053, 11943155 of 2026-12-24)

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| C1 | two width fields, 0.01, at most 1, table `_SWITCHES` as in `icon_tegen_aerosol` (B: the five-field class of `icon_switches`) | A | A | A | A |
| C2 | soil moisture: power 0.68 of the C1 positive part (B: another bridge) | A | A | A | A |
| C3 | dust threshold: positive part of u*^2 - ut^2, no power where it is 0 (B: on the flux) | A | A | A | A |
| C4 | snow: band 1 % of 1 + 20 h | A | A | A | A |
| C5 | emission caps and fire climatology smoothed too, although prescribed: an inversion would adjust them (B: exact) | A | A | A | A |
| C6 | the two inner MAX(0, .) of the nucleation kept at every width (B: left out at the default) | A | A | A | A |
| C7 | smallest critical concentration: pairwise, in ICON's order (B: one soft minimum) | A | A | A | A |
| C8 | floor: band relative to both operands (B: to the size of the washout, which moves values by several per cent of the floor) | A | A | A | A |
| C9 | diffusion: band 1 % of the terms; all terms 0: ICON's derivative | A | A | A | A |
| C10 | `calc_ustar` gets this config's limiter width (B: hard) | A | A | A | A |
| C11 | NaN passes at the default where ICON hides it (B: hide it) | A | A | A | A |
| C12 | inputs outside the masks set to 0 at every width (B: the caller's duty) | A | A | A | A |
| C13 | gap table: each switch alone and all, bank and planted columns, hard port as reference, which must be within 1e-12 of ICON (B: new compiled fixtures) | A | A | A | A |
| C14 | gradient test: check_grads order 2, both modes, mid-band, step 1e-4, tolerances 1e-5, output scaled to slope 1 | A | A | B: scale the input to the band width too | A, and done as codex asked: the variable is the position in the band |
| C15 | every float field excluded from training, with a reason (B: bounds and tiers now) | A | A | A | A |
| C16 | `calc_hsnow_fac`, `calc_aerosol_dust_mflux_kok2014` get the config first | A | A | A | A |
| C17 | file names | A | A | A | A |
| D1 | recorded gaps: absolute on the bank (dust emission in ug/m^2/s), relative on the planted columns; rtol 1e-6, atol 1e-12, same non-zero columns | A | A | A | A |
| D2 | gradient test settings of C14 with the position in the band as variable; the slope differs from the hard form's by more than 10 % | A | A | A | A |
| D3 | derivative by every input of nine banked cases (86 pairs; the question said 83, a miscount: the test had 86 then too, 77 passed and 9 failed in job 11943011 on `9b6d38266a`; confirmed as G3): random relative changes (seed 5), step 1e-6, tolerances 1e-5 | A | A | A | A |
| D4 | left out of "all derivatives finite": NaN inputs, plant cover above 0.9967 | A | A | A | A |
| D5 | garbage NaN, 1, -9.99e33 outside the masks: bytes equal, derivative 0; winds below 1 m/s set to 1 m/s for the hard dust case | A | A | A | A |
| D6 | the NaN columns that ICON hides are listed by name | A | A | A | A |
| D7 | bounds compared exactly | A | A | A | A |
| D8 | base states and positions of the planted columns; refuse if another switch acts | A | A | A | A |
| D9 | JSON flags: `differentiable` false for `get_time_weights` and `init_aerosol_dust_aod_source` | A | A | A | A |
| E1 | recorded gaps against the formulas of the smooth forms, 1e-10 absolute (asked for by GLM in C2) | A | A | A | A |
| E2 | second width 0.02: more than 1.5 times as far from the hard form (asked for by codex in C2) | A | A | A | A |
| E3 | NaN temperature: no nucleation at the default, pinned by a test (B: let it through) | A | A | A | A |

The voters' extra remarks: codex, the power 0.68 of a masked 0 still forms 0 times infinity in the derivative: the port masks the base of the power, and a test fails without it. GLM, a hard switch may be left inside `rel_hum`: it has none. GLM, a negative exponent e
in (u*/ut)^e would be infinite at calm: refuted for the hard form (e is at least about 0.9, because the standardised threshold is at least 0.244 m/s for a moisture and roughness correction of at least 1), and at the default the power is not taken there.

UNASKED: none.

## Votes, stage D (Claude / GLM / codex; GLM requests reviewD1b_1, voteD2_1, reviewD3_1, codex jobs 11943382, 11943864, 11944088 of 2026-12-24)

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| F1 | tile fraction outside the tile mask and water fraction without open water set to 0, as the other inputs (B: state that they must be finite) | A | A | A | A |
| F2 | minimum over the levels stays pairwise; its sizes with 2 to 40 equal levels and the 1 % bound are written down; a test holds 40 levels to the bound (B: one soft minimum over all levels) | A | B: no dependence on the number of levels | A | A |
| F3 | settings no vote had named: banked cases of the bounds test; snow factor on 100001 heights from 0 to 10 cm, exact; sign test on `anthro_fire1` at zenith angle 0, `dust_random`, `ssa_random`; widths -0.01, 1.01, NaN, True refused; fixture seed 1000 + case number; 1800 s limit of the comparison (B: change) | A | A | B: keep them, and add snow of exactly 5 cm and the derivative without fire | A, with both additions |
| F4 | fire climatology that is 0 in all three seasons: ICON's derivative stays, recorded as a corner and tested (B: derivative 0; C: an absolute smallest scale) | A | A | A | A |
| F5 | terms that cancel to a scale of 0 no longer switch the clip off (B: sum of magnitudes; C: refuse negative input) | A | A | A | A |
| F6 | the gap script measures "all switches" through the config with its default fields (B: with the width table replaced by hand) | A | A | A | A |
| F7 | `--sites` fails unless the module has exactly the 14 recorded MAX / MIN calls, 11 of them observable, and a test runs it (B: prints only) | A | A | A | A |
| F8 | three additions to the tests: snow factor 0 at exactly 5 cm; NaN humidity on the last level; derivatives by wind and density with NaN, 1, -9.99e33 outside the masks (B: change) | A | A | A | A |
| F9 | the derivative 1e-10 of the band width inside and outside each edge differs by less than 1e-3 of the largest slope inside the band, 26 planted columns (B: other step or tolerance) | A | A | A | A |
| F10 | `--sites` compares the 14 call sites with a list (function, kind, observable) and finds other calls of a MAX, MIN or clip by their names in the module's text (B: other) | A, then B | A, and name more functions | B: in the syntax tree, a text search can miss or invent a call | B: the syntax tree; with GLM's names |
| F11 | the hard limit keeps ICON's formula, whose derivative by density is NaN at calm over a dry bare tile; the docstring says that it is not meant for derivatives (B: guard the power at width 0 too) | A | A | A | A |

Asked in the repair after the audit (below), because no earlier question had named them (GLM request voteR_1, codex job 11945636 of 2026-12-24):

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| G1 | column without fire: the derivative equals time step x scale factor x (0.375, 0.75, -0.125, 0) exactly; all factors are integers or eighths, so no processor rounds them (B: relative tolerance 1e-12, as before) | A | A | A | A |
| G2 | the same test: optical depth 0.1 before the step; seasons 1e-11 x (1, -1, 0, 0) kg/m^2/s, whose sum is 0, give the value without fire, exactly, in both forms (B: change) | A | A | A | A |
| G3 | vote D3 holds for all 86 pairs (its question said 83) (B: change) | A | A | A | A |
| G4 | settings the earlier questions did not spell out: planted columns (wind 20 m/s for the transfer coefficient; 250 K, up to 0.1 K between the levels and cosine of the zenith angle 0.9 for the critical level; near 243 K and 0.9 for the supersaturation; optical depth 0.2 for the nucleation; else 220 K, 0.05, 1; emission, fire and floor columns of the anthropogenic driver with 280 K, Exner function 1, 1 g/kg, 360 s (the question did not say that the floor of dust takes no temperature and that of sea salt one of 290 K, which is not used without open water); sum of the seasons about 1.3e-11 kg/m^2/s; diffusion with cells of 1e8 m^2 and optical depth 0.1); 40 equal levels with humidity 1, cosine 1, optical depth 1e-3, limit 1.01; empty mesh: derivative along the banked aerosol equal to the hard form's, exactly; no-recompilation test: 1 March and 1 June 2023, levels 15 to 18 (B: change) | A | A | A | A |
| G5 | soil-moisture gap against the wind: written into the docstring and this file, gap table as it is (B: planted columns at a weaker wind as well; C: another smooth form) | A | A | B: with the excess relative to ICON's emission at 12 m/s | A |

UNASKED: none.

## Review of the port, stage B

Round 1 on `0125a17a85`: GLM SHIP ("No BUG"), codex FIX (job 11942456; "no arithmetic or argument-order mismatch for valid bank inputs").

| finding | by | settled |
|---|---|---|
| `--jit` together with `--mutants` or `--sites` prints jit=True but runs the eager comparison | codex | the options exclude each other |
| fire fields of a wrong shape: `[ncol, 3]` in October silently reuses season 3; `[ncol, 4]` with daily fire fails far from the cause | codex, GLM | shapes are checked, three tests |
| an hour of 25 or 99 or a date without clock is accepted | codex, GLM | checked, three tests |
| the float32 test sees only the result, which is written into a float32 array anyway | codex | the test looks for float64 arrays among all traced values |
| the NaN limit of the plant cover in a docstring was rounded; the washout comment called a fraction an optical depth; one docstring garbled | codex, GLM | corrected |
| forward dates, a leap February and the 365-day calendar are not banked | GLM | refuted: `time_weights` holds every day of 2023 and 2024 (Gregorian), of a 365-day and of a 360-day year (H4), all equal |
| the diffusion updates every row, ICON leaves out boundary rows and halo cells | GLM | the caller's part, now said in the docstring |
| a season computed on the host is baked in as a constant under jit | GLM | only if it is not passed as an argument; the test passes it and counts one compilation |
| an index outside the tables may differ between eager and jit | GLM | not checked by vote W4; ICON is undefined there |

Round 2 on `9f9b8aef39`, the difference since round 1: codex FIX (job 11942649), three remarks on the tools, settled in `7ee1d0b8f4`: the measurement as shipped crashed on a scalar that is NaN on one side; it said
nothing useful when every difference is against an ICON zero; the docstring of the float32 test claimed more than it checks (scalars are not looked at). GLM FIX (request reviewB2_2, on the text of
`7ee1d0b8f4`), all about the tools: `--shipped` with `--mutants` or `--sites` dropped the control silently (now refused); the float32 test looked at the first traced function only (each case has one; all are looked at now). Two
remarks did not hold: `np.argwhere` of a scalar gives an empty index, so the listing does not crash, and `calendar.monthrange` accepts year 0 and negative years.

Round 3 on `9f5e9ef9a8`, this file: codex (job 11942683) found the remarks of round 2 settled and the totals in agreement with the logs, and corrected five sentences here that said more than their evidence.

Every test that is not a comparison was run on a copy of the port with its guard removed (job 11942489): 34 of 35 fail; the 35th, an unknown `itype_satpres`, is refused by `icon_nwp_util_phys`, which the
copy did not touch.

## Review of the whole branch, stage D

Round 1 on `992892add9`, the first review of the smooth default, its tests and this record: codex FIX (job 11943382), GLM FIX (three parts: port against the Fortran, smooth default and its tests, comparison tool). Neither found a wrong sign, unit,
argument, index or order of evaluation in the arithmetic ("no additional sign, unit, argument-order, species-index, level-index, integer-power grouping or compiled MAX/MIN operand-order error", codex).

| finding | by | settled |
|---|---|---|
| NaN tile or water fraction outside the masks: result unchanged, derivative by wind and density NaN | Claude (job 11943364), codex, GLM | set to 0 there (F1), test extended to the inputs all tiles share |
| several equal levels lower the smooth minimum further than two; only the size for two was given | Claude (job 11943364), codex, GLM | sizes and bound recorded, test (F2) |
| fire climatology without fire: derivative of ICON's MAX(0, x), one weight negative; not recorded | codex | recorded as a corner, test (F4) |
| seasons whose sum is 0 switch the clip off: seasons 1, -1, 0 gave a negative source | codex, GLM | value returned only where the term itself is 0 too, test (F5) |
| the moisture correction of soils without clay keeps an infinite slope at dryness | codex | docstring and JSON say so; these soils emit nothing |
| "bit for bit on every banked array" hides the rule for NaNs and the case `diffusion_memory` | codex | said in the docstring and the JSON |
| the gap script replaces the width table also for "all switches" | codex | that arm runs through the config (F6); the table is unchanged to the byte (job 11943694) |
| snow of exactly 5 cm not tested | codex | tested |
| 493 ruff errors in a log | codex | not a finding: that job ran ruff's whole rule set over this directory; CI selects E9, F63, F7, F82 |
| MAX / MIN operands reversed at four sites (soil moisture, level minimum, nucleation, floor): ICON would give NaN | GLM | refuted by the bank: compiled ICON gives a moisture correction of 1.0 and an emission of 1.0e-6 kg/m^2/s for a NaN soil water (`dust_edges`, column "nan:w_so") and skips a NaN temperature on a later level (`so4_edges`); the bank does hold NaNs, and swapping any of these four sites changes a file (job 11943320) |
| dust tables might miss classes | GLM | refuted: `tables.npz` holds all 23 classes of both sets and all 10 soil types, equal to the port's |
| the outer MAX(0, flux) stays hard without a recorded reason | GLM | the reason stood here only; now in the docstring too |
| nothing ties the list of switches to the code; the sweep over the operand order cannot fail and no test runs it | GLM | `--sites` fails on a new MAX, MIN or clip or another count, a test runs it (F7) |
| derivative at the edges of the bands not tested | GLM | first refuted by pointing at a test of the helpers, which looks at the middle of the band only (round 2); tested now |
| `test_jit_equals_eager_at_the_default` compares a constant | GLM | refuted: the script stops with an error at the first differing byte, and the fixture requires exit status 0 |
| "no dust below the threshold" and "can emit just below the threshold in ICON" | GLM | reworded: below the threshold of this form |
| NaN humidity not tested | GLM | tested |
| the smooth-default test holds the hard form to 1e-12 only | GLM | by design: the bitwise comparison is `test_icon_aerosol_2d_oracle.py` |
| evidence of S14 without a file name; `--shipped` described as "the module as it is imported" | GLM | both corrected |
| the glibc functions might not be used by some call | GLM | refuted: `exp`, `log`, `power` occur in the module once, in the line that defines the hooks |
| controls run eagerly only; number of NaNs with other bytes not tested; widths not tested | GLM | no change: the unchanged port is bitwise under jit too; NaN bytes are not claimed (P11); widths are tested in `test_icon_aerosol_2d_smooth.py::test_widths` |

Round 2 on `04b9632d9d`: codex SHIP (job 11943999) with four remarks, all settled.

| finding | by | settled |
|---|---|---|
| the refutation about the edges of the bands is wrong: the test it names does not look at a join | codex | right; test of the derivative just inside and outside both edges for all 26 planted columns (F9) |
| hard limit: the derivative by density can be NaN at calm over dry bare soil | codex | confirmed (job 11944033: `dust2d_edges`, columns "zero aerosol, calm" and "aerosol on the floor"; 0 at the default); the docstring says that the hard limit is not for derivatives (F11) |
| `--sites` compares two counts, not the sites; `jnp.max` would escape it | codex | the 14 sites are listed by function, kind and observability; `max(` and `min(` count too (F10) |
| the gap script says "every output" and "any bit" but compares selected outputs between jit and eager | codex | it compares every banked array now, and says which outputs the table holds |

Round 3 on `b8681dee16`: codex SHIP (job 11944088), GLM SHIP (request reviewD3_1; it saw the whole difference since round 1).

| finding | by | settled |
|---|---|---|
| `--sites` searches the text: it can miss `jnp.max (x)` or count a comment | codex, GLM | it reads the syntax tree now (F10) |
| `jnp.amax`, `fmax`, `nanmax`, `clamp` and the like would escape it | GLM | their names are in the list; a planted `jnp.amax (...)` makes the test fail (job 11944702) |
| the test of the sites looks at a printed line only | GLM | refuted: its helper `_compare` requires exit status 0 before it returns the text |
| the tool's text on `--jit` says that every scalar is traced; the gap script calls the signed relative gap "the same difference" | codex | both corrected |
| the module docstring does not name soil ice among the NaN inputs | GLM | added |

Round 4 on `627238f117`, the difference since round 3 only: codex SHIP (job 11944875), GLM FIX (request reviewD4_1).

| finding | by | settled |
|---|---|---|
| 26 more tests than before (281 to 307), but none in the difference shown | GLM | refuted: they came with `b8681dee16`, the head of round 3, whose difference GLM had (vote F9); 281 is the count of `ec2cb5ee21`, which this file still quoted at that head. On `b8681dee16` too 307 passed (job 11944075) |
| the planted `jnp.amax (...)` may be an older planted `jnp.maximum` | GLM | refuted: `break_smooth.py` was changed before job 11944702 and plants `jnp.amax (jnp.stack([...]), axis=0)`; the test of the sites fails on it |
| the row of F10 does not say what was chosen | GLM | reworded |
| F11 speaks of a sentence of the docstring that is not in the difference | GLM | refuted: it came with `b8681dee16` ("It is for comparisons, not for derivatives") |
| the site count leaves out the bodies of `_max` and `_min`, so a clip added there would escape | codex | open remark, no change: the two one-line functions hold nothing else today |

Round 5 on `d6dc855b32`, text of this file only: codex SHIP (job 11945156), GLM SHIP (request reviewD5_1), which took back its FIX of round 4.

| finding | by | settled |
|---|---|---|
| the log of the planted `jnp.amax (...)` does not show the planted line | codex | shown again with the line in the log (job 11945281): the test of the sites fails |
| row F10 says "every other call", but a maximum written as `jnp.where(a > b, a, b)` escapes a search by name | GLM | row reworded; open remark, as the one of round 4: the search goes by names |
| "later commits change this file only" goes stale with the next code commit | GLM | the hand-over is renewed with every head |

## Audit of `d6dc855b32` (an agent that wrote none of this; it changed nothing)

It found no defect in the arithmetic, the oracle, the bank or the ability of the tests to fail, and two points in the repository, besides three sentences of the pull request:

| finding | settled |
|---|---|
| the tolerance 1e-12 and the probe seasons of `test_a_column_without_fire` were in no vote, so "UNASKED: none" was not true; the question of D3 said 83 pairs, not 86 | votes G1 to G3; the comparison is exact now; all settings of the two test files and the gap script were compared with the questions once more, and those found not to be spelled out were asked in G4 |
| "dust emission up to 9.0 % higher" holds for five positions in the band at 12 m/s only; the gap grows towards the threshold wind without limit | confirmed (job 11945623), docstring corrected, table above (G5); the docstring now names the wind of the transfer-coefficient number too |
| "8.5e-14 after a driver or the diffusion" is 8.430e-14 in the logs | corrected |

Round 6 on `b3875f26c4`, the repair only: codex SHIP (job 11945821), GLM not asked (request withdrawn before it was sent, to settle codex's two remarks first).

| finding | by | settled |
|---|---|---|
| "all jobs below ran on `ba910b7f09`" does not hold for the last row, the oracle built again | codex | corrected |
| G4: 280 K holds for the floor columns of the anthropogenic driver only | codex | corrected |

## HANDOFF

Branch `feat/icon2-nwp_2d_aerosol_sources` (from origin/main `73fadbb1b3`; origin/main `20e33182ee` merged once, as the coordinator allowed, to bring in the nwp_util_phys port), edit tree `/burg-archive/glab/users/pg2328/_icon2_nwp_2d_aerosol_sources_edit`,
job tree `..._job`. Prompts, answers, logs, job ids: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_2d_aerosol_sources/`. Scripts there: `cmp.sh <tag> <flags>` submits `compare_port.py` on the job tree's head,
`break_tests.py <tree>` and `break_smooth.py <tree>` break the port for the tests of stages B and C (throwaway tree only), `oracle.sh` rebuilds the oracle.

Stage A done: harness job 11942259 (`oracle_11942259.log`): "RESULT fixtures 32 cases written", "RESULT arm census: both sides of all 29 sites reached", three times "BITWISE (540 arrays)", "ORACLE_JOB_DONE"; repeated by job 11942313
on `05a35fb330`. Three review rounds of the harness, both SHIP. Stage B done (hard form; review rounds above).

Stage C done (smooth default). Stage D: five rounds of review, the audit, its repair and a sixth round (above); the round on this text itself is in `verdicts.txt` in the log directory. All jobs below but the last ran on `ba910b7f09`, the last commit that changes code, tests or tools (module: docstrings only since `ec2cb5ee21`); what follows it is text in this file.

| job (log in the log directory) | what it did | decisive log line |
|---|---|---|
| 11945686, 11945687 | port at the hard limit against the bank, eager and jit | `89 arrays of 32 files, 89 BITWISE, 0 differ`, twice |
| 11945688, 11945689 | controls; operand order site by site | `RESULT mutants 17 of 17 caught in exactly the expected files`; `RESULT sites 14 (MAX or MIN calls in the module: 14), of which 11 observable`, `EXIT=0` |
| 11945691, 11945692 | hard limit as shipped, eager and jit | `79 of 89 arrays BITWISE, largest relative difference 4.413e-16`; `31 of 89 arrays BITWISE, largest relative difference 1.800e-08, ... 3 elements NaN on one side only` |
| 11945693; 11945694; 11945698 | both test files in one process: ordinary; numpy's AVX-512 loops off; that and XLA code for AVX2 machines | `307 passed` three times; `INDICATOR ... = 0.350248` in the last two |
| 11945700 | `break_smooth.py`: 12 switches made hard, 25 other single breaks | `RESULT 37 of 37 breaks noticed` |
| 11945699 | gap table; bare latent heat (a rule of newer main), parameter collector, parameter bounds, federation plan; CI's selection of ruff | `SAME TABLE`; `3468 passed, 3225 skipped`; `All checks passed!` |
| 11945695, 11945696 | the rule checks of the brief | `15539 passed, 4 skipped`; `1 failed, 149 passed`: `test_no_canonical_formula_reimpl[exner_potential_temperature]`, about two DCMIP files this branch does not touch |
| 11945697 | `tests/atmosphere` collected in one process | `12799/12853 tests collected`, no error |
| 11943335 on `992892add9` | oracle built again, bank replayed (the harness has not changed since) | `BITWISE (540 arrays)` for each of the three control builds and for the replay, `ORACLE_JOB_DONE` |

To know:
1. `MUTANTS` in `compare_port.py` and `break_smooth.py` replace pieces of the port's text: a change of those lines needs the same change there (both stop if a piece is not found exactly once). A new MAX, MIN or clip in the module needs a row in the
   table of rule S2 and in `SITES` in `compare_port.py`.
2. `test_a_new_date_needs_no_new_compilation` counts traces, not entries of JAX's compilation cache, which drops old ones in a long process (job 11943165).
3. `port/smooth_gaps.py` avoids `.at[0, i].set(x)`: XLA crashed when it compiled that scatter under the fixed flags (jobs 11942966, 11942981).
4. The entry in `param_collector.SPEC_MODULES` stands directly after `prognostic_aerosol`, as the coordinator asked; it is the only existing file this branch changes.

Open votes: none. OPEN FOR COORDINATOR:
- The four "later unit" rows of `docs/icon_port/schemes/nwp_tegen_aerosol_optics.json` are carried by this scheme now; the old file is unchanged.
