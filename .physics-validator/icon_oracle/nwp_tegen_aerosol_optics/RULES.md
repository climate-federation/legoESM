# ICON aerosol for radiation: Tegen climatology, CAMS interpolation, dust factor - ForTress rules (CLAUDE.md RULE 6)

Status: **stages A to D done** (compiled oracle and banked fixtures; hard-form JAX port; smooth differentiable default; review of the
whole branch by codex and GLM), records corrected after the first audit. Not wired to any model.

"Bitwise" said of the port always means: all smoothing widths 0, float64, glibc's `exp`, `log`, `sin` in the port's hooks, and
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`; a NaN must sit where ICON has one, its sign and payload are not
compared, every other value has the same 8 bytes. With XLA's own functions and default flags the same hard limit
differs from ICON on the bank by at most 8.5e-15 in the layer optical depths, 1 unit in the last place in the interpolated climatology and
20 in the dust factor (job 11937751, `422d09f5f3`). Said of the oracle builds it means equal bytes, without any condition.

Oracle: ICON release-2026.10-public `7de853356c`. Two files hold the scheme,
`src/atm_phy_schemes/mo_aerosol_util.f90` (sha256 `c308012a...68c5fe`) and
`src/atm_phy_nwp/mo_nwp_aerosol.f90` (sha256 `8bfad7ff...0f19001b`). Both USE most of the model and
cannot be compiled alone, so the routines are copied byte for byte (`extract.py`; sha256 of the files
pinned, of each span in `banked/extract_manifest.txt`) and compiled with gfortran 10.2.0
`-O0 -ffp-contract=off`.

What the routines do in ICON: `nwp_aerosol_tegen` turns five monthly 550-nm optical depths (sea salt,
organics, black carbon, sulphate, dust) into layer optical depths `zaeq1..5`; the band tables scale them to
the 30 radiation bands; `vinterp_cams` is the alternative that puts CAMS mixing ratios on model levels;
`calc_aod550_kinne` sums an optical depth for output; `tune_dust` is a regional factor on the longwave
absorption of dust, called only by the deprecated RRTM interface. Default ICON uses none of them
(`irad_aero = 2`); its run scripts set `irad_aero = 6` (Tegen) in 83 of the 154 places that name the option.

## Scope (coordinator note, vote W6; 25 rows in `docs/icon_port/schemes/nwp_tegen_aerosol_optics.json`)

| routine | file:line | decision |
|---|---|---|
| `init_aerosol_props_tegen_rrtm` | mo_aerosol_util.f90:105 | port (three 30 x 5 tables) |
| `init_aerosol_props_tegen_ecrad` | :193 | port (copy, or product with a supplied band mapping matrix) |
| `tune_dust` | :717 | port |
| `calc_aod550_kinne` | mo_nwp_aerosol.f90:607 | port |
| `vinterp_cams` | :858 | port |
| `nwp_aerosol_tegen` | :933 | port |
| `prog_aerosol_2D_anthro`, `_dust`, `_seas`, `aerosol_2D_diffusion` | mo_aerosol_util.f90:387, 549, 638, 739 | not ported - later unit (vote W7) |
| `get_nbands_lw_aerosol`, `get_nbands_sw_aerosol` | :350, :368 | not applicable: dispatch on ecRad's configuration, the counts are the shapes of the mapping matrices (vote Q2); run in the oracle |
| `init_tegen_scal_factors`, `finalize_tegen_scal_factors` | :307, :328 | not applicable: allocation; run in the oracle |
| the other 11 routines of mo_nwp_aerosol.f90 | | not applicable: allocation, file reading, host dispatch, calendar |

RULE 4 search (edit tree, 2026-12-24): `grep -rnI -i -E "tegen|zaea_rrtm|tune_dust|vinterp_cams|aod550|aod_550"
packages src --include=*.py` finds no table, kernel or oracle of this lineage. Its hits are the IFS
aerosol slots of the ecRad lane (`radiation/ecrad_ifs/ifs_aerosol.py`, `ifs_interface.py`, `lane.py:155`,
which passes zeros), a dust profile for ice nucleation (`microphysics/icon_effective_radius.py:155`)
and a configuration name (`reference_aod_550`). `radiation/ecrad_ifs/aerosol_optics.py:155` (`_band_mapping`) ports
ecRad's mapping from file wavenumbers; ICON calls the other direction, `calc_mapping_from_wavenumber_bands`,
whose result is an input here. ICON's saturation curve over water with both coefficient sets already
exists in the repo: the formula is public (`icon_switches.tetens_vapor_pressure`), the coefficients come from the public
`icon_cloud_cover_constants(IconCloudCoverConfig(itype_satpres=...))`; the port uses these two (vote V3).

## Harness

| file | role |
|---|---|
| `extract.py` | byte-for-byte spans: mo_aerosol_util.f90 40-88 (declarations), 105-181, 193-297, 307-319, 328-344, 350-364, 368-382, 717-736; mo_nwp_aerosol.f90 70, 607-641, 858-929, 933-1123 |
| `stubs.f90` | variables only: `nproma`, `i2daero_dust/seas/anthro`, `tune_dust_abs`; and a stand-in for ecRad's configuration type whose `calc_mapping_from_wavenumber_bands` hands back the fixture's matrix and records the arguments ICON passed |
| `oracle_wrapper.f90` | BIND(C) entries, one per routine, with the arguments of ICON's caller; no arithmetic |
| `fixtures.py` | the 27 cases (numpy only), and a numpy mirror that counts the two sides of each MIN/MAX/MERGE/IF |
| `run_oracle.py` | `fixtures`, `replay`, `compare`, `aborts`, `tables-text`, `uncovered` |
| `scripts/cluster/icon_physics/build_run_tegen_oracle.sbatch` | builds and runs everything; ends with `ORACLE_JOB_DONE` only if no gate failed |
| `banked/` | `<case>.npz` (`in_*`, `out_*`), `manifest.txt`, `extract_manifest.txt`, `coverage.txt`, `uncovered.txt`, `minmax_sites.txt` |

Real ICON code besides the spans: `mo_kind`, `mo_physical_constants`, `mo_impl_constants`, `mo_granules_phys`,
`mo_lookup_tables_constants`, `mo_thdyn_functions` (`sat_pres_water`), iconmath `mo_math_constants` (`a66ba16b`),
the fortran-support library (`f15d8eb5`).

Builds: `oracle` (`-O0 -ffp-contract=off`, writes the fixtures); `r8` (+ `-fdefault-real-8`), `cov`
(+ `--coverage`), `chk` (+ `-fcheck=all -finit-real=snan`): bitwise equal on everything; `inl`
(+ `-ffrontend-optimize -finline-matmul-limit=1000`): bitwise equal on everything except the matmul
results (H2).

- **H1 saturation coefficients.** `c1es`, `c3les`, `c4les` are run-time variables of
  `mo_granules_phys`, zero until ICON calls `init_satpres_coeffs(itype_satpres_coeffs)`
  (`mo_atmo_nonhydrostatic.f90:331`). The first build missed the call; `sat_pres_water` returned 0 and
  the mirror stopped the job (job 11932222). The wrapper now calls ICON's own initialiser and
  `run_oracle.py` refuses a zero constant. Set 1 (DWD) is the namelist default, set 2 (IFS) is one case (vote Q12).
- **H2 matmul.** At -O0 the band product is libgfortran's `_gfortran_matmul_r8`, built with
  `-ffast-math` and dispatched by CPU (FMA). With front-end optimisation, on from `-O1`, gfortran writes
  small products as plain loops. Both are banked: `out_absorption` etc. (library) and
  `out_absorption_inline` etc. The inline result equals the ordered loop
  `c = c + map(:, i) * table(i)`, i = 1, 2, ..., without fused multiply-add, bitwise; the library differs from it by at
  most 2 units in the last place on these fixtures. The inline result is the port's bitwise target (vote Q3).
- **H3 layouts.** Column cases run tight (istart = 1, iend = nproma) and padded (istart = 3, two slots
  after iend; `tune_dust` has no istart). Padding is NaN and must come back untouched; the
  columns must be bitwise equal.
- **H4 prefill.** Every slot ICON must write starts as NaN (the CAMS NaN probe instead uses 0, ICON's own prefill, and -1). For `nwp_aerosol_tegen` a species with its 2-D
  switch off has NaN in `in_aerosol` (ICON overwrites it) and NaN in `aercl` (ICON must not touch it); with the
  switch on `in_aerosol` holds the prognostic value and `aercl` receives the climatology.

## Fixture design (synthetic, no data file)

One row per column, level 0 = model top. Species order of `aer_mo1`, `aer_mo2`, `aerosol`, `aercl`: sea salt, organics,
black carbon, sulphate, dust (ICON's `iss, iorg, ibc, iso4, idu`). Order of `zaeq`: 1 organics,
2 sea salt, 3 dust, 4 black carbon, 5 sulphate plus stratospheric background. `k850` is 1-based.

| case | size | purpose |
|---|---|---|
| `tables` | 3 x (30, 5) | tables, the four RRTM band-limit arrays as ICON holds them, ICON's constants (`const_*`; `*_ifs` = coefficient set 2) |
| `bands_rrtm` | 30 bands | the copy arm |
| `bands_ckd_band`, `bands_ckd_gpoint` | 13 + 9, 32 + 27 | mapping arm, per band and per g-point |
| `bands_lw_only`, `bands_sw_only`, `bands_single` | 12, 4, 1 + 1 | one side switched off; a single band, longwave per g-point and shortwave per band |
| `tune_dust_0`, `_1`, `_03` | 132 points | `tune_dust_abs` = 0 (default), 1 (run scripts), 0.3; latitudes and longitudes at and next to both edges of the region |
| `aod550` | 32 x 40 | includes a zero column and one where the order of the sum matters |
| `vinterp_21`, `_60`, `_137` | 24 x 40 | the three accepted CAMS level counts; rescaling 0.5-1.2; columns 0-5 hold one level exactly on the rescaled top, middle and bottom CAMS level; a zero and a constant profile |
| `tegen_000` ... `tegen_011` | 64 x 40 (000, 111), 16 x 20 | the 8 combinations of the switches dust, seas, anthro (digits in that order) |
| `tegen_satpres2` | 16 x 20 | switches 111 with saturation coefficient set 2 |
| `tegen_edges_000`, `_111` | 38 x 20 | one property per column (`in_label`): latitudes 0, -0, 1e-9, +-25, +-50, +-90 and around the floor of the background factor; zero, tiny and large optical depth; vapour zero, negative, saturated, at the humidity cap; isothermal, inversion, unstable; stability 1e-9 K/m either side of both limits; k850 = 2 and nlev; reference pressure at, below, above 0.95 p_sfc; one level exactly at the ends and in the middle of the tropopause transition; time weight 0 and 1 |
| `tegen_nan_probe`, `vinterp_nan_probe` | 11 x 20, 6 x 12 | an unchanged control column, then one NaN input per column; for Tegen also a column with `k850 = nlev-1` (0/0 at mo_nwp_aerosol.f90:1070); for the hard limit only |

Columns: half-level heights `35000 (1 - j/n)^2.2` m, `p = p_sfc exp(-z/7500)`, `p_sfc` 550-1040 hPa; temperature from
a surface value, a lapse rate, a stratospheric floor and an exponential surface term (-30 to +12 K); vapour from a
prescribed relative humidity through ICON's own `sat_pres_water`; `k850` by ICON's rule
(`mo_nwp_phy_init.f90:1367-1387`).

Arm census (gcov cannot see MIN, MAX, MERGE): the mirror counts the values below, at and above each limit; the
job fails if one side has none, and checks first that the gate can fail (with the cases up to `tegen_000`
the humidity sites are reported missing). ICON evaluates the humidity and the `(deglat-25)/25` terms in every
case; the census counts them only where the result is used, i.e. with the anthropogenic switch on. The mirror agrees with the compiled result to 1e-12 of the largest
value of each output (largest seen 9.9e-16). It is a check of the fixtures, not an oracle.

| site | below | at | above |
|---|---|---|---|
| `pref_aerdis` against 0.95 p_sfc | 80 | 2 | 234 |
| latitude against 0 | 116 | 4 | 196 |
| `1 - MERGE(..)` against 0.1 | 40 | 0 | 276 |
| `(deglat-25)/25` against 0; against 1 | 43; 103 | 2; 2 | 121; 61 |
| tropopause factor against 0; against 1 | 5210; 5409 | 2; 2 | 3668; 3469 |
| relative humidity against 1 | 3947 | 0 | 653 |
| humidity polynomial against 2 | 3719 | 0 | 881 |
| stability against 0; 100 x stability against 1.5 | 33; 246 | 0; 0 | 283; 70 |
| organics against background | 5325 | 0 | 3555 |
| `tune_dust` latitude term; longitude term against 1 | 165; 180 | 66; 72 | 165; 144 |
| CAMS: pressure against rescaled bottom; top | 2837; 28 | 6; 6 | 37; 2846 |

## Translation rules (pattern, guard, emission)

Read off the Fortran and the -O0 object code in stage A; applied and verified in stage B (audit records below). "Static" = does not
depend on traced model state (grid, date, options, tables).

| id | ICON pattern | guard | JAX emission |
|---|---|---|---|
| G1 | tables `RESHAPE((/../),(/30,5/))`, bands 1-16 longwave, 17-30 shortwave (:105-181) | static | constants taken from `banked/tables.npz` (compiled values = Fortran literals, 510 values bitwise), never retyped |
| G2 | `matmul(mapping, table(lo:hi, jsp))`, shortwave rows placed after the longwave rows (:236-283) | static; host set-up | ordered loop over the 16 or 14 wavenumber intervals, no reordering, no fused multiply-add (H2); the matrix arrives as (interval, band), i.e. before ICON's `transpose` |
| G3 | `x**2` is inlined as `x*x`; `x**3`, `x**4` call libgcc `__powidf2` | integer exponent, -O0 | `x*(x*x)`, `(x*x)*(x*x)`: the products `__powidf2` forms |
| G4 | `tune_dust_abs*5*(16-MAX(8,jb))/REAL(8)`: integer `MAX`, evaluated left to right | static | same order; zero for band 16, constant for bands 1-8 |
| G5 | `EXP(zhss*LOG(p/MAX(pref,0.95*p_sfc)))`, `zhss = 8434/1000`, `zhsd = 8434/3000` | p > 0 at interfaces 2..nlev+1; interface 1 is never read | `exp`, `log` through the glibc hooks for the bitwise comparison |
| G6 | layer value = difference of the cumulative value at the lower interface and the one above, zero above the top layer (`zaeq*o`) :1086-1121 | - | explicit difference with a zero first row; not `cumsum` |
| G7 | time interpolation `m1 + (m2 - m1)*w` into the array the switch selects (`aercl` if 1, else `aerosol`); the profile always uses `aerosol` | static switches in {0, 1} | takes and returns both arrays; the untouched one passes through unchanged (vote V5); both may be left out if no switch is 1 |
| G8 | `-rd/grav*(T1+T2)*(p1-p2)/(p1+p2)` :1070-1072 | `k850 /= nlev-1` | left to right: `(((-rd/grav)*(T1+T2))*(p1-p2))/(p1+p2)` |
| G9 | `MERGE(zslatq**3, zslatq, latitude > 0)` | latitude is static | exact; latitude 0 and -0 take the southern arm |
| G10 | `sat_pres_water(T) = c1es*EXP(c3les*(T-tmelt)/(T-c4les))`, set by `itype_satpres_coeffs` | T > c4les (35.86 K, set 2: 32.19 K; coldest banked T is 195.2 K) | `tetens_vapor_pressure` with the coefficients of `icon_cloud_cover_constants` (vote V3) |
| G11 | `vinterp_cams` :893-927: `rescale = p_sfc/(p_cams(nk)*sigmasfc)`; three IF blocks; interval test `>` below, `<=` above | CAMS pressures strictly increasing downward (then exactly one block fires); nk in {21, 60, 137} | index pick by comparison with `p_cams*rescale` (the comparison forms the product, keep it); interpolation in ICON's operand order `(c1 + (p - p1*r)*(c2-c1)/(p2*r - p1*r))/r`; other nk raises |
| G12 | `aod = aod + od(jk)`, jk = 1..nlev | - | sequential sum from the top |

ICON's output is a mixing ratio multiplied by `1/rescale` (G11): on the rescaled CAMS levels the mass of the CAMS column is kept,
so a column with lower surface pressure gets larger mixing ratios. The interpolation to the model levels is pointwise and
conserves no mass: a CAMS layer that lies between two model levels is missed.

MIN/MAX of the oracle objects (`banked/minmax_sites.txt`, 13 sites). x86 `maxsd`/`minsd` return the source operand
when the comparison is false, so a NaN is either passed on or replaced by the limit. Which operand that is, is a choice of
gfortran 10.2 at -O0, not of ICON: the same expression `MAX(0, x)` passes a NaN on at :1095 and replaces it at :1104.

| site (mo_nwp_aerosol.f90) | returned if the comparison is false or an operand is NaN | effect of a NaN |
|---|---|---|
| `MAX(pref_aerdis, 0.95 p_sfc)` :1049 | `pref_aerdis` | passed on from `pref_aerdis` |
| `MAX(0.1, 1 - MERGE(..))` :1074 | 0.1 | replaced |
| `MIN(1, (deglat-25)/25)` :1078, inner | the argument | passed on |
| `MAX(0, MIN(..))` :1078, outer | 0 | replaced |
| `MAX(0, 10(..)/zptrop)` and `MIN(1, ..)` :1095 | the argument | passed on |
| `MIN(1, rh)` :1099 | 1 | replaced: a NaN humidity or temperature gives saturated air |
| `MIN(2, polynomial)` :1100 | the polynomial | passed on |
| `MAX(0, zdtdz + g/cp)` :1104 | 0 | replaced: `k850 = nlev-1` (0/0) gives neutral air |
| `MIN(1.5, ..)` :1104 | 1.5 | not reachable, the inner MAX removes it |
| `MAX(organics, background)` :1106 | the organics term | passed on from the organics, dropped from the background |
| `tune_dust` latitude `MIN` (mo_aerosol_util.f90:730) | 1 | replaced (static input) |
| `tune_dust` longitude `MIN` (:731) | the argument | passed on (static input) |

The `nan_probe` cases show the reachable rows in ICON's output: NaN in `temp` or `qv` or
`k850 = nlev-1` gives finite `zaeq`; NaN in `pres` one level of all five; NaN in one interface pressure two
levels of all five; NaN in `dpres_mc` one value (sulphate's stratospheric term). The job compares these counts
with the prediction from the table (`fixtures.py`, `PROBE_NANS`). In `vinterp_cams` a NaN pressure satisfies no IF: the
slot keeps the caller's value (0 in ICON, :577); `out_unwritten` marks these slots, found by a second run with another
prefill. A NaN surface pressure or lowest CAMS pressure leaves the whole column unwritten.

Switches on traced state, for stage C: `MAX(pref, 0.95 p_sfc)`; the tropopause factor (two limits); the humidity cap;
the humidity polynomial cap; the stability floor and cap; organics against background; in
`vinterp_cams` the level pick, which is continuous at every CAMS level and at both ends (kinks only). Static, to stay exact:
everything that depends only on latitude or longitude, the 2-D switches, `k850`, the tables and `tune_dust`.

## Stage B: the port and its audit records

Port: `packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_tegen_aerosol.py`; this section describes its hard limit
(all smoothing widths 0). Comparison: `port/compare_port.py`. Test: `tests/atmosphere/test_icon_tegen_aerosol_oracle.py`.

RULE 4 search before writing (edit tree): `grep -rn "c1es\|_SATPRES" packages src` for the saturation curve,
`grep -rn "def .*seq.*sum\|def seqsum"` for ordered sums, `grep -rn "def .*interp"` for vertical interpolation,
`grep -rn "2250\.\|rrtm_wavenum"` for band limits. Reused, nothing copied: `icon_switches.tetens_vapor_pressure`, `fmax_gf10`,
`fmin_gf10`; `icon_cloud_cover.icon_cloud_cover_constants` for both saturation coefficient sets and `rdv`, `1 - rdv`;
`ecrad_ifs.mcica_solvers.seqsum`; `constants.R_d_icon`, `g_icon`, `c_pd`. Found and not usable: `cam6_aerosol_climatology.vert_interp`
(CAM's interpolation, no rescaling to the surface pressure, other operand order); the RRTMG band limits of
`rrtmgp/optics/cam6_liquid_optics.py:54` (2390 where ICON has 2380 1/cm). No existing file was changed. The three tables and the
band limits were written by a regular expression over the Fortran text (file sha256 `c308012a...`), not typed.

Audit records. "Seen by" names the change of one operation in `compare_port.py` (MUTANTS) that the comparison notices.

| rule | source span | evidence | known failure conditions |
|---|---|---|---|
| G1 tables | mo_aerosol_util.f90:54-70, 111-179 | case `tables`: 450 factors, 60 band limits bitwise; seen by "table digit" | none |
| G2 band product | :226-297 | 5 mapped cases x 3 factors bitwise against ICON's inlined matmul; "band product, order" | the library matmul of an -O0 build differs by up to 2 units in the last place (printed by the script) |
| G3 powers | :730-731; mo_nwp_aerosol.f90:1068, 1074, 1100 | `tune_dust_*`, `tegen_*` bitwise | XLA with default flags may contract or reorder: 20 ulp in `tunefac` |
| G4 dust bands | mo_aerosol_util.f90:727-731 | `tune_dust_0`, `_1`, `_03` bitwise; "tune_dust, order" | none |
| G5 profile | mo_nwp_aerosol.f90:1049-1051 | 12 `tegen_*` cases bitwise with glibc `exp`, `log`; "MAX(pref)" | without the hooks the layer values differ by up to 5.3e-15 |
| G6 layer difference | :1088-1092, 1112-1116 | 12 `tegen_*` cases | small differences of large numbers: relative error up to 512 ulp in thin upper layers when `exp` is not glibc's |
| G7 time interpolation | :1008-1040 | `out_aerosol`, `out_aercl` of the 8 switch combinations bitwise, untouched NaN slots included; "tegen, switches" | none |
| G8 stratification | :1070-1072 | 12 `tegen_*` cases; probe column `k850=nlev-1` | none; ICON's 0/0 at `k850 = nlev-1` is not formed, value 0 and derivative finite (S2 below) |
| G9 latitude | :1074 | `tegen_edges_*`: latitudes 0, -0, 1e-9 | none; latitude is not state |
| G10 saturation | mo_thdyn_functions `sat_pres_water` | cases with switch anthro = 1, set 1 and `tegen_satpres2` | T = c4les (35.86 K) |
| G11 CAMS levels | :893-927 | `vinterp_21`, `_60`, `_137`, probe; "vinterp, order", "vinterp, tie" | CAMS pressures not increasing downward are not banked; the last matching interval is taken, as in ICON's loop |
| G12 column sum | :629-636 | `aod550` bitwise; "aod550, order"; -0.0 terms: direct test (vote W4) | none |
| MIN/MAX order | table "MIN/MAX of the oracle objects" above | `tegen_nan_probe` bitwise; six operand swaps seen: "MAX(pref)", "MAX(stability)", "MIN(rh)", "MAX(stratosphere)", "MIN(stratosphere)", "MAX(organics)" | read off the disassembly only, no output can show it: latitude factor (a NaN latitude makes every `zaeq` NaN), caps 1.5 and 2, latitude ramp; the two of `tune_dust` were probed outside the bank (stage D, job 11937371) |

Without the glibc hooks the same bank gives (largest absolute difference in `zaeq`, optical depths up to a few units):
5.3e-15 with the fixed XLA flags (job 11933826), 8.4e-15 with XLA's default flags (job 11933827), where the
interpolated climatology and `tunefac` also move by 1 and 20 units in the last place. No CAMS, table, band or column-sum array moves.

## Stage C: the smooth default (CLAUDE.md RULE 5)

Three width fields of `IconTegenAerosolConfig`, each 0.01 by default; 0 is ICON's hard form, `ICON_TEGEN_AEROSOL_HARD_LIMIT`
sets all three to 0. A width above 1 raises. The helpers are `max_rel`, `min_rel`, `positive_part_rel` and
`validate_smoothing_width` of `core/smooth.py`; only the arc of the CAMS interpolation is new code.
RULE 4 search for that arc: `grep -n "^def " packages/core/legoesm/core/smooth.py` (it has minima, maxima, steps and staircases, no
corner of a piecewise linear function) and `grep -rniE "bezier|tangent parabola|round.*corner|smooth.*interp" packages src --include=*.py`
(no such interpolation).

"Gap" = largest change of a layer value in a banked column when this switch alone is smooth, relative to the largest layer
value of the column (same aerosol type; job 11934167). "Columns" = banked columns with a gap. Every switch has columns inside its band in the
bank of stage A, so no fixture was added (vote C9).

| switch (`_SWITCHES`) | ICON form, line of mo_nwp_aerosol.f90 | smooth form | width field | largest gap | columns | bound kept |
|---|---|---|---|---|---|---|
| `reference_pressure` | `MAX(pref_aerdis, 0.95 p_sfc)` :1049 | `max_rel`, exact outside +-1 % | `limiter_rel_width` | 2.1e-2 (`tegen_edges_111` 28, exactly at the tie: the largest possible); dust 7.0e-3 | 19 | at or above 0.95 p_sfc |
| `stability_floor` | `MAX(0, dT/dz + g/cp)` :1104 | `positive_part_rel`, band 0 to 1.5e-4 K/m (1 % of the range 1.5/100) | `positive_part_rel_width` | 4.7e-4 (`tegen_111` 21) | 4 | not negative |
| `stability_cap` | `MIN(1.5, 100 x)` :1104 | `min_rel` | `limiter_rel_width` | 1.8e-3 (`tegen_edges_111` 37, 1e-7 above the tie) | 9 | at most 1.5 |
| `saturation` | `MIN(1, rh)` :1099 | `min_rel` | `limiter_rel_width` | 3.0e-2 (`tegen_111` 31); 4.8e-2 at exactly saturated air by arithmetic, `P(1)/P(0.9975)` with the growth polynomial P | 19 | at most 1 |
| `growth_cap` | `MIN(2, P(rh))` :1100 | `min_rel` | `limiter_rel_width` | 1.1e-3 (`tegen_111` 10) | 17 | growth factor at least 0.5 |
| `background` | `MAX(organics, background)` :1106 | `max_rel` | `limiter_rel_width` | 4.4e-4 (`tegen_011` 15) | 5 | at or above the background |
| `tropopause` | `MAX(0, x)`, `x = 10 (p_trop - p)/p_trop` :1095 | `positive_part_rel`, band 0 to 0.01 | `positive_part_rel_width` | 3.7e-4 (dust, `tegen_000` 52) | 4 | not negative |
| `stratosphere` | `MIN(1, .)` of it :1095 | `min_rel` | `limiter_rel_width` | 3.1e-4 (sulphate, `tegen_edges_111` 32, at the tie) | 5 | at most 1, so no layer turns negative |
| `cams_level` | level pick of the linear interpolation in `vinterp_cams` :908-925; value continuous, slope jumps at every CAMS level | within `h` = 0.5 % of the thinner adjacent layer: parabola tangent to both lines | `level_rel_width` | 1.2e-3 (`vinterp_60` 10) | 36 | within the range of the column's CAMS values (rescaled like them), up to rounding (T5) |

All switches together: at most 3.0e-2 (`tegen_111` 31), 2.1e-2 for sea salt, 7.0e-3 for dust.

- **S1 arc.** With `d` = distance to the CAMS level (downward positive), `s1`, `s2` = slopes above and below it, `c` = its value: `c + s1 d + (s2 - s1)
  (d + h)^2/(4 h)` for `|d| < h`. At `d = -h` value and slope are those of the upper line, at `d = h` of the lower one. It is a
  quadratic Bezier curve with the level as its middle control point, so it stays between the lines and their ends. Above the arc of the first level and
  below the arc of the last one the slope is 0. `level_rel_width <= 1` keeps neighbouring arcs apart. The thinner layer is picked on the pressures of the file, not on state.
- **S2 `k850 = nlev-1`.** ICON computes 0/0 and `MAX(0, NaN)` gives 0. The port tests the level index, which is not state, in both forms: result 0, division
  with a harmless divisor. The hard limit is still bitwise on the probe column, and the derivative, NaN before (job 11933767), is finite.
- **S3 NaN.** At the default a NaN gives NaN in every layer that uses it: the helpers pass it on, and `vinterp_cams` returns NaN where the hard limit has ICON's 0.
- **S4 exact at every width** because they do not depend on state: latitude terms, `tune_dust`, tables and band product, 2-D switches, `k850`.
  `init_aerosol_props_tegen_*`, `tune_dust` and `calc_aod550_kinne` contain no operation that switches on state
  (`grep -nE "where|_min|_max|fmin|fmax|positive_part" icon_tegen_aerosol.py`: in these functions only the two `fmin_gf10` of `tune_dust`, on latitude
  and longitude).

Tests per switch: hard limit bitwise (`test_icon_tegen_aerosol_oracle.py`); recorded gap per column (`test_gap_to_icon_per_column_is_the_recorded_one`,
table `tests/atmosphere/icon_tegen_aerosol_smooth_gaps.json`, written by `port/smooth_gaps.py`); `check_grads` at a point inside the band where the
hard derivative differs by more than 10 % (`test_gradient_inside_the_band_at_the_default`). `port/smooth_gaps.py` also requires the un-jitted port to
give the bits of the jitted one. Besides: finite derivatives with respect to every state input on every banked `tegen`
column that has no NaN on input and on `vinterp_21`, `_60` and `_137`, in float64 and float32; the derivative with respect to each state input against finite differences (one
case per kernel); a dry layer at 95 K in float32; a gap that grows with the width; the slope across the first, an inner and the last CAMS level; NaN in, NaN out; refused widths. `port/smooth_mutants.py` makes every
switch hard in turn and changes twenty-six other details; the tests named there must fail.

## UNCOVERED

- Every executable line of the ten extracted routines runs (`banked/uncovered.txt`: 0 lines not executed in
  each; the one line gcov counts as not executed in the module is `END MODULE`, compiler-made copy code).
- Every IF arm of the six ported routines is taken except the false side of the four
  `IF (ALLOCATED(mapping..)) DEALLOCATE` guards (mo_aerosol_util.f90:256-257, 278-279).
- The rest of the 113 branch outcomes never taken is compiler-made: argument-descriptor checks on the
  SUBROUTINE statements, size and failure checks of ALLOCATE, reallocation in `mapping = transpose(..)`,
  clean-up at the END of the band routine, and the ALLOCATED guards of `finalize_tegen_scal_factors`.
- Not run: OpenACC code, single precision (`wp` or `rp` = 4 bytes), the Cray branch, the `#ifdef __ICON_ART` use of the tables.
- Not banked: 2-D switch values other than 0 and 1 (vote Q5), CAMS pressures that do not increase downward (vote Q7).
- ecRad's `calc_mapping_from_wavenumber_bands` is not part of the oracle: the matrices are synthetic
  (non-negative, weights of a band sum to 1).

## Votes

Prompt: `scope2/nwp_tegen_aerosol_optics/vote1_questions.md`; codex job 11932103, `vote1_codex_answer.txt`. Q12 was
added after the first build (H1). GLM: shared queue, `glm_A_1.prompt.md`, `glm_A_1.answer.txt`. "changed" = Claude's first pick was A and moved to codex's argument.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| Q1 oracle = verbatim spans + real constant modules + stubs of variables + stand-in ecRad type that hands back the matrix | A | A | A with the span corrected to end at line 88 | A |
| Q2 `get_nbands_*`: not applicable, run in the oracle | A | A | A | A |
| Q3 matmul: bank library and inline result, inline is the port's target | C | C | C | C |
| Q4 builds oracle, r8, cov, chk, inl | A | A | A | A |
| Q5 2-D switches: 0/1 only (A) or also anthro = 2 (B) | A | A | B | A |
| Q6 fixtures of `nwp_aerosol_tegen`, with transition ends, polynomial cap, background, fractional weights | B (changed) | A (says B's extras are already in A) | B | B |
| Q7 fixtures of `vinterp_cams` | A | A | A | A |
| Q8 NaN and 0/0 columns as separate probes, hard limit only | A | A | A | A |
| Q9 NaN prefill, tight and padded layouts, prognostic inputs kept, `tune_dust` without istart | A | A | A with those two clarifications (its "B") | A |
| Q10 numpy mirror as arm census and gate | A | A | A | A |
| Q11 tables from the compiled routine and compared with the Fortran literals | B (changed) | A | B | B |
| Q12 saturation set 1 everywhere, one case with set 2 | A | A | A (in the review, job 11932518) | A |

Three details of stage A were not put to the voters then: the synthetic column recipe with its seeds, the matmul settings and the
record `out_unwritten`. They were voted in stage D (T1, T2).

Stage B. Prompt: `voteB_questions.md` (V1-V13, before the code) and `reviewB_questions.md` (W1-W5, on the draft); codex jobs 11933289
(`voteB_codex_answer.txt`) and 11933384 (`reviewB1_codex_answer.txt`); GLM: `glm_voteB_2.prompt.md`, `glm_voteB_2.answer.txt`.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| V1 module `radiation/icon_tegen_aerosol.py`, ICON's routine names, test `test_icon_tegen_aerosol_oracle.py` | A | A | A | A |
| V2 tables as a block in the module, generated from the Fortran text, tested against the compiled values | A | A | A | A |
| V3 saturation curve from the two public repo helpers, no existing file changed | A | A | A | A |
| V4 2-D switches other than 0 and 1 raise | A | A | A | A |
| V5 `aercl`: A = the kernel returns the climatology of all species, the script applies ICON's choice; B = the kernel takes and returns `aercl` | A | B: a caller could then hook a species to the wrong switch and no test sees it | B: the choice is not tested in the kernel | B |
| V6 NaN pressure in `vinterp_cams`: 0, as ICON's caller sets | A | A | A | A |
| V7 other CAMS level or RRTM band counts raise | A | A | A | A |
| V8 `k850` 1-based | A | A | A | A |
| V9 `zaeq` as five arrays, the form ICON's consumer (sibling port) takes | A | A | A | A |
| V10 one band function with ICON's two arms, matrices (interval, band), ordered loop | A | A | A | A |
| V11 RRTM band limits kept as public constants | A | A | A | A |
| V12 comparison: everything bitwise, exceptions and controls as in `compare_port.py` | A | A | A | A |
| V13 `IconTegenAerosolConfig` with ICON's namelist defaults | A | A | A | A |
| W1 mapping matrix with a wrong number of rows raises | A | A | A | A |
| W2 unknown `itype_satpres` raises also when the curve is not read | A | A | A | A |
| W3 both spectra off: arrays with 0 bands | A | A | A | A |
| W4 ordered sums start from the first term (`seqsum`): A = as it is; B = from 0, so that an all -0.0 column gives +0.0 | A | B: a negative factor times zero gives such terms | B | B |
| W5 `k850` outside 2..nlev: documented domain, no check | A | A | A | A |
| W6 a species axis other than 5 raises (codex finding 2) | A | A | A | A |

Stage C. Prompts: `voteC_questions.md` (C1-C12, before the code), `voteC2_questions.md` (C13-C18, with the code); codex jobs 11934130
(`voteC_codex_answer.txt`) and 11934554 (`voteC2_codex_answer.txt`); GLM: `glm_voteC_1.answer.txt`, `glm_voteC_2.answer.txt`.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| C1 three width fields with the names of the sibling ports, not one per switch | A | A | A | A |
| C2 default 0.01 | A | A | A | A |
| C3 `max_rel`, `min_rel`, `positive_part_rel` as in the table above | A | A | A | A |
| C4 band of the stability floor: 1 % of the range of the term (0.015 K/m), not of the sum of its two parts | A | A | A | A |
| C5 corners of the CAMS interpolation smoothed (A) or exact (B, the ozone port's choice) | A | A | A | A |
| C6 half-width of the arc relative to the thinner adjacent layer | A | A | A | A |
| C7 `k850 = nlev-1` handled by the level index in both forms | A | A | A | A |
| C8 NaN in, NaN out at the default; ICON's treatment at the hard limit | A | A | A | A |
| C9 no new fixtures, every band is populated | A | A | A | A |
| C10 gap table per width field (A) or per switch (B): switches share a field, so one can hide another | B (changed) | A | B | B |
| C11 `tune_dust_abs` and the widths `excluded` in `__param_spec__`: no driver reads the module | A | A | A | A |
| C12 one gradient point per switch, three for the CAMS levels; finite derivatives on the whole bank | A | A | A | A |
| C13 every width at most 1, else ValueError | A | A | A | A |
| C14 gap relative to the column's largest layer value (the shared check has an absolute floor of 1e-12, larger than CAMS gaps in kg/kg), against the all-hard port in the same run, which must be within 1e-12 of ICON | A | A | A | A |
| C15 the gap script isolates a switch by replacing the private `_switch_widths`; "all" runs the unmodified function | A | A | A | A |
| C16 gradient test: derivative finite, not 0, more than 10 % from the hard one; `check_grads` step 1e-4 of a band, tolerances 1e-6 | A | A | A | A |
| C17 NaN probes not in the gap table, tested directly | A | A | A | A |
| C18 the common width 0.01 also for the steep humidity cap (3.0 %, 4.8 % at saturation), recorded | A | A | A | A |

Stage D. D1 to D3 were asked in the second codex and first GLM review (codex job 11937098, `glm_reviewD3.answer.txt`), D4 in the fifth and second
(codex job 11937379, `glm_reviewD4.answer.txt`), T1 to T12 in a vote of their own (codex job 11937598, `glm_voteT.answer.txt`), T13 to T16 in a second one (codex job 11938042, `glm_voteT2.answer.txt`),
T17 in a third after the audit (codex jobs 11938800, with item g 11938828, with item h 11939000; `glm_voteT3.answer.txt`): the numbers in the tests and in the fixtures that no earlier vote had covered. "Measured" = distance from the bound at `34c935a03c`, jobs 11937528 and 11937558.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D1 humidity quotient through `core/smooth.py` `stable_div` (A) or a documented lower temperature limit (B) | A | A | A | A |
| D2 derivative of every state input against finite differences: random relative changes of 1e-6, tolerance 1e-5, case `tegen_101` and `vinterp_21` | A | A, "acceptable but thin" | A | A |
| D3 test of the two INOUT arrays: to 1e-6 relative (A) or exact in the input's dtype (B) | B (changed) | B (asked after the change) | B: a kept slot must come back unchanged | B |
| D4 NaN probe of `tune_dust`: direct test with the values measured from the compiled routine (A) or a 28th banked case (B) | A | A | A | A |
| T1 synthetic columns of the bank: the recipe under "Fixture design", CAMS files with top 5-300 Pa, surface pressure ratio 0.5-1.2 and lognormal mixing ratios, band weights over 1 to 4 intervals, lognormal optical depths; seeds 101-109, 7, 200 + nk, 300 + index, 400 | A | A | A | A |
| T2 `-finline-matmul-limit=1000`; library matmul within 1e-12 of the largest value of the ordered loop (measured: 2 ulp); record `out_unwritten`, prefills 0 and -1 | A | A | A | A |
| T3 gradient points: 0.1 band widths above the lower end (the two `MAX(0, x)`), 0.2 off the tie (the six MIN / MAX), 0.3 arc half-widths off the CAMS level; smooth and hard slope differ there by 100 to 170 % | A | A | A | A |
| T4 gap at width 0.02 more than 1.05 times the gap at 0.01 (measured ratios 1.11 to 2.95) | A | A | A | A |
| T5 CAMS values at most 10 machine epsilons of the column's largest value outside the range (measured 1.1 in float64, 0.8 in float32) | A | A | A | A |
| T6 finite differences of the 13 inputs: seed 3, element changes uniform in -1..1, layer weights uniform in 0.5..1.5 over the largest value (measured deviation at most 7.3e-7, bound 1e-5 of D2) | A | A | A | A |
| T7 CAMS slope at -h, 0 and +h of a level, 1e-6 h on both sides of the ends, relative tolerance 1e-4 (measured 1.2e-6): one inner level (A) or also the first and the last (B; its tolerance is T14) | B (changed) | B: a slope jump where an end arc meets the constant value could pass | A, then B (asked again with T13) | B |
| T8 dry-air test: top layer at 95 K with zero humidity, float32 | A | A | A | A |
| T9 kernels without switches: tolerance 1e-6, JAX's default step, seed 2; dust derivative above 1 (measured 4.995), factor above 5 (measured 5.995) at 17.2 N, 11.5 E | A | A | A | A |
| T10 climatology-only call: mean of the two months to 1e-6, the rest exactly equal with and without the optional arrays | A | A | A | A |
| T11 widths that must be refused: -0.01, 1.01, NaN, True (A), also False (B) | B (changed) | A | B: "false" in a configuration file would read as 0, the hard form | B |
| T12 1800 s limit of the comparison subprocess; imaginary part below 1e-12 = real root in the set-up of one gradient point | A | A | A | A |
| T13 example inputs: 6-level column (interfaces 100 to 1000 hPa, 280 K, 45 N, optical depths 0.1, `k850` = 4); CAMS profile of 21 even levels from 20 to 990 hPa, mixing ratios uniform in 1e-8..5e-8 with seed 1, surface pressure 900 hPa; option tests with 2 such columns at the equator and distinct numbers in distinct slots; dust factor at 0.3 rad N, 0.2 rad E | A | B: with equal optical depths and one northern dust point, swapped species names or `abs(lat)` in the dust factor pass (measured: they do not, see below) | A | A |
| T14 tolerance of the slope test since T7: 1e-4 of the steeper of the two adjacent slopes, absolute, because the slope is 0 outside the end levels (measured 8.6e-7, job 11938031) | A | A | A | A |
| T15 checks without a margin: exact equality of untouched or equal arrays, finite derivatives, optical depths not negative, positions (not payload) of NaN | A | A | A | A |
| T16 controls: the 16 one-place edits of `compare_port.py` and the 32 of `smooth_mutants.py` (35 since T17) | A | B: add the swapped species names as a control | A | A |
| T17 the remaining input numbers, a to g below: as they were (A) or other (B) | B (changed) | B, item d only: the sizes are tried on one side only, so `<` instead of `!=` would pass | A | B |

GLM's two examples under T13 and T16 were measured (job 11938090, `f4d86d7645`): the comparison with the bank, which contains columns with five different optical depths and
dust points from 90 S to 90 N, notices both (swapped names of black carbon and sulphate or of sea salt and dust: all 12 `tegen` cases; `abs(lat)`: `tune_dust_1`, `_03`).
So the example inputs stay. GLM's example under T7 is noticed by the recorded gaps too, at the banked columns that lie on an end level (control "arc at the end levels not tangent"); the
added levels cost nothing.

T17 (list of the audit, completed by codex's search of both test files and `port/`), as put to the vote, except that GLM's four sizes are added in d, the wording of a and g is that of round 8, and h came later:

- a. Weight of the second month: 0.5 in the 2-column option tests; 0 in the 6-level column of the gradient points, i.e. the first month alone.
- b. Climatology-only call with and without the optional arrays: INOUT arrays that must have no effect 0.6 and 0.7, months 0.1 and 0.3.
- c. Dust factor: strength 1 where it must exceed 5, 0.5 where the derivative is taken (the factor is linear in it), 0 and 1 for the NaN latitude and longitude (the
  other coordinate 0.3 rad N, 0.2 rad E).
- d. Refused: 3 for each `i2daero_*` and for `itype_satpres`; 61 CAMS levels; 15 + 14, 16 + 13 and no band counts in RRTM mode, a shortwave mapping matrix with 16 rows, 4 species;
  added: 17 + 14 and 16 + 15 bands, 12 rows, 6 species, with three controls in `smooth_mutants.py`.
- e. Small arrays: 2 x 5 (column sum), 16 x 3 and 14 x 2 (derivative) or 14 x 3 (negative zeros) for the band matrices, uniform in 0..1.
- f. Gradient points: column sum of sea salt (reference pressure) and of black carbon (both stability switches); third layer, 475 hPa, of black carbon (humidity, growth
  cap) and of organics (background); sea salt in the top layer, whose pressure is moved (both tropopause switches); CAMS levels 1, 10 and 21 of 21.
- g. Zero humidity in both example columns, except where a gradient point sets it; INOUT arrays 0.2 + 0.01 i and 0.7 + 0.01 i, i = 0..9 over 2 columns x 5 species, in the
  test that tells them apart; arrays of ones (1 column, 3 levels or bands) in refused calls; the humidity at which the growth polynomial is 0.2 band widths above its cap,
  taken between 0 and 1; the background point placed with the layer values at organics optical depths 0 and 1; weights and tangents of 1 in derivatives of a sum; the
  largest optical depth of each array of the climatology-only call above 0; dust, organics, black carbon and sulphate prognostic, sea salt not, in the test of all state inputs.
- h. Added in round 8, where GLM named it: the arrays with 4 or 6 species, refused before a value is read, hold 0.1. Claude A, GLM A, codex A (job 11939000).

The INOUT arrays of the gradient column hold 0.1 too (T13: every optical depth 0.1).

Choices: every one is in the tables of this section (VOTED). UNASKED: none. The tolerance of the gap comparison (1e-6 relative, floor 1e-12) is that of the shared
`icon_gaps` helper and CLAUDE.md RULE 5.

## Evidence

| claim | job, commit | decisive line |
|---|---|---|
| fixtures written | 11932311, `f67f63b1dc`; `aod550`, `bands_single`, `vinterp_nan_probe` again by 11932640, `1c70056dcd` | `RESULT fixtures 27 cases written to .../fix_oracle` |
| the harness and the bank as committed reproduce | 11932866, `41bba79c4c` | `RESULT compare .../banked vs .../replay_banked: BITWISE (447 arrays)`; `ORACLE_JOB_DONE` |
| `-fdefault-real-8`, coverage, bounds-check builds | 11932866 | three times `RESULT compare .../fix_oracle vs .../fix_r8` (`fix_cov`, `fix_chk`)`: BITWISE (447 arrays)` |
| inlined-matmul build | 11932866 | `BITWISE (447 arrays; allowed to differ and differing: ['out_absorption', 'out_asymmetry', 'out_scattering'])` |
| tables are the Fortran literals | 11932866 | `RESULT tables compiled vs Fortran literals: BITWISE (510 values)` |
| both sides of every limit reached | 11932866 | `RESULT arm census: both sides of all 16 sites reached` |
| ICON's three aborts die with ICON's message, valid twins return | 11932866 | `RESULT [oracle] abort vinterp_61 ...: rc=1 -> DIED WITH ICON'S MESSAGE` and the four others |

Stage B (jobs on the pushed commit named; logs `compare_`, `mutants_`, `tests_`, `nohooks_*_`, `gates_<job>.log`):

| claim | job, commit | decisive line |
|---|---|---|
| hard form bitwise on every banked output | 11933963, `670bd29cfc` | `RESULT port-vs-oracle: 27 cases, 82 arrays, ALL BITWISE` |
| the comparison can fail | 11933964, `670bd29cfc` | `RESULT mutants: ALL 14 SEEN` |
| tests | 11933965, `670bd29cfc` | `16 passed` |
| without glibc hooks, fixed XLA flags | 11933826, `c721fb3ccb` | `zaeq` of the 12 `tegen` cases differs, `max abs 5.33e-15` (`tegen_001`); all else bitwise |
| without hooks, default XLA flags | 11933827, `c721fb3ccb` | `max abs 8.44e-15` (`tegen_011/zaeq`) |
| repository rule checks (list of the brief) | 11933828, `c721fb3ccb` | `3 failed, 15524 passed`: no contract and no parameter spec yet (stage C, item 3), and `exner_potential_temperature`, i.e. `test_no_canonical_formula_reimpl[exner_potential_temperature]`, which the brief lists as failing on main |

Stage C (logs `compare_`, `mutants_`, `gaps_`, `tests_`, `smooth_mutants_`, `gates_`, `collector_<job>.log`):

| claim | job, commit | decisive line |
|---|---|---|
| hard limit still bitwise | 11934826, `35b386c7b7` | `RESULT port-vs-oracle: 27 cases, 82 arrays, ALL BITWISE` |
| the hard comparison can fail | 11934827, `35b386c7b7` | `RESULT mutants: ALL 15 SEEN` |
| gap table measured; un-jitted equals jitted | 11934167, `9e8fd4e0f6`, repeated by 11934828, `35b386c7b7`: `TABLE_IDENTICAL` | `RESULT all-hard port with XLA's functions: within 1.6e-14 of compiled ICON (relative)`; `RESULT un-jitted equals jitted: BITWISE (14 cases, all switches)` |
| both test files | 11934829, `35b386c7b7` | `84 passed` |
| the tests of the smooth default can fail | 11934809, `35b386c7b7` | `RESULT smooth mutants: 17 of 17 seen as recorded` |
| repository rule checks (list of the brief) | 11934831, `35b386c7b7` | `1 failed, 15528 passed`: only `test_no_canonical_formula_reimpl[exner_potential_temperature]`, which fails on main `5aee8e3658` too (job 11932207) |
| parameter collector (`tests/unit/test_param_collector.py`) | 11934830, `35b386c7b7` | `3 failed, 33 passed`: the three come from the branch's old base (they fail on main `5aee8e3658`, job 11932207) and are green on newer main (fixed before `fce314a316`); merged with main `fce314a316` this branch passes them (stage D) |

Stage D, all on `422d09f5f3` unless another commit is named; later commits change only this file, wording in the module's docstring and contract,
one docstring of `fixtures.py` and, by vote T17, four refused sizes in two tests of the first test file with three controls; the jobs on the last commit are named in the pull request:

| claim | job | decisive line |
|---|---|---|
| hard limit bitwise | 11937743 | `RESULT port-vs-oracle: 27 cases, 82 arrays, ALL BITWISE` |
| the hard comparison can fail | 11937744 | `RESULT mutants: ALL 16 SEEN` |
| gap table reproduced; un-jitted equals jitted | 11937746 | `TABLE_IDENTICAL`; `RESULT un-jitted equals jitted: BITWISE (14 cases, all switches)` |
| both test files | 11937748 | `121 passed` |
| the tests of the smooth default can fail | 11937690 | `RESULT smooth mutants: 32 of 32 seen as recorded` |
| hard limit with XLA's functions and default flags | 11937751 | `zaeq` `max abs 8.44e-15` (`tegen_011`), `aerosol` and `aercl` 1 ulp, `tunefac` 20 ulp (`tune_dust_1`); tables, bands, CAMS, column sum `BITWISE` |
| repository rule checks (list of the brief) | 11937749 | `1 failed, 15528 passed`: only `test_no_canonical_formula_reimpl[exner_potential_temperature]`, which fails on main `fce314a316` too (job 11937524) |
| parameter collector on the branch | 11937753 | `3 failed, 33 passed`, from the branch's old base |
| branch merged with main `fce314a316`: parameter collector, `tests/test_no_bare_latent_heat.py`, parameter specs, contracts, both test files | 11937625, `30020a2ef0` merged | `3851 passed, 3209 skipped` |
| NaN latitude and longitude in the compiled `tune_dust` | 11937371, `1969e404eb` | `RESULT NaN at the same places: True  largest difference elsewhere: 0.0` (strength 0 and 1) |
| distance of the tests from their bounds | 11937528, 11937558, `34c935a03c`; 11938031, `f4d86d7645` | numbers in the vote table T1 to T14 |
| the same set on `af4b00a75f` | 11938114 to 11938120; by the audit 11938336 to 11938339 | the same lines (`27 cases, 82 arrays, ALL BITWISE`; `ALL 16 SEEN`; `TABLE_IDENTICAL`; `121 passed`; `1 failed, 15528 passed`) |
| the tests do not depend on numpy's AVX-512 loops | 11938340, `af4b00a75f` | `INDICATOR np.log10(float32 2.24) = 0.350248`; `121 passed` |
| the whole set on `9c935449ae`; later commits change only this file | 11938902 to 11938908; oracle, controls and bank 11938910; without AVX-512 loops 11938909; controls of the tests 11938913 | `27 cases, 82 arrays, ALL BITWISE`; `ALL 16 SEEN`; `TABLE_IDENTICAL`; `121 passed` (twice); `1 failed, 15528 passed`; `zaeq` `max abs 8.44e-15`; `3 failed, 33 passed`; `BITWISE (447 arrays)`, `ORACLE_JOB_DONE`; `35 of 35 seen as recorded` |
| "bound kept" in the switch table: at the default width and for finite operands the smooth MIN and MAX do not cross ICON's limits even by rounding, because the band adds at most about 1 % of the limit and the rounding error of that term is far below half a unit in the last place of the limit | 11938953, `9c935449ae` | for each of the six with a band around a tie, 4,000,000 random points in each of three distances from the join where rounding could matter: `crossed at 0 of 4000000`, in float64 and in float32; the positive part of the two `MAX(0, x)` is a product of factors that are not negative |
| "no layer turns negative" in the switch table: follows from a stratosphere factor of at most 1 | 11938744, `af4b00a75f` | top layer of each of the five types at 400,001 pressures around the upper end of the tropopause transition: `negative at 0 of 400001`, in float64 and in float32 |
| branch merged with main `edd1b29aca`: the same tests as for `fce314a316` above | 11939119, `eada6fc3a3` merged | `3859 passed, 3211 skipped` |

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_tegen_aerosol_optics/oracle_<job>.log`. 24 of the banked files were
written on node g205 (job 11932311), the three replaced ones on g209 (11932640); jobs 11932765 (g020) and 11932866 (g055)
reproduced all of them bitwise. Banked data: 27 files, 799,855 bytes.

## Review record

Round 1, commit `e189cdf41f`. codex (job 11932518, `reviewA1_codex_answer.txt`): **FIX**, eight findings, all right, all
about gates or wording; no banked number was wrong. It confirmed the argument forwarding, the species and
`zaeq` order, the matrix orientation, the MIN/MAX operand order, the NaN counts and the row decisions.

| finding | change |
|---|---|
| 1 an infinite `aercl` value would pass | infinite or NaN errors now stop the job |
| 2 the inlined-matmul exemption covered every case | only arrays that have an `*_inline` twin may differ |
| 3 recorded ecRad arguments unchecked; no case with different longwave and shortwave g-point flags | counts, calls, `use_bands` and the four wavenumber arrays are compared with what the case implies; `bands_single` mixes the flags |
| 4 NaN probes only printed | NaN counts are compared with the prediction; `out_unwritten` marks slots ICON leaves alone |
| 5 the census counts humidity only with the anthropogenic switch on | intended; now said |
| 6 the CAMS mirror used `np.interp` | it uses ICON's interval rule and operand order and now equals ICON exactly |
| 7 the order-sensitive column of `aod550` was not | small terms raised to 4e-13, asserted in `fixtures.py` |
| 8 UNCOVERED left out two kinds of compiler-made branches | named |

Round 2, commit `e7a9fabd75`. codex (job 11932850, `reviewA2_codex_answer.txt`): **FIX**, six findings, all right; no
banked number was wrong and none changed. Closed at `41bba79c4c`: the unwritten slots of the CAMS probe are compared with
ICON's IF conditions slot by slot; infinite values stop the probes too, and their `aerosol` and `aercl` patterns
are checked; the library matmul must agree with the loop to 1e-12; three wordings (ALLOCATED guards, provenance of the
banked files, open votes) corrected.

Round 3, commit `168cef2b87`. codex (job 11932881, `reviewA3_codex_answer.txt`): **SHIP**, all round-2 findings closed, three
wording NITs, corrected in the next commit (text only).

GLM, one review together with its votes (`glm_A_1.answer.txt`; it saw excerpts of the source, the wrapper, the mirror and
`process()`, and these translation rules): **FIX**, eight findings. One is adopted, one is a NIT left as it is, six do not hold:

| finding | measured |
|---|---|
| 1 `oracle_bands` reads `tegen_scal_factors`, ICON fills `tegen_scal_factors_mod` | ICON copies `_mod` into it (mo_aerosol_util.f90:284-287, outside the excerpt); the banked inline result equals the ordered loop bitwise |
| 2 G10 guard false because `c4les` is about 241 K | `c4les` is 35.86 K (`tables.npz`); coldest banked temperature 195.2 K |
| 3 a wrong band count is banked as prefill | `run_bands` stops unless ICON's counts equal the expected ones (`run_oracle.py:155-157`) |
| 4 which CAMS branch fired is not checked | the mirror picks the branch by ICON's conditions and equals ICON exactly (`mirror within 0.0e+00`); the census counts both sides and 6 + 6 ties |
| 5 NaN handling of the two `MAX(0, x)` is an accident of operand order | adopted: said above the MIN/MAX table |
| 6 the padding check is not in `process()` | it is in `unlay` (`run_oracle.py:88-91`), which every column routine returns through |
| 7 (NIT) probe NaNs are compared as counts | positions are held bitwise by the replay of the bank |
| 8 the set-2 coefficients are not banked | `const_c1es_ifs`, `const_c3les_ifs`, `const_c4les_ifs` in `tables.npz` |

No code changed after GLM's review, so it was not asked again (brief: one check of the harness at the end of stage A).

Stage B, round 1, commit `03c4de658d`. codex (job 11933384, `reviewB1_codex_answer.txt`): **FIX**, six findings:

| finding | change |
|---|---|
| 1 in single precision ICON rounds the literals before folding `0.015/19330`, the port after: 1 unit in the last place of a float32 | not a defect of the claim, which is for float64 (single precision is UNCOVERED); the docstring now says so |
| 2 a monthly array with 4 species silently turns sulphate into dust | measured: JAX clamps the index (job 11933767, `[3. 7.]`); adopted: ValueError, tested (W6) |
| 3 NaN reverse derivative at `k850 = nlev-1` (0/0 behind the MAX) | measured: 1 of 20 temperature derivatives is NaN in that probe column, 0 in the control column (job 11933767); forward value unchanged; belongs to the differentiable default: item 2 of stage C in HANDOFF |
| 4 `--mutants` without `--libm` would count differences that exist without the change | adopted: refused unless the unchanged port is bitwise under the same settings |
| 5, 6 (NIT) docstring: dust factor is 1 at the default `tune_dust_abs = 0`; humidity can also reduce (factor 0.5 in dry air) | reworded |

Round 2, commit `c721fb3ccb` (both INOUT arrays, sums from zero, species check). codex (job 11933830, `reviewB2_codex_answer.txt`): **SHIP**, all
six points closed; one NIT (the docstring did not say that the band product matches ICON's inlined matmul), corrected in `670bd29cfc`, which
changes only that docstring.

GLM voted (V1-W6 above). Its review of the hard form as of `670bd29cfc` (`glm_reviewB_3.prompt.md`, `glm_reviewB_3.answer.txt`, answered during
stage C): **FIX**, "one eager check or an explicit note suffices" for finding 1; it found the species orders, operand order, INOUT
arrays, branch precedence, tables and controls consistent.

| finding | answer |
|---|---|
| 1 (RISK) a `k850` outside 2..nlev is not refused and picks another level | the documented domain without a check is vote W5 (3 of 3); the docstring now says that other values are not checked and pick a wrong level |
| 2 (NIT) case `tables` compares `rdv`, `1 - rdv` and the melting point only as read with coefficient set 2 | no change: the banked cases with humidity use set 1 (`tegen_001`, `_011`, `_101`, `_111`, `_edges_111`) and set 2 (`tegen_satpres2`) and are bitwise |
| 3 (NIT) the dust box holds only for longitudes from -pi to pi | adopted: said in the docstring; ICON's formula |
| 4 (NIT) the comment on the humidity polynomial is inverted | does not hold: the polynomial is 5 in dry and 0.19 in saturated air, the optical depth is multiplied by 1/MIN(2, polynomial), so it is the inverse of the growth factor, as the comment says |

Stage C, check of the smooth code together with votes C13-C18, commit `727ea32e75`. codex (job 11934554, `voteC2_codex_answer.txt`): **FIX**, no sign or
join error and no vacuous gradient test; five findings, none changes a number:

| finding | answer |
|---|---|
| 1 (called BUG) the arc's width takes the thinner of two layers of the CAMS file, so the derivative with respect to the file's pressures jumps where the two are equal | true and kept: the file's pressures are input data, not model state (RULE 5, out of scope), and the pick is what C6 voted. The jump is `(s2 - s1) w / 8` at the level, 0.13 % of the slope difference (arithmetic). The derivative with respect to the model's pressure and surface pressure has no jump |
| 2 (RISK) two float32 CAMS pressures one unit apart near 600 hPa can coincide after scaling: division by 0 | no fix: with 21 to 137 levels from the top to the surface, levels 0.004 Pa apart near 600 hPa do not occur (thinnest layer of the bank: 0.67 Pa), and ICON divides by the same difference. The docstring now asks for increasing pressures after the scaling |
| 3 (NIT) "within the range of the file's column" holds for the rescaled values | reworded |
| 4 (NIT) the end value holds only beyond the arc at the first and last level | reworded |
| 5 (NIT) a NaN humidity has no effect when humidity is not used | reworded: a NaN gives NaN where it is used |

GLM (`glm_voteC_2.prompt.md`, `glm_voteC_2.answer.txt`): **OK**, joins, sides, bounds and the arc checked; four remarks:

| finding | answer |
|---|---|
| 1 (RISK) two equal pressures in the CAMS file: finite value, NaN derivative | outside the documented domain (strictly increasing), as codex finding 2 |
| 2 (NIT) `smooth_gaps.py` leaves the port's `_switch_widths` replaced | no change: it is a script, the process ends there |
| 3 (NIT) the latitude terms are limits, not only selections | reworded |
| 4 (NIT) the gradient points repeat constants of the port | no change: a point outside its band fails the 10 % check, as GLM says |

### Stage D: the whole branch (`git diff origin/main...HEAD`)

Round 1, `21ae98b384`. codex (job 11936184, `reviewD1_codex_answer.txt`): **FIX**, six findings, no discrepancy in the hard form:

| finding | answer |
|---|---|
| 1 (BUG) float32 derivatives are NaN in a very cold, dry layer when humidity is used | measured (job 11936204): NaN at 90, 95 and 97 K, finite from 100 K, values finite throughout. No model column is that cold, but the cure costs nothing: the quotient goes through `stable_div`, whose value is `x / y`; the hard form stays bitwise |
| 2, 4 (RISK) a `stop_gradient` on `aerosol` or on the rescaling factor of `vinterp_cams` passes every test | true: `test_derivative_with_respect_to_every_state_input`, 13 inputs against finite differences |
| 3 (RISK) `aerosol` and `aercl` both hold NaN where ICON leaves a slot alone, so the bank cannot tell which of them the port returns | true: `test_each_inout_array_keeps_its_own_values`, distinct finite values |
| 5 (RISK) "keeps the column mass" can be read as a conservative interpolation | true, it is pointwise: docstring of `vinterp_cams` and the paragraph under the translation rules reworded |
| 6 (NIT) rule G8 still gave the NaN derivative that stage C removed | corrected |

Round 2, `74b6ec550c`. codex (job 11937098, `reviewD2_codex_answer.txt`): **FIX**, the six answers hold; one gap and three wordings:

| finding | answer |
|---|---|
| 1 (RISK) the INOUT test leaves out the case without any prognostic species, the only one usable in this repo, and its tolerance hides a cast to float32 | true: case added, comparison exact in the input's dtype |
| 2 (NIT) at 95 K the squared saturation pressure is a subnormal float32, not below the range | reworded |
| 3 (NIT) `tegen_edges_111` column 37 lies just above the tie of the stability cap | reworded |
| 4 (NIT) this file described the tests and later commits of stage C | brought up to date |

Round 3, `cf040d663f`. codex (job 11937133, `reviewD3_codex_answer.txt`): **FIX**, the four answers hold; no discrepancy in the equations or joins:

| finding | answer |
|---|---|
| 1 (RISK) no test calls `nwp_aerosol_tegen` without the INOUT arrays, the documented climatology-only call | true: `test_climatology_needs_neither_options_nor_inout_arrays` |
| 2 (RISK) no test sees another default of `tune_dust_abs`, the comparison always sets it | true: `test_options_default_to_icons_namelist`, all five options and the factor without a config |
| 3 (NIT) the clean column of `vinterp_nan_probe` is not in the derivative test | statement narrowed |
| 4 (NIT) `verdicts.txt` did not exist yet | reworded |

Round 4, `bdf9b91e5a`. codex (job 11937298, `reviewD4_codex_answer.txt`): **FIX**, the four answers hold, no discrepancy in the equations. Asked to name every edit of
the port that all tests would pass, it named four; each now has a test and a control:

| finding | answer |
|---|---|
| 1 (RISK) `scattering` and `asymmetry` swapped in the result type: the comparison took the values by position | it takes them by name; 16th control of `compare_port.py` |
| 2, 3 (RISK) another default configuration in the signature of one function | `test_options_default_to_icons_namelist` compares the default argument of all three functions with `IconTegenAerosolConfig()` |
| 4 (RISK) a positive width replaced by 0.01 | `test_gap_grows_with_the_width`, every switch at 0.01 and 0.02; the switch-to-field table is pinned in `test_default_widths` |
| 5 (NIT) the header of the test file repeated "the whole bank" | reworded |

GLM, round 1 (`reviewD3_glm_prompt.txt`, `glm_reviewD3.answer.txt`), on the port and the smooth tests of `cf040d663f`: **FIX**. It found the hard form, the
species orders, the arc (algebra of value and slope at both ends), the bounds and the derivatives right:

| finding | answer |
|---|---|
| 1 (RISK) the two MINs of `tune_dust` have the same form in ICON, so gfortran must give them the same operand order, the port has opposite ones | does not hold: the object code has `minsd 1.0, lat**4` and `minsd lon**4, 1.0` (`banked/minmax_sites.txt`, first two sites), and the compiled routine returns 1 for a NaN latitude and NaN for a NaN longitude, as the port does (job 11937371, library of the bank). Its measured values are now a test |
| 2 (RISK) no banked case may have `tune_dust_abs` above 0 | three cases, 0, 1 and 0.3, 132 points each, bitwise |
| 3 (NIT) the 10 % check of the gradient test is empty for the first and last CAMS level, where the hard slope is 0 | no change: there the requirement is a slope that is not 0, which the hard form fails |

Round 5, `34c935a03c`. codex (job 11937379, `reviewD5_codex_answer.txt`): **SHIP**; all answers hold, the operand orders of `tune_dust` confirmed. GLM, round 2
(`reviewG2_prompt.txt`, `glm_reviewD4.answer.txt`): **SHIP**, no finding; it withdrew its finding on `tune_dust`. codex's two NITs, both true:

| finding | answer |
|---|---|
| 1 (NIT) `k850` was called the 850-hPa level; ICON takes the highest level less than 1457.235199 m above ground, another level over a mountain | docstring, contract and open item 2 reworded; the fixtures follow ICON's rule |
| 2 (NIT) open item 2 did not say that ICON cuts the date to the full hour before it computes `time_weight` | added there and in the docstring |

After round 5, before the last one: the vote T1 to T12, the refused width `False` (T11), the end levels in the slope test with a control of their own (T7), the conditions of "bitwise" wherever it is claimed (module, routine table, this
file), the full name of the failing rule check. The port's code did not change.

Round 6, `f4d86d7645`. codex (job 11937991, `reviewD6_codex_answer.txt`): **FIX**, no numerical or derivative defect; GLM's request was withdrawn unsent:

| finding | answer |
|---|---|
| 1 (RISK) seed 1 of the CAMS profile of the gradient points is in no vote | true: vote T13 (example inputs); the audit found a few more, vote T17 |
| 2 (RISK) the end levels of T7 brought another tolerance, absolute instead of relative, without a vote | true: vote T14, measured anew |
| 3 (NIT) "bitwise" ignores sign and payload of a NaN | said in the docstring, above and in the pull request; T15 |
| 4 (NIT) the pull request text says "un-jitted equals jitted" without its scope | 14 `tegen` and `vinterp` cases without the NaN probes, layer optical depths and CAMS values, at the default widths; said there |

Round 7, `af4b00a75f`. codex (job 11938121, `reviewD7_codex_answer.txt`): **SHIP**, the four answers hold, no unvoted tolerance, bound or seed; GLM (`reviewG4_prompt.txt`,
`glm_reviewD7.answer.txt`): **SHIP**. Remarks on wording only, first left open so that the reviewed commit stayed the head, corrected after the audit:

| finding | answer |
|---|---|
| codex 1 (NIT) "five different optical depths per column" (votes T13, T16): one column is all 0, two species are equal in one edge case | true, reworded; the measurement (job 11938090) stands |
| codex 2 (NIT) the contract shortens the height in `k850` to 1457 m; a level at 1457.1 m counts for ICON | true: 1457.235199 m in contract and docstring; `fixtures.py` names its constant instead |
| codex 3 (NIT) S1: the slope is 0 beyond the first and last level only outside the arc there | true, reworded |
| codex 4 (NIT) CAMS values stay within the range of the file's column up to rounding only | true: docstrings and switch table. The other bounds are not crossed at the default width (evidence of stage D, job 11938953) |
| codex 5 (NIT) jobs on the head not finished when it looked | they gave the same lines (table above) |
| GLM 1, 2 (NIT) pull request text: the difference in ordinary use was measured on one CPU type; SHIP named before it was given | the first said there; the second was true when the pull request was opened |

Audit of `af4b00a75f` (independent, stage E): no defect in the port, the oracle, the smooth default, the tests or the bank. It asked for the corrections of round 7, for a vote on
the test inputs that no vote named (T17), and for this record; and that the row "MIN/MAX order" point to the table above it. The pull request said that
the difference from ICON is stored; stored is the difference from the port's own exact form, which in that run is within 1.6e-14 of ICON (job 11938337).

Round 8, `9c935449ae`, on these corrections. codex (job 11938911, `reviewD8_codex_answer.txt`): **SHIP**; GLM (`reviewG5_prompt.txt`, `glm_reviewD8.answer.txt`): **SHIP**. Both
found the points of the audit settled and nothing changed that a program computes. Remarks on wording:

| finding | answer |
|---|---|
| codex 1 (NIT) T17 a: the two months differ at the background point | true, reworded |
| codex 2 (NIT) T17 g: it is not the root of the growth polynomial itself | true, reworded |
| codex 3 (NIT) "the other bounds hold exactly": the scan of job 11938744 shows no crossing at its points, not a guarantee | true, and that scan was coarse at the join, the only place where rounding could matter: measured there (job 11938953), with the reason, and said for the default width only |
| codex 4, 5 (NIT) pull request text: "without NaN inputs" (the INOUT slots hold NaN), "one test extension earlier" (two) | the first corrected there, the second replaced by a new run (round 9) |
| GLM 1 (NIT) pull request text: the three controls and the second test are not named | corrected there |
| GLM 2 (NIT) the 0.1 in the refused arrays with 4 or 6 species is in no vote | true: T17 h |

Round 9, `eada6fc3a3`, this file only. codex (job 11939118, `reviewD9_codex_answer.txt`): **SHIP**; GLM (`reviewG6_prompt.txt`, `glm_reviewD9.answer.txt`): **FIX**, the remarks of
round 8 settled except for one sentence of the pull request:

| finding | answer |
|---|---|
| codex 1 (NIT), GLM 1 (BUG) the pull request text still said "one test extension earlier" of the run merged with main | replaced by a run of the branch as it is now, merged with the main of the day (job 11939119) |
| GLM 2 (RISK) with the first scan its evidence for "no layer turns negative" had gone too | true: row of its own in the evidence of stage D |
| GLM 3 (NIT) the pull request text gives one commit for the jobs and for the verdicts | they are the same: the whole set runs on the last commit as well, and the pull request names those jobs |

Round 10 covers these answers, in this file only, and is on the commit that holds this sentence; its two verdicts are named in the pull request and in `verdicts.txt`, because a record here would be a new commit.

Open remarks: none. Remarks that led to no change, with the reason, are marked "no change", "no fix", "does not hold" or "true and kept" in the tables above.

## OPEN FOR COORDINATOR

1. Which optical-depth switches the port must accept when it is wired: with the prognostic 2-D aerosol
   not ported (vote W7), only the combination 000 is reachable in this repo. The kernel's other
   seven combinations are ported and bitwise on the bank.
2. ICON's three set-up inputs are plain inputs of the kernel; whoever wires it needs them, other branches port or bank parts of them.
   `pref_aerdis`: `mo_nwp_phy_init.f90:804-822`, from the orography. `k850`: `:1367-1387`, the highest level less than 1457.235199 m
   above ground, at least 2; over a mountain this is not the level at 850 hPa. `time_weight` and the two months: `get_time_intp_weights`
   (`mo_nwp_aerosol.f90:1128-1153`) sets minutes and seconds of the date to 0 before it calls the calendar module; without
   that the climatology of 12:30 differs from ICON's.

## HANDOFF

Branch `feat/icon2-nwp_tegen_aerosol_optics`, pull request 3087 against main; stages A to D done, records corrected after the first audit (no arithmetic changed; vote T17 added four refused sizes to two tests).
Next is the second audit of that difference, on the head named in `verdicts.txt`. Harness last changed at `41bba79c4c` (one docstring of `fixtures.py` after that), bank at `6beae44a73`, smooth default and gap table at `727ea32e75`; stage D changed the derivative of the humidity quotient, tests and wording.
Open votes: none.

In `scope2/nwp_tegen_aerosol_optics/`: `oracle.sh` reruns the oracle (about two minutes); `verify.sh rules` checks the pushed head out in the job tree and
submits the comparison, its controls, the gap table, both test files and the repository rule checks; `port/smooth_mutants.py` runs in a throwaway tree
(about 15 minutes). `port/smooth_gaps.py` rewrites the gap table; needed again after any change of a smooth form or width.
`verdicts.txt` there names the head on which both reviewers answered SHIP, and both answers.

The branch does not have the rule check `tests/test_no_bare_latent_heat.py`, new on main since 2026-12-24; merged with main it is green (evidence of stage D, job 11939119).
