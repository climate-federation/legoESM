# ICON ecRad interface kernels (NWP) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_ecrad_interface_kernels`. ICON release-2026.10-public `7de853356c`, files
`src/atm_phy_nwp/mo_nwp_ecrad_utilities.f90` (14 routines) and
`src/atm_phy_nwp/mo_nwp_ecrad_prep_aerosol.f90` (4 routines). This is the arithmetic ICON's NWP
physics wraps around the ecRad radiation solver: half-level temperature, cloud-fraction threshold and
effective radii, gas inputs with tanh profiles for CH4 and N2O, the McICA seed, the conversion of
ecRad's fluxes to transmissivities and diffuse fractions, a 3-D diffuse correction under low cloud,
and the Tegen aerosol band mixing.

**Status: stages A (compiled oracle), B (hard-form JAX port), C (smooth default, tests, records) and D (review by codex and
GLM, pull request 3085) are done; the first independent audit asked for corrections of this file, made in the commit after 3a08ab6ac1.**
Read `## HANDOFF` at the end first.

The port is `packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_ecrad_interface.py`, the comparison
`port/compare_port.py`, the smoothing gaps `port/smooth_gaps.py`, the tests
`tests/atmosphere/test_icon_ecrad_interface_oracle.py` and `tests/atmosphere/test_icon_ecrad_interface_smooth.py`.
Nothing in the model uses the port: it is not wired.

## What the oracle is

- ICON's two files are compiled **whole and unmodified** (file sha256 pinned in `extract.py`) with
  gfortran 10.2.0 `-O0 -ffp-contract=off -cpp -D__ECRAD`. The radiation kind `rp` is double, as in
  ICON's default configure (`configure.ac:541-553`: single-precision ecRad only together with a
  single-precision model).
- **ecRad is never compiled or called** (coordinator note in `SCOUT.json`; ICON's ecRad fork,
  gitlink `4037ea67`, is not on disk). `stubs.f90` gives ecRad's derived types as storage with call
  counters, under ecRad's component names so ICON's code compiles unchanged.
- Real modules besides the two files: ICON `mo_kind`, `mo_granules_kind`, `mo_granules_phys`,
  `mo_physical_constants`, `mo_impl_constants(_grf)`, `mo_radiation_config`,
  `mo_nwp_tuning_config`; fortran-support `f15d8eb5` `mo_iconlib_kind`, `mo_io_units`; iconmath
  `a66ba16b` `mo_math_constants`, `mo_math_types` (both checkouts at ICON's gitlinks, checked by the
  job).
- `oracle_wrapper.f90` has one BIND(C) entry per PUBLIC ICON routine that is to be ported (the two PUBLIC
  routines classed not applicable have none) and **no arithmetic**. The six
  PRIVATE routines are exercised through their only callers (vote B1).
- `extract.py` copies ICON line spans byte for byte (sha256 printed, `banked/extract_manifest.txt`):
  ICON's own declarations in `mo_ecrad.f90`, the namelist defaults, the caller-side expression for
  `fact_reffc`, the Tegen DATA statements. No ICON number or expression is typed by hand.
- Three builds: `oracle`, `r8` (`+ -fdefault-real-8`, control), `cov` (`+ --coverage`). All three give
  bitwise equal outputs on every case.
- Job file: `scripts/cluster/icon_physics/build_run_ecrad_interface_oracle.sbatch`. Build output:
  `/burg-archive/glab/users/pg2328/_icon2_build/nwp_ecrad_interface_kernels/out_<job id>/`.

## Scope: routine table (vote A1, R1-R4)

`docs/icon_port/schemes/nwp_ecrad_interface_kernels.json` has the same 18 rows; the 13 "port" rows are ported.

| routine (file:line) | decision | in the oracle |
|---|---|---|
| `ecrad_check_input_fields` (utilities:87) | not applicable - debug-only check that aborts the run (`ecrad_check_input`, default `.FALSE.`); no model arithmetic | no |
| `ecrad_set_single_level` (:135) | port | entry `oracle_single_level` |
| `ecrad_set_thermodynamics` (:212) | port | `oracle_thermodynamics` |
| `ecrad_set_clouds` (:302) | port | `oracle_clouds` |
| `ecrad_set_gas` (:611) | port | `oracle_gas` |
| `ecrad_store_fluxes` (:800) | port | `oracle_store_fluxes` |
| `transmissivity_in_band` (:990, PRIVATE) | port | through `ecrad_store_fluxes` |
| `add_3D_diffuse_rad` (:1039) | port | `oracle_add_3d_diffuse_rad` |
| `create_rdm_seed_in_time` (:1135, PRIVATE) | port | through `ecrad_set_single_level` |
| `create_rdm_seed` (:1176, PRIVATE) | port | through `ecrad_set_single_level` |
| `reff_crystal` (:1199, PRIVATE) | port | through `ecrad_set_clouds` |
| `reff_droplet` (:1222, PRIVATE) | port | through `ecrad_set_clouds` |
| `gas_profile` (:1254, PRIVATE) | port | through `ecrad_set_gas` |
| `get_indices_rad_subblock` (:1348) | not applicable - framework (sub-block loop indices) | no |
| `nwp_ecrad_prep_aerosol_constant` (prep_aerosol:52) | not applicable - framework: fills ecRad storage with a constant (zero in both of ICON's calls, `mo_nwp_ecrad_interface.f90:423`, `:1288`) | no |
| `nwp_ecrad_prep_aerosol_tegen` (:137) | port | `oracle_aerosol_tegen` |
| `nwp_ecrad_prep_aerosol_td` (:255) | not applicable - framework copies; its debug-only clamp `ssa_sw = MIN(ssa_sw, 1)` (:311-320) is not ported | no |
| `nwp_ecrad_prep_aerosol_CAMS` (:328) | not applicable - framework: copies 11 tracers | no |

"port" means: translated in stage B under ICON's routine name in lower case (vote B1-Q2). No repo helper replaces one of
them (measurements under "Search before build").

### What belongs to ecRad and is outside the oracle

ICON calls these ecRad procedures from the ported routines; the oracle records the call and nothing else:
`set_overlap_param` (count, and the decorrelation-length array ICON computed), `calc_saturation_wrt_liquid`
(count), `ecrad_set_gas_units` (count), `put` / `put_well_mixed` (unit code, well-mixed flag, values
per gas), `out_of_physical_bounds` (always `.FALSE.`, vote B3). The NIR/VIS/PAR band weights
(`get_sw_weights`) and the fluxes ecRad returns are plain inputs.

### Search before build (RULE 4)

Searched `packages/atmosphere/legoesm/atmosphere/physics` (`*.py`) for
`mo_nwp_ecrad|ecrad_utilities|trsolall|lwflxall|difrad_3d|ecrad_set_|prep_aerosol|add_3D_diffuse`: 0 hits;
`vpp_|gas_profile|tanh` in `radiation/`: 0 hits. No ICON-side ecRad interface exists in the repo.
Related code of the IFS lineage, measured on the banked fixtures before anything was written (`port/measure_reuse.py`,
job 11922876 on commit a7def42551); vote B1-Q13: port the three pieces that differ literally, reuse `nint`:

| repo helper | against | result |
|---|---|---|
| `radiation/ecrad_ifs/lane.py::half_level_temperature` | `ecrad_set_thermodynamics` | interior levels: 49, 41, 48 of 180 values differ by 1 ulp (cases default, reff_coupled, thresholds); top level up to 1.3e-2 relative (another formula) |
| `turbulence/icon_turb_transfer.py::nint` | `NINT` | 17 tie probes and 24 banked seeds equal: REUSED |
| `ifs_interface.py::_nint` | `NINT` | equal too, but a private name of another module |
| `core/smooth.py::smooth_round(x, 0)`, `jnp.round` | `NINT` | wrong at +-0.49999999999999994; wrong on 8 of 17 probes and 4 of 24 seeds |
| `microphysics/icon_effective_radius.py` RRTM branch | `reff_droplet`, `reff_crystal` | liquid: 50 of 127 and 48 of 129 cloudy cells differ, up to 8 ulp; ice: 86 of 127 and 77 of 129, up to 5.8e-7 relative; clear cells keep the caller's radius where ICON writes 2 um / 4 um |
| `ifs_interface.py::_weighted_band_sum`, then one division | `transmissivity_in_band` | 2 to 5 of 8 to 10 lit columns differ by 1 to 2 ulp per band group |

Reused as they are: `icon_switches` (`fmax_gf10`, `fmin_gf10`, `if_`, `nonzero`, `Switches`), `core.smooth` (`max_rel`,
`min_rel`, `max_c1`, `positive_part_rel`, `stable_div`), `constants.R_d_icon`, `g_icon`, `rho_water`. What stage A had read off
the code:

- interior half-level temperature: `radiation/ecrad_ifs/lane.py::half_level_temperature` multiplies by a
  reciprocal where ICON divides (`mo_nwp_ecrad_utilities.f90:253-256`); top and surface differ (ICON
  extrapolates both).
- `NINT`: `radiation/ecrad_ifs/ifs_interface.py::_nint` (halves away from zero); the seed constants differ
  (ICON `rad2deg * 100`, IFS 6000).
- effective radii: `microphysics/icon_effective_radius.py` RRTM branch (`ncn + eps`, `exp(c2 log x)`)
  against ICON's `reff_droplet` / `reff_crystal` (`x**(1/3)`, `x**0.216` through `pow`).
- band-weighted sums: `ifs_interface.py::_weighted_band_sum` has no division by `cosmu0` inside the loop.
- harness: structure reused from `../aes_tmx/extract.py`, `../sso_cosmo/shims/`,
  `build_run_tmx_oracle.sbatch`; there is no shared harness library, each oracle directory carries its own
  `run_oracle.py` (repo convention).

## Harness rules

| id | what | how |
|---|---|---|
| O1 | the two scheme files | compiled whole, sha256 pinned (`extract.py`), `-D__ECRAD`; the job also requires the ICON clone at `7de853356c` with clean `src` |
| O2 | ICON numbers and expressions that live in other files | sha-checked line spans `#include`d: `mo_ecrad.f90:109-156,160-176` (band-weight arrays, `t_opt_ptrs`, hydrometeor list and indices), `mo_radiation_nml.f90:280-287,295-300,305-306,309,318`, `mo_nwp_tuning_nml.f90:570`, `mo_nwp_ecrad_init.f90:333`, `mo_nwp_ecrad_interface.f90:202` (`fact_reffc`), `mo_aerosol_util.f90:43-50,111-177` (Tegen tables) |
| O3 | ecRad types | `stubs.f90` `mo_ecrad`: storage and call counters; harness codes gas index 1..11 (h2o, co2, o3, n2o, co, ch4, o2, cfc11, cfc12, hcfc22, ccl4), unit 1 = mass mixing ratio, 2 = volume mixing ratio, 0 = never put. These are NOT ecRad's enumerator values (ICON passes them through) |
| O4 | framework modules | `stubs.f90`: `mo_exception` (`finish` counts instead of aborting, `message` counts), `mo_fortran_tools` / `fortran_support` (as the library without OpenACC), `mtime` (three integers), `mo_atm_phy_nwp_config`, `mo_bc_greenhouse_gases`, `mo_parallel_config`, `mo_grid_config`, `mo_scm_nml`, `mo_aerosol_util` (table storage, band counts) |
| O5 | untouched storage | the wrapper pre-fills with the sentinel `-7.77e33` every REAL array it hands to ICON for output, and the seed array with `-777777777` (stored in each file as `set_sentinel` / `set_isentinel`); a NaN or Inf in an output therefore always comes from ICON arithmetic. Two INOUT paths cannot be pre-filled and enter with values: `cosmu0` of `ecrad_store_fluxes` (returned as `out_store_fluxes_cosmu0`) and the four fields of `add_3D_diffuse_rad` (they enter with the results of `ecrad_store_fluxes`). The per-gas unit codes, put counts and well-mixed flags are not sentinel-filled: they start at 0 (unit code 0 = never put), while the mixing ratio of a gas that was never put keeps the sentinel |
| O6 | POINTER arguments | associated exactly when ICON's caller associates them (`mo_nwp_ecrad_interface.f90:308-349`, graupel only if `iqg > 0`), NULL otherwise: a branch that read a field its caller does not supply would crash the run |
| O7 | index range | always the whole array (`i_startidx = 1`, `i_endidx = ncol`); sub-block bookkeeping is framework |
| O8 | settings | ICON's defaults are read back from the compiled spans (`oracle_defaults`); switches whose defaults live in files the harness does not compile are typed in `run_oracle.py::defaults` with file:line (`icpl_rad_reff = 0`, general optics off, `l_scm_mode` off, `iqg = 0`, `l_3d_rad_fluxes` off) |

## Translation rules and their audit record

Source: `mo_nwp_ecrad_utilities.f90` unless noted. Every rule is claimed for real(8) state, gfortran 10.2 -O0, ascending
pressure. Evidence for all of them: job 11932181 (commit 574e61c4e3) and job 11932338 (commit af5aa10cd0, with the smooth
default in the code and its widths set to 0): `RESULT port-vs-oracle: 23 cases, 40 kernel runs, 0 subnormal-only cells, ALL
BITWISE`. The column "mutant" names the changed operation that the comparison was shown to catch, in that kernel and in no
other (same jobs, `RESULT mutants: ALL CAUGHT`).

**What "bitwise" means here**: all widths 0, double precision, glibc's `exp`, `log`, `tanh`, `cos`, `pow` in place of JAX's and
`XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`. Measured without them (job 11937533, hard form, node g011): with JAX's
own functions and default XLA flags the port differs from ICON by at most 2.65e-15 relative and 16 ulp (both in the 3-D correction of `bands_own`); seeds, unit
codes and flags are equal, NaN sit in the same places, and the kernels `single_level` and `store_fluxes` stay bitwise. With the fixed flags and
JAX's functions only the CH4 and N2O profiles differ (at most 2.67e-15, 20 ulp). The default form differs from ICON by the gaps under "RULE 5 switches".

| id | Fortran pattern | JAX emission | known failure conditions | mutant |
|---|---|---|---|---|
| E1 | `x**(1.0_wp / 3.0_wp)` (:1243), `ziwc**0.216_wp` (:1212) | `_pow` hook (`jnp.power`; glibc `pow` in the comparison), exponent `1.0 / 3.0` | without the hook XLA's `pow` differs from glibc in the last bits | `pow`: `exp(y log x)` |
| E2 | `fact_reffc = (3.0e-9_wp / (4.0_wp * pi * rhoh2o))**(1.0_wp / 3.0_wp)` (`mo_nwp_ecrad_interface.f90:202`) | argument of `ecrad_set_clouds`, default `ICON_FACT_REFFC`, the same expression in Python floats: equal to gfortran's folded value, `0x1.0431a07375752p-14` | none | test against the banked value |
| E3 | `(1._wp - zcloud(jc))**2` (:1111) | `clear * clear` | none | - |
| E4 | `NINT(lon * 108000000._wp + (lat * rad2deg * 100._wp))` (:1187) | `icon_turb_transfer.nint(...)` cast to int32; `rad2deg = 180 / pi` | in single precision the sum (up to 3.4e8 near lon = +-pi) is rounded to multiples of up to 32, i.e. 0.32 degrees of latitude | `nint`: `jnp.round` |
| E5 | 24 `MIN` / `MAX` sites | `fmin_gf10(a, b)` = `a < b ? a : b`, `fmax_gf10` likewise, with the operand order of each site read from the disassembly of the oracle object (`port/minmax_sites.py`, job 11922877), table below | matters only for a NaN operand or signed zeros; observed by a fixture at the two sites of `reff_droplet` only (UNCOVERED list) | - |
| E6 | `TANH`, `LOG`, `EXP`, `COS` | hooks `_tanh`, `_log`, `_exp`, `_cos` | as E1 | - |
| E7 | `liwcfac = 1000.0_wp / clc * pres / temp / rd` (:498, :528) | the same order; `rd` from the traced constants, `clc` replaced by 1 where ICON does not divide | a literal divisor would be folded to a reciprocal by XLA | `clouds`: `1000 * pres / clc` |
| E8 | half-level temperature (:253-269) | the same order; surface and top extrapolated, the top one from the new level 2 | equal pressure on two levels divides by 0, as in ICON | `thermodynamics`: `/ ph / (p1 - p0)` |
| E9 | `DO jk = 2, nlev` recursion on `zcloud` (:1088-1103) | overlap factors as whole arrays, `lax.scan` over levels for `zcloud` only | none | `add_3d`: `c + (z - c z)` |
| E10 | `tr_wgt = tr_wgt + weights(jband) * tr_band(bands(jband), jc) / cosmu0(jc)` (:1022-1023) | the quotient through `stable_div`; Python loop over the static (band, weight) pairs in ICON's order; band indices rebased to 0; `cosmu0` replaced by 1 on dark columns | none | `store_fluxes`: `w * (tr / mu)` |
| E11 | Tegen sums (`mo_nwp_ecrad_prep_aerosol.f90:181-244`) | five terms left to right, SW rows after the LW rows of the table, divisions unguarded | 0 / 0 at zero optical depth, as ICON | `tegen`: `1 / (1 + abs / sca)` |
| E12 | `SELECT CASE (irad_*)` (:651-780) | static table `_GAS_SOURCES`; an unknown value raises `ValueError` (ICON: `finish`) | none | `gas`: `zx_m - zx_d * tanh` |
| E13 | storage ICON leaves unwritten | `None`, or no key for a gas; the comparison requires the sentinel there and nowhere else | a caller that wants ICON's INOUT behaviour must keep its own old values | - |
| E14 | `lat_scm * pi / 180.` (:173-174, :377-378) | `x * math.pi / 180.0` in Python floats | none | - |
| E15 | strict `>` tests (:414, :461, :497, :527, :1091, :1110) | strict `>`, one comparison `clc > clc_min` for :414, :497 and :527. Exact ties in the fixtures (job 11938254): :527 (16 cells), :1091 (2 cells) and :1110 (1 column) in `thresholds`, :461 (3 cells) in `general_reff2`; none at :414 and :497 (UNCOVERED list). The lines :896, :933 and :1021 are `IF (cosmu0mask(jc))` / `IF (mask(jc))`: the mask is an input here as in ICON, whose caller sets it by `cosmu0 > 0` (`mo_nwp_ecrad_interface.f90:367`); `fixtures.py` does the same, with a tie `cosmu0 = 0` in `thresholds` | none | - |
| E16 | list with a repeated type and ICON's own radii (:483-493: the last index wins) | only the last occurrence is returned, earlier ones are `None` | unreachable in ICON; found by codex in review B1, unit test only | - |
| E17 | copies (surface fields, H2O, O3, full levels, LW fluxes) | the input array itself | none | `single_level`: the two direct albedos swapped |

Operand order per site. `fmin_gf10(a, b)` returns `b` whenever `a < b` is false, so also when either operand is NaN
(written `fmin` / `fmax` below):

| site | ICON | port |
|---|---|---|
| :1243 | `MAX(rmin, MIN(rmax, x))` droplets | `fmax(rmin, fmin(rmax, x))`: NaN x gives NaN |
| :1212 | `MAX(rmin, MIN(rmax, x))` crystals | `fmax(fmin(rmax, x), rmin)`: NaN x gives rmin |
| :474 | `MAX(MIN(reff, hi), lo)` general optics | `fmax(fmin(reff, hi), lo)` |
| :552, :553 | the same, plain optics | `fmax(lo, fmin(reff, hi))` |
| :580 | `MIN(fraction, 1)` | `fmin(1, fraction)` |
| :971-973 | `1 - MIN(1, d / MAX(t, EPSILON))` | `fmin(1, d / fmax(t, eps))` |
| :1092 | `MAX(clc, zcloud)` | `fmax(clc, zcloud)` |
| :1099 | `MIN(EXP(.), up / MAX(epsi, clc))` | `fmin(exp, up / fmax(clc, epsi))` |
| :1113-1115 | `MIN(1, fr + corr)` | `fmin(fr + corr, 1)` |
| :1117 | `MIN(total, tr + corr * sw / mu)` | `fmin(tr + corr * sw / mu, total)` |

What the fixtures show about ICON's behaviour (each line checked on the banked files of job 11922689):

- `cosmu0` is `INTENT(INOUT)` in `ecrad_store_fluxes` but comes back unchanged (`out_store_fluxes_cosmu0`
  equals `in_cosmu0`).
- Dark columns (mask false): all transmissivities 0 and all three diffuse fractions exactly 1
  (`default`: 4 dark columns, `fr_nir` there `[1. 1. 1. 1.]`).
- `q_liq`, `q_ice` are the grid-mean inputs unchanged; only the effective radius uses the in-cloud factor.
- With ICON's own formulas (`icpl_reff = 0`) and a positive droplet number, `clc <= clc_min` gives the lower
  clamps: liquid radius 2 um, ice radius 4 um (water content 0; `thresholds` column 0). With droplet number 0
  the liquid radius there is NaN (`edge_acdnc_zero`); with external radii the cloud cover plays no role.
- With external radii (`icpl_reff > 0`) the ice clamp is 5-99 um, with ICON's own formula 4-99 um.
- General optics with external radii (`icpl_reff > 0`, :423-478): a large hydrometeor (rain, snow, graupel)
  above `qcrit_rad = 5e-5` sets the cloud fraction to 1 regardless of cloud cover; below it its mixing ratio
  is set to 0. General optics with ICON's own radii (`icpl_reff = 0`, :480-518) ignores large hydrometeors
  altogether (`general_reff0`: 192 unwritten mixing-ratio values, the snow slab).
- Gases at ICON's defaults: H2O as mass mixing ratio profile; CO2, O2, CFC11, CFC12 well mixed volume mixing
  ratios; CH4, N2O tanh profiles (volume); O3 = 0 (`irad_o3 = 0`); HCFC22 and CCl4 always 0; CO never put.
- Tegen: LW optical depth from absorption only, LW `ssa = g = 0`.

## Fixture design (votes A1 F1-F5, A2 G1-G4, G8, G9)

23 cases (20 from stage A, three `bands_*` added in stage C), 12 columns x 16 levels unless noted, 16 LW + 14 SW bands (RRTMG counts of ICON's default gas
model). `fixtures.py` builds the inputs with numpy `default_rng` seeds 1..20 for the cases of stage A and 21, 22, 23 for
`bands_own`, `bands_external`, `bands_general` (votes G8 and V1; numpy 2.4.3, a version `banked/manifest.txt` records).
Each `banked/<case>.npz` holds only the inputs its kernels read (`in_*`), every
setting (`set_*`, ICON's defaults read back from the compiled oracle), and the outputs
(`out_<kernel>_*`). Kernel names: `single_level`, `thermodynamics`, `clouds`, `gas`, `store_fluxes`,
`add_3d` (run on the outputs of `store_fluxes`, as in ICON), `tegen`.

| case | kernels | what differs from ICON's defaults |
|---|---|---|
| `default` | all 7 | nothing; date (21, 12:00); Tegen with ICON's own tables |
| `reff_coupled` | all but tegen | `icpl_reff = 1`, `lcalculate_fsd`, `ecrad_check_input`, `l_3d_rad_fluxes`, decorrelation 416 m (pole) / 2899 m (equator); radii exactly at and one ulp beside each clamp; cloud cover one ulp above 1 |
| `general_reff0` | clouds | general cloud optics, list (cloud, ice, snow), ICON's own radii: the snow slab stays unwritten |
| `general_reff2` | clouds | general optics, `icpl_reff = 2`, list (cloud, ice, snow, rain, graupel); `q == qcrit_rad` ties; cloud cover one ulp above 1 passes through (no `ecrad_check_input`) |
| `general_reff2_nograupel` | clouds, 4 columns | as above without graupel; graupel pointers NULL |
| `scm` | single_level, clouds | `l_scm_mode`, `lon_scm = 14.12`, `lat_scm = 52.21` degrees |
| `thresholds` | thermodynamics, clouds, store_fluxes, add_3d | one tie per column, see below |
| `tegen_synthetic` | tegen, 4 columns | synthetic band table |
| `gas_external`, `gas_zero`, `gas_file`, `gas_const`, `gas_o3_7`, `gas_o3_9`, `gas_o3_79`, `gas_o3_97`, `gas_o3_scm`, `gas_invalid` | gas, 4 columns | together every selector value of every `irad_*` switch; `gas_invalid` (all 99) counts 8 `finish` calls and leaves the eight gases unwritten |
| `bands_own` | clouds, store_fluxes, add_3d, 13 columns | nothing; one column per switch site inside its smoothing band (names `BAND_OWN_SITES`), all sunlight direct so that the 3-D correction shows bit by bit |
| `bands_external` | clouds, 5 columns | `icpl_reff = 1`, `ecrad_check_input`; the four external radius clamps and the cloud-cover clamp |
| `bands_general` | clouds, 3 columns | general optics, `icpl_reff = 2`, five types; snow, rain, graupel just above `qcrit_rad` |
| `edge_acdnc_zero` | clouds, 4 columns | droplet number 0 with and without water, and 1e-310 |
| `edge_tegen_zero` | tegen, 4 columns | a column without aerosol, a column with stratospheric background only, an SW band without scattering |

Ties in `thresholds` (column index, 0-based): cloud cover equal to `clc_min` (0), one ulp above (1),
overcast (2); `cosmu0` = -0.2, 0, 1e-12 (0-2), 0.05 (3) and one ulp above (4), where column 3 is a twin of
column 4 in pressure, temperature and cloud cover, so both have the same non-zero 3-D correction and only
column 4 may change; `pres / pres(nlev)` = 75000 / 100000 exactly (4); zero cloud above and below a cloudy
layer (5); thin layers with `clc(jk-1) / clc(jk)` below `EXP(-dz / 2000)` (6); no VIS/PAR surface flux, so
the `EPSILON` floor acts (7); all direct (8); direct larger than total (9); total below `EPSILON` (10); all
diffuse with low cloud, so both caps of `add_3D_diffuse_rad` act (11). Dark columns carry non-zero fluxes
there, to show that the mask and not the flux gives the zeros. Seed ties (`default`, `reff_coupled`,
columns 0-3): `lon = +-3 * 2**-9` and `+-2**-9` with `lat = 0` give `NINT` arguments +-632812.5 and
+-210937.5.

Data from outside the two files (vote F3): NIR/VIS/PAR band indices and weights are SYNTHETIC (they mimic
the layout of 14 RRTMG bands, the numbers are invented); the Tegen table in `default` is ICON's own
(`mo_aerosol_util.f90:111-177`, the RRTM gas-model table), in `tegen_synthetic` and `edge_tegen_zero` it is
synthetic; greenhouse-gas file values, droplet number, external effective radii and the ecRad fluxes are
synthetic.

Non-finite outputs are allowed only in `edge_*` cases; any other case with one fails the job (vote F4).
`edge_acdnc_zero`: droplet number 0 with water gives the upper clamp 32 um (+Inf through `MIN`), 0 / 0
gives NaN (32 values), 1e-310 overflows to the upper clamp. `edge_tegen_zero`: 0 / 0 in `ssa_sw` and `g_sw`
where the optical depth is 0, and `ssa = 0`, `g = NaN` in the band without scattering (the numerator of `g`
carries the scattering factor too, so `x / 0` with `x != 0` cannot occur for inputs >= 0).

Banked size: 845,183 bytes in 23 `.npz` files. The 20 files of stage A are unchanged byte for byte; the three `bands_*`
files come from job 11932090 (same `lib_oracle` sha256, recorded in `banked/manifest.txt`).

## Evidence

All jobs ran `build_run_ecrad_interface_oracle.sbatch` on the pinned job tree; logs in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_ecrad_interface_kernels/oracle_<job>.log`.

| job | commit | decisive lines |
|---|---|---|
| 11922639 | 54f2dfcada | first build: `RESULT compare 19 cases 1455 arrays: BITWISE` (r8 and cov), `ORACLE_JOB_DONE` |
| 11922646 | 0a19d60fdc | inputs pruned per kernel: `RESULT compare 19 cases 1125 arrays: BITWISE` twice |
| 11922661 | 385886d599 | after review round 1: `RESULT compare 20 cases 1198 arrays: BITWISE` twice; census `thresholds` `'add3d_changed_cols': [4, 5, 6, 7, 8, 9, 10], 'add3d_cosmu0_le_005_cols': [0, 1, 2, 3]` |
| 11922689 | 7a89dc2902 | after review round 2, **source of the banked files**: `built oracle: f34753359293b51a`, `RESULT fixtures 20 cases written` (three builds), `== control: oracle vs -fdefault-real-8` / `RESULT compare 20 cases 1198 arrays: BITWISE`, `== control: oracle vs --coverage build` / `RESULT compare 20 cases 1198 arrays: BITWISE`, `RESULT coverage mo_nwp_ecrad_utilities: 334 lines executed, 31 lines never executed, 46 lines with an untaken branch`, `fixture bytes: 773202 in 20 files`, `ORACLE_JOB_DONE` |
| 11932090 | e6727e4047 | three in-band cases added: r8 and coverage builds `RESULT compare 23 cases 1396 arrays: BITWISE`; the gate against the 20 files banked then failed as it must (`20 vs 23 case files`); source of `bands_*.npz` |
| 11932180 | 574e61c4e3 | all 23 files banked: three times `RESULT compare 23 cases 1396 arrays: BITWISE` (r8, coverage build, banked files), `ORACLE_JOB_DONE`; coverage unchanged (334 lines executed, 31 never) |

Census (`banked/census.txt`, MIN and MAX are branch-free in the binary so gcov cannot show which side a
clamp took): liquid radius at the 2 um clamp in 9 of the 11 clouds cases (not in `edge_acdnc_zero`, `bands_general`) and at
32 um in 9 of 11 (not in `default`, `bands_general`); ice at 4 um (own formula), 5 um (external radii) and 99 um (8 of 11); `reff_coupled` has 2 cloud-cover inputs above 1 and no
fraction above 1 (`'clc_in_gt1': 2, 'frac_gt1': 0`), `general_reff2` passes them through
(`'frac_gt1': 2`); diffuse fractions exactly 0 and exactly 1 both occur; in `thresholds` the cap at 1 acts
in each band (`'add3d_nir_at_cap1': 1, 'add3d_vis_at_cap1': 2, 'add3d_par_at_cap1': 3`) and the cap at the
total once (`'add3d_trsol_at_total': 1`).

## UNCOVERED (job 11922689, `banked/coverage.txt`)

Never executed, by decision (not applicable routines): `mo_nwp_ecrad_utilities.f90:87-126`
(`ecrad_check_input_fields`), `:1348-1384` (`get_indices_rad_subblock`);
`mo_nwp_ecrad_prep_aerosol.f90:52-126` (`_constant`), `:255-323` (`_td`), `:328-352` (`_CAMS`).

In the routines to be ported:

| line | what | why |
|---|---|---|
| utilities:547 (and the true side of :546) | `finish('effective radius fields not associated')` | error exit |
| :290, :584, :858 (true side) | `IF (is_bad) CALL finish(...)` after ecRad's `out_of_physical_bounds` | the stand-in never returns `.TRUE.` (vote B3); the check itself is ecRad code |
| :1009 (false side of :1006) | `transmissivity_in_band` without the `nbands` argument | dead in ICON: its only caller always passes `nbands` |
| :505, :510 (false side) | general optics, own radii, hydrometeor list without cloud water / cloud ice | unreachable in ICON: the list always starts with both (`mo_nwp_ecrad_init.f90:193,203`; vote G4) |
| :455 (default of the SELECT) | hydrometeor list entry outside 1..5 | unreachable: the list is built from the five named indices |
| prep_aerosol:181, :204 (false side) | `IF (ecrad_conf%do_lw)`, `IF (ecrad_conf%do_sw)` | unreachable in ICON: both set `.TRUE.` unconditionally (`mo_nwp_ecrad_init.f90:301,303`; vote G3) |
| utilities:168-170 | `#ifdef _OPENACC` `finish` in the SCM branch | not compiled (no OpenACC) |

The other "untaken branch" lines of `coverage.txt` are compiler-generated, not source branches: the
entry lines of routines with assumed-shape or OPTIONAL arguments (:135-136, :212, :302-304, :611,
:800-805, :990, :1040-1041, :1254; prep_aerosol:138) and ALLOCATE / DEALLOCATE / automatic deallocation
(:171, :200, :203, :375, :747, :753, :769, :775, :789).

Not observable in the fixtures (no NaN or signed-zero tie reaches them): the operand order of every MIN /
MAX site except the two of `reff_droplet` (rule E5), that is of 22 of the 24 sites (vote B1-Q10: the order is taken from the
disassembly, not tested). Measured by 15 swaps of the order, one after the other, sites that share a line of the port together (job 11938091): `RESULT operand orders: 2 of 24
sites observed by the fixtures`.
Not in the fixtures: the tie `clc == clc_min` with general cloud optics (:414, :497; job 11938254); the port has one comparison for all three
lines, and the tie is fixtured at :527.
Exercised by a plain unit test but not by the oracle (unreachable in ICON): `do_lw` / `do_sw` false, a hydrometeor list
without cloud water or without cloud ice, a repeated type, an unknown type (`ValueError`). Not ported: `transmissivity_in_band` without
`nbands` (:1009). Not exercised: index sub-ranges (rule O7), single-precision ecRad (`__SINGLE_PRECISION_ECRAD`), OpenACC.

## RULE 5 switches

Widths: fields of `IconEcradInterfaceConfig`, 0.01 each; `ICON_ECRAD_INTERFACE_HARD_LIMIT` sets all to 0. w = width, s = scale.
Forms: `ramp` = `step_rel(x - threshold, |x| + |threshold|, w)`, 0 at and below the threshold; `max_rel` / `min_rel`: band
|a - b| < w (|a| + |b|) / 2; `pos` = `positive_part_rel(x, s, w)`, never above `max(x, 0)`.
"Gap" = largest cell-wise |soft - hard| / |hard| on the column built for that site, only that width on (job 11932339, commit
af5aa10cd0, stored in `tests/atmosphere/icon_ecrad_interface_smooth_gaps.json` under `sites`; the same file holds the gap of
every fixture column per width and with all defaults on, without the `edge_*` cases). It is the gap at the positions of vote V2, not the
largest one inside the band. For the one-sided forms the largest is 4/27 of the width times s, reached a third of the way into the band:
1.4815e-3 s (job 11938254: `largest gap 1.4815e-03 at 0.00333`; as a fraction of a value under a cap at 1, 1.4864e-3). "At most 1.49e-3" in the table is this bound.

| site (ICON line) | ICON form | smooth form | width | gap | invariant |
|---|---|---|---|---|---|
| `own/clc_min` (:414, :497, :527) | `clc > clc_min`: fraction and water factor, else 0 | ramp x value | comparison | fraction 0.997 (at most 1e-6 absolute), liquid radius 0.80, ice radius 0.72 | kept |
| `general/snow_qcrit`, `rain_qcrit`, `graupel_qcrit` (:461) | `q > qcrit_rad`: fraction 1, else mixing ratio 0 | ramp blend | comparison | fraction 0.499, mixing ratio 0.997 | fraction <= 1 kept |
| `own/pres_frac` (:1091) | `pres / pres(nlev) > 0.75`: level takes part | ramp blend of zcloud | comparison | 1.12 of the 3-D correction | kept |
| `own/liq_max`, `liq_min`, `ice_max`, `ice_min` (:1243, :1212) | radius clamps, own formulas | `max_rel(min_rel(x, hi), lo)` | limiter | 2.26e-3 | radii inside the clamps |
| `external/liq_max`, `liq_min`, `ice_max`, `ice_min` (:474, :552-553) | radius clamps, external radii | the same | limiter | 2.26e-3 | radii inside the clamps |
| `external/check_input` (:580) | `MIN(fraction, 1)` (debug switch) | `1 - pos(1 - x)`, s = 1 | positive part | 1.48e-3 | never above 1, exactly 1 from x = 1 on |
| `own/direct_total` (:971-973) | `1 - MIN(1, d / t)` | `pos(1 - d / t)`, s = 1 | positive part | 0.25 (1.25e-3 absolute, at most 1.49e-3 inside the band) | in [0, 1] |
| `own/eps_floor` (:971-973) | `MAX(t, EPSILON)` | `max_rel` | limiter | 1.60e-3 | - |
| `own/ccmax` (:1092) | `MAX(clc, zcloud)` | `max_c1(zcloud, clc)`, band 0.01 of cloud cover | positive part | 4.62e-3 of the 3-D correction | never above the hard maximum: zcloud <= 1 |
| `own/clc_floor` (:1099) | `MAX(epsi, clc)` | `max_rel` | limiter | 2.05e-4 of a correction of order 1e-20 | - |
| `own/alpha` (:1099) | `MIN(EXP(.), ratio)` | `min_rel` | limiter | 1.03e-3 of the 3-D correction | alpha in [0, 1] |
| `own/cap_one` (:1113-1115) | `MIN(1, fr + corr)` | `1 - pos(1 - x)`, s = 1 | positive part | 1.26e-3, also with correction 0 (fraction 0.995 gives 0.99625, job 11933338); at most 1.49e-3 inside the band | never above 1 |
| `own/cap_total` (:1117) | `MIN(total, x)` | `total - pos(total - x)`, s = total | positive part | 1.26e-3, at most 1.49e-3 inside the band | diffuse <= total. The band has no width at total = 0: exactly there (no surface sunlight in a sunlit column) ICON's kink stays, the derivative is that of the uncapped branch |

Largest gap over all fixture columns, relative to the array maximum: comparison 1.0 (`general_reff2` column 1: rain, snow,
graupel one ulp above `qcrit_rad`), limiter 2.5e-3 (`reff_coupled` column 0: radii exactly at a clamp), positive part 1.5e-3.

Three tests per site: hard limit bitwise (the `bands_*` cases in the comparison), recorded gap
(`test_gap_per_switch_site_is_the_recorded_one`), `check_grads` at the default with a derivative that is not zero and changes
when that width is set to 0 (`test_gradient_through_each_switch`).

Not switches, but handled for the derivative; the value is unchanged (votes C1-D13, D15): `x**(1/3)` and `x**0.216` at x = 0
(infinite slope) return derivative 0; droplet number 0 with cloud water returns 32 um with derivative 0 to every argument
(vote C3; the derivatives to land, glacier and `fact_reffc` were still NaN until stage D, job 11933338); ratios with
possibly tiny denominators use `stable_div`.
Ported exactly because they do not depend on model state (vote C1-D16): `cosmu0 > 0` (mask), `cosmu0 > 0.05`, the `irad_*` and
hydrometeor-list dispatch, the integer seed.

## Votes (author Claude / GLM / codex; majority wins)

Vote A1 (before the build). Questions: `.../scope2/nwp_ecrad_interface_kernels/vote_A1_questions.md`;
codex answer `vote_A1_codex.out` (job 11922618).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| R1 `ecrad_check_input_fields`: a) not applicable, b) port as flags | a | a | a | a |
| R2 `get_indices_rad_subblock`: a) not applicable, b) port | a | a | a | a |
| R3 `prep_aerosol_constant`, `_CAMS`: a) not applicable, b) port | a | a | a | a |
| R4 `prep_aerosol_td`: a) not applicable, clamp named as not ported, b) port with fixture | a | a | b | a |
| B1 compile: a) whole files, PRIVATE routines through callers, b) spans, c) both | a | a | a | a |
| B2 a) shims for `mo_exception` etc., b) real fortran-support library | a | a | a | a |
| B3 `out_of_physical_bounds`: a) always false, finish lines UNCOVERED, b) settable flag | a | a | b | a |
| B4 defaults and `fact_reffc`: a) sha-checked `#include` spans, b) typed in Python | a | a | a | a |
| F1 pre-fill: a) finite sentinel, b) NaN, c) zero | a | a | a | a |
| F2 12 x 16, full index range, < 2 MB: a) yes, b) larger | a | b (add a partial-range case) | a | a |
| F3 outside data: a) all synthetic, b) Tegen tables from ICON's DATA statements + one synthetic | a | b | b | b |
| F4 non-finite edge inputs: a) separate `edge_*` cases, b) not banked | a | a | a | a |
| F5 explicit threshold ties: a) yes, b) no | a | a | a | a |

Vote A2 (detail decisions made while building). Questions: `vote_A2_questions.md`; codex answer
`vote_A2_codex.out` (job 11922693).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| G1 the list of 20 cases | a | a | a | accepted |
| G2 the synthetic input ranges | a | a | a | accepted |
| G3 Tegen `do_lw` / `do_sw` false: a) UNCOVERED (unreachable), b) add cases | a | a | a | a |
| G4 hydrometeor list without cloud water / ice: a) UNCOVERED (unreachable), b) add a case | a | a | a | a |
| G5 switch defaults from files not compiled: a) typed with citations, b) more spans | a | a | a | a |
| G6 harness gas / unit codes and integer sentinel | a | a | a | accepted |
| G7 pointers associated as ICON's caller does: a) yes, b) always | a | a | a | a |
| G8 numpy 2.4.3 `default_rng`, bitwise reproduction gate | a | a | a | accepted |
| G9 Tegen on all columns of its case: a) all, b) 4 + count | a | a | a | a |
| G10 file layout | a | a | a | accepted |

Vote A3 (decisions that had been taken without a vote, put to one at the end of the stage). Questions:
`vote_A3_questions.md`; codex answer `vote_A3_codex.out` (job 11922833).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| H1 error exit utilities:546-547 (external radii not associated): a) UNCOVERED, the returning stand-in `finish` would run into a NULL dereference, b) fixture it with a jumping `finish` | a | a | a | a |
| H2 default of the hydrometeor SELECT (:455): a) UNCOVERED, unreachable in ICON, b) add a case | a | a | a | a |
| H3 each case file banks only the inputs its kernels read: a) yes, b) all generated inputs | a | a | a | a |
| H4 job gates added during review (fresh output directory; failing `git status`, comparison exit status, missing gcov report, unreproduced banked files fail the job): a) accept, b) other | a | a | a | a |

Vote B1 (before the port was written). Questions: `vote_B1_questions.md`; codex `vote_B1_codex.out` (job 11922901), GLM
`glm_B1_answers.txt`.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| Q1 module: a) `radiation/ecrad_ifs/icon_interface.py`, b) `radiation/icon_ecrad_interface.py` | b | b | b | b |
| Q2 names: a) ICON's, lower case, b) with prefix | a | a | a | a |
| Q3 outputs: a) dicts with ecRad's component names, b) NamedTuples | a | a | a | a |
| Q4 unwritten storage: a) `None` / no key, b) NaN, c) old storage passed through, d) zeros | a | c | a | a |
| Q5 layout: a) column, level, band, b) ecRad's | a | a | a | a |
| Q6 a) `_exp` ... `_pow` hooks, b) `core.transcendentals` | a | a | a | a |
| Q7 `NINT`: a) `icon_turb_transfer.nint`, b) `smooth_round`, c) copy, d) private `_nint` | a | a | a | a |
| Q8 `fact_reffc`: a) argument only, b) argument plus tested constant | b | b | b | b |
| Q9 `edge_*` cases: a) reproduce the NaN pattern, b) not compared | a | a | a | a |
| Q10 unobservable operand orders: a) from the disassembly, listed UNCOVERED, b) NaN fixtures, c) one order. (The question said 23 sites; `reff_droplet` holds two of the 24, so it is 22.) | a | a | a | a |
| Q11 divisor on discarded columns: a) replaced by 1, b) plain division | a | b | a | a |
| Q12 inputs ICON stops on: a) `ValueError`, b) fall through | a | a | a | a |
| Q13 a) port the three pieces literally, b) reuse repo helpers, not bitwise | a | a | a | a |
| Q14 settings: a) one config with ICON's defaults plus traced dividing constants, b) keywords | a | a | a | a |
| Q15 `EPSILON`: a) of the array's dtype, b) 2.22e-16 | a | a | a | a |
| Q16 `gas_invalid`: a) each selector alone must raise, b) skip | a | a | a | a |
| Q17 mutants: a) in the test plus one source edit per kernel, b) in-process only, c) one | a | a | a | a |
| Q18 unreachable static branches: a) port, UNCOVERED, unit test, b) `ValueError` | a | a | a | a |

Vote C1 (before the smooth default was written). Questions: `vote_C1_questions.md`; codex `vote_C1_codex.out` (job 11931990),
GLM `glm_C1_answers.txt`.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D1 gas output: a) arrays plus static `ecrad_gas_units`, b) mixed dict | a | a | a | a |
| D2 date: a) day, hour, minute, b) datetime | a | a | a | a |
| D3 widths: a) the three in use, b) all five of the family | a | a | a | a |
| D4 `clc > clc_min`: a) relative 0.01, b) absolute 1e-9 | a | b | a | a |
| D5 `q > qcrit_rad`: a) relative 0.01, b) absolute 1e-9 | a | a | a | a |
| D6 `pres / pres(nlev) > 0.75`: a) smooth, b) hard | a | a | a | a |
| D7 radius clamps: a) `max_rel` / `min_rel`, b) positive-part form | a | b | a | a |
| D8 caps at 1: a) one-sided, b) `min_rel` | a | a | a | a |
| D9 diffuse fraction: a) positive part, b) `min_rel` | a | a | a | a |
| D10 cap at the total: a) one-sided, b) `min_rel` | a | a | a | a |
| D11 `MAX(clc, zcloud)`: a) one-sided, b) `max_rel` | a | a | a | a |
| D12 overlap factor: a) `min_rel` / `max_rel`, b) positive-part forms | a | a | a | a |
| D13 powers at 0: a) mask exact zeros only, value unchanged, b) mask x <= 0 | a | a | a | a |
| D14 droplet number 0, zero aerosol: a) ICON's NaN, outside the domain, b) invented value | a | a | a | a |
| D15 a) `stable_div`, b) plain division | a | a | a | a |
| D16 state-independent selections exact: a) yes, b) no | a | a | a | a |
| D17 a) three in-band oracle cases, b) only the 20 cases | a | a | a | a |
| D18 gap table: a) per width, all-default and per site, b) all-default only | a | a | a | a |
| D19 parameter spec: a) all excluded with reasons, b) two tier-2 parameters | a | a | a | a |

Vote C2 (details met while writing the smooth default). Questions: `vote_C2_questions.md`; codex `vote_C2_codex.out` (job
11932908), GLM `vote_C2_glm_answer.txt`.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| E1 droplet number 0 with cloud water (radius argument +Inf): a) capped at twice the clamp before smoothing, so 32 um as ICON, b) NaN | a | a | a | a |
| E2 negative cloud ice: a) the derivative mask is x <= 0, value 4 um as ICON, b) NaN | a | a | a | a |
| E3 the one-operation mutants: a) in memory inside `compare_port.py`, part of the test suite, b) in a throwaway worktree (as Q17 said) | a | a | a | a |
| E4 gap per site: a) relative to ICON's value cell by cell, b) relative to the array maximum | a | a | a | a |

Vote D (D1, D2: choices of stage B that had been taken from ICON and the repo without a vote; D3 to D5: met in stage D; codex in `review_D1_codex.out`, job
11933436; GLM in `vote_D_glm_answer.txt`; D3 in `vote_D3_codex.out`, job 11934129, and
`vote_D3_glm_answer.txt`; D4 in `vote_D4_codex.out`, job 11934170, and `vote_D4_glm_answer.txt`; D5 in
`vote_D5_codex.out`, job 11937340, and `vote_D5_glm_answer.txt`).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| D1 `icpl_reff` other than 0, 1, 2: a) `ValueError`, as ICON's namelist check stops (`mo_nwp_phy_nml.f90:486`), b) accepted | a | a | a | a |
| D2 band weights: a) static (0-based indices, weights) pairs as in `ifs_interface.py`, b) dense vector over all bands | a | a | a | a |
| D3 single precision, forward mode, droplet number in (0, 1e-14) per m^3: tangent can be NaN (measured at 2e-32 to 1e-20, job 11933977; the bound is arithmetic, for 1e4 g/m^3 of water): a) stated in the docstring, b) a further mask with a second power evaluation | a | a | a | a |
| D4 integer pressure (gases) cut every mixing ratio to 0; the same type of input also broke the single-column latitude and the half-level temperature: a) JAX's own promotion to a floating type, b) an error | a | a | a | a |
| D5 test of the rounding left in d(diffuse fraction) / d(cosmu0), times `cosmu0`: a) at most 4 machine epsilons, b) 2, c) no test | a | a | a | a |

Vote T (settings of the committed tests and of the comparison, put to a vote at the end of stage D, after they had been written: a) keep, b) change).
Text `vote_T_body.txt`; codex `vote_T_codex.out`, job 11937600; GLM `vote_T_glm_answer.txt`. The measured values are from job 11937534 on ba9260b591.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| T1 gradient through each of the 21 switch sites: `check_grads`, first order, both modes, step 1e-6, atol 1e-6, rtol 1e-4 (measured: 1.1e-6 of the largest derivative) | a | b (atol 1e-5: "measured 1.1e-6 already exceeds the 1e-6 floor"; the measured value is relative to the derivative and rtol 1e-4 covers it) | a | a |
| T2 same test: cotangent `default_rng(0)`, uniform 0.5 to 1.5; derivative above 1e-6 and changed by more than 1e-3 of itself with that width at 0 (measured: at least 0.21 and 0.058) | a | a | a | a |
| T3 jit against eager: rtol 1e-12, atol 1e-14 (measured 3.7e-14, 1.4e-16) | a | a | a | a |
| T4 `check_grads` away from the switches: fluxes step 1e-6, tolerances 1e-6; half-level temperature 1e-7, 1e-5; CH4 profile, second order, 1e-4, 1e-5; aerosol optics 1e-5, 1e-6; the last three on two columns of `default` | a | a | a | a |
| T5 bounds at the default: fractions exact; radii and diffuse <= total with 1e-15 relative slack (measured excess 0) | a | a | a | a |
| T6 radius clamps: 20,001 points from 0.97 to 1.03 of each clamp, extremes equal to the clamps | a | a | a | a |
| T7 input types and grazing sun: rtol 1e-6 in single, 1e-12 in double precision; probe values `cosmu0` 2**-70, water 0, -1e-8, 0.1, 10 g/m^3, droplet number 0, 2e-32, 1e-30, 1e8 per m^3 | a | a | a | a |
| T8 gap table: per column relative to the maximum of the array, per site cell by cell, divisor at least 1e-300, no `edge_*` cases (tolerance 1e-6 / 1e-12: CLAUDE.md RULE 5) | a | a | a | a |
| T9 comparison: cells below the smallest normal number on both sides are excused and counted (count: 0), NaN by position, not payload | a | a | a | a |
| T10 seed always int32; level scan in the common type of `cosmu0` and the overlap factor; EPSILON of the type of the band sums | a | a | a | a |
| T11 nine one-operation controls, each must break its own kernel and no other; time limit 1800 s | a | a | a | a |

Vote U (from review round 10). Text `vote_U_body.txt`; codex `vote_U_codex.out`, job 11937778; GLM `vote_U_glm_answer.txt`.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| U1 single precision, reverse mode, surface band flux exactly 0 and 0 < `cosmu0` <= 2**-105: NaN derivative of the diffuse fraction to `cosmu0`: a) stated as a limit, b) code change | a | a | a | a |
| U2 the gap per switch site had no floor under its divisor, vote T8 says 1e-300: a) correct the text, b) add the floor to `smooth_gaps.py` (no recorded gap changes) | b (first pick a; T8 was voted with the floor) | a | b | b |
| U3 test inputs not listed in table T: fluxes 5 : 3 times 2**-73 at grazing sun; date day 31, 23:59, seed offset 5; band fluxes 1e-8 and 5e-9; integer pressures 50000, 90000 and half levels 1000, 60000, 100000 Pa; single-column site 14 E, 52 N, decorrelation 1000 m at the pole; error tests with water 5e-5, ice 5e-6, cover 0.5, 270 K, 80000 Pa; optical depths 0.1 and 1e-3 with band factors 0.2, 0.5, 0.7: a) keep, b) change | a | a | a | a |

Vote V (from the audit of 3a08ab6ac1: settings of the committed fixtures and tests that no earlier vote had named; a) keep, b) change). Text `vote_V_body.txt`; codex
`vote_V_codex.out`, job 11938217; GLM `vote_V_glm_answer.txt`. s = (k + 0.5) / 16 for level k = 0 .. 15.

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| V1 cases `bands_own` (13 columns), `bands_external` (5), `bands_general` (3): numpy `default_rng` seeds 21, 22, 23; `cosmu0` 0.6 in the 13 columns | a | a | a | a |
| V2 positions in the `bands_*` cases. Radius clamps: clamp x (0.992 + 0.016 s); cloud cover: `clc_min` x (1 + 0.02 s); large hydrometeors: `qcrit_rad` x (1 + 0.02 s), snow, rain, graupel one per column; cover under the clamp at 1: 0.988 + 0.016 s; direct / total 0.995; NIR transmissivity 1.002 EPSILON (band 14 alone, weight 0.8125), half of it direct; pressure 0.756 of the lowest level with covers 0.1, 0.6, 0.3, 0.2, 0.45, 0.3; larger of two covers: 0.605 above 0.6; cover floor 1e-20: covers 0.4e-20, 1.002e-20; smaller overlap factor: cover ratio 1.002 x exp(-dz / 2000 m); caps at 1 and at the total: direct 0.005 of the total under overcast low cloud. Other cells: 1 to 500 hPa equidistant, then 600, 700, 800, 850, 920, 1000 hPa; 210 to 288 K; cover 0.5 aloft, 0.1, 0.1, 0.6, 0.2, 0.45, 0.3 below (uniform 0.15 to 0.95 in the columns of the other kernels); droplet number 1e8; no land; radii 10 um, 50 um, 1 mm; mixing ratios 1e-6 (not cloud water and ice of `bands_own`, see W2); all sunlight direct | a | a | a | a |
| V3 single numbers of the stage A designs that votes A1-F4, F5, A2-G1, G2 cover in general terms. `thresholds`: column 4: 600, 700, 750, 800, 900, 1000 hPa, covers 0.4, 0.3, 0.9, 0.2, 0.6, 0.5; column 5: 700, 800, 850, 900, 950, 1000 hPa, covers 0.5, 0, 0.7, 0, 0, 0.3; column 6: 800, 850, 900, 940, 970, 1000 hPa, covers 0.1, 0.2, 0.4, 0.8, 0.9, 0.95; covers 0.3, 0.5, 0.2, 0.6 in column 11; water at least 1e-6 in columns 0 to 2; direct 1.5 x total in column 9; fluxes x 1e-20 in column 10; `cosmu0` -0.2, 0, 1e-12, 0.05, one ulp above, 0.1, 0.3, 0.5, 0.7, 0.9, 1, 0.8. Radii 1e-7 and 1e-3 m beyond the clamps; `edge_acdnc_zero`: cover 0.5, water 1e-4, droplet number 0 and 1e-310; `edge_tegen_zero`: SW band 3 without scattering; synthetic band weights 0.4219, 0.8125, 0.5781, 0.6832, 0.3516; `scm` site 14.12 E, 52.21 N; decorrelation lengths 416 and 2899 m; solar constant 1361.371 x 1.0167 | a | a | a | a |
| V4 test inputs in neither T nor U3: external radius 1e-5 m; pressure 5e4 Pa (also as water vapour where only the type or an error is tested); land fraction 0.3 without glacier; 280 K; water vapour 0.01; latitude 1 rad; CO2 mixing ratio 1e-3; aerosol in 1 LW and 2 SW bands; solar constant 1; all other inputs of a call 0 or 1. Refused values: width -0.1, `icpl_reff` 3, gas selector 99, hydrometeor type 6. Scaling in the gradient tests: temperature / 300 K, CH4 x 1e6, hard maximum of an output not below 1e-300. Cases: jit against eager `bands_own` (clouds, store_fluxes, add_3d), `bands_general` (clouds); single precision `bands_own` (clouds, store_fluxes), `thresholds` (add_3d), `bands_general`, `reff_coupled` (clouds); recorded gap of each site above 0 | a | a | a | a |
| V5 own radii with a hydrometeor list without cloud ice (:510, false side; ICON cannot reach it) was run by no test: a) say so under UNCOVERED, b) add a unit test | b | a ("branch unreachable in ICON has no reference behavior") | b | b: `test_branches_the_oracle_cannot_reach` |

Vote W (from review round 12: the numbers of `fixtures.py` that no vote had named, so that the generator is voted as a whole; a) keep / right, b) change / wrong). Text `vote_W_body.txt`;
codex `vote_W_codex.out`, job 11938745; GLM `vote_W_glm_answer.txt` (it had the whole file).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| W1 `fixtures.py` as committed, every number in it; not named before: full-level pressure at 0.35 to 0.65 of the layer; around hand-set full levels, half levels at the midpoints, top = half the first level, surface = last level + 2000 Pa (not in the `pres_frac` column of `bands_own`, whose half levels are older than its pressure; no kernel of that case reads them); longitude uniform in +-pi, latitude in +-pi/2, columns 4 to 7 at the poles (the first one at longitude pi), the equator, 60 N; seed ties at longitude +-3 x 2**-9 and +-2**-9, latitude 0; skin temperature 240 to 310 K, albedos 0.05 to 0.8, emissivity 0.9 to 1; land fraction 0, 0.37 or 1, glacier part of it 0, 0.5 or 1; standard deviation of cloud water 0.3 to 1.5; external radii log-uniform, liquid 10**-6.3 to 10**-4.2 m, frozen 10**-5.7 to 10**-3.7, rain, snow, graupel 10**-4.5 to 10**-2.5; water vapour 1e-6 to 1e-2, ozone 1e-8 to 1e-5, external gas fields 1e-9 to 1e-3 kg/kg, log-uniform; gas selectors: `gas_file` CO2, CH4, N2O, CFCs 4, O3 10; `gas_const` CH4, N2O 2, O3 5; O3 alone 7, 9, 79, 97, 11; all -1; all 0; all 99; band indices (1-based) NIR 1 to 9 and 14, VIS 9 to 12, PAR 9 to 11, unused entries band 1 with the sentinel as weight; fluxes with x = (level / 16)**2: SW down `cosmu0` (1 - a x), a 0.15 to 0.75, up 0.05 to 0.5 of it times 0.6 + 0.4 x, clear sky 0.5 a and 0.8 of the up flux, direct part 0 to 1 times 1 - 0.3 x, LW down 80 + 300 x + (0 to 20) W/m^2, up 30 to 70 more, clear-sky LW 0 to 30 less down and 0 to 5 more up, direct part of each surface band 0 to 1; dark columns of `thresholds` get the fluxes of `cosmu0` 0.3; synthetic Tegen tables: absorption 0.01 to 0.5, scattering 0.05 to 1.5, asymmetry 0.3 to 0.9; `thresholds`: levels above the hand-set ones equidistant from 1 hPa to 500 (columns 3, 4), 600 (5), 700 hPa (6), no flux in bands 9 to 12 in column 7, direct half of the total in column 10; `edge_acdnc_zero`: column 1 dry, column 2 cloud-free; `edge_tegen_zero`: column 0 without aerosol, column 1 with the fifth species only. Named by GLM and codex as further numbers of the file: exponents -6.7 and -2.7 of cloud water; clear cells drawn before overcast ones; Dirichlet weights 1; band weight 1 of the other bands; 100 band slots; 4 columns in `tegen_synthetic`, `general_reff2_nograupel`, `edge_tegen_zero`, `edge_acdnc_zero`; dark columns outside `thresholds` without SW flux; `thresholds` columns 1 and 2 one ulp above `clc_min` and overcast, column 8 all direct, column 11 without direct light; cells one ulp beside each clamp of the external radii (2, 32, 5, 99 um) and `qcrit_rad` (5e-5); clamps swept in `bands_own` 2 and 32 um (droplets), 4 and 99 um (own ice formula), cover one ulp above 1; constants of the backward radius formulas 287.04, 1.077, 1000, 83.8, 0.216, 1e-6 and 9.80665 for the layer depth; covers 0.6 x ratio, 0.6, 0.2, 0.3 in the overlap column; settings of the `bands_*` cases as in the case table | a | a | a | a |
| W2 correction of V2: cloud water and ice of `bands_own` are computed backwards from the wanted radii (10 um and 50 um, in the site's column the sweep) with ICON's radius formulas; 1e-6 kg/kg holds for the other species, and in `bands_external` and `bands_general` for all but the one swept | a | a | a | a |

Vote C3 (from the GLM review; codex `vote_C3_codex.out`, job 11933234; GLM `vote_D_glm_answer.txt`).

| item | Claude | GLM | codex | result |
|---|---|---|---|---|
| F1 droplet number 0 with cloud water: a) value 32 um with derivative 0, b) NaN derivative, stated in the docstring | a | a | a | a |

Dictated, not voted: gfortran 10.2 and the flags (PORT_BRIEF section 3); `rp` = double (ICON's default
configure); ecRad never built (coordinator note).

## Review record (stage A harness; author Claude, reviewers codex and GLM)

codex ran read-only on the pinned job tree (`review.sbatch`); prompts and answers are in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_ecrad_interface_kernels/review_A<n>_codex*`.
Every codex finding was checked against the code, the logs, the coverage file or the census before it was
acted on; all 28 held, none was refuted. Only round 1 changed fixtures, and that was before anything was banked.

| round | commit | job | verdict | findings and what was done |
|---|---|---|---|---|
| 1 | 0a19d60fdc | 11922649 | FIX | (1) the `cosmu0 == 0.05` tie sat on a cloud-free column, so `>` and `>=` gave the same output: column 3 is now a twin of column 4; (2) droplet number 1e-300 did not overflow: 1e-310; (3) the comment promised `x / 0` in the Tegen edge case, it is `0 / 0`: corrected; (4) Tegen ran on 4 columns while `in_ncol` said 12: Tegen runs on all columns; (5) graupel pointers were always associated: new setting `iqg_present`, new case `general_reff2_nograupel`; (6) the coverage gate took the status of the last loop pass: per-file gate. Fixed in 385886d599 |
| 2 | 385886d599 | 11922683 | FIX | four gate weaknesses: a failing `git status` counted as clean; the comparison gate ignored the exit status; an empty gcov file passed; a reused output directory could hold stale fixtures. Fixed in 7a89dc2902 |
| 3 | 682fdb1af5 | 11922746 | FIX | four gates (unreadable output directory, skipped banked comparison, command substitutions inside `echo`, executed-line pattern accepting 0) and four statements (line 203 missing from the compiler-generated branches, 3 dates not 4, two call sites of the constant-aerosol routine, the unqualified sentence on radii under clear sky). Fixed in b34d66fda8 |
| 4 | b34d66fda8 | 11922765 | FIX | "I found no incorrect banked number or realistic remaining gate bypass"; four statements corrected in this file and the JSON: the large-hydrometeor threshold needs `icpl_reff > 0`; the 3-D SW outputs are multiplied by `zsct`; gas unit codes / counts / flags start at 0, not at the sentinel; the wrapper has entries only for the PUBLIC routines to be ported |
| 5 | d4ead3b4af | 11922775 | FIX | "I found no incorrect banked number or realistic remaining gate bypass"; five statements of this file corrected in the commit after d4ead3b4af: d4ead3b4af changed one JSON note, not two; job 11922689 ran on node g064; `in_band` is `(band, column, 2)`; the input list of `add_3d` was incomplete; rule O5 did not except the two INOUT paths |
| 6 | 52235a42e5 | 11922814 | FIX | "All five round-5 corrections are accurate ... No incorrect banked number found"; one gate finding: the job asked the file system whether banked fixtures exist, so a checkout without the files (a sparse one) would skip the comparison. Now asked of git (`git ls-tree` of the pinned commit). Fixed in 410095a999 |

Six rounds are the limit set by the brief. The fix of round 6 (one condition in the job file, commit
410095a999) had no codex verdict in stage A. Rounds 4, 5 and 6 each state that no banked number is wrong. Codex checked
that fix in stage D, round 1: "The bank gate fails closed on missing fixtures."

GLM cannot read files; it was given the code as text. It answered both votes (A1, A2). Review of
2026-12-23, three answered calls: (i) argument order and output slots of the `ecrad_store_fluxes` and
`add_3D_diffuse_rad` calls: no mismatch, SHIP; (ii) argument order and pointer conditions of the other five
ICON calls: FIX with two findings, both refuted with evidence and withdrawn by GLM (the excerpt had left out
`REAL(rp) :: clc_min` / `clc_min = ropt(4)`, `oracle_wrapper.f90:181,190`; the generic
`nwp_ecrad_prep_aerosol` is the module's only PUBLIC name and resolves to the Tegen routine: gcov shows only
that routine's lines executed in the file); (iii) the arithmetic of the designed ties (seed, pressure, twin
columns, droplet-number overflow): confirmed, SHIP. NOT reviewed by GLM in stage A: `stubs.f90`, `run_oracle.py`,
`extract.py`, the job file (ten other review calls returned `429 Rate limit reached for requests`); all but
`stubs.f90` followed in stage D, round 5.

### Hard port (stage B)

| reviewer | commit | verdict | findings and what was done |
|---|---|---|---|
| codex, job 11932183, `review_B1_codex.out` | 574e61c4e3 | FIX | (1) BUG: with ICON's own radii a repeated type in the hydrometeor list was returned at every occurrence, ICON writes only the last: fixed, rule E16, unit test; (2) droplet inputs were demanded for a list without cloud water: fixed; (3) the comparison looked at outputs after projection, an extra band or gas would pass: raw names and shapes are checked now; (4) the comparison took the number of cases from the directory it tested: it now requires exactly the cases of `fixtures.py`; (5) the log cited in the prompt (11932066) had missed two mutants: job 11932181 catches all nine; (6) wording of the subnormal exception: corrected. All in commit af5aa10cd0. "All 24 MIN/MAX operand orders agree with the disassembly. Gas selectors, units, well-mixed flags, wrapper argument mappings, level and band indexing, arithmetic ordering, SCM latitude, and cloud-fraction clamp agree." |
| GLM, `review_BC_glm_answer.txt` (request `review_BC_glm.txt`) | 835f259713 | hard port SHIP; smooth default FIX | "No hard-form error found". Eight findings, each checked: (1) "smooth radius clamps leave [lo, hi]": REFUTED, 200,001 points through each band give maximum exactly hi and minimum exactly lo (job 11933214), now a test; (2) droplet number 0 with water: value 32 um but NaN derivative: CONFIRMED (same job), fixed in 0c35e5fa73 (vote C3), test added; (3) `cosmu0 > 0.05` is hard: voted (C1-D16, sun position, not model state); (4) single-precision NaN at zero cloud cover: REFUTED, finite in the same job, `stable_div` is there for this case; (5) radius of large hydrometeors unwritten above `qcrit_rad`: REFUTED, ICON writes it outside the IF (:467); (6) `icpl_reff = -1` accepted by ICON: REFUTED, ICON's namelist check stops (`mo_nwp_phy_nml.f90:486`); (7) the Tegen routine starts at `slev`: ICON's only call passes 1, said in the docstring; (8) wording of the seed docstring: corrected |

### Final review (stage D)

Prompts and answers are `review_D<n>_*` in the log folder. GLM's answer to the request of round 1 arrived in round 5 (shared queue;
the request was kept at the newest commit), so rounds 1 to 4 are codex only. The brief's limit of six rounds was raised to ten by
the coordinator on 2026-12-24; by the coordinator's rule (PORT_BRIEF.md, section 10) rounds that cover only texts, records and test settings after both
reviewers said SHIP on the code (round 9) do not count against it. A commit cannot contain its own verdicts: those on the final commit are in `verdicts.txt` in the log
folder and in the pull request.

| round | commit | reviewer | verdict | findings and what was done |
|---|---|---|---|---|
| before | 1511bc0f5f | author's probe, job 11933338 | - | derivatives of the droplet radius to land, glacier and `fact_reffc` at droplet number 0 with water were NaN: fixed in ef68639e82; the extended test fails on the old code (job 11933441: `[0.0, 0.0, nan, nan, nan]`) |
| 1 | ef68639e82 | codex, job 11933436, `review_D1_codex.out` | FIX | "All six original B1 examples are addressed. The bank gate fails closed on missing fixtures. ... All 21 named switch columns have nonzero recorded gaps consistent with the switch table." (1) single precision, droplet number 1e-30: NaN derivative: CONFIRMED by the probe, `stable_div`, test; (2) ef68639e82 made the hard form return 32 um for `zfact = 0` where ICON computes 0 x Inf = NaN: CONFIRMED by reading, hard mode is the literal formula again, test; (3) the cap at the total keeps ICON's kink at total = 0: true of every relative band, recorded in the switch table; (4) an extra output of `ecrad_set_clouds` would not be compared: fixed; (5) census counts older than the `bands_*` cases, "every fixture column" without the `edge_*` exception, the bound of the cloud fraction: corrected; (6) status line ahead of the handoff: corrected |
| 2 | 9b44551197 | codex, job 11933494, `review_D2_codex.out` | FIX | (1) single precision, 10 g/m^3 of water and 2e-32 droplets per m^3: the quotient itself is Inf, derivatives NaN: true by arithmetic; the no-droplets branch now acts wherever the quotient is Inf, test; (2) the docstring let one expect a species-last array for `zaeq`, the function takes five arrays: docstring corrected; (3) status line, (4) "every fixture column" in the test docstring: corrected |
| 3 | c427c6c185 | codex, job 11933821, `review_D3_codex.out` | FIX | "The current commit's hard-form comparison passes all 23 cases and 40 kernel runs. I found no changed existing default or additional ineffective test." (1) the new quotient test divides Python floats, so a call with nothing but Python floats and droplet number 0 raises: `jnp.divide`, test; (2) JSON note on the operand order: corrected; (3) the derivative probe did not contain the overflow it was quoted for: grid extended by cloudy cells with 0, 2e-32, 1e-30, 1e-20 droplets per m^3 (`probe_D3.py`, job 11933977 on 6b8d479e5b, 84,468 cases): all values, all reverse-mode derivatives and all double-precision forward-mode derivatives finite; the single-precision forward mode fails for such droplet numbers (vote D3) |
| 4 | b1f58c395d | codex, job 11934159, `review_D4_codex.out` | FIX | "Round 3 findings are resolved. ... The probe totals and recorded votes agree with their sources. No existing default changed." (1) integer pressure gives zero mixing ratios: CONFIRMED by reading, fixed as voted (D4), also for the single-column latitude, test; (2) the Tegen gradient test scaled all five species together, which leaves the albedo and the asymmetry factor unchanged: each species is perturbed on its own now, and a stopped gradient of the two is caught |
| 5 | ff92c9c646 | GLM, `review_D1_glm_answer.txt` (request `review_D1_glm.txt`) | SHIP | "No BUG found in the visible kernels. ... No switch site is missing its gap or gradient test". (1) the test of the bounds did not look at the cloud fraction outside `ecrad_check_input`: added; (2) no direct assertion that the hard form keeps 0 / 0 = NaN: added; (3) "reverse mode stays finite" now says: wherever the radius is |
| 5 | ff92c9c646 | codex, job 11935166, `review_D5_codex.out` | FIX | "Round 4 findings are resolved. ... The recorded switch gaps, census and coverage counts agree with their sources." Three input types no caller uses, each fixed with a test: (1) integer pressures overflow in the half-level temperature: promoted as in vote D4; (2) single-precision `cosmu0` with double-precision clouds stops the level scan with a type error: the start value has the type of the overlap factors; (3) the seed followed the integer type of the date (int8 wraps, int64 widens the result): converted to int32 where ICON writes `INT(...)`; (4) the gradient test "all flux outputs" left out the optional 3-D fluxes: case `reff_coupled` added |
| 5 | harness, unchanged since ef68639e82 | GLM, `review_D1h_glm_answer.txt` (job file, `extract.py`, `run_oracle.py`, `bands_*` fixtures) | SHIP | "Banked gate (last fix): sound, no false pass. ... bands_* columns: none misses its switch." Remarks without a change: a duplicated case name would lose a case unseen: not the case (`RESULT fixtures 23 cases written`, `in 23 files`, job 11933435; `compare_port.py` requires exactly the names of `fixtures.py`); a commit that banks only a manifest would fail the job: safe side; `pres_ifc` of the `pres_frac` column is older than its pressure: no kernel of that case reads it |
| 6 | 475dc6aa5e | codex, job 11935546, `review_D6_codex.out` | FIX | "The round-5 examples are addressed. Defaults are unchanged. ... I found no additional ineffective test." Mixed precision only: (1) EPSILON of the diffuse fractions followed the type of the broadband flux, not of the band sums (float32 `sw_dn`, float64 bands, total 1e-8: fraction 0.958 instead of 0.5): fixed, test; (2) double-precision `cosmu0` with single-precision clouds: the level scan starts in the common type of both; (3) wording of the seed resolution: corrected |
| 6 | 475dc6aa5e | GLM, `review_D6_glm_answer.txt` | FIX | one finding: "`jnp.result_type(x, float)` is strong float64", so single-precision state would come out double from `ecrad_set_thermodynamics`: REFUTED, JAX treats the class `float` as a weak type (`jax/_src/dtypes.py`, `_weak_types = [int, float, complex]`), and the test asserts float32 in, float32 out |
| after 6 | c94ab96ca3 | author's probe `probe_D7.py`, job 11936094 | - | every kernel on 22 banked cases with inputs exact in single precision, hard and default: all float32, one float32 among float64, one float64 among float32, 1,582 runs against all float64: no error, no all-float32 run with a float64 output, differences above 1e-4 of the array maximum in three columns only: the two of `thresholds` with `cosmu0` = 0.05 and one ulp above it (both round to the same single-precision number) and `eps_floor` of `bands_own` (EPSILON of the type in use, vote B1-Q15) |
| 7 | 3c56ba4cde | codex, job 11936157, `review_D7_codex.out` | FIX | "Round 6 findings are resolved. Hard formulas and defaults are unchanged." (1) single precision, `cosmu0` = 2**-70: the derivative of the transmissivities to `cosmu0` overflows although it is a float32 number: `stable_div` at the three divisions by `cosmu0`, test; (2), (3) wording of the previous row: corrected |
| 7 | 3c56ba4cde | GLM, `review_D7_glm_answer.txt` | SHIP | "No wrong value or derivative found for float32/float64/mixed input under the documented options and voted domain." Two NITs taken over: `qc` or `qi` = `None` raises `ValueError` like every other missing input (vote B1-Q12), test; docstring of `_limit` |
| 8 | 248ba780b6 | GLM, `review_D8_glm_answer.txt` | SHIP | "the bit-exact hard form is untouched ... Sign and magnitude match the tests in both modes." NIT, no change: `clc` or `temp` = `None` stops with a `TypeError`, which is loud enough |
| 8 | 248ba780b6 | codex, job 11937205, `review_D8_codex.out` | FIX | "The round 7 findings are resolved. Hard formulas and defaults remain unchanged." (1) at fixed fluxes the diffuse fraction does not depend on `cosmu0` (above the EPSILON floor, see round 9), yet a derivative of 2**46 is left at `cosmu0` = 2**-70: REFUTED as a defect, it is the rounding of two terms of size 1 / `cosmu0` that cancel: `cosmu0` times the derivative is at most 1.6 machine epsilons (job 11937308, 24,000 derivatives, `cosmu0` from 2**-70 to 1, both precisions, both modes, hard and default); the test codex asked for is added (vote D5); (2) name of the failing rule check: corrected |
| 9 | ba9260b591 | GLM, `review_D9_glm_answer.txt` | SHIP | "Refutation is right. ... No realistic false pass." NIT: the new test wrote `2.0**-70` where it means the `cosmu0` it uses: changed |
| 9 | ba9260b591 | codex, job 11937440, `review_D9_codex.out` | SHIP | "Round 8 refutation accepted. ... No remaining substantive defect, vacuous test or changed existing default found." NIT: the diffuse fraction is independent of `cosmu0` only while the band total is above the EPSILON floor (total eps / 4, direct eps / 8, `cosmu0` 0.5: derivative 0.5, as the formula says): said so in the test and here |
| after 9 | ba9260b591 | author, jobs 11937533 and 11937534 | - | difference of the port without the glibc functions and fixed flags measured (above); margins of the test tolerances measured and put to vote T; no line of code changed, one line in the module docstring |
| 10 | 2833d0948d | codex, job 11937698, `review_D10_codex.out` | FIX | "D16 confirms 103 passing tests and both mutant suites caught. No changed existing default found." (1) single precision, `cosmu0` = 2**-110, no surface light: derivative of the diffuse fraction to `cosmu0` NaN: CONFIRMED (job 11937757), only with a surface band flux of exactly 0 and 0 < `cosmu0` <= 2**-105; with fluxes of 1e-30, 1e-8 and 1 it is finite down to 2**-125. ICON's lit `cosmu0` is at least 0.05 by default (`izenith` = 4, `mo_radiation.f90:404`; on the reduced radiation grid, off by default, `mo_phys_nest_utilities.f90:526` applies the floor only above 1e-5), at least 1e-3 with `izenith` = 3 (:273), COS(lat) with 1 (:212; 6e-17 at the pole) and COS(lat) / pi with 2 (:227; 2e-17 at the pole): stated as a limit (vote U1); (2) no floor under the divisor of the gap per site: vote U2; (3) test inputs missing from table T: vote U3 |
| 10 | 2833d0948d | GLM | - | the request was still waiting in the shared queue when the head moved; withdrawn and replaced by one on the next commit |
| 11 | 3a08ab6ac1 | codex, job 11937800, `review_D11_codex.out` | SHIP | "Round 10's three findings are settled. ... No blocking defect in the reviewed diff." Three NITs on the row of round 10 and the list below: `izenith` = 2 is COS(lat) / pi; the floor of the reduced grid acts only above 1e-5; the lower bound 0 < `cosmu0` was missing. All three right against the ICON source, left for the pull request text then, corrected here now |
| 11 | 3a08ab6ac1 | GLM, `review_D11_glm_answer.txt` | SHIP | "They follow: 2.65e-15, the NOT-BITWISE lists ... Port code unchanged since 248ba780b6 (my SHIP) ... No BUG." RISK: who set the round limit: the coordinator (PORT_BRIEF.md, section 10). NITs: "16 ulp" was cut off in the excerpt: it is in the full log (`trsol_dn_sfc_diff` of `bands_own`, jobs 11937533 and 11937797); the limit 2**-105 was measured down to 2**-125: said below; "no recorded gap changes": gap table identical (job 11937796); evidence list still on ba9260b591: updated (HANDOFF) |
| audit | 3a08ab6ac1 | independent audit (stage E, Claude), jobs 11938059 to 11938068, 11938088, 11938091 | not passed | "no defect in the port, oracle, smooth default, tests or bank". Wrong or missing in this file: 23 sites (it is 22); the seed range; seeds and positions of the `bands_*` cases and a few test inputs in no vote (vote V); three mask tests listed as `>` tests (rule E15); the three NITs of codex; the row of round 11; the docstring gave the gap of the caps at one position as the largest. All corrected in the commit after 3a08ab6ac1. Found while correcting: no fixture has the tie of :414 and :497, no test had a hydrometeor list without cloud ice (test added, vote V5) |
| 12 | a6cd82795d | codex, job 11938507, `review_D12_codex.out` | FIX | "The remaining listed audit corrections check out. ... The extended test ... correctly catches an extra ice output that passed the previous test. No port defect found." (1) numbers of `fixtures.py` still in no vote (level position, surface ranges, land and glacier fractions, Tegen table ranges): CONFIRMED by reading, the whole generator is voted now (vote W1); (2) V2 called all mixing ratios of `bands_own` 1e-6, cloud water and ice follow from the radii: CONFIRMED, vote W2; (3) "one site after the other", (4) "at most 1.48e-3" for 1.4815e-3: corrected |
| 12 | a6cd82795d | GLM | - | the request was withdrawn unsent when codex answered FIX; replaced by one on the next commit |
| 13 | ad7533bf8c | codex, job 11938947, `review_D13_codex.out` | SHIP | "All four round-12 findings are cured. W1 covers the entire generator ... "UNASKED: none left" is supported. ... No BUG or RISK in scope. ... No executable code changed." Two NITs on vote W1, both corrected in the next commit: the half levels of the `pres_frac` column are the exception named in the list below; the 4 um clamp of the own ice formula was missing |
| 13 | ad7533bf8c | GLM | - | the request was withdrawn unsent so that both reviewers read the corrected commit |

Remarks that stay open, without a change:

- single precision, forward mode, droplet number in (0, 1e-14) per m^3: the tangent can be NaN (vote D3, docstring);
- single precision, reverse mode, a surface band flux of exactly 0 and 0 < `cosmu0` <= 2**-105 (measured down to 2**-125): NaN derivative to `cosmu0` (vote U1, docstring);
- the cap at the total keeps ICON's kink where the total is exactly 0 (switch table);
- `clc` or `temp` = `None` stops with a `TypeError`, not a `ValueError` (round 8, GLM);
- a duplicated case name in `fixtures.py` would lose a case unseen (round 5, GLM); not the case, and the comparison requires the 23 names;
- a commit that banks only a manifest fails the oracle job (round 5, GLM);
- `pres_ifc` of the `pres_frac` fixture column is older than its pressure; no kernel of that case reads it (round 5, GLM).

## Choices made in stages B, C and D

Every choice is in the vote tables B1, C1, C2, C3, D, T, U, V and W (VOTED). The settings of tables T, U, V and W were voted after they had been written; those of V
(seeds and positions of the `bands_*` cases, some numbers of the stage A designs, some test inputs) and W (the rest of the fixture generator) only after the audit and
review round 12 had found them missing. UNASKED: none left.

## Choices made in stage A

Every choice is in the three vote tables above (VOTED, three votes shown) or dictated (end of the Votes
section). The fixture corrections made on review round 1 (before anything was banked) are part of the case
list and designs confirmed 3:0 in vote A2 (G1, G7, G9), their single numbers in votes V3 and W1; the job gates added on rounds 2, 3 and 6 were
confirmed 3:0 in vote A3 (H4; the round-6 condition is of the same kind, proposed by codex and accepted by
the author).
UNASKED: none.

## OPEN FOR COORDINATOR

1. **ecRad-side pieces of the path are not in this scheme's oracle** (by the coordinator's note):
   `set_overlap_param`, `calc_saturation_wrt_liquid`, `set_gas_units` (mass to volume mixing ratio),
   `get_sw_weights`, the solver. ICON's ecRad fork (gitlink `4037ea67`) is not on disk, so its versions of
   these cannot be compared with the repo's OpenIFS 49r1 port. An ICON arm of the ecRad lane needs a
   decision on what stands in for them.
2. **Band weights.** The NIR / VIS / PAR weights are ecRad's (`get_sw_weights(0.7-5.0, 0.3-0.7, 0.4-0.7 um)`,
   `mo_nwp_ecrad_init.f90:394-401`); the fixtures use invented numbers. The kernel takes them as inputs.
3. **Tegen tables** are ported by the separate scheme `nwp_tegen_aerosol_optics`. The kernel here takes the table as a
   plain input; ICON's RRTM-gas-model table is banked as a fixture input only.
4. **`fact_reffc`** is computed in `mo_nwp_ecrad_interface.f90:202` (not one of this scheme's files) and is
   an input of `ecrad_set_clouds`; its ICON value is banked (`set_fact_reffc`).
5. **Not-applicable arithmetic left out** (vote R4, 2:1): the debug-only clamp `ssa_sw = MIN(ssa_sw, 1)` of
   `nwp_ecrad_prep_aerosol_td`.
6. **No consumer yet**: the transmissivities feed `radheat` (scheme `nwp_radheat_zenith`, another agent).

## HANDOFF

**Branch** `feat/icon2-nwp_ecrad_interface_kernels` (off `origin/main` 5aee8e3658), pull request 3085. Stages A to D are complete; the audit of 3a08ab6ac1 found
errors in this file and in the pull request text, none in the port, and this commit corrects them. The repair is complete when `verdicts.txt` in the log
folder names the head of this branch with SHIP from codex and GLM.

**Evidence** (logs in `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_ecrad_interface_kernels/`)

- Oracle: job 11933435 on ef68639e82 (`oracle_11933435.log`): three times `RESULT compare 23 cases 1396 arrays: BITWISE` (r8 build,
  coverage build, banked files), `ORACLE_JOB_DONE`. Oracle sources and banked files have not changed since 574e61c4e3.
- The runs on the final commit are listed in `verdicts.txt` and in the pull request. The runs below are on 3a08ab6ac1; the commits after it change this file,
  sentences of the module docstring and one unit test.
- Port against the oracle (all widths 0, glibc functions, fixed XLA flags): job 11937793 (`D17_compare_11937793.log`), repeated by the audit in jobs 11938059 and 11938060:
  `RESULT port-vs-oracle: 23 cases, 40 kernel runs, 0 subnormal-only cells, ALL BITWISE`, `RESULT mutants: ALL CAUGHT`
  (nine mutants, at least one per kernel). Without the glibc functions and flags: jobs 11937797 and 11938061, at most 2.65e-15 relative.
- The tests can fail: job 11932837 on 835f259713 (`C_mutants_11932837.log`, script `smooth_mutants.py` in the same folder, throwaway tree):
  nine changes to the port, each caught, `RESULT smooth mutants: ALL CAUGHT`; for the tests changed in stage D job 11937798 (`D17_mutants_11937798.log`,
  `stageD_mutants.py`): twenty changes, each caught, `RESULT stage D mutants: ALL CAUGHT`; the audit's own changes: job 11938088.
- Both test files: job 11937794 (`D17_tests_11937794.log`): `103 passed`; with numpy's AVX-512 loops off, as on GitHub's AMD machines: job 11938198
  (`R1_nocpu_11938198.log`): `103 passed`.
- Rule checks (the ten files of PORT_BRIEF section 4): job 11937795 (`D17_rules_11937795.log`): `1 failed, 15526 passed, 4 skipped`; the failure,
  `test_no_formula_reimpl.py::test_no_canonical_formula_reimpl[exner_potential_temperature]`, is also on `origin/main` 5aee8e3658 (job 11932637). Three tests of
  `tests/unit/test_param_collector.py` fail here because of the branch's old base (they fail on 5aee8e3658, same job: `4 failed, 61 passed`); they are
  green on newer main (fce314a316; job 11935994, run by the audit of the scheme `nwp_radheat_zenith`).
- Import rules: job 11932847: `5 passed, 1 skipped` (`test_import_boundaries.py`, `test_federation_plan.py`).
- Changed files that existed before: `packages/ml/legoesm/training/param_collector.py` (one line, after `icon_graupel`).

**How to rerun** (`$J` = job tree at the pushed head, `$O` = this directory)

    XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python $O/port/compare_port.py $O/banked --libm
    ... python $O/port/compare_port.py $O/banked --libm --all-mutants
    ... python $O/port/smooth_gaps.py <out.json>        # then copy it to tests/atmosphere/icon_ecrad_interface_smooth_gaps.json
    python -m pytest -q tests/atmosphere/test_icon_ecrad_interface_oracle.py tests/atmosphere/test_icon_ecrad_interface_smooth.py

through `scope2/run.sbatch`. The oracle itself (about 3 minutes; refuses a dirty tree, another commit, an existing output
directory, and fails if the committed `banked/` files are not reproduced):

    S=$(git -C <job tree> rev-parse HEAD)
    sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=$S \
        <job tree>/scripts/cluster/icon_physics/build_run_ecrad_interface_oracle.sbatch

**How to read a fixture**: `np.load("banked/<case>.npz")`; `set_kernels` lists the kernels of the case, `in_*` their inputs,
`set_*` every setting, `out_<kernel>_<name>` the outputs. `compare_port.py` holds the mapping to the port's arguments.

**Next**: if `verdicts.txt` does not name the head, a review round of the difference since 3a08ab6ac1 by codex and GLM, then the update of the pull
request text (`pr_body.md`, same folder); after that the second audit (stage E), then the coordinator merges.

**Open votes**: none.

**OPEN FOR COORDINATOR**: the six items of the section above (ecRad-side pieces and ICON's missing ecRad
fork; synthetic band weights; Tegen tables as inputs; `fact_reffc` from the caller; the unported debug
clamp of `prep_aerosol_td`; no consumer until `radheat` is ported).
