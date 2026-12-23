# ICON ecRad interface kernels (NWP) — ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_ecrad_interface_kernels`. ICON release-2026.10-public `7de853356c`, files
`src/atm_phy_nwp/mo_nwp_ecrad_utilities.f90` (14 routines) and
`src/atm_phy_nwp/mo_nwp_ecrad_prep_aerosol.f90` (4 routines). This is the arithmetic ICON's NWP
physics wraps around the ecRad radiation solver: half-level temperature, cloud-fraction threshold and
effective radii, gas inputs with tanh profiles for CH4 and N2O, the McICA seed, the conversion of
ecRad's fluxes to transmissivities and diffuse fractions, a 3-D diffuse correction under low cloud,
and the Tegen aerosol band mixing.

**Status: stage A (compiled oracle and banked fixtures) is done. There is no JAX code yet.**
Read `## HANDOFF` at the end first.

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

`docs/icon_port/schemes/nwp_ecrad_interface_kernels.json` has the same 18 rows (all flags false: nothing
is ported yet).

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

"port" means: to be ported in stage B. Whether an existing repo helper replaces one of them is
measured in stage B, not decided here (candidates under "Search before build").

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
Related code of the IFS lineage that stage B must measure against the banked fixtures before porting a
duplicate (all four statements below are read off the code, not measured):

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

## Translation rules found so far

Pattern and guard are facts of the Fortran. The emission column is the PROPOSAL for stage B; none of it
has been executed yet.

| id | Fortran pattern (file `mo_nwp_ecrad_utilities.f90` unless noted) | guard | JAX emission (proposal) |
|---|---|---|---|
| E1 | `x**(1.0_wp / 3.0_wp)` (:1243), `ziwc**0.216_wp` (:1212) | real(8), -O0: a glibc `pow` call | `_pow` hook as in `aes_tmx/port/compare_port.py`; the exponent `1/3` is folded to the double nearest 1/3 |
| E2 | `fact_reffc = (3.0e-9_wp / (4.0_wp * pi * rhoh2o))**(1.0_wp / 3.0_wp)` (`mo_nwp_ecrad_interface.f90:202`) | all operands are PARAMETERs: gfortran folds it at compile time (correctly rounded), not through glibc | use the banked value `set_fact_reffc = 6.203504908994004e-05` or show that the Python expression gives this double |
| E3 | `(1._wp - zcloud(jc))**2` (:1111) | integer exponent | `x * x` |
| E4 | `NINT(lon * 108000000._wp + (lat * rad2deg * 100._wp))` (:1187) | halves away from zero; int32; ties of both signs and parities are in the fixtures | repo `_nint`; `jnp.round` and `floor(x + 0.5)` are wrong on ties |
| E5 | `MAX(a, MIN(b, x))` (:1212, :1243), `MAX(MIN(x, hi), lo)` (:474, :552-553), `MIN(fraction, 1)` (:580), `1 - MIN(1, d / MAX(t, EPSILON(1._wp)))` (:971-973), `MAX(clc, zcloud)`, `MIN(EXP(.), ratio)`, `MAX(epsi, clc)` (:1092-1099), `MIN(1, .)` and `MIN(total, .)` (:1113-1118) | gfortran 10.2 -O0 picks the operand order per call site (aes_tmx rule T2); it shows only for NaN and signed-zero ties | `icon_switches.fmax_gf10 / fmin_gf10` per site. Observed here: at `reff_droplet` a NaN argument comes out as NaN (case `edge_acdnc_zero`); no other site sees a NaN or a signed-zero tie in the fixtures |
| E6 | `TANH(LOG(pres / xp(2)) / xp(3))` (:1283), `EXP(-deltaz / zdecorr)` (:1099), `COS(lat)` (:393) | glibc 2.28 `tanh`, `log`, `exp`, `cos` | libm hooks (`radiation/ecrad_ifs/_libm.py` has `exp`; `tanh`, `log`, `cos` to be checked) |
| E7 | `liwcfac = 1000.0_wp / clc * pres / temp / rd` (:498, :528) | left to right | `((1000 / clc) * pres / temp) / rd`, no regrouping |
| E8 | `(t(k-1) p(k-1) (p(k) - ph(k)) + t(k) p(k) (ph(k) - p(k-1))) / (ph(k) (p(k) - p(k-1)))` (:253-256) and the two extrapolations (:264-269, the top one uses the already computed level 2) | division, not multiplication by a reciprocal | literal form; `lane.py::half_level_temperature` is not bitwise equal by construction |
| E9 | `DO jk = 2, nlev` recursion on `zcloud` (:1088-1103), started at 0 | sequential, top to bottom, only where `pres / pres(nlev) > 0.75` | loop or scan over levels in that order |
| E10 | `tr_wgt = tr_wgt + weights(jband) * tr_band(bands(jband), jc) / cosmu0(jc)` (:1022-1023) | band loop outermost, accumulation from 0 in band order, `(w * tr) / mu` | Python loop over the weight list in order; 1-based band indices rebased |
| E11 | `jband_shift = n_bands_lw + jband` (`mo_nwp_ecrad_prep_aerosol.f90:212`), 5-term sums left to right | table rows: LW bands first, then SW | rebase to 0; sums in source order; `ssa = tau_sca / (tau_abs + tau_sca)`, `g = (...) / tau_sca` unguarded |
| E12 | `SELECT CASE (irad_*)` (:651-780) | static namelist integers; `CASE DEFAULT` is `finish` | Python dispatch on static config that raises on an unknown value |
| E13 | storage ICON leaves unwritten (the eight 3-D flux outputs without `l_3d_rad_fluxes`; with it the LW ones are copies and the SW ones are ecRad's normalised fluxes times `zsct`, :909-920; a hydrometeor type the branch ignores, `fractional_std` without `lcalculate_fsd`, a gas with `irad_o3 = 11`) | holds the sentinel in the fixtures | the port must not invent values there; compare only what ICON writes |
| E14 | `lat_scm * pi / 180.` (:173-174, :377-378) | unsuffixed literal, exactly representable; the `-fdefault-real-8` build is bitwise equal | `x * pi / 180.0` |
| E15 | `IF (clc > clc_min)` (:414, :497, :527), `IF (ptr_qx > qcrit_rad)` (:461), `IF (cosmu0 > 0.05_wp)` (:1110), `pres / pres(nlev) > 0.75_wp` (:1091), `IF (cosmu0mask)` (:896, :933, :1021) | strict comparisons; each tie is in case `thresholds` or `general_reff2` | strict `>` in the hard form |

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

20 cases, 12 columns x 16 levels unless noted, 16 LW + 14 SW bands (RRTMG counts of ICON's default gas
model). `fixtures.py` builds the inputs with numpy `default_rng` seeds 1..20 (numpy 2.4.3; recorded in
`banked/manifest.txt`). Each `banked/<case>.npz` holds only the inputs its kernels read (`in_*`), every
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

Banked size: 773,202 bytes in 20 `.npz` files (797,644 bytes with the four text files); 284 output arrays.

## Evidence

All jobs ran `build_run_ecrad_interface_oracle.sbatch` on the pinned job tree; logs in
`/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_ecrad_interface_kernels/oracle_<job>.log`.

| job | commit | decisive lines |
|---|---|---|
| 11922639 | 54f2dfcada | first build: `RESULT compare 19 cases 1455 arrays: BITWISE` (r8 and cov), `ORACLE_JOB_DONE` |
| 11922646 | 0a19d60fdc | inputs pruned per kernel: `RESULT compare 19 cases 1125 arrays: BITWISE` twice |
| 11922661 | 385886d599 | after review round 1: `RESULT compare 20 cases 1198 arrays: BITWISE` twice; census `thresholds` `'add3d_changed_cols': [4, 5, 6, 7, 8, 9, 10], 'add3d_cosmu0_le_005_cols': [0, 1, 2, 3]` |
| 11922689 | 7a89dc2902 | after review round 2, **source of the banked files**: `built oracle: f34753359293b51a`, `RESULT fixtures 20 cases written` (three builds), `== control: oracle vs -fdefault-real-8` / `RESULT compare 20 cases 1198 arrays: BITWISE`, `== control: oracle vs --coverage build` / `RESULT compare 20 cases 1198 arrays: BITWISE`, `RESULT coverage mo_nwp_ecrad_utilities: 334 lines executed, 31 lines never executed, 46 lines with an untaken branch`, `fixture bytes: 773202 in 20 files`, `ORACLE_JOB_DONE` |

The check that the committed `banked/` files equal a fresh run is in HANDOFF.

Census (`banked/census.txt`, MIN and MAX are branch-free in the binary so gcov cannot show which side a
clamp took): liquid radius at the 2 um clamp in 7 of the 8 clouds cases (not in `edge_acdnc_zero`) and at
32 um in 7 of 8 (not in `default`); ice at 4 um (own formula), 5 um (external radii) and 99 um (6 of 8); `reff_coupled` has 2 cloud-cover inputs above 1 and no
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
MAX site except `reff_droplet` (rule E5). Not exercised: index sub-ranges (rule O7), single-precision ecRad
(`__SINGLE_PRECISION_ECRAD`), OpenACC.

## RULE 5 switches (inventory for stage C; nothing decided here)

Branches on traced model state in the routines to be ported: cloud-fraction threshold `clc > clc_min`
(fraction and in-cloud factor); the radius clamps (own formulas and external radii); the large-hydrometeor
threshold `q > qcrit_rad` (general optics with external radii only: sets fraction 1, zeroes the mixing
ratio); the debug clamp `MIN(fraction, 1)`;
the diffuse fraction `1 - MIN(1, d / MAX(t, EPSILON))`; in `add_3D_diffuse_rad` the pressure cutoff
`pres / pres(nlev) > 0.75`, `MAX(clc, zcloud)`, `MIN(EXP(.), clc(jk-1) / MAX(epsi, clc(jk)))`, the caps
`MIN(1, .)` and `MIN(total, .)`. State-independent selections (ported exactly): the sun mask
`cosmu0 > 0` and `cosmu0 > 0.05` (astronomy, not model state), the `irad_*` dispatch, the hydrometeor
list, the integer seed.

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
410095a999) therefore has no codex verdict: formally the review has NOT converged to SHIP. Rounds 4, 5 and 6
each state that no banked number is wrong.

GLM cannot read files; it was given the code as text. It answered both votes (A1, A2). Review of
2026-12-23, three answered calls: (i) argument order and output slots of the `ecrad_store_fluxes` and
`add_3D_diffuse_rad` calls: no mismatch, SHIP; (ii) argument order and pointer conditions of the other five
ICON calls: FIX with two findings, both refuted with evidence and withdrawn by GLM (the excerpt had left out
`REAL(rp) :: clc_min` / `clc_min = ropt(4)`, `oracle_wrapper.f90:181,190`; the generic
`nwp_ecrad_prep_aerosol` is the module's only PUBLIC name and resolves to the Tegen routine: gcov shows only
that routine's lines executed in the file); (iii) the arithmetic of the designed ties (seed, pressure, twin
columns, droplet-number overflow): confirmed, SHIP. NOT reviewed by GLM: `stubs.f90`, `run_oracle.py`,
`extract.py`, the job file (ten other review calls returned `429 Rate limit reached for requests`); those
files have the codex rounds only.

## Choices made in stage A

Every choice is in the three vote tables above (VOTED, three votes shown) or dictated (end of the Votes
section). The fixture corrections made on review round 1 (before anything was banked) are part of the case
list and designs confirmed 3:0 in vote A2 (G1, G7, G9); the job gates added on rounds 2, 3 and 6 were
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
3. **Tegen tables.** The port of `mo_aerosol_util`'s tables was deferred by the scope vote (V2h). The
   kernel here takes the table as an input; ICON's RRTM-gas-model table is banked as a fixture input only.
4. **`fact_reffc`** is computed in `mo_nwp_ecrad_interface.f90:202` (not one of this scheme's files) and is
   an input of `ecrad_set_clouds`; its ICON value is banked (`set_fact_reffc`).
5. **Not-applicable arithmetic left out** (vote R4, 2:1): the debug-only clamp `ssa_sw = MIN(ssa_sw, 1)` of
   `nwp_ecrad_prep_aerosol_td`.
6. **No consumer yet**: the transmissivities feed `radheat` (scheme `nwp_radheat_zenith`, another agent).

## HANDOFF

**Branch** `feat/icon2-nwp_ecrad_interface_kernels` (off `origin/main` 5aee8e3658). Stage A is complete; this
section was written with the last commit of stage A (`git log -1`), which differs from the job-tested
commit 410095a999 only in this file.

**Done, with the evidence**

- Compiled oracle of ICON's own code (two files whole, ecRad not built), wrapper, fixture generator, job file.
- 20 banked cases, 773,202 bytes of `.npz` (797,644 bytes with `manifest.txt`, `extract_manifest.txt`,
  `coverage.txt`, `census.txt`), 284 output arrays. Produced by job 11922689 (commit 7a89dc2902, node g064,
  `lib_oracle f34753359293b51a...`).
- Controls, job 11922824 on commit 410095a999 (log `oracle_11922824.log`):
  `== control: oracle vs -fdefault-real-8` / `RESULT compare 20 cases 1198 arrays: BITWISE`;
  `== control: oracle vs --coverage build` / `RESULT compare 20 cases 1198 arrays: BITWISE`;
  `== banked fixtures vs this run` / `RESULT compare 20 cases 1198 arrays: BITWISE`;
  `RESULT coverage mo_nwp_ecrad_utilities: 334 lines executed, 31 lines never executed, 46 lines with an untaken branch`;
  `fixture bytes: 773202 in 20 files`; `ORACLE_JOB_DONE`.
  The same three BITWISE lines were printed by jobs 11922745 (682fdb1af5), 11922761 (b34d66fda8),
  11922774 (d4ead3b4af) and 11922813 (52235a42e5).
- Routine table: 18 rows in `docs/icon_port/schemes/nwp_ecrad_interface_kernels.json`, 13 to port, 5 not
  applicable, all flags false.
- Votes A1 (13 items), A2 (10 items) and A3 (4 items), three votes each, tables above. No open vote.
  UNASKED: none.
- Review: table above. codex: six rounds, the last finding fixed but not re-reviewed (not converged). GLM:
  wrapper calls and fixture ties only.

**How to rerun the oracle** (about 3 minutes; the job refuses a dirty tree, another commit, or an existing
output directory, and fails if the committed `banked/` files are not reproduced bitwise):

    S=$(git -C <job tree> rev-parse HEAD)
    sbatch -o <log> --export=ALL,WT=<job tree>,EXPECT_SHA=$S \
        <job tree>/scripts/cluster/icon_physics/build_run_ecrad_interface_oracle.sbatch

**How to read a fixture**: `np.load("banked/<case>.npz")`; `set_kernels` lists the kernels of the case,
`in_*` their inputs (`fixtures.KERNEL_INPUTS` says which kernel reads which), `set_*` every setting,
`out_<kernel>_<name>` the outputs. Array layouts are documented at each entry of `oracle_wrapper.f90` and
in `run_oracle.py` (`k_*` functions, name tuples `FLX1`, `FLX2`, `SFC_OUT`, `GAS_NAMES`). Level 0 is the
model top. The Tegen outputs are `(band, level, column)`; the surface band input `in_band` is
`(band, column, 2)` with total and direct flux on the last axis. `add_3d` reads `in_clc`, `in_pres`,
`in_temp`, `in_cosmu0`, `in_flx[:, :, 0]` (ecRad's `sw_dn`), `set_tune_difrad_3dcont`, and the four
`store_fluxes` outputs of the same case `fr_nir_sfc_diff`, `fr_vis_sfc_diff`, `fr_par_sfc_diff`,
`trsol_dn_sfc_diff`.
Compare only what ICON writes: values equal to `set_sentinel` are unwritten storage.

**Next: stage B (hard port)**

1. Decide by vote where the module goes (the coordinator's note: an ICON arm next to
   `radiation/ecrad_ifs/ifs_interface.py`) and its public names.
2. Measure the four reuse candidates listed under "Search before build" against the banked outputs before
   writing a duplicate; record each as reused or "differs, ported literally" with the number.
3. Port the 13 routines as pure functions following rules E1-E15; compare bitwise on all 20 cases under
   `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`, x64, with glibc hooks for `pow`,
   `exp`, `log`, `tanh`, `cos` (check which hooks exist; `tanh` and `cos` may need adding).
4. `fact_reffc`: use the banked ICON value or prove the Python expression gives it (rule E2).
5. One-site mutants to show each comparison can fail.
6. `edge_*` cases: decide by vote whether the hard form must reproduce the NaN patterns (operand order at
   `reff_droplet`, rule E5) or whether they are recorded as out-of-domain.

Stage C then needs the switch inventory above ("RULE 5 switches").

**Open votes**: none.

**OPEN FOR COORDINATOR**: the six items of the section above (ecRad-side pieces and ICON's missing ecRad
fork; synthetic band weights; Tegen tables as inputs; `fact_reffc` from the caller; the unported debug
clamp of `prep_aerosol_td`; no consumer until `radheat` is ported), plus the state of the review: codex
not converged within six rounds (last fix unreviewed), GLM partial (rate limit); see the review record.
