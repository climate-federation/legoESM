# ICON NWP diagnosis, column arithmetic: ForTress rules (CLAUDE.md RULE 6)

Scheme key `nwp_diagnosis_column`. What this is: the arithmetic ICON 2026.10 does once per column in its NWP
diagnostics driver, `src/atm_phy_nwp/mo_nwp_diagnosis.f90`: vertical integrals of water, cloud cover of the whole column and
of three height classes, cloud quantities for television, convective base and top, height of the 0 C level, boundary-layer
height, running averages of fluxes, winds, gusts and turbulent kinetic energy. Nothing here changes the model state.
Standalone kernels, nothing is wired.

Oracle: ICON release-2026.10-public, commit 7de853356c97db40d9f57105c58e72c3bf822cb0.
Status (2026-12-25): compiled oracle and fixtures (stage A), hard-form JAX port, bitwise on the bank (stage B), smooth differentiable default with its tests (stage C), and review of the whole branch by codex and GLM (stage D).

Port: `packages/atmosphere/legoesm/atmosphere/physics/icon_nwp_diagnosis.py`, one function per quantity (vote R1). "Bitwise" below always means:
fp64, on the CPU, with `XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'` and glibc's `exp`, `log`, `cos` in place of JAX's.
As shipped (JAX's own functions, no flags) the results differ from ICON by round-off, see "As shipped".

## Scope

The file has 12 routines (`docs/icon_port/schemes/nwp_diagnosis_column.json` has one row each).

| routine | line | decision |
|---|---|---|
| `nwp_statistics` | 110 | port its atmosphere arithmetic; the parts left out are listed below |
| `calc_filtered_gusts` | 931 | port; `nwp_dyn_gust` (called at :1045) is ported already by scheme `nwp_util_phys` (`icon_nwp_util_phys.nwp_dyn_gust`) |
| `calc_moist_integrals` | 1076 | port |
| `nwp_diag_for_output` | 1460 | port its column arithmetic; the calls and the surface part are listed below |
| `calcmod` | 1975 | port |
| `calc_gs_tke` | 3108 | port |
| `nwp_opt_diagnostics`, `nwp_opt_diagnostics_2` | 2172, 2424 | not applicable - they only decide which routines of other files to call |
| `nwp_diag_output_1`, `nwp_diag_output_2`, `nwp_diag_output_minmax_micro` | 2512, 2619, 2721 | not applicable - they print global minima and maxima |
| `nwp_diag_global` | 2951 | not applicable - area-weighted global means with communication, and two sums of such means (vote Q7) |

Parts of the six ported routines that are not converted:

| ICON lines | content | why |
|---|---|---|
| :406-457 | runoff, soil-water residual, snow melt, summed over surface tiles | land-surface fields (user decision: atmosphere only) |
| :493-496, :714-717, :520-531, :740-749 | averages of latent heat from bare soil (`alhfl_bs`) and from plants (`alhfl_pl`) | land-surface fields. `alhfl_bs` sits in the loop of the other turbulent fluxes, so the oracle runs it and the bank has it; the port leaves it out. The plant loop runs over `nlev_soil` = 0 levels in the oracle |
| :1724-1743 | `t_ice` filled from the soil temperature | surface model (vote Q6; `inwp_surface` = 0 in the oracle) |
| :1560-1575, :1793-1856, :1945-1946 | precipitation type and weather code: calls, dates, copies of accumulated precipitation for the next call | other units, not converted (scope votes X10 / vote Q4; `inwp_gscp` = 0 in the oracle) |
| :1708-1721, :1858-1941 | calls of `calsnowlmt`, `cal_cape_cin`, `cal_cape_cin_mu`, `cal_cape_cin_mu_COSMO`, `cal_si_sli_swiss`, `cal_cloudtop` | routines of `mo_opt_nwp_diagnostics.f90`, other port units (vote Q4) |
| block loops, OpenACC, timers | | framework |

What the repository has for the same purpose (RULE 4; greps of 2026-12-24 over `packages/` and `src/`; numbers from `port/compare_port.py --replaced`,
job 11943181, columns as named):

| ICON | repository | verdict |
|---|---|---|
| overlap of cloud layers :1297-1354 | `mcica_generator.cum_cloud_cover_exp_ran` (ecRad); `tripleclouds_solvers.overlap_matrices` | ported. ecRad's is another recursion: it multiplies conditional clear-sky fractions of layer pairs, ICON combines the cover of everything above with the next layer. With ICON's overlap parameter as input the total cover of the 24 columns of `moist_nocalib` differs by up to 0.064. `overlap_matrices` (read off the code, not measured) forms the same product over layer pairs, for three regions |
| overlap parameter :1330 | `ecrad_ifs/ifs_interface.overlap_param` | ported: ecRad derives the layer distance from pressure and temperature, ICON takes heights and caps the parameter at c(k-1) / c(k) |
| decorrelation length :1312-1313 | `ecrad_ifs/ifs_interface.cloud_overlap_decorr_len`: 0.75 + 2.149 cos2(lat) km | ported: same shape, other numbers: `decorr_pole + (decorr_equator - decorr_pole) cos2(lat)`, both 2000 m by default, times a height factor below 3000 m |
| dead arm `i_overlap = 1` :1203-1300 | `diagnostics/cloud_overlap.maximum_random_overlap` | NOT PORTED - replaced by the repository function on the levels of each class. Largest difference 1.0e-7 in all four covers of both `overlap1_*` calls (172 columns, cover from 0 to exactly 1): ICON subtracts 1e-7 from the result. The rule was fixed before the measurement: not ported if at most 2e-6 (vote R5) |
| vertical integrals :1175-1192, :1400-1430 | `core/column_integrals.column_mass_integral` (`diagnostics/` until 2026-12-24) | ported (two lines): the repository sums with `jnp.sum` over dp / g. Given the same layer mass it agrees to 4.4e-16 relative (`moist_base`, vapour) |
| sum over levels in order | `ecrad_ifs/mcica_solvers.seqsum` | reused |
| saturation pressure and humidity in the dry-convection parcel :1631 | `icon_switches.tetens_vapor_pressure`, `icon_aes_graupel.icon_aes_specific_humidity`, coefficient sets of `icon_cloud_cover_constants` | reused, bitwise |
| dynamic gust :1045 | `icon_nwp_util_phys.nwp_dyn_gust` | reused, bitwise at its hard limit |
| boundary-layer height :1758-1789 | `turbulence/pbl_height.diagnose_pbl_height`, `diagnose_pbl_height_interp` | ported (stage A had missed these two). Another definition, read off the code: LOWEST crossing of 0.25, wind relative to the lowest level, interpolated, limited to 100 ... 5000 m |
| running mean and variance, time average, 0 C level, dry-convection top, filtered gust, television cloud quantities | nothing (`time_avg`, `time_average`, `welford`, `running_variance`, `freezing_level`, `melting level`, `htop_dc`, `filtered_gust`, `cldepth`, `clct_mod`) | ported |

## The oracle harness

| id | what | how |
|---|---|---|
| O1 | the file USEs about 45 ICON modules and cannot be compiled as it is | `extract.py` copies the six routines WHOLE and byte for byte (declarations, loops, index calls included) into module `diagnosis_icon_x`, together with `time_avg` (`mo_statistics.f90`), `nwp_dyn_gust` and `calc_ustar` (`mo_util_phys.f90`) and the module's own declarations :93-97. The sha256 of every file is pinned; the sha256 of every span is in `banked/extract_manifest.txt` (vote Q1) |
| O2 | framework objects | `stubs.f90`: storage only, plus `init` (fill with zero), `get_indices_c` (columns 1..nproma), the host form of `set_acc_host_or_device`, and empty date functions. The derived state types and the code that binds a component by name are generated from one table, `extract.py` FIELDS (194 components). Python passes arrays by ICON's component name; a component that is not bound stays NULL and the routine that touches it crashes (vote Q2). That is how the need for `rho` and `ddqz_z_full` in every output run was found (job 11942468) |
| O3 | routines of other units called by `nwp_diag_for_output` | empty stubs with ICON's argument names; they get scratch arrays filled with NaN, and the driver asserts that these come back untouched and that no other output is NaN, so nothing banked depends on them (vote Q4). The two inside the weather-code block abort if reached |
| O4 | real ICON modules compiled whole | `mo_kind`, `mo_granules_kind`, `mo_granules_phys`, `mo_physical_constants`, `mo_lookup_tables_constants`, `mo_impl_constants`, `mo_impl_constants_grf`, `mo_thdyn_functions` (saturation pressure, with `init_satpres_coeffs(1)`), `mo_nwp_tuning_config`; `mo_iconlib_kind` and `mo_math_constants` from the externals at ICON's own commits |
| O5 | the maximum-random overlap that ICON ships as dead code | module `diagnosis_overlap1_x`: a second copy of `calc_moist_integrals` in which `extract.py` changes the one line `i_overlap = 2` to `1` (vote Q3) |
| O6 | `oracle_wrapper.f90` | types no arithmetic: bind, set a configuration variable by name, call (ICON's routines are called with keywords). Land call off, time step equal for all processes |
| O7 | what the routines do not write | pure outputs are prefilled with NaN; the driver asserts that every one is finite afterwards, except the scratch arrays of O3, the integral of the tracer that has none, and `dyn_gust` in the starting step (`calc_filtered_gusts` does not touch it there). Every other array must come back unchanged (vote Q10) |
| O8 | builds | gfortran 10.2.0: `-O0 -g -ffp-contract=off` (banked; `-g` only for the line numbers of the MIN / MAX list), the same with `-fdefault-real-8`, the same with `--coverage`. `scripts/cluster/icon_physics/build_run_nwp_diagnosis_oracle.sbatch`; it refuses a dirty tree, a wrong commit, or a modified ICON `src` |
| O9 | gates of the job | r8 build, coverage build and a second run bitwise equal; the comparison command must report exactly one planted flipped bit, and two swapped bindings must show; census of the arms of 91 switches with no required arm empty and no exempted arm taken; every ICON line with a compiled MIN / MAX (read from the disassembly) has a census site; every unreached line or branch matches a recorded reason; every configuration variable the wrapper knows is set before every call; the committed bank must not move |

## Fixtures (vote Q9)

52 calls (45 of stage A, 7 of stage C), inputs before (`in_*`) and outputs after (`out_*`) in `banked/fixtures/<name>.npz` under ICON's component names,
configuration and scalars in `meta.json`; 2.1 MB. Arrays [column, level], level 0 = model top. All inputs are synthetic: seeded uniform draws and
designed cells, using only the C library's exp and pow, so they do not depend on the processor. Synthetic stress, not climate. An `in_` array without an
`out_` array came back unchanged (asserted), so the port must leave it alone.

The designed columns (`*_edges*`) are not one consistent grid: each height array is set for the switch that reads it. The overlap uses `z_mc`, the integrals
`ddqz_z_full`, the calibration profile `vct_a`, the convective depth `z_ifc`; the census evaluates every switch from the array ICON reads.

- Columns: 24 x 40 on a terrain-following grid (top 30 km, orography -20 to 3000 m) of eight temperature types: mid-latitude, polar (no
  level above freezing), warm nose over frozen ground (two 0 C levels), shallow and deep dry mixed layer, moist marine, near freezing at
  the ground, noisy. Hydrostatic pressure, layered random cloud cover, seeded winds.
- `moist_*`: defaults, decorrelation length 1200 m at the pole and 2900 m at the equator, calibration off, cloud cover off (tracer integrals only),
  a nest with three parent levels and calibration factor 2, 37 designed cover profiles each over sea, land, lake and part land (`moist_edges`: cover 0,
  1, 1e-7 with neighbours, 0.05 with neighbours, layers across the class boundaries, equal height and cover, alternating layers), the same on a grid
  wholly below 3000 m. Deep-atmosphere factor 1 in `moist_base`, height dependent in the others that use the 40-level grid. Four tracers: first level 1, 6, 6,
  and one without an integral.
- `overlap1_*`: `moist_base` and `moist_edges` through the maximum-random arm.
- `calcmod_*`: 24 columns, and designed ones (cover 0.5 with neighbours, cover step below 0.001, base pressure 200 and 600 hPa with neighbours,
  depth 700 hPa with neighbours, two decks, only high cloud).
- `output_*`: the whole `nwp_diag_for_output` for the three variants of the 0 C level on 24 columns and on 46 designed ones (convective depth 100 m
  with neighbours; T = 273.15 K with neighbours, all warm, all cold, three crossings; dry convection with buoyancy exactly 0, saturation, the 3000 m cap, a
  convective base above and below the dry top, surface below, at and above sea level; Richardson number exactly 0.28 with neighbours, several
  crossings, a start level below 0.28, calm), and with convection off. `output_edges_satpres2` repeats the designed columns with ICON's second set of
  saturation coefficients (IFS); one parcel has a humidity between the two curves, and its dry-convective top changes from 600 to 400 m.
- `gusts_*`, `gstke_*`: time sequences (starting step, regular steps, the step that completes the interval, the first step after a reset; every
  intermediate state banked) and designed columns for the gusts (mountain mask 0.25 and 1 with neighbours, wind 0, 15, 30, 90 and 180 m/s, envelope top at
  and above the lowest level, limit on and off). After a reset the running fields are 0, as ICON's variable list leaves them
  (`mo_nwp_phy_state.f90` :3937-3966, :6426-6482); the gust itself is not reset.
- `stat_*`: 48 columns, 16 of them designed (freezing-rain limits, ties of the running extremes, direct shortwave negative, 0 and -0). Averaging and
  accumulation, turbulence and radiation switched independently, all optional fields on, starting step, first step (weight 1).
- `chain_1_statistics` runs `nwp_statistics` with all three sub-calls on; `chain_2_output` runs `nwp_diag_for_output` on the state it leaves. The
  second call of `calc_moist_integrals` repeats the first one bitwise (asserted).
- `band_*` (stage C, vote S11): `band_moist`, `band_calcmod`, `band_output_hzerocl1` to `3`, `band_gusts`, `band_statistics`. Four columns per switch of the port's smooth
  default, placed inside the band of that switch and outside the bands of the others (0.2, 0.4, 0.6, 0.8 of a one-sided band; -0.35, -0.15, 0.15, 0.35 of a two-sided one);
  `meta.json` names the switch of each column. They are in every bitwise comparison, but not in the census of MIN / MAX arms and not in the frozen sets of the mutants.
- No NaN or Inf inputs: ICON defines no handling for them here.

## Translation rules (Fortran pattern, guard, JAX emission, evidence)

Evidence for every rule: the calls named are bitwise in jobs 11943179 (eager) and 11943180 (jit). "Mutant" names a control of `compare_port.py --mutants`: with that one
change the comparison fails in exactly the listed calls. "Fails if" is the known limit of the rule.

| id | Fortran pattern (lines) | guard | JAX emission | evidence, and when it fails |
|---|---|---|---|---|
| D1 | `MAX` / `MIN` with two arguments: 43 compiled instructions in `mo_nwp_diagnosis.f90` (without the dead arm; its variant build has 12 more, the gust functions of `mo_util_phys.f90` 7) | gfortran 10.2 -O0 emits one `maxsd` / `minsd` per site; which operand is the destination differs per site | `icon_switches.fmax_gf10` / `fmin_gf10(destination, source)` at each of the port's 31 sites (repeated statements share one), order from `banked/minmax_sites.txt` | swapping one site at a time (`--sites`, job 11943193): only `MAX(0, net - dif + up)` (:634, :675, :680, :848, :888, :893, one line of the port) is observable, by 8 calls (+0 / -0). The order of the others rests on the disassembly alone; it matters only for signed zeros and NaN |
| D2 | `time_avg(old, new, w)` (`mo_statistics.f90` :2544) | real(8) | `(1 - w) * old + w * new` | mutant "average as old + w (new - old)" |
| D3 | `x * r_sim_time`, `r_sim_time = 1 / MAX(1e-6, t)` (:167) | | multiply by the reciprocal | `stat_*` |
| D4 | `MERGE(a, b, mask)` (:399, :1366) | no side effects in the arguments | `jnp.where` | `stat_*_all`, `moist_*` |
| D5 | overlap loop :1323-1354 | sequential in the level; total cover first, then exactly one of the three classes, all with the same `alpha`; `a + b - a * b` left to right | `lax.scan` over levels with the four covers as carry | `moist_*`; mutant "high cloud one level deeper" |
| D6 | `alpha = MIN(EXP(-dz / (L * prof(k))), c(k-1) / MAX(1e-7, c(k)))` | glibc `exp` | `_overlap_parameter` | `moist_*`; mutant "eps_clc one ulp up" |
| D7 | `EXP((1 + c) / 2 * LOG(MAX(1e-7, c)))` (:1366, :1368) | left to right; glibc `exp`, `log` | same grouping, not `c ** ((1 + c) / 2)` | `moist_*` |
| D8 | `COS(lat)` (:1312); `COS(0.5*pi/(p1 - p2)*(p - p2))` (:2151) | glibc `cos`; `((e - p) * cos) * cos`; the first factor of the second one is a compile-time constant | `_COS_FACTOR = 0.5 * pi / (p1 - p2)`; `math.pi` is ICON's `pi` | `moist_latdep`, `calcmod_edges` |
| D9 | loop with `EXIT` over nominal heights :1144-1153 | heights decrease with the level index | `where(z < 3000, ...)`, `vct_a` may be traced | all `moist_*`; mutant "decorrelation slope". Fails if nominal heights are not monotonic |
| D10 | `hzerocl /= z_ifc(surface)` as the "found" flag :1675, :1690, :1698 | a found height never equals the surface height: it lies between two full levels | chain of weights "level below 0 C" down the column, one-hot at width 0: uppermost pair with T < 0 C over T >= 0 C; "none" is what is left (stage B: `argmax`) | `output_*`; mutant "0 C reached only above 0 C". Fails if `kstart_moist` is the lowest level: no pair is left, ICON returns the "none" value, the port raises (R12, R13) |
| D11 | dry-convection parcel :1624-1641 | sequential upward; the column stops at the first level that fails; the parcel temperature is updated before the test and frozen afterwards | reverse `lax.scan` for the parcel temperature and the test of each level from `nlev-1` up to `(ih_clch + ih_clcm) / 2` (integer division), cumulative product of the tests from below, the weight carried along | `output_*`; mutant "parcel rises at zero buoyancy" |
| D12 | Richardson loop :1766-1787 | upward; a higher crossing overwrites; the start level resets to 0. The lowest level has Ri = 0, so a column that ends above 0.28 has a crossing | cumulative product of "Ri > 0.28" from the start level down, times "not at the next level" | `output_*` with `hpbl`; mutant "critical Richardson number". Fails if `kstart_moist` is the lowest level: ICON leaves the old height, the port raises (R12, R13) |
| D13 | `iclbas` search :2074-2081 | downward; the lowest level with cover >= 0.5 wins | cumulative product of "cover < 0.5" from the ground up, times "cover >= 0.5" here; the reduction factor is formed for every possible base | `calcmod_*`; mutant "cover of exactly 0.5" |
| D14 | `tracer(:, iadv_slev(jt):nlev)` | first level per tracer 1-based and static | slice from `first_level - 1` | `moist_*` (first levels 1, 6, 6) |
| D15 | `(ddqz * rho) * vol`, `sum + z_help * q`, `net - dif + up`, `(grav / th_s) * (th - th_s) * (z - z_s) / MAX(..)` | left to right as written; sums start at +0 and run downward | same grouping; `0.0 + seqsum` | mutants "layer mass grouped from the right", "sums from the ground up" |
| D16 | integer power `x**2` | gfortran lowers it to `x*x` | `x * x` | `gusts_*`, `output_*` |
| D17 | `sat_pres_water`, `spec_humi` :1631 | coefficient set chosen once at start-up | `itype_satpres` 1 or 2 through `icon_cloud_cover_constants`; others raise | `output_edges_satpres2` |
| D18 | `IF (p_sim_time <= 1.e-6)` (:279, :985, :3157) | the caller's knowledge, not model state | static argument `start`, so the time may be traced (vote R3) | the comparison passes the time and the time step as traced arrays in the jit run |
| D19 | interval test `t - reset + 0.5 dt >= interval` (:980, :3154) | depends on time only | `jnp.where` between the new value and the stored one | mutant "interval complete only after its end" (tie in `gusts_3_t480`) |
| D20 | arrays indexed by a level from another scheme (`mbas_con`, `mtop_con`, `ktop_envel`) | 1-based; `ktop_envel >= 2` | `take_along_axis` after subtracting 1 | `output_*`, `gusts_*`. An index outside the arrays is undefined in ICON and not caught here |

What ICON's formulas do, stated so that nobody "repairs" it in the port:

- The boundary-layer height is the UPPERMOST level where the bulk Richardson number passes 0.28, and 0 if the start level is still below 0.28.
  The number uses the wind speed at the level itself, not the difference to the lowest level.
- The high cloud cover is not calibrated; the low and middle ones are, and the total cover is scaled by the ratio of the calibrated to the raw sum of
  the three, capped at 1 / sqrt(clct) (`MAX(0.05, clct)` in the root).
- The grid-scale turbulent kinetic energy is half the POPULATION variance of the wind (weight dt / interval).
- In the starting step the gust routine sets the averages but leaves the gust itself untouched.
- `calc_filtered_gusts` hands the lowest-level wind to `nwp_dyn_gust` twice (:1045-1047), so the envelope term of that function is exactly 0 here.
- `prev_v10mavg_reset`, `prev_gstkeavg_reset` are only read by these routines; the time loop sets them (`mo_nh_stepping.f90` :527, :531, :1712, :1715).

## The smooth default (RULE 5, stage C)

Forms (votes S1 to S14). `w` is the width of the field named in the table; width 0 is ICON's hard form.

- One-sided test: the C1 step `core.smooth.step_rel`. The exact tie keeps ICON's answer: a strict test (Ri > 0.28, buoyancy > 0, t < limit) is 0 at the threshold and rises on the true side; a
  test with "or equal" (T >= 0 C, cover >= 0.5, t <= 0 C) is 1 at the threshold and falls on the false side.
- MIN / MAX with a limit: `max_rel` / `min_rel`, C1 on both sides, band `w (|a| + |b|)`, never below MAX, never above MIN, off by a quarter of a per cent at the tie.
- `MAX(0, x)`: C1 positive part, 0 for `x <= 0`, exact from the end of the band on, at most 4/27 of the band below. The band of the direct shortwave is 1 % of the norm of its three terms, with a floor of 1e-10 W/m2 under the norm.
- Larger of two model values: `old +` C1 positive part of `(new - old)`, band `w (|old| + |new|)`: between `old` and MAX, at most 4/27 of the band below MAX. With `max_rel` a running maximum fed
  with a constant value would creep above it, and a cover could exceed 1 (vote S2). Extreme temperatures the same with a band in K. Where the result is fed back, `old` must be the value so far: in the overlap loop
  the cover of everything above (vote U1); with the layer as `old` the cover sank level by level. The hard form keeps ICON's compiled operand order there.
- Smaller of two model values: `-larger(-old, -new)`, exact where `old` is the smaller one and at the tie. Used where the tie is a common state: overlap parameter, `old` = the exponential (thin layers of equal cover,
  ratio 1, unless the cover is near the floor 1e-7, whose MAX is two-sided; vote V1), and limit of the total cover, `old` = the root (a total of 1 stays 1; vote U2).
  That does not make every sky with an overcast layer exact: the larger of two in the overlap loop gives 0.9975 for a layer of cover 1 under one of 0.99 (ICON 1), so the total is 0.9976, after the calibration 0.9986 (job 11948316).
- Searches: the weights of the levels go through ICON's search; the possible answers have weights that sum to 1. For the 0 C level the state is "no crossing yet, last level below 0 C" and
  "no crossing yet, last level not below". The tests compare each search with an enumeration of all outcomes of independent tests.
- Two interpolations divide by the difference of neighbouring levels, which can be 0 or negative when both lie in a band: the difference `d` is replaced by `w/2 + d^2 / (2 w)` for `0 < d < w` and `w/2`
  below (exact for `d >= w`, that is always outside the bands), so a height is extrapolated by at most two layers (vote S4). ICON's floor 0.001 of the cover step is applied afterwards.
- Fallbacks (vote S5): where ICON's answer for "nothing found" is a height it takes part in the mean (surface, extrapolated 0 C level, dry top `MIN(0, surface height)`, boundary-layer height 0). The
  flag -999 is never mixed with a height.

| switch (ICON lines) | smooth form | width field | band columns | largest gap there |
|---|---|---|---|---|
| `MAX(gust10, gust)` :343, `MAX(tot_pr_max, rate)` :369, `MAX(kef_hail_max_s, flux)` :379 | larger of two | `positive_part_rel_width` | `gust10`, `tot_pr_max`, `kef_hail_max_s` | 0.043 m/s of 15; 2.9e-6 of 1e-3 kg/m2/s; 2.9e-3 of 1 |
| `MAX(tilemax, tmax_2m)`, `MIN(tilemin, tmin_2m)` :471-472 | larger of two, band in K | `temperature_width_K` | `tmax_2m`, `tmin_2m` | 0.0144 K |
| freezing rain :399-401 (the gaps of the steps add up in the sum, each with its sign): t_2m, t_g, t_s below 272.65 K; t_2m and t_g at most 273.15 K | steps; OR = 1 - (1-p)(1-q), AND = p q; the MIN(t_g, t_s) as two tests (vote S8) | `temperature_width_K` | `rain_t_2m`, `rain_t_g`, `rain_t_s`, `frost_t_2m`, `frost_t_g` | 0.188 of 0.21 kg/m2 in the step |
| `MAX(0, net - diffuse + up)` :634, :675, :680, :848, :888, :893 | C1 positive part, band 1 % of the norm of the three | `positive_part_rel_width` | `direct`, `direct_os`, `direct_tan_os` | 0.14 W/m2 |
| gust limit :1053: `MAX(0, (30 - ff)/15)`; `MIN(1, .)`; :1054 `MIN(gust, limit)` | positive part; `min_rel`; `min_rel` | `positive_part_rel_width`; `limiter_rel_width` twice | `ramp_zero`; `ramp_one`; `limit_min` | 0.029; 0.0062; 0.065 m/s (0.33 m/s in `gusts_3_t480`, where the gust is above 130 m/s) |
| gust formula :1045 | sister port `icon_nwp_util_phys` | widths of the nested `gust` config | its own bank; here `gusts_edges_nolimit` | 0.070 m/s |
| overlap parameter :1330: `MIN(exp, ratio)`; `MAX(1e-7, clc)` | smaller of two, from the exponential; `max_rel` | `positive_part_rel_width`; `limiter_rel_width` | `overlap_min`; `layer_floor` | 3.0e-4; 1.7e-11 |
| `MAX(clc, cover above)` :1326, :1337, :1343, :1349 | larger of two, from the cover above | `positive_part_rel_width` | `layer_larger` | 1.0e-3 |
| calibration :1366, :1368 `MIN(factor cover, power)`; `LOG(MAX(1e-7, cover))` | `min_rel`; `max_rel` | `limiter_rel_width` | `calib_low`, `calib_mid`; `sum_floor` | 2.6e-4, 3.3e-4; none (below) |
| :1370 `MAX(1e-7, sum)`; :1371 `MIN(factor, root)`; `MAX(0.05, clct)` | `max_rel`; smaller of two, from the root; `max_rel` | `limiter_rel_width`; `positive_part_rel_width`; `limiter_rel_width` | `sum_floor`; `total_root`; `root_floor` | 1.8e-10; 2.1e-3; none (below) |
| dry parcel :1634: buoyancy > 0; humidity below saturation | step in K; step over 1 % of the two humidities' sum | `temperature_width_K`; `comparison_rel_width` | `buoyancy_first`, `buoyancy`; `saturation` | 179 m, 179 m; 179 m (layer 200 m) |
| 0 C crossing :1677 | step of `273.15 - T`, search, interpolation | `temperature_width_K` | `zero_nose`, `zero_node`, `zero_none`, `zero_flat`, `zero_thin` | 1198, 4.8, 44, 845, 246 m |
| extrapolated 0 C level :1700 `MAX(0, .)` | C1 positive part over 0.1 K / (6.5 K/km) = 15 m | `temperature_width_K` | `extrapolated` | 2.2 m |
| Ri > 0.28 :1778-1783; `MAX(1e-6, u2 + v2)` :1776 | step over 1 % of (Ri + 0.28); `max_rel` | `comparison_rel_width`; `limiter_rel_width` | `richardson`, `richardson_start`; `wind_floor` | 9.0, 15.2; 9.5 m (layer 10 m) |
| cloud depth :2052 `MIN(1, .)` | `min_rel` | `limiter_rel_width` | `depth_cap` | 1.2e-3 |
| cover >= 0.5 :2077, base :2103-2116, step floor 0.001 :2113 | step 0.49 to 0.5; search; interpolation; `max_rel` | `comparison_rel_width`; floor `limiter_rel_width` | `cover_alone`, `cover_low_deck`, `cover_deck_edge`, `cover_pair`; `step_floor` | 0.39, 0.21, 4.5e-4, 0.012; 0.016 (floor alone 3.6e-5) |
| largest cover :2122 | larger of two | `positive_part_rel_width` | `column_larger` | 1.7e-3 |
| reduction factor :2147-2151: 0 below 200 hPa, cosine, 1 from 600 hPa | C1 positive part of the cosine; the join at 600 hPa is C1 in ICON already | `positive_part_rel_width` | `taper` | 1.0e-3 |

On the 45 other calls the largest gaps are 0.47 (modified cover), 0.003 (covers), 0.0025 (cloud depth), 1.6 kg/m2 (freezing rain of one step: ground one rounding error above 0 C, ICON counts nothing, the default all), 0.4 W/m2 (direct shortwave), 0.33 m/s (gust), 0.09 m/s (extreme gust), 10 m (boundary-layer height), 5.7 m (0 C level), and for the top of dry convection up to 1768 m in `output_hzerocl*` and 1590 m in `chain_2_output`. There the parcel is buoyant by 0.02 to 0.05 K at the
first level and not above, over ground at 1.5 to 2.6 km, and ICON's value for "no dry convection" is 0 m above sea level: the mean lies far below the surface (column 14 of `output_hzerocl1`: ICON 2615 m, default 847 m, surface 2490 m).
Vote S5 accepted this kind of value; the alternative is ICON's jump from 2615 m to 0 at the threshold, which RULE 5 excludes.

Two floors decide nothing at ICON's settings (vote S10): `SQRT(1 / MAX(0.05, clct))` is at least 4.4 where the floor matters and the factor it limits at most 4 (`max_calibfac_clcl`; with a larger setting it can decide), and
`LOG(MAX(1e-7, cover))` belongs to the arm of the MIN that is a thousand times larger there. They are smooth all the same; a test shows that they leave no gap, another differentiates the limiter itself there.

Exact in the default form because they do not depend on traced state (vote S6): `lcalib_clcov`, `itype_hzerocl`, `lflux_avg`, `itune_gust_diag`, the interval tests and the floors on time, `k400`, `k800` (set from the reference
pressure), the mountain mask (static orography), sea / land masks, `z < 3000 m` (nominal heights), the surface height in `MIN(0, z_ifc)`, the caps of the dry top at 3000 m and at the convective base (heights), convective
depth < 100 m and `hbas_con /= -500` (heights at integer level indices). `mbas_con`, `mtop_con`, `locum` (convection scheme) and `ktop_envel` (sub-grid orography scheme) are integers and a flag:
inputs without gradient (vote U4). In ICON they depend on the state; `ktop_envel` follows from wind and stability (`mo_sso_cosmo.f90` :989-1015). So the flag -500 and the cap of the dry top at the convective base stay jumps.

Invariants kept: covers in [0, 1] (to 4 rounding errors, as ICON's own sum); running extremes monotone, between the old value and ICON's; global = diffuse + direct shortwave at every width; -999 exactly where ICON writes it.
Broken inside the bands (vote U7): a cover, before the calibration, can lie below the cover of one of its layers, by at most 4/27 % of the sum of the two (0.003); global - upward = net shortwave, which ICON keeps wherever its direct flux is
not cut at 0, misses by the gap of the direct flux.

### Many levels in one band

The table above has one level per column in a band. The tests of a search count as independent (vote S3, kept by vote V2), so the chance that at least one of the levels in the band counts grows with their number; the covers before the
calibration lose a little at each pair of layers in the band. `port/many_levels.py`, job 11947853 (ICON = the hard limit):

| columns | ICON | default |
|---|---|---|
| 0 C level, melting layer from 1000 to 1500 m, ten levels 0.05 K (0.01 K) below 0 C | 1000 m | 1446 m (1498 m); ICON itself jumps to 1500 m when the layer warms by that much |
| 0 C level, 20 levels of 25 m, all 0.05 K (0.01 K) below 0 C | none: surface height 12 m | 425 m (128 m), a level that ICON finds at no temperature of such a column |
| modified cover, ten layers of cover 0.495 | 0 | 0.4945 (ICON 0.5 for cover 0.5) |
| total cover, 90 layers of 25 m, cover falling from 1.0 by 0.001 per layer | 1.0000 | 1.0000 (0.9128 before review round 1 of stage D, job 11947020) |
| total cover, 90 layers of 10 m, cover 0.5 in each | 0.5996 | 0.5996 (0.5025 before, job 11947328) |
| total cover, 4000 random profiles of 90 layers, 25 m (100 m) | | gap -0.005 to +0.003 (-0.003 to +0.003) |
| the same after a search for the worst column | | -0.021 (-0.006); in the worst column of 25 m layers the ratio of the covers is below exp(-dz / L) by less than 1 % of the sum of the two (the port's band) at 66 of 89 pairs of layers, so the cover grows downward at about the rate at which the overlap decays |

## Evidence (stage A)

Logs: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_diagnosis_column/oracle_<job>.log`.

| job | commit | what it shows |
|---|---|---|
| 11942468 | ee199dc052 | first build; crash on an unbound component (`rho` in `nwp_diag_for_output`), as O2 intends |
| 11942474 | 263543d7bc | 41 calls; all comparisons bitwise; 78 unreached lines or branches without a recorded reason, so the job failed |
| 11942502 | c09cb0e357 | 44 calls, all gates pass; first bank |
| 11942525 | 541d3932a5 | the same on another node (g209) against that bank: 1572/1572 items bitwise |
| 11942592 | e659417c3c | after the codex findings of review round 1: 92 census sites; stopped by its own new gate (one MIN / MAX line without a site) |
| 11942734 | 703684a4c2 | THE BANKED RUN (node g210), after the GLM findings: 45 calls, all gates pass except the comparison with the old bank, which this run replaces |
| 11942754 | 4e7e654a7e | the renewed bank rebuilt on another node (g080): all gates pass, `RESULT compare fix_oracle vs fixtures: 1601/1601 items (arrays of 45 files + meta.json) BITWISE equal` |
| 11942841 | 38714570de | after review round 2, only the census code changed: all gates pass (node g259); the banked fixtures do not move, `census.txt` was renewed from this job |

Decisive lines of job 11942841:

- `RESULT fixtures fix_oracle: 45 calls banked, 1.96 MB; problems: none`
- `RESULT compare fix_oracle vs fix_r8: 1601/1601 items (arrays of 45 files + meta.json) BITWISE equal` (the extracted text has no unsuffixed
  real literal), the same 1601/1601 for the coverage build and for a second run
- `RESULT selftest: 4/4 planted errors behave as expected` (one flipped bit; `temp` and `tempv` swapped in the binding changes `htop_dc` and `hzerocl`;
  `mbas_con` and `mtop_con` swapped changes `hbas_con` and `htop_con`; no swap changes nothing)
- `RESULT census fix_oracle: 91 sites (expected 91); sites with a required arm never taken: none` (`banked/census.txt`)
- `RESULT census exemptions: 24 sites; exempted arms that are taken after all: none`: at 24 sites an arm is not required (a tie no designed input hits, or
  an arm that cannot occur); the file gives the reason, and the job fails if such an arm is taken after all
- `RESULT census against the compiled code: 50 source lines with a MIN / MAX; never run by decision (coverage.txt): [('atm_phy_nwp/mo_util_phys.f90', '95')]; without a census site: none`
- `RESULT coverage total: 0 gaps without a recorded reason`
- `RESULT compare fix_oracle vs fixtures: 1601/1601 items (arrays of 45 files + meta.json) BITWISE equal` (fresh run against the committed bank)

## Evidence (stage B)

`compare_port.py` counts 522 arrays: every `out_*` array of the 45 calls except `alhfl_bs` (land surface), the four covers of the two `overlap1_*` calls
(replaced, above) and the column of the tracer without an integral. It fails if the port writes a field ICON does not write, or the reverse.

| job | commit | what it shows |
|---|---|---|
| 11943179 | 8a67ba93c1 | `RESULT port-vs-oracle hard, jit=False: 522 arrays of 45 calls, 522 BITWISE, 0 differ` (node g079; the first run of the port) |
| 11943180 | 8a67ba93c1 | the same with `jit=True` (node g161); arrays, time and time step are traced |
| 11943181 | 8a67ba93c1 | the repository functions of the table under Scope |
| 11943182 | 8a67ba93c1 | as shipped, see below |
| 11943192 | 8a67ba93c1 | 21 single changes of the port's source, each noticed by at least one call; the sets were read off this run, checked for plausibility and then frozen (vote R10) |
| 11943193 | 8a67ba93c1 | `RESULT sites 31, of which 1 observable on the bank` |
| 11943239 | 562c571391 | `tests/atmosphere/test_icon_nwp_diagnosis.py`: `16 passed` (node g079): the hard form eagerly and under `jit`, the 21 controls with their frozen sets, the stored repository differences, settings that raise, float32 stays float32 |
| 11943333 | c32f810ee5 | the same test file with numpy's AVX-512 loops off (`INDICATOR ... = 0.350248`): `16 passed` |
| 11943403 | 9315a558e5 | as shipped again, with the stricter checks of review round 1: same numbers, `0 zeros of the other sign` |
| 11943769 | 18cdd0cbd2 | the test file with the tests added in review round 1: `18 passed` |
| 11943928 | 0e007e7cc8 | THE FINAL MODULE (since 8a67ba93c1 only docstrings and the check on `kstart_moist` changed): `522 arrays of 45 calls, 522 BITWISE, 0 differ` with `jit=False` and `jit=True` |
| 11943929 | 0e007e7cc8 | as shipped: 494 and 273 of 522 bitwise, the same largest difference |
| 11943930 | 0e007e7cc8 | the final test file: `20 passed` |
| 11943931 | 0e007e7cc8 | contracts, inline coefficients, private imports, formulas: `1 failed, 714 passed` (`exner_potential_temperature`, two `dcmip` files of main); constants and saturation checks on this module: `4 passed` |
| 11943240 | 562c571391 | rule checks: `2 failed, 15678 passed`: `test_no_canonical_formula_reimpl[exner_potential_temperature]` fails on main as well; `test_param_specs` misses `__param_spec__`, a deliverable of stage C |

Plausibility of the mutant sets: the accumulation mutant is seen only by `stat_acc*`, the Richardson, 100 m, buoyancy and 0 C mutants only by the designed columns that sit on the
tie, the class-limit mutant by every call with cloud cover, the volume-factor mutant not by `moist_base` (factor 1). Two sets looked too small and were checked on the banked numbers:
"gust limit regrouped" is not seen by `chain_1_statistics` because there the two groupings agree in all 7 columns at the limit; "calibration over sea" is not seen there because only one
sea column is on the factor arm, and its product rounds to the same number.

As shipped, hard configuration (JAX's own `exp`, `log`, `cos`, no XLA flags, fp64, job 11943182, node g011; the DEFAULT configuration has the smooth gust formula of the sister port and is measured in stage C): 494 of 522 arrays bitwise eagerly, 273 under `jit`; the largest difference is 5.6e-16 of
the array's largest value (total cloud cover). No designed tie flipped on that node; on another processor one may, because XLA's code differs between CPU models.

## Evidence (stage C)

Counts since stage C: 52 banked calls, 613 arrays compared (stage B: 45 and 522).

| job | commit | what it shows |
|---|---|---|
| 11944497, 11944519 | 4ae8a7643a, 6d7c923b8f | the oracle with the band_* calls: every gate passes but the comparison with the old bank, which had 45 files. The 45 old files came out identical (`cmp`); `census.txt`, `coverage.txt`, `minmax_sites.txt` and `extract_manifest.txt` too |
| 11944922, 11945086 | 7ebf4cfc60, 37a470bd02 | the same after moving some band columns (direct shortwave, 0 C level, dry parcel); only `band_*` files changed |
| 11945191 | d1eb1e2953 | the final bank rebuilt, all gates: `RESULT compare fix_oracle vs fixtures: 1867/1867 items (arrays of 52 files + meta.json) BITWISE equal`, the same for the r8 build, the coverage build and a second run; `NWP_DIAGNOSIS_ORACLE_JOB_DONE` |
| 11945181 | d1eb1e2953 | hard limit of the smooth module: `613 arrays of 52 calls, 613 BITWISE, 0 differ` with `jit=False` and `jit=True` |
| 11945182 | d1eb1e2953 | `RESULT mutants 21 of 21 caught in exactly the expected calls` (hard form; the sets frozen in stage B) |
| 11945183 | d1eb1e2953 | `RESULT sites 30, of which 1 observable on the bank` |
| 11945184 | d1eb1e2953 | hard limit as shipped (no flags, JAX's functions): 583 of 613 arrays bitwise eagerly, 325 under `jit`; the largest difference is 5.6e-16 of the array's largest value. Gap table as shipped: no gap moves by more than 8.0e-10 m (dry top), 5.6e-16 (covers), 0 (all others) |
| 11945185 | d1eb1e2953 | `test_icon_nwp_diagnosis_smooth.py`: `331 passed` |
| 11945186 | d1eb1e2953 | `test_icon_nwp_diagnosis.py`: `20 passed` |
| 11945190 | d1eb1e2953 | both test files with numpy's AVX-512 loops off (`INDICATOR ... = 0.350248`): `351 passed` |
| 11945189 | d1eb1e2953 | 15 tests of the smooth form pass on the port and fail on one planted change each (stopped parcel in both precisions, vanishing fluxes, kinks, creeping extremes, covers above 1, the four enumerations, wind floor, mixed flag) |
| 11945187 | d1eb1e2953 | contracts, parameter specs, inline coefficients, constants, private imports, strict validation, reachability, parameter collector: `8314 passed, 2 skipped` |
| 11945188 | d1eb1e2953 | saturation, dispatch, formulas: `1 failed, 7419 passed, 2 skipped`; the failure is `test_no_canonical_formula_reimpl[exner_potential_temperature]`, two `dcmip` files of the branch's old base that this branch does not touch; main replaced those lines on 2026-12-24 (02d0f971c6), so the check should be green after the merge (not run) |
| 11945349 to 11945359 | 78c47cbf06 | the whole set again after a change of one docstring sentence: the same results line by line (613 of 613, 21 of 21, 331, 20 and 351 passed, 1867 of 1867, one known failure of the formula check) |
| 11945803 to 11945813 | 195f7d5054 | the whole set after the gradient tests also required finite outputs: 613 of 613 bitwise (eager and `jit`), 21 of 21 mutants, 30 sites, 583 and 325 of 613 as shipped, 331, 20 and 351 passed, 1867 of 1867, rule checks 8314 passed and 7419 passed with the one known failure; the added check fails on a planted NaN output (11945811) |
| 11946096 to 11946106 | adb036caee | the whole set again after the last change of a test: the same results line by line as in the row above |
| 11945118 | b74b0a89f2 | `pytest --collect-only tests/atmosphere`: 12838 tests collected, no error |

The searches are also checked without the port's formulas: 20 random columns each with up to 7 levels inside the bands, against the mean over all outcomes of independent tests (`itertools.product`), for the 0 C level, the
boundary-layer height, the modified cover and the dry top.

## Evidence (stage D)

| job | commit | what it shows |
|---|---|---|
| 11946416 to 11946426 | 8db990d88d | after the merge of main (bed73d6e67): 613 of 613 bitwise (eager and `jit`), 21 of 21 mutants, 583 and 325 of 613 as shipped, 331, 20 and 351 passed (the last with numpy's AVX-512 loops off), 1867 of 1867, rule checks 8332 and 7435 passed, none failed: the formula check is green with today's main |
| 11946998 | 8db990d88d | fresh columns: the 52 calls with every random seed shifted by 1000, 2000 and 3000, through the compiled ICON and the port: `613 arrays of 52 calls, 613 BITWISE, 0 differ` three times |
| 11947020, 11947135, 11947328 | module of 8db990d88d and drafts of the next | the gaps that add up (review round 1): total cover 0.91 where ICON has 1.00 |
| 11947442 | 7390ed8fe2 | bank with the moved band columns; only `band_moist.npz` and the switch labels in `meta.json` changed |
| 11947459 | 770028b379 | gap table: only `clct`, `clch`, `clcm`, `clcl` moved; largest 0.0029 |
| 11947493 | d9650bc618 | hard limit of the changed module: 613 of 613 bitwise, `jit=False` and `jit=True` |
| 11947495, 11947496 | d9650bc618 | `RESULT mutants 21 of 21 caught in exactly the expected calls`; `RESULT sites 31, of which 1 observable on the bank` |
| 11947497 | d9650bc618 | as shipped: 583 and 325 of 613 bitwise, largest difference 5.6e-16 of the array's largest value |
| 11947498, 11947499 | d9650bc618 | smooth tests `337 passed`, hard tests `23 passed` |
| 11947500, 11947501, 11947505 | d9650bc618 | rule checks `8332 passed`, `7435 passed`, layout, imports and names `3724 passed`, no failure |
| 11947694 | d9650bc618 | 23 planted changes: the test concerned passes on the port and fails on the change, among them the four of review round 1 and the three level indices |
| 11947504 | d9650bc618 | oracle rebuilt, all gates, 1867 of 1867 items of the new bank |
| 11947503 | d9650bc618 | both test files with numpy's AVX-512 loops off (`INDICATOR ... = 0.350248`): `360 passed` |
| 11947895 to 11947907 | 9c2b7864cb | the whole set again after review round 2: 613 of 613 bitwise (eager and `jit`), 21 of 21 mutants, 31 sites, 583 and 325 of 613 as shipped, smooth tests `339 passed`, hard tests `23 passed`, `362 passed` with the AVX-512 loops off, 23 planted changes, 1867 of 1867, rule checks `8332 passed` and `7435 passed`, layout, imports and names `3724 passed`, CI's lint selection clean, `tests/atmosphere` collected without error, `many_levels.py` with the numbers above. Later commits change docstrings and this file |

## UNCOVERED

Lines and branches of the extracted routines that no fixture reaches (`banked/coverage.txt`), all by decision:

- land: :406-457, the plant loops :523-528 and :741-747;
- weather code and precipitation type: :1564-1570, :1793-1853, :1945; `t_ice`: :1733-1739;
- optional calls of other units: :1865-1939 (the level index `k060` is only an argument of these calls);
- arms of `nwp_dyn_gust` for `itune_gust_diag` other than 4 (`mo_util_phys.f90` :93, :95, the untaken side of :97, :99): `calc_filtered_gusts` is called only with 4;
  all arms are in the bank of `nwp_util_phys`;
- compiler branches on two routine headers, the timer switch, and the false side of `ELSEIF (.NOT. lflux_avg)`, which cannot occur.

Not exercised although compiled: more than one block, column ranges that start after 1, tiles, single precision.

## Votes (Claude / GLM / codex; majority wins)

Round A (2026-12-24, before any code): question text and answers in `voteA_*` in the log directory; Claude's picks were written down first.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| Q1 | oracle form: A six whole routines copied byte for byte into a generated module, storage-only stubs; B whole file with stubs for all modules; C line ranges between hand-made declarations | A | A | A | A |
| Q2 | A types and binding by name generated from one table; B hand-written types, positional arguments | A | A | A | A |
| Q3 | dead maximum-random overlap: A bank it from a copy with the one PARAMETER changed, stage B compares it with the repo function and ports what is missing; B leave it out | A | A | B | A |
| Q4 | callees of other units: A empty stubs, outputs not banked, weather-code block not entered; B other | A | A | A (give the stubs valid storage) | A, with valid storage |
| Q5 | `nwp_statistics`: A run whole, land call off, bank and port all atmosphere arithmetic including freezing rain with `t_s`, `t_g` as inputs; B only the generic pieces; C other | A | A | A (name the bare-soil flux as excluded) | A, bare-soil flux excluded |
| Q6 | `t_ice` fill: A not applicable; B port | A | A | A | A |
| Q7 | the six other routines: A all not applicable, also `nwp_diag_global`; B port its two sums | A | A | A | A |
| Q8 | surface drag and boundary-layer height, not named by the coordinator: A port; B leave out | A | A | A | A |
| Q9 | fixtures: A as proposed; B change | A | B: all three 0 C variants | B: both flux modes, independent turbulence and radiation switches, calibration off, different first tracer levels, deep-atmosphere factor, all 0 C variants, freezing-rain ties | B, all additions made |
| Q10 | outputs prefilled with NaN, untouched cells and inputs asserted: A fine; B other | A | A | A | A |
| Q11 | names of directory, job file, port module `physics/icon_nwp_diagnosis.py`, test `test_icon_nwp_diagnosis.py`: A fine; B other | A | A | A | A |
| Q12 | what is missing | census of MIN / MAX arms | chained run in ICON's order; two runs compared | several Richardson crossings and a subcritical start level; planted bit and swapped bindings | all made |

Round R (2026-12-24, stage B): question text and answers in `voteB_*` in the log directory; Claude's picks were written down first. Codex and Claude had answered before the module was committed;
GLM's answer came while the first comparison ran and changed nothing.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| R1 | one module, A one function per quantity, ICON's call order only in the docstring and the comparison script; B one function per ICON routine | A | A | A | A |
| R2 | `nwp_statistics`: A dicts keyed by ICON's component names, tables {average: instantaneous}, missing field raises, unused one ignored; B NamedTuples | A | A | A (the comparison asserts the key set) | A |
| R3 | starting step: A static argument `start`, time may be traced; B deduced from a Python float | A | A | A | A |
| R4 | gust settings: A the existing `IconNwpUtilPhysConfig` as a nested field, `itune_gust_diag` other than 4 raises; B copied fields | A | A | A | A |
| R5 | dead maximum-random arm: A not ported if the repository function is within 2e-6 (rule fixed before the measurement), else ported; B port | A | A (with cover 1 among the columns: it is) | A | A: measured 1.0e-7, not ported |
| R6 | generalised overlap: A port as `lax.scan`, record the distance of ecRad's recursion; B other | A | A | A (with ecRad's `sharpness = inf`: done) | A |
| R7 | unknown `itype_hzerocl`, saturation set, `itune_gust_diag`: A raise; B follow ICON | A | A | A (the gust check only inside `filtered_gusts`: so it is) | A |
| R8 | level indices as arguments: A ICON's 1-based values; B 0-based | A | A | A | A |
| R9 | tests: bitwise for the port; stored repository differences to 1e-6 relative with a floor of 1e-12 | A | A | A | A |
| R10 | about 15 single-change controls, each with the exact set of calls that must notice, read off the first run and frozen | A | A (doubted the MAX swap: it is observable, 8 calls) | A | A, 21 controls |
| R11 | what is missing | operand order of every site; as-shipped measurement | designed columns on the guards (cover 1, latitude +-90 degrees: present); a control of the call order (added); width arguments now | sequences replayed; safe denominators in unselected branches (done for the 0 C level) | all made except the width arguments: a parameter that does nothing is against the repository's rules, stage C adds them with their meaning |

| R12 | (review round 1) `kstart_moist` = the lowest level: A leave the loud error and document it; B return ICON's "none" value and take the old boundary-layer height as an argument | A | A | A | A |
| R13 | (review round 2) the error of R12: A a check that names `kstart_moist` and also refuses values below 1, which would slice from the wrong end; B the message of `argmax` | A | A (its proposal) | A | A |
| R14 | (asked after the code was written, `voteC_*`) names: configuration fields = ICON's namelist names with unit suffixes, `IconStatisticsSetup` and its switches, state and result tuples, flux tables, `ICON_NWP_DIAGNOSIS_HARD_LIMIT`: A fine; B other | A | A | A | A |
| R15 | (as R14) `__physics_contract__` already at this stage, `differentiable` False until the smooth default exists: A fine; B stage C | A | A | A | A |
| R16 | (as R14) tests beyond the comparison, none with a tolerance: float32 stays float32 on six calls, same-step gust in the statistics, starting step keeps the gust, unused level indices, missing field: A fine; B drop some | A | A | A | A |

Round S (2026-12-24, stage C): question text and answers in `voteS_*` in the log directory; Claude's picks were written down first, no code existed.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| S1 | widths: A four fields with the sister ports' names and defaults (0.1 K, 0.01, 0.01, 0.01), no `presence_width`, the gust config keeps its own; B other | A | A | A | A |
| S2 | larger of two model values: A `old +` C1 positive part, never above MAX, never below old; B two-sided `max_rel` | A | A | A | A |
| S3 | searches: A chain of C1 weights, result = weighted mean of the per-level answers; B other | A | A | A | A |
| S4 | interpolation denominators: A floor `w/2`, exact from `w` on, ICON's 0.001 kept where larger; B other | A | A | B: the same, and ICON's floor smooth too (`max_rel`) | A, written in codex's form: it is the same number at the default widths and has no kink at other ones |
| S5 | nothing found: A heights take part in the mean, -999 never; B no fallback is blended; C all are | A | A | B: as A, and return numerator and probability of the 0 C level separately | A; no extra outputs |
| S6 | exact because not traced state: heights, level indices, time, masks: A fine; B other | A | A | A | A |
| S7 | side of the one-sided bands: A the tie keeps ICON's answer; B other | A | A | A | A |
| S8 | freezing rain: A two tests instead of the MIN, OR and AND of weights; B other | A | A | A | A |
| S9 | modified cover: A mean of the reduction factors; B factor of the mean base pressure | A | A | A | A |
| S10 | two floors that never decide: A smooth, test that they leave no gap; B keep hard | A | A | B: smooth, no-gap test, and `check_grads` on the limiter itself | A, with codex's extra test |
| S11 | band_* calls through the oracle, places in the bands, outside census and mutant sets: A fine; B other | A | A | A | A |
| S12 | numbers in the tests: gaps 1e-6 relative, 1e-12 absolute; `check_grads` order 1, both modes, eps 1e-4 of a band, 1e-5; jit 1e-12 relative; covers in [0, 1]: A fine; B other | A | A | B: the same numbers, derivatives asserted non-zero, coupled switches against an independent value | A, with both additions |
| S13 | `__param_spec__`: A every float excluded with a reason; B other | A | A | A | A |
| S14 | `MAX(1e-6, wind2)`: A two-sided limiter, tested together with the Ri switch; B other | A | A | A | A |
| S15 | what is missing | sweeps across the band | derivative continuity at the band edges, gaps that vanish with the width, equal -999 masks | analytic checks at ties, overlapping searches, reversed levels, repeated extremes; mutants of the smooth form | made in this form: derivative continuity by a sweep across each band (ties and edges are on it, not separate formulas), convergence at bands 1e-6 as wide (not the proportional law), -999 masks, enumerations, 1000-step extremes, 8 mutants of the smooth form. Not made: monotony of each weight across its band |

Round T (2026-12-24, after review rounds 1 to 5 of stage C, all A; GLM's letters in `reviewC3_glm.answer.txt` and, for T8, `reviewC4_glm.answer.txt`; text in `reviewC2_votes.md`, picks in `voteT_claude.txt`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| T1 | larger of two values at 0 and 0: A keep the isolated kink, derivative 1, stated; B an absolute floor in the band (no gradient for dry columns); C other | A | A | A | A |
| T2 | direct shortwave: A band relative to the norm of the three terms; B other | A | A | A | A |
| T3 | extrapolated 0 C level: A band 0.1 K in height (15 m); B other | A | A | A | A |
| T4 | numbers of the added tests: along the path through a band the largest step of the derivative falls below 0.7 of its value when the spacing is halved (801 points); bands 1e-6 as wide leave no gap above 1e-7 of the largest value; enumeration to 1e-12 (0 C level, cover), 1e-10 (Ri), 1e-9 (parcel); limiters at eps 1e-6 to 1e-5; covers at most 1 + 4 rounding errors; coupled floor to 1e-6: A fine; B other | A | A | A | A |
| T5 | floor (1e-10 W/m2)^2 under that norm (after review round 3): A fine; B other | A | A | A | A |
| T6 | remaining settings: derivative differs from the hard form's by more than 1e-5 of itself in at least 3 of 4 band columns; limiters differentiated at 0.985, 0.997, 1.003, 1.015 of the limit and 1.003, 1.008, 1.012, 1.025 of the old value; path from -1.5 to 1.5 band widths; direct shortwave with an old average of +-1e-9 W/m2 net, derivatives equal to 1e-8, and float32 fluxes 0, 1e-25, 1.005e-25 W/m2; 1000 steps of a running extreme from 0.1 m/s or 0.05 K off its limit; enumeration seeds 1 to 4, 20 columns, 7 levels; coupled columns with a weight between 0.05 and 0.95; float32 gradients on the 7 band calls and 6 others: A fine; B other | A | A | A | A |
| T7 | names and signatures added in stage C: `NWP_DIAGNOSIS_WIDTH_FIELDS`, `port/smooth_gaps.py`, the smooth test file and its table, the configuration as first argument of `cloud_depth`, `modified_cloud_cover`, `boundary_layer_height`, bank files `band_*`: A fine; B other | A | A | A | A |
| T8 | band columns placed or moved after vote S11: `zero_none` on ground at 700 m, `buoyancy_first` with the surface at -20 m (a fallback of 0 m would hide a wrong weight), `extrapolated` with the 0 C level p x 15.4 m above sea level, direct shortwave net 50 + 0.99 p, down 80, up 30 W/m2: A fine; B other | A | A | A | A |

Round U (2026-12-25, stage D, asked with review round 1; Claude's picks in `voteU_claude.txt` were written first, no code existed). Letters of codex in `reviewD1_codex.out`, of GLM in `reviewD1_glm.answer.txt`.

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| U1 | overlap loop, larger of layer and cover above: A `old` = the cover so far; B other | A | A | A | A |
| U2 | overcast sky, `MIN(factor, root)` at its tie gave 0.9975: A keep and state it; B one-sided, exact at the tie; C other | B | B | B | B |
| U3 | `cloud_cover`, `column_integral`, `dry_convection_top` with a level index below 1: A the ValueError of vote R13, one helper; B leave | A | A | A | A |
| U4 | `ktop_envel` is not static orography: A stays an integer input, texts corrected; B other | A | A | A | A |
| U5 | test of U1: falling covers equal to ICON's to 1e-12, a rising one between ICON's - 0.003 and ICON's: A fine; B other | A | A | A, and layers of equal cover | A, with codex's row |
| U6 | settings of older tests that no vote named: column of the stopped parcel (layers of 1 and 25.5 km, 290 K); level values drawn in the four enumeration tests (3 K, 0.02 to 0.08 K below 0 C; Ri / 0.28 = 0.5, 2, 1.004 to 1.016; cover 0.1, 0.9, 0.492 to 0.498; buoyancy +-1, 0.03 to 0.07 K); the calls each of the 8 mutants of the smooth form must move; 1e-12 as "no gap" when a gap is attributed to one width: A fine; B other | A | A | A | A |
| U7 | broken invariants (cover below a layer's own, net shortwave) named in docstring and here: A fine; B other | A | A | B: the second only where ICON does not cut the direct flux | A, in codex's wording |

Round V (2026-12-25, stage D, on findings of review round 1; codex proposed V1 and V3 there; Claude's picks in `voteV_claude.txt`; asked with review round 2; `reviewD2_codex.out`, `reviewD2_glm.answer.txt`).

| id | question | Claude | GLM | codex | result |
|---|---|---|---|---|---|
| V1 | overlap parameter `MIN(exp, ratio)`: A one-sided, exact where exp <= ratio (layers of equal cover); B two-sided as before; C other | A | A | A | A |
| V2 | many levels in one band: A keep the independent tests of vote S3, state the consequences with numbers; B one common random threshold for all levels of a column (keeps an isothermal column free of crossings, but its weights are minima over levels and have kinks where two levels are equally warm); C other | A | A | A | A |
| V3 | limiter test: at least 2 of the 4 places must have a derivative more than 0.01 from the hard form's (a hard MAX passed before): A fine; B other | A | A | A | A |
| V4 | names and settings added in stage D: `_smaller`, `_index`, `port/many_levels.py` (prints only; profiles, seed 0, 400 steps), tests `test_overlap_gaps_do_not_add_up_over_the_levels`, `test_an_overcast_sky_stays_overcast` (to 4 rounding errors), band columns `overlap_min` and `total_root` at 0.2, 0.4, 0.6, 0.8 of the one-sided band, `layer_larger` with the lower layer larger: A fine; B other | A | A | A | A |
Votes on single numbers fixed in the tests: 522 then 613 arrays, 45 then 52 calls (counts); 2e-6 (R5); 1e-6 and 1e-12 (R9, S12); 1e-4, 1e-5, 1e-12 (S12); 1e-12, 0.003 (U5); 0.01 (V3).

Choices of all stages: VOTED, in the tables above. ASKED (user): atmosphere only (Scope). UNASKED: none.

## Review record

Harness review, round 1 (commit 541d3932a5; codex job 11942526, GLM in two parts; answers in `reviewA1_*` in the log directory). Both: FIX.

| finding | by | settled |
|---|---|---|
| after a reset the sequence kept the old `gs_tke`; ICON resets all five fields | codex | true; after a reset the TKE sequence starts from zeros in all five fields, the gust sequence in its three averages (the gust itself is kept, as in ICON); bank renewed |
| saturation coefficients fixed to set 1 | codex | true; `itype_satpres_coeffs` is a configuration variable, new run with set 2 and a parcel between the curves |
| census counted freezing-level pairs after ICON's CYCLE; the tie T(k-1) = `tmelt` was never reached | codex | true; counted as ICON walks, column added (4 cells on the tie now) |
| census counted nominal heights after ICON's EXIT | codex | true; counted as ICON walks |
| MIN / MAX sites without a census (variant, `calcmod`, slope fluxes) | codex | true; one site per compiled line, checked against the disassembly |
| `cumsum` may re-associate | codex | true; rule D15 changed |
| the planted bit did not go through the comparison command | codex | true; it does now |
| zero fill comes from a stub | codex | the driver now asserts +0 in every cell of the starting step; ICON's own routine assigns `0.0_dp` in a loop (`mo_fortran_tools.F90` :1485, :1584) |
| `k060` has no setter | GLM | no effect: it is read only as an argument of the empty stubs (:1867, :1880, :1905, :1918, :1935); recorded under UNCOVERED |
| `prev_*_reset` not read back | GLM | no effect: ICON's routines only read them (:977, :980, :3151, :3154); recorded above |
| configuration left over from the previous call | GLM | it cannot be: the driver sets every variable before every call; now asserted against the wrapper's list |
| variables without a setter (`inwp_gscp`, `lhave_graupel`, ...) | GLM | they gate only code listed under UNCOVERED |
| `mo_math_constants.f90` not in the sha list | GLM | not needed: the job refuses unless that external sits at ICON's own commit without local edits; the commit is in `manifest.txt` |
| `tracer_off` before the tracers are bound | GLM | guard added |
| 62 against 63 sites | GLM | two different counts; replaced by the check against the disassembly |
| hand-typed argument order | GLM | calls use keywords now |
| `iadv_slev` left over when no tracer integral is bound | GLM | no effect: the loop runs over `SIZE(tracer_vi_ptr)`, which is 0 then |
| `stat_*` bank `itune_gust_diag` = 1 and `lenabled_ccov` = 1 without gust or cloud arrays | GLM | right as banked: ICON calls the gust routine only for 4 (:180) and the integrals only for `is_les_phy` (:192), which is 0 |
| height arrays of the designed columns disagree | GLM | intended; stated under Fixtures |
| `nwp_statistics`: every accumulated field was allowed to change | GLM | true; the set now follows from the switches of the run |
| a swap might change nothing | GLM | no: the self-test names the outputs that must change |
| constants not checked for NaN | GLM | check added |
| starting-step test is a guess | GLM | no: `p_sim_time <= 1.e-6_wp` is ICON's test (:279, :985, :3157) |

Round 2 (commit 1b38714c57; codex job 11942760: FIX; GLM: SHIP with two nits; answers in `reviewA2_*`). The other round-1 settlements were confirmed by both.

| finding | by | settled |
|---|---|---|
| four census sites exempted a tie as "never hit" although the bank hits it (8, 8, 24, 50 times) | codex | true; these ties are required now, and the job fails if an exempted arm is taken |
| cloud depth: the MIN at :2052 was counted from the capped output | codex | true; counted from the uncapped depth, all three arms required (352, 1, 2) |
| the envelope-wind tie in the gust function was planted, not measured | codex | true; now read from the text of the extracted call, and labelled so |
| "both sequences start from zeros" is wrong for the gust itself | GLM | true; row above corrected |
| the scan for `oracle_set` cases relies on its END line repeating the name | GLM | left: if that line changed, the job would stop with a message, not pass |

Round 3 (commit 611aca3df0, the round-2 changes only; codex job 11942978: SHIP, no findings; GLM: SHIP, one wording nit, corrected; answers in `reviewA3_*`).

Port review (stage B), round 1 (codex on commit c32f810ee5, job 11943331; GLM in two parts on the same code; answers in `reviewB1_*`). Both: FIX. No finding changed a number of the port.

| finding | by | settled |
|---|---|---|
| with `kstart_moist` = the lowest level the two searches look at an empty range | codex | true: `argmax` raises a `ValueError`, ICON returns its "none" value or leaves the old height. Documented (docstrings, D10, D12), vote R12 |
| the test on an unknown saturation set would pass without the check, because its arrays do not fit | codex | true; every such test now matches the message and runs the same call with a known setting |
| the starting step of the gusts is banked with an undefined gust, so a port that clears it would pass | codex, GLM | true; new test with a finite gust |
| `--shipped` could hide a value that is finite on one side only, and had no key check | codex | true; it shares the strict checks of the comparison now. Repeated: same numbers (job 11943403) |
| `--shipped` measures the hard configuration, not the default one | codex | true; said so in the script and above. The default is stage C |
| who resets the running extremes and averages | codex, GLM | ICON's reset action (`mo_nh_stepping.f90` :1709) sets them to `resetval` (`mo_nwp_phy_state.f90`) and then moves `prev_*_reset`; docstrings name the caller and the values. GLM's reading that ICON never clears them does not hold |
| call order, sign of upward fluxes, unit of averages in the docstring; 43 / 50 / 62 sites | codex | corrected |
| MIN / MAX operands are not in the order of the Fortran text | GLM | right and intended: `MAX(1.e-6, x)` is compiled with destination `x` at :167 and with destination `1.e-6` at :977 (`banked/minmax_sites.txt`); the port follows the instruction |
| resolved-drag averages inside a loop over soil levels; no call with `lcalc_extra_avg` | GLM | an artefact of the pasted excerpt: they follow that loop (:534-561), and three calls have the switch on |
| `mbas_con` = 0 in a column without convection reads outside the array | GLM | no effect: JAX fills with NaN or wraps, and the column gets -500; new test |
| the cover without calibration is never compared | GLM | it is, by `moist_nocalib` |
| a NaN inside the column lets ICON leave the boundary-layer height unset | GLM | NaN inputs are outside the scope (Fixtures) |
| a freezing level exactly at the surface height | GLM | cannot occur with layers of positive thickness (D10) |
| other `itype_hzerocl` raise | GLM | voted (R7); said in the module docstring now |
| `ktop_envel` = 1 wraps to the lowest level | GLM | ICON reads outside the array there; the docstring requires at least 2 (D20) |

Round 2 (codex on commit 18cdd0cbd2, job 11943770: SHIP, "No remaining arithmetic bug found"; answer in `reviewB2_codex.out`): one remark, that the first inactive column of the new test on level indices was also a thin
cloud; it is a deep one now. 
GLM on the code of the same commit (answer in `reviewB2_glm.answer.txt`): all settlements of round 1 right, "No number of the port changes"; verdict FIX for three texts and guards:

| finding | settled |
|---|---|
| "the gust itself is not reset" against "`gust10` is reset to 0" reads like a contradiction | two fields: `dyn_gust` keeps its value, the running maximum `gust10` is reset; both named now |
| `--shipped` prints a difference of 0 if ICON's array is all 0 or NaN | true; such a case counts as infinite now |
| `kstart_moist` outside its range: an unclear error at the lowest level, and a silent wrong slice below 1 | true; one check with a clear message, vote R13, two test cases |

Round 3 (commit 0e007e7cc8, the difference since round 2 only; codex job 11943932: SHIP, no findings; GLM: SHIP, no findings, one remark that the evidence table lacked the final runs, added; answers in `reviewB3_*`).
The commit that records this round changes RULES.md only.

Smooth default (stage C), round 1 (commit b0029dd877; codex job 11944873; answers in `reviewC1_*` in the log directory). Codex: FIX.

| finding | by | settled |
|---|---|---|
| direct shortwave: the band `0.01 (abs(net) + ...)` has a kink at net = 0 while the direct flux is inside it (80 down, 81 up) | codex | true; the band is relative to the norm of the three terms now, new test at that point |
| extrapolated 0 C level: with the lowest level at 0 m the relative band is empty at 0 C and the kink of `MAX(0, x)` stays | codex | true; the band is 0.1 K in height, 15 m, so it never closes |
| larger of two values, both 0 (no rain so far): no linear derivative there | codex | true and kept, vote T1: no form that is exact outside a RELATIVE band can be C1 at 0 and 0; ICON's value, derivative 1, as in the sister port (`icon_nwp_util_phys`, votes V14 and S2 there). Stated in the docstring |
| docstring: 1.6 kg/m2 of rain cannot fall in 300 s at 3e-3 kg/m2/s | codex | true, that was the rate of one of the two rain terms; reworded |
| no test would see a NaN gradient in float32 | codex | true; new test on 13 calls |
| "each mutant leaves the hard form as it is" is wrong for the reversed search | codex | true; reworded before the answer came |

Round 2 (codex on commit 3aa0f18f6a, job 11945016; answers in `reviewC2_*`): the five other points of round 1 settled, votes T1 to T4 all A; FIX for two points.

| finding | by | settled |
|---|---|---|
| dry top: the smooth form let a stopped parcel cool on; lifted through 26 km it passes the pole of the saturation curve (35.86 K), overflow and NaN derivatives from a level that does not count | codex | true for such a grid (in ICON the search ends near 4.5 km); the parcel keeps its temperature where its weight is 0, as in ICON; new test in both precisions, it fails without the change |
| direct shortwave in float32: the squares of fluxes of 1e-25 W/m2 are 0, the norm too, and a negative residual comes out | codex | true; `jnp.hypot` first, whose derivative overflows there (round 3), so now a floor of (1e-10 W/m2)^2 under the root; new test of value and derivative, it fails with either earlier form |
| evidence cites a job in which one test had failed | codex | true; the table names the jobs on the final commit now |
| the comment on the mutants still wrong for the second one; "all made" in S15 too strong; dry-top gap within a layer 200 m, not 180 m | codex | reworded |

Round 3 (codex on commit b74b0a89f2, job 11945131, `reviewC3_codex.out`): the points of round 2 settled; FIX for the derivative of `jnp.hypot` in float32 (row above); a call that mixes float64 temperature with float32 humidity
fails in the scan of the dry parcel: true, the docstring asks for one floating-point type now.

Round 4 (codex on commit d1eb1e2953, job 11945192, `reviewC4_codex.out`): SHIP, vote T5 A; one nit: the 4/27 % of the direct shortwave refer to the norm with its floor (worded so now).

Round 5 (codex on commit 78c47cbf06, job 11945348, `reviewC5_codex.out`; one docstring sentence and this file had changed): SHIP, vote T6 A; four remarks on wording in this file, corrected.

GLM on the code of commit b0029dd877 (`reviewC1_glm.answer.txt`; it answered after round 3): SHIP.

| finding | settled |
|---|---|
| docstring rate of the freezing rain | corrected before (codex round 1) |
| the test that a gap belongs to its width would pass if an arm were missing in the table | no: `rec[f]` raises `KeyError` then; an output missing in an arm means "no gap", and the table itself is compared key by key |
| 0 C level: weight 0 at a crossing in float32 for T 1e-21 K below 0 C | cannot occur: temperatures are in K, neighbouring float32 numbers there are 3e-5 K apart, the weight is 3e-7 |
| the corner of the cosine at 200 hPa is not named in the docstring | added |
| the join at 600 hPa is C1 only because the cosine is 1 with slope 0 there | comment added |

GLM on the code of commit d1eb1e2953 (`reviewC2_glm.answer.txt`): FIX for one point, which is not there; the invariants of the searches, the bounds and the exactness outside the bands checked and confirmed.

| finding | settled |
|---|---|
| `test_switch_gradient_at_the_default` has eps 1e-4, vote T4 says 1e-6 to 1e-5 | two tests: the switches follow vote S12 (1e-4 of a band), T4 is about the limiters, `test_gradient_of_the_limiters_themselves` has 1e-6 |
| direct shortwave for 50, 80 and 30 W/m2: 0.147 W/m2, not 0.14 | true for the bound; 0.15 in the docstring (the 0.14 of the switch table is the measured gap of the band column) |
| `nansum` in the gradient tests hides an output that becomes NaN | true; both tests require each output to be finite where ICON's is now |
| dry top: a parcel with a weight above 0 lifted through a layer of 25 km or more can pass the pole of the saturation curve (depends on its temperature) | true, and the hard form has the same formula; out of scope, no layer below 4.5 km is that thick |
| -500 and -999 are compared exactly | flags, stated in the docstring |

Last round, on commit 195f7d5054: GLM (`reviewC3_glm.answer.txt`, the settlements above and votes T1 to T7) SHIP; codex (job 11945814, `reviewC6_codex.out`) SHIP, with two nits: "can pass" in the row above, and the gradient tests now
require the complete set of outputs too.  On that difference (commit adb036caee): GLM (`reviewC4_glm.answer.txt`) and codex (job 11946107, `reviewC7_codex.out`) SHIP, vote T8 A.

The mutant "dry top: not found not counted" was not noticed by the band columns, because their fallback height was 0: the columns of `buoyancy_first` lie below sea level now (bank renewed).

### Stage D, the whole branch

Round 1 (commit 8db990d88d; codex job 11947128, `reviewD1_codex.out`; GLM `reviewD1_glm.answer.txt`). Both: FIX. Before the prompts were sent the reviewer who took over the branch had found U1 to U4 and U7; they were in the prompts.

| finding | by | settled |
|---|---|---|
| overlap loop: the smooth cover so far sinks towards the layer's at every level, 0.913 against 1.000 in 90 layers of 25 m | stage D, confirmed by both | true; vote U1, new test, bank and gap table renewed |
| overcast sky gives 0.9975 | stage D, both | true; vote U2, new test |
| overlap parameter: thin layers of equal cover sit inside the two-sided band at every level | codex | true: 0.5025 against 0.5996 (90 layers of 10 m, cover 0.5); one-sided now, vote V1, new test |
| a column that is everywhere just below 0 C gets a 0 C level; ten layers of cover 0.495 count as significant cloud | codex | true, a consequence of independent tests (vote S3); numbers in "Many levels in one band" and in the docstring, vote V2 |
| level index 0 slices from the wrong end | stage D, both | true for the integral (silent); the other two stop with an unclear shape error; vote U3, three test cases |
| the band of U2 is not only near an overcast sky | codex | true (cover 0.53 with calibrated layers can be in it); no text says so |
| the limiter test passes with a hard MAX at the floor 0.05 | codex | true; the test compares with the hard form's derivative now, vote V3; it fails with the hard MAX (job 11947694) |
| "None is broken" and `ktop_envel` as static orography | stage D, codex | true; votes U4, U7 |
| handoff still asks for the merge | codex | done; text renewed |
| `start=True` returns no averaged flux | GLM | right as it is: ICON's starting step writes only the extremes (:279-330); bitwise on `stat_start`, `stat_start_all` |
| the same tie in the cloud depth (exactly 700 hPa) and in the gust limit | GLM | true, at most 0.25 %; the docstring excepts two-sided MIN and MAX from "ICON's answer at the tie", and these ties are single points, not a common state |
| the flag -500 and the 100 m test stay jumps | GLM | true; they are tests on integer indices; said in the switch section now |
| `ktop_envel` = 1 wraps | GLM | known (D20), the docstring asks for at least 2; an array cannot be checked under `jit` |
| the sign of the standard lapse rate is not asserted | GLM | a constant of `constants.py`, -6.5e-3 K/m |

Round 2 (commit 34b8767f98; codex job 11947820, `reviewD2_codex.out`: FIX; GLM `reviewD2_glm.answer.txt`: SHIP). Votes V1 to V4 all A.

| finding | by | settled |
|---|---|---|
| "an overcast sky keeps ICON's total" is too broad: layers of 0.99 and then 1 give up to 0.003 less than 1 | codex | true; docstring limited to layers of equal cover and to the calibration step, new row in the overlap test; the arithmetic stays |
| "never more than the ratio" in the docstring of the overlap parameter holds for ICON only | codex, GLM | true, reworded |
| the freezing-rain sum keeps the gap of every step | codex | true, said in docstring and switch table |
| "the first level wins almost surely" is not what independent tests do; the search does not show what its worst columns look like | codex | reworded; `many_levels.py` prints at how many pairs of layers the ratio is inside the band (66 of 89, so "every layer" became "most layers") |
| no gradient test of `_smaller` itself | GLM | row added to the limiter test |

Round 3 (commit 9c2b7864cb, the difference to round 2: texts, two test rows, one printed count; codex job 11947908, `reviewD3_codex.out`: FIX; GLM `reviewD3_glm.answer.txt`: SHIP).

| finding | by | settled |
|---|---|---|
| "layers of equal cover keep ICON's total" does not hold after the calibration, whose own limit is two-sided | codex | true; the sentence is about the overlap now |
| "almost certain that one of them counts" is wrong for many small weights; the covers lose only before the calibration | codex | true, reworded |
| the search shows growth at about the rate of the overlap, not exactly at it | codex | true, "about" added |
| the 66 of 89 need their criterion; the gaps of the freezing-rain steps can cancel; 0.99 and then 1 is not about the tie | GLM (nits) | worded so |

Round 4 (commit 51309335dc, sentences only; codex job 11948229, `reviewD4_codex.out`: SHIP; GLM `reviewD4_glm.answer.txt`: FIX).

| finding | by | settled |
|---|---|---|
| layers of equal cover near 1e-7 do not overlap exactly as in ICON, because of the two-sided floor | codex (nit) | true (a cover of 1e-7), said in docstring and above |
| "a layer of cover 1 under one of 0.99 loses up to 0.003 in the overlap" is false, the loop never lowers a total | GLM | measured: ICON 1, default 0.9976 (job 11948316). The loss is in the MAX of the loop, not in the MIN the sentence stood next to; the sentence names the place now |
| 22 or 23 planted changes in job 11947694 | GLM (nit) | 23 lines `FAILS` in its log |
| the handoff names a file and a state that come with the last round | both (nits) | intended: that file is written when both have answered |

## OPEN FOR COORDINATOR

1. Top of dry convection over high ground: ICON writes 0 m above sea level where there is no dry convection, so the differentiable default passes through heights below the surface where the parcel is buoyant by less than 0.1 K at the
   first level (up to 1.8 km from ICON on the synthetic columns). Whoever uses `dry_convection_top` as an output field, not in a loss, should set the widths to 0. No decision needed now.
2. `clct` near clear sky: where the sum of the three class covers is far below 1e-7, `MAX(1e-7, sum)` makes ICON's calibration factor smaller than 1 (below 2.5e-8 for low cloud over land); kept as it is.

## HANDOFF

Branch `feat/icon2-nwp_diagnosis_column`. Stages A to D are done: review by codex and GLM, pull request open; evidence by job in the tables above. The last round, on the commit that holds this sentence, is recorded in
`icon_port_jobs/scope2/nwp_diagnosis_column/verdicts.txt` and in the pull request. Next: independent audit (stage E). Open votes: none.

- `origin/main` was merged once, on 2026-12-24 (bed73d6e67, main at 8816cc2c40), as the coordinator allows; the only change it needed was the new place of `column_mass_integral` in `compare_port.py --replaced`.
- `icon_port_jobs/scope2/nwp_diagnosis_column/finalD.sh` submits the whole verification set on the commit of the job tree (12 jobs; the AVX-512 one takes 14 minutes, the others up to 6).
- Moving a band column means: edit `fixtures.py`, run the oracle job, copy `band_*.npz`, `meta.json` and `manifest.txt` from its output directory into `banked/`, run `port/smooth_gaps.py` for the gap table.
- The smooth tests take about 4 minutes on 4 cores (the table 1 minute, the mutants of the smooth form 2 minutes), the hard ones 3 to 4 minutes.
