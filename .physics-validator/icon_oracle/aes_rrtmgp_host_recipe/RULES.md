# ICON-AES radiation host layer around RTE+RRTMGP — ForTress rules (CLAUDE.md RULE 6)

Scheme key `aes_rrtmgp_host_recipe`. Status: stages A (compiled oracle), B (hard-form port, bitwise), C (smooth
default, tests, records) and D (review by codex and GLM) done, pull request open; two independent audits (E) found no defect
in the port, only gaps and errors in the records, settled in stage R (Review record; HANDOFF at the end).
"Bitwise" for the port means everywhere in this file: at the hard limit, in fp64, with glibc's `pow` / `log` / `tanh` / `atan2` and the
fixed XLA flags `--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`, except one subnormal cell. With XLA's own functions and
default flags 315 of the 1379 compared arrays differ from ICON, by at most 1.5e-13 relative (Evidence).
Port: `packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_aes_rad_host.py`. Nothing calls it.

What this scheme is. ICON-AES computes radiation with the external RTE+RRTMGP library. Six ICON
files prepare the library's inputs and post-process its fluxes: half-level temperatures, gas volume
mixing ratios, a 0/1 cloud mask and cloud water paths, droplet and ice particle sizes, cloud
inhomogeneity factors, pressure and temperature limits, band albedos, the solar irradiance per
band with a day/night factor, the split of the surface shortwave flux into visible / PAR /
near-infrared parts, and heating as flux differences. The radiative transfer itself (gas optics,
cloud optics, `rte_lw`, `rte_sw`) is the library and is NOT part of this scheme.

Oracle. ICON release-2026.10-public, commit 7de853356c. The six files of `src/atm_phy_rte_rrtmgp/`
(`mo_rte_rrtmgp_radiation.f90`, `mo_rte_rrtmgp_interface.f90`, `mo_cloud_gas_profiles.f90`,
`mo_fluxes_icon.f90`, `mo_radiation_general.f90`, `mo_radiation_solar_data.f90`) are compiled
WHOLE and byte-unmodified, together with ICON's own `mo_aes_rad_config.f90`,
`mo_aes_cop_config.f90`, `mo_aes_cov_config.f90`, `mo_coupling_config.f90`, the constants
(`mo_physical_constants`, `mo_granules_phys`, libiconmath a66ba16b `mo_math_constants`).
gfortran 10.2.0, `-O0 -ffp-contract=off`; a `-fdefault-real-8` control build and a `--coverage`
build. The three files with PRIVATE leaf routines get the cpp define `-DPRIVATE=PUBLIC` (vote V1):
no byte of the file changes, the module default access becomes PUBLIC so the wrapper can call the
leaves. sha256 of every compiled ICON file is in `banked/manifest.txt`.

Coordinator rule (binding): the oracle covers only the host-side routines on their own inputs and
outputs; RTE+RRTMGP is never compiled or called and nothing is compared through the radiation
core. `stubs.f90` therefore replaces the library (and the ICON framework) by storage-only
stand-ins: a stand-in RECORDS what the host passes in, or HANDS BACK arrays the fixture supplies,
and appends its name to a call log. No arithmetic of the scheme is typed in `stubs.f90` or
`oracle_wrapper.f90`, and no banked value comes from arithmetic typed in `run_oracle.py`: its
self-check re-evaluates simple host expressions in NumPy only to CHECK the wiring (vote V17).

Harness files: `stubs.f90`, `oracle_wrapper.f90` (C entry points; arrays travel through a keyed
store whose keys are ICON's dummy-argument names, every ICON call uses keyword arguments),
`fixtures.py` (inputs only), `run_oracle.py` (modes `fixtures`, `compare`, `coverage`,
`selfcheck`), `scripts/cluster/icon_physics/build_run_rrtmgp_host_oracle.sbatch`.
Banked: `banked/*.npz` (20 files), `manifest.txt`, `coverage.txt`, `selfcheck.txt`; 1 960 911
bytes in total (job 11922848, line `RESULT bank bytes ... 1960911`).

## Scope: the 21 routines (also `docs/icon_port/schemes/aes_rrtmgp_host_recipe.json`)

| file:line | routine | decision | oracle entry / cases |
|---|---|---|---|
| radiation:42 | `rte_rrtmgp_radiation` | port: call sequence of the input preparation only, no arithmetic of its own (V12) | whole driver, `chain_*` |
| radiation:314 | `calculate_temperature_pressure` | port, exact ICON operation order (V11) | leaf `temperature_pressure` |
| interface:96 | `rte_rrtmgp_interface` | not applicable: framework (aerosol dispatch to other schemes, copy of the configuration, column chunking) (V12) | runs inside `chain_*` |
| interface:517 | `clamp_pressure` | port | leaves `clamp_plev`, `clamp_play` |
| interface:555 | `clamp_temperature` | port | leaves `clamp_tlev`, `clamp_tlay`, `clamp_tzero` |
| interface:575 | `rte_rrtmgp_interface_onBlock` | port: host arithmetic between the library calls and their order (V12); library calls come from the repo kernel when wired | `chain_*` (`cap_*`, `out_*`, `log`) |
| interface:1370 | `shift_and_call_rte_rrtmgp_interface_onBlock` | not applicable: framework, contiguous-memory copies (V12) | `chain_shifted`, `chain_chunked` |
| interface:1734 | `reorient_3d_wrt2` | port, index helper (V9) | leaves `reorient_*` |
| interface:1761 | `rearrange_bands2rrtmgp` | port, index helper (V9); the OpenACC branch is not compiled | leaves `rearrange_*` |
| interface:1795 | `prepare_cloud_mass_for_optics` | port | leaf `cloud_mass` |
| interface:1812 | `prepare_cloud_particle_size_for_optics` | port | leaves `particle_size`, `particle_size_unit` |
| interface:1863 | `modify_hydrometeor_conc_by_inhomogeneity` | port | leaves `inhomogeneity*` |
| gas_profiles:70 | `init_gas_profiles` | port: static gas table (V12) | `leaf_gas_table_out_*` in every `chain_*` |
| gas_profiles:141 | `gas_profiles` | port; ozone on model levels for `irad_o3` = 4/5/6 is a plain input (V4) | `leaf_gas_profiles_out_*` in every `chain_*` |
| gas_profiles:334 | `cloud_profiles` | port | `leaf_cloud_profiles_out_*` in every `chain_*` |
| gas_profiles:410 | `snow_profiles` | not applicable: no caller anywhere in ICON `src` (grep) (V8) | none |
| gas_profiles:448 | `tanh_profile` | port | leaves `tanh_*`, `chain_gas_scenario_tanh`, `chain_synthetic_bands` |
| fluxes_icon:46 | `set_fractions` | port | leaf `set_fractions` |
| fluxes_icon:83 | `reduce_icon` | port: TOA / surface picks and the VIS / PAR / NIR partition; the parent's spectral sum is the library's | leaves `reduce_*`, `chain_*` |
| fluxes_icon:205 | `are_desired_icon` | not applicable: framework, type-bound query (V12) | called once per `reduce_*` leaf |
| fluxes_icon:212 | `del` | not applicable: framework, finalizer with OpenACC directives only (V12) | runs at scope exit |

`mo_radiation_general.f90` and `mo_radiation_solar_data.f90` hold no routine, only tables (SW band
limits in ICON's RRTMG band order, seven 14-band solar irradiance tables). The compiled values are
banked in `tables.npz` so the port's constants can be checked bitwise.

Outside this scheme, taken as plain inputs: the library calls; ozone remapped to model levels
(`o3_pl2ml`, `o3_timeint`: scheme `nwp_ozone_gems_macc_climatology`); Kinne, simple-plume and
volcanic aerosol optical properties and `rad_aero_diag`; the band irradiance `ssi_radt` the caller
prepares (`mo_aes_phy_bcs.f90:331-335`: table rotated by one band, divided by the squared sun-earth
distance, times `fsolrad`); the library's default solar source per g-point (the host only rescales
it band by band; the fixtures use the quiet-sun source of ICON's table, the library's own default
spectrum is not reproduced, so the within-band weights of a real ICON run are NOT verified here); `cdnc`, `reff_ice`, land and glacier masks (`mo_interface_aes_rad.f90`);
the level indices `jks_cloudy` (`mo_aes_phy_config.f90:341-346`) and `cinhoml_jk`
(`mo_aes_cop_config.f90:127-133`, derived here by ICON's own `eval_aes_cop_config`).

Search before building (RULE 4), on the edit tree at 5aee8e3658:
`grep -rIl -i -E 'aes_rad|mo_rte_rrtmgp|rte_rrtmgp_interface|mo_cloud_gas_profiles|mo_fluxes_icon|aes_cop|clamp_pressure|cinhom|ccwmin|\bcqx\b' packages src tests`
and `grep -rIl -i -E 'frc_par|par_dn_dir|vis_dn_dir|nir_vis_boundary|14500' packages src` both return
nothing: no port of this host layer and no VIS / PAR / NIR partition in the repo.
Same process, other lineage, to be MEASURED in stage B and left unchanged (V11):
`radiation/ecrad_ifs/lane.py:107 half_level_temperature` (IFS formula, multiplies by a reciprocal
where ICON divides), `packages/tools/legoesm/forcing/external.py:2712 _expand_bands_to_gpoints` and
`:2794 _cmip_sw_band_order_to_rrtmgp` (host-side NumPy for the same irradiance file),
`microphysics/icon_effective_radius.py` (NWP effective radius: other breadth weighting and clamps).
Existing RRTMGP oracle drivers under `scripts/validate/oracle/rrtmgp_*` compile the real library
and are therefore not usable here.

## The recipe: what the host does, in ICON's order

Read from the source and confirmed by the banked call logs (`log` in every `chain_*` file;
`banked/selfcheck.txt`, lines `FACT call order`).

1. `calculate_temperature_pressure`: `pp_sfc` = lowest half-level pressure; half-level temperatures.
2. `gas_profiles`: eight volume mixing ratios; `xv_ozn` = ozone (columns `jcs:jce`).
3. `cloud_profiles`: cloud liquid and ice mass per layer with the 0/1 mask.
4. Per column chunk, `rte_rrtmgp_interface_onBlock`:
   `set_fractions`; `prepare_cloud_mass_for_optics` (kg/m2 -> g/m2, threshold); gases handed over in
   the order h2o, co2, ch4, o2, o3, n2o, cfc11, cfc12; `plev` = `clamp_pressure(pp_hl, 0, 1e6)`,
   `play` = `clamp_pressure(pp_fl, table min, table max)`, `tlev`/`tlay` = `clamp_temperature`
   (table limits); `mu0`; emissivity per LW band; band albedos.
   Longwave: gas optics (gets `play, plev, tlay, tlev` and the UNCLAMPED `tk_sfc`);
   [aerosol]; [clear-sky fluxes]; particle sizes with the LW cloud-table limits; cloud optics with the
   UNMODIFIED water paths; all-sky fluxes.
   Shortwave: gas optics; band scaling of the library's default source to `ssi_radt` with the
   day/night factor; [aerosol]; [clear-sky fluxes]; particle sizes with the SW cloud-table limits;
   THEN `modify_hydrometeor_conc_by_inhomogeneity` (writes `lts`, `cinhoml`, scales both paths);
   cloud optics with the SCALED paths (the library then delta-scales the cloud properties and adds
   them to the gas optics); all-sky fluxes with the VIS / PAR / NIR partition.
   Heating `q_rlw`, `q_rsw`, `q_rad` = flux differences across each layer [W/m2].
   So the inhomogeneity factors act on the shortwave only, and the particle sizes are computed
   from the unscaled paths in both bands.

## Translation rules found so far (pattern, guard, emission)

Rules of the earlier ICON ports apply (`../graupel_1mom/port/RULES.md`, `../aes_tmx/RULES.md` T1, T2:
every REAL exponent is a glibc `pow` call at -O0; gfortran 10.2 picks the operand order of each
`MAX`/`MIN` per call site). Scheme-specific rules, each confirmed in stage B (audit record after the table):

| id | Fortran pattern | guard | JAX emission |
|---|---|---|---|
| H1 | half-level temperature, radiation:363-365, :376-377 | real(8), -O0, no contraction | products left to right, sum, then ONE true division; top level `t1 - p1*(t1 - th2)/(p1 - ph2)`; surface level = `tk_sfc`. Not `* (1/x)` |
| H2 | `tgt_min(j) = low + (j-1)*epsilon`, `tgt_max(j) = high - (n-j)*epsilon`, `min(tgt_max(j), max(tgt_min(j), src))`, interface:535-544 | j is the 1-based LEVEL index, n the number of levels of that array (klev+1 for `plev`, klev for `play`); epsilon = 2^-52 | level index rebased to 0; bounds built per level; the offsets vanish in double precision when the bound is large (1e6, 109663 Pa) and are one ulp per level near 1 Pa |
| H3 | `min(high, max(low, src))`, `MAX(1e-10, MIN(1, pcos_mu0))`, `MAX(x, 0)`, `MAX(lo, MIN(hi, r))` | signed zero and operand order matter only at a zero or a tie | `icon_switches.fmax_gf10` / `fmin_gf10`, operand order per site. What the bank holds: `leaf_edge` gives `clamp_pressure` and `clamp_temperature` a `-0.0` input against a `+0` bound, and each returns one zero of the other sign (`selfcheck.txt`: `zero_sign_changed=1`), which fixes the operand order of these two sites only. `pcos_mu0 = -0.0` is in the driver columns (its result 1e-10 carries no sign information). `MAX(x, 0)` meets a signed-zero tie only in `chain_frad_h2o_0` (negative tracer times `frad = 0`); the self-check compares those cells as numbers and the port comparison decides the order. The radius clamps never encounter a signed-zero tie (`zlwp > 0` guard, positive computed radii) |
| H4 | `MERGE(a, b, mask)`; `IF (zlwp > 0)`; `xm > ccwmin`; `qc + qi >= cqx`; `pcos_mu0 > 0` | strict `>` everywhere except the cloud mask (`>=`); `-0.0 > 0` is false | `jnp.where(mask, a, b)` for the HARD form; both values are evaluated |
| H5 | `effective_radius = 1.0e6*droplet_scale*(3.0e-9/(4*pi*rhoh2o))**(1.0/3.0)`, interface:1842 | every operand is a PARAMETER or a literal: gfortran folds the whole expression at COMPILE time (correctly rounded), it is not a run-time `pow` | a module constant; check it with `leaf_edge` case `particle_size_unit`, whose output is prefactor x breadth parameter: 6681.174786986542 (maritime, 1.077) and 7090.606110980147 (continental, 1.143) |
| H6 | `(zlwc/cdnc)**(1.0_wp/3.0_wp)`, `(1e5_wp/p)**rd_o_cpd` | run-time real exponent | glibc `pow` hook; `effective_radius*zkap*pow(..)` multiplied left to right |
| H7 | `TANH(LOG(p/vpp2)/vpp3)`, `atan2(del1, lts - del2)/pi` | glibc `log`, `tanh`, `atan2` at -O0 | hooks as for `pow` (the existing compare scripts carry `pow`/`exp`/`log`; `tanh` and `atan2` must be added or shown bitwise without a hook) |
| H8 | `ssrc_bnd = ssrc_bnd + toa_flux(1,gpt)` over the g-points of a band, interface:1152-1156; partition sums in fluxes_icon:172-196 | sequential, from 0.0, bands then g-points, `frc*flux` then add, diffuse = `frc*(dn - dir)`; the library's default source is the same in every column, so ICON's use of column 1 is no convention of its own | Python loop in the same order (not `jnp.sum`); the default source is a per-g-point input |
| H9 | `toa_flux*scale_gpt*MERGE(1,0,pcos_mu0 > 0)` | left to right | `(toa*scale)*where(...)`; `scale_bnd = ssi_radt(band)/ssrc_bnd` is one division |
| H10 | `alb_vis*frc + alb_nir*(1 - frc)`, `frc = MAX(0, MIN(1, (hi - 14500)/(hi - lo)))` | band limits are table constants: STATE-INDEPENDENT | exact, not smoothed; NumPy at set-up |
| H11 | `(dn(j) - up(j)) - (dn(j+1) - up(j+1))`, `q_rad = q_rlw + q_rsw` | as written | same parenthesisation |
| H12 | `xc_frc*MAX(q*m_air*frad, 0)`, `xrad = 0 if frad == 0`, levels `1..jks-1` cleared | `jks_cloudy`, `frad`, `irad_h2o` are configuration (static) | Python `if` on the static switches, level index rebased by one |
| H13 | `SELECT CASE (irad)` per gas; `irad >= 12` -> tanh profile; then `MAX(profile*frad, 0)` for all eight | static configuration; ICON's `eval_aes_rad_config` rejects other values | static dispatch that raises on an unknown value; order: source, tanh, frad, floor |
| H14 | `(1 - (zx_m/zx_p)*TANH(..)) * gas * zx_p * 0.5` | left to right | same order |
| H15 | 1-based indices: `cinhoml_jk` (level of the stability temperature, `MIN(cinhoml_jk, nlay)`), `frc_par(9:11)`, `band2gpt`, TOA = level 1 | host constant `top_at_1 = .true.` | rebased by one |
| H16 | outputs ICON does not write: `lts` when `cinhoml_sf == cinhoml_cfo`; clear-sky arrays when `lclrsky_* = .false.`; the partition unless SW all-sky; columns outside `jcs:jce` | the oracle pre-fills every output with -7777.0 (V7), `lts` and `cinhoml` included (V15): an `INTENT(OUT)` dummy ICON does not write is formally undefined | such cells are "unwritten": never part of a numerical verdict; the port documents which outputs it leaves undefined in the same situations |
| H17 | unsuffixed literals (`droplet_scale = 1.0e2`, `wavenum2 = (/3250., .../)`, `frc_par = 0.0`) | all exactly representable | no single-precision constant: the `-fdefault-real-8` build is bitwise equal |
| H18 | aerosol hand-over: `rearrange_bands2rrtmgp` then `reorient_3d_wrt2` | SW arrays only get the band rotation; LW and SW get the flip | `x[:, ::-1, :]`, and `jnp.roll(x, 1, axis=2)` for SW (verified element by element with index-coded arrays) |

### Audit record of the rules (stage B)

Evidence for all: `port/compare_port.py` on the 19 output files of the bank, job 11932357 (jit) and job
11932117 (`--eager`, first version of the port): every array bitwise except one cell (rule R16 below). "Control" = the
one-operation mutant of `compare_port.py MUTANTS` that the bank catches, job 11932232 (24 of 24).

| rule | status and evidence | known failure conditions |
|---|---|---|
| H1 | confirmed; controls `half_level_reciprocal`, `half_level_top_index` | a single-layer column extrapolates its top from the surface value (radiation:371 assigns it first): port follows, analytic test, no oracle fixture (codex, stage B review). The order of the product in the top level cannot be seen in the bank (absorbed in the last bit of T); read from the source |
| H2 | confirmed; control `clamp_no_offsets` | - |
| H3 | confirmed. All operand orders are now read from the compiled library (`port/minmax_sites.txt`, vote V24): one `maxsd` / `minsd` per site. Controls `clamp_p_operands`, `clamp_t_operands`, `gas_floor_operands`, `cloud_floor_operands` (the last two caught by `chain_frad_h2o_0`: negative tracer times 0 gives -0.0, ICON returns -0.0), `mu0_uncapped` | at the other sites no fixture can tell the orders apart (no NaN fixtures, V6; positive bounds) |
| H4 | confirmed; controls `cloud_mask_strict`, `threshold_not_strict`, `night_not_strict` | - |
| H5 | confirmed: the module constant equals the double in the library's `.rodata`, 0x40b83b8141b740b4 | - |
| H6, H7 | confirmed with glibc `pow`, `log`, `tanh`, `atan2` as hooks; controls `tanh_order`, `droplet_order`, `lts_surface_pressure`, `blend_order`. With XLA's own functions, under the fixed flags, 12 of 1354 arrays differ, all of the tanh gas profile, by at most 2.1e-14 relative (job 11932155); default flags: Evidence, `shipped_11937720` | (p_sfc/1e5)**(-kappa) instead of (1e5/p_sfc)**kappa is not visible in the bank |
| H8 | confirmed: `lax.scan` over the g-points in ICON's order; controls `diffuse_is_total`, `solar_scale_order` | g-points of the bands must be contiguous (the port raises) |
| H9 | confirmed; control `solar_scale_order` | the irradiance must have the table's number of bands (vote V41) |
| H10 | confirmed; control `albedo_exchanged`; set-up in NumPy, not traced | - |
| H11 | confirmed; control `heating_order` | - |
| H12 | confirmed; control `cloud_mass_unscaled` | `q*m*frad` left to right is read from source and disassembly: the fixtures have `frad_h2o` 0, 0.5 and 1, with which every order gives the same bits |
| H13 | confirmed for every `irad` value ICON accepts; others raise (test) | - |
| H14 | confirmed; control `tanh_order` | - |
| H15 | confirmed; level arguments of the port are 0-based (`k_cloudy`, `k_lts`) | - |
| H16 | confirmed: 156 banked arrays hold only the "unwritten" value and the port returns nothing there (vote V25) | - |
| H17 | confirmed (r8 control build, stage A) | - |
| H18 | confirmed element by element | - |
| R16 (earlier ICON ports) | the input 4.94e-324 Pa at the 0 Pa limit of `clamp_pressure` returns 0 from XLA, 4.94e-324 from ICON: XLA on x86 flushes subnormal numbers. The compare script names and counts such cells, the test pins their number to 1 (vote V40) | any subnormal state value |

Helpers of the repo measured on the fixtures and left unchanged (vote V11, job 11932118):
`ecrad_ifs/lane.py half_level_temperature` differs in 109 of 400 cells by at most 5.7e-14 K (reciprocal multiply
instead of a division); the formula of `tools/forcing/external.py _expand_bands_to_gpoints` differs in 71 of 112
g-points by at most 4.4e-16 relative. The port keeps ICON's own operation order in both cases.

Search before building (RULE 4) for the port, on 8817e0aea4: `icon_switches.fmax_gf10 / fmin_gf10 / if_ / as_weight /
Switches` and `core.smooth` reused; molar masses from `constants.M_air_ecrad`, `M_gas_ecrad`, two added
(`M_h2o_icon`, `M_o2_icon`, vote V22); `R_d_icon`, `c_pd`, `p0ref_icon`, `rho_water` checked bitwise against `tables.npz`.

## Switches for RULE 5

| switch (site) | ICON form | smooth form (default) | width field | largest recorded gap, fixtures / band probes |
|---|---|---|---|---|
| floor of `plev` (interface:855) | `MAX(j eps, p)` | `max_c1`: ICON's floor for p <= 0, p from 0.01 Pa on | `pressure_width_Pa` 0.01 | 7.5e-3 / 0.64 |
| cap of `plev` | `MIN(1e6, .)` | `min_rel` | `limiter_rel_width` 0.01 | 2.5e-3 / 1.6e-3 |
| limits of `play` (:865) | `MIN(MAX)` | `max_rel`, `min_rel` | `limiter_rel_width` | 2.5e-3 / 1.6e-3 |
| limits of `tlay`, `tlev` (:870-871) | `MIN(MAX)` | `smooth_max_c1`, `smooth_min_c1` | `temperature_width_K` 0.1 | 5.5e-5 / 8.0e-5 |
| `mu0` floor and cap (:880) | `MAX(1e-10, MIN(1, .))` | `max_c1`, `min_c1` | `cos_zenith_width` 1e-3 | 1e-14 / 0.64 (floor), 1.4e-4 (cap) |
| day / night factor (:1174) | `mu > 0` | `step_rel`, 0 for mu <= 0, 1 from 1e-3 on | `cos_zenith_width` | 1.0 / 0.90 |
| cloud mask (gas_profiles:394) | `qc + qi >= cqx` | `1 - step_rel` BELOW cqx, 1 from cqx on | `presence_width` 1e-9 kg/kg | 2.1e-5 / 8.8e-7 kg/m^2 (absolute: ICON has 0) |
| cloud liquid, ice >= 0 (:397-398) | `MAX(q m frad, 0)` | `positive_part_rel`, scale = the cell's total cloud water | `positive_part_rel_width` 0.01 | 5.1e-3 / 0.64 |
| gas >= 0, vapour, CO2, ozone from tracers, ozone input (:300) | `MAX(vmr frad, 0)` | `positive_part_rel`, absolute band | `vmr_width` 1e-9 mol/mol | 0 / 0.64 |
| path threshold (interface:1805-1806) | `xm > 1e-7` | `step_rel` above the threshold | `comparison_rel_width` 0.01 | 1.0e-3 / 0.89 |
| ice radius gate (:1838) | `ziwp > 0` | blend from the table minimum, `step_rel` over 1e-6 g/m^2 | `comparison_rel_width` | 0.94 / 0.67 |
| limits of the ice radius (:1838) and droplet radius (:1851) | `MAX(MIN)` | `max_rel`, `min_rel` | `limiter_rel_width` | 2.5e-3 / 1.7e-3 |

Gap = max|default - hard| / max|hard| over a column (plain difference where the hard column is 0), vote V37; from
`port/smooth_gaps.py`, job 11932358, per case, output, column and width field in
`tests/atmosphere/icon_aes_rad_host_smooth_gaps.json` (each width alone, and all together). "Fixtures": the banked
oracle cases; the hard form is bitwise ICON there with glibc's functions, except one subnormal cell (`compare_port.py`), the gap script runs with XLA's
own under the same fixed flags, with which the tanh gas profiles differ from ICON by up to 2.1e-14 relative (`nolibm_11932155`). "Band probes": four points inside the band of every switch
(`SWITCHES` in the script), because the fixtures have no point in the bands of the gas floors and the liquid floor, and
only points at the very edge of the bands of the pressure floor (1e-17 Pa) and of `mu0`; the reference there is the hard
form of the port.

Three tests per switch: hard limit bitwise (`test_icon_aes_rad_host.py`); recorded gap
(`test_default_gap_per_case_and_column_is_the_recorded_one`, through `icon_gaps`); derivative at the default inside the
band against finite differences, not zero, and different from the hard form's (`test_gradient_through_every_switch`).
Also: in one driver case every output of the whole input preparation has a non-zero derivative along exactly the input arrays
that move it (vote V64; an array is raised as a whole, single columns are not told apart); value and slope continuous across both ends of every band, equal to the hard form outside it; the table limits hold to the last bit
in fp64 and fp32 (samples across every limiter band, crowded at its ends). Control of these tests:
`port/smooth_mutants.py`, 35 one-place changes of the smooth default, each must fail the test file (jobs under Evidence).
Two smooth limits act one after the other: limits closer than their bands raise at a non-zero width (vote V51), measured on the interval of a
level, which ICON's offsets make (n - 1) epsilon shorter than the table's (vote V59), with a sufficient criterion for the relative bands (vote V67); the same holds for the two ends of `mu0` (vote V63).

Invariants kept by the default: pressures, temperatures and radii inside the table limits, cloud paths and gases
>= 0, night flux exactly 0, cloud ties at `cqx` as in ICON, heating = flux convergence. Changed: a phase below 1 % of the
cell's cloud water loses up to 0.15 % of that cloud water in radiation; the incident flux below cos(zenith) = 1e-3
(3e-7 of the global mean insolation).

Kept without a width, each by a vote; all three concern the droplet radius:

- `zlwp > 0` (vote V35): at a fixed droplet number above 0 both arms return the table minimum as the path goes to 0.
- `ratio != 0.0`, the quotient path / dz / number underflowing to 0 (vote V52): both sides give the table minimum. The test
  only keeps the 1/3 power away from 0: without it the radius is the same and both derivatives are NaN
  (`measure_11937148.log`, lines `RATIO`, fp64 and fp32, default and hard form).
- `cdnc == 0` in a cell with liquid (vote V50): the upper limit in both forms (ICON: MIN of an infinite radius), with zero
  derivative, also where path / dz underflows (V52; before stage R that corner gave the lower limit). As path and droplet
  number go to 0 TOGETHER the radius has no limit, in ICON as well; ICON's own droplet number is 2e7 or more by default,
  `mo_aes_cop_config.f90:84-87`.

NaN: at the hard limit a NaN pressure, temperature, cos(zenith), or ice radius in a cell with ice, becomes a limit, as in ICON's
binary (operand order); at the default the limited quantity is NaN (votes V58, V62). For cos(zenith) that quantity is the cosine given to the shortwave
solver, `mu0`: 1 at the hard limit, NaN at the default. The incident solar flux of the same column is 0 in both forms, as ICON's
`MERGE(1, 0, pcos_mu0 > 0)` (interface:1174) gives, because the comparison is false for a NaN (vote V68; `auditE2/probe_11938421.log`: `PROBE NaN zenith
default mu0 nan flux [0.]`, `PROBE NaN zenith hard mu0 1.0 flux [0.]`; test and mutant `nan_zenith_in_the_flux`, vote V69).
A cell without ice does not read the ice radius. A NaN cloud mass gives path 0 in both (vote V47).

Inputs the port does not check, because ICON has no guard there either (vote V63): layers of equal or non-positive pressure; layer
thickness 0 (droplet radius with liquid: upper limit in the hard form, NaN at the default) or below (NaN in both;
`measuredz_11937473.log`); array shapes that do not match (only the number of irradiance bands is
checked, V41); a negative first cloudy level `k_cloudy` (clouds allowed everywhere); a negative
prescribed gas concentration (floored at 0 as in ICON); a negative width of the stability blend.

Branches on the model state as listed in stage A:
`clamp_pressure` (`plev`, `play`), `clamp_temperature` (`tlev`, `tlay`), `mu0` floor and cap, the
day/night factor, the cloud mask `qc + qi >= cqx`, `MAX(q m frad, 0)` for liquid and ice, the path
threshold `xm > 1e-7`, the droplet radius (`zlwp > 0` and both clamps), the ice radius (`ziwp > 0`
and both clamps), `MAX(vmr frad, 0)` for gases taken from tracers or ozone input.
State-independent, ported exactly: band fractions `frc_vis`/`frc_nir`/`frc_par`, band albedo
weights, land / glacier masks, `irad_*`, `frad_h2o == 0`, `jks_cloudy`, `cinhoml_jk`, the test
`cinhoml_sf /= cinhoml_cfo`, `lclrsky_*`, `top_at_1`. The stability blend `atan2(del1, lts - del2)` is
smooth in `lts` for `del1 /= 0` (ICON default 2); with `del1 = 0` it is a step, and `ATAN2(0, 0)`
is undefined in Fortran (kept out of the fixtures, V20).

## Fixture design (votes V5, V6, V14)

`fixtures.py` builds inputs only; synthetic columns are not a physical atmosphere but a set of
values that reaches every side of every switch. Layout (column, level[, tracer or band]), level 1
= model top.

- `tables.npz`: the compiled tables and constants.
- `leaf_default.npz`: 16 columns x 24 levels; every configuration-independent leaf on its own
  inputs, the later leaves fed with the outputs of the earlier ones.
- `leaf_edge.npz`: exact thresholds and signed zeros: clamp inputs at, just inside and just
  outside each level bound; path = 1e-7 exactly and its two neighbours; zero, negative-zero and
  1e-300 water paths; both clamps of both radii; all four land / glacier masks; the stability blend
  off, with a different land factor, with `cinhoml_jk` beyond the column and at the top, with
  `lts - del2` exactly zero (from a first oracle pass), `del1` zero and negative but never both
  arguments of `ATAN2` zero; pressure equal to
  the tanh reference pressure; 14 band limits around 14500 cm-1; `reduce_icon` bottom-up;
  `cloud_profiles` with the first cloudy level at the top, at the bottom and below the column; the gas
  table with tracer indices above `ntracer` and with ozone options 5 coupled, 6 uncoupled, 4 coupled
  (V19). No NaN or Inf input anywhere (ICON defines no NaN handling).
- `chain_inputs.npz` + 16 `chain_<case>.npz`: the whole driver on 12 columns x 20 levels x 8
  tracers. All cases use the SAME inputs and library replies, so two cases differ only in the
  configuration values of `fixtures.CHAIN` (one-variable comparisons). A case file repeats `in_*` /
  `spec_*` only when it replaces them (`chain_synthetic_bands`); load with `run_oracle.load_case`.
  Cases: `chain_default` (ICON defaults), `chain_clrsky_kinne` (clear-sky on, aerosol 12, diagnostics
  on), `chain_aero18`, `chain_aero19`, `chain_shifted` (columns 3-10 of 12), `chain_chunked` (chunks of
  5, aerosol 13), `chain_gas_tracer` (CO2 and O3 from tracers, 4xCO2, CH4/N2O scenario),
  `chain_gas_scenario_tanh`, `chain_gas_zero` (every gas off, no clouds), `chain_ozone4`,
  `chain_ozone5`, `chain_ozone6_coupled` (coupled: 6 becomes 4), `chain_frad_h2o_0`,
  `chain_noblend_land`, `chain_cinhomi_0` (ice path scaled to zero after the ice radius is computed),
  `chain_synthetic_bands` (12 SW / 5 LW bands unlike the tables).
  Two columns carry half-level pressures outside 0..1e6 Pa (-1e-3 Pa at the model top, 1.05e6 Pa at
  the surface; V18) so that the `plev` clamp binds at its call site; one full level lies below and one
  above the table pressure range, temperatures reach 92 K and 358 K, one vapour, one ozone, one CO2
  and several cloud cells are negative.
- Spectral metadata the host reads from the library objects comes from ICON's own
  `data/rrtmgp-gas-{lw-g128,sw-g112}.nc` and `rrtmgp-cloud-optics-coeffs-{lw,sw}.nc` (sha256 in the
  manifest) and is banked as `spec_*`: 14 SW bands / 112 g-points, 16 LW bands, table limits
  100-355 K and 1.005-109663.3 Pa, radii 2.5-21.5 and 10-180 micron.
- Library replies (`in_replay_*`): random broadband flux profiles for the four flux calls and random
  SURFACE g-point fluxes for the all-sky shortwave call. Every other level of the g-point arrays is
  NaN inside the stand-in and no banked output is NaN: the host reads g-point fluxes at the surface
  only. Aerosol arrays carry their own indices (column + 100 level + 10000 band), because the host
  only reorders them.
- Configuration: ICON's defaults from `init_aes_{rad,cop,cov}_config`, the case's values, then
  ICON's own `eval_aes_*_config` (it rejects unsupported `irad` values and derives `cinhoml_jk` from
  the fixture's `vct_a`). `isolrad = 2` and the tracer indices are stated by every case, because
  ICON has no default for them. Resolved values are banked as `set_*`.

Keys. Leaves: `<leaf>__in_<ICON dummy name>`, `<leaf>__out_<name>`, `<leaf>__dim_<name>`. Driver
cases: `in_*` inputs, `set_*` configuration, `spec_*` spectral metadata, `out_*` driver outputs (all
`nproma` columns), `cap_*` what the host handed to the library (columns `jcs:jce` only; `(band,
column)` for `*_sfc_emis` and `*_sfc_alb_*`, else `(column, level[, band])`), `leaf_*_out_*` the
configuration-dependent leaves called directly on the same columns, `log`, `blocks`.

How many fixture points fall on each side of each switch (coverage of the fixtures, not a
correctness statement; gcov sees no branch in MIN, MAX or MERGE), from `banked/selfcheck.txt` (job
11922848): clamp_pressure raised 81 / lowered 30 / unchanged 868; clamp_temperature 9 / 6 / 792; in
the driver cases the clamps bind at their call sites: `play` raised 16 / lowered 15, `plev` 16 / 15,
`tlay` 32 / 16, `tlev` 17 / 16; mu0 floored 79 / capped 16 / unchanged 93; day 140 / night 48 (32 of
them at +-0); cloud mask cloudy 1372 / below cqx 14 / exactly cqx 28 / above `jks_cloudy` 16 /
switched off 480; negative cloud mass clipped 28; path threshold above 181 / not above 627 / exactly
at 4; droplet radius no liquid 334 / at min 14 / at max 4 / inside 64; ice radius no ice 293 / at
min 13 / at max 4 / inside 106; negative gas source clipped: vapour 14, ozone tracer 1, ozone input
3, CO2 1; visible fraction zero 12 / one 8 / between 8; blend argument negative 64 / zero 1 /
positive 15; 545 driver cells where a droplet radius computed from the SCALED path would differ, 68
where an ice radius would (cinhomi = 0). Driver options reached: every `irad` value ICON's
`eval_aes_rad_config` accepts for each of the eight gases, aerosol 0 / 12 / 13 / 18 / 19, the four
clear-sky combinations, whole block / sub-range / chunks. The self-check holds an explicit list of
categories and sides (`REQUIRED` in `run_oracle.py`); a missing category, a missing side or a side
with no fixture point fails the job. Last line: `switch sides never reached: 0; required sides missing: []`.

## Findings (facts of the ICON code the port must reproduce in its HARD form)

- F1, PAR band indices. `set_fractions` writes the PAR fractions 0.533725, 1.0, 0.550164 to band
  indices 9, 10, 11 (fluxes_icon:67-69). In the band order of ICON's own shortwave table these are
  8050-12850, 12850-16000 and 16000-22650 cm-1 (`selfcheck.txt`, `FACT band 9..11`); in the RRTMG
  order of `mo_radiation_general.f90` indices 9-11 are 12850-16000, 16000-22650, 22650-29000 cm-1,
  which is where PAR (400-700 nm = 14286-25000 cm-1) lies. CONFIRMED: the indices and both band
  tables. PLAUSIBLE: this is an off-by-one-band defect of ICON-AES (PAR takes 53 % of a
  near-infrared band and nothing from 22650-29000 cm-1). ICON's own comment on the solar irradiance
  (`mo_aes_phy_bcs.f90:315-333`) states the same shift between the two band orders (data 14, 1, ..., 13 = model 1, ..., 14).
  Not proven: ICON's authors were not asked and nothing in the code says which order the fractions were made for. The port
  reproduces ICON and has no corrected variant (coordinator, 2026-12-24).
- F2, the inhomogeneity factors scale the shortwave cloud paths only; longwave cloud optics and
  both particle-size computations see the unscaled paths (call order above).
- F3, `tk_sfc` goes to the longwave gas optics unclamped while `tlev`/`tlay` are clamped.
- F4, ICON's tables at this commit are the EXTENDED ones: temperature 100-355 K (the repo's
  RRTMGP tables start at 160 K), so the lower temperature clamp differs from the repo kernel's range.
- F5, `lw_dn_toa`, `lw_dn_toa_clr`, `lw_up_sfc_clr`, `sw_dn_toa_clr` are local dummies of the host
  (interface:760-763) and are not returned.
- F6, the driver declares `reff_ice` INOUT but never changes it (`out_reff_ice` = `in_reff_ice`, 16 cases).
- F7, the r8 control library differs in its bytes from the working build (sha256 4909cf1e vs fba509ab:
  unsuffixed literals are promoted) and every banked array is bitwise equal.

## Evidence

Logs, vote and review files: `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/aes_rrtmgp_host_recipe/`.

- Oracle job 11922848 (node g214, Xeon Gold 6226R, glibc 2.28, python 3.11.15, numpy 2.4.3; job tree
  at c6af55f701), `oracle_11922848.log`; the banked files are the output of this job:
  `RESULT fixtures 20 files written to .../out_11922848/fix_oracle, 1919428 bytes`;
  `RESULT compare fix_oracle vs fix_r8: BITWISE (3199 arrays in 20 files)`;
  `RESULT compare fix_oracle vs fix_cov: BITWISE (3199 arrays in 20 files)`;
  `RESULT selfcheck identities: 1252 bitwise, 32 within 1e-12, 0 FAILED; switch sides never reached: 0; required sides missing: []`;
  `ORACLE_JOB_DONE`. Against the previous bank (job 11922784 on node g064) only `leaf_edge.npz` differs
  (the changed edge case): the other 19 fixture files are byte-identical across the two nodes.
- Instrument self-check (`run_oracle.py selfcheck`; it checks the WIRING of the harness and can never be
  the source of a banked value). Pure identities: flux profiles returned by the driver are the library
  replies; TOA / surface values are picks of those profiles; outputs outside `jcs:jce` and clear-sky
  outputs with clear-sky off are unwritten; gases handed to the library equal `gas_profiles` called
  directly; the aerosol arrays arrive flipped (and rotated by one band in the shortwave); incident flux
  is zero in exactly the columns with `pcos_mu0 <= 0`. Cross-checks, host expressions re-evaluated in
  NumPy in ICON's order of operations and compared bitwise (V17): heating and `q_rad`; band albedo; the
  clamps of `play`, `plev`, `tlay` and of `tk_sfc` with their level-dependent bounds on every cell; LW
  path = 1000 x cloud mass above 1e-7; SW path = LW path x `cinhoml` (ice x `cinhomi`); droplet and ice
  radius for SW = for LW; constant gas sources x `frad`; and, equal as numbers (a +0 may be a -0: rule
  H3), both cloud phases = mask x MAX(q m_air frad, 0) and the tracer / ozone gas sources. Within 1e-12
  relative: band sums of the incident flux = `ssi_radt` in day columns, and the half-level temperatures
  handed to the library = the interpolation formula limited to the table range (16 cases each).
  Comparisons of empty arrays are not counted.
- Earlier banks: job 11922713 (1506 identities, 700 of them on empty arrays as codex found), confirmed by
  job 11922725 at commit 96e3443aa3: `RESULT compare fix_oracle vs banked_npz: BITWISE (2993 arrays in 19 files)`;
  replaced after review round 1 by job 11922784, confirmed by job 11922804 at commit f3ef75c827:
  `RESULT compare fix_oracle vs banked_npz: BITWISE (3199 arrays in 20 files)`; replaced after review round 2
  by job 11922848 (fixtures changed on purpose each time, `REBANK=1`).
- Earlier jobs: 11922671 (first build: working and r8 libraries built; gfortran 10.2 internal compiler
  error `in coverage_begin_function` when `stubs.f90` is compiled with `--coverage`, so only the six
  scheme files are instrumented), 11922673 (first complete run, 4.78 MB of fixtures), 11922695,
  11922699 (self-check: upper droplet-radius clamp not reached -> edge value added), 11922707.

Stages B, C, D and R, on commit 14dd3f633e, or on 885c826188 where the line says so (job tree, x64; same log directory,
`<name>_<job>.log`). 885c826188 differs from 14dd3f633e by docstrings of the module and of the smooth tests and by one added assertion in those
tests; later commits change this file and the wording of one docstring:

- `cmp_11937705`: `RESULT hard port vs oracle: 1378/1379 arrays BITWISE, 1 bitwise except subnormal cells, 0 DIFFER; 156
  arrays ICON leaves unwritten; 315 not output of a ported routine`; `cmpeager_11937706` (without jit): the same line.
  The 1379 are 1354 banked arrays and 25 fluxes ICON keeps local, compared with the library's own values. The 315
  are listed by reason in `compare_port.py NOT_PORTED`.
- The module as shipped, XLA's own functions and default flags (`shipped_11937720`): 1063 of the 1379 arrays bitwise, 1 except subnormal
  cells, 315 differ (by chance the same number as the arrays left out), by at most 1.5e-13 relative (the stability difference `lts` in one edge
  case), 3.61e-14 (diffuse near-infrared surface flux) and below 1.7e-14 elsewhere. Found in stage R: until then the module docstring and the pull
  request named only the tanh profiles (2.1e-14), which holds with the fixed flags (`nolibm_11932155`: 12 arrays), not with the default ones.
- `mutants_11937707` (hard form): `RESULT mutants: 25/25 caught; missed: none`.
- Smooth default, 34 mutants in five jobs, each on its own copy of the commit in node-local scratch: `smoothmut_11937714`,
  `11937715`, `11937716`, `11937717`: `RESULT smooth mutants: 7/7 caught; missed: none`; `11937718`: `RESULT smooth mutants:
  6/6 caught; missed: none`.
- `gaps_11937708`: `GAPS_IDENTICAL`, the gap table is the stored one byte for byte.
- On 885c826188: `test_11938044` (`tests/atmosphere/test_icon_aes_rad_host.py`): `7 passed`; `smooth_11938043`
  (`tests/atmosphere/test_icon_aes_rad_host_smooth.py`): `97 passed`.
- Rule checks of the brief: `rulesA_11938046` (on 885c826188; contracts, parameter spec, inline coefficients, constants, saturation):
  `15371 passed, 4 skipped`; `rulesB_11937712`: `1 failed, 148 passed`, the failure is
  `test_no_canonical_formula_reimpl[exner_potential_temperature]`; `rulesC_11937713` (reachability audit, parameter collector,
  bounds, federation plan): `3 failed, 57 passed`, the failures are `test_param_collector.py`
  `test_spec_modules_matches_gate_annotated_set`, `test_seeded_values_recover_defaults`,
  `test_as_dict_respects_declared_finite_bounds`. The same four tests fail on the branch's starting point on main,
  5aee8e3658 (`basecontrol_11932832`: `4 failed, 37 passed`). The seven
  modules the first of them lists as unregistered do not include this one. On newer main, fce314a316, the three
  `test_param_collector.py` tests pass and `exner_potential_temperature` still fails (`maincontrol_11937526`: `1 failed, 73 passed`):
  the three failures come from the branch's old base.
- `lint_11938045` (on 885c826188): ruff with the rules of CI plus unused names, on the files of this scheme:
  `All checks passed!`. The import contracts (`lint-imports`) are not installed on the cluster: checked by GitHub only.
- The head of stage C (b9e715c759) was verified again before the review: jobs 11932937 to 11932945, same results.

The last commit that changes a file other than this one is 3eb1ecf139 (texts, one assertion, one mutant). The second audit had run the whole set on
cf41cb2a93, the head before it (`auditE2/`); no computation of the module differs between the two, only its docstring and one text in
`__physics_contract__`. On 3eb1ecf139:

- `cmp_11938959`: `RESULT hard port vs oracle: 1378/1379 arrays BITWISE, 1 bitwise except subnormal cells, 0 DIFFER`.
- `shipped_11938963`: XLA's own functions and default flags, hard limit: `1063/1379 arrays BITWISE, 1 bitwise except subnormal cells, 315 DIFFER`, line by line the
  differences of `shipped_11937720` and `auditE2/shippednolibm_11938379` (three nodes). Largest relative difference per routine, the source of the numbers in the JSON
  rows: `modify_hydrometeor_conc_by_inhomogeneity` 1.451e-13 (`lts`), `reduce_icon` 3.609e-14, `tanh_profile` 1.599e-14, `gas_profiles` 8.807e-15,
  `calculate_temperature_pressure` 3.817e-16, solar source and band albedo 3.324e-16, `prepare_cloud_particle_size_for_optics` 2.684e-16; none for the clamps,
  the cloud mask and paths and the index helpers. With the default flags and glibc's functions also 315 arrays differ (`auditE2/shipped_11938354`), so most of it comes
  from the flags, not from the functions.
- `test_11938960`: `7 passed`; `smooth_11938961`: `97 passed`; both files with numpy's AVX-512 loops off, `nocpu_11938965`: `INDICATOR ... = 0.350248`, `104 passed`.
- `smoothmut_11938964`: `SMOOTH MUTANT nan_zenith_in_the_flux: fails test_nan_state_surfaces_at_the_default`, `RESULT smooth mutants: 1/1 caught; missed: none`; the
  other 34 on cf41cb2a93, `auditE2/smoothmut_11938422` to `11938426`: 7/7 four times and 6/6.
- `rulesA_11938962`: `15371 passed, 4 skipped`; `lint_11938969`: `All checks passed!`. On cf41cb2a93: `auditE2/cmpeager_11938346` (as `cmp`), `mutants_11938347` (25/25),
  `gaps_11938348` (`GAPS_IDENTICAL`), `rulesB_11938352` (`1 failed, 148 passed`) and `rulesC_11938353` (`3 failed, 57 passed`), the four failures named above.

## Review record

Round 1 on commit 96e3443aa3 (codex job 11922728, `review1_codex_answer.txt`: FIX; GLM,
`review1_glm_answer.txt`: FIX). Each finding was treated as a hypothesis and checked first.

| reviewer finding | check | outcome |
|---|---|---|
| codex 1: `lts` is `INTENT(OUT)` in the leaf and unwritten without the blend; "previous value kept" must not be banked as a fact | interface:1885, :1904-1913 | accepted: `lts` and `cinhoml` enter as the sentinel (V15), rule H16 rewritten |
| codex 2: unreached switch sides did not fail the job; absent categories escape | `run_oracle.py` | accepted: the self-check fails on an unreached side and on a missing category (`REQUIRED_SIDES`) |
| codex 3: 700 of 1506 identities compared empty arrays | counted | accepted: empty comparisons are skipped; 1219 + 16 real ones now |
| codex 4: no independent check of heating, band albedo, irradiance magnitude; liquid / ice exchange and wrong scaling would survive | - | accepted: NumPy cross-checks (V17); all hold bitwise on the first run (job 11922784) |
| codex 5: tracer index cap, ozone 5 coupled / 6 uncoupled, negative vapour untested | gas_profiles:89, :109, :112-114, :300 | accepted: gas-table leaf variants, one negative vapour cell, per-gas counts (V19) |
| codex 6: the fixture's solar source is the quiet-sun table source, not the library's default | load_coefficients:227-232 | accepted as a documentation limit: the source is an input of the host; within-band weights not verified (see Scope, UNCOVERED) |
| codex 7: recipe omitted the delta scaling; F5 omitted `lw_dn_toa_clr`; node name; manifest lacked some source hashes | - | fixed; the manifest lists every compiled source file |
| GLM 1: stand-ins for optical properties are "argument-blind", host reads of `%tau/%ssa/%g` would see empty values | `grep -n '%tau\|%ssa\|%g\b'` on the interface file: only the aerosol copies (:972, :1195-1197) and three DEALLOCATEs | refuted: the host never reads optical-property values |
| GLM 2: radius from the scaled instead of the unscaled water path could go unnoticed | counted | accepted: 545 liquid cells discriminate; `chain_cinhomi_0` added, 68 ice cells discriminate |
| GLM 3: `jks` = 1 / nlev, call-site bounds of the `plev` clamp, `cdnc` = 0, `pcos_mu0` = 1e-10, `tk_sfc` beyond the limits | - | `jks` variants and binding half-level pressures added (V18, V19); `tk_sfc` beyond the limits is reached (16 cells); `cdnc` = 0 stays out (V16); a tie of two equal positive values (1e-10) carries no information, not added |
| GLM 4: with a column-invariant default source the "column 1" convention is unfalsifiable | the library returns one source for all columns | refuted as a fixture gap: a per-column source would bank behaviour ICON never shows; noted in rule H8 |
| GLM 5: two identities validate the harness only | - | agreed and labelled so; independent expectations added (constant gas sources) |

Round 2 on commit f3ef75c827 (codex job 11922805, `review2_codex_answer.txt`: FIX, its round-1 findings
1, 3-7 resolved; GLM, `review2_glm_answer.txt`: FIX, its six round-1 findings resolved).

| reviewer finding | check | outcome |
|---|---|---|
| codex HIGH: the edge case `del1_zero` evaluates `ATAN2(0, 0)`, undefined in Fortran, so a banked value depends on the compiler | interface:1910; the case set `del2` to the column's own `lts` | accepted: `del1 = 0` no longer coincides with `lts - del2 = 0`; the self-check fails if both arguments vanish (V20) |
| codex MEDIUM: clamp checks compared interior cells only | - | accepted: full level-dependent bounds on every cell, bitwise |
| codex MEDIUM: cloud edge checks incomplete (liquid only, empty for `jks` = 1) | - | accepted: both phases against the exact expression in every driver case and leaf variant |
| codex MEDIUM (round-1 finding 2 not resolved): categories matched by substring | - | accepted: explicit `REQUIRED` categories with every side, driver options included; unregistered categories fail too |
| codex LOW: wording ("no arithmetic in run_oracle.py", "one operation", 15 configurations) | - | fixed |
| GLM a: silent skips (radius equality, gas option 1, empty masks) | - | accepted: counted categories; tracer and ozone sources get exact expectations |
| GLM b: albedo blend possibly vacuous | counted | 16 fractional band shares in the driver cases (one band per layout) |
| GLM c: night side not asserted | `run_oracle.py`, "incident flux is zero in exactly the columns with pcos_mu0 <= 0" | already asserted |
| GLM d, e: clamp margins uncompared, interior `tlev` unchecked | - | accepted: see the two clamp rows above; interior `tlev` within 1e-12 |

Round 3 on commit d372044652 (codex job 11922854, `review3_codex_answer.txt`): its five round-2 findings RESOLVED;
"No new incorrect or undefined numerical oracle value identified"; one LOW documentation finding, rule H3
overstated the signed-zero evidence (it holds for the two clamp routines only) -> H3 rewritten. Verdict FIX for
that sentence. Oracle job 11922853 on the same commit: `RESULT compare fix_oracle vs banked_npz: BITWISE (3199 arrays in 20 files)`,
`RESULT selfcheck identities: 1252 bitwise, 32 within 1e-12, 0 FAILED; ...`, `ORACLE_JOB_DONE`.
GLM round 3 (`review3_glm_answer.txt`, same harness and bank): its five round-2 points RESOLVED, "Remaining
problems making a banked value wrong, undefined or unverifiable: none identified", verdict SHIP.

Round 4 on commit ebe8d8c2c8 (codex job 11922869, `review4_codex_answer.txt`): only RULES.md had changed; two LOW
wording findings (a sentence of H3 about the radius clamps; the HANDOFF sentence on operand order), "No oracle
rebanking is indicated", verdict FIX for the two sentences -> both rewritten in the commit that adds this
paragraph. Oracle job 11922868 on ebe8d8c2c8 (node g064): `RESULT compare fix_oracle vs banked_npz: BITWISE (3199
arrays in 20 files)`, `ORACLE_JOB_DONE`. A closing codex round was requested on the commit that adds this paragraph
(`review5_codex_answer.txt`; verdict in the coordinator report). Since review round 2 no harness file and no banked
fixture has changed: commits after c6af55f701 touch RULES.md and, once, the bank (the output of job 11922848).

Stage B, hard form on commit 4fb90efecf (codex job 11932328, `reviewB_codex_answer.txt`: FIX). Its verdict on the
arithmetic: "the hard arithmetic, signs, thresholds, operand orders, units and index conversions agree".

| codex finding | check | outcome |
|---|---|---|
| BUG: a single-layer column fails (ICON assigns the surface half level before extrapolating the top) | radiation:371-377 | accepted, fixed, analytic test |
| BUG: the fixture passes 14 irradiances for 12 bands, the compare script cuts the array for the port | mo_radiation_general: ICON's own arrays have 14 = the table's bands; the 12-band layout is synthetic (V5) | the port raises on a mismatch instead of cutting silently (vote V41); the cut is stated in the script |
| RISK: `0/0` in clear cells with `cdnc = 0` reaches the derivative | interface:1847-1854 | accepted: `cdnc` is masked in clear cells |
| RISK: four fluxes ICON keeps local are returned by the port and not compared | finding F5 | accepted: compared with the library's own values; an output without reference fails the script |
| NIT: docstring claims ICON's call order; `fsolrad` missing in a comment | - | fixed |
| V40 A | - | - |

GLM on the hard form (`reviewB_glm_answer.txt`: FIX; four earlier calls hit a 429 rate limit).

| GLM finding | check | outcome |
|---|---|---|
| BUG: MAX / MIN operands swapped against the source text (gases, clouds, clamps, `mu0`, radii); NaN and -0.0 behave differently | the port follows the compiled code, not the text (vote V24, 3/3): `port/minmax_sites.txt`; ICON's banked `chain_frad_h2o_0` holds the -0.0 the source order would not give, and the swapped-operand mutants are caught | refuted. A NaN cos(zenith) does become `mu0` = 1 in ICON's binary; the smooth default returns NaN (test) |
| RISK: the guard `ratio > 0` hides a negative layer thickness, where ICON returns NaN | interface:1851 | accepted: `ratio != 0`, NaN reaches the result (test) |
| NIT: `k_lts = -1` would silently take the lowest level | ICON's `cinhoml_jk` is 0 only without the blend | accepted: raises (V42) |

GLM's closing answer on the hard form (`reviewB2_glm_answer.txt`, module of commit 6b2b9a3848): its three findings resolved,
"No other hard-form difference found", verdict SHIP.

Stage D, whole diff. The author of this stage did not write the port; own reading first (commits dbedd4bbc3, 607cf27843):
mutant control of the smooth tests added; test that the table limits hold to the last bit added. REFUTED claim of this
stage: 607cf27843 exchanged the operands of the smooth pressure and temperature limits because the other order was
expected to pass a limit by one rounding error. It does not: with that order every limit is reached exactly in fp64 and
fp32, samples crowded at both ends of every band (`smooth_11934837`; the error of the correction term is far below the
spacing of numbers at the limit), so 2e439944fd takes the exchange back. A first version of that test stopped 0.6 % past
the limit where the band ends at 1 %, seen because its mutant was caught by another test only; corrected in 96f815b1ab.
Round 1 on commit 607cf27843, codex job 11933024
(`reviewD1_codex_answer.txt`: FIX; "All four stage-B fixes are resolved", "No additional sign, unit, heating-budget or
existing-file changes found"):

| codex finding | check | outcome |
|---|---|---|
| BUG: `cdnc` = 0 where the smooth cloud mask keeps part of a cloud ICON drops gives a NaN radius | infinite radius in `min_rel`; test fails without the fix (mutant `droplet_number_zero`) | accepted, V50 |
| BUG: equal minimum and maximum radius, accepted by ICON, return 10.025 for 10 | the second smooth limit acts inside the band of the first (mutant `close_limits_accepted`) | accepted, V51; ICON's own tables are 2.5-21.5 and 10-180 micron |
| RISK: ozone modes 5 and 6 could lose the smooth floor unnoticed | only mode 4 was probed | accepted: test and mutant |
| NIT: gap table one rounding error behind the code; "code state verified" out of date | column 13, 0.0025 against 0.0024999999999998834, from the operand exchange | gone with the exchange; Evidence rewritten |
| NIT: "bitwise" in the module docstring without its conditions | - | conditions named |

Round 2 on commit 97de925617, codex job 11933161 (`reviewD2_codex_answer.txt`: FIX): four of its five findings resolved; the
check of close limits ignored the absolute band of the floor at 0 Pa (limits `(0, 0.005)` Pa passed it) -> accepted, test
and mutant `close_pressure_limits_accepted`; "No additional NaN, bound violation, or lost derivative found on the
documented ICON input domain". Votes V50 A, V51 A.

GLM on the smooth forms at 2e439944fd (`reviewD1_glm_answer.txt`: FIX): "every other switch is C1 at both joins and exact
outside its band", "Limits provably stay inside", "Units/signs consistent".

| GLM finding | check | outcome |
|---|---|---|
| BUG: the ice radius gate is `sw.cgt(ziwp > 0.0, ...)`, its band is not the documented one; proposed fix `sw.gt("comparison_rel_width", ziwp > 0.0, ziwp, _CCWMIN * _G_PER_KG)` | `grep -n "ziwp > 0.0"` in the module and in the text GLM was given: the code IS the proposed line; `cgt` occurs only in the path threshold | refuted, a misreading; the tests GLM expects to fail pass (`smooth_11934837`) |
| NIT: `ratio != 0.0` is a hard branch not on the list of exceptions; with `cdnc` = 0 and a quotient path / dz below 2.2e-308 it gives the lower limit, ICON the upper | true for such numbers only | recorded above under "Not smoothed" |
| NIT: the test that ozone modes 5 and 6 equal mode 4 cannot fail | mutant `gas_floor_hard_in_ozone_modes_5_6` fails exactly that test | refuted |

GLM withdrew the BUG in its next answer (`reviewD2_glm_answer.txt`, code of 96f815b1ab: "literally my proposed fix ... No wrong
result exists"), found "None in the code", verdict SHIP; it asked for the job numbers then missing in Evidence, filled in 637ad9d2de.

Round 3 on commit 637ad9d2de, codex job 11935383 (`reviewD3_codex_answer.txt`: FIX): "Logs substantiate the comparison counts,
identical gap table, 7 hard and 95 smooth passes, and mutant results", "No missing three-test coverage or unrecorded
numerical decision identified".

| codex finding | check | outcome |
|---|---|---|
| BUG: with limits `(1e-6, 2e-6)` Pa, 20 levels and fp32 the level offsets make the first upper limit negative, the check does not see it | 2e-6 - 19 x 1.192e-7 = -2.65e-7; ICON's own limits (0 to 1e6 Pa, 1 to 109663 Pa) are far from it | accepted: the check takes the level offsets into account; test and mutant `level_offsets_not_in_the_check` (length of the interval corrected in stage R, V59) |
| NIT: "no fixture point lies in the band of the pressure floor" is false | `fixtures.py edge_clamp` holds 1e-17 Pa, gap 7.5e-3 of a column whose values are 1e-16 Pa | sentence corrected |
| NIT: the module docstring says "every branch is C1" without the droplet number of exactly 0 | vote V50 | exception named |

Round 4 on commit 565f2351f4, codex job 11935824 (`reviewD4_codex_answer.txt`): SHIP, "No additional unsupported JSON claim or
merge-blocking defect found for ICON-reachable inputs", with two NITs, both settled in stage R: the interval in the check of close
limits (V59) and the sentence that the hard form behind the gaps is bitwise ICON (Switches, `smooth_gaps.py`). GLM on the same head
(`reviewD3_glm_answer.txt`): SHIP, "None in the code"; its one rounding remark (-2.65e-7) is corrected above.

Stage E, independent audit of 565f2351f4 (jobs in `auditE/jobids.txt`; it ran the whole verification set again and seven mutants of its own,
`auditE/auditmut_11936262.log`, all caught): "no defect found in the port, the oracle or the tests"; not passed because of the records. Stage R:

| audit finding | check | outcome |
|---|---|---|
| test tolerances 1e-13, 1e-14, 1e-11, 1e-14 and 1e-2, 1e-9 are in no vote, against the sentence "UNASKED: none" | true; measured deviations: 0, 0, 0, 2.0e-16; smallest slope 0.386, smallest slope difference 0.120, largest difference outside a band 0 (`measure_11937148.log`) | voted, V53 to V57. The vote found one real weakness: the column budget test had NumPy's silent relative 1e-7 (3e-5 W/m^2) on top of its 1e-11 W/m^2, now 0; outside a band the test now asks for equality |
| `ratio != 0.0` is a hard test on the state without a vote | true; without it the radius is the same and both derivatives are NaN (same log, `RATIO`) | voted, V52; the mask no longer decides which limit a cell gets, so a droplet number of 0 gives the upper limit also where path / dz underflows |
| pull request: "every branch on the model state has a smooth form with its own width field" against its own Known limits | true: 22 switches share 8 fields, three tests on the droplet radius have no width | sentence corrected in the pull request and in the module docstring |
| pull request: "20 fixture files, 1.96 MB, a leaf file per routine group" | true: two leaf files, tables, shared inputs and 16 driver files = 20 files of 1 919 428 bytes; 1 960 911 bytes is the whole bank of 23 files | corrected in the pull request |
| pull request: "the linter is not installed on the cluster" | true: ruff runs there, only `lint-imports` is missing | corrected in the pull request |
| GLM's votes on V39 to V41 are in no file | true | copied from the session record to `vote4_glm_answer.txt` |
| codex's V41 was read out of a review finding | true | asked explicitly: A (Votes, stages B and C) |

The same votes listed further choices nobody had voted on (`vote5_codex_answer.txt`), settled as V62 to V66. Three changes came out of them:
the compare script refuses a gas ICON does not hand to the library (V65, mutant `gas_icon_does_not_have`),
a `cos_zenith_width` whose bands at 0 and 1 overlap is refused, and a test compares, input by input, the derivative of every output with its
actual change (before it, a detached half-level temperature inside `icon_aes_radiation_inputs` would have passed; now mutant
`half_level_derivative_in_the_chain`).

Stage R, review round 1. codex on commit 1fd1d309df, job 11937679 (`reviewR1_codex_answer.txt`: FIX): "The zenith and droplet changes look correct. I
found no changed hard-form behavior for ICON-reachable inputs, vacuous new test, or remaining unvoted tolerance or state guard." GLM's
request for that commit was withdrawn before it was sent; so were those of rounds 2 and 3, each time because codex had answered first and the text changed.

| codex finding | check | outcome |
|---|---|---|
| BUG: the check of close pressure limits (V59) carries the level offsets in the interval, not in the relative band of the lower limit: 1e-6 and 3.32e-6 Pa with 20 fp32 levels are accepted, the bands overlap | lowest level: limits 3.265e-6 and 3.32e-6 Pa, 5.5e-8 apart, bands 6.6e-8 | accepted: band of the lowest level; test case and mutant `level_offsets_not_in_the_band`. ICON's limits are far from it |
| BUG (records): a NaN ice radius gives NaN only in a cell with ice | V62 says so, the pull request, the docstring and "Switches" did not | corrected in all three |
| NIT: "array shapes are not checked", but the number of irradiance bands is | V41 | corrected here and in the pull request |
| NIT: "bitwise with glibc" without the subnormal cell, twice | - | corrected |
| NIT: the test of every output against every input moves whole arrays in one case; one detached column would pass | true | the claim is narrowed, here and in the test's docstring |

Review round 2. codex on commit 1b972b844d, job 11937899 (`reviewR2_codex_answer.txt`: FIX): "The zenith and droplet changes look correct. I found no
changed hard-form behavior for ICON-reachable inputs or remaining unvoted discretionary tolerance or state guard"; "The logged comparison and
mutant counts support the PR". GLM: see round 1.

| codex finding | check | outcome |
|---|---|---|
| BUG: the check of close relative limits refuses limits whose bands just touch (39601 / 40401 Pa), against the text of V66 | the check uses width x (low + high); touching bands: ratio 1.02020151, the check accepts from 1.02020202 | vote V67: kept, 2 to 1; it is on the safe side at every width, the text of V66 and the docstring say so |
| NIT: the opening docstring of the smooth tests claims three tests for every branch and bitwise agreement without exception; the docstring of the NaN test omits the ice condition | true | corrected |
| NIT: a NaN derivative would pass the test of every output against every input | `NaN != 0` is true | accepted: finite values asserted first |

Review round 3. codex on commit c22bbd8335, job 11938092 (`reviewR3_codex_answer.txt`): SHIP, "The three code changes look correct, with no changed
hard-form behavior for ICON-reachable inputs. I found no vacuous changed test, demonstrated false rejection of a correct port, or
remaining unvoted tolerance or state guard." The head that adds this paragraph went to both reviewers (round 4, `reviewR4_*`; verdicts in `verdicts.txt`).

| codex finding | check | outcome |
|---|---|---|
| NIT: "upper bound of the two bands" is not exact for equal limits (1 and 1: 0.0200005 against 0.02; the check refuses them all the same) | true | called a sufficient criterion, in the docstring and here |
| NIT: the 0.25 % of the pull request holds for the relative table limits; the 0 Pa floor of the half-level pressure has its own absolute bound, 0.0015 Pa | gap table, `leaf_edge/clamp_plev`: 7.5e-3 | corrected in the pull request |

Review round 4 on commit cf41cb2a93: codex job 11938125 (`reviewR4_codex_answer.txt`): SHIP; GLM (`reviewR4_glm_answer.txt`): SHIP.

| finding | check | outcome |
|---|---|---|
| codex NIT: "table limits are rounded off by at most 0.25 %" still reads as universal | true | "relative table limits" in the pull request |
| GLM NIT: for relative limits `width * (low + high)` is the exact sum of the bands, nothing above touching is refused | `max_rel` (`core/smooth.py`) leaves its band at a = low (1 + w/2) / (1 - w/2) = 1.0100503 low at w = 0.01, not at 1.01 low | refuted; the docstring and V67 stand. OPEN as a remark of GLM |
| GLM NIT: a comment in the test of close limits rounds 2.265e-6 Pa to 2.27e-6 | true | left. OPEN as a remark of GLM |

Second independent audit (stage E) of cf41cb2a93 (jobs in `auditE2/jobids.txt`; whole verification set, 11 mutants of its own, `auditE2/auditmut_11938420.log`:
`RESULT audit mutants: 11/11 caught`): no defect in the port, the oracle, the bank, the smooth default or the tests; not passed because of two errors in the records:

| audit finding | check | outcome |
|---|---|---|
| the JSON rows and the contract line say "bitwise" without glibc's functions and the XLA flags | true, 16 rows; per routine without them: `shipped_11937720.log`, `auditE2/shippednolibm_11938379.log` | every row that uses XLA names the condition and its own difference without it (V70); the two rows of static numbers say so; condition added to the contract line, the docstrings of `smooth_gaps.py` and of the smooth tests, and defined at the top of this file |
| V66 names `validate_widths`; the module uses `validate_smoothing_width` | true, the wrong name was in the vote text too (`vote7_body.md`), the range described there was the right one | corrected in V66 |
| no record says that a NaN cos(zenith) gives an incident flux of 0 | true, in both forms, as in ICON (interface:1174) | V68 (recorded, kept), V69 (assertion and mutant) |
| pull request: "a NaN ... cos(zenith) ... give NaN at the default" | true for `mu0` only | corrected in the pull request |

The commit that answers this audit changes no computation of the module, only its docstring and one text in `__physics_contract__`.

Review round 5 on commit 0b4e35b406, on the difference to cf41cb2a93 only: codex job 11939041 (`reviewR5_codex_answer.txt`): FIX, "No other findings. The numerical
qualifications and NaN behavior agree with the supplied logs"; GLM (`reviewR5_glm_answer.txt`): FIX, "All figures check", "Only the BUG blocks merge".

| finding | check | outcome |
|---|---|---|
| codex and GLM BUG: the draft of the pull request text says that both answered SHIP on 0b4e35b406, before they had, with a placeholder for the job number | true, a draft, not published | the sentence is written after the verdicts exist |
| GLM NIT: "no executed statement of the module" is inexact, the contract line sits in a dictionary built at import | true | "no computation", here and in the pull request |
| GLM NIT: "only gaps in the records" at the top against "two errors" in the Review record | true | "gaps and errors" |

The head that adds this paragraph, a change of this file only, went to both reviewers (round 6, `reviewR6_*`; verdicts in `verdicts.txt`).

## Votes (author / GLM / codex; majority wins; V1 to V20 on 2026-12-23, the others on 2026-12-24)

| id | decision | author | GLM | codex |
|---|---|---|---|---|
| V1 | compile the six files whole and unmodified, stand-ins for library and framework, private leaves via `-DPRIVATE=PUBLIC` (not a sed-inserted PUBLIC line, not span extraction) | A | A | A |
| V2 | also run the whole public driver with recording / replying stand-ins and a call log | A | A | A |
| V3 | compile ICON's real `mo_aes_{rad,cop,cov}_config` (defaults, validation, `cinhoml_jk`); stub only `mo_aes_phy_config` (`jks_cloudy` from the fixture) | A | A | A |
| V4 | inputs of other schemes (ozone on model levels, Kinne arrays) are supplied by stand-ins, plume / volcanic / diagnostic calls are only logged, so the host branches around them run | A | A | A |
| V5 | spectral metadata from ICON's own data files at the pinned commit, plus one synthetic band layout | A | A | A |
| V6 | edge cases with exact thresholds and signed zeros; no NaN / Inf inputs | A | A | A |
| V7 | outputs pre-filled with the finite sentinel -7777.0; `lts` / `cinhoml` get previous values | A | A | A |
| V8 | `snow_profiles`: not applicable (no caller), no oracle | A | A | A |
| V9 | `reorient_3d_wrt2`, `rearrange_bands2rrtmgp`: port as index helpers with leaf fixtures | A | A | A |
| V10 | `reduce_icon` with `top_at_1 = .false.` reached by a direct leaf call; port decision in stage B | A | A | A |
| V11 | half-level temperature and solar band scaling: "port, exact ICON operation order"; repo helpers measured in stage B, repo code unchanged | A | A | A |
| V12 | remaining rows of the routine table as listed above | A | A | A |
| V13 | names of the sbatch file, harness files and banked files | A | A | A |
| V14 | fixture sizes (leaves 16 x 24, driver 12 x 20, about a dozen configurations, target under 2 MB) | A | A | A |
| V15 | `lts` and `cinhoml` enter every fixture as the sentinel -7777.0 (replaces the V7 clause "previous values") | A | A | A |
| V16 | `cdnc` = 0 with liquid present stays out of the fixtures (ICON divides without a guard; its own `cdnc` is >= 20e6) | A | A | A |
| V17 | the self-check may re-evaluate simple host expressions in NumPy as wiring checks, never as oracle values | A | A | A |
| V18 | half-level pressures of -1e-3 Pa (top) and 1.05e6 Pa (surface) in two driver columns, so the `plev` clamp binds at its call site | A | A | A |
| V19 | extra cases: `chain_cinhomi_0`; `cloud_profiles` with `jks_cloudy` = 1, nlev, nlev+1; gas-table variants; one negative vapour cell (A = all) | A | C | A |
| V20 | `ATAN2(0, 0)` (del1 = 0 together with lts - del2 = 0) is kept OUT of the fixtures: undefined in Fortran (A) / banked (B) | A | B | A |

Stages B and C (2026-12-24; files in the log directory). V21 to V38: `vote3_body.md`, `vote3_{glm,codex}_answer.txt`. V39 to V41:
GLM's answer, received 2026-12-24 14:42 UTC, reads in full `V39: B`, `V40: A`, `V41: A`; it had stayed in the record of the
stage-B session and was copied to `vote4_glm_answer.txt` with its question in stage R. Codex: V39 `vote4_codex_answer.txt`; V40
`reviewB_codex_answer.txt`; V41 was first read out of its review finding there ("Move the slice into `solar_source`", entered as
B); asked explicitly in stage R it answered A (`vote5_codex_answer.txt`: "Raise `ValueError`. Silent truncation can discard
irradiance from an incompatible spectral table"). V42: proposed in GLM's review (`reviewB_glm_answer.txt`, last finding), codex
`reviewD1_codex_answer.txt`.

| id | decision | author | GLM | codex |
|---|---|---|---|---|
| V21 | one module `radiation/icon_aes_rad_host.py`, one function per ICON routine, two composing functions | A | A | A |
| V22 | reuse `M_air_ecrad` / `M_gas_ecrad` (equal to ICON's), add `M_h2o_icon`, `M_o2_icon` next to them (A) / a full ICON table (B) | A | B | A |
| V23 | tracers as named arrays, ICON's tracer indices not ported, a selected but missing array raises | A | A | A |
| V24 | MAX / MIN operand order per site from the disassembly | A | A | A |
| V25 | outputs ICON leaves unwritten are absent / `None` | A | A | A |
| V26 | `ValueError` for rejected `irad_*`, missing arrays, table minimum above maximum, fewer than 11 SW bands | A | A | A |
| V27 | ICON's `(band, column)` layout for emissivity and albedo, 0-based level arguments | A | A | A |
| V28 | `limiter_rel_width` 0.01 for `play` and the radii, `temperature_width_K` 0.1 for `tlay`, `tlev` | A | A | A |
| V29 | absolute one-sided `pressure_width_Pa` = 0.01 at the 0 Pa floor, `limiter_rel_width` at the cap | A | A | A |
| V30 | `cos_zenith_width` = 1e-3 for `mu0` and the day / night factor (A) / 0.01 (B) / keep hard, astronomy (C) | A | C | A |
| V31 | cloud mask ramp of `presence_width` 1e-9 kg/kg below `cqx`, ties stay cloudy | A | A | A |
| V32 | liquid / ice floor, `positive_part_rel_width` 0.01 relative to the cell's total cloud water | A | A | A |
| V33 | `vmr_width` = 1e-9 mol/mol (A) / 1e-10 (B) / hard (C) | A | A | B |
| V34 | `comparison_rel_width` 0.01 for the path threshold and the ice radius gate | A | A | A |
| V35 | no width for `zlwp > 0` (A) / a width (B) | A | A | B |
| V36 | `cinhoml_del1 = 0` (a step) refused unless all widths are 0 | A | A | A |
| V37 | gaps per case, field, column, relative to the column maximum; band probes with the hard port as reference | A | A | A |
| V38 | ICON namelist values excluded from tuning, tiers and bounds pending | A | A | A |
| V39 | of the solar tables carry only `ssi_cmip6_picontrol`, the one ICON reads | B | B | B |
| V40 | the subnormal cell is named, counted and pinned (rule R16) | A | A | A |
| V41 | a band-count mismatch of the irradiance raises (A) / cut silently (B) | A | A | A |
| V42 | a negative `k_lts` with the blend on raises (proposed by GLM) | A | A | A |

Stage D (2026-12-24; `reviewD1_votes.md`, `reviewD1_codex_answer.txt`, `reviewD1_glm_answer.txt`, `reviewD2_codex_answer.txt`):

| id | decision | author | GLM | codex |
|---|---|---|---|---|
| V43 | tolerances of the new tests: `check_grads` order 2, eps 1e-4, atol 1e-6, rtol 1e-5 (switches) / 1e-6 (no switch); jit against eager 1e-12; continuity at the band ends 1e-5 in value, 1e-4 in slope | A | A | A |
| V44 | four probe points per band, at 0.2, 0.4, 0.6, 0.8 of it | A | A | A |
| V45 | non-contiguous g-point limits raise | A | A | A |
| V46 | the four fluxes ICON keeps local are returned, documented, and compared with the library's values | A | A | A |
| V47 | a NaN cloud mass gives path 0 at the default too, as ICON's MERGE (A) / NaN (B) | A | A | A |
| V48 | names of the test, gap and script files | A | A | A |
| V49 | operand order of the smooth limits: withdrawn, its premise was refuted by measurement (Review record, stage D); stage C's order stays | - | - | - |
| V50 | droplet number 0 with liquid gives the upper limit, zero derivative (A) / NaN (B) | A | A | A |
| V51 | limits closer than their smoothing bands raise at a non-zero width (A) / hard limits there (B) | A | A | A |

Stage R (2026-12-24; V52 to V61 `vote5_{body.md,author.txt,glm_answer.txt,codex_answer.txt}`, V62 to V64 `vote6_*`, V65 and V66 `vote7_*`, V67 `vote8_*`,
V68 to V70 `vote9_*`):

| id | decision | author | GLM | codex |
|---|---|---|---|---|
| V52 | `ratio != 0.0` keeps no width (A) / a width (B) / no width, and the mask no longer decides which limit a cell with droplet number 0 gets (C) | C | A | C |
| V53 | tolerances of `test_icon_aes_rad_host.py`: isothermal column rtol 1e-13, one-layer top temperature 1e-14, column budget atol 1e-11 W/m^2, band sum of the incident flux 1e-14: keep (A) / keep, and set rtol = 0 in the budget test (B) | B | A | B |
| V54 | bounds of `test_icon_aes_rad_host_smooth.py`: slope and slope minus hard slope above 1e-2 at every probe point; outside the band (at -0.001 and 1.001 of it) within 1e-9 (A) / equal (B) | B | A | B |
| V55 | self-check of the oracle harness: two sums within 1e-12 relative, "not limited" within 1e-9 for the counts: keep (A) / count from input and bounds (B) | A | A | B |
| V56 | samples of the limits test (20001 even, 4 x 3001 crowded at the joins, fp64 and fp32), the extreme value must equal the limit | A | A | A |
| V57 | fixed numbers of the probes, seeds, 1e-30 divisor, lists of mutants: keep (A) / keep, and add the mutant without the ratio test and an fp32 underflow probe (B) | B | A | B |
| V58 | NaN pressure, temperature, cos(zenith) or tracer: the smooth default returns NaN (A) / ICON's limit (B); for cos(zenith) this is `mu0`, the incident flux is V68 | A | A | A |
| V59 | check of close pressure limits: keep the interval common to all levels, correct its comment (A) / use the exact length of a level's interval (B) | B | A | B |
| V60 | `reduce_icon` keeps ICON's argument `top_at_1`, default true | A | A | A |
| V61 | the stage-A and module details named in the end-of-stage list below | A | A | A |
| V62 | NaN ice radius in a cell with ice: NaN at the default, the table maximum at the hard limit as ICON's compiled MIN; other NaN inputs pass through products and sums | A | A | A |
| V63 | inputs without a check: record them (A) / also refuse a `cos_zenith_width` whose bands at 0 and 1 overlap (B) | B | B | B |
| V64 | numbers that belong to one test and state no tolerance: accept (A) / accept, and check the derivatives of the whole input preparation output by output (B) | B | A | B |
| V65 | mechanics of the compare and mutant scripts: masks read with > 0.5; "bitwise except subnormal" = both sides below 2.2e-308, number and cell pinned by the test; 1e-300 as divisor of a printed ratio; the first 12 of 14 irradiances in the 12-band fixture; the constants 100 and 1 written in the script; a mutant is one unique text replacement, caught = an array differs / pytest names a failed test; `--no-libm` asserts nothing: accept (A) / accept, and refuse a port gas without a banked counterpart (B) | B | A | B |
| V66 | bands of two limits may touch (true for the absolute widths; for the relative ones see V67); width 0 has no check of close limits; widths are 0 or in the range of `validate_smoothing_width` (`legoesm/core/smooth.py:324`); the probe of the `mu0` floor names its band 1e-10 to 1e-3, exact end 1e-3 + 1e-10 | A | A | A |
| V67 | check of close relative limits: keep `width * (low + high)`, a sufficient criterion (overlapping bands never pass at any width; at width 0.01 limits whose ratio is up to 5e-7 above that of touching bands are refused too), and say so (A) / compute the exact ends, which needs a guard for widths from 2 on (B) | A | A | B |
| V68 | NaN cos(zenith), incident solar flux: 0 in both forms as ICON's MERGE, and say so (A) / NaN at the default (B) | A | A | A |
| V69 | that statement rests on the audit's job log (A) / also on an assertion in `test_nan_state_surfaces_at_the_default`, with a mutant (B) | A | B | B |
| V70 | rows of `docs/icon_port/schemes/aes_rrtmgp_host_recipe.json`: each names the condition of "bitwise" and its own largest difference without it (A) / one bound, 1.5e-13, for all (B) | A | A | A |

codex in V63 also wanted a negative width of the stability blend refused; the author and GLM did not: ICON computes with it and the
blend stays smooth. The author's V63, V64 and V65 were A before codex's answer and are recorded with the reason for the change in
`vote6_author.txt` and `vote7_author.txt`. GLM remarked on V57 that a divisor of 1e-30 overflows in fp32: the divisor is under `stop_gradient` and the
test passes in fp32 (`smooth_11938043`).

Voter remarks kept: GLM on V4, a stand-in that only logs must leave every array the host reads
later defined (they are INOUT arrays already filled; the diagnostics stay at the sentinel). codex
on V7, unwritten `INTENT(OUT)` elements are formally undefined and must be masked from numerical
verdicts (rule H16). codex on V14, ozone options 5 and 6 share one source arm (gas_profiles:256).
GLM on V19 (C): add everything except the negative vapour cell and, "unless ICON demonstrably clamps
it", the tracer index above `ntracer`; ICON does clamp it (`MIN(ico2, ntracer)`, gas_profiles:89, :109),
and the vapour floor is the same statement as for every other gas (:300). V20: GLM asked in review
round 1 for the case with both arguments zero (counted as B); codex showed in round 2 that the
Fortran standard leaves it undefined (its finding, counted as A).

End-of-stage list of choices: every item above is VOTED. V61 covers the details the earlier stages had listed as the author's own, none of
which enters ICON's arithmetic: `ltimer = .FALSE.` in the timer stand-in; the stand-ins initialise the library containers with zeros; the
store key names; values and seeds of the synthetic inputs within the voted fixture design; the exact 16 driver configurations; the
shared-inputs layout of the driver cases (adopted to meet the voted size target, 4.78 MB -> 1.96 MB); names inside the module; the arrays
the compare script leaves out, with their reasons (`NOT_PORTED`). UNASKED: none.

## UNCOVERED (gcov -b -c of the six scheme files, `banked/coverage.txt`, job 11922848)

Executable lines / never executed: radiation 106 / 0, interface 541 / 15, gas_profiles 147 / 14,
fluxes_icon 73 / 1; the two data modules have no executable line.

Source code the fixtures do not reach (never "passing"):
- `snow_profiles`, gas_profiles:410-446 (no caller in ICON; V8).
- The model-abort branches: interface:1026-1029 and :1248-1251 (table minimum radius above the
  maximum), gas_profiles:242-243 and :257-258 (`irad` 4, 5 or 6 for a gas other than ozone; ICON's
  `eval_aes_rad_config` rejects it before), fluxes_icon:100 and :106 (`RETURN` on a library error
  message), the `stop_on_err` stops.
- Every `IF (ltimer) CALL timer_*` call (60 sites; timers are off) incl. interface:793.
- `set_fractions` called twice on one object (fluxes_icon:56, the already-allocated arm).
- `irad_aero /= 0` with a value outside {12, 13, 18, 19} (interface:294-295; rejected by ICON's eval).
- Code not compiled in this build: the OpenACC branch of `rearrange_bands2rrtmgp` (interface:1774-1790),
  `RRTMGP_MERGE_DEBUG` (interface:1347-1360), every `!$ACC` directive.
- More than one domain (`jg > 1`), more than one block (`jb > 1`).
Not source arms: interface:281-283, :367-369, :1623-1625, :1643-1645 are the allocation-failure calls
gfortran attaches to the continuation lines of executed `ALLOCATE` statements; `END MODULE` lines;
the remaining "untaken branch" lines are array-descriptor and zero-trip-loop branches on routine
headers and array statements (listed in full in `coverage.txt`).
Not exercised by design: NaN / Inf inputs; `cdnc = 0` (V16), `dz = 0`, non-positive FULL-level
pressures (ICON has no guard there and its own inputs never take these values); `ATAN2(0, 0)` (V20).
Not verified: the within-band weights of the library's default solar source (an input here).
For the port, beyond the list above: a column of one layer (analytic test only); the order of `q*m*frad` and
`q*mmr2vmr*frad` for factors other than 0 and powers of two; the behaviour of the hard form for NaN inputs, taken from the
disassembly; any use with the repo's own RTE+RRTMGP kernel.

## OPEN FOR COORDINATOR

1. Finding F1 (suspected, not proven): ICON seems to apply the PAR fractions one band too low in the RRTMGP band
   order. The port reproduces ICON, no corrected variant (decided 2026-12-24); named in the pull request.
2. Wiring facts for whoever wires this later (unchanged from the scout report, not blocking the
   kernels): ICON's gas tables are the extended 100-355 K ones and its cloud-optics tables differ
   from the repo's; ICON's longwave call uses absorption-only optical properties; the library
   version ICON pins (0a8f3011) is not on disk.
3. The fixtures use the quiet-sun source of ICON's shortwave table as the library's default solar
   source. Which spectrum the wired kernel uses is a wiring question; the host arithmetic does not
   depend on it.

## HANDOFF

- Branch `feat/icon2-aes_rrtmgp_host_recipe`; trees `/burg-archive/glab/users/pg2328/_icon2_aes_rrtmgp_host_recipe_{edit,job}`;
  logs, vote and review files, `jobids.txt`, `submit.sh` (moves the job tree to the pushed head and submits `<tag>
  "<command>"` pairs), `verify.sh` (the full verification set), `st.sh` (its decisive log lines) and `submit_oracle.sh` in
  `/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/aes_rrtmgp_host_recipe/`.
- Stages A to D are done, the findings of both audits E are settled (stage R). Verdicts of the last review round and the head they are
  for: `verdicts.txt` in that directory.
  Files: the module `radiation/icon_aes_rad_host.py`; two constants in `legoesm/constants.py`; one line in
  `param_collector.SPEC_MODULES`; `port/compare_port.py`, `port/smooth_gaps.py`, `port/smooth_mutants.py`,
  `port/minmax_sites.txt`; the two tests `tests/atmosphere/test_icon_aes_rad_host{,_smooth}.py` with
  `icon_aes_rad_host_smooth_gaps.json`; `docs/icon_port/schemes/aes_rrtmgp_host_recipe.json` (16 ported rows, 5 not
  applicable). Nothing calls the module.
- Next: the coordinator decides about a check of the last difference, cf41cb2a93 to the head, and merges.
- To re-measure the gaps after a change of a smooth form: `smooth_gaps.py banked OUT.json` under the XLA flags of
  `tests/atmosphere/conftest.py`, copy OUT.json over the stored table, give the reason in the commit. The mutants of the
  smooth default need a throwaway tree (`MUTANT=1`): `mutjobs.sh 5` runs them in five jobs on copies in node-local scratch.
- Choices: all VOTED (tables above); UNASKED: none. Open votes: none. Open for the coordinator: the three items above.
