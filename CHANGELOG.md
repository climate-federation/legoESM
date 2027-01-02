# Changelog

All notable changes to legoESM. Format roughly follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## Unreleased

### Added

- **`precision` fp32 and mixed on FV3 duo; fp32 on the Gaussian grid.** FV3 duo
  accepts `mixed` (float32 state, energy sums in float64), and its column lane,
  the one with physics, accepts `fp32` and `mixed`. On a Gaussian grid the
  driver turns JAX's x64 on by itself, so spectral and SPEEDY start in `fp32`.
  The spectral column lane still steps in float64 and logs a warning.
  fp64 results do not change. `mixed` keeps SPEEDY in float64.

- **`mixed` on the spectral core: float32 work, air mass as in float64.** Only
  ln p_s is carried in complex128; the other fields, the tendencies and the
  physics are float32 (RTX 5090, T106 with 26 levels: 77 to 17 ms per step).
  Before, `mixed` ran this core entirely in float64.
  Its leapfrog option kept the older time level in float64 even in `fp32`, and
  the physics evaluated there with it; that level is now rounded like the newer
  one (T63, 26 levels, Kessler: 217 to 14 ms per step).

- **`mixed` on MPAS and lat-lon: 2 to 3 times faster, air mass still exact.**
  The surface pressure, kept in float64, no longer turns the layer masses and
  most of the step into float64; only the air-mass fluxes are summed in float64
  (RTX 5090: 17.2 to 7.9 ms per step on 40962 MPAS cells, 23.7 to 7.2 on 256
  latitudes, 26 levels). Needs a shared vertical form (`sb81_theta`, `as83*`);
  `legacy` is unchanged. SPEEDY with Kessler runs in `fp32` and `mixed`: its
  tracer masses are float64 and physics sees the mixing ratio they hold. fp64
  results do not change.

- **ICON in `fp32` with rain, and a real `mixed`.** Both step dynamics and
  physics in float32, continuity and tracer transport in float64 (RTX 5090,
  81920 cells, 60 levels, dry: 201 to 86 ms per step). `mixed` also stores
  density and tracers in float64, so the dry air is exact; `fp32` with rain was
  refused before; ICON now turns JAX's x64 on by itself. Water is added to the
  air in float64 in both: in float32 a rainy run lost dry air at 5e-10 per step.
  In float32 `theta_v` is updated by an increment, which keeps it 12 times closer
  to the equation of state. fp64 results do not change.

- **Lat-lon ocean: friction returned as heat with the outer AB2 (opt-in).**
  `outer_integrator="ab2"` with `frictional_heating=True` now warms the water by
  what friction and the surface-wave solver take, the extrapolated part included.
  Off by default, bit for bit. Not returned: what AB2 gains or loses by
  extrapolating rotation (2 % of the energy of a weak sheared flow in 20 steps of
  600 s, with no friction), the energy mixing raises and the pressure exchange.
  Leapfrog still refuses the option and says why.

- **ePBL vertical mixing (`VerticalMixingConfig(scheme="epbl")`).** A JAX
  port of MOM6's `MOM_energetic_PBL` (created by B. G. Reichl and R. Hallberg;
  machine-learned diffusivity options by A. Sane), swappable with KPP and
  CATKE, differentiable, MOM6 parameter names and defaults in `EPBLConfig`
  (except von Karman: legoESM uses 0.4 where MOM6 uses 0.41).
  New option `EPBLConfig.k_after_surface_flux` (default `False`, legoESM/KPP
  order): when `True` the ocean single-column model applies the surface flux
  first and then evaluates ePBL on the updated column, as MOM6 does, so the
  legoESM single-column model can be compared one-to-one with the MOM6
  single-column model; every other driver rejects it. A single-column test
  case against MOM6 is documented (agreement to ~1e-3 degC with the MOM6
  order). The OMIP driver accepts `--vertical-mixing-scheme epbl` plus
  `--woa-t-var/--woa-s-var/--woa-month` and `--monthly-mld-sst`. See
  `docs/ocean/specs/epbl_energetic_pbl.md`.

- **Orchestrator provenance env vars.** `build_run_manifest()` now reads
  `LEGOESM_RUNNER_TAG` into a new `reproducibility.orchestrator_tag` field and
  `LEGOESM_RUNNER_PATCHES` (comma-separated list, appended to the caller's
  patches, duplicates and blanks dropped), so a downstream orchestrator (e.g. legoESM-ocean-runners'
  `run.sh`) can identify itself and its patch chain on every lane.
  `runner_tag` is left as the entry script's tag: replay specs and the
  one-run-per-directory check key on it. No schema bump: validation accepts
  the added optional key.
- **`run_omip_core2.py` short-run flags.** `--days` runs for a day
  budget instead of the standard `--years` / `--smoke` budget (short tests
  that are not the 10-day smoke), `--synthetic-forcing` explicitly opts in
  to synthetic forcing (default stays real CORE-II data — a silent
  fallback would corrupt the NEMO comparison invisibly), and
  `--forcing-scale` scales surface forcing amplitude (sensitivity tests /
  cold-start shock reduction). Contributed from the
  legoESM-ocean-runners tripole-OMIP orchestration lane.
- **physics:** `PhysicsConfig.gradient` (`PhysicsGradientConfig`) selects how
  the physics is differentiated without changing forward values: modules
  frozen for the derivative, gradient stops on condensate/number tracers,
  physics carries and named sites, and per-kernel backward overrides (`exact`,
  `frozen`) that keep the kernel's exact parameter partials. Default: exact
  derivative, unchanged behaviour. Run decks select it with one mapping,
  `physics_gradient:` (`ExperimentConfig.physics_gradient`, CLI
  `--physics-gradient JSON`), resolved by
  `physics_pipeline.physics_gradient_config_for` on the column lane (MPAS
  grid or `dycore.column_lane`; other lanes refuse it);
  `config/amip/amip_production_dynamics_only_gradient.yaml` freezes all five
  modules (the dynamics-only derivative).

### Changed

- **ORCA1 production ocean card: vertical flow at the steps of the sea floor as in NEMO (#3429).**
  `orca1_faithful_card.sbatch` sets the new option `--zad-bottom-face-mask nemo_faithful` of
  `run_omip_core2.py` (tripole with `--vertical-momentum-scheme nemo_advective`). A velocity face that
  ends on a step keeps the vertical flow of the deeper neighbour; the library default `min_rule` sets it
  to zero and so takes kinetic energy out there. The effect is small: 0.009 mW/m2 in the
  mean of 30 days, about 0.1 % of the wind work. In a 30-day pair (one January, step 450 s, the card has 150 s)
  kinetic energy, transports, surface temperature and mixed layer change by about 0.1 % or less, the
  largest current of the month by 4 % (1.70 to 1.76 m/s). On the last day the loss fell only by 40 to
  45 %, not to zero as expected before the runs: the rest comes from the Hollingsworth form of the
  kinetic energy, which stays. The library default and all other cards stay as they are.
- **Production land has five layers of snow.** `config/amip/amip_production.yaml`,
  `config/cmip/cmip_ocean_slab.yaml` and the decks that include them, but for the two
  without soil (`amip_prescribed_land`, `em2009_aquaplanet`), run
  `land_snow_scheme: layered` with `land_snow_layers: clm5` instead of one store of
  snow without a temperature of its own. New baseline for the runs of these decks;
  an older checkpoint or start file gets its layers from its snow water.
- **License: MIT.** legoESM is now released under the MIT License, replacing
  PolyForm Noncommercial 1.0.0; the separate commercial license is withdrawn.
  The root package metadata now matches the component packages, which already
  declared MIT. Bundled third-party code keeps its own license.
- **Tridiagonal and banded solves are forward-differentiable (`jax.jvp`,
  `jacfwd`).** `thomas_solve`, `diffusion_thomas_solve`, `pcr_solve_batched`
  and `thomas_solve_shared` (`legoesm.timestepping.tridiagonal`) and
  `lapack_band_solve` (`legoesm.timestepping.banded`) were reverse-only
  `custom_vjp`s; each is now a `jax.lax.custom_linear_solve` whose `solve` is
  the existing sweep (forward values bit-identical) and whose
  `transpose_solve` is the same sweep on the transposed bands (what the VJP
  rules did). Forward, reverse and higher-order derivatives all come from that
  one rule, the derivative of the ideal solve, so tangent-linear runs no longer
  need to swap in the undecorated primal. Reverse gradients are bit-identical
  to the old VJPs when bands and right-hand side share a dtype (under jit the
  shared and diffusion solves can differ by 1 ulp); with mixed dtypes they
  move at most at the narrow dtype's rounding (the band cotangents now use the
  unrounded solution). Reverse mode saves the same residuals as
  before (the `matvec` is rematerialised). Their backward is now traced with
  the forward, under the forward's numerics mode (the `numerics_mode` known
  hole no longer applies to them), and a float32 second derivative at a
  near-singular Thomas pivot (1e-30) is finite (NaN since #1736). The band
  solve's
  skip-free elimination (`_finite_or_skipping`), which existed only to make
  its VJP rule differentiable, is removed; its reverse pass now runs two band
  solves instead of four. `test_advection_grad_underflow.py::
  test_model_rollout_grads_finite_f32`, held for the missing JVP, passes.

### Removed

- **The historical FV3 cube cores, with their tests and notes.** FV3 duo is the
  only cube atmosphere core; the cube ocean is unchanged. `CDGridShallowWaterModel`,
  `FV3FBShallowWaterModel`, `FV3EdgeShallowWaterModel`, `legoesm.core.fv3_sw_core`,
  `legoesm.core.fv_tp_2d`, `legoesm.grids.dgrid_halo` and the
  `legoesm.sw_barotropics` entry points no longer exist; importing them fails.
  No driver could select them since 2026-12-01, so no driver run changes. The
  matrix options `--sw-core`, `--fv3-native-grid` and `--fv3-native-angles`, the
  `cube_ah01` arm of the baroclinic-growth job and the old core's batch jobs are
  gone too. See
  `docs/architecture/cube_duo_only_retirement.md`.

- **`legoesm test` and `legoesm benchmark` CLI subcommands (#2780).** Both
  drove the retired legacy cubed-sphere core and had been left as stubs that
  always raised `ValueError`; argparse now rejects them (exit code 2). For
  shallow-water test cases use
  `scripts/matrix/run_atmosphere_test_matrix.py --only sw`.

### Fixed

- **Ocean, `pgf_scheme="smc03"`: land of zero depth no longer makes the pressure force NaN.**
- **Ocean: side diffusion of heat and salt divides by the layer's own thickness.** It used at least 1e-10 m, so
  a thinner layer gained or lost heat. Dry layers get no tendency. Lat-lon, MPAS and cube oceans; layers above
  1e-10 m do not change.
- **Coupled restart files written before the ocean kept its water's heat.** Ice whose vapour fluxes cancel keeps
  its heat of fusion, and a newer file without `water_heat` is refused instead of read as zero.

- **FESOM2 comparison card:** default to implicit vertical mixing for tracers and momentum at 2400 s; `VMIX=explicit` remains available. Older runs with the explicit default are not comparable (#3570).

- **`run_omip.py` runs with several sea-ice thickness categories (#3521).** `--ice-categories 5
  --ice-lead-freeze-source ice_skin` stopped with a shape error: the open water of a cell was formed from the
  cover of each category, not from their sum.
- **Lat-lon ocean: land that carries a depth is rock (#3479).** The bathymetry of the lat-lon grid gives land the
  full depth, and the vertical coordinate built from it counted land as water. The triads of GM/Redi cooled bottom
  cells beside land far below any water around them (-6.6 degC in ten days), and the tracer advection took its
  slopes at the coast from water of 0 degC and 0 psu. Every step now reads the coordinate together with the land
  mask of the state. Results of `run_omip.py --grid latlon` with a bathymetry file and of the OceanBench set-up
  change along the coasts; the tripole production card does not (none of its land carries a depth).

- **Ocean, lat-lon: `run_omip.py` with JRA55 forcing filters the polar currents on one device, too.** The
  compiled loop over the steps called a part of the step that ends before the polar filter, so the filter that
  the lat-lon grid with topography always asks for ran with several devices and with restoring forcing only. Now
  one device and several give the same run. The functional (differentiable) coupled step had the same gap; it
  now refuses `freeze_floor` and every `outer_integrator` but `"forward_euler"`, which it ignored without a word.
  Changed results: `run_omip.py --grid latlon` with JRA55 forcing on one device
  (`fesom2_comparison/run_omip_jra55_fesom_match.sbatch`). No switch back.
- **Six ocean scripts start again.** `run_global_overturning_mpas_baseline.py`, `run_global_overturning_mpas_50yr_implicit.py`,
  `run_mpas_etopo_spinup.py`, `run_acc_freerun.py`, `run_pgf_tier_ladder.py` and `profile_mpas_ocean.py` read options from
  a config group that the command line and the MPAS config do not have (since June 2026). The overturning case on MPAS
  also handed its constant mixing over twice, which MPAS refuses. No numerics change. A test now reads every script
  for this mistake.


- **`scripts/run/run_eady_rebuilt.py` starts again.** Its command line read `args.barotropic.barotropic_solver`,
  which does not exist, since the solver options moved into their own group (June 2026).

- **WENO: flow to the west, south or upward is treated like flow to the east, north or downward (#3528).** The
  smoothness weights for flow from the right were those of a cell one further on, in all three orders (5, 7, 9). There
  is now one table, read on the reversed stencil for flow from the right. Changes the results of the ocean cases that
  follow Oceananigans and of large-eddy runs with `weno5`; no OMIP or AMIP card uses it. Flow from the left keeps its
  values, and nothing is lost or created: one flux per face, before and after.

- **Ocean tracers, lat-lon grid: the parabolic scheme takes the zonal face value from the right edge (#3527).**
  `tracer_advection="ppm"` and `"ppm_fct"` (BENCH's recipe `legoesm_nemo_like_v1`) used the edge one cell further
  east: flow to the east carried the value of the downstream cell, flow to the west plain upwind. The zonal value is
  now built like the meridional one. Heat and salt were and are conserved. New tests hold the
  tracer schemes (all but WENO, see #3528) to the same result in the mirrored ocean.

- **Hard saturation adjustment on the GPU.** The 30 bisection passes are now a
  `lax` loop. Written out, XLA merged them into one kernel that took 125 s per
  call on synthetic data (1152 columns, 20 levels, A100); as a loop it takes
  0.7 ms. Values are unchanged.

- **Ocean tracers, lat-lon and tripole: the limiter treats flow to the west and south like flow to the east and
  north (#3480).** `tracer_advection="tvd"` (default) and `"superbee"` (production tripole card) had the slope ratio
  of westward and southward flow with the wrong sign: plain upwind on smooth slopes, and extremes that grew. Heat and
  salt were and are conserved. Results of all lat-lon and tripole ocean runs with these schemes change; MPAS does not.

- **Sea ice neither grows on land nor crosses the coast (#3512).** The ice transport had no land mask: ice drifted
  onto dry cells, where no ocean gets its water back, and ice grown on dry cells drifted into the sea.
  `step_sea_ice(ocean_mask=...)` closes the coast on the tripole, lat-lon, MPAS and cube grids and leaves dry
  cells as they are; `run_omip_core2.py`, `run_omip.py` and the coupled model (with the water part of each
  cell) pass it. Results of runs with moving ice change. In 23 January days on the 1 degree tripole grid about
  a tenth of the ice had been lost onto land.

- **Sea ice: the ocean melts the snow it gets from ice that retreats, melts away or ridges (#3503).** The
  water arrived as liquid and nobody paid `L_f` per kg. Ridging now uses the density of the run's own snow
  (`SnowConfig.rho_snow`), too. Results of runs with the snow model change.

- **Sea ice: sea water that freezes in flooded snow (#3502) and pond water that refreezes give their latent
  heat to the ocean.** The first gave it to nobody (`L_f` per kg lost), the second charged the ocean for it
  (`2 L_f` per kg lost). Results of runs with the snow model and flooding, or with melt ponds, change.

- **Sea ice: water that freezes in a lead gives its latent heat to the ocean (#3504).** With
  `lead_freeze_source="ice_skin"` (the default of `SeaIceConfig`, `run_omip.py --jra55-sea-ice` and the
  coupled model; the only form of the slab and the older dynamic path) the ocean was charged that heat
  instead, so ocean plus ice lost `2 L_f` per kg of new ice more than the air took. Results of these runs
  change; `run_omip_core2.py` runs `nemo_qlead` by default and does not.

- **Sea ice in `run_omip_core2.py`: sea water freezes at the point of its own surface salinity by default
  (#3483).** The fixed -1.8 C cooled water fresher than about 32.8 PSU below its freezing point. New
  default `unesco` for `--prognostic-sea-ice` (both time loops) and for `--freeze-floor` / `--ice-thermo`
  (the cube has no freeze floor and says so now). `--freeze-scheme` where nothing reads it is refused.
  `--ice-freeze-scheme constant` / `--freeze-scheme constant` give the old value; the job scripts that
  reproduce or extend an older run name it. Restarts record the scheme and warn when it changes.
  **Results change.**

- **The same freezing point in the coupled driver over a dynamic ocean and in the JRA55 lane of
  `run_omip.py` (#3483).** `CoupledConfig.ice_freeze_scheme` / `--ice-freeze-scheme`, default `unesco`,
  `constant` = the fixed value; a slab ocean keeps the fixed value. In `run_omip.py` it also sets the
  temperature floor and `--frazil`, which now uses the pressure of the actual cell. **Results change.**

- **Ocean drivers: the vertical part of Redi mixing goes into the implicit vertical solve by default
  (#3468).** Explicit, `kappa S^2 dT/dz` is unstable in the metre-thin top layers of the 75-level grids.
  Changes the tripole recipe of `run_omip_core2.py` and `run_omip.py`, the lat-lon ocean with sea floor
  when the vertical mixing is implicit, the coupled tripole ocean, `run_tripole_20yr.py` and
  `run_comparison_latlon.py`. `GMRediConfig.implicit_K33` itself stays `False`; MPAS keeps the explicit
  form. `--no-gm-implicit-k33` (coupled: the same) names the explicit form and gives the old results
  bit for bit. **Results change.**

- **Aerosol droplet number on the spectral core.** `nc_from_aerosol` did
  nothing there: the rain physics ran on `Nc_0`, the radiation on
  `Nc_default`. Both now read one number from the aerosol, as on the
  hydrostatic and MPAS lanes; lanes that cannot read it refuse the switch.
  The classical WeatherBench decks now say `false`, which is what their runs did.

- **Ocean GM/Redi with `implicit_K33=True`: the vertical part of Redi is applied once, from the slopes of
  its own scheme (#3468).** With `slope_scheme="centered"` the operator kept `kappa S^2 dT/dz` in its
  explicit flux and the vertical solve added it again, twice the vertical mixing. With `"triads"` and
  `slope_positions="nemo_native"` the solve took NEMO's slopes for a triad operator. Explicit operator and
  implicit solve now share one definition per scheme, and the solve no longer mixes too much above partial
  bottom cells, where it divided by a shorter distance than the operator. MPAS refuses the flag, which it ignored. The default
  stays `False`. **Results change** for the NEMO recipes `rest` and `eady` and for triads with the flag
  over partial bottom cells; no committed run card combines the flag with `"centered"`.

- **The lat-lon ocean keeps heat and salt over topography; results change.** Two
  repairs of #3469. (1) `K_h` and `K_bih` act on temperature and salinity in flux
  form with the layer thickness and the masks of each level, on the lat-lon and
  the MPAS grid (#3470). (2) The polar filter acts on the currents only; it no
  longer mixes water with the values stored in the rock. Polar rows too narrow for
  the explicit lateral tracer mixing mix implicitly along the row instead; the
  model prints which. Neither has a switch back.
  Changed results: `run_omip.py --grid latlon`
  (`fesom2_comparison/run_omip_jra55_fesom_match.sbatch`); the lat-lon cards of
  `run_omip_core2.py` (`rerun_ll3_ri015`, `run_core2_llsmoke`,
  `run_faithful_ll2_base_ab`, `run_faithful_ll2_noiwm_ab`, `run_faithful_ll2_p45`,
  `run_ll8_kppeice`, `run_ll_ship1`, `run_ll_ship2`); MPAS runs over topography with
  `K_h` or `K_bih` above 0 (`run_mpas_etopo_spinup.py`). Not changed: the tripole and
  MPAS OMIP cards and the coupled model (`K_h` = `K_bih` = 0, no polar filter).
  `use_polar_filter` now refuses, with an error that names it, what the implicit rows
  cannot replace: prognostic eddy energy, the Veros triad weights,
  `slope_scheme="nemo_iso_lap"`, a Redi coefficient that varies in space,
  `prescribed_flow`, and leapfrog-type time steps.
- **Land: the evaporation of dry ground no longer goes on and off every other half hour (#3349).** The
  two-leaf canopy took the humidity of the soil's pores from the water at the start of the step. In a
  top layer of 3 mm one half hour of evaporation empties the dry pores, the next evaporates nothing.
  `solve_richards` now takes the ground's evaporation at the humidity of the end of the step, together
  with the water (`evap_slope`, `T_top`, from the canopy's own `E_bare_slope`); the difference in latent
  heat goes to the sensible heat like any demand the soil does not meet. Water and energy close as
  before. **Results change** for every run of the two-leaf canopy over multilayer soil where the ground is
  dry: about 20 times fewer reversals, mean latent heat 0.1 % lower. SimpleSEB and CLM-ML are unchanged.

- **Turbulence schemes `louis`, `clubb_lite` and `smagorinsky` keep the energy of the column (#3384).** They
  took kinetic energy from the wind and returned no heat, and mixed potential temperature, which makes or
  loses energy in a column that is not neutral. They now return the heat where the wind loses it and mix dry
  static energy, as `holtslag_boville` does. No switch. This changes runs with these schemes; production
  (`clubb`) is not affected. Parameters trained with them were fitted without the heat.
- **Five snow layers: the air pays the heat that snow, rain and sublimated ice bring.** The pack credited
  itself with what its water brings relative to 0 degC, and nobody paid. The sensible heat now carries it
  in the same step. The snow itself is unchanged; one store of snow never had the term.
- **Non-hydrostatic FV3 cube core: no floor on the pressure (#2769).** FV3 keeps the full pressure of a
  layer above 5 % of its hydrostatic pressure. Where that floor acts it changes the layer's thickness, and
  the energy with it, and nothing returns the difference unless the global energy fixer is on. The model now
  runs without it (`FV3DuoConfig.p_fac = 0`; `0.05` is FV3's value). Results are the same bits as long as no
  layer falls that low. In 2,546 stored states of real-terrain runs (C192, 64 levels) the lowest value is 94 %.
  A pressure of zero or less still stops the run.
- **The moisture budget's residual counts all water in the air.** `moisture_residual` (evaporation minus
  rain minus change of the store) took the vapour alone as the store, so a change of the cloud, rain, ice
  and snow in the air read as a leak: up to 0.008 mm/day in the production deck on the coarse mesh, where
  the water closes to 2e-11 mm/day. Only the report changes, not the model; `column_water` stays the vapour.
- **Kain-Fritsch and Kuo on hybrid levels without the dycore's own pressure velocity are refused.** The
  vertical wind that starts both schemes was then diagnosed by the continuity of a pure sigma coordinate,
  which is wrong on hybrid levels. The other schemes already refused it. The lat-lon model passes its own
  field and is not affected; no committed deck and no training run is stopped (they use sigma levels).
- **Lat-lon grid: the schemes that need the resolved vertical wind read the core's own (#3366).** Thompson,
  the ICON microphysics, WRF Tiedtke and MYNN-EDMF on sigma levels, and Kain-Fritsch and Kuo on any levels
  diagnosed it from winds averaged to the cell centres, which changes the grid scale: on a real state the
  correlation with the core's was 0.53 on sigma and 0.26 on hybrid levels. They now get the core's Dp/Dt at
  the full levels, on the path that Thompson and ICON already had on hybrid levels (#3309). Tiedtke and
  MYNN-EDMF therefore run on hybrid levels too. **Results change** for these schemes on the lat-lon grid; of
  the committed decks that is `amip_icon_2mom_lwf`. Training runs that carry cell-centre winds still
  diagnose it.
- **Lat-lon grid: divergence and curl let no flux through the pole (#3331).** The side at the pole, which has
  no length, got a flux, and the error in the polar row was 6 to 24 times the field and grew with
  resolution. A side now has the mean wind of its two cells and its own length, as in the flux operators:
  first order in the polar row, second order over the sphere. The price: the divergence is the negative
  adjoint of the centred gradient to second order in the grid spacing only; no budget of the model pairs the
  two. **Results change** where a scheme diagnoses the resolved vertical wind on a lat-lon grid outside the
  column lane: Kain-Fritsch and Kuo, and on pure sigma levels WRF Tiedtke, Thompson, the ICON microphysics
  and MYNN-EDMF. Of the committed decks that is `amip_icon_2mom_lwf`. The large-scale forcing of a single
  column taken from a lat-lon state (`extract_column_forcing_latlon`) changes too.
- **Lat-lon grid: the halo across a pole holds the cells half a turn away (#3331).** It was turned by half
  of the row INCLUDING its wrapped columns and sat 1 to 3 columns off, in serial, MPI and sharded runs.
  Beside the poles the advection operator of the C-grid atmosphere (temperature, tracers) is 5 to 8 times
  more accurate; the forces and strain rates of the ice, which had an error of the size of the field at any
  resolution, now converge; the net divergence over the sphere is zero to round-off. **Results change** for
  the lat-lon C-grid atmosphere (`amip_production_latlon48` and every other lat-lon deck), for sea ice on
  `latlon` grids that reach a pole, and for convection schemes that use moisture convergence or resolved
  omega on lat-lon. The lat-lon ocean does not change.
- **Lat-lon and MPAS oceans: the default vertical momentum term fits the horizontal ones.**
  `vertical_momentum_scheme="upwind_perturbation"` computed the flux `-d(w u')/dz` next to the
  vector-invariant horizontal terms, whose partner is `-w du/dz`. The difference speeds up every
  current on diverging water. Strong friction hid it; with the friction of the OMIP production cards
  1-degree runs blew up within 6 to 15 days. The default now follows `momentum_advection`:
  `-w du/dz` (first-order upwind) for `vector_invariant`, the flux for `flux_form`. With
  `adaptive_implicit_vertadv` it also hands the depth mean of the term to the barotropic solver, and
  that option is refused with `barotropic_solver="implicit_unsplit"`, which would skip the term.
  **Results change** for coupled, OMIP, MPAS and idealised runs with vector-invariant momentum that name
  no vertical scheme, and equally for those that name `upwind_perturbation`: the name stays valid and now
  means the new form. No setting brings the old pairing back; use an older version for it. The three
  OMIP production cards (`orca1_faithful_card`, `_fesom_orca1faithtint_d30`, `_mpas_orca1faithtint_d30`)
  name `nemo_advective` and do not change; the other OMIP cards name nothing and do, also the 1-degree
  standard card of August 2026.

- **Tripole OMIP production card: the NEMO vertical momentum term reaches the depth-mean current.**
  With `adaptive_implicit_vertadv` the term is applied after the barotropic solve, which must not change
  the depth-mean current. For `vertical_momentum_scheme="nemo_advective"` the depth mean of `-w du/dz` was
  taken out there and passed to nothing; it now enters the forcing of the barotropic solver, as NEMO does.
  **Results change** for `orca1_faithful_card.sbatch` and any other lat-lon or tripole run that combines
  the two options; the FESOM and MPAS production cards do not use the stage. `nemo_advective` with that
  option and WENO momentum advection, which would still lose the part, is refused.

- **Tripole OMIP production card: a current that is uniform in the vertical is left alone by both shares of
  the NEMO vertical momentum term (#2525).** With `adaptive_implicit_vertadv` and
  `vertical_momentum_scheme="nemo_advective"` the part of the term that is solved implicitly was a flux,
  `-d(w u)/dz`, next to `-w du/dz` in the explicit part. Both are `-w du/dz` now, as in NEMO 5, with the same
  area-weighted `w`; the split now also counts the water a level receives.
  **Results change** where that split is active, for `orca1_faithful_card.sbatch` and any other lat-lon or
  tripole run that combines the two options.

- **Cube grid: winds at the cube corners, gradient at the north pole.** On the
  FV3 grid (`gnomonic="ed"`, the cube ocean's grid) `center_to_dgrid_vector`
  read the halo wind next to each cube corner half a cell off and averaged in a
  diagonal cell that does not exist at a cube vertex. The vorticity error of the
  corner cells never shrank with resolution; it now falls at first order
  (#2976). At the north pole node of that grid the stored longitude and corner
  angle came from two lattices, so `arakawa_lamb_gradient` returned the gradient
  with the wrong sign. Cube ocean results change near the corners and at that
  node.

- **Cube ocean: scalars are read at the right place across a cube edge.** On the
  same grid the second and third halo row used the offsets of the first and were
  read up to 0.4 cells off, and the halo cell beside each cube corner was a copy
  of the neighbour's end cell, half a cell off. So the error of the horizontal
  tracer tendency did not shrink with resolution: at C96 it was 2.6 % of the
  typical tendency beside the cube edges and 27 % at the corners, now 0.06 % and
  0.2 % (#3250). The cell beside a corner is now a mean of two cells with positive
  weights. Cube ocean results change along the cube edges, sea ice included. The
  wind lift, the equiangular cube and the cube atmosphere do not change. One
  exception on every cube: the `smc03` pressure scheme with partial bottom cells
  takes its reference depth across an edge from the true neighbour cells, no
  longer from a blend with the fill value of rock cells.

- **Sea ice on the cube and the lat-lon grid: transport no longer makes ice.** The flux through
  a cell face used the wind along a grid line, which on the cube meets the face at
  60 to 120 degrees; each panel computed its own flux through a common edge; and
  beside open water a cell could give more ice than it had, which the cut at zero
  then replaced. A patch that slid along a cube edge gained 16 % of its volume in
  20 days, one that passed a cube corner 41 %, at any resolution (#3319). The
  lat-lon grid had the third fault: a sharp disc gained 2 to 7 %. The books now
  close to round-off without a fixer. Results change for every run that moves ice
  on a cube or a lat-lon grid (`transport="advect"`), not on MPAS or the tripole.

- **Keep multilayer land state and MPAS land outputs in the policy storage dtype under `JAX_ENABLE_X64=1`.**
  `init_multilayer_land_state` now accepts an optional floating-point `dtype`
  argument, promotes non-floating initial values (e.g. integer Kelvin `T_init`)
  to float, and allocates all auxiliary fields (`psi_soil`, `TgC`, `runoff_*`,
  `snow_*`, `surface_water`, `W_canopy`, `W_canopy_snow`) in the state dtype
  rather than bare `float64`; `coupler.init_surface_state` and
  `ModelDriver._setup_multilayer_land` pass the active storage dtype, and
  `_restore_land_ml_from_carry_aux` / held land-window checkpoint restores adopt
  the storage dtype. On the MPAS driver loop, `_land_step_body` now restores
  carried land state dtypes and downcasts `resp`/`_sfc` to storage dtype
  unconditionally (not only when `land_compute_precision="fp64"`), `_land_beta_fn`
  returns storage dtype, and pre-loop `q_sfc_land` seeding matches the
  lowest-level air humidity dtype. This stops `fp32` + `JAX_ENABLE_X64=1` runs
  (including `microphysics_compute_precision="fp64"` with default
  `land_compute_precision="policy"`) from silently promoting surface forcing and
  the sampled atmospheric fields to `float64` with repeated `_step_jit` /
  `_land_step` tracing cache misses, and removes the step-1 `_step_jit` retrace
  on `fp32` runs with `land_compute_precision="fp64"` and `land_beta_soil=True`.

- **Cube ocean: uniform salinity drifted beside coasts that cross a cube
  seam.** The land fill (`fill_land_cells`) and the wet masks of the C-grid
  faces read the interpolated halo. Along a seam it mixes the 0 psu of land into
  a sea cell and turns a {0,1} mask fractional, so closed faces let that water
  through: 35 psu moved by up to 8.5e-6 psu in ten steps. Both now read the true
  neighbour cell. Results of cube ocean runs with land change at such coasts.

- **Installs no longer pick Python 3.15.** `requires-python` is now
  `>=3.11,<3.15`: `jaxlib` 0.10.0 has no wheels for Python 3.15, so `uv sync`
  chose 3.15 when it was installed and then failed. The cap can be lifted
  once jaxlib publishes 3.15 wheels. `uv.lock` regenerated (this also brings
  it back in line with `pyproject.toml` and updates its format, so a recent
  uv is needed).

- **`make_implicit_newton_solver` aligns working dtype to the problem and returns `x0.dtype`.**
  The shared implicit Levenberg–Marquardt solver in `legoesm.core.nonlinear`
  previously froze `x_scale`/`f_scale` in the active import/factory dtype and
  entered `jax.lax.while_loop` with raw `x0`, raising a `float32` vs `float64`
  carry `TypeError` under `JAX_ENABLE_X64=1` whenever a `float32` seed met
  `float64` scale constants or a `float64` residual (such as the two-leaf
  canopy closure in `test_two_leaf_land_stress_reaches_clubb_winds`). The
  forward loop and IFT adjoint now align `x_scale`, `f_scale`, and the
  `while_loop` carry to `jnp.result_type(x0.dtype, residual.dtype)`, cast
  floating outputs back to `x0.dtype`, and certify convergence on the returned
  state whenever a downcast occurs — keeping pure `float32` solves in `float32`
  even with `x64` enabled while leaving same-dtype solves unchanged.

- **Ice-shelf prescribed melt is off in empty bands, as in NEMO.** Where the
  melt band's bottom (`sodepmax_isf`, clipped to the sea floor) is not below
  its snapped top, NEMO applies no melt; legoESM used to widen such bands to
  1 m and deposit the melt. On the eORCA1 Depoorter forcing this removes
  2.6 % of the annual ice-shelf melt (8 columns), so runs are not bit-comparable
  with earlier ones. On regridded grids the monthly melt total is still
  rescaled to the full source total before these columns are dropped.

- **Coupled surface solar geometry with a daily cycle.** Surface `cos_zenith`
  is now the insolation-weighted mean of the host solar cosine over the
  coupling segment, in both surface-ownership routes. A segment that straddles
  sunrise or sunset therefore hands the surface a daytime cosine together with
  its positive shortwave; fully dark segments give zero. The daily-mean branch
  when `diurnal_cycle=False` and the segment-mean radiation fluxes are
  unchanged.

## [1.0.1] - 2026-10-16

All nine packages (root + eight members) move lockstep to `1.0.1` (#2015);
the `v1.0.0` tag stays on the 2026-10-01 docs merge. The other PRs merged
between the two tags (`git log v1.0.0..v1.0.1`) have no individual entries
here.

### Changed

- **License: MIT.** legoESM is now released under the MIT License, replacing
  PolyForm Noncommercial 1.0.0; the separate commercial license is withdrawn.
  The root package metadata now matches the component packages, which already
  declared MIT. Bundled third-party code keeps its own license.

## [1.0.0] - 2026-10-01

First stable release, **legoESM 1.0**. The whole federation (root + eight
members) moves lockstep to `1.0.0`. Entries below cover changes merged since
2026-07-18; PR numbers refer to
[climate-federation/legoESM](https://github.com/climate-federation/legoESM/pulls).
The earlier, previously-unreleased work follows, grouped by component.

### Highlights since 2026-07-18

#### Atmosphere

- **Production AMIP is the CAM6 physics suite on MPAS** (#1787):
  `config/amip/amip_production.yaml` selects MPAS level 6 (~1.1°), the CAM6
  32-level hybrid table, Zhang–McFarlane convection, prognostic CLUBB with
  CAM6 CLUBB cloud fraction, MG2-style Morrison microphysics, RRTMGP (selected as `rrtmg`) with McICA,
  McFarlane orographic drag and CESM Large–Yeager fluxes. The previous deck is
  kept runnable as `config/amip/amip_sundqvist_l36.yaml`. Production AMIP moved
  to MPAS level 6 (#1658); no in-cloud inhomogeneity thinning (#1795); in-cloud
  KK2000 warm rain (#1843, #1846; CAM6 MG2's own coefficients are the
  `kk2000_cam6` option, not selected by the deck); ZM and CLUBB tunables are run-config
  fields (#1840).
- **Cloud radiation**: maximum-random-overlap subcolumns and McICA
  (`--cloud-vertical-overlap-optics {none,max_random,mcica}`, #1411, #1803);
  partial-cloud plane-parallel albedo bias corrected (#1398); emissivity-space
  LW inversion for partial-coverage optics (#1555); radiative ice paired with
  the configured effective radius (#1524); per-band aerosol SSA/asymmetry in
  RRTMGP (#1276); RRTMGP top-layer flux overwrite removed (#1758).
- **Microphysics**: `--morrison-flavor {mg,sam}` (#1363); homogeneous cirrus
  ice nucleation (#1336); ice-number melt/sublimation sinks (#1374); N_r
  consistency ceiling (#1476); uniform supersaturation guard across schemes
  (#1506).
- **Turbulence**: prognostic CLUBB surface second-moment BC ported (#1601);
  LES-tuned turbulence coefficients — default in the SCM, opt-in for AMIP via
  `--params` (#1448, #1670, #1694); trainable Businger–Dyer MOST coefficients
  (#1282, #1285).
- **Gravity-wave drag**: Hines launch level (`hines_launch_p`, #1394; production
  uses McFarlane);
  E3SM frontogenesis source with the E3SM namelist threshold (#1229, #1234);
  real subgrid-orography file wired with a scale check (#1550, #1717, #1741).
- **Hines gravity-wave drag no longer launches at the surface.** The launch
  level now defaults to 700 hPa and must lie in 300–900 hPa; the surface-launch
  path is removed (a surface-launched wave broke in the boundary layer and
  deposited 55% of its momentum below 1 km). Affects every configuration that
  selects Hines without setting `hines_launch_p`; production (McFarlane) is
  unchanged. A launch level that would fall in a column's lowest model layer
  gives that column no source. Configs carrying the old `hines_launch_p: 0.0`
  (or a Hines override with `launch_p=None`) are now rejected by validation
  (#1856).
- **Dycores**: energy-conserving Simmons–Burridge vertical transport and
  frictional heating in the spectral PE core, removing a 0.48 K/day leak
  (#1569); opt-in monotone van Leer vertical advection on MPAS (#1505);
  column-conserving positivity borrow for MPAS tracers and number
  concentrations (#1349, #1371, #1373); conservative tracer vertical transport
  on the hybrid lane (#1801); cube winds can be carried in D staggering
  (#1739, #1462); hybrid-coordinate negative-layer-mass detection and terrain
  inversion guard (#1402, #1784); opt-in complex64 (fp32-runtime) spectral SW and PE modes (#1664,
  #1667); spectral SW hyperdiffusion scales with truncation (#1813); real
  orography and land mask on the MPAS mesh (#1393).
- **FV3 duo-grid JAX lane** scored against the pinned Fortran: hydrostatic,
  non-hydrostatic, moist and Kessler arms (#1563, #1610, #1630, #1781, #1788).
- **One temperature-dependent latent-heat family** in core, used by the
  surface interface, sea ice and the canopy (#1829, #1836, #1849, #1850).

#### Land

- **Interactive land on the MPAS AMIP lane**: the lane previously ran without a
  land model; multilayer Richards land is now restored and coupled (#1618),
  runs under MPI (#1546), and uses the calibrated LMIP land and spun-up soil
  (#1651). Packed land columns plus a land cadence give 1.87× whole-model
  speed (#1673).
- **CLM-ML multilayer canopy**: differentiable and MPI-distributable (#1265),
  backend vendored in-repo (#1269), O(1)-compile scan over columns with
  per-column PFT (#1281, #1299, #1303, #1304).
- **Canopy physics**: savanna two-source canopy (#1305), unified interception
  and wet/dry-leaf energy balance (#1268, #1272), separate soil/plant wilting
  points (#1274), transpiration routed to the root zone (#1235), canopy solver
  no longer reports failed columns as converged (#1632), one flux law at the
  land–air interface (#1475).
- **LMIP biophysics driver** with calibrated 2° global setup (#1474, #1624);
  opt-in prognostic carbon (#1703); soil-water reporting fix (#1841).

#### Ocean

- **NEMO-faithful TKE vertical mixing (zdftke)** on tripole and MPAS, with
  prognostic TKE, mixing-length options and NEMO surface/floor conventions
  (#1225, #1315, #1326, #1365, #1367, #1404, #1611, #1689, #1691, #1704, #1738).
- **Eddy parameterizations**: Treguier GM coefficient (#1347, #1375), Ferrari
  (2010) GM streamfunction (#1487), GM bolus strength fix (#1343).
- **Freshwater and ice**: `real_freshwater` closure without virtual salt flux
  (#1484), joint volume+salt normalization (#1401), frazil-ice closure and
  in-situ temperature EOS inverse (#1747).
- **Solver and IC fixes**: periodic-seam barotropic mass leak (#1382),
  barotropic averaging window centred on t+dt (#1609), default free-surface
  solver step (#1639), implicit momentum solve at closed faces (#1642),
  no-data IC columns no longer enter as 0 °C / 0 PSU (#1494, #1732),
  biharmonic mixing capped at the run's timestep (#1823).
- **Fidelity programme**: DINO twin on NEMO's own grid (#1638, #1728,
  #1842), GYRE bit-for-bit with NEMO 5.0.2 through kt2 (#1802), FESOM2
  forcing parity and a FESOM2-JAX arm (#1486, #1549, #1725).
- **Scale-out**: multi-device SPMD lane for the MPAS ocean
  (`--enable-mpas-spmd`, #1726); opt-in global polynomial preconditioner for
  the barotropic PCG (#1847); resumable restart for `run_omip_core2` (#1444).

#### Sea ice / coupler

- Multi-category ITD thermodynamics in the coupled tile (#1273); prognostic
  sea-ice skin temperature on MPAS (#1325).
- Conservative cube↔lat-lon remap: cube and spectral atmospheres drive a 3-D
  ocean (#1271, #1275); coupled surface-flux export on the SPMD atmosphere lane
  (#1485); coupled-CMIP precipitation units and water-budget fixes (#1250,
  #1287).

#### CMIP6 output, forcing and diagnostics

- CMIP6 metadata driven from the official tables (#1501); interval means with
  truthful `cell_methods` (#1357, #1713); multi-rank MPAS CMOR feed (#1572)
  and refusal to write empty files (#1545); cloud, clear-sky, `clt` and
  `evspsbl` on the MPAS lane (#1437, #1525, #1851); lat-lon output sampled at
  labelled cell centres (#1838).
- CMIP6 forcing adapters: input4MIPs AMIP downloader, GHG, solar (14 RRTMG-SW
  bands) and MACv2-SP aerosol (#1277, #1292, #1293, #1301); regrid polar-gap
  fix (#1338, #1341).
- Energy and moisture budgets use the coordinate's real layer mass (#1424,
  #1731); per-column budget ledger on MPAS (#1439).

#### Parallel and performance

- MPAS: ragged all-to-all halo fill (#1534, #1536), Hilbert-ordered edges and
  vertices (−11% step, #1791), interior/rim halo overlap (default off, #1659),
  split PV-flux fusion on multi-GPU (#1831), rank-local diffusion coefficient
  fix restoring multi-GPU parity (#1794), per-rank GPU binding before MPI init
  (#1529, #1541, #1551).
- AMIP GPU day: q_v smoother compiled once (2.9×, #1824), RRTMGP minor-absorber
  loop (−19%, #1826), plev19 weights once per feed (#1828), land-forcing
  marshal compiled once (#1832); command buffers no longer capture collectives
  (#1575); CPU rank layout and solver work (#1804).
- Precision modes `fp32` / `fp64` / `mixed` with a dtype gate (#1665, #1774).

#### ML, training and DA

- Unified WeatherBench + AIMIP training driver with curriculum, EMA and loss
  presets (#1244, #1262, #1339); ERA5 surface fluxes as a lower boundary
  condition (#1753); WB host-RAM and OOM fixes (#1306, #1392).
- 4D-Var single-observation experiments (#1348) and minimizer fixes (#1809).

#### Infrastructure

- **License: PolyForm Noncommercial 1.0.0**, with commercial use under a
  separate license (`COMMERCIAL-LICENSE.md`), effective
  2026-07-18 (#1195, #1196).
- Run manifest records applied `--params` values and the imported package's
  repository (#1510, #1594); strict launch-config loading (#1452); tier-0
  parameters refused on the calibration route (#1523); CI gate apparatus
  restored (#1410).
- RCEMIP-1 plane-CRM case, tracked and reproducible (#1500, #1507).

### Atmosphere (earlier, previously unreleased)

- **LES-informed compare-to-reanalysis correction**
  (`legoesm.training.{compare_reanalysis,correction_loop,...}`,
  `scripts/run/run_correction_campaign.py`,
  `docs/compare_reanalysis_runbook.md`): an offline, differentiable loop that
  runs AMIP/CMIP → time-means → compares to ERA5 → ranks the worst columns →
  spins off a plane LES (all four grids) → diagnoses a `clubb_lite` closure
  coefficient (C_K / Pr_t / C_eps, single or simultaneous) → re-runs keeping
  only bias-improving rounds (monotonic gate). The corrected per-column field
  deploys back into a fresh production run (runtime `turbulence_override`,
  grid-fingerprint-verified) or, via the environment kernel, onto any grid by
  environmental similarity. Distributed (MPAS) via a partition-invariant global
  top-k reducer; a perfect-model OSSE gives a controlled go/no-go. Turnkey
  operator path: setup/deploy preflights, a self-requeuing SLURM launcher, and
  a verified, drift-guarded runbook. See `docs/COMPARE_REANALYSIS.md`.
- **Single-column model (SCM)** (`legoesm.atmosphere.scm`,
  `scripts/matrix/run_scm_test_matrix.py`): dycore-free driver that reuses the full
  physics factory. Includes a swap-matrix sweep crossing every
  parameterization with every time integrator
  (`forward_euler`, `rk2`, `rk4`). Integrator/physics compatibility
  is validated at `SingleColumnModel.create` time; stateful
  throttled convection schemes are gated to `forward_euler`. Issue
  [#277](https://github.com/climate-federation/legoESM/issues/277).
- **RK3 tracer step** for transport convergence: 1st → 3rd order in
  time.
- **Williamson CLI** emits both PlateCarree u/v and native D-grid
  winds for plotting. Issue
  [#274](https://github.com/climate-federation/legoESM/issues/274).
- **Term-by-term analytic atmosphere SW tests + plotter**;
  CFL-aware numerical-convergence tests + plotters.
- **Williamson C2 cube-edge artifacts at C48** fixed. Issue
  [#269](https://github.com/climate-federation/legoESM/issues/269).
- **Stratosphere mass-flux gate** added to convection schemes to
  prevent TOA T spikes (>400 K) in lat-lon FV RCE.

### Ocean

- **Tripolar grid (eORCA1)** with NEMO mesh_mask loader, tensor
  pole-fold halo exchange, and full wiring through
  `scripts/run/run_omip.py`. Also a `jra55_3way` run set (MPAS ico5 /
  ico6 / tripole eORCA1).
- **Ice-shelf cavity coupling**: Holland & Jenkins (1999) three-
  equation basal melt. Lat-lon C-grid and MPAS apply paths; ambient
  read at ice-base depth.
- **Jayne & St-Laurent (2001) abyssal tidal mixing**, with tracer-
  mixing integration.
- **Dai–Trenberth global river runoff loader** + point→grid
  projection.
- **OMIP-2 SSS restoring** + WOA SSS climatology loader; wired
  through the `FreshwaterForcing` channel. Issue
  [#266](https://github.com/climate-federation/legoESM/issues/266).
- **AMOC@26.5°N diagnostic** for centennial spin-up; **multi-decade
  ocean spin-up library** (`ocean.spinup`) with RPE / volume / heat
  / salt drift tracking, declarative `ConvergenceCriteria`, Bryan–
  Lewis (1984) accelerated protocol, and auto-restart discovery.
- **Mass-conservation projection** in implicit barotropic solvers
  (lat-lon and MPAS).
- **Veros peer-comparison harness** (`ocean/fidelity/`): DINO and
  Eady adapters, regridder, and reports under `docs/ocean/fidelity/`.
- **Cross-grid metric consistency**: ocean matrix 57/57 PASS
  across lat-lon, tripolar, cubed-sphere, MPAS Voronoi.
- **Ocean dissipation suite**: biharmonic Smagorinsky (#189),
  biharmonic tracer diffusion (#206), Visbeck adaptive GM (#192),
  Leith viscosity closure (#191), energy backscatter (#193),
  Hollingsworth correction (#263).
- **Higher-order tracer advection**: PPM-FCT with true sign-split
  Zalesak limiter (#212), DST-3 vertical advection (#210), MPAS LSQ
  edge-to-cell reconstruction.
- **Bug fixes**: Mercator volume leak (#271, #176), MPAS
  conservation fixers made MPI-aware (#177), linear bottom-drag
  units (#202), wind-stress sign (`negate bulk-flux tau for ocean
  convention`), stale face masks on `land_mask` replace (#184),
  longitude convention standardised (#181).

### Sea ice

- **mEVP rheology** (Bouillon 2013 / Kimmritz 2015) alongside EVP
  (Hunke & Dukowicz 1997) with lat-lon dispatch and tensor pole-
  fold halo documentation.
- **MPAS Voronoi sea-ice support**: transport + rheology + dynamics
  + no-flux boundary on icosahedral mesh.
- **Tier 1+2 extensions**: Lipscomb 2001 linear ITD remap, snow on
  ice, brine pockets, ridging, delta-Eddington shortwave, melt
  ponds.

### Land

- **CLM-ML-JAX multilayer canopy scheme** (`legoesm.land.canopy.CLMMLCanopyConfig`,
  `legoesm.land.canopy.clm_ml_interface`): port of the NCAR Community Land Model
  with Multi-Layer Canopy (CLM-ML v2; Bonan et al. 2021) as a pluggable legoESM
  surface scheme. Activated via
  `MultiLayerLandConfig(surface_scheme=CLMMLCanopyConfig())`;
  requires `pip install legoesm[canopy]`. Key capabilities:
  - Multi-layer within-canopy radiative transfer, turbulence, leaf energy balance,
    stomatal conductance (Ball-Berry / Medlyn), and plant hydraulics.
  - 87-variable CHATS7 site validation (May 2007 walnut orchard) against Fortran
    CLM-ML v2 reference outputs; see `scripts/validate/validate_clm_ml_canopy.py`.
  - `CanopyState` carries `mlcanopy_type` (JAX NamedTuple) and 10-day running-mean
    air temperature (`t_a10_arr`) between timesteps; cold-start allocated on first
    call.
  - Superseded in 1.0: the scheme is now differentiable and MPI-distributable,
    with the backend vendored in-repo (see Highlights → Land).
- **Offline single-point multilayer land driver** (`scripts/run/run_lmip.py`) for
  10-year soil spin-up before ERA5 coupling.

### Coupler

- **Ice-shelf cavity** wired through tile coupler with
  lat-lon and MPAS apply helpers.
- **Tidal mixing diagnostic** + Dai–Trenberth runoff + ice-shelf
  basal-melt driver-side glue.

### CMIP6 / Diagnostics

- **CMOR/CMIP6**: Amon, Lmon, Omon, **Oyr, Ofx, SImon, SIyr**
  tables now wired; overturning streamfunction, OSNAP transports,
  dianeutral mixing, variance, and global ocean / sea-ice scalars.

### Infrastructure / performance

- **Persistent JAX JIT cache** enabled by default. Issue
  [#273](https://github.com/climate-federation/legoESM/issues/273). Override
  with `LEGOESM_JIT_CACHE_DIR=/path/to/cache`, disable with
  `LEGOESM_JIT_CACHE_DIR=""`.
- **SPMD halo backend** activated in the AMIP production profile
  for multi-device runs. Issue
  [#275](https://github.com/climate-federation/legoESM/issues/275).
- **MPI compatibility guardrails** in `legoesm.parallel.reductions`:
  hard-error for `mpi4jax<0.8`; warn for JAX / mpi4jax outside the
  tested range. Promote to hard error via
  `LEGOESM_MPI_STRICT_COMPAT=1`.
- **Background-thread snapshot plotting** so matplotlib does not
  block the GPU; matplotlib serialisation lock added.
- **JRA55 RYF preload** as `float32` to fit on a 32 GB V100S.

### Bug fixes (other)

- `clip(b, tiny) + divide` patterns in `atmosphere/physics/` no
  longer produce NaN/inf reverse-mode gradients (#249).
- ERA5 initial-conditions for AMIP wired into `ModelDriver` (#238).
- `legoesm test williamson --case 2` (#235).
- AMIP external-forcing ingestion: unit parsing, CMIP6 volcanic,
  case-insensitive TSI, interannual ozone, descending-lat (#207).
- `external.py _interp_zonal_to_grid` 3-D aerosol crash (#178).
- `solar spectral_file` mode with RRTMG (#180).
- `ModuleNotFoundError: No module named 'tests'` after
  `f6f1d65` (#188).
- `ensure_geometry` dropping lat/lon bounds for regional lat-lon
  grids.

### Documentation

- New: [docs/user-guide/getting_started.md](docs/user-guide/getting_started.md) —
  beginner onboarding.
- New: [docs/user-guide/scm.md](docs/user-guide/scm.md) — single-column model.
- New: this CHANGELOG.
- 1.0: README, `docs/index.md` and the user guides refreshed for the CAM6
  production AMIP configuration, current CLI defaults and install route.
- Updated: [README.md](README.md),
  [docs/validation/cmip_readiness.md](docs/validation/cmip_readiness.md),
  [docs/dev-notes/ocean_experiments_reference.md](docs/dev-notes/ocean_experiments_reference.md),
  [docs/performance/REAL_HARDWARE_SCALING.md](docs/performance/REAL_HARDWARE_SCALING.md).

---

## Earlier history

For prior milestones (FV3 core port, MPI scaling activation,
spectral PE tracer pipeline, etc.) see the project memory under
`memory/MEMORY.md` and the commit history.
