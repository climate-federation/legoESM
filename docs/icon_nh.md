# ICON-NH dycore (pure JAX)

Port of the ICON nonhydrostatic dynamical core (Zängl et al. 2015, QJRMS 141;
operators Wan et al. 2013, GMD 6) from the icon4py reference implementation
(C2SM, BSD-3, read-only; no gt4py / icon4py dependency).

| piece | module |
|---|---|
| ICON grid (dual of the icosahedral SCVT mesh), geometry, all stencil coefficients | `packages/core/legoesm/grids/icon_grid.py` |
| gather operators; generic `EdgeOperators` contract adapter `ICONEdgeOperators` | `packages/core/legoesm/core/operators_icon.py`, `grids/operator_adapters.py` |
| SLEVE vertical grid + static metrics | `.../dynamics/gcm/icon_nh_metrics.py` |
| solve_nonhydro (predictor/corrector), diffusion, `ICONNonhydrostaticModel` | `.../dynamics/gcm/icon_nh.py` |
| initial conditions (ICON JW, DCMIP 3-1, rest / zonal-flow states, ICON hydrostatic adjustment) | `.../dynamics/gcm/icon_nh_ic.py` |
| gate probe | `scripts/matrix/icon_nh_conservation_probe.py` |
| matrix lane | `scripts/matrix/run_atmosphere_test_matrix.py --grid icon` |

Driver: `dycore.model_type = "nonhydrostatic"`, `dycore.discretization = "icon"`,
`grid.grid_type = "mpas"` → solver `icon_nh` (factory branch; existing defaults
unchanged).  The factory refuses `fix_mass`/`conservation_fixer` (the core has
no fixer; mass is conserved to round-off).

## Design vote (codex + author, 2026-12-01)

| item | decision | codex | author |
|---|---|---|---|
| D1 layout: grid+coeffs in core/grids, operators in core, dycore in atmosphere | A | A | A |
| D2 mesh: reuse create_voronoi_mesh, ICON triangles = its Delaunay dual, disclose | A | A | A |
| D3 option set = icon4py's validated set only, others refused | A | A | A |
| D4 constants from legoesm.constants (+ ICON reference-atmosphere constants added) | A | A | A |
| D5 traced switches: smooth default + width field + 3 tests (RULE 5) | B | B | A (tie → repo rule) |
| D6 mass: exact flux form, zero lid/surface vertical mass flux, no fixer | A | A | A |
| D7 energy: exact total-energy diagnostic, measured + attributed, not forced | A | A | A |
| D8 itime_scheme 4 time levels carried explicitly; ndyn_substeps 5; diffusion once/step | A | A | A |
| D9 tracers out of scope; substep-averaged prep-adv fluxes returned | A | A | A |
| D10 single device only | A | A | A |
| D11 matrix: new `--grid icon` option, not part of `--grid all` | A | A | A |
| D12 gate: local probe mirroring the contract + registry/budget snippet below | A | A | A |

RULE 5 widths (vote 2, codex ACCEPT all, author proposed): Miura upwind side
1e-3 m/s; vertical-CFL clip / extra-diffusion ramps 0.01 (CFL units);
Smagorinsky limiter 1e-5; cold-pool gates 0.1 K and max 1e-5; sqrt in the
deformation = exact sqrt with a finite gradient at 0 (`sqrt_c1(x, 0)`).
GLM was not available in this session (dual review = codex only).

## Stencil map (icon4py → port)

| icon4py | port |
|---|---|
| `velocity_advection_terms._compute_advection_in_vertical_momentum` (+ CFL clip, extra diffusion) | `icon_nh.w_advection` |
| `velocity_advection_terms._compute_advection_in_horizontal_momentum` | `icon_nh.vn_advection` |
| `_compute_diagnostics_from_normal_wind`, `compute_horizontal_velocity_quantities` | `icon_nh.diagnostics_from_vn` |
| `_interpolate_contravariant_correction_from_edges_..._half_levels` | `icon_nh.w_concorr_cells` |
| `_compute_perturbed_quantities_and_interpolation` | `icon_nh.predictor_perturbations` |
| `_compute_hydrostatic_correction_term` | `icon_nh.hydrostatic_correction` |
| `_compute_horizontal_advection_of_rho_and_theta` (Miura) | `icon_nh.miura_rho_theta_e` |
| `_compute_horizontal_pressure_gradient` (igradp 3) | `icon_nh.pressure_gradient` |
| `_vertically_implicit_solver_at_{predictor,corrector}_step`, `tridiagonal.py` | `icon_nh.implicit_solve`, `_thomas` |
| `_compute_interpolation_and_nonhydro_buoy` | `icon_nh.corrector_interpolation` |
| `_apply_divergence_damping_and_update_vn` (combined 24, 3-D) | `solve_nonhydro_substep` |
| `diffusion.py` + stencils (hdiff_order 5) | `icon_nh.apply_diffusion` |
| `driver._update_time_levels_for_velocity_tendencies` | `icon_nh_step` carry |
| `interpolation_fields.py`, `rbf_interpolation.py`, geometry | `icon_grid.build_icon_grid` |
| `metric_fields.py`, `compute_weight_factors.py`, `reference_atmosphere.py`, `compute_zdiff_gradp.py`, `compute_diffusion_metrics.py`, `grid/vertical.py` | `icon_nh_metrics` |
| `initial_condition/analytical/{utils,jablonowski_williamson}.py` | `icon_nh_ic` |

Stencil-level checks: explicit ICON coefficient arrays (`geofac_grdiv`,
`geofac_n2s`, `geofac_grg`) equal the operator compositions they encode to
1e-13; Miura at width 0 equals a literal transcription of the icon4py stencil
to 1e-14 (`tests/atmosphere/nonhydrostatic/unit/`).  No executable icon4py
oracle was run (see the report's oracle proposal).

## KNOWN DIFFERENCES

* Mesh: SCVT (Lloyd) icosahedral bisection dual, not a spring-optimised ICON
  grid file; coefficients are therefore not bit-comparable with ICON runs.
* Constants: R_d = 287.05 (ICON 287.04), g = 9.80616 (ICON 9.80665).
* `c_intp` rows sum to 1 − O(h²) (planar kite areas over spherical dual area),
  as in ICON.
* RULE 5 smooth defaults: Miura upwind side (gap at exact ties vn = 0 recorded
  in the test: 0.014 kg m⁻³ / 1.23 K on the fixture; the flux rho_e·vn is
  unaffected), CFL clip / extra diffusion, Smagorinsky limiter, cold-pool gates.
  Width 0 is the reference switch.  The clips (`smooth_min_c1/max_c1`) are exact
  outside a band of half-width W/2 and deviate by at most W/8 inside it (CFL
  1.25e-3, Smagorinsky 1.25e-6); the steps are exact outside |x| < W/2.  The
  cold-pool blend is activity-weighted: an edge with no cold-pool cell keeps
  kh exactly.  Tests: hard limit == reference (Miura, limiter, cold pool,
  clip/step primitives), recorded smooth gaps, check_grads in the bands.
* Smagorinsky |deformation|: exact sqrt with a finite gradient at zero strain
  (`sqrt_c1(x, 0)`); the norm's cusp at zero strain is not smoothed (open).
* Terrain-slope metric `ddxt_z`: interpolated to vertices as departures from
  the flat `vct_a` (icon4py interpolates `z_ifc` itself), because `c_intp`
  rows sum to 1 − O(h²) here and would put ~6e-4·z spurious slopes on flat
  ground.  Identical when the rows sum to 1.
* `compute_vct_a`: the max-layer-thickness cap is skipped when no layer
  exceeds it (icon4py aborts on an empty max) and a moved lid is refused.
* JW (jabw) is run over its eq.-(9) surface mountain
  (`jablonowski_williamson_topography`), as ICON does.
* Not ported: moist physics coupling, IAU, limited area / nesting / nudging,
  vertical nesting, deep atmosphere, adaptive ndyn_substeps (CFL watch mode),
  the extra initial diffusion call of real-data runs, multi-device.
* Driver: the factory builds the model (the driver's terrain product as the
  SLEVE surface on the column lane, flat otherwise; ICON `sleve_nml` defaults,
  the run's level count) and refuses settings it would ignore (mass / energy
  fixers, `hyperdiff_scale`, `div_damp_scale`, `a_h_scale`).  The ModelDriver
  runs it on the nonhydrostatic COLUMN lane only (next section); without
  `dycore.column_lane` it raises `NotImplementedError` after building it.

## ModelDriver lane (`icon_nh_column.py`)

Select with `grid_type="mpas"`, `model_type="nonhydrostatic"`,
`discretization="icon"`, `dycore.column_lane=True`.  `ICONColumnModel`
presents the model to the shared column loop (`ModelDriver._run_column`)
through the `ColumnModel` contract, like the spectral / lat-lon / FV3-duo
column lanes:

* columns = the ICON triangles (`build_icon_column_mesh`); the driver builds
  the ICON grid at grid creation, so every setup-time regrid lands on them;
* terrain: the driver's terrain product on the triangles (`_phis_data / g`)
  is the SLEVE surface (`icon_topography` to the factory); the column mesh
  carries its edge neighbours (`cellsOnCell = c2e2c.T`), so `topo_smoothing`
  passes of the masked diffusion run on the triangles as on the Voronoi lane;
  a terrain file is binned with exact triangle ownership (the corner ring
  repeats a vertex; up to 12 corner neighbours per triangle);
* IC: `ic="default"` isothermal `T_init` rest state over the terrain,
  discretely balanced (`isothermal_rest`); `ic="era5"` the reanalysis on the
  model heights (`era5_to_height_columns`, then `state_from_columns`):
  regrid to the triangle centres, p_s moved barometrically to the terrain
  with the deepest level's T_v when moist, T when dry (B29), node heights hypsometric
  from the surface (T_v moist, T dry) over the levels above ground plus the
  surface (values there by the lanes' log-p rule), T q u v ln p linear in z
  onto `z_mc`, held constant above the store's top level (ln p isothermal;
  the 13-level production store tops at 50 hPa, ~20.6 km, under this lane's
  23.5 km lid), winds to the edges as ICON maps physics winds (each cell's
  east/north wind on the edge normal in its own frame, `c_lin_e` weighted:
  `edge_normal_tendency`), `w` from `init_w`, ICON's hydrostatic adjustment
  (T_v kept).
  Moist: ERA5's vapour is `q_v`, the other species zero.  Not ICON's own
  `ifs2icon` (model-level input, its own extrapolation); `ic="standard"`
  stays refused;
* `turbulence="none"` surface exchange is IMPLICIT on this lane: the shared
  bulk law (`make_surface_bulk_physics`) lands on ICON's 50 m bottom layer as
  heat at fixed volume, relaxing `T_low` to `T_sfc` with
  `tau ~ dz / ((c_pd/c_vd) C_H sqrt(u^2 + v^2 + 1))`, ~740 s at C_H 4.4e-3 and
  11 m/s.  The explicit kick overshot `T_sfc` at any `dt > tau` (measured,
  flat, 230 K air, 10 m/s, analytical SST: +179 K at 1800 s tripped the
  driver's 400 K bound; 1200/1600 overshot then settled).  The lane sets
  `ICONColumnModel.surface_heat_gain = c_pd/c_vd`; the driver then builds the
  exchange as one linearised backward-Euler step over the physics dt with the
  coefficient frozen (derivative in `T_sfc` / `q_low`, where the law is
  linear at fixed density), fluxes and rates scaled alike, so sensible heat
  never carries the layer across the skin and vapour never across
  `q_sat(T_sfc)`.  (Moist, the charged latent heat's enthalpy correction
  shifts the heat balance point off `T_sfc` by design.)  Every other lane
  takes the same implicit step with gain 1 (heat at fixed pressure), via
  `surface_layer.implicit_bulk_surface_fluxes`; measured, the explicit law
  crossed the skin there too above 15-19 m/s at an 1800 s physics step on
  L32/L40 (44 m/s at 600 s);
* `turbulence="icon_tmx"` (off by default, this lane only): ICON's 3D Smagorinsky
  turbulence (AES TMX) mixes the native state after the column physics
  (`icon_nh_tmx.tmx_step`). The column physics computes the surface fluxes with
  the shared surface layer and hands them over; it changes nothing itself. The
  default conserves air, water and energy (user decision 2026-12-22);
  `icon_tmx_exact` selects ICON's formulas and unsmoothed limiters. It is the
  one scheme exempt from reporting the water it moves (same decision).
  Start from `config/icon_port/icon_nh_tmx.yaml` with `run_amip.py`; votes and
  evidence in `.physics-validator/icon_oracle/aes_tmx/RULES.md`;
* view: `T = theta_v exner`, cell `u, v` from `(vn, vt)`, `p_s` = bottom
  half level of the exact layer masses;
* view winds: the edge vectors `vn n + vt t` averaged in 3-D (`e_bln_c_s`)
  and projected on the cell's east/north (solid-body test, level 2: max error
  0.106 m/s of 20 m/s; the frame-mixing average it replaced: 0.553 m/s);
* physics: ICON order, dynamics then one physics evaluation on the view; the
  physics sees ICON's own column through `ICONPressureCoord` (half levels from
  the exact layer masses `g rho dz` below a top anchored on the top level's
  Exner pressure, full levels the mass midpoints, scaled by `p_s/p_s_view`;
  the reference sigma views are refused); wind tendencies go onto the edges
  in ICON's `ddt_vn_phy` form (each cell's tendency on the normal in that
  cell's frame, `c_lin_e` weights; exact for a rigid rotation, 1.2e-14),
  heating `c_p dT/dt` is added as internal energy at fixed density
  (energy-exact) and `exner_pr` moves with exner (icon4py
  `update_exner_theta_v_and_perturbed_exner`; before 2026-12-02 the dry path
  left it, so the next predictor extrapolated the increment), tracer
  tendencies to the named tracers; the physics'
  `dp_s_dt` is not applied (zero on a dry deck); driver post-step T edits are
  written back keeping T exact;
* checkpoint: the full native `ICONNHState` (`iconcol_*`, schema
  `iconcol_ckpt_v1`) + a sha256 of the ordered ICON geometry and `z_ifc`; a
  checkpoint without the state or of another grid is refused; restart is bitwise
  (test `test_icon_nh_driver_lane.py::test_restart_is_bitwise`);
* moist: SUPPORTED SET (owner decision 2026-12-03) microphysics whose
  config reports half-level sedimentation fluxes (`conserving_sedimentation`;
  Kessler today), `convection="none"`, `turbulence="none"` or `"icon_tmx"`,
  `physics_update_steps=1`; everything else moist is refused at build time
  (`component_factory._icon_moist_refusals`), and water tendencies arriving
  without `sed_flux_half` raise at trace time; a moist
  physics result with heating only (no water tendencies, no fluxes) takes the
  no-flux path (heat at fixed volume with `c_v,moist`, vote V6).  The dycore
  carries the registry's tracers (specific, kg/kg; number concentrations are
  refused by name).  Moisture enters ICON's virtual temperature,
  `T_v = T (1 + (R_v/R_d - 1) q_v - q_cond)` (icon4py
  `compute_virtual_temperature_and_temperature`); the view's T divides it
  out.  Physics water (specific on total air, the driver convention of
  `conservation.apply_physics_water_mass`) moves the layer's total density,
  `rho' = rho (1 + D)`, `D = dt sum_water dq`, and each tracer keeps its mass,
  `q' = (q + dt dq)/(1 + D)` (exact on a height coordinate: fixed volume);
  precipitation therefore leaves the air and the dry mass `rho (1 - q_t) dz`
  is untouched; tendencies of species not carried are dropped (shared rule).
  Every water increment goes through the sedimentation-conserving coupling
  below (heat with ONE heat capacity c_vd, vote D2);
  driver post-step tracer edits follow the same mass rule
  (a water edit moves `rho`); a zero increment leaves the native state
  bitwise through the smooth ratio form (no equality guard, so gradients
  survive a zero edit; vote A/A/A); moist thermodynamics are selected by the run's
  physics, never by the tracer list.  Then icon4py's phy2dyn: exner from
  the equation of state at `rho'` and the new `T_v`, `theta_v = T_v/exner`,
  `exner_pr` moved with exner (`update_exner_theta_v_and_perturbed_exner`).
  DEPARTURE from icon4py's physics driver, which keeps `rho` fixed during
  physics: the water mass sink in the total density is the coordinator/user
  decision (2026-12-01); its exactness is tested (tracer masses, dry mass,
  total = water change, round-off).  Moist IC: the driver's humidity rule
  (`rh_init q_sat (p/p_s)^2`, capped) on the isothermal rest column, then
  ICON's hydrostatic adjustment of the moist `theta_v`.
* sedimentation fluxes (user decision 2026-12-01): microphysics may report
  the step-mean half-level falling-water mass fluxes per species
  (`MicrophysicsOutput.sed_flux_half` -> `HydrostaticTendencies.sed_flux_half`,
  (ncol, nlev+1, 6) in `WATER_MASS_SPECIES` order, +down, top 0, bottom =
  surface precipitation; appended optional fields, every other lane bitwise).
  Kessler reports rain (conserving sedimentation only: there the flux
  divergence IS the sedimentation mass change).  On the ICON lane the
  microphysics then uses ICON's own `rho`, `dz` (`ICONPressureCoord.
  column_rho_dz`, `rho dz = dp/g`), and the coupling moves, by an IMPLICIT
  donor solved top-down (bounded for any through-flow):
  * momentum on the prognostic EDGE-normal wind, per edge column (masses and
    fluxes by `c_lin_e`): edge-column momentum closes exactly, precipitation
    exports `F_sfc vn_b`; a non-falling water source arrives at rest;
  * internal + potential energy with ONE heat capacity c_vd for all water
    (simplified thermodynamics: the only form that closes with the physics'
    constant L_v / c_pd heating); falling water's potential energy is heat;
  * kinetic energy `K = K_h + K_w` of the realized state (ICON cell KE of
    the edge winds plus `(w_top^2 + w_bot^2)/4`, the energy diagnostic's;
    `w` is not changed by the physics, as in ICON): its change net of what
    the water carries is heat (the vertical-KE part was missing until
    2026-12-02; test with |w| up to 8 m/s varying in the vertical);
  * `E = m (c_vd T + L_v q_v + g z + K)` closes per column against the phase
    / external heating, the source / sink terms and the precipitation export
    `F_sfc (c_vd T_b + g z_sfc + K_b)`.
  Measured (res 2, 8 levels, Kessler on a rainy sheared column): edge-column
  momentum residual < 1e-14 of each column's |momentum|; energy residual per
  column < 1e-13 of its E + 1e-9 of its precipitation export; non-falling
  source < 1e-10 of the moved mass; through-flow of 0.8 of the most massive
  layer through thinner layers with +-10 m/s shear: edge winds within their
  old range, KE heat 0 .. 0.13 K (no cooling); rain in one hemisphere only
  (horizontal flux contrast): dry neighbours cool by at most 3.7e-5 K
  through the shared edges' realized KE (asserted < 1e-3 K).  The cell-reconstructed
  momentum is not a conserved quantity of this scheme (projection),
  reported: global area-weighted zonal change -4.5e12 of 3.4e19 kg m s-1.
  Votes (codex + author, before code): D1 donor momentum A/A, D2 c_vd
  energy + PE/KE as heat A/A (with codex's corrections: external wind work
  excluded, export at z_sfc, explicit ledger), D3 ICON rho/dz to the
  microphysics A/A, D4 one optional species-resolved field A/A, D5 no-flux
  path unchanged A/A.  Codex r16-r19 HIGHs fixed (explicit-donor overshoot ->
  implicit; realized-state energy; momentum on the prognostic edge winds;
  transported-T exports); r20: NO HIGH (KE-heat mismatch bounded as above).
  Schemes that do not report the fluxes (every one but Kessler today) are
  REFUSED on this lane (setup + trace time).  Follow-up: report fluxes from
  the other single-moment schemes and convection.  The MPAS / spectral /
  FV3 lanes do not read the field; Kessler's other outputs are bitwise the
  same with the report on (`test_kessler_conserving_sedimentation.py::
  test_sed_flux_report_leaves_the_outputs_bitwise`).  Measured (res 2, 8 levels,
  Kessler + gray radiation, 1 day): momentum of the moved mass at the cell
  winds, per step at most 3.3e-6 of the column-integrated |momentum|, net
  2.1e-6 over the day.
  Measured (res 2, 8 levels, Kessler + gray radiation, dt 1800 s, 2 days):
  dry mass rel change < 1e-13; restart 1 + 1 day bitwise (incl. tracers).
  (The dry path changed on 2026-12-02 only through `exner_pr`, above.)
* scope: single device on the driver column lane; MPI is refused by name.
* Hydrostatic lanes unchanged: MPAS, spectral-column and lat-lon decks (4
  steps, gray radiation, fp64) end bitwise identical to the pre-change HEAD.
* MPAS-NH is NOT wired into the driver (it needs its own adapter; not
  attempted in this time box).
* Design vote (codex + author, 2026-12-01): V1 dynamics-then-physics A/A;
  V2 heating as `c_p dT dt` internal energy at fixed density A/A; V3
  per-column ICON pressures for physics A/A; V4 dry lane now A/A; V5 defer
  MPAS-NH A/A.  Codex r9 HIGHs (pressure pair, wind frames, tracers) fixed;
  r10 NO HIGH.

## ERA5 IC review disposition (B29–B32, 2026-12-18)

The moist height-column converter now uses the deepest regridded T_v for
terrain-pressure reduction as well as T_v for hypsometric heights and the
upper extension (B29). Dry columns retain T. This is the production path,
without an optional legacy-pressure switch; no experiment config selects
this internal convention. B30 retains the synthetic driver humidity and
both geographic winds, now checked independently. B31 retains
T_v(mean T, mean q) in each hypsometric layer; this omits the within-layer
T/q covariance of mean endpoint T_v. B32 retains exact-zero edge skipping
for repeated triangle vertices and the 45-degree tilted rotation fixture.

The December 9 review's conservation findings remain **OPEN**:

* Horizontal regridding of p_s and geopotential still precedes the nonlinear
  terrain reduction. B29 does not change this order or make it conservative.
* `state_from_columns` retains ICON's discrete hydrostatic adjustment anchored
  on the lowest full-level Exner. It does not constrain the resulting
  sum(rho dz) to the source column inventory.
* Humidity is still sampled pointwise in height. It is not a conservative
  layer-mass remap. A uniform-q fixture cannot diagnose this independently.

`test_icon_nh_driver_lane::test_era5_ic_through_the_driver` emits an
`IC_BUDGET` audit comparing realized native total/dry/water column masses and
physics surface pressure against an independent isothermal finite-lid
reference, weighted by triangle area. The varying-q audit in
`test_era5_icon_height_columns` instead uses q proportional to p on the
supplied levels and the approved constant-q top extension, with exact
pressure-coordinate water integrals. These are measurements of remaining
initialization defects, not budget closure assertions or climate results.
Closing the shared horizontal/vertical remapping defects requires a separate
conservative mapping design; no tracer rescaling or mass fixer is introduced
by B29. This PR must not be described as conserving ERA5 IC inventories.

Author measurements (x64 CPU, synthetic, pending Claude + GLM review): the
320-column, eight-level driver fixture at 230 K and q=4e-5 has area-mean
state-minus-analytic residuals of -198.854750 kg/m² total air,
-198.846796 kg/m² dry air, -0.007954190 kg/m² water, and -1992.273514 Pa
physics surface pressure. The independently integrated target air inventory
is 9799.025821 kg/m² between the terrain and finite lid. The otherwise
identical dry-reduction control gives -198.846209 kg/m² total air and
-0.007953848 kg/m² water: B29 fixes hydrostatic consistency, not this deficit.
The 1280-column, twelve-level constant-T_v/varying-q unit fixture gives
-74.417691 kg/m² air and -0.394789520 kg/m² water. That latter measurement
combines point sampling, the retained hypsometric approximation and the
native discrete adjustment; it does not attribute the residual to one term.
Sources: the committed tests named above, their `IC_BUDGET` /
`VARYING_Q_IC_BUDGET` records, and `plot_icon_era5_ic_budget.py` for the
controlled same-fixture figure.

The December 11 standalone SPMD review is addressed by public JAX
`ICONShardedStep.real_weights["c"/"e"]` masks for all cell/edge reductions.
Padding retains real-row copies for halo arithmetic; it is excluded by these
masks. The gradient test uses actual padding, terrain and both tracers; a
separate sentinel test compares tuple and array halo fill. Bitwise parity is
with the global step replicated inside the same shard_map; comparison with
the public single-device compilation is reported separately in the gradient
diagnostic. On the synthetic two-tracer terrain fixture, sharded versus
replicated-global input gradients agree within 4.1e-12 relative, including
both tracers within 1.1e-15, at the unchanged 1e-10 test gate. The constant
passive tracer's gradient historically differed by 1.71465928e-4 between the
public single-device and replicated-global compilations. The 2026-12-24
follow-up (JAX 0.10.2) reproduces 1.377201475e-4 and identifies compiler-sensitive
roundoff near the relative slope limiter's non-differentiable origin. Both
compilations use a zero computational derivative at the exact origin at
positive width; roundoff-displaced arguments follow different local paths.
The smooth non-constant tracer agrees to 1.3e-15 and passes two central-FD
step sizes in each compilation. No production transport, smoothing width or
AD rule was changed. The same follow-up adds read-only startup source/model
inventories and measures a real cached ERA5 L40 start. Full provenance,
controls and unimplemented design choices are in
[issue_2982_report.md](atmosphere/issue_2982_report.md). The unsupported GPU transpose
cost claim has been removed. The benchmark only checks finiteness of padded
rows and performs no inventory/loss sum.

## icon4py oracle stencil diff (2026-12-01)

icon4py commit 2f7d1a852 (installed by the coordinator in a separate venv;
scratch scripts only, never imported by legoESM).  Same inputs (ICON level 3,
20 levels, 30 km top, 2 km mountain, JW + noise, smoothing widths 0, every
clip / extrapolation / cold-pool / steep-terrain branch active) through
icon4py's numpy factories, gt4py metric programs (pure-Python backend) and
stencil-test `reference()` functions:

* grid coefficients (c_lin_e, geofac_*, c_bln_avg, e_flx_avg, c_intp,
  e_bln_c_s, pos_on_tplane, lsq pseudo-inverse, coeff_gradekin): bitwise;
  rbf_vec_coeff_e 3.9e-14, rbf vertex 1.1e-12 (condition number ~2.6e3; we use
  atan2 arc lengths, icon4py arccos);
* metrics (ddqz, wgtfac, coeff_dwdz, rayleigh_w, ddxn, zdiff/vertidx_gradp,
  zd_* diffusion indices, exner_exfac): bitwise; ddxt 1.4e-3 = the documented
  departure above (icon4py 1.2e-6 on flat levels, ours exactly 0);
* operators: bitwise (laplacian_on_edge 1.7e-16);
* dynamics: diagnostics_from_vn, predictor_perturbations, Miura (independent
  back-trajectory check), pressure gradient + vn update, corrector
  interpolation, 4th-order divergence damping, diffusion (vn, w, theta_v,
  Smagorinsky): bitwise to 4.5e-16; implicit solve / hydrostatic correction /
  reference atmosphere / exner diffusion differ by 1e-8..1.2e-4 ONLY through
  the constants and match to <=1e-15 with legoESM's g, R_d in icon4py.
* Constants (vote codex A / author A): the dycore keeps legoESM's shared
  g = 9.80616, R_d = 287.05 (ICON: 9.80665, 287.04), consistent with the
  coupled physics.
* Not compared: corrector implicit solve (same function), tracer transport
  stencils, 2nd-order divergence damping, full JW IC.
* Bug found and fixed: the DCMIP 3-1 background temperature (see the matrix
  section): `T = G T_s / (G + (T_s - G) e^{N^2 z/g})` gave ~1000 K and
  N ~ 0.0185, hence the 63 m/s gravity-wave front; now
  `T = G + (T_s - G) e^{N^2 z/g}` (N = 0.01, front ~31 m/s, linear first-mode
  theory correlation 0.98 / 0.97 / 0.91 at 600 / 1200 / 2400 s, level 4).
  Matrix `icon_gravity_wave` re-baselined (L5, 1 h, heating off): PASS,
  centre theta' 0.964 -> -0.002 K, far field 0.091 K, max|w| 0.074 m/s, mass
  drift 4.4e-16, energy drift 5.19e-7.

## icon4py oracle: tracer transport (2026-12-01)

icon4py's own `GodunovSplittingAdvection` (Miura 2nd order + positive-definite
limiter, PPM `ppm4gpu` + semi-monotonic limiter), run on OUR grid and inputs
(gt4py gtfn CPU backend; scratch scripts only), vs `advect_tracer` with
smoothing widths 0.  Level 3, 20 levels, 2 km mountain, positive tracer with
exact zeros (limiter active), mixed-sign vertical mass flux with exact zeros
at one half level (zero-flux branch), both Marchuk orders:

| case | max vertical Courant | q_new (h first / v first) | horizontal flux | vertical flux |
|---|---|---|---|---|
| base | 0.28 | 2.3e-16 / 2.3e-16 | 1.2e-16 | 0 |
| cfl3 | 1.03 (integer + fractional flux) | 2.2e-17 / 2.4e-16 | 1.9e-16 | 3.4e-17 |
| cfl6 | 2.03 | 1.4e-16 / 2.3e-16 | 1.4e-16 | 9.7e-17 |
| top2: upward Courant 2.4 at half level 1 | 4.27 | 3.8e-16 / 2.7e-1 | 1.2e-16 | 4.6e-1, ONLY half level 1, 32 of 60 columns |
| cfl5: upward Courant 5.5 at half level 10 | 5.20 | 2.4e-16 / 1.1e-1 | 1.9e-16 | 1.3e-1, ONLY half level 10, 28 of 40 columns |

The zero-flux branch is value-identical (base/cfl3/cfl6 bitwise to
round-off with exact zeros present).  The two mismatches are exactly the two
documented deviations and nothing else: (1) the per-direction donor bound
(icon4py tests `k - js >= slev` for upward donors too and drops valid donors
below the second half level), (2) the full-column PPM sweep (icon4py's
`ppm4gpu` sweeps at most 4 cells and truncates beyond).

## Energy acceptance: enforced per-deck budget, target UNMET

The 1e-8 energy target the gate sets for new cores is NOT met: measured
max |dE/E| = 1.381e-6 over the probe deck (138x the target).  Until the gate
(PR #2750) is on main, `scripts/matrix/icon_nh_conservation_probe.py`
enforces the frozen deck budget itself (`PROBE_BUDGET`: mass 1e-12, energy
1.8e-6): the judged deck (default variant, 12 x 900 s) is `status: FAIL`
above it and the script exits non-zero; every result reports
`energy_target_met` (False today).  `tests/matrix/test_icon_nh_conservation_probe.py`
runs the FULL deck and asserts the budget, a truthful target verdict
(`energy_target_met == (drift <= 1e-8)`; measured 1.381e-6 on 2026-12-02)
and that the verdict can fail (budget below the measurement -> FAIL).  The budget is a recorded PENDING-IMPROVEMENT
exception, not a pass of the target.

## Gate entries (to apply when PR #2750 lands)

`tests/dycore_gate/registry.py`:

```python
    _G + "icon_nh.ICONNonhydrostaticModel":
        Entry(GATED, {"": ("nh_icon",)}, "icon", no_matrix=None),
    # supported-table row
    ("nonhydrostatic", "icon", "mpas"): (_G + "icon_nh.ICONNonhydrostaticModel", ""),
```

`tests/dycore_gate/budgets.json` (`kind: "target"`; deck = probe constants):

The frozen limits live in that file only.

## Tracer transport (`icon_nh_tracers.py`)

Port of icon4py `tracer_advection`: Miura 2nd-order horizontal (SVD
least-squares linear reconstruction, `lsq_wgt_exp = 2`) on the
substep-averaged dycore mass flux `mass_flx_me`, positive-definite flux
limiter; vertical PPM ("ppm4gpu") with the semi-monotonic limiter; Godunov
splitting alternating every step with the intermediate air mass from the same
fluxes, so a constant mixing ratio is kept and tracer mass closes to round-off.
Tracers ride in `ICONNHState.tracers` `(nCells, nlev, ntr)`.

Positivity (legoESM addition, vote 2026-12-02 codex B / author B): after
the semi-monotone limiter each cell's parabola is scaled about its mean,
`p~ = q + theta (p - q)`, `theta = min(1, q / (q - p_min))` (Zhang & Shu
2010; `p_min` the exact minimum of the parabola on the cell), so it is
non-negative on the cell: every swept fraction draws a non-negative amount,
nested in the swept length, and q stays >= 0 at any Courant number with
monotone departure points.  Conservative (cell mean kept) and the identity
wherever ICON's parabola is already >= 0 (outside the RULE 5 band).  It was
needed because the smoothed semi-monotone limiter alone undershoots (codex
counterexample q = [1, 0, 1e-4], downward transfer 0.1 out of the empty
layer: -2.34e-6; now 0; 4000 random columns with mixed-sign fluxes: min 0,
-1.6e-5 without).  `vertical_positivity="none"` is ICON.  RULE 5:
`smooth_min_c1` never exceeds the hard min, so positivity holds at every
width; recorded gap per fixture column (codex 2.1e-6, smooth 0, spike 0),
hard limit identity, check_grads (`test_icon_nh_tracers.py`).  ICON
Fortran's `vflx_limiter_pd` (adjacent-donor flux limiter, option A) was
rejected: at vertical Courant > 1 (common for the full tracer step near the
ground) it breaks the free stream.

Marchuk intermediate air mass (vote codex A / author A): icon4py's
`apply_density_increment` has no guard; positive endpoint masses do not make
the intermediate mass of the selected order positive.  A non-positive one,
or a cell whose horizontal AIR outflow over the step reaches the air mass
the horizontal sweep starts from (horizontal Courant >= 1: the one-cell
Miura scheme + limiter then loses the free stream; codex r1), FAILS the step (`equinox.error_if` + NaN poison, the repo's strict-path
pattern) -- codex counterexamples (transfer 2 and exactly 1, both orders)
tested.

Deviations: the PPM Courant split sweeps the whole column (icon4py: at most 4
cells, truncating the tracer flux while the air update keeps the full flux);
downward-donor bound per direction (icon4py's `k - js >= slev` drops valid
upward donors near the top); the zero-flux face takes the upward branch so the
derivative at rest is the donor's mixing ratio.  RULE 5: upwind side (width
`upwind_width`), `min(1, ratio)` of the limiter and the PPM slope / parabola
limiters (width `limiter_width`, relative); `max(0, outflow)` and the
flux-sign donor selection are kept exact (continuous).  Positivity: see
above (every width).  Reference property kept (codex 2026-12-13 vote: author
A / codex MEDIUM, not changed): the horizontal positive-definite limiter's
absolute `dbl_eps` in `r_m = min(1, q m / (outflow + dbl_eps))` (icon4py
`compute_positive_definite_horizontal_multiplicative_flux_factor`, ICON
`hflx_limiter_pd`) perturbs the free stream when the donor's tracer outflow is not large
against `dbl_eps` -- its effect grows with the fraction of the donor's air
mass leaving (horizontal Courant near 1: codex measured a doubled mixing
ratio at Courant 0.999 and outflow 1e-13 kg m-2); tracer mass still closes
to round-off.  `limiter_width` is bounded by 1 (ratio band; above 2 the
smooth min of a ratio >= 0 would go negative).

Strict-path guard (codex 2026-12-13): `guard_inadmissible` puts the
`error_if` + NaN poison on EVERY floating output of the step (state and
advection fluxes) and its derivative carries NaN times the tangents of every
input, so neither a dynamics-only consumer nor `jit(grad(.))` of any output
can see a rejected step as finite.  The PPM column scale `qscale` is
differentiated (no `stop_gradient`): the flux is homogeneous of degree 1 in q.
The positivity bound is `p_min = smooth_min(f_up, f_low) - g`, `g` the convex
vertex's dip below the lower face (0 when clipped or concave): continuous
through zero curvature (codex r5).  Known gap (codex r6 MEDIUM, recorded, not
changed): the hard face minimum inside `g` leaves a derivative kink where the
faces tie while the convex vertex is active; a C1 replacement must stay a
LOWER bound on the parabola's minimum (positivity) and none was found that is
also continuous at zero curvature.  The PPM Courant count and fraction are
carried apart (codex r6: packed into icon4py's single `z_cfl`, float32 rounded
the count up and doubled a constant tracer); bitwise icon4py's for
|Courant| < 1.  Recorded (codex r7 MEDIUM, vote author A /
RULE 5 precedent): the integer/fractional Courant split keeps ICON's hard
donor boundaries, so at an integer Courant number the flux is continuous but
its one-sided derivatives differ (the swept parabola's end value vs the next
donor's start value); a smoothed cumulative integral would no longer be
ICON's PPM at any width.  The vertical tracer flux is ANCHORED to the
air flux through the fractional donor, `q_int F + sum_j (q_j - q_int) m_j / dt`
over the fully swept donors (icon4py's `(sum_j q_j m_j + swept q_int) / dt`
in exact arithmetic): a uniform tracer moves exactly with the air flux and a
fully swept donor enters with its own content (codex r8/r9 float32
counterexamples: q = 1 -> -1, q = [0, 1, 0] -> -1/3, q = 1 -> 0).
REDUCED PRECISION OF THE WHOLE LANE (2027-01-02): `precision="fp32"` and
`"mixed"` run the solver, the diffusion and the physics in float32 on rounded
copies of the grid and metrics; continuity (the step's mean mass fluxes), the
tracer transport, the water that physics adds to the air and TMX run in float64
on the originals.  `mixed` stores `rho` and the tracers in float64 and keeps the
dry air to round-off; `fp32` stores them in float32.  Physics sees the tracers
rounded; where it takes all of a water species, and by that rounding a little
too much, the cell's other water pays, so nothing goes negative and the total
water changes by the sum of the tendencies.  In float32 the solver
updates `theta_v` by an increment: ICON's product form rounds the same way every
step and took `theta_v` off the equation of state by 1e-4 in 20 days (now 1e-5).
The driver turns JAX's x64 on for these runs; without x64 the core still runs dry,
all in float32.
FLOAT64 WORKING PRECISION (user decision 2026-12-13, ICON `wp` = double for
tracer transport even in mixed-precision builds): `advect_tracers` promotes
tracers, fluxes, air masses and dt to `TRANSPORT_DTYPE` (float64), runs the
whole Marchuk step (PPM / Miura fluxes, swept sums, flux divergences,
`q m` updates, strict predicate) there, and casts q back to the storage
dtype once; it refuses to run without JAX x64.  With float64 storage this is
bitwise the previous path.  In float32 the anchored formula still lost
drained layers (codex r10: q -> -8, -3, -1, constant 3/8 -> -0.5); all
r6-r10 counterexamples now keep q >= 0 and a constant tracer through the
real step with float32 tracer storage.  Known limit: a drained layer's q is
only as good as the air masses' continuity; a float32-rounded final air
mass (dycore storage) of a layer keeping ~1 ulp of air is an O(1) relative
error in q (r9 dt-round-trip case: q = 1 -> 1.5), which the transport does
not create and cannot remove.

KNOWN LIMIT SHARED WITH ICON / icon4py, and its refusal guard (user decision
2026-12-13).  The vertical tracer flux is icon4py's
(`PiecewiseParabolicMethod._compute_numerical_flux` with
`_compute_ppm4gpu_integer_flux`, ICON `mo_advection_vflux`
`upwind_vflux_ppm4gpu`): the tracer left in a layer is the difference of
fluxes of O(donor mass) magnitude, so a layer keeping a few ulps of its air
gets an O(1) relative error in q at ANY working precision (codex r11, fp64:
q = [0, f32(0.191), 0], masses [1, 1.0000965595245361, 5], upward fluxes
[0, 1, 0.016188746318221092, 0], dt = 1.016553282737732 leave 2^-52 of air
and give q = -0.125; ICON computes the same).  Not fixed here (ICON parity);
instead the strict path REFUSES the step (same error + NaN poison of state,
fluxes and gradients as a non-positive air mass) when the selected Marchuk
intermediate or the final air mass of any layer is below
`DRAINED_LAYER_RTOL = 1e-12` of its column's mean layer air mass.  A
refusal, not a fixer: admissible steps are bitwise unchanged (DCMIP 1-1
transport at widths 0 / 1e-3 and 3 coupled JW steps with tracers,
array_equal to the previous head).  The strict predicate also rejects
non-finite trajectory winds and mass fluxes (codex r11: a NaN horizontal
mass flux made the outflow test false).

Optional positive-definite vertical limiter (user decision 2026-12-13):
`ICONTracerConfig.positive_definite_limiter` applies ICON's
`vflx_limiter_pd` (`itype_vlimit = 3`) to the PPM flux through the shared
`legoesm.core.positive_definite.limit_column_fluxes`
(docs/positive_definite_limiter.md).  It uses ICON's EXACT `min(1, .)`,
with no smoothing band (user decision after codex r13: a smoothed min left
q = 3.4e7 in a drained layer that does not overdraw).  RULE 5 known
difference: its gradient has a kink where r = 1.  Default OFF, matching
ICON's namelist default `itype_vlimit = 1` (vote r13 author / codex /
Inkling A / A / A).

Tested scope with the limiter on:
- r6-r10 keep q >= 0 in float64 and through the full step with float32
  tracer storage, in both Marchuk orders.
- r11 and r12 keep q >= 0 in the float64 vertical step (they gave
  -0.125 / -3.75e-6 without it).
- r12 also keeps q >= 0 through the full step in float64, both orders.
- r11 (2^-52 of air) is refused by the drained-layer guard.

Effect on physical runs, limiter on: they change only where r < 1, near
zero-tracer cells.  DCMIP 1-1 max diff is 3.4e-21 (PPM width 0) and
6.8e-21 (1e-3) in tracer 0; JW coupled tracers differ by 5.0e-41, and the
dynamics are bitwise.  Default off: bitwise unchanged against 3109ccc4c8.  Known limit, shared with ICON: at |Courant| > 1 it
throttles a uniform tracer (r8: q = 1 -> 0.643).  The refusal guard stays
(vote r13 A / A / A) and also floors the start-of-step air mass, a divisor
of the PPM Courant fractions.

Detail votes (author / codex / Inkling 2 Mini; GLM was not reachable from
this session): refusal threshold 1e-12 of the column mean (A / A / B=1e-10:
A); fixed float64 transport dtype rather than the precision policy's
accumulate role (A / A / A); hard error without JAX x64 (A / A / A);
float32 regression test with float64-built air masses so continuity closes
(A / A / C=also assert the float32-air-mass error: A).  Recorded (codex r8 MEDIUM, author A): the
relative band scale `qscale = max|q|` over the column has a derivative kink
where two levels tie for the maximum (measured jump 5.2e-6 in a remote
level's derivative); a smooth homogeneous norm would change every smoothing
band and the recorded RULE 5 gaps.

## Energy conservation (legoESM addition, `ICONNHConfig.conserve_energy`)

Default True; False = reference ICON. Every cell keeps a budget of total energy
in flux form, so the fluxes cancel in the global sum:

- **Dynamics substep** (`close_energy`): `d(rho (c_v T + K + g z)) dz =
  -dt div(F H)`, `H = c_p theta_v exner + K + g z`, with ICON's own mass and
  theta_v fluxes. The part ICON's wind equations do not pay back (vector-invariant
  advection, flux averaging, divergence and Rayleigh damping) becomes heat, or
  is taken from it, in the cell where it arises. Wind, density and mass fluxes
  of the substep are ICON's.
- **Diffusion** (`diffused_heat`): the kinetic energy taken by the `vn` and `w`
  diffusion returns as heat, and the theta_v diffusion becomes an exchange of
  enthalpy that one cell loses and the other gains; ICON's increments carry no
  mass weight. On steep slopes each pair of cells shares the z-level exchange
  half and half.

Measured (JW wave, level 3, 20 levels, dt 900 s, fp64):

| | reference ICON | `conserve_energy` |
|---|---|---|
| total energy, 24 h, flat | -6.6e-6 | 2e-16 |
| total energy, 24 h, 2 km mountain | -9.6e-6 | < 1e-15 |
| temperature difference after 24 h, flat | | 0.03 K rms, 0.15 K at most |
| same, mountain | | 0.05 K rms, 1.2 K at most (steep slope, lowest level) |

The difference does not grow after 6 h.
This replaces `dissipative_heating` (2026-12-01, off by default), which returned
only the damped kinetic energy and left the larger dynamics part open.

## Angular momentum (legoESM addition, `ICONNHConfig.conserve_momentum`)

Default True; False = reference ICON, whose vector-invariant wind equation
does not conserve axial angular momentum (a truncation error of the scheme).
After the step, what was lost or made beyond the mountain torque returns as a
uniform rotation (`close_momentum`; FV3's `consv_am`), and the kinetic energy
it costs comes out of the heat of the same cell. The momentum is the
derivative of ICON's own cell kinetic energy along the wind of a unit
rotation, so no second wind reconstruction enters. The torque is the push of
the surface pressure on the edges of the terrain with the logarithmic mean
pressure: none on level ground, none in total for an isothermal atmosphere at
rest. The global sums are independent of the order of the cells
(`order_free_sum`), so the sharded step stays bitwise equal to the global one.

Mean zonal wind made or lost in two days (JW wave, level 3, 20 levels, dt
900 s, fp64):

| | reference ICON | `conserve_momentum` |
|---|---|---|
| flat | -2.4e-2 m/s | 8e-14 m/s |
| 2 km mountain, torque taken out | -2.8e-2 m/s | 5e-8 m/s |
| at rest over the mountain, torque taken out | -9e-6 m/s | 3e-14 m/s |

Over the mountain the closure's own heat moves the surface pressure a little
after the torque was read, hence 5e-8.

## Dynamics energy drift investigation (2026-12-01, time-boxed)

Gate probe (JW + 2 km mountain, level 3, 20 levels, 12 x 900 s, fp64), relative
total-energy drift over 3 h.  KA = the gate's ICON cell KE (`e_bln_c_s`
average of `0.5 (vn^2 + vt^2)`); KB = C-grid edge KE `sum l_e d_e rho_e dz_e
vn^2/2`.  Probe scripts: `scratchpad/probes/energy_exp.py`, `ke_defs.py`.

| run (dynamics only = no diffusion, no divergence damping) | dE (KA) | dE (KB) |
|---|---|---|
| reference | -8.04e-7 | +2.66e-7 |
| `divavg_cntrwgt = 1.0` (ICON `interpol_nml`; `e_flx_avg` -> identity) | -2.61e-7 | -0.88e-7 |
| centred KE gradient instead of `coeff_gradekin` | -7.44e-7 | +3.28e-7 |
| flat terrain | -6.05e-7 | +2.49e-7 |
| flat terrain, `divavg_cntrwgt = 1.0` | -2.53e-7 | -0.87e-7 |
| Coriolis/vorticity term, integrated instantaneous `sum m_e vn . cor` | -1.9e-8 | |
| FULL config (diffusion + div damping), reference | -1.381e-6 | -1.152e-6 |
| FULL config, `divavg_cntrwgt = 1.0` | -1.333e-6 | -1.198e-6 |

These are SENSITIVITIES (each toggle changes the trajectory), not an additive
budget: the largest dynamics-only lever is the flux/velocity averaging
(`e_flx_avg`, which makes the mass flux use an averaged vn while the pressure
gradient acts on vn), then a terrain x averaging interaction; the KE-gradient
form and the RBF `vt` in the Coriolis term are minor; the sign and size of
what remains depend on the discrete KE definition.  In the full configuration
the averaging toggle moves the drift by under 5e-8 (either KE definition):
the gate drift is dominated by horizontal diffusion (-1.09e-6) and divergence
damping (+5.1e-7), i.e. by dissipation, not by the dynamics' discretization.

Superseded 2026-12-26: `conserve_energy` closes the budget (section above); the
table describes reference ICON.
