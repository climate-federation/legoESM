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
  with the deepest level's T (every lane's rule), node heights hypsometric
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
  (energy-exact), tracer tendencies to the named tracers; the physics'
  `dp_s_dt` is not applied (zero on a dry deck); driver post-step T edits are
  written back keeping T exact;
* checkpoint: the full native `ICONNHState` (`iconcol_*`, schema
  `iconcol_ckpt_v1`) + a sha256 of the ordered ICON geometry and `z_ifc`; a
  checkpoint without the state or of another grid is refused; restart is bitwise
  (test `test_icon_nh_driver_lane.py::test_restart_is_bitwise`);
* moist (any of `convection`, `microphysics`, `turbulence` on): the dycore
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
  Heat `Q = c_pd dt dT/dt` added at fixed volume with the moist isochoric
  heat capacity, `T' = T + Q / c_v,moist(q)` (vote V6: codex B, author B
  after review); driver post-step tracer edits follow the same mass rule
  (a water edit moves `rho`; unedited cells bitwise); a zero increment leaves
  the native state bitwise; moist thermodynamics are selected by the run's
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
  * kinetic energy of the realized winds (ICON cell KE): its change net of
    what the water carries is heat;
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
  KNOWN GAP per scheme: microphysics that do not report the fluxes (every
  scheme but Kessler today) keep the previous behaviour on this lane --
  winds kept while `rho` changes, no enthalpy transport (measured for the
  no-flux path: <= 3.3e-6 of column |momentum| per step).  Follow-up:
  report fluxes from the other single-moment schemes; the MPAS / spectral /
  FV3 lanes do not read the field (bitwise).  Measured (res 2, 8 levels,
  Kessler + gray radiation, 1 day): momentum of the moved mass at the cell
  winds, per step at most 3.3e-6 of the column-integrated |momentum|, net
  2.1e-6 over the day.
  Measured (res 2, 8 levels, Kessler + gray radiation, dt 1800 s, 2 days):
  dry mass rel change < 1e-13; restart 1 + 1 day bitwise (incl. tracers).
  The dry path is bitwise unchanged (6-step dry run vs the previous HEAD).
* scope: single device; MPI is refused by name.
* Hydrostatic lanes unchanged: MPAS, spectral-column and lat-lon decks (4
  steps, gray radiation, fp64) end bitwise identical to the pre-change HEAD.
* MPAS-NH is NOT wired into the driver (it needs its own adapter; not
  attempted in this time box).
* Design vote (codex + author, 2026-12-01): V1 dynamics-then-physics A/A;
  V2 heating as `c_p dT dt` internal energy at fixed density A/A; V3
  per-column ICON pressures for physics A/A; V4 dry lane now A/A; V5 defer
  MPAS-NH A/A.  Codex r9 HIGHs (pressure pair, wind frames, tracers) fixed;
  r10 NO HIGH.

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

## Gate entries (to apply when PR #2750 lands)

`tests/dycore_gate/registry.py`:

```python
    _G + "icon_nh.ICONNonhydrostaticModel":
        Entry(GATED, {"": ("nh_icon",)}, "icon", no_matrix=None),
    # supported-table row
    ("nonhydrostatic", "icon", "mpas"): (_G + "icon_nh.ICONNonhydrostaticModel", ""),
```

`tests/dycore_gate/budgets.json` (`kind: "target"`; deck = probe constants):

```json
"nh_icon": {
  "kind": "target",
  "pending_improvement": true,
  "mass_rel_max": 1e-12,
  "energy_rel_max": 1.8e-06,
  "energy_diagnostic": "exact",
  "source_sink": "Scheme-specific budget, PENDING IMPROVEMENT (above the 1e-8 target). Reference ICON-NH (dissipative_heating off), probe icon3L20 (JW + 2 km mountain, 12 x 900 s): measured max |dE/E| 1.38e-6 (x1.25 -> 1.8e-6). Signed attribution per 3 h: dynamics alone (no diffusion, no divergence damping) -8.0e-7, unchanged with off-centring 0, Exner extrapolation 0, rho/theta and velocity off-centring 0 and half dt (spatial discretization of the triangular C-grid); divergence damping net +5.1e-7; horizontal diffusion -1.09e-6 (temperature diffusion about -3e-8 per call, momentum diffusion the rest)."
}
```

## Tracer transport (`icon_nh_tracers.py`)

Port of icon4py `tracer_advection`: Miura 2nd-order horizontal (SVD
least-squares linear reconstruction, `lsq_wgt_exp = 2`) on the
substep-averaged dycore mass flux `mass_flx_me`, positive-definite flux
limiter; vertical PPM ("ppm4gpu") with the semi-monotonic limiter; Godunov
splitting alternating every step with the intermediate air mass from the same
fluxes, so a constant mixing ratio is kept and tracer mass closes to round-off.
Tracers ride in `ICONNHState.tracers` `(nCells, nlev, ntr)`.

Deviations: the PPM Courant split sweeps the whole column (icon4py: at most 4
cells, truncating the tracer flux while the air update keeps the full flux);
downward-donor bound per direction (icon4py's `k - js >= slev` drops valid
upward donors near the top); the zero-flux face takes the upward branch so the
derivative at rest is the donor's mixing ratio.  RULE 5: upwind side (width
`upwind_width`), `min(1, ratio)` of the limiter and the PPM slope / parabola
limiters (width `limiter_width`, relative); `max(0, outflow)` and the
flux-sign donor selection are kept exact (continuous).  Positivity is exact at
width 0.

## Dissipative heating (legoESM addition, `ICONNHConfig.dissipative_heating`)

Default False = reference ICON.  On: the KE removed by vn / w diffusion,
4th-order divergence damping and Rayleigh damping of w returns as heat at
fixed density (exact for the ICON equation of state).  OFF in the gate probe
and the matrix (user decision 2026-12-01, second round): measured on the
probe it raised the total drift from -1.38e-6 to -2.29e-6 (gravity-wave case
2.4e-7 -> 1.76e-5, measured with the pre-fix DCMIP 3-1 IC) because the divergence damping's net energy effect is
positive (+5.1e-7 per 3 h).  Exact per operator; it does not
bring the total drift to 1e-8: the core's dynamics drift (-8.0e-7 per 3 h in
the probe, independent of off-centring, Exner extrapolation and dt) dominates.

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

Decision (vote codex A / author A): keep reference ICON (`divavg_cntrwgt
0.5`), no code change; `nh_icon` energy budget stays 1.8e-6, pending
improvement.  Reaching the 1e-8 target needs a dissipation closure (the
`dissipative_heating` flag, off by user decision) or an energy-consistent
discretization proven by a closed discrete budget under a stated KE
definition -- not attempted in this time box.  Codex caveat recorded: the
`divavg_cntrwgt = 1.0` run is not an upper bound on what an energy-consistent
variant could achieve.
