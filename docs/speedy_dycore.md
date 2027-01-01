# SPEEDY dynamical core (`speedy_pe.py`)

The hydrostatic dynamical core of SPEEDY (Molteni 2003, Clim. Dyn. 20:175;
Kucharski et al. 2013), re-implemented in pure JAX on legoESM's Gaussian-grid
spectral transforms. It is fp64 and differentiable end to end, and it carries
moisture (flux-form tracer transport, density-temperature buoyancy).

- Code: `packages/atmosphere/legoesm/atmosphere/dynamics/gcm/speedy_pe.py`
- Driver row: `(hydrostatic, speedy, gaussian)` -> `speedy_primitive_equations`
- Matrix lane: `--grid speedy`
- Validation: `scripts/validate/speedy_dycore_validation.py`,
  `scripts/validate/speedy_mass_attribution.py`,
  `scripts/validate/speedy_mass_budget_terms.py`

## References and licences

| source | what | licence | use |
|---|---|---|---|
| samhatfield/speedy.f90 @ 0ebfdbfc | modern Fortran port of v41 | MIT-style text restricted to "research, educational and other non-commercial purposes" (not OSI MIT) | read only; re-implemented from the equations, no code copied; attribution in the module header |
| eapax/speedy (SPEEDY v41, via L. Saffin, with F. Molteni's permission) | v41 F90 source | no licence file | read only; used to settle v41 behaviour |
| takemasa-miyoshi/letkf `speedy/model` (SPEEDY v32) | ICTP F77 source | none stated | read only |
| climate-analytics-lab/jax-gcm (`jcm`) | Apache-2.0 | | NOT SPEEDY's dycore: it wraps Google `dinosaur` (IMEX / semi-Lagrangian) + SPEEDY physics + mass fixers. Nothing ported. |

The jcm mass, humidity and surface-pressure fixers are not ported (rule:
conservation, never fixers).

## Design (vote 2026-12-01: codex + author; GLM was not reachable this session)

| # | question | codex | author | outcome |
|---|---|---|---|---|
| 1 | own module reusing the transforms vs a config variant of `spectral_pe` vs `primitive_eq_generic` | own module | own module | own module. SPEEDY differs term by term from `spectral_pe`; `primitive_eq_generic` is grid-point and face-based, not spectral. Shared: `GaussianGrid` transforms, `SpectralHydrostaticState`, `spectral_pe_to_grid`. |
| 2 | driver selection | distinct row | distinct row | `discretization="speedy"` |
| 2b | factory refuses `fix_mass=True` (the DycoreConfig default) | refuse | refuse | refused: no silent ignore |
| 2c | ModelDriver loop | factory-only + clear refusal OK | same | superseded: the driver runs SPEEDY through `_run_spectral` (two-level restart, physics coupling; see ModelDriver integration) |
| 2d | matrix HS start | SPEEDY rest + 1 K noise | same | (isothermal 300 K is SI-unstable for SPEEDY's Tref) |
| 2e | JW-family constants | legoESM (the case's) | same | HS keeps SPEEDY's |
| 2f | HS matrix mass gate | leave FAIL, report | same | superseded by the user decision below: HS now passes with the n = 0 tendency kept |
| 3 | leapfrog's two time levels | model keeps n-1, pure carry API for jit/AD | same | `step(state, dt)` keeps the filtered n-1 level; `speedy_startup` / `speedy_leapfrog_step` / `integrate_carry` are pure and scan/grad-friendly. |
| 4 | RAW filter | SPEEDY's sequential in-place form, not the shared textbook filter (HIGH) | agreed after reading v41 | `speedy_raw_filter`: `F(n)' = F(n) + wil rob (F(n-1) - 2F(n) + F(n+1))`, `F(n+1)' = F(n+1) - (1-wil) rob (F(n)' - 2F(n) + F(n+1))`; rob 0.05, wil 0.53 |
| 5 | stratospheric del2 levels | round 1: all levels (speedy.f90); round 2, with the evidence: top level | top level (v41) | top level. v41 (`hordif(1, ...)`) and v32 diffuse the top level only; speedy.f90 applies it to all 8. Measured: all levels erode the steady JW-family jet 27.3 -> 22.6 m/s in 10 days (u-error L2 2.24 vs 0.25 m/s). Default 1 (v41); `strat_diffusion_levels=None` selects speedy.f90. |
| 6 | constants | SPEEDY's | SPEEDY's | `constants.*_speedy` (R = 2/7 * 1004, g 9.81, a 6.371e6) |
| 7 | grid | add `n_lat` override | same | `create_gaussian_grid(..., n_lat=48)`: T30 on 96 x 48; default `None` is bit-identical |
| 8 | global-mean ln p_s tendency zeroed | keep, measure | keep | **superseded (user, 2026-12-01)**: kept by default, so mass is conserved; SPEEDY's zeroing is behind `speedy_mean_lnps_invariant` |
| 9 | tracers | refuse | refuse | **superseded (user, 2026-12-01)**: flux-form tracer transport, see below |
| 10 | geopotential lapse-rate correction on m = 0 modes | keep, not in SI matrices | same | kept |
| 10b | sigma-dot at the surface (L7: top at sigma 0.02, sum(dsigma) 0.98) | zero (speedy.f90 loop k = 1..kx-1) | same | `speedy_sigma_dot`: zero at top and surface (codex round 4, 2026-12-13: a cumsum through the bottom layer left -0.02 (puv + D - Dbar) at the L7 surface; round-off at L5/L8) |

## SPEEDY routine -> legoESM mapping

| SPEEDY (speedy.f90 / v41) | legoESM |
|---|---|
| `geometry` hsg/fsg/dhs | `speedy_sigma_coordinate` (kx 5/7/8 tables) |
| `implicit.initialize_implicit` xa/xb/xc/xd/xe/xf/xj | `speedy_operators` (C = d(T tend)/dD, XD by `jax.jacfwd` of the same discrete operators), `speedy_implicit_matrices` |
| `implicit.implicit_terms` | `speedy_implicit_terms` |
| `tendencies.get_grid_point_tendencies` | `speedy_explicit_tendencies` (first half) |
| `tendencies.get_spectral_tendencies` | `speedy_explicit_tendencies` (linear terms at n-1; at n when `alph=0`) |
| `geopotential` | `speedy_geopotential` |
| `horizontal_diffusion` + `time_stepping.step` sect. diffusion | `speedy_diffuse` |
| `time_stepping.step_field_2d` (Williams filter) | `legoesm.timestepping.time_filters.raw_filter_sequential` |
| `time_stepping.first_step` | `speedy_startup` |
| `prognostics.initialize_from_rest_state` | `speedy_rest_state` |
| spectral transforms, `uvspec`/`vdspec`/`grad`/`laplacian` | `legoesm.grids.gaussian` (reused, not ported) |

Gaps (not implemented):

- SPEEDY's humidity orographic diffusion correction (`qcorh`, built from
  SST and land temperature, which the dycore does not have);
- ERA5 initial conditions on the SPEEDY lane (the driver refuses them);
- SPEEDY physics (out of scope: dycore only).

## Known differences and properties

- **Transforms:** legoESM's Gaussian transforms replace SPEEDY's (`nx = trunc
  + 2` vector storage, `trunct`). The spectral space is the same triangular
  T30 truncation.
- **ln p_s units:** ln(Pa), not SPEEDY's ln(p_s/p0). Gradients and every
  tendency are identical; only the n = 0 coefficient differs by a constant.
- **`alph`:** 0 (explicit, linear terms at level n) or [0.5, 1]. For
  0 < alph < 0.5, v41 runs implicit and speedy.f90 explicit; that range is
  refused.
- **`step()` continuity:** the model holds level n-1. `step` accepts only the
  state it last returned; anything else needs `reset()` first.
- **Physics surface-pressure tendency:** SPEEDY physics returns none.
  legoESM physics can (water mass, an explicit ln p_s source); it is
  applied as the split air increment of the tracer section below.
- **Semi-implicit stability:** the scheme is unstable when the actual
  temperature exceeds SPEEDY's Tref (217 K at the top) by much (Simmons,
  Hoskins and Burridge 1978). An isothermal 300 K rest state blows up in
  about 30 steps. The same state with an isothermal 300 K Tref, or an
  isothermal 200 K state, stays at rest. Held-Suarez therefore starts from
  SPEEDY's own rest atmosphere (216 K stratosphere) + 1 K noise.
- **JW-family tests** use the repo's DCMIP-2016 / Ullrich (2014) balanced
  state (the matrix's `baroclinic` / `baroclinic_steady`). The JW 2006
  analytic state is not in the repo. That state is balanced in legoESM's
  constants, so those runs set `rgas/akap/grav`, radius and Omega to the
  legoESM values. SPEEDY's numerics are unchanged.

## legoESM departure: moisture in buoyancy (project rule)

Project rule: moisture always enters buoyancy in every dycore. SPEEDY
integrates the hydrostatic equation and the `R T' grad ln p_s` pressure
gradient with the dry T. This dycore uses the density temperature instead:

    T_rho = T (1 + (1/eps - 1) q_v) - T sum q_cond

- Vapour and condensate go through the shared `moist_density_temperature`.
- Condensate covers every `legoesm.core.conservation.CONDENSATE_TRACERS`
  species the state carries.
- It enters the geopotential at level n-1, through a grid-space increment
  added to the spectral T (lapse-rate correction included). It also enters
  the `R (T_rho - Tref) grad ln p_s` term at level n.
- The thermodynamic equation, the semi-implicit reference and the diffusion
  keep T.

**Reuse:** since PR #2756 (merged into this branch 2026-12-13) the spectral
PE and the generic PE share `primitive_eq_generic.moist_density_temperature`
(`legoesm.thermo.density_temperature`). `speedy_density_temperature_increment`
is that shared T_rho minus T (enforcement test monkeypatches the shared
symbol). This PR does not modify `spectral_pe.py`.

**Reachability:** the moist path runs in integrations, through the tracer
transport below (`test_moisture_feeds_back_in_integration`, including a
gradient with respect to q_v).

Tests:
- A moist anomaly at equal T moves the divergence tendency exactly as the
  dry tendency of T_rho does (to transform round-off).
- The pressure-gradient change equals curl/div of `-R (T_rho - T) grad ln p_s`,
  and leaves the T and ln p_s tendencies untouched.
- With every water species equal to 0, the result is bitwise the dry one.
- Each of the first two tests fails when the moist path is reverted.
- `speedy_total_energy` is a dry diagnostic: c_p T + K + phis. The moist
  energy budget is not evaluated (open, with the transport).

## legoESM departure: tracer (humidity) transport (user decision 2026-12-01)

SPEEDY carries humidity as a spectral mixing ratio in advective form: neither
mass-conserving nor positive. legoESM replaces it with a finite-volume
transport of the tracer MASS `W_k = p_s dsigma_k q_k` on the Gaussian grid's
own cells (`gaussian_fv_transport.py`). The transport is driven by the
dycore's ACTUAL air change.

How it works:
- **Cells.** Row j spans the Gaussian weight w_j in sin(lat), so the cell
  areas a^2 dlon w_j sum the Gaussian quadrature exactly.
- **Air fluxes.** The face fluxes are p_s x face wind x dsigma x face length,
  from the time-centred winds and p_s of levels n and n+1. Two corrections
  make the discrete layer continuity reproduce the dycore's
  `A_k = dsigma_k (p_s(n+1) - p_s(n)) / dt` exactly. A includes the
  semi-implicit solve, the exp map and the RAW filter.
  - An exact FV Poisson correction (zonal DFT x dense per-wavenumber inverse
    in latitude) removes the column residual minus its area mean. It is
    distributed over the layers with weights dsigma_k / sum(dsigma), so the
    whole correction reaches the column also at kx = 7 (sigma 0.02 .. 1,
    sum 0.98; weights dsigma_k leaked 2 % of it through the surface, review
    2755). For a column spanning 0 .. 1 the weights are dsigma_k bit for bit.
  - The interface fluxes follow from the layer continuity.
  - The area-mean residual is the dycore's own global air-mass error. It
    leaves as a uniform surface flux.
- **Tracer step.** A forward step from level n (paired with the carried W)
  to the final n+1, in `tracer_substeps` sub-steps (default 24; T63 at 900 s
  needed up to 16, in the row next to the pole). The air of
  each sub-step evolves with the same fluxes.
  - Tracer flux = air flux x van Leer upwind face value (longitude,
    latitude with polar fold, sigma).
  - A positive-definite limiter (Skamarock 2006) scales each cell's outgoing
    flux by `smooth_min_c1(1, avail / outflow, width)`. It uses the C1 form,
    exact outside its band; `tracer_limiter_width` = 0.05, and 0 is the hard
    min (RULE 5). Here `avail` = W: the physics sinks are out already.
  - KNOWN DIFFERENCE from the smooth default: the face reconstruction reads
    max(q, 0) and the limiter max(avail, 0), both hard. They bind only at
    q = 0 or when a physics sink exceeds the mass left; the shared van Leer
    faces are a hard limiter too. Vote: author keep, GLM keep, codex smooth.
  - A uniform tracer has face value 1 and a limiter factor of exactly 1
    whenever every cell exports less than 1/(1 + width/2) of its air per
    sub-step. `step()` checks that bound every step, using the smaller of the
    two endpoint air masses. If it needs more sub-steps than configured,
    `step()` raises rather than silently losing q = 1.
- **Merged polar cells** (`tracer_cell_width`, off by default; WB decks
  `spectral.speedy_tracer_cell_width`). The cell next to a pole is 5 km wide
  and 207 km long at T63, so it alone sets the sub-steps of the whole globe:
  on 32 CPU cores the 24 sub-steps took 1.2 of the 2.0 s of a step with three
  tracers and 14 of the 16 s of its gradient. With 0.5 the tracers see
  neighbouring cells of a row as one cell of at least half a meridional
  spacing (pairs from 60 degrees, 32 cells in the last row at T63). 96 ERA5
  states of 2018 and 2019 then need at most 2 sub-steps (single cells: 11);
  the deck v11_speedy of the neural arm takes 4, which leaves 1.0 of the 2.0 s
  of a step and 3.4 of the 15.9 s of its gradient.
  - One mixing ratio, one budget and one limiter factor per merged cell:
    tracer mass, a uniform tracer and the sign are kept as above.
  - KNOWN DIFFERENCE: zonal structure finer than a merged cell is mixed at
    every step, also what the physics put there; the spectral winds and
    temperature hold almost none there. The air is not merged. In
    forecasts of eight dates of 2020 (neural arm, T63) the humidity at 700 hPa
    poleward of 60 degrees is 9.5 % farther from ERA5 after 6 h, equal after a
    day and 2.8 % closer after five days; no other field changes by more than
    0.2 % after a day, and after five days the errors are equal or up to 1.1 %
    lower.
- **Physics** is evaluated at level n, once per step, and comes before the
  dynamics (legoESM departure: SPEEDY evaluates it at n-1 inside the `2 dt`
  leapfrog tendency, where its filter removed 1.1 % (rob 0.05) to 4.4 % (rob
  0.2) of a steady heating and 11-27 % of one alternating every step).
  - Level n gets the increment c = `dt F` of vorticity, divergence and
    temperature (and of the mixing ratios, for the buoyancy). The older level
    gets c as it was one step earlier: moved back by the explicit (wind) terms
    E with a midpoint step, `c - dt [E(B + c - dt/2 dE(c)) - E(B)]`. This costs
    three more evaluations of E per step.
  - The tracer sources and their air join the masses at the start of the tracer
    step, so heating and vapour sink stay together.
  - Why not simpler. One wave, turned by the wind by w = k U dt per step and
    damped by the physics by the fraction m per step, or a saturated gravity
    wave (phase G per step) whose condensation the physics removes; largest
    growth per step at rob 0.06 (`test_linear_model_of_the_couplings`):

    | coupling | damping, m = 0..1, w = 0.2 / 0.45 / 0.8 | saturated wave, G = 0.2, w = 0.1 / 0.2 / 0.4 |
    |---|---|---|
    | c on both levels after the dynamics (until 2026-12-28) | 1.035 / 1.373 / 1.953 | 0.991 / 0.991 / 1.061 |
    | c on both levels before the dynamics | 1.000 / 0.996 / 0.979 | 1.022 / 1.039 / 1.066 |
    | c moved back on the older level (now) | 1.000 / 0.996 / 0.988 | 1.001 / 1.002 / 1.003 |

    A five-day T63 forecast with CAM6 physics (rob 0.06, no exponential filter)
    ended by the first failure: at 923 hPa in a 48 m/s wind, growing 1.10 and
    turning 140 degrees per step (theory for m = 0.8: 1.09, 140). A strong time
    filter and the exponential filter had hidden it.
  - Limits. Beyond w = 0.8 a strongly damped wave can still grow (m = 1, w =
    0.9: 1.018 per step). An overshooting physics (m between 1 and 2) grows
    wherever the wind turns the wave noticeably, in every coupling. An increment
    gets two steps of the diffusion and of the semi-implicit gravity terms on
    entering instead of one. On the older level a sink can exceed the little
    condensate there and leave a slightly negative ratio; only the buoyancy
    reads it.
  - The rates belong to the layer mass at p_s(n), the level holds p_s(n) plus
    the physics air source: the grid increments are scaled by the ratio, and
    each layer's l = 0 temperature coefficient is shifted, so the heat
    `int p_s dT dA` closes to round-off at that level (unscaled: -0.011 W/m2 at
    T63). The wind impulse closes to spectral truncation.
  - Not budgeted: air added or removed by the physics takes the level's own T
    and wind.
  - A tracer dq/dt is a mass source p_s dsigma dq/dt.
  - The water species' sum is also an air source.
  - An explicit physics ln p_s tendency adds air of the local composition,
    which keeps mixing ratios.
- **Physics air source, split (review 2755).** The physics' air source
  (water species' sum + explicit ln p_s source, at level n) is NOT a
  leapfrog tendency. As one, SPEEDY's sequential RAW filter damps it: a
  constant source grows p_s by 0.9884 of itself per step, while the tracer
  step adds all of it, so the difference left through the surface flux.
  Instead `speedy_physics_lnps_increment` adds
  `ln(1 + dt S_col / (p_s sum(dsigma)))` (spectrally truncated, l = 0
  shifted so the global increment of the modelled air `p_s sum(dsigma)` is
  exactly `dt int S_col dA`) once per step, before the dynamics, to BOTH
  levels. The n -> n+1 air change then carries exactly the tracer step's source
  (with `mass_diagnostic_lnps_mean=False` up to the dynamics' own mass drift of
  that step). The local truncation residual
  is moved by the consistent horizontal fluxes (tracer mass conserved).
  - `sum(dsigma)` is 1 at L5/L8 and 0.98 at L7 (top at sigma 0.02). The
    tracer step carries the layer air `p_s dsigma_k`, so at L7 p_s moves by
    `S_col / 0.98`; moving it by `S_col` leaked 2 % of every source through
    the surface (codex round 1, 2026-12-13). `compute_mass()` stays
    `int p_s dA / g`; `compute_modelled_air_mass()` is the budgeted
    `sum(dsigma) int p_s dA / g` (equal at L5/L8).
  - The older level carries the increment in p_s too. The physics' mass sources
    are weighted by p_s(n); the SAME weighted source moves p_s and the tracers,
    so the budget is exact. Restoring an unincremented n-1 would break
    the leapfrog: each of the two chains would get only every other
    increment.
  - Test (L8 and L7): a constant uniform ln p_s source through startup and
    leapfrog grows the modelled air by exactly dt x source each step,
    changes a vertically varying q by <= 1e-12 relative to the same run
    without the source (3e-4 before), and sends nothing through the surface
    (reservoir <= 1e-13 of the tracer mass).
  - Probe (2026-12-13, Held-Suarez T30L8 + a lagged q_v relaxation to a
    longitude-varying profile, tau 2 d, 20 d; physics water -3.4e-3 of the
    q_v mass): q_v budget (atmosphere + reservoir - physics water) closes
    to 1e-16 before and after. The q = 1 reservoir (the air that left with
    the residual surface flux) was -7.8e-10 of the air before: the
    RAW-damped physics air source (about -9e-8) cancelled the dycore's own
    air error by chance. After the fix it is +8.9e-8, the dycore's own air
    error alone (dry Held-Suarez: 8.3e-8 at 20 d).
- **Infeasible sinks are refused.** A physics sink can exceed the tracer mass
  it acts on. `speedy_tracer_step` reports the largest excess (the sink
  deficit, Pa; a sink draining a cell to round-off, 8 ulp of |W0| + sink x dt,
  is none). A column air sink larger than the column's air
  (the ln p_s increment's log1p out of its domain) is reported the same way,
  also in dry runs. `step()` raises if the deficit is > 0 or NaN; the step
  is not committed and its physics outputs (`_phys_state`, `_sfc_precip`)
  are not published (nor on any other exception inside `step()`). No clipping: limiting the sink would break the
  physics' own water accounting (its precipitation is already computed).
- **Running maxima.** `SpeedyCarry.tracer_substeps_needed` and
  `tracer_sink_deficit` are maxima since the startup, so a traced trajectory
  (`integrate_carry`) shows an earlier violation. `step()` checks both; the
  driver restart resets them to 0 (every committed step was checked).
- **Diffusion.** SPEEDY's spectral humidity diffusion is dropped: it is not
  positive. Vote: codex D1, author D1.

Guarantees and measured results (Held-Suarez T30L8, tracers q_v =
0.015 cos^2(lat) sigma^3, q = 1, and a 0/1 band):
- **q = 1** stays 1 to round-off: max |q - 1| is 1.5e-14 at 20 d, and
  2.05e-14 over 300 d with 8 sub-steps. Tests require <= 1e-12.
  - With 4 sub-steps it stayed at 1.5e-14 until day 185, then reached 1.7e-4
    at day 190. A between-sample air-export peak crossed the limiter band:
    sampled maxima were 0.87 with 4 sub-steps and 0.38 with 8. Hence the
    default of 8 and the per-step check.
- **Positivity**: min q_v is 5.9e-10 or more over 300 d, and the 0/1 band
  stays within [0, 1]. No clipping and no fixer.
- **Mass (claim C1, codex agreed).** A q = 1 tracer's mass IS the air mass.
  So exact tracer-mass conservation together with q = 1 exact is impossible
  while the dycore's air drifts.
  - Each tracer's mass changes only through the surface outflow of the
    dycore's own global air error, times its bottom-layer value.
  - The q = 1 tracer tracks the air exactly: -8.30e-8 for both at 20 d, and
    -1.30e-5 for both at 300 d.
  - q_v (surface-heavy): -2.9e-7 at 20 d, -1.43e-5 at 300 d.
  - With the dycore's air conserved, tracer mass would be exact.
  - **Surface reservoir (user decision 2026-12-03).** That surface
    exchange is accumulated per tracer and column in
    `SpeedyCarry.reservoir` [Pa] (+ = out of the atmosphere), a diagnostic
    nothing reads back. Atmosphere plus reservoir closes to round-off:
    10 Held-Suarez steps, change 2.6e-7 (q_v) and 7.6e-8 (q = 1) of the
    mass, closure 9e-17. Votes: per column (3-0), saved in checkpoints with
    layout v3 (author, codex; GLM: accept v2), sign + = out (3-0).
  - Re-measured 2026-12-03 (300 d Held-Suarez, T30L8, 8 sub-steps, probe
    `speedy_tracer_transport_probe.py --days 300 --every 20`, run from
    6255998f2d): air -1.34e-5, q_v -1.47e-5 with reservoir +1.47e-5; budget
    (atmosphere + reservoir) closes to 4.4e-16 for q_v, q = 1 and the band
    tracer at every 20-day sample.
- A run carrying zero humidity reproduces the dry dynamics bit for bit.
- Restart: `model.carry` (both levels and the grid tracer masses) plus
  `set_carry` continue bit for bit. Checkpoints carry
  `speedy_tracer_layout = grid_mass_v3` (with the surface reservoir); the earlier spectral layout is
  refused.

## ModelDriver integration

### WB classical spectral trial (2026-12-18; opt-in, review pending)

The WB builder accepts `spectral.dycore: speedy` (`spectral_pe` remains the
default; unknown names raise). It reuses `speedy_startup` and
`speedy_leapfrog_step` inside the existing stateful split-radiation rollout.
The returned pure `SpeedyCarry`, physics state, radiation cache and step
offset are threaded through multi-lead segments and truncated-adjoint cuts.
There is no second SPEEDY implementation or optimizer invocation in the trial.

Known differences in this trial are explicit:

- The WB grid and L32 midpoint sigma coordinate are retained, not SPEEDY's
  5/7/8-level tables. WB starts at sigma=0.01; modelled air is
  `sum(dsigma) int ps/g = 0.99 int ps/g`. Budget source weights cover the same
  domain. The full-column pressure diagnostic is not its storage inventory.
- Common legoESM R, kappa, g, radius and rotation follow the existing
  `bench_speedy_vs_spectral` configuration, rather than SPEEDY's constants.
- Native SPEEDY del8 diffusion, top-level del2/drag, orographic temperature
  correction and RAW filtering replace spectral PE's configured del4,
  exponential filter, positivity pass and SI RK3 with three substeps. No
  equivalent coefficients are silently chosen; they are different schemes.
- The WB lane sets an isothermal 300 K semi-implicit reference
  (`tref_surface = 300`, `tref_sigma_floor = 1`); with SPEEDY's own reference
  and time filter 900 s runs with CAM6 physics blew up.
- The WB lane runs the plain Robert-Asselin filter (`wil = 1`); the deck names
  its coefficient, `spectral.speedy_time_filter`, 0.06 as in CAM's spectral
  core (`eul_tfilt_eps`). Runs until 2026-12-27 used `rob = 0.2`,
  `wil = 0.53`: SPEEDY overwrites level n before the n+1 correction reads it,
  so that correction holds a first instead of a second difference, and slow
  motions run at 0.956 of their speed (limit for low frequencies; 0.988 at
  SPEEDY's own `rob = 0.05`), which a shorter step does not cure. At `wil = 1`
  the correction is zero, so the lane does not offer any other value.
- The WB spectral PE resolver pins `dealiasing_fraction=0.667` and masks its
  high-degree tendencies. Native SPEEDY retains the full triangular band.
  The nominal grid is the same T63; the active tendency bandwidth differs.
- SPEEDY physics is evaluated once per step at level n,
  rather than at spectral PE's RK stages. The CAM6 factory, scheme selectors,
  parameters, carried physics memory, forcing and radiation cadence are shared.
- The paired whole-step probe retains the production precision policy and
  validated fp32 ERA5 records in BOTH arms. Operator setup validates the stored
  sigma midpoint/thickness identities in their native dtype, with the existing
  1e-12 guard, and then promotes those actual entries exactly to fp64. It does
  not reconstruct a different coordinate after promotion. Radiation's fp32
  setting is unchanged; v9 and all defaults are unchanged.

`docs/wb/reviews/2026-12-18_speedy_trial_plan.md` preregisters the trial.
Do not infer production suitability from the selectable API: conservation,
energy residual, whole-step timing and forecast evidence require their own
measurements and independent review.

`dycore.discretization="speedy"` with `grid.vertical_coord="speedy"` (nlev 5,
7 or 8; `validate_strict` requires the pair) runs through the driver's
spectral lane (`_run_spectral`).

- `run_amip`: `--discretization speedy --truncation 30 --nlev 8
  --vertical-coord speedy --dt 2400 --no-fix-mass --no-energy-fixer`.
- Grid: SPEEDY's (`create_speedy_grid`: T30 on 96 x 48, SPEEDY radius and
  Omega).
- Start: SPEEDY's rest atmosphere over the run's terrain. `T_init` is refused
  if set: an isothermal start is unstable for SPEEDY's semi-implicit Tref.
- Moist runs: the driver attaches q_v, q_c and q_r exactly as on the
  spectral lane, and the dycore transports them (flux form, above).
- Physics: the spectral lane's conventions.
  - Stateless `physics_fn(state, grid, sigma[, forcing_data])`, and prognostic
    `physics_fn(..., phys_state=, forcing=)`, with the dynamics tendencies
    `dyn_tendency_T/qv` supplied.
  - The physics is evaluated once per step at level n.
  - It publishes `_phys_state` and `_sfc_precip`.
  - Water mass (legoESM departure; SPEEDY's own physics has no ln p_s
    tendency). The spectral PE's convention, applied as the split increment
    above (the spectral PE is not modified by this PR):
    - a physics dq/dt moves the tracer mass by p_s dq/dt;
    - the water species' net dq/dt moves p_s;
    - an explicit physics ln p_s tendency keeps the mixing ratios.
  - The physics p_s source never enters the semi-implicit solve (inside
    it, 4.2e-4 of it turned into gravity-wave adjustment). The split
    increment changes the global modelled air mass (p_s sum(dsigma)) by
    exactly dt x the physics water (test, 1e-14 of the mass), with no
    exp-map residual.
- Time step: the driver's generic advective + 340 m/s acoustic CFL clamp is
  skipped for SPEEDY, which is semi-implicit for gravity waves. The clamp cut
  2400 s to 600 s.
- Restart: the checkpoint adds SPEEDY's leapfrog history:
  - `speedy_prev_*`: the filtered n-1 level;
  - `speedy_wprev_*` and `speedy_wcurr_*`: the tracer masses;
  - `speedy_dt`.
  `load_checkpoint` restores it with `model.set_carry`.
- Tests:
  - `test_model_driver_speedy_bitexact_restart`: a 1+1-day chain equals the
    2-day straight run bitwise. The same resume without the restored history
    differs (non-vacuous).
  - A 2-day moist (SBM convection) driver smoke run.
  - Measured (not in CI): 10-day moist runs with SBM, and with SBM + Louis +
    Kessler, finish stable and precipitate.

## Results (fp64, CPU, T30L8, dt 2400 s)

| test | result | reference |
|---|---|---|
| SI operator vs SPEEDY's own xa/xb/xc and xd construction | equal to 1e-13 | `implicit.f90` |
| implicit solve = trapezoid (n-1, n+1) | to 1e-10 (l = 1, 5, 30) | analytic |
| SI amplification | modulus 1 to 1e-10, phase 2 atan(w dt/2) to 1e-7 | analytic |
| RAW filter | equals speedy.f90 `step_field_2d` line by line | Fortran |
| diffusion response | closed form to 1e-13; del8 e-folding 2.4 h at n = 30 | coefficients |
| geopotential, isothermal | Phi_k = R T ln(1/sigma_k) to 1e-11 | analytic |
| rest state, 6 steps | |vor|,|div| < 1e-14 | |
| AD: grad through startup + 2 leapfrog steps | matches central FD to 1e-5 | |
| Held-Suarez 1200 d (mean of days 200-1200) | zonal-mean jet 34.5 m/s at 42.7 deg, sigma 0.2; T_sfc 307 K (eq.), 264 K (pole) | Held and Suarez (1994) T63L20: ~30 m/s near 45 deg, 250 hPa |
| JW-family steady, 10 d | u-error L2 0.25 m/s; jet 27.34 -> 27.36 m/s | |
| JW-family baroclinic wave | min p_s 978 hPa (d 9), 958 hPa (d 10), 926 hPa (d 12) | |

No executable SPEEDY oracle was run (no installs allowed). The comparison to
the published climatology is qualitative.

## legoESM departure: the global-mean ln p_s tendency (user decision 2026-12-01)

SPEEDY zeroes the n = 0 coefficient of the ln p_s tendency
(`psdt(1,1) = 0`). That makes the area-mean ln p_s, not the mass
int p_s dA, the scheme's invariant. The user's decision is that the dycore
must conserve mass. The legoESM default therefore keeps the n = 0
coefficient of `-vbar.grad(ln p_s) - Dbar`, the continuity equation as
written. SPEEDY's behaviour is `SpeedyDycoreConfig(speedy_mean_lnps_invariant=True)`
(default off).

### Exact mass: the n = 0 coefficient diagnosed from the mass (2026-12-14)

Keeping the n = 0 tendency left an O(dt^2) mass drift (Held-Suarez matrix
row: 6.76e-8 after 2 d, 7.09e-8 after 12 d; gate deck 1.18e-9; attribution
under Conservation below). The cause is structural, not a coefficient.
SPEEDY's leapfrog, semi-implicit trapezoid and RAW filter combine time
levels of ln p_s LINEARLY (affine combinations of whole fields). The mass
`M = sum_quad exp(ln p_s) dA` is strictly convex in ln p_s. So a combination
of levels with equal mass has, in general, a different mass (Jensen). This
applies to these updates, not to every conceivable linear map. The spatial
part already conserves to ~1e-19. Imposing the quadrature constraint
`M(level) = M` fixes the one remaining degree of freedom: the n = 0
coefficient.

The n = 0 mode has no gradient. No dynamical tendency reads it. It is fixed
by `M` and the n > 0 modes. The default
(`mass_diagnostic_lnps_mean=None`, which resolves to on) therefore takes
`(n > 0 modes of ln p_s, M)` as the prognostic pair:

- The n > 0 modes are integrated exactly as before. They are bit-identical
  within a step (test `test_mass_diagnostic_n0_changes_only_the_mean_lnps`).
- `dM/dt = -int div(p_s vbar) dA = 0` holds exactly. With physics, the air
  source `int S dA` is added by the existing split increment.
- Every level that is stored or consumed gets its n = 0 coefficient
  DIAGNOSED from the mass by `speedy_lnps_with_mass`. This covers the
  startup's half level and x1, and the filtered n and n+1 of each leapfrog
  step. The coefficient is computed from the n > 0 modes and the mass; the
  integrated / filtered candidate is never read. The n = 0 tendency is still
  computed (it is the instantaneous rate that `_dyn_tendency_grid_jit` hands
  to the physics) but it is never integrated.
- With a physics air source, both stored levels keep the shared n > 0
  increment. Both are then diagnosed at the common post-source mass
  `M_n + dt int S_col dA / sum(dsigma)`. This holds at L7 too (test
  `test_mass_diagnostic_n0_spatially_varying_air_source`).
- Round-off: the diagnosis refines once against the mass of its actual
  synthesis. Without that refinement the first estimate's rounding repeated
  every step and drifted the mass systematically (2.7e-13 in 12 d); with it,
  2e-14.

This is SPEEDY's own structure for n = 0. SPEEDY prescribes that mode
(`psdt(1,1) = 0`) instead of integrating it. The only difference is the
invariant: the mass instead of int ln p_s. No field is rescaled, and no
tendency or n > 0 mode is touched.

The modes, and how to select them:

| mode | config | status |
|---|---|---|
| n = 0 from the mass | default (`None`), or `True` | current default |
| integrated n = 0 tendency | `mass_diagnostic_lnps_mean=False` | the previous default, bit-identical to 9f3c1352 (dry and moist, 40 HS steps, every carry leaf) |
| SPEEDY's zeroed n = 0 | `speedy_mean_lnps_invariant=True` (auto-disables the mass mode; explicit `True` with it is refused) | bit-identical to 9f3c1352 |

The residual is a random walk of the fp64 rounding of the n = 0 coefficient
(~1e-15 per step). It is quantised by ln p_s in ln(Pa): the coefficient is
~40, with an ulp of 7e-15.

| run | integrated n = 0 | n = 0 from the mass |
|---|---|---|
| matrix HS, 2 d | 6.76e-8 | 2.70e-15 |
| matrix HS, 12 d | 7.09e-8 | 1.24e-14 |
| matrix baroclinic / steady, 2 d | | 5.8e-15 / 2.6e-15 |
| matrix baroclinic / steady, 12 d | | 5.5e-14 / 3.0e-14 |
| gate deck (rest + 0.1 K, 20 x 2400 s) | 1.18e-9 | 2.9e-15 |

With the air conserved, the tracer mass is conserved too. The column
residual minus its area mean is removed by the FV Poisson correction (tracer
section). Only the area-mean residual left through the surface, as a uniform
flux, and that residual is the dycore's global air error, now round-off. So
the surface flux vanishes everywhere, not only in the global mean.
Measured: Held-Suarez, q_v varying in 3D, 10 steps, |d(tracer mass)| <
1e-13 of it (`test_tracer_budget_closes_with_the_surface_reservoir`,
default arm). The budget with the reservoir still closes in both modes.

### Exact energy and momentum (2026-12-26)

SPEEDY loses energy and angular momentum in three places; the default
(`conserve_energy_and_momentum=True`) closes each at its origin. No field is
rescaled and nothing is spread over the column.

| place | SPEEDY | default |
|---|---|---|
| del^8 / del^2 diffusion and the top zonal drag | the kinetic energy they take is lost (-7e-5 of the energy in 20 days), the drag also takes 0.16 m/s of mean wind | the layer gets it back: kinetic energy as local heat, angular momentum as solid-body rotation, mass-weighted mean T (`return_damping_loss`) |
| leapfrog, trapezoid, RAW filter | combine levels linearly, so products of p_s with T and wind are not kept (bounded, O(dt^2)) | the energy and the angular momentum travel beside the state like the mass above; the (0,0) coefficient of T and the (1,0) coefficient of vorticity are diagnosed from them (`with_integrals`) |
| adiabatic heating of moist air | uses T where the pressure force uses T_rho | T_rho in both |

Physics is in the state of level n before the dynamics, so the carried
integrals are those of that state; the mountain torque enters them as forcing,
at the mean of both ends of the leapfrog.
Without the diagnosed mass (`speedy_mean_lnps_invariant=True`, or
`mass_diagnostic_lnps_mean=False`) the closure is off, and
`speedy_mean_lnps_invariant=True` stays bit-identical to SPEEDY.

Measured (baroclinic wave, T30L8, dt 2400 s, 10 days, fp64): energy 1e-14,
mean wind 2e-12 m/s, mass 5e-15. Tests:
`tests/atmosphere/hydrostatic/unit/test_spectral_conserves_integrals.py`.

Limits: over mountains the truncated tendency makes energy and momentum
(-4e-6 of the energy per day at T21, -4e-7 at T42, 1e-3 m/s per day); its
uniform-T and solid-body parts are corrected with global sums
(`_without_sources`), a projection whose size is the truncation error. With
`JAX_ENABLE_X64=0` the mean T coefficient rounds at 3e-8 per step: run the
spectral cores with x64, as the project requires.

The table below is from before this change.

## Conservation

| quantity | integrated n = 0 (`mass_diagnostic_lnps_mean=False`, the pre-2026-12-14 default) | faithful flag | attribution |
|---|---|---|---|
| mass, HS 30 d | -1.38e-7 | +2.683e-5 | faithful: **CONFIRMED** = the Jensen term of the fixed ln p_s mean (prediction 2.6830e-5); `scripts/validate/speedy_mass_attribution.py` |
| area-mean ln p_s, HS 30 d | -2.7e-5 | 0 (round-off) | the flag's invariant |
| mass, gate deck (20 steps, rest + 0.1 K) | 1.18e-9 | 3.11e-10 (Jensen prediction 3.11e-10) | see limits below |
| energy, gate deck (proxy) | 6.8e-10 | 7.5e-10 | not diffusion (8.5e-10 without it) and not the RAW filter (8.6e-10 without either; measured on the faithful arm): SPEEDY's T equation and vertical scheme are not energy-conserving (not the SB81 form), plus leapfrog |
| matrix quick | HS 1.38e-7, baroclinic 8.6e-9, steady 8.3e-9: all PASS | HS 2.68e-5 FAIL; baroclinic 5.6e-10, steady 3.5e-10 | |
| mass, HS 1200 d | not rerun | max 5.7e-5, end 3.8e-5 | |

**Why the integrated n = 0 mode does not reach 1e-12 on the gate deck** (resolved by the default above) (measured with
`scripts/validate/speedy_mass_budget_terms.py`, per leapfrog step, as a
fraction of M0):

| term | size | meaning |
|---|---|---|
| spatial | ~1e-19 | `2 dt int p_s(n) psdt_n` with the all-at-level-n tendency: the spatial discretisation (transforms, truncation) conserves mass to round-off |
| si | up to 1.05e-9 | `-2 dt int p_s(n) (Dbar_applied - Dbar(n))`: the semi-implicit update applies the trapezoid of Dbar at n-1 and n+1, while the advective term and the p_s weight sit at level n. This carries the first-order (`lin`) term. |
| nonlin | 0.7-3e-10, positive | the exponential (convex) map from the ln p_s increment to p_s |
| raw | 0.6-3e-11 | the RAW filter (on levels n and n+1) |
| startup (step 1) | -1.4e-10 | half-step + centred step |

Max |dM/M| over the same 48000 s of model time:

| dt [s] | max \|dM/M\| |
|---|---|
| 2400 | 1.18e-9 |
| 1200 | 2.78e-10 |
| 600 | 6.82e-11 |

That is second order in dt (ratios 4.25 and 4.08). The limit is therefore
the time discretisation (SPEEDY's semi-implicit leapfrog), not the space
discretisation.

Reaching 1e-12 at 2400 s would need a continuity update whose ln p_s
increment has zero p_s-weighted mean at every step. That means a different
time scheme for the pressure equation; it is not a coefficient change.
Codex proposed centring the flux with the SI-implied velocity, which is
unverified and would depart further from SPEEDY. Not done.

On this quiet deck the faithful flag drifts less (3.1e-10, pure Jensen of a
tiny ln p_s variance). On Held-Suarez the default is 190x better. No fixer
and no waiver were added.

## Dycore-gate snippet (apply after PR #2750 merges)

`tests/dycore_gate/registry.py`:

```python
    _G + "speedy_pe.SpeedyPrimitiveEquationModel":
        Entry(GATED, {"": ("pe_speedy",)}, "speedy",
              reason="SPEEDY dycore (Molteni 2003) with the n = 0 ln p_s "
                     "mode diagnosed from the conserved mass (legoESM "
                     "departure): mass to round-off "
                     "(docs/speedy_dycore.md)"),
# DRIVER_ROWS:
    ("hydrostatic", "speedy", "gaussian"):
        (_G + "speedy_pe.SpeedyPrimitiveEquationModel", ""),
# CASE_FAMILIES:
    "speedy": {"sw": frozenset(), "cosine_bell": frozenset(),
               "pe": frozenset({_G + "speedy_pe.SpeedyPrimitiveEquationModel|"}),
               "transport": frozenset(), "nh": frozenset()},
```

`scripts/matrix/conservation_probes.py`:

```python
def probe_pe_speedy(n_steps=20, dt=2400.0):
    from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import isothermal_rest_state_spectral
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    s = sp.speedy_rest_state(grid, sigma)
    noise = isothermal_rest_state_spectral(grid, sigma, T_init=0.0,
                                           perturbation_amplitude=0.1)
    state = to_run_precision(s._replace(T_hat=s.T_hat.replace(
        data=s.T_hat.data + noise.T_hat.data)))
    model = sp.SpeedyPrimitiveEquationModel(grid, sigma)

    def diags(st):
        return (sp.speedy_global_mass(st, grid, model.config),
                sp.speedy_total_energy(st, grid, sigma, model.config))

    return integrate("pe_speedy",
                     evolving=lambda st: (st.vor_hat, st.div_hat, st.T_hat, st.lnps_hat),
                     model=model, variant="T30L8", state=state, diags=diags,
                     n_steps=n_steps, dt=dt, energy_diagnostic="proxy",
                     notes="SPEEDY rest atmosphere + 0.1 K noise, T30L8 96x48")
```

Measured with the #2750 harness (`integrate` from the branch), with the
then-default integrated n = 0 tendency. These numbers are superseded: the
default's mass on this deck is now 2.9e-15. Since the energy
and momentum closure (2026-12-26) the gate holds both to the plain target, mass
1e-12 and energy 1e-13, and measures 1.4e-15 and 1.0e-15 (exact: `c_p T + K + phi_s p_s` under a top at zero
pressure). The earlier measurement and its budget, for the record:
- solver: `...speedy_pe.SpeedyPrimitiveEquationModel`
- variant: `T30L8 cfg=7db0ab6f33` (measured at 074f1e6f42+; the digest moves with any code change)
- mass_rel_max 1.181e-9, energy_rel_max 6.786e-10
- liveness true, fixer scan clean
- mass0 5.267026605959354e18, energy0 1.3279854979770653e24

`budgets.json`: treated like ICON-NH (user decision 2026-12-01). The mass is
time-scheme limited (dt^2 evidence above), so the entry gets a
scheme-specific budget of measured x 1.25, marked pending improvement:

```json
"pe_speedy": {
  "kind": "target",
  "pending_improvement": true,
  "mass_rel_max": 1.5e-09,
  "energy_rel_max": 8.5e-10,
  "energy_diagnostic": "proxy",
  "source_sink": "Scheme-specific budget, PENDING IMPROVEMENT (mass above the 1e-12 target; the pressure time scheme is kept by decision). SPEEDY T30L8 legoESM default (n=0 ln p_s tendency kept), probe T30L8 rest + 0.1 K, 20 x 2400 s: measured max |dM/M| 1.181e-9 (x1.25 -> 1.5e-9), max |dE/E| 6.79e-10 (x1.25 -> 8.5e-10). Mass attribution (scripts/validate/speedy_mass_budget_terms.py): spatial residual ~1e-19; semi-implicit time-level mixing of the continuity up to 1.05e-9 per step; exp map of the ln p_s increment 0.7-3e-10; RAW 1e-11; O(dt^2): 1.18e-9 / 2.78e-10 / 6.82e-11 at dt 2400 / 1200 / 600 s. Energy: not diffusion (8.5e-10 without it) nor RAW (8.6e-10 without either): SPEEDY's non-energy-conserving T/vertical scheme plus leapfrog (proxy diagnostic)."
}
```

The #2750 freeze hashes `create_atmosphere_dycore`'s routing source, and
this branch adds a branch there.

## Oracle proposal (not run: needs the user's go-ahead)

A compiled speedy.f90 gives a term-by-term oracle (gfortran + netCDF-Fortran
in a throwaway prefix). Commands, from a scratch dir:

```
git clone --depth 1 https://github.com/samhatfield/speedy.f90 && cd speedy.f90
# needs gfortran and libnetcdff (e.g. conda create -p ./env -c conda-forge gfortran netcdf-fortran)
export NETCDF=$PWD/env && ./build.sh
./run.sh            # 1-day default; namelist.nml nsteps_out=1 for per-step output
```

The comparison would start from SPEEDY's rest state with orography and its
physics switched off. That needs a small patch (`get_physical_tendencies`
returning zero), so the oracle is dycore-only. Compare vor/div/T/ps after 1,
2 and 36 steps. Use `strat_diffusion_levels=None` to match speedy.f90.

## Open items

1. ~~Mass at the gate target (1e-12)~~: done, with n = 0 diagnosed from the mass (round-off, see Exact mass). The gate budget below needs re-measuring with the default before it is applied.
2. ERA5 initial conditions on the SPEEDY lane.
3. Tracer mass is exact only up to the dycore's air error (C1).
4. The Fortran oracle above (would also settle the speedy.f90 all-level
   del2, which the default does not follow).
