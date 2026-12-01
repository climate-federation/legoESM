# SPEEDY dynamical core (`speedy_pe.py`)

The hydrostatic dynamical core of SPEEDY (Molteni 2003, Clim. Dyn. 20:175;
Kucharski et al. 2013), re-implemented in pure JAX on legoESM's Gaussian-grid
spectral transforms. It is dry, fp64 and differentiable end to end.

- Code: `packages/atmosphere/legoesm/atmosphere/dynamics/gcm/speedy_pe.py`
- Driver row: `(hydrostatic, speedy, gaussian)` -> `speedy_primitive_equations`
- Matrix lane: `--grid speedy`
- Validation: `scripts/validate/speedy_dycore_validation.py`,
  `scripts/validate/speedy_mass_attribution.py`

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
| 2c | ModelDriver loop | factory-only + clear refusal OK | same | refused; open item |
| 2d | matrix HS start | SPEEDY rest + 1 K noise | same | (isothermal 300 K is SI-unstable for SPEEDY's Tref) |
| 2e | JW-family constants | legoESM (the case's) | same | HS keeps SPEEDY's |
| 2f | HS matrix mass gate | leave FAIL, report | same | superseded by the user decision below: HS now passes with the n = 0 tendency kept |
| 3 | leapfrog's two time levels | model keeps n-1, pure carry API for jit/AD | same | `step(state, dt)` keeps the filtered n-1 level; `speedy_startup` / `speedy_leapfrog_step` / `integrate_carry` are pure and scan/grad-friendly. |
| 4 | RAW filter | SPEEDY's sequential in-place form, not the shared textbook filter (HIGH) | agreed after reading v41 | `speedy_raw_filter`: `F(n)' = F(n) + wil rob (F(n-1) - 2F(n) + F(n+1))`, `F(n+1)' = F(n+1) - (1-wil) rob (F(n)' - 2F(n) + F(n+1))`; rob 0.05, wil 0.53 |
| 5 | stratospheric del2 levels | round 1: all levels (speedy.f90); round 2, with the evidence: top level | top level (v41) | top level. v41 (`hordif(1, ...)`) and v32 diffuse the top level only; speedy.f90 applies it to all 8. Measured: all levels erode the steady JW-family jet 27.3 -> 22.6 m/s in 10 days (u-error L2 2.24 vs 0.25 m/s). Default 1 (v41); `strat_diffusion_levels=None` selects speedy.f90. |
| 6 | constants | SPEEDY's | SPEEDY's | `constants.*_speedy` (R = 2/7 * 1004, g 9.81, a 6.371e6) |
| 7 | grid | add `n_lat` override | same | `create_gaussian_grid(..., n_lat=48)`: T30 on 96 x 48; default `None` is bit-identical |
| 8 | global-mean ln p_s tendency zeroed | keep, measure | keep | **superseded (user, 2026-12-01)**: kept by default, so mass is conserved; SPEEDY's zeroing is behind `speedy_mean_lnps_invariant` |
| 9 | tracers | refuse | refuse | dry only; tracers raise on every entry point |
| 10 | geopotential lapse-rate correction on m = 0 modes | keep, not in SI matrices | same | kept |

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
| `time_stepping.step_field_2d` (Williams filter) | `speedy_raw_filter` |
| `time_stepping.first_step` | `speedy_startup` |
| `prognostics.initialize_from_rest_state` | `speedy_rest_state` |
| spectral transforms, `uvspec`/`vdspec`/`grad`/`laplacian` | `legoesm.grids.gaussian` (reused, not ported) |

Gaps (not implemented):

- spectral tracer (humidity) transport with its `dmpd`/`qcorh` diffusion;
- the ModelDriver time loop (two-level restart, SPEEDY levels in
  `GridConfig`, physics `forcing_data`/`phys_state`). The factory builds the
  model; `ModelDriver` refuses `speedy` with a clear error;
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
- **Physics surface-pressure tendency:** SPEEDY physics returns none, so the
  `lnps` leaf of a physics tendency is not read.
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

- Vapour goes through the shared `legoesm.thermo.virtual_temperature`.
- Condensate covers every `legoesm.core.conservation.CONDENSATE_TRACERS`
  species the state carries.
- It enters the geopotential at level n-1, through a grid-space increment
  added to the spectral T (lapse-rate correction included). It also enters
  the `R (T_rho - Tref) grad ln p_s` term at level n.
- The thermodynamic equation, the semi-implicit reference and the diffusion
  keep T.

**Finding:** legoESM's `spectral_pe.py` has no virtual-temperature path; its
geopotential and pressure gradient use dry T. There was therefore nothing to
reuse there, and the shared `thermo.virtual_temperature` is used instead.
`spectral_pe` itself does not satisfy the rule (not changed here).

**Reachability:** the state's water species are read when present, but
`step()` / `speedy_startup` / `speedy_leapfrog_step` still refuse tracers,
because SPEEDY's humidity transport is not implemented yet. So the moist
path is exercised at the tendency level (`speedy_step_tendency`) only, until
the transport lands (open item 3).

Tests:
- A moist anomaly at equal T moves the divergence tendency exactly as the
  dry tendency of T_rho does (to transform round-off).
- The pressure-gradient change equals curl/div of `-R (T_rho - T) grad ln p_s`,
  and leaves the T and ln p_s tendencies untouched.
- With every water species equal to 0, the result is bitwise the dry one.
- Each of the first two tests fails when the moist path is reverted.
- `speedy_total_energy` is a dry diagnostic: c_p T + K + phis. The moist
  energy budget is not evaluated (open, with the transport).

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

## Conservation

| quantity | default (n = 0 kept) | faithful flag | attribution |
|---|---|---|---|
| mass, HS 30 d | -1.38e-7 | +2.683e-5 | faithful: **CONFIRMED** = the Jensen term of the fixed ln p_s mean (prediction 2.6830e-5); `scripts/validate/speedy_mass_attribution.py` |
| area-mean ln p_s, HS 30 d | -2.7e-5 | 0 (round-off) | the flag's invariant |
| mass, gate deck (20 steps, rest + 0.1 K) | 1.18e-9 | 3.11e-10 (Jensen prediction 3.11e-10) | see limits below |
| energy, gate deck (proxy) | 6.8e-10 | 7.5e-10 | not diffusion (8.5e-10 without it) and not the RAW filter (8.6e-10 without either; measured on the faithful arm): SPEEDY's T equation and vertical scheme are not energy-conserving (not the SB81 form), plus leapfrog |
| matrix quick | HS 1.38e-7, baroclinic 8.6e-9, steady 8.3e-9: all PASS | HS 2.68e-5 FAIL; baroclinic 5.6e-10, steady 3.5e-10 | |
| mass, HS 1200 d | not rerun | max 5.7e-5, end 3.8e-5 | |

**Why the default does not reach 1e-12 on the gate deck** (measured with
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
                     "tendency kept (mass-conserving continuity, legoESM "
                     "departure); ln p_s prognostic: mass to O(dt) "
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
    state = promote_fp64(s._replace(T_hat=s.T_hat.replace(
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

Measured with the #2750 harness (`integrate` from the branch), legoESM
default:
- solver: `...speedy_pe.SpeedyPrimitiveEquationModel`
- variant: `T30L8 cfg=ab7007eb55` (the digest moves with any code change)
- mass_rel_max 1.181e-9, energy_rel_max 6.786e-10
- liveness true, fixer scan clean
- mass0 5.267026605959354e18, energy0 1.3279854979770653e24

`budgets.json`: the entry cannot be `target` (mass 1.2e-9 > 1e-12, for the
reasons above). SPEEDY did not exist on 2026-12-01, so it cannot be
`legacy` either. It needs a maintainer decision.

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

1. The gate budget class for SPEEDY: mass 1.2e-9 on the deck, above target (structural limits are listed above).
2. The ModelDriver run loop for `speedy`.
3. Spectral humidity transport.
4. The Fortran oracle above (would also settle the speedy.f90 all-level
   del2, which the default does not follow).
