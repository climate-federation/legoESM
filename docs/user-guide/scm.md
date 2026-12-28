# Single-Column Model (SCM)

The legoESM Single-Column Model is a **dycore-free** driver that
exercises the full atmospheric physics pipeline on a single
`(lat, lon)` column. It is the canonical tool for:

- parameterization integration tests,
- stability and timestep sweeps,
- idealized process studies (RCE, GABLS, BOMEX-style cases),
- swap-matrix experiments that cross every parameterization with
  every time integrator.

Issue: [#277](https://github.com/climate-federation/legoESM/issues/277).

Source: `packages/atmosphere/legoesm/atmosphere/forcing/scm/scm.py` (`SingleColumnModel`).
Demo:   `scripts/matrix/run_scm_test_matrix.py rce` (per-case modules under `scripts/matrix/scm/`).

## Why an SCM?

The SCM reuses the canonical hydrostatic physics factory
(`legoesm.atmosphere.physics.combined.make_physics`) — so a scheme
runs here with the same code as in the full 3-D model (the few that need
more are listed below). There is no horizontal advection, no
pressure-gradient force, and no Coriolis: only column tendencies from
radiation, convection, turbulence, microphysics, and gravity-wave
drag, advanced by the chosen time integrator.

This lets you isolate column physics from dycore behaviour. A
parameterization bug that manifests on the cubed-sphere is almost
always reproducible in the SCM in a few seconds.

## Quick start

```bash
# 50-day tropical RCE with gray rad + Louis BL + Kessler + simple convection
JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu .venv/bin/python scripts/matrix/run_scm_test_matrix.py rce --days 50
```

The case prints the final lowest-level and top-level temperatures and
reports `[FAIL]` if the final temperature is non-finite, the lowest-level
temperature leaves 240–320 K, the top-level temperature leaves 150–270 K, or
`q_v` goes below −1e-8 (`scripts/matrix/scm/rce.py`). The defaults are
`--days 20`, `--dt 600`, `--nlev 30`, `--T-sfc 300`.

## API

```python
import jax.numpy as jnp
from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
from legoesm.atmosphere.physics import (
    PhysicsConfig, RadiationConfig, TurbulenceConfig,
    ConvectionConfig, MicrophysicsConfig,
)

cfg = PhysicsConfig(
    radiation=RadiationConfig(scheme="gray"),
    turbulence=TurbulenceConfig(scheme="louis"),
    convection=ConvectionConfig(scheme="mass_flux"),
    microphysics=MicrophysicsConfig(scheme="kessler"),
)

scm = SingleColumnModel.create(
    physics_config=cfg,
    nlev=40,
    dt=300.0,
    latitude_deg=0.0,
    T_profile=jnp.linspace(220.0, 295.0, 40),
    q_v_profile=1.8e-2 * jnp.exp(-jnp.linspace(0, 10, 40)),
    time_integrator="forward_euler",   # rk2/rk4/ab2 refuse mass_flux (see below)
)

final_state, history = scm.run(nsteps=288, save_every=12)
```

Another microphysics is one word, `MicrophysicsConfig(scheme="p3")`
([which one?](choosing_options.md#4-which-microphysics)). Four need more:

| Scheme | Also give |
|---|---|
| `thompson` | `JAX_ENABLE_X64=1` |
| `thompson_aerosol` | `JAX_ENABLE_X64=1` and a vertical wind [m/s, up], `SingleColumnModel.create(..., forcing=SCMForcing(subsidence_w=lambda t: w))` with `w` of shape `(nlev,)`. The aerosol numbers start from WRF's profiles; give your own with `number_profiles=...` ([ice_nuclei_seeding.md](ice_nuclei_seeding.md)) |
| `morrison` | `MicrophysicsConfig(scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000"))`: the default rain formation needs CLUBB's cloud variability, which only the MPAS lane supplies |
| `ifs_cloudsc` | not in the single column; it needs the MPAS lane |

## Time integrators

The SCM ships with four integrators registered in
`legoesm.atmosphere.forcing.scm.scm.TIME_INTEGRATORS` (stage weights shared
with the ocean SCM through `legoesm.core.column_stepping`):

| Name | Order | Notes |
|---|---|---|
| `forward_euler` | 1 | Default. Compatible with every scheme. |
| `rk2`           | 2 | Heun's method. PhysicsState carry advanced once per outer step. |
| `rk4`           | 4 | Classical RK4. Carry advanced from stage-1 only. |
| `ab2`           | 2 | Adams–Bashforth 2. The first step falls back to forward Euler; later steps use the per-instance previous tendency. |

Custom integrators can be registered with
`register_time_integrator(name, step_fn)`.

`SingleColumnModel.create` rejects integrator/physics combinations
that would silently lie about the order. `rk2`, `rk4` and `ab2` raise
`ValueError` for physics with a prognostic carry or explicit time
dependence: turbulence `tke`, `mynn25`, `clubb_lite`, `clubb`, `edmf`,
`ysu`; convection `mass_flux`, `edmf`, `zhang_mcfarlane`, `tiedtke`,
`bechtold`, `emanuel`, or any active convection (not `none`) with `update_interval_steps != 1`;
gravity-wave drag `prognostic_spectral`; radiation with `diurnal_cycle=True`.
Those run with `forward_euler` only. `microphysics_substeps > 1` also
requires `forward_euler`.

## Swap matrix

The swap-matrix tests in `tests/atmosphere/hydrostatic/unit/test_scm.py`
(added in commit `36b87553` "SCM swap matrix: every parameterization × every
integrator") swap the time integrator and each physics scheme through
`PhysicsConfig`. Run them to check that a new scheme does not break the SCM.

## Behaviour notes

- Tracer species introduced by physics tendencies (`q_c`, `q_r`,
  `q_i`, …) are materialised from zero — the SCM never silently drops
  a tracer that a microphysics scheme emits.
- No positivity clipping is applied at the integrator level. Schemes
  that need positive mixing ratios must enforce that themselves;
  clipping at integrator-level hides instability and breaks AD
  smoothness.
- The SCM grid is `(1, 1)` so column reshapes give `ncol = 1`. All
  shapes are `(face=1, x=1, y=1, level=nlev)` to match the canonical
  `_DIMS_3D` convention.

## See also

- [docs/user-guide/amip.md](amip.md) — full 3-D AMIP driver.
- [docs/science/ml_physics_parameterization.md](../science/ml_physics_parameterization.md)
  — joint ML/physics workflows.
- `scripts/matrix/run_scm_test_matrix.py rce` — RCE demo and sanity test.
- `scripts/matrix/run_scm_test_matrix.py {gabls1,ekman,wangara}` — stable, neutral, and convective BL benchmarks.
- `scripts/matrix/run_scm_test_matrix.py oracle` — regenerate jax_scm reference NetCDFs (needs `.venv-jax-scm`).
