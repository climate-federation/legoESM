"""The lat-lon C-grid dycore advances tracers through the RK step as layer
mass Q = dp*q, so the step conserves sum(q dp) (``tracer_mass_weighted_rk``,
default True).  The legacy mixing-ratio update (False) combines q and p_s
separately across the SSP-RK3 stages and creates or destroys tracer mass at
second order in dt; on the coupled slab deck at fp64 it created 2.5e-6 of a
day's precipitation (the whole atmosphere residual).

KNOWN DIFFERENCE vs the legacy form, measured on the fixture below (12x24,
8 levels, dt 600 s, polar filter on, 4 steps), pinned per case: the legacy
update changes the tracer mass by 9e-10 to 3e-8, the mass-weighted one by 3e-14.
"""
import numpy as np
import pytest

import jax
import jax.numpy as jnp

from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    CGridLatLonPrimitiveEquationConfig, CGridLatLonPrimitiveEquationModel,
    hydrostatic_to_cgrid)

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "_pf_tracer_mass",
    Path(__file__).with_name("test_latlon_polar_filter_tracer_mass.py"))
_pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pf)
DT, RES, _coords, _tracer_mass = _pf.DT, _pf.RES, _pf._coords, _pf._tracer_mass
fp64 = _pf.fp64

# Re-measured 2026-12-29 after four intended changes of the flow: conservative
# vertical transport of sigma tracers (#2721: the mass-weighted update now
# conserves to 3e-14 there, before 4e-10), no work by the vorticity term on the
# pole rows (#2705, 4e-4 relative), water in the buoyancy (#2756, the gaps
# grew by 21 to 31 %), the halo across the pole (#3336, up to 5e-3).

# relative change of each tracer's mass over the 4 steps, legacy update
_MASS = {
    ("sigma", False): {"q_v": -2.5888383022084498e-08, "q_c": -8.735235291092628e-10},
    ("hybrid", False): {"q_v": -2.6032494296562712e-08, "q_c": -8.63313050509853e-10},
}
# max |q_mass_weighted - q_legacy| / max |q_legacy| after the 4 steps
_GAP = {
    "sigma": {"q_v": 6.227236245020952e-07, "q_c": 9.068847786211676e-07},
    "hybrid": {"q_v": 1.4593635786880728e-06, "q_c": 2.129907722159618e-06},
}


def _run(coord, mass_weighted, form="legacy"):
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_init_latlon)
    from legoesm.grids.factory import create_grid
    g = create_grid("latlon", RES)
    s = _coords()[coord]
    nat = hydrostatic_to_cgrid(held_suarez_init_latlon(g, s, T_init=280.0), g)
    lat, lon = jnp.asarray(g.lat2d), jnp.asarray(g.lon2d)
    wave = jnp.sin(lat) ** 4 * jnp.cos(9.0 * lon)
    nat = nat._replace(
        p_s=nat.p_s + 800.0 * wave, u=nat.u + 5.0,
        tracers={"q_v": 5e-3 * (1.0 + 0.5 * wave)[..., None]
                 * jnp.ones_like(nat.T),
                 "q_c": 1e-4 * (1.0 + 0.5 * jnp.sin(11.0 * lon))[..., None]
                 * jnp.ones_like(nat.T)})
    # pins measured on the legacy form (the model default since 2026-11-28 is
    # Arakawa-Suarez, which changes the flow and hence every pin)
    cfg = CGridLatLonPrimitiveEquationConfig(
        use_polar_filter=True, tracer_mass_weighted_rk=mass_weighted,
        vertical_form=form)
    model = CGridLatLonPrimitiveEquationModel(g, s, cfg, dt=DT)
    area = jnp.asarray(g.area)
    m0 = _tracer_mass(nat, s, area)
    for _ in range(4):
        nat = model.step(nat, DT)
    m1 = _tracer_mass(nat, s, area)
    return nat, {k: (m1[k] - m0[k]) / m0[k] for k in m0}


@pytest.mark.parametrize("coord", ["hybrid", "sigma"])
def test_mass_weighted_rk_conserves_tracer_mass(coord, fp64):
    _, rel = _run(coord, True)
    for k, v in rel.items():
        assert abs(v) <= 1e-12, (k, v)          # measured 3.4e-14


@pytest.mark.parametrize("coord, mw", sorted(_MASS))
def test_tracer_mass_change_is_the_recorded_one(coord, mw, fp64):
    _, rel = _run(coord, mw)
    for k, v in rel.items():
        np.testing.assert_allclose(v, _MASS[(coord, mw)][k], rtol=1e-6,
                                   atol=1e-12, err_msg=k)


@pytest.mark.parametrize("coord", sorted(_GAP))
def test_gap_to_the_legacy_update_is_the_recorded_one(coord, fp64):
    a, _ = _run(coord, True)
    b, _ = _run(coord, False)
    for k in a.tracers:
        gap = float(jnp.max(jnp.abs(a.tracers[k] - b.tracers[k]))
                    / jnp.max(jnp.abs(b.tracers[k])))
        np.testing.assert_allclose(gap, _GAP[coord][k], rtol=1e-6,
                                   atol=1e-12, err_msg=k)


def test_gradient_through_the_mass_weighted_step_is_finite(fp64):
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_init_latlon)
    from legoesm.grids.factory import create_grid
    g = create_grid("latlon", RES)
    s = _coords()["hybrid"]
    nat = hydrostatic_to_cgrid(held_suarez_init_latlon(g, s, T_init=280.0), g)
    nat = nat._replace(tracers={"q_v": 5e-3 * jnp.ones_like(nat.T)})
    model = CGridLatLonPrimitiveEquationModel(
        g, s, CGridLatLonPrimitiveEquationConfig(use_polar_filter=True), dt=DT)

    def f(a):
        out = model.step(nat._replace(
            tracers={"q_v": nat.tracers["q_v"] * a}), DT)
        return jnp.sum(out.tracers["q_v"] * out.T)
    gr = jax.grad(f)(jnp.asarray(1.0))
    assert np.isfinite(float(gr)) and float(gr) != 0.0


def test_the_division_of_the_step_carries_the_water(fp64, monkeypatch):
    """A division 1e-3 too large must show in the water of the 4 steps, so the one
    without a GPU's bias (``core.precision.divide``) is the one that counts."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as core
    monkeypatch.setattr(core, "divide", lambda a, b: 1.001 * a / b)
    _, rel = _run("sigma", True)
    for k, v in rel.items():
        np.testing.assert_allclose(v, 1.001 ** 4 - 1.0, rtol=1e-2, err_msg=k)
