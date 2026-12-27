"""What friction takes from the flow warms the water, on every ocean core.

A weak sheared flow (1 mm/s) in uniform 0 degC water: density gradients, and so
exchanges with potential energy, are absent, and the water starts with no heat,
so the tiny warming is resolved to round-off.  One friction term is on at a
time, strong enough to remove a visible share of the flow in a few steps; the
kinetic plus surface energy it removes must be the heat the water gains.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean.budgets import compute_boussinesq_total_energy
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

pytestmark = pytest.mark.skipif(not jax.config.x64_enabled, reason="round-off budgets")

FIXERS_OFF = dict(eos="linear", use_conservation_fixer=False, fix_volume=False,
                  fix_heat=False, fix_salt=False)
NO_FRICTION = dict(A_h=0.0, B_h=0.0, A_v=0.0, K_v=0.0, bottom_drag_r=0.0)
N_STEPS, DT = 4, 600.0


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _shear(z):
    """No depth mean on a level floor, so no surface wave starts."""
    return 1e-3 * jnp.cos(2.0 * jnp.pi * z.z_full_ref / z.H_max)


def _noise(shape):
    return 1.0 + 0.3 * jnp.asarray(np.random.default_rng(0).standard_normal(shape))


def _mpas(z, **kw):
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from scripts.matrix.conservation_probes import probe_mesh
    g = probe_mesh(3)
    m = MPASOceanModel(g, z, MPASOceanConfig(**{**FIXERS_OFF, **NO_FRICTION, **kw}))
    s = rest_state_mpas_ocean(g, z)
    u = (jnp.cos(g.latEdge) * jnp.cos(g.angleEdge) * _noise(g.latEdge.shape))[:, None] * _shear(z)
    return m, s._replace(u=s.u.replace(data=u)), g, "mpas", g.areaCell


def _latlon(z, **kw):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    g = create_latlon_grid(n_lat=36, radius=constants.R_earth, omega=constants.Omega)
    m = LatLonCGridOceanModel(g, z, LatLonCGridOceanConfig.from_flat(
        fix_eta_drift=False, **{**FIXERS_OFF, **NO_FRICTION, **kw}))
    s = rest_state_latlon_cgrid_ocean(g, z)
    cos_v = jnp.concatenate([jnp.zeros(1), 0.5 * (g.cos_lat[1:] + g.cos_lat[:-1]), jnp.zeros(1)])
    u = g.cos_lat[:, None] ** 2 * _noise((g.n_lat, g.n_lon))
    u = jnp.concatenate([u, u[:, :1]], axis=1)[..., None] * _shear(z)
    v = (cos_v[:, None] ** 2 * _noise((g.n_lat + 1, g.n_lon)))[..., None] * _shear(z)
    return m, s._replace(u=s.u.replace(data=u), v=s.v.replace(data=v)), g, "latlon", g.area


CASES = {
    "lateral": dict(A_h=5e6),
    "biharmonic": dict(B_h=2e17),
    "vertical-implicit": dict(A_v=5.0),
    "vertical-explicit": dict(A_v=5.0, implicit_vertical_mixing=False),
    "bottom-drag": dict(bottom_drag_r=0.05),
}


def _run(core, kw):
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s0, grid, kind, area = core(z, **kw)
    s0 = s0._replace(T=s0.T.replace(data=0.0 * s0.T.data),
                     S=s0.S.replace(data=0.0 * s0.S.data + 35.0))
    c = model.config
    eos = make_eos_fn(c.eos, c.eos_linear)

    def mechanical(s):
        e = compute_boussinesq_total_energy(
            s, z, grid_type=kind, grid=grid, eos_fn=eos, rho_0=float(c.rho_0),
            g_val=float(c.g), min_water_column_m=1.0)
        return e.KE + e.PE_surface

    def heat(s):
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
        q = jnp.sum(h * s.T.data, axis=-1)
        if getattr(s, "heat_residual", None) is not None:
            q = q + s.heat_residual.data
        return float(c.rho_0) * constants.c_sw * float(jnp.sum(q * s.land_mask.data * area))

    s = s0
    for _ in range(N_STEPS):
        s = model.step(s, DT)
    return mechanical(s0) - mechanical(s), heat(s) - heat(s0), mechanical(s0)


@pytest.mark.parametrize("friction", list(CASES))
@pytest.mark.parametrize("core", [_mpas, _latlon], ids=["mpas", "latlon"])
def test_kinetic_energy_lost_to_friction_is_heat_gained(core, friction):
    lost, gained, start = _run(core, CASES[friction])
    assert lost > 0.01 * start, "the friction term does too little to be tested"
    assert abs(gained - lost) < 1e-3 * lost, (gained / lost, lost / start)
