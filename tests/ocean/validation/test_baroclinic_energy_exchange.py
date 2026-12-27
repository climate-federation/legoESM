"""Energy exchange of a 3 K wave in the ocean cores: 4 h of adjustment.

The gate's ocean probes start from horizontally uniform columns and bound the
energy drift of a small surface bump against the whole ocean's energy, which a
core that dissipated all of the wave would pass.  Here the density field drives
the flow and the budget is held against the energy EXCHANGED: what kinetic
plus potential energy lose must appear as heat (the cube routes its friction
heat; the other two have none), and heat and salt are exact.

What is left is the numerical mixing of the limited tracer transport.  Before
2026-12-26 a start state deeper than its coordinate lost 20-35 % on every core
(the pressure force is integrated on the coordinate's layers), the cube's
transport did not conserve heat (3.5e-6 of the content in 20 steps), and
first-order upwind in its vertical created 13 %.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean.budgets import compute_boussinesq_total_energy
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star

pytestmark = pytest.mark.skipif(not jax.config.x64_enabled, reason="round-off budgets")

FIXERS_OFF = dict(use_conservation_fixer=False, fix_volume=False, fix_heat=False,
                  fix_salt=False)
N_STEPS, DT = 24, 600.0


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _cube(z):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ocean.dynamics.ocean_model import OceanModel
    from legoesm.ocean.init import rest_state_ocean
    from legoesm.ocean.state import OceanConfig
    g = create_cubed_sphere(12, gnomonic="ed")
    m = OceanModel(g, z, OceanConfig(eos="linear", **FIXERS_OFF))
    return m, rest_state_ocean(g, z), g, "cubed_sphere", g.lat, g.lon, g.area


def _latlon(z):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    g = create_latlon_grid(n_lat=36, radius=constants.R_earth, omega=constants.Omega)
    m = LatLonCGridOceanModel(g, z, LatLonCGridOceanConfig.from_flat(
        eos="linear", fix_eta_drift=False, **FIXERS_OFF))
    lat, lon = jnp.meshgrid(g.lat, g.lon, indexing="ij")
    return m, rest_state_latlon_cgrid_ocean(g, z), g, "latlon", lat, lon, g.area


def _mpas(z, **advection):
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from scripts.matrix.conservation_probes import probe_mesh
    g = probe_mesh(3)
    m = MPASOceanModel(g, z, MPASOceanConfig(
        eos="linear", **advection, **FIXERS_OFF))
    return m, rest_state_mpas_ocean(g, z), g, "mpas", g.latCell, g.lonCell, g.areaCell


def _mpas_tvd(z):
    return _mpas(z, tracer_advection="tvd")


# Created (+) or lost energy over energy exchanged, measured -0.005, +0.009,
# +0.006, +0.162.  KNOWN: the MPAS ocean's
# default transport is first-order upwind, whose vertical mixing raises the
# potential energy; its limit records the size, "tvd" is the closed form.
@pytest.mark.parametrize("core,limit", [
    (_cube, 0.01), (_latlon, 0.012), (_mpas_tvd, 0.01), (_mpas, 0.18)],
    ids=["cube", "latlon", "mpas-tvd", "mpas-default"])
def test_energy_exchange_heat_and_salt(core, limit):
    z = create_ocean_z_star(8, H_max=4000.0)
    model, s0, grid, kind, lat, lon, area = core(z)
    wave_T = 3.0 * jnp.cos(3.0 * lat) * jnp.cos(2.0 * lon)
    wave_S = 0.6 * jnp.sin(2.0 * lon) * jnp.cos(lat)
    s0 = s0._replace(T=s0.T.replace(data=s0.T.data + wave_T[..., None]),
                     S=s0.S.replace(data=s0.S.data + wave_S[..., None]))
    c = model.config
    rho_0, eos = float(c.rho_0), make_eos_fn(c.eos, c.eos_linear)

    def content(s, q):
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
        return float(jnp.sum(q * h * (s.land_mask.data * area)[..., None]))

    def energy(s):
        return compute_boussinesq_total_energy(
            s, z, grid_type=kind, grid=grid, eos_fn=eos, rho_0=rho_0,
            g_val=float(c.g), min_water_column_m=1.0)
    s = s0
    for _ in range(N_STEPS):
        s = model.step(s, DT)
    e0, e1 = energy(s0), energy(s)
    exchanged = e0.PE_interior - e1.PE_interior
    heat = rho_0 * constants.c_sw * (content(s, s.T.data) - content(s0, s0.T.data))
    assert exchanged / float(jnp.sum(area)) > 3e3                    # J/m2: it acts
    assert abs(content(s, s.S.data) / content(s0, s0.S.data) - 1.0) < 1e-14
    assert heat > -1e-3 * exchanged
    assert abs(e1.total - e0.total + heat) < limit * exchanged
