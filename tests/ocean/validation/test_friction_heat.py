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


def _cube(z, **kw):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.ocean.dynamics.ocean_model import OceanModel
    from legoesm.ocean.init import rest_state_ocean
    from legoesm.ocean.state import OceanConfig
    g = create_cubed_sphere(12, gnomonic="ed")
    kw = {**FIXERS_OFF, **NO_FRICTION, **kw}
    kw["hyperdiff_coeff"] = 10.0 * kw.pop("B_h")      # coarser cells
    kw.pop("implicit_vertical_mixing", None)      # always explicit here
    m = OceanModel(g, z, OceanConfig(**kw))
    s = rest_state_ocean(g, z)
    u = (jnp.cos(g.lat) * _noise(g.lat.shape))[..., None] * _shear(z)
    return m, s._replace(u=s.u.replace(data=u), v=s.v.replace(data=0.5 * u)), g, "cubed_sphere", g.area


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


CORES, IDS = [_cube, _mpas, _latlon], ["cube", "mpas", "latlon"]


@pytest.mark.parametrize("core", CORES, ids=IDS)
def test_rotation_does_no_work(core):
    """Without friction the flow keeps its energy: the cube's forward-Euler
    rotation of the shear added 0.5 % in these 40 minutes."""
    lost, _, start = _run(core, {})
    assert abs(lost) < 1e-5 * start, lost / start


@pytest.mark.parametrize("friction", list(CASES))
@pytest.mark.parametrize("core", CORES, ids=IDS)
def test_kinetic_energy_lost_to_friction_is_heat_gained(core, friction):
    lost, gained, start = _run(core, CASES[friction])
    assert lost > 2e-3 * start, "the friction term does too little to be tested"
    assert abs(gained - lost) < 1e-3 * lost, (gained / lost, lost / start)


@pytest.mark.parametrize("friction", [
    dict(A_h=1e4), dict(hyperdiff_coeff=1e15), dict(A_v=0.1),
    dict(eta_hyperdiff_coeff=2.5e18)], ids=["lateral", "hyperviscosity", "vertical", "surface"])
def test_spectral_ocean_heats_by_what_friction_removes(friction):
    """In the tendencies (its friction is part of them), over a sloping floor
    with a sheared flow and a sea-surface slope; the eta damping counts too."""
    from legoesm.grids.gaussian import (
        create_gaussian_grid, sh_analysis, sh_analysis_3d, sh_synthesis_3d, uv_from_vordiv_3d)
    from legoesm.ocean.dynamics import spectral_ocean_pe as sp
    from legoesm.ocean.state import SpectralOceanConfig
    g, z = create_gaussian_grid(21), create_ocean_z_star(8, H_max=4000.0)
    c = SpectralOceanConfig(eos="linear", A_h=0.0, A_v=0.0, K_v=0.0,
                            hyperdiff_coeff=0.0, eta_hyperdiff_coeff=0.0)
    lat, lon = g.lat2d, g.lon2d
    shear = 1e-6 * (0.3 + jnp.cos(jnp.pi * z.z_full_ref / z.H_max))
    s = sp.rest_state_spectral_ocean(g, z, land_lat_threshold=90.0)
    s = s._replace(
        H_bathy_hat=s.H_bathy_hat.replace(data=sh_analysis(
            g, 2000.0 * (1.0 + 0.4 * jnp.sin(2.0 * lat) * jnp.cos(lon)))),
        eta_hat=s.eta_hat.replace(data=sh_analysis(
            g, jnp.cos(4.0 * lon) * jnp.cos(lat) ** 4 * jnp.sin(lat))),
        vor_hat=s.vor_hat.replace(data=sh_analysis_3d(
            g, (jnp.sin(3.0 * lon) * jnp.cos(lat) ** 3)[..., None] * shear)),
        div_hat=s.div_hat.replace(data=sh_analysis_3d(
            g, (jnp.cos(2.0 * lon) * jnp.cos(lat) ** 2)[..., None] * 0.1 * shear)),
        T_hat=s.T_hat.replace(data=0.0 * s.T_hat.data))
    w = g.weights[:, None] / jnp.sum(g.weights) / g.n_lon
    # the surface energy of this uniform water, 0.2 % denser than rho_0
    g_eta = c.g * float(make_eos_fn(c.eos, c.eos_linear)(0.0, 35.0, 0.0)) / c.rho_0

    def mechanical_and_heat(s):
        eta, depth = (sh_synthesis_3d(g, q.data[:, None]).real[..., 0]
                      for q in (s.eta_hat, s.H_bathy_hat))
        h = compute_layer_thickness(eta, depth, z) * w[..., None]
        u, v = (q.real / g.cos_lat[:, None, None]
                for q in uv_from_vordiv_3d(g, s.vor_hat.data, s.div_hat.data))
        return (jnp.sum(0.5 * h * (u ** 2 + v ** 2)) + 0.5 * g_eta * jnp.sum(w * eta ** 2),
                constants.c_sw * jnp.sum(h * sh_synthesis_3d(g, s.T_hat.data).real))

    def rate(config):
        return jax.jvp(mechanical_and_heat, (s,),
                       (sp.spectral_ocean_tendencies(s, g, z, config),))[1]

    lost = rate(c)[0] - rate(c._replace(**friction))[0]
    gained = rate(c._replace(**friction))[1]
    assert lost > 0.0
    assert abs(gained - lost) < 1e-6 * lost, gained / lost
    assert abs(rate(c._replace(frictional_heating=False, **friction))[1]) < 1e-9 * lost
