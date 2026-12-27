"""Lateral mixing schemes move heat and salt between cells, and take the
potential energy they release (flattened fronts) into the water as heat.

Before 2026-12-27 their fluxes ignored the layer thickness on lat-lon (46 W/m2
global mean over a 2000-4000 m random floor on z*) and crossed the coast on the
cube (0.6 W/m2), the cores' own ``K_h`` / ``K_bih`` ignored it on cut cells (MPAS
0.05 W/m2), and the released energy vanished on every core.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean.budgets import compute_boussinesq_total_energy
from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import latlon_cgrid_ocean_baroclinic_tendencies
from legoesm.ocean.dynamics.ocean_pe_mpas import mpas_ocean_baroclinic_tendencies
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.physics.combined import OceanPhysicsConfig, make_ocean_physics
from legoesm.ocean.physics.lateral_mixing.config import (
    BiharmonicConfig,
    GMRediConfig,
    HarmonicConfig,
    LateralMixingConfig,
)
from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
    gm_redi_tracer_tendency_latlon,
)
from legoesm.ocean.physics.lateral_mixing.gm_redi_mpas import gm_redi_tracer_tendency_mpas
from legoesm.ocean.physics.lateral_mixing.mle import MLEConfig
from legoesm.ocean.physics.lateral_mixing.mle_mpas import mle_tracer_tendency_mpas
from legoesm.ocean.physics.vertical_mixing.config import VerticalMixingConfig
from legoesm.ocean.vertical import (
    compute_centroid_depth,
    compute_layer_thickness,
    create_ocean_z_star,
    create_partial_cell_coordinate,
)
from tests.ocean.validation.test_baroclinic_energy_exchange import _cube, _latlon, _mpas

pytestmark = pytest.mark.skipif(not jax.config.x64_enabled, reason="round-off budgets")

GM = GMRediConfig(kappa_GM=1000.0, kappa_Redi=700.0)


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


_CORE = {"cube": _cube, "mpas": _mpas, "latlon": _latlon}


def _physics(**lateral_or_mle):
    cfg = dict(vertical_mixing=VerticalMixingConfig(scheme="none"),
               lateral_mixing=LateralMixingConfig(scheme="none"))
    return OceanPhysicsConfig(**{**cfg, **lateral_or_mle})


def _lateral(scheme, **kw):
    return _physics(lateral_mixing=LateralMixingConfig(scheme=scheme, **kw))


CUBE = {
    "harmonic": _lateral("harmonic", harmonic=HarmonicConfig(A_h=0.0, K_h=1000.0)),
    "biharmonic": _lateral("biharmonic", biharmonic=BiharmonicConfig(
        B_h_momentum=0.0, B_h_tracer=1e15)),
    "biharmonic-compact": _lateral("biharmonic", biharmonic=BiharmonicConfig(
        B_h_momentum=0.0, B_h_tracer=1e14, compact_outer=True)),
    "gm": _lateral("gm_redi", gm_redi=GM)}


def _tendency(kind, scheme, s, g, z):
    """dT/dt, dS/dt of one scheme."""
    T, S, eta, H, wet = (x.data for x in (s.T, s.S, s.eta, s.H_bathy, s.land_mask))
    if kind == "cube":
        t = make_ocean_physics(CUBE[scheme])(s, g, z, dt=600.0)
        return t.dT_dt.data, t.dS_dt.data
    if scheme in ("K_h", "K_bih"):                       # the core's own
        c = _CORE[kind](z, **{scheme: 1e3 if scheme == "K_h" else 1e14})[0].config
        t = (mpas_ocean_baroclinic_tendencies if kind == "mpas"
             else latlon_cgrid_ocean_baroclinic_tendencies)(s, g, z, c)
        return t.dT_dt.data, t.dS_dt.data
    if kind == "mpas":
        if scheme == "mle":
            return mle_tracer_tendency_mpas(T, S, eta, H, g, z, MLEConfig(), mask=wet)
        return gm_redi_tracer_tendency_mpas(
            T, S, eta, H, g, z, GM._replace(slope_scheme="centered"),
            mask=wet, min_water_column_m=1.0)
    if scheme == "mle":
        t = make_ocean_physics(_physics(mle=MLEConfig()))(s, g, z)
        return t.dT_dt.data, t.dS_dt.data
    return gm_redi_tracer_tendency_latlon(
        T, S, eta, H, g, z, GM._replace(slope_scheme=scheme), mask=wet,
        u_mask=s.u_mask.data, v_mask=s.v_mask.data)


@pytest.mark.parametrize("floor", ["zstar", "cut"])
@pytest.mark.parametrize("kind,scheme", [
    *(("cube", x) for x in CUBE), ("mpas", "centered"), ("mpas", "mle"),
    ("latlon", "centered"), ("latlon", "triads"), ("latlon", "mle"),
    ("mpas", "K_h"), ("mpas", "K_bih"), ("latlon", "K_h"), ("latlon", "K_bih")])
def test_lateral_mixing_conserves_heat_and_salt(kind, scheme, floor):
    """Random water beside land, over an uneven floor: what the scheme moves
    adds up to zero."""
    from legoesm.ocean.bathymetry import snap_partial_cells
    from legoesm.ocean.init_latlon_cgrid import replace_land_mask
    z = create_ocean_z_star(8, H_max=4000.0)
    _, s, g, _, lat, lon, area = _CORE[kind](z)
    r = np.random.default_rng(1)
    H = 4000.0 * (1.0 - 0.5 * r.random(lat.shape))
    H = jnp.asarray(np.asarray(snap_partial_cells(H.ravel(), z)).reshape(H.shape))
    if floor == "cut":
        z = create_partial_cell_coordinate(z, H)
    wet = jnp.where((jnp.abs(lon - 2.0) < 0.6) & (jnp.abs(lat) < 0.7), 0.0, 1.0)
    s = s._replace(eta=s.eta.replace(data=jnp.asarray(r.uniform(-1, 1, lat.shape)) * wet),
                   H_bathy=s.H_bathy.replace(data=H))
    s = (replace_land_mask(s, wet) if kind == "latlon"
         else s._replace(land_mask=s.land_mask.replace(data=wet)))
    h = compute_layer_thickness(s.eta.data, H, z) * wet[..., None]
    warm = 5.0 + 20.0 * jnp.exp(-jnp.cumsum(h, axis=-1) / 800.0) * jnp.cos(lat)[..., None]
    noise = jnp.asarray(r.standard_normal((2, *h.shape)))
    s = s._replace(T=s.T.replace(data=jnp.where(h > 0, warm + 0.3 * noise[0], 0.0)),
                   S=s.S.replace(data=jnp.where(h > 0, 35.0 + 0.1 * noise[1], 0.0)))
    for rate in _tendency(kind, scheme, s, g, z):
        moved = area[..., None] * h * rate
        assert float(jnp.sum(jnp.abs(moved))) > 0.0
        assert abs(float(jnp.sum(moved) / jnp.sum(jnp.abs(moved)))) < 1e-13


def _with(kind, model, scheme):
    c = model.config
    if kind == "cube":
        return c._replace(physics=CUBE["gm"])
    if scheme == "mle":
        return (c._replace(mle=MLEConfig()) if kind == "mpas"
                else c._replace(physics=_physics(mle=MLEConfig())))
    return c._replace(gm_redi=GM._replace(slope_scheme=scheme))


@pytest.mark.parametrize("kind,scheme", [
    ("cube", "gm"), ("mpas", "centered"), ("mpas", "mle"), ("latlon", "centered"),
    ("latlon", "triads"), ("latlon", "mle"), ("latlon", "implicit-K33")])
def test_energy_released_by_eddies_warms_the_water(kind, scheme):
    """What a scheme adds to two steps of a warm-pool ocean: the potential energy
    it takes from the fronts is the heat it gives (measured: 0.0015 at most)."""
    z = create_ocean_z_star(12, H_max=4000.0)
    model, s0, g, _, lat, _, area = _CORE[kind](z)
    c = model.config
    kind_name = {"cube": "cubed_sphere"}.get(kind, kind)
    depth = compute_centroid_depth(0.0 * lat, s0.H_bathy.data, z)
    T = 2.0 + (14.0 + 6.0 * jnp.cos(4 * lat)[..., None]) * jnp.exp(
        -jnp.maximum(depth - 150.0, 0.0) / 1000.0)
    s0 = s0._replace(T=s0.T.replace(data=T), S=s0.S.replace(data=0.0 * T + 35.0))

    def potential_and_heat(config):
        m, s = type(model)(g, z, config), s0
        for _ in range(2):
            s = m.step(s, 60.0)
        e = compute_boussinesq_total_energy(
            s, z, grid_type=kind_name, grid=g, eos_fn=make_eos_fn(c.eos, c.eos_linear),
            rho_0=float(c.rho_0), g_val=float(c.g), min_water_column_m=1.0)
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
        q = jnp.sum(h * s.T.data, axis=-1) + s.heat_residual.data
        return np.array([e.PE_interior + e.PE_surface,
                         c.rho_0 * constants.c_sw * jnp.sum(q * s.land_mask.data * area)], dtype=float)

    with_eddies = _with(kind, model, "triads" if scheme == "implicit-K33" else scheme)
    if scheme == "implicit-K33":
        with_eddies = with_eddies._replace(
            gm_redi=with_eddies.gm_redi._replace(implicit_K33=True))
    lifted, warmed = potential_and_heat(with_eddies) - potential_and_heat(c)
    assert lifted < -1e13                                # J, 120 s
    print(f"eddies: {kind} {scheme} heat gained / energy released - 1 =", -warmed / lifted - 1.0)
    assert warmed == pytest.approx(-lifted, rel=3e-3)


def test_on_even_layers_the_operators_are_the_plain_laplacians():
    """Accuracy, not only closure: the old stencils inside a cube panel, and on
    the whole lat-lon grid with its coasts."""
    from legoesm.core.operators_3d import content_diffusion_3d
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.latlon import create_latlon_geometry
    from legoesm.ocean.dynamics.latlon_cgrid_operators import (
        content_diffusion_cgrid, laplacian_cgrid)
    from legoesm.ocean.physics.mixing import laplacian_viscosity_3d
    rng = np.random.default_rng(3)
    g = create_cubed_sphere(12)
    q = jnp.asarray(rng.random((6, 12, 12, 3)))
    new = content_diffusion_3d(q, 1e3, 7.0 + 0.0 * q, g)
    old = laplacian_viscosity_3d(q, g, 1e3)
    inner = (slice(None), slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(new[inner], old[inner], atol=1e-13 * float(jnp.max(jnp.abs(old))))
    g = create_latlon_geometry(24, 48)
    q = jnp.asarray(rng.random((24, 48, 3)))
    wet = jnp.asarray((rng.random((24, 48)) > 0.2) * 1.0)
    old = laplacian_cgrid(q, g, mask=wet)
    new = content_diffusion_cgrid(q, 7.0 * wet[..., None] + 0.0 * q, g) * wet[..., None]
    np.testing.assert_allclose(new, old, atol=1e-13 * float(jnp.max(jnp.abs(old))))
