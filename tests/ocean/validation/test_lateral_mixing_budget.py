"""Lateral mixing schemes move heat and salt between cells, and take the
potential energy they release (flattened fronts) into the water as heat.

Before 2026-12-27 their fluxes ignored the layer thickness on lat-lon (46 W/m2
global mean over a 2000-4000 m random floor on z*) and crossed the coast on the
cube (0.6 W/m2), the cores' own ``K_h`` / ``K_bih`` ignored it on cut cells (MPAS
0.05 W/m2), and the released energy vanished on every core.
"""

from __future__ import annotations

from types import SimpleNamespace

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
REL = 1e-4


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
    ("latlon", "centered"), ("latlon", "triads"), ("latlon", "nemo_iso_lap"),
    ("latlon", "mle"),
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
    rates = _tendency(kind, scheme, s, g, z)
    for rate in rates:
        moved = area[..., None] * h * rate
        assert float(jnp.sum(jnp.abs(moved))) > 0.0
        assert abs(float(jnp.sum(moved) / jnp.sum(jnp.abs(moved)))) < 1e-13
    # what is stored in land and rock changes nothing
    stored = s._replace(T=s.T.replace(data=jnp.where(h > 0, s.T.data, 9.0)),
                        S=s.S.replace(data=jnp.where(h > 0, s.S.data, 20.0)))
    for name, a, b in zip("TS", rates, _tendency(kind, scheme, stored, g, z)):
        gross = float(jnp.sum(jnp.abs(area[..., None] * h * a)))
        off = float(jnp.sum(jnp.abs(area[..., None] * h * (b - a)))) / gross
        print(f"stored: {kind} {scheme} {floor} {name} {off:.1e}")
        assert off < 1e-12


def _warm_pool(depth, lat):
    return 2.0 + (14.0 + 6.0 * jnp.cos(4 * lat)[..., None]) * jnp.exp(
        -jnp.maximum(depth - 150.0, 0.0) / 1000.0)


@pytest.mark.parametrize("kind,scheme", [("cube", "harmonic"), ("cube", "gm"),
                                         ("latlon", "centered"), ("latlon", "nemo_iso_lap")])
def test_budget_holds_beside_a_column_at_the_depth_floor(kind, scheme):
    """A shallow bank whose column the core holds at ``min_water_column_m``: the
    schemes exchange the contents of the core's layers, not of thinner ones."""
    z = create_ocean_z_star(12, H_max=4000.0)
    model, s, g, _, lat, lon, area = _CORE[kind](z)
    bank = jnp.exp(-((lat - 0.6) / 0.3) ** 2) * jnp.cos(lon) ** 2
    H = 4000.0 - 3900.0 * bank
    assert float(jnp.min(H)) < 200.0
    T = _warm_pool(compute_centroid_depth(0.0 * lat, 0.0 * lat + 4000.0, z), lat)
    s = s._replace(H_bathy=s.H_bathy.replace(data=H), T=s.T.replace(data=T))
    wet = area * s.land_mask.data

    def heat_gain(config):
        config = config._replace(min_water_column_m=300.0)
        new = type(model)(g, z, config).step(s, 60.0)
        h0, h1 = (compute_layer_thickness(x.eta.data, H, z, min_water_column_m=300.0)
                  for x in (s, new))
        return h1 * new.T.data - h0 * T, new.heat_residual.data
    (dq1, r1), (dq0, r0) = heat_gain(_with(kind, model, scheme)), heat_gain(model.config)
    moved = wet[..., None] * (dq1 - dq0)
    gain = float((jnp.sum(moved) + jnp.sum(wet * (r1 - r0))) / jnp.sum(jnp.abs(moved)))
    print(f"floor: {kind} {scheme} net/gross {gain:.1e}")
    assert abs(gain) < 2e-4          # the heat that lifted water; 7e-4 leaked before


def test_harmonic_diffusion_makes_no_new_extremes():
    """One warm cell on layers of uneven thickness: no other cell cools below the
    water around it (averaged centred gradients cool the row beside a thin face)."""
    from legoesm.ocean.physics.lateral_mixing.harmonic import harmonic_lateral_mixing
    z = create_ocean_z_star(4, H_max=4000.0)
    _, s, g, *_ = _cube(z)
    n = s.T.data.shape[1]
    h = jnp.asarray(np.random.default_rng(2).uniform(10.0, 1000.0, s.T.data.shape))
    T = (0.0 * h).at[2, n // 2 + 1].set(1.0)
    out = harmonic_lateral_mixing(0 * T, 0 * T, T, 0 * T, 0 * T[..., 0] + 1.0, g,
                                  HarmonicConfig(A_h=0.0, K_h=1000.0), h=h)
    assert float(jnp.min(jnp.where(T == 0.0, out.dT_dt, 0.0))) == 0.0


def _with(kind, model, scheme):
    c = model.config
    if kind == "cube":
        return c._replace(physics=CUBE[scheme])
    if scheme in ("K_h", "K_bih"):
        # MPAS: 1e15 lifts 1.5e12 J, 1e4 times the round-off of the two totals
        return c._replace(**{scheme: 1e3 if scheme == "K_h" else
                             1e16 if kind == "mpas" else 1e15})
    if scheme == "mle":
        return (c._replace(mle=MLEConfig()) if kind == "mpas"
                else c._replace(physics=_physics(mle=MLEConfig())))
    return c._replace(gm_redi=GM._replace(slope_scheme=scheme))


@pytest.mark.parametrize("floor", ["flat", "sloping"])
@pytest.mark.parametrize("kind,scheme", [
    ("cube", "gm"), ("cube", "harmonic"), ("mpas", "centered"), ("mpas", "mle"),
    ("mpas", "K_h"), ("mpas", "K_bih"), ("latlon", "centered"), ("latlon", "triads"),
    ("mpas", "implicit-K33"), ("mpas", "explicit-K_v"),
    ("latlon", "mle"), ("latlon", "K_h"), ("latlon", "K_bih"), ("latlon", "implicit-K33"),
    ("latlon", "nemo_iso_lap"), ("cube", "biharmonic")])
def test_energy_released_by_lateral_mixing_warms_the_water(kind, scheme, floor):
    """What a scheme adds to two steps of a warm-pool ocean: the potential energy
    it takes from the fronts is the heat it gives.  Along levels that follow a
    1200-2800 m floor any lateral mixing lifts or lowers water."""
    z = create_ocean_z_star(12, H_max=4000.0)
    model, s0, g, _, lat, lon, area = _CORE[kind](z)
    c = model.config
    if scheme == "explicit-K_v":
        c, scheme = c._replace(implicit_vertical_mixing=False), "centered"
        model = type(model)(g, z, c)
    kind_name = {"cube": "cubed_sphere"}.get(kind, kind)
    if floor == "sloping":
        H = 2000.0 * (1.0 + 0.4 * jnp.sin(2.0 * lat) * jnp.cos(lon))
        s0 = s0._replace(H_bathy=s0.H_bathy.replace(data=H))
    depth = compute_centroid_depth(0.0 * lat, s0.H_bathy.data, z)
    T = _warm_pool(depth, lat)
    s0 = s0._replace(T=s0.T.replace(data=T), S=s0.S.replace(data=0.0 * T + 35.0))

    h0 = compute_layer_thickness(s0.eta.data, s0.H_bathy.data, z, min_water_column_m=1.0)

    def potential_and_heat(config):
        m, s = type(model)(g, z, config), s0
        for _ in range(2):
            s = m.step(s, 60.0)
        e = compute_boussinesq_total_energy(
            s, z, grid_type=kind_name, grid=g, eos_fn=make_eos_fn(c.eos, c.eos_linear),
            rho_0=float(c.rho_0), g_val=float(c.g), min_water_column_m=1.0)
        h = compute_layer_thickness(s.eta.data, s.H_bathy.data, z, min_water_column_m=1.0)
        # gain by column: the global content would drown it in round-off
        q = jnp.sum(h * s.T.data - h0 * s0.T.data, axis=-1) + s.heat_residual.data
        return np.array([e.PE_interior + e.PE_surface,
                         c.rho_0 * constants.c_sw * jnp.sum(q * s.land_mask.data * area)], dtype=float)

    with_eddies = _with(kind, model, scheme if scheme != "implicit-K33" else
                        "centered" if kind == "mpas" else "triads")
    if scheme == "implicit-K33":
        with_eddies = with_eddies._replace(
            gm_redi=with_eddies.gm_redi._replace(implicit_K33=True))
    lifted, warmed = potential_and_heat(with_eddies) - potential_and_heat(c)
    print(f"eddies: {kind} {scheme} {floor} lifted {lifted:.2e} J,"
          f" heat gained / energy released - 1 = {-warmed / lifted - 1.0:.1e}")
    if floor == "flat" and scheme in ("K_h", "K_bih", "harmonic", "biharmonic"):
        assert abs(lifted) < 1e11 and abs(warmed) < 1e11   # J: the water stays at its depth
    else:
        assert abs(lifted) > 1e12                          # J, 120 s
        assert warmed == pytest.approx(-lifted, rel=REL)


def test_on_even_layers_the_operators_are_the_plain_laplacians():
    """Accuracy, not only closure: the old stencils inside a cube panel, and on
    the whole lat-lon grid with its coasts."""
    from legoesm.core.operators_3d import content_diffusion_3d
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ocean.dynamics.latlon_cgrid_operators import (
        laplacian_cgrid, min_cell_to_uface, min_cell_to_vface)
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import _bc_tracer_tendencies
    from legoesm.ocean.physics.mixing import laplacian_viscosity_3d
    rng = np.random.default_rng(3)
    g = create_cubed_sphere(12)
    q = jnp.asarray(rng.random((6, 12, 12, 3)))
    new = content_diffusion_3d(q, 1e3, 7.0 + 0.0 * q, g)
    old = laplacian_viscosity_3d(q, g, 1e3)
    inner = (slice(None), slice(2, -2), slice(2, -2))
    np.testing.assert_allclose(new[inner], old[inner], atol=1e-13 * float(jnp.max(jnp.abs(old))))
    g = create_latlon_grid(24, 48)
    q = jnp.asarray(rng.random((24, 48, 3)))
    wet = jnp.asarray((rng.random((24, 48)) > 0.2) * 1.0)
    old = laplacian_cgrid(q, g, mask=wet)
    faces = (min_cell_to_uface(wet[..., None])[..., 0], min_cell_to_vface(wet[..., None], g)[..., 0])
    new, _, _ = _bc_tracer_tendencies(
        q, q, SimpleNamespace(K_h=1.0, K_bih=0.0, K_v=0.0,
                              polar_filter=SimpleNamespace(use_polar_filter=False)),
        g, wet, jnp.ones_like(wet), SimpleNamespace(), jnp.full_like(q, 7.0), faces, 1.0)
    np.testing.assert_allclose(new, old, atol=1e-13 * float(jnp.max(jnp.abs(old))))
