"""Lat-lon C-grid shallow water: the default vorticity term is the
energy-neutral vertex-PV flux (``latlon_energy_vorticity_flux``, shared with
the hydrostatic as83 core) and the default Bernoulli KE the TRiSK form, so the
inviscid centred semi-discrete core conserves the face-weighted energy
``sum_f A_f hbar_f u_f^2/2 + sum_c A_c g h^2/2`` (user-approved default,
2026-11-28).  Each test fails if the default reverts to
``absolute_vorticity_coriolis`` / ``latlon_cell_ke``."""

import jax
import jax.numpy as jnp
import pytest

from legoesm.atmosphere.dynamics.gcm import shallow_water_generic as swg
from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
    latlon_energy_vorticity_flux,
    latlon_face_metrics,
    latlon_trisk_kinetic_energy,
)
from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
    CGridLatLonShallowWaterConfig,
    CGridLatLonShallowWaterState,
    absolute_vorticity_coriolis,
)
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.operator_adapters import latlon_sw_grid_operators
from legoesm.grids.operators_latlon_cgrid import (
    interp_cell_to_uface,
    interp_cell_to_vface,
)


@pytest.fixture(autouse=True)
def _x64():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", prev)


def _random_state(grid, key, trailing=()):
    k = jax.random.split(key, 3)
    nj, ni = grid.n_lat, grid.n_lon
    u = 20.0 * jax.random.normal(k[0], (nj, ni + 1) + trailing)
    u = u.at[:, -1].set(u[:, 0])                     # periodic wrap face
    v = 20.0 * jax.random.normal(k[1], (nj + 1, ni) + trailing)
    v = v.at[0].set(0.0).at[-1].set(0.0)             # polar walls
    h = 5000.0 + 500.0 * jax.random.uniform(k[2], (nj, ni) + trailing)
    return u, v, h


def _weights(grid):
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid, latlon_sw_grid_operators(grid))
    return l_u * d_u, l_v * d_v


def _work(grid, u, v, h, cor_u, cor_v):
    """(sum_f A_f hbar_f u_f cor_f, sum_f |A_f hbar_f u_f cor_f|)."""
    A_u, A_v = _weights(grid)
    ex = (None,) * (u.ndim - 2)
    wu = A_u[(slice(None), None) + ex] * interp_cell_to_uface(h) * u * cor_u
    wv = A_v[(slice(None), None) + ex] * interp_cell_to_vface(h) * v * cor_v
    # drop the duplicated periodic wrap face (column n_lon == column 0)
    wu = wu[:, :-1]
    return float(jnp.sum(wu) + jnp.sum(wv)), float(jnp.sum(jnp.abs(wu)) + jnp.sum(jnp.abs(wv)))


@pytest.mark.parametrize("alpha", [0.0, 0.7])
@pytest.mark.parametrize("trailing", [(), (3,)])
def test_energy_vorticity_flux_does_no_work(alpha, trailing):
    grid = create_latlon_grid(18, 36, coriolis_alpha=alpha)
    u, v, h = _random_state(grid, jax.random.PRNGKey(1), trailing)
    cor = latlon_energy_vorticity_flux(grid)
    cu, cv = cor(u, v, interp_cell_to_uface(h), interp_cell_to_vface(h), h)
    net, scale = _work(grid, u, v, h, cu, cv)
    assert scale > 0.0
    assert abs(net) < 1e-13 * scale, (net, scale)


def test_absolute_vorticity_form_does_work():
    """Non-vacuity: the former form is NOT energy-neutral on the same field."""
    grid = create_latlon_grid(18, 36)
    u, v, h = _random_state(grid, jax.random.PRNGKey(1))
    cu, cv = absolute_vorticity_coriolis(u, v, grid)
    net, scale = _work(grid, u, v, h, cu, cv)
    assert abs(net) > 1e-6 * scale, (net, scale)


def test_default_config_selects_energy_forms():
    cfg = CGridLatLonShallowWaterConfig()
    assert cfg.vorticity_form == "energy"
    assert cfg.kinetic_energy_form == "trisk"
    grid = create_latlon_grid(18, 36)
    u, v, h = _random_state(grid, jax.random.PRNGKey(2))
    ops = swg.latlon_sw_operators(grid, cfg, 600.0)
    z = (jnp.zeros_like(u), jnp.zeros_like(v))
    cu, cv = ops.vorticity_term((u, v), h, z)
    net, scale = _work(grid, u, v, h, cu, cv)
    assert abs(net) < 1e-13 * scale, (net, scale)
    A_u, A_v = _weights(grid)
    assert jnp.array_equal(ops.kinetic_energy((u, v)),
                           latlon_trisk_kinetic_energy(u, v, A_u, A_v, grid.area))


def _energy_budget(cfg, grid, u, v, h):
    """Semi-discrete dE/dt of E = sum_c A_c (h_c K_c + g h_c^2/2) (TRiSK K)
    from the core's own tendencies, and a magnitude scale."""
    state = CGridLatLonShallowWaterState(h=h, u=u, v=v, h_s=jnp.zeros_like(h))
    dh, du, dv = swg.cgrid_latlon_sw_tendencies(state, grid, cfg, 600.0)
    A_u, A_v = _weights(grid)
    area = jnp.asarray(grid.area)
    K = latlon_trisk_kinetic_energy(u, v, A_u, A_v, area)
    t_mass = area * (K + cfg.g * h) * dh
    t_u = (A_u[:, None] * interp_cell_to_uface(h) * u * du)[:, :-1]
    t_v = A_v[:, None] * interp_cell_to_vface(h) * v * dv
    net = jnp.sum(t_mass) + jnp.sum(t_u) + jnp.sum(t_v)
    scale = jnp.sum(jnp.abs(t_mass)) + jnp.sum(jnp.abs(t_u)) + jnp.sum(jnp.abs(t_v))
    return float(net), float(scale)


def test_default_inviscid_centred_core_conserves_energy():
    grid = create_latlon_grid(18, 36)
    u, v, h = _random_state(grid, jax.random.PRNGKey(3))
    inviscid = dict(use_ppm_transport=False, nu_del4=0.0, A_h=0.0, fix_mass=False)
    net, scale = _energy_budget(CGridLatLonShallowWaterConfig(**inviscid), grid, u, v, h)
    assert abs(net) < 1e-12 * scale, (net, scale)
    old = CGridLatLonShallowWaterConfig(**inviscid, vorticity_form="absolute_vorticity",
                                        kinetic_energy_form="cell")
    net_old, scale_old = _energy_budget(old, grid, u, v, h)
    assert abs(net_old) > 1e-6 * scale_old, (net_old, scale_old)


def test_unknown_forms_raise():
    grid = create_latlon_grid(18, 36)
    with pytest.raises(ValueError, match="vorticity_form"):
        swg.latlon_sw_operators(grid, CGridLatLonShallowWaterConfig(vorticity_form="x"))
    with pytest.raises(ValueError, match="kinetic_energy_form"):
        swg.latlon_sw_operators(grid, CGridLatLonShallowWaterConfig(kinetic_energy_form="x"))


@pytest.mark.parametrize("alpha", [0.0, 0.7])
def test_energy_vorticity_flux_matches_absolute_vorticity_on_smooth_flow(alpha):
    """Signed, componentwise check (the work identity holds for ANY vertex PV,
    so it cannot catch a dropped / unrotated f or a sign flip): on a smooth
    cross-polar wind with uniform thickness both forms approximate
    (zeta + f) k x u, so they agree to O(dx^2) away from the pole rows."""
    import math
    grid = create_latlon_grid(36, 72, coriolis_alpha=alpha)
    u0, a = 30.0, 0.7
    lon_u = jnp.concatenate([grid.lon - 0.5 * grid.dlon,
                             grid.lon[:1] - 0.5 * grid.dlon + 2 * jnp.pi])
    lat_v = jnp.linspace(-jnp.pi / 2, jnp.pi / 2, grid.n_lat + 1)
    u = u0 * (jnp.cos(grid.lat)[:, None] * math.cos(a)
              + jnp.cos(lon_u)[None] * jnp.sin(grid.lat)[:, None] * math.sin(a))
    v = -u0 * jnp.sin(grid.lon)[None] * math.sin(a) * jnp.ones_like(lat_v)[:, None]
    v = v.at[0].set(0.0).at[-1].set(0.0)
    h = jnp.full((grid.n_lat, grid.n_lon), 5000.0)
    cu, cv = latlon_energy_vorticity_flux(grid)(
        u, v, interp_cell_to_uface(h), interp_cell_to_vface(h), h)
    ru, rv = absolute_vorticity_coriolis(u, v, grid)
    for new, ref, sl in ((cu, ru, slice(3, -3)), (cv, rv, slice(4, -4))):
        new, ref = new[sl], ref[sl]
        scale = float(jnp.max(jnp.abs(ref)))
        assert scale > 1e-4                       # f u ~ 1e-3 m/s^2: f is present
        assert float(jnp.max(jnp.abs(new - ref))) < 0.02 * scale


def test_energy_forms_refuse_latitude_band_decomposition(monkeypatch):
    """Serial-only: under a lat-band layout the defaults raise instead of
    silently running metrics built for the full latitude range."""
    from legoesm.atmosphere.dynamics.gcm import shallow_water_latlon_cgrid as ll
    grid = create_latlon_grid(18, 36)
    monkeypatch.setattr(ll, "get_band_mpi_cut_layout", lambda: object())
    with pytest.raises(ValueError, match="serial-only"):
        swg.latlon_sw_operators(grid, CGridLatLonShallowWaterConfig())
    old = CGridLatLonShallowWaterConfig(vorticity_form="absolute_vorticity",
                                        kinetic_energy_form="cell")
    swg.latlon_sw_operators(grid, old)            # the former forms still build
