"""Sea ice neither grows on land nor crosses the coast.

The transport had no land mask: ice drifted onto dry cells, where no ocean takes its water
back, and ice grown on dry cells drifted into the sea without any water taken from it.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.latlon import FoldDescriptor, create_latlon_geometry, create_latlon_grid
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ice import SeaIceConfig, init_dynamic_ice_state, step_sea_ice
from legoesm.ice.config import BrineConfig, SnowConfig
from legoesm.ice.transport import advect_ice_tracers

DT = 1800.0


@pytest.fixture(autouse=True, scope="module")
def _x64():
    before = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", before)


def _tripole():
    """A C-grid whose north row is folded onto itself across an open seam."""
    g = create_latlon_geometry(12, 24)
    rev = jnp.asarray(np.arange(24)[::-1].copy(), dtype=jnp.int32)
    dx_v = jnp.asarray(g.dx_v)
    return g._replace(
        fold=FoldDescriptor(is_active=True, fold_j=11, cap_j=11, perm_T=rev, perm_v=rev,
                            vector_sign_u=-1.0, vector_sign_v=-1.0),
        dx_v=dx_v.at[-1].set(jnp.full(24, float(jnp.mean(dx_v[1:-1])))))


GRIDS = {
    "tripole": (_tripole, (12, 24), "area"),
    "lat-lon": (lambda: create_latlon_grid(12, 24, dtype=jnp.float64), (12, 24), "area"),
    "cube": (lambda: create_cubed_sphere(8, dtype=jnp.float64), (6, 8, 8), "area"),
    "MPAS": (lambda: create_voronoi_mesh(2), (162,), "areaCell"),
}


def _case(name, parts, seed=3):
    """(grid, cell area, sea part): four in ten cells are land; ``parts``: some coasts are partly sea."""
    make, shape, area = GRIDS[name]
    grid, rng = make(), np.random.default_rng(seed)
    wet = (rng.random(shape) > 0.4) * 1.0
    if parts:
        wet = np.where(rng.random(shape) < 0.3, wet * rng.random(shape), wet)
    return grid, jnp.broadcast_to(jnp.asarray(getattr(grid, area)), shape), jnp.asarray(wet), rng


@pytest.mark.parametrize("parts", [False, True])
@pytest.mark.parametrize("name", GRIDS)
def test_no_ice_crosses_the_coast(name, parts):
    """Volume, cover, heat over the sea closed to round-off, nothing on land, nothing negative."""
    grid, area, wet, rng = _case(name, parts)
    draw = lambda lo, hi: jnp.asarray(rng.uniform(lo, hi, wet.shape))
    sea = wet > 0
    h, a, T = jnp.where(sea, draw(.5, 2.), 0.), jnp.where(sea, draw(.1, .5), 0.), draw(250., 270.)
    u, v = draw(-1., 1.), draw(-1., 1.)

    def content(h, a, T, part):
        return np.array([jnp.sum(area * part * x) for x in (h * a, a, T * h * a)])
    after = advect_ice_tracers(h, a, T, u, v, grid, DT, wet=wet)
    assert float(jnp.max(jnp.abs(after[1] - a))) > 1e-4                      # it has moved
    np.testing.assert_allclose(content(*after, wet), content(h, a, T, wet), rtol=1e-13)
    assert np.all(np.asarray(after[0] * after[1])[~np.asarray(sea)] == 0) and float(after[0].min()) >= 0
    open_coast = advect_ice_tracers(h, a, T, u, v, grid, DT)                 # without the mask
    assert float(jnp.max(jnp.where(sea, 0., open_coast[0] * open_coast[1]))) > 1e-4


@pytest.mark.parametrize("name", GRIDS)
def test_a_grid_that_is_all_sea_moves_ice_as_before(name):
    grid, _, wet, rng = _case(name, False)
    f = [jnp.asarray(rng.uniform(lo, hi, wet.shape)) for lo, hi in ((.5, 2.), (.1, .5), (250., 270.), (-1, 1), (-1, 1))]
    for x, y in zip(advect_ice_tracers(*f, grid, DT), advect_ice_tracers(*f, grid, DT, wet=jnp.ones(wet.shape))):
        np.testing.assert_allclose(x, y, rtol=1e-14)


@pytest.mark.parametrize("ncat", [1, 5])
@pytest.mark.parametrize("tracers", [False, True])
@pytest.mark.parametrize("name", GRIDS)
def test_the_ice_budget_closes_at_the_coast(name, tracers, ncat):
    """A whole step, wind and frost everywhere, land cells as cold as an ocean model leaves them
    (0 C at salinity 0): the ice over the sea changes by the water the sea gave and the air took."""
    grid, area, wet, rng = _case(name, True)
    extra = dict(brine=BrineConfig(enabled=True), snow=SnowConfig(enabled=True)) if tracers else {}
    cfg = SeaIceConfig(dynamics="free_drift", transport="advect", n_categories=ncat, itd_remap="lipscomb2001", **extra)
    sea = wet > 0
    full = lambda x: jnp.full(wet.shape, x)
    point = jnp.where(sea, constants.T_freeze_ocean, constants.T_freeze)
    st = init_dynamic_ice_state(wet.shape + (5,) if ncat == 5 else wet.shape, n_categories=ncat, T_ice_init=262.0)
    start = jnp.asarray(rng.uniform(.2, .6, wet.shape)) * sea
    put = lambda f, x: f.replace(data=f.data.at[..., 1].set(x) if ncat == 5 else x)
    st = st._replace(h_ice=put(st.h_ice, 1.0 * sea), concentration=put(st.concentration, start),
                     S_ice=st.S_ice.replace(data=st.S_ice.data * 0 + 5.0 * tracers), h_snow=put(st.h_snow, 0.1 * tracers * sea))
    air = AtmToSurface(
        sw_down=full(0.), lw_down=full(180.), precip_total=full(0.), precip_snow=full(0.), T_lowest=full(250.),
        q_lowest=full(2e-4), u_lowest=jnp.asarray(rng.uniform(-15., 15., wet.shape)),
        v_lowest=jnp.asarray(rng.uniform(-15., 15., wet.shape)), p_lowest=full(1e5), p_surface=full(1e5),
        rho_lowest=full(1.3), cos_zenith=full(0.), co2_ppmv=full(400.), has_radiation=full(1.), has_precipitation=full(1.))

    def solid(s):
        m = (cfg.rho_ice * s.h_ice.data + cfg.snow.rho_snow * s.h_snow.data) * s.concentration.data
        return m.sum(-1) if ncat == 5 else m

    def salt(s):
        m = cfg.rho_ice * s.h_ice.data * s.concentration.data * s.S_ice.data / 1000
        return m.sum(-1) if ncat == 5 else m

    thaw = air._replace(lw_down=full(380.), T_lowest=full(280.), q_lowest=full(5e-3))

    def step(s, air=air, sst=point, **kw):
        return step_sea_ice(s, air, sst, full(0.), full(0.), cfg, 1.0, DT, grid,
                            ocean_freezing_temperature_K=point, **kw)

    def left_over(s, new, r):
        gain = solid(new) - solid(s) + (r.freshwater_flux + r.surface_mass_flux) * DT
        return float(jnp.sum(area * wet * gain) / jnp.sum(area * wet))      # kg per m2 of sea

    now, given = st, []
    cut = ncat * 1e-9       # kg/m2: each category drops ice thinner than 1e-12 m (``_VOL_FLOOR``)
    for weather, sst in [(air, point)] * 3 + [(thaw, point + 3.0)] * 3:      # it grows, then it melts
        new, r = step(now, weather, sst, ocean_mask=wet)
        given.append(float(jnp.sum(area * wet * r.freshwater_flux)))
        assert abs(left_over(now, new, r)) < cut
        assert abs(float(jnp.sum(area * wet * (salt(new) - salt(now) + r.salt_flux * DT)) / jnp.sum(area * wet))) < cut
        assert np.all(np.asarray(solid(new))[~np.asarray(sea)] == 0)
        now = new
    assert given[0] < 0 < given[-1]
    assert float(jnp.max(jnp.abs(now.concentration.data - st.concentration.data))) > 1e-3
    new, r = step(st)                                                        # without the mask
    assert abs(left_over(st, new, r)) > 1e-3 and float(jnp.max(jnp.where(sea, 0., solid(new)))) > 1e-3


def test_ice_found_on_land_stays_there():
    """An older restart holds ice on dry cells: it is neither taken away nor let into the sea,
    and gives nothing to the air or the ocean."""
    grid, _, wet, _ = _case("lat-lon", False)
    cfg = SeaIceConfig(dynamics="free_drift", transport="advect", brine=BrineConfig(enabled=True))
    full = lambda x: jnp.full(wet.shape, x)
    st = init_dynamic_ice_state(wet.shape, T_ice_init=262.0)
    st = st._replace(h_ice=st.h_ice.replace(data=jnp.where(wet > 0, 0., 2.)),
                     concentration=st.concentration.replace(data=jnp.where(wet > 0, 0., .7)),
                     h_snow=st.h_snow.replace(data=jnp.where(wet > 0, 0., .2)))
    air = AtmToSurface(
        sw_down=full(0.), lw_down=full(300.), precip_total=full(0.), precip_snow=full(0.), T_lowest=full(275.),
        q_lowest=full(4e-3), u_lowest=full(10.), v_lowest=full(-5.), p_lowest=full(1e5), p_surface=full(1e5),
        rho_lowest=full(1.3), cos_zenith=full(0.), co2_ppmv=full(400.), has_radiation=full(1.), has_precipitation=full(1.))
    new, r = step_sea_ice(st, air, full(275.), full(0.), full(0.), cfg, 1.0, DT, grid, ocean_mask=wet)
    dry = np.asarray(wet) == 0
    for name in ("h_ice", "concentration", "T_ice", "S_ice", "h_snow"):
        np.testing.assert_array_equal(getattr(new, name).data[dry], getattr(st, name).data[dry])
    assert np.all(np.asarray(new.concentration.data)[~dry] == 0)
    for flux in (r.freshwater_flux, r.ocean_heat_extraction, r.salt_flux, r.ocean_stress_x, r.ocean_stress_y,
                 r.surface_mass_flux, r.lhflx_exchange):
        assert np.all(np.asarray(flux)[np.asarray(wet) == 0] == 0)


def test_wrong_masks_are_refused():
    grid, _, wet, _ = _case("lat-lon", False)
    st = init_dynamic_ice_state(wet.shape)
    air = AtmToSurface(**{n: jnp.zeros(wet.shape) for n in AtmToSurface._fields})
    z = jnp.zeros(wet.shape)
    with pytest.raises(ValueError, match="SST shape"):
        step_sea_ice(st, air, z, z, z, SeaIceConfig(), 1.0, DT, grid, ocean_mask=wet[:-1])
    with pytest.raises(ValueError, match="zero_layer"):
        step_sea_ice(st, air, z, z, z, SeaIceConfig(thermo_scheme="si3_bl99"), 1.0, DT, grid, ocean_mask=wet)
