"""Who pays the latent heat when the zero-layer ice exchanges water with the ocean.

Ice and snow hold ``-L_f`` per kg, exchanged water 0 (as ``real_freshwater_entry``).  The
heat of ocean + ice + snow may then change only by what the atmosphere gives.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.field import Field
from legoesm.ice import SeaIceConfig, SeaIceState, init_dynamic_ice_state, step_sea_ice
from legoesm.ice.config import BrineConfig, MeltPondConfig, SnowConfig
from legoesm.ice.sea_ice import _build_response
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.state import OceanSurfaceForcing

SHAPE, DT = (1, 2, 3), 3600.0
Q_OPEN = -200.0                                  # heat of the open water, + into it [W/m2]


@pytest.fixture(autouse=True)
def _x64():
    import jax
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def _full(v):
    return jnp.full(SHAPE, v, jnp.float64)


def _air(T_air=250.0, wind=8.0, lw_down=180.0):
    return AtmToSurface(
        sw_down=_full(0.), lw_down=_full(lw_down), precip_total=_full(0.), precip_snow=_full(0.),
        T_lowest=_full(T_air), q_lowest=_full(2e-4), u_lowest=_full(wind), v_lowest=_full(0.),
        p_lowest=_full(1e5), p_surface=_full(1e5), rho_lowest=_full(1.3), cos_zenith=_full(0.),
        co2_ppmv=_full(400.), has_radiation=_full(1.), has_precipitation=_full(1.))


LANES = {   # the three code paths of the lead term
    "slab": dict(),
    "dynamic, 5 categories": dict(n_categories=5),
    "new physics": dict(brine=BrineConfig(enabled=True)),
    "new physics, 5 categories": dict(brine=BrineConfig(enabled=True), n_categories=5,
                                      itd_remap="lipscomb2001"),
    "new physics, nemo_qlead": dict(brine=BrineConfig(enabled=True), lead_freeze_source="nemo_qlead"),
}


def _case(lane, cover, h=1.0):
    """(config, state); no turbulent heat between ice and water, so only freezing is left."""
    cfg = SeaIceConfig(ocean_heat_transfer_coeff=0.0, **LANES[lane])
    if lane == "slab":
        f = lambda v, n: Field(_full(v), name=n, dims=("z", "y", "x"), units="1")
        return cfg, SeaIceState(f(h * (cover > 0), "h_ice"), f(cfg.T_freeze_ocean, "T_ice"), f(cover, "concentration"))
    st = init_dynamic_ice_state(SHAPE + (5,) if cfg.n_categories == 5 else SHAPE,
                                n_categories=cfg.n_categories, T_ice_init=cfg.T_freeze_ocean)
    put = lambda f, v: f.replace(data=f.data.at[..., 1].set(v) if cfg.n_categories == 5 else jnp.full_like(f.data, v))
    return cfg, st._replace(h_ice=put(st.h_ice, h * (cover > 0)), concentration=put(st.concentration, cover))


def _solid(state, cfg):
    """Ice + snow [kg/m2 of cell]."""
    m = cfg.rho_ice * state.h_ice.data * state.concentration.data
    if hasattr(state, "h_snow"):
        m = m + cfg.snow.rho_snow * state.h_snow.data * state.concentration.data
    return np.asarray(m.sum(-1) if m.ndim > len(SHAPE) else m)


def _cover(state):
    """Cover of the cell by ice of all categories."""
    c = np.asarray(state.concentration.data)
    return c.sum(-1) if c.ndim > len(SHAPE) else c


def _step(state, cfg, sst):
    extra = dict(q_open_top=_full(Q_OPEN), ocean_dz_top_m=10.0) if cfg.lead_freeze_source == "nemo_qlead" else {}
    return step_sea_ice(state, _air(), _full(sst), _full(0.), _full(0.), cfg, 1.0, DT, **extra)


@pytest.mark.parametrize("cover", [0.0, 0.5])
@pytest.mark.parametrize("lane", LANES)
def test_water_that_freezes_in_a_lead_gives_its_heat_to_the_ocean(lane, cover):
    """The step at the freezing point against the same step 1 K above it, where no lead ice
    forms: the new ice takes ``-L_f`` per kg and the ocean gets exactly that (#3504).  Growth
    at the ice base, paid by conduction to the air, is the same in both."""
    cfg, st = _case(lane, cover)
    (new, resp), (no_lead, ref) = _step(st, cfg, cfg.T_freeze_ocean), _step(st, cfg, cfg.T_freeze_ocean + 1.0)
    lead = _solid(new, cfg) - _solid(no_lead, cfg)
    assert np.all(lead > 0.1)
    np.testing.assert_allclose((resp.freshwater_flux - ref.freshwater_flux) * DT, -lead, rtol=1e-10)
    np.testing.assert_allclose((resp.ocean_heat_extraction - ref.ocean_heat_extraction) * DT,
                               -cfg.L_f * lead, rtol=1e-10)


@pytest.mark.parametrize("lane", ["slab", "dynamic, 5 categories", "new physics", "new physics, 5 categories"])
def test_omip_ocean_and_ice_lose_what_the_open_water_gives_to_the_air(lane):
    """The forced-ocean driver: ``q_net * dt`` of the ocean plus ``-L_f`` times the new ice is
    the heat the air took over the open water, no more."""
    from legoesm.coupler.ocean_forcing import omip_sea_ice_surface_forcing
    cfg, st = _case(lane, 0.0)
    z = _full(0.)
    new, fw, sf = omip_sea_ice_surface_forcing(
        ice_state=st, ice_config=cfg, atm=_air(), ocean_sst_K=_full(cfg.T_freeze_ocean),
        open_ocean_sf=OceanSurfaceForcing(sw_down=z, q_net=_full(Q_OPEN), tau_x=z, tau_y=z),
        open_ocean_fw=FreshwaterForcing(precip=z, evap=z, runoff=z, ice_fw=z), dt=DT)
    ice, cover = _solid(new, cfg), _cover(new)
    assert np.all(ice > 0.1)
    np.testing.assert_allclose(sf.q_net * DT - cfg.L_f * ice, (1.0 - cover) * Q_OPEN * DT, rtol=1e-9)
    np.testing.assert_allclose(fw.ice_fw * DT, -ice, rtol=1e-10)


@pytest.mark.parametrize("lane", ["dynamic, 5 categories", "new physics, 5 categories"])
def test_omip_open_water_is_what_all_categories_leave(lane):
    """Ice in two categories: sunlight and evaporation of the open water count with one minus
    the cover of both (#3521; the driver stopped with a shape error)."""
    from legoesm.coupler.ocean_forcing import omip_sea_ice_surface_forcing
    cfg, st = _case(lane, 0.3)
    thick = lambda f, v: f.replace(data=f.data.at[..., 3].set(v))
    st = st._replace(h_ice=thick(st.h_ice, 3.0), concentration=thick(st.concentration, 0.2))
    z = _full(0.)
    new, fw, sf = omip_sea_ice_surface_forcing(
        ice_state=st, ice_config=cfg, atm=_air(), ocean_sst_K=_full(cfg.T_freeze_ocean + 1.0),
        open_ocean_sf=OceanSurfaceForcing(sw_down=_full(100.), q_net=_full(Q_OPEN), tau_x=z, tau_y=z),
        open_ocean_fw=FreshwaterForcing(precip=z, evap=_full(1e-5), runoff=z, ice_fw=z), dt=DT)
    cover = _cover(new)
    assert np.all((cover > 0.45) & (cover < 0.6)) and np.all(np.asarray(new.concentration.data).max(-1) < 0.4)
    np.testing.assert_allclose(sf.sw_down, 100.0 * (1.0 - cover), rtol=1e-12)
    np.testing.assert_allclose(fw.evap, 1e-5 * (1.0 - cover), rtol=1e-12)


@pytest.mark.parametrize("h_old, h_new, paid", [(0.0, 0.01, 0.01), (2.0, 2.001, 0.0)])
def test_response_without_diagnostics_has_the_same_sign(h_old, h_new, paid):
    """The aggregate fallback of the response, for callers that hand over no diagnostics: new
    ice on open water gives its heat to the ocean, growth at the ice base (paid by conduction) not."""
    cfg, z = SeaIceConfig(), _full(0.)
    r = _build_response(_full(h_new), _full(cfg.T_freeze_ocean), _full(1.), z, z, _air(), cfg, 1.0, h_old=_full(h_old),
                        conc_old=_full(float(h_old > 0)), ocean_sst=_full(cfg.T_freeze_ocean), dt=DT)
    np.testing.assert_allclose(r.ocean_heat_extraction * DT, -paid * cfg.rho_ice * cfg.L_f, rtol=1e-12)


def _still_air(cfg):
    """An atmosphere that gives the ice at the freezing point no heat (no wind, no gradient)."""
    from legoesm.thermo import saturation_mixing_ratio_ice
    T = cfg.T_freeze_ocean
    return _air(T, 0.0, constants.sigma_sb * T ** 4)._replace(
        q_lowest=saturation_mixing_ratio_ice(_full(T), _full(1e5)))


def _still_step(ncat, h, cover=0.5, h_snow=0.0, pond=0.0, sst_above=0.0, **kw):
    cfg = SeaIceConfig(n_categories=ncat, itd_remap="lipscomb2001", brine=BrineConfig(enabled=True),
                       core2_precipitation_closure=True, **kw)
    st = init_dynamic_ice_state(SHAPE + (5,) if ncat == 5 else SHAPE, n_categories=ncat, T_ice_init=cfg.T_freeze_ocean)
    put = lambda f, v: f.replace(data=f.data.at[..., 1].set(v) if ncat == 5 else jnp.full_like(f.data, v))
    st = st._replace(h_ice=put(st.h_ice, h), concentration=put(st.concentration, cover), h_snow=put(st.h_snow, h_snow),
                     pond_area=put(st.pond_area, 0.2 * (pond > 0)), pond_depth=put(st.pond_depth, pond))
    new, resp = step_sea_ice(st, _still_air(cfg), _full(cfg.T_freeze_ocean + sst_above), _full(0.), _full(0.),
                             cfg, 0.0, DT)
    return cfg, _solid(new, cfg) - _solid(st, cfg), resp, new


def _assert_ocean_pays(cfg, solid, resp):
    """No heat from the air: what the ocean loses is ``-L_f`` times the new solid water."""
    np.testing.assert_allclose((resp.shflx + resp.lhflx), 0.0, atol=1e-9)
    np.testing.assert_allclose(resp.ocean_heat_extraction * DT / cfg.L_f, -solid, atol=1e-9)


SNOW = SnowConfig(enabled=True, flooding=True)


@pytest.mark.parametrize("ncat", [1, 5])
def test_sea_water_that_freezes_in_flooded_snow_gives_its_heat_to_the_ocean(ncat):
    cfg, solid, resp, _ = _still_step(ncat, h=0.8, h_snow=0.6, snow=SNOW)
    assert np.all(solid > 1.0)
    np.testing.assert_allclose(resp.freshwater_flux * DT, -solid, atol=1e-9)
    _assert_ocean_pays(cfg, solid, resp)


@pytest.mark.parametrize("ncat", [1, 5])
def test_pond_water_that_refreezes_gives_its_heat_to_the_ocean(ncat):
    cfg, solid, resp, _ = _still_step(ncat, h=1.0, pond=0.1, ponds=MeltPondConfig(enabled=True))
    assert np.all(solid > 1.0)
    _assert_ocean_pays(cfg, solid, resp)


@pytest.mark.parametrize("ncat", [1, 5])
@pytest.mark.parametrize("h", [0.7, 0.002])
def test_the_ocean_melts_the_snow_of_ice_that_goes(ncat, h):
    """Warm water melts the ice from below; the snow of the lost area goes into the water,
    partly (retreat) or all of it (the ice is gone: no flooding, no trace left)."""
    snow = SNOW if h > 0.1 else SNOW._replace(flooding=False)
    cfg, solid, resp, new = _still_step(ncat, h=h, h_snow=0.05, sst_above=2.0 if h > 0.1 else 20.0, snow=snow)
    lost_ice = np.asarray(resp.freshwater_flux * DT)
    np.testing.assert_allclose(lost_ice, -solid, atol=1e-9)
    left = np.asarray(new.h_snow.data * new.concentration.data).reshape(SHAPE + (-1,)).sum(-1)
    assert np.all(left < 0.5 * 0.05 - 1e-6) and (h > 0.1 or np.all(left == 0.0))
    _assert_ocean_pays(cfg, solid, resp)


@pytest.mark.parametrize("rho_snow", [SNOW.rho_snow, 200.0])
def test_the_ocean_melts_the_snow_that_ridging_drops(monkeypatch, rho_snow):
    """Snow that falls into the water where ice ridges: water AND heat reach the ocean,
    at the density of the run's own snow."""
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.ice import sea_ice
    from legoesm.ice.config import RidgingConfig
    monkeypatch.setattr(sea_ice, "_closing_rate_from_velocity", lambda u, *a, **k: jnp.full_like(u, 1e-5))
    monkeypatch.setitem(globals(), "SHAPE", (8, 16))
    grid = create_latlon_grid(8, 16)
    cfg = SeaIceConfig(n_categories=5, itd_remap="lipscomb2001", brine=BrineConfig(enabled=True), snow=SNOW._replace(rho_snow=rho_snow),
                       ridging=RidgingConfig(enabled=True), ocean_heat_transfer_coeff=0.0)
    st = init_dynamic_ice_state(SHAPE + (5,), n_categories=5, T_ice_init=cfg.T_freeze_ocean)
    put = lambda f, v: f.replace(data=f.data.at[..., 1].set(v))
    st = st._replace(h_ice=put(st.h_ice, 1.0), concentration=put(st.concentration, 0.95), h_snow=put(st.h_snow, 0.1))
    new, resp = step_sea_ice(st, _still_air(cfg), _full(cfg.T_freeze_ocean), _full(0.), _full(0.), cfg, 0.0, DT, grid)
    solid = _solid(new, cfg) - _solid(st, cfg)
    assert np.all(solid < -1e-2)
    np.testing.assert_allclose(resp.freshwater_flux * DT, -solid, atol=1e-9)
    _assert_ocean_pays(cfg, solid, resp)
