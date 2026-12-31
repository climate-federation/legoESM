"""Who pays the latent heat when the zero-layer ice exchanges water with the ocean.

Ice and snow hold ``-L_f`` per kg, exchanged water 0 (as ``real_freshwater_entry``).  The
heat of ocean + ice + snow may then change only by what the atmosphere gives.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.field import Field
from legoesm.ice import SeaIceConfig, SeaIceState, init_dynamic_ice_state, step_sea_ice
from legoesm.ice.config import BrineConfig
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


@pytest.mark.parametrize("lane", ["slab", "dynamic, 5 categories", "new physics"])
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
    ice, cover = _solid(new, cfg), np.asarray(new.concentration.data)
    cover = cover.sum(-1) if cover.ndim > len(SHAPE) else cover
    assert np.all(ice > 0.1)
    np.testing.assert_allclose(sf.q_net * DT - cfg.L_f * ice, (1.0 - cover) * Q_OPEN * DT, rtol=1e-9)
    np.testing.assert_allclose(fw.ice_fw * DT, -ice, rtol=1e-10)


@pytest.mark.parametrize("h_old, h_new, paid", [(0.0, 0.01, 0.01), (2.0, 2.001, 0.0)])
def test_response_without_diagnostics_has_the_same_sign(h_old, h_new, paid):
    """The aggregate fallback of the response, for callers that hand over no diagnostics: new
    ice on open water gives its heat to the ocean, growth at the ice base (paid by conduction) not."""
    cfg, z = SeaIceConfig(), _full(0.)
    r = _build_response(_full(h_new), _full(cfg.T_freeze_ocean), _full(1.), z, z, _air(), cfg, 1.0, h_old=_full(h_old),
                        conc_old=_full(float(h_old > 0)), ocean_sst=_full(cfg.T_freeze_ocean), dt=DT)
    np.testing.assert_allclose(r.ocean_heat_extraction * DT, -paid * cfg.rho_ice * cfg.L_f, rtol=1e-12)
