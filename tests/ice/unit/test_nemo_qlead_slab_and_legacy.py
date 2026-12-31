"""``nemo_qlead`` outside the new physics: slab ice, legacy dynamic ice, and
the forced-ocean blend (#3520).  Each case is an analytic heat ledger."""

from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.core.field import Field
from legoesm.coupler.ocean_forcing import omip_sea_ice_surface_forcing
from legoesm.grids.latlon import create_latlon_grid
from legoesm.ice.config import SeaIceConfig, SnowConfig
from legoesm.ice.sea_ice import step_sea_ice
from legoesm.ice.state import SeaIceState, slab_to_dynamic
from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import _bc_external_surface_forcing
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.physics.shortwave_penetration import top_cell_surface_heat
from legoesm.ocean.state import OceanSurfaceForcing

jax.config.update("jax_enable_x64", True)

SHAPE = (12, 24)                      # the lat-lon grid of the two-category case
DT = 3600.0
DZ = 10.0
Q_OPEN = -300.0                       # W/m2 per open area
RC = constants.rho_ocean * constants.c_p_seawater


def _atm(wind=2.0):
    full = lambda v: jnp.full(SHAPE, v)
    return AtmToSurface(
        sw_down=full(0.0), lw_down=full(150.0), precip_total=full(0.0),
        precip_snow=full(0.0), T_lowest=full(245.0), q_lowest=full(1e-4),
        u_lowest=full(wind), v_lowest=full(0.0), p_lowest=full(9.5e4),
        p_surface=full(1e5), rho_lowest=full(1.3), cos_zenith=full(0.0),
        co2_ppmv=full(400.0), has_radiation=full(1.0), has_precipitation=full(0.0))


def _ice(h, conc):
    field = lambda v: Field(data=jnp.full(SHAPE, v), name="x", dims=("lat", "lon"), units="")
    return SeaIceState(h_ice=field(h), T_ice=field(250.0), concentration=field(conc))


def _step(cfg, ice, dsst, q=Q_OPEN):
    sst = jnp.full(SHAPE, cfg.T_freeze_ocean + dsst)
    if cfg.dynamics != "none":
        ice = slab_to_dynamic(ice)        # the legacy dynamic path's state
    zero = jnp.zeros(SHAPE)
    return step_sea_ice(ice, _atm(), sst, zero, zero, cfg, 1.0, DT,
                        q_open_top=None if q is None else jnp.full(SHAPE, q),
                        ocean_dz_top_m=DZ)


def _cfg(**kw):
    return SeaIceConfig(lead_freeze_source="nemo_qlead", **kw)


def _lead_heat(cfg, ice, dsst, q=Q_OPEN):
    """Ocean extraction [W/m2] of the lead term: this run less the run that
    forms none (no cooling, SST at freezing -> only basal terms, which match)."""
    _, out = _step(cfg, ice, dsst, q)
    _, none = _step(cfg, ice, max(dsst, 0.0), 0.0)
    return np.asarray(out.ocean_heat_extraction - none.ocean_heat_extraction)


@pytest.mark.parametrize("dynamics", ["none", "free_drift"])
@pytest.mark.parametrize("conc, dsst", [(0.5, 0.0), (0.0, 0.0), (1.0, -0.5), (0.5, -0.5)])
def test_lead_ice_is_the_open_water_deficit_and_its_heat_returns(dynamics, conc, dsst):
    cfg = _cfg(dynamics=dynamics)
    new, out = _step(cfg, _ice(1.0 if conc else 0.0, conc), dsst)
    deficit = -(1.0 - conc) * Q_OPEN * DT + RC * DZ * (-dsst)     # J/m2
    np.testing.assert_allclose(_lead_heat(cfg, _ice(1.0 if conc else 0.0, conc), dsst),
                               -deficit / DT, rtol=1e-9)
    # the ice gained that mass (on top of what the same cell does without it)
    base, _ = _step(cfg, _ice(1.0 if conc else 0.0, conc), 0.0, 0.0)
    mass = lambda s: np.asarray(s.h_ice.data * s.concentration.data) * cfg.rho_ice
    np.testing.assert_allclose(mass(new) - mass(base), deficit / cfg.L_f, rtol=1e-9)


def test_ice_skin_still_ignores_the_two_fields():
    cfg = SeaIceConfig()
    _, a = _step(cfg, _ice(1.0, 0.5), 0.0)
    _, b = _step(cfg, _ice(1.0, 0.5), 0.0, q=None)
    np.testing.assert_array_equal(np.asarray(a.ocean_heat_extraction),
                                  np.asarray(b.ocean_heat_extraction))


def test_slab_without_the_fields_is_an_error():
    with pytest.raises(ValueError, match="q_open_top"):
        _step(_cfg(), _ice(1.0, 0.5), 0.0, q=None)


@pytest.mark.parametrize("source", ["nemo_qlead", "ice_skin"])
def test_forced_ocean_blend_cools_with_the_cover_the_ice_used(source):
    """nemo_qlead: open water gives (1 - A_before) q; ice_skin keeps the
    post-step cover."""
    cfg = SeaIceConfig(lead_freeze_source=source)
    full = lambda v: jnp.full(SHAPE, v)
    sf = OceanSurfaceForcing(sw_down=full(0.0), q_net=full(Q_OPEN), tau_x=full(0.0),
                             tau_y=full(0.0), freshwater=None, chl=None)
    fw = FreshwaterForcing(precip=full(0.0), evap=full(0.0), runoff=full(0.0),
                           ice_fw=full(0.0))
    ice = _ice(1.0, 0.5)
    sst = full(cfg.T_freeze_ocean)
    new, _, out = omip_sea_ice_surface_forcing(
        ice_state=ice, ice_config=cfg, atm=_atm(), ocean_sst_K=sst,
        open_ocean_sf=sf, open_ocean_fw=fw, dt=DT,
        q_open_top=full(Q_OPEN), ocean_dz_top_m=DZ)
    _, resp = step_sea_ice(ice, _atm(), sst, full(0.0), full(0.0), cfg, 1.0, DT,
                           q_open_top=full(Q_OPEN), ocean_dz_top_m=DZ)
    cover = 0.5 if source == "nemo_qlead" else np.asarray(new.concentration.data)
    assert np.all(np.asarray(new.concentration.data) > 0.5)    # the two differ
    np.testing.assert_allclose(
        np.asarray(out.q_net),
        (1.0 - cover) * Q_OPEN - np.asarray(resp.ocean_heat_extraction), rtol=1e-12)


def test_full_cover_in_other_categories_keeps_the_frazil_volume():
    """Two categories, the thick one covering the cell and the thin one empty:
    the frazil ice of a supercooled cell must not vanish."""
    from legoesm.ice.sea_ice import _area_for_frazil
    cfg = _cfg()
    conc = jnp.array([0.0, 0.0, 0.3])
    vol = jnp.array([0.02, 0.0, 0.3])
    frozen = jnp.array([0.02, 0.0, 0.0])
    out = _area_for_frazil(conc, vol, frozen, cfg)
    assert float(out[0]) > 0.0 and float(out[1]) == 0.0 and float(out[2]) == 0.3


def test_forced_blend_refuses_the_budget_for_snow_holding_ice():
    cfg = _cfg(dynamics="free_drift", itd_remap="lipscomb2001",
               snow=SnowConfig(enabled=True))
    zero = jnp.zeros(SHAPE)
    with pytest.raises(ValueError, match="snow reservoir"):
        omip_sea_ice_surface_forcing(
            ice_state=slab_to_dynamic(_ice(1.0, 0.5)), ice_config=cfg, atm=_atm(),
            ocean_sst_K=jnp.full(SHAPE, cfg.T_freeze_ocean),
            open_ocean_sf=OceanSurfaceForcing(
                sw_down=zero, q_net=zero, tau_x=zero, tau_y=zero, freshwater=None),
            open_ocean_fw=None, dt=DT,
            q_open_top=zero, ocean_dz_top_m=jnp.full(SHAPE, DZ))


def test_run_omip_defaults_to_the_open_water_budget():
    from scripts.run import run_omip
    assert run_omip.parse_args([]).ice_lead_freeze_source is None
    slab, snowy = SeaIceConfig(), SeaIceConfig(snow=SnowConfig(enabled=True))
    assert run_omip._lead_freeze_source(None, slab) == "nemo_qlead"
    assert run_omip._lead_freeze_source("ice_skin", slab) == "ice_skin"
    assert run_omip._lead_freeze_source(None, snowy) == "ice_skin"
    with pytest.raises(SystemExit):
        run_omip._lead_freeze_source("nemo_qlead", snowy)


def test_run_omip_lead_heat_counts_the_snow_but_not_the_water_at_sst(monkeypatch):
    """Snow takes its heat of fusion from the top cell, over the whole cell (the
    slab keeps none of it).  Rain and evaporation at the SST change no
    temperature, below 0 degC too."""
    from legoesm.ocean import vertical
    from scripts.run import run_omip

    h = jnp.full((3, 2), DZ)
    monkeypatch.setattr(vertical, "compute_layer_thickness", lambda *a: h)
    inputs = run_omip._lead_heat_budget_inputs(
        SimpleNamespace(config=SimpleNamespace(rho_0=1025.0), z_coord=None))
    dz_eff = DZ * 1025.0 * constants.c_sw / RC
    zero, snow = jnp.zeros(3), jnp.full(3, 1e-4)
    state = SimpleNamespace(eta=SimpleNamespace(data=zero), H_bathy=SimpleNamespace(data=zero))
    sf = SimpleNamespace(q_net=zero, sw_down=None, chl=None)

    def heat(precip_snow, evap, T):
        out = inputs(state, sf,
                     FreshwaterForcing(precip=snow, evap=evap, runoff=zero, ice_fw=zero),
                     False, precip_total=snow, precip_snow=precip_snow, T_air_K=T,
                     ocean_sst_K=T)
        np.testing.assert_allclose(out["ocean_dz_top_m"], dz_eff)
        return out["q_open_top"], out["q_cell_top"]

    per_open, per_cell = heat(snow, zero, jnp.full(3, constants.T_freeze))
    np.testing.assert_allclose(per_open, zero, atol=1e-9)
    np.testing.assert_allclose(per_cell, -constants.L_f * snow, rtol=1e-9)
    for evap in (zero, 3.0 * snow):
        per_open, per_cell = heat(zero, evap, jnp.full(3, constants.T_freeze - 1.8))
        np.testing.assert_allclose(per_open + per_cell, 0.0, atol=1e-9)


def test_run_omip_lead_thickness_uses_the_density_the_mpas_core_applies(monkeypatch):
    """MPAS physics heats with the EOS density, whatever config.rho_0 says."""
    from legoesm.ocean import eos, vertical
    from scripts.run import run_omip

    h, zero = jnp.full((3, 2), DZ), jnp.zeros(3)
    monkeypatch.setattr(vertical, "compute_layer_thickness", lambda *a: h)
    inputs = run_omip._lead_heat_budget_inputs(SimpleNamespace(
        config=SimpleNamespace(rho_0=1100.0), z_coord=None, mesh=object()))
    state = SimpleNamespace(eta=SimpleNamespace(data=zero), H_bathy=SimpleNamespace(data=zero))
    fw = FreshwaterForcing(precip=zero, evap=zero, runoff=zero, ice_fw=zero)
    at = jnp.full(3, constants.T_freeze)
    out = inputs(state, SimpleNamespace(q_net=zero, sw_down=None, chl=None), fw, False,
                 precip_total=zero, precip_snow=zero, T_air_K=at, ocean_sst_K=at)
    np.testing.assert_allclose(out["ocean_dz_top_m"], DZ * eos.rho_0 * eos.c_sw / RC)


def test_heat_given_to_the_whole_cell_freezes_ice_under_full_cover():
    """q_cell_top is not weighted by the open area."""
    cfg = _cfg()
    sst = jnp.full(SHAPE, cfg.T_freeze_ocean)
    kw = dict(q_open_top=jnp.zeros(SHAPE), ocean_dz_top_m=jnp.full(SHAPE, DZ))
    mass = []
    for cell in (0.0, -40.0):
        new, _ = step_sea_ice(_ice(1.0, 1.0), _atm(), sst, jnp.zeros(SHAPE),
                              jnp.zeros(SHAPE), cfg, 1.0, DT,
                              q_cell_top=jnp.full(SHAPE, cell), **kw)
        mass.append(cfg.rho_ice * new.h_ice.data * new.concentration.data)
    np.testing.assert_allclose(mass[1] - mass[0], 40.0 * DT / cfg.L_f, rtol=1e-8)


@pytest.mark.parametrize("n_cat, new_physics", [(2, False), (2, True), (5, True)])
def test_two_categories_full_cover_frazil_is_not_lost(n_cat, new_physics):
    """The thicker categories cover the cell, the thinnest is empty: supercooled
    water still freezes, the ice mass gains what the ocean is given (so the
    compaction keeps the other categories' volume) and the cover stays 1."""
    # "simple" keeps the legacy dynamic path; "lipscomb2001" alone leaves it
    kw = dict(n_categories=n_cat, dynamics="free_drift", itd_remap="simple")
    if new_physics:
        kw.update(itd_remap="lipscomb2001", snow=SnowConfig(enabled=True))
    cfg = _cfg(**kw)
    ice = slab_to_dynamic(_ice(1.0, 1.0))
    cats = lambda f, *v: f.replace(data=jnp.stack(
        [jnp.full(SHAPE, x) for x in v], axis=-1))
    zeros2 = lambda f: cats(f, *[0.0] * n_cat)
    h = [0.0, 2.0] if n_cat == 2 else [0.0, 0.4, 1.0, 2.0, 4.0]
    full = [0.0] + [1.0 / (n_cat - 1)] * (n_cat - 1)
    ice = ice._replace(
        h_ice=cats(ice.h_ice, *h), T_ice=cats(ice.T_ice, *[250.0] * n_cat),
        concentration=cats(ice.concentration, *full), h_snow=zeros2(ice.h_snow),
        S_ice=zeros2(ice.S_ice), pond_area=zeros2(ice.pond_area),
        pond_depth=zeros2(ice.pond_depth))
    zero = jnp.zeros(SHAPE)

    def mass_after(dsst):
        new, out = step_sea_ice(
            ice, _atm(wind=0.0), jnp.full(SHAPE, cfg.T_freeze_ocean + dsst), zero, zero,
            cfg, 1.0, DT, create_latlon_grid(*SHAPE, dtype=jnp.float64),
            q_open_top=zero, ocean_dz_top_m=DZ)
        a = new.concentration.data
        assert np.all(np.asarray(jnp.sum(a, axis=-1)) <= 1.0 + 1e-9)
        return (np.asarray(cfg.rho_ice * jnp.sum(new.h_ice.data * a, axis=-1)),
                np.asarray(out.ocean_heat_extraction))

    (m_cold, q_cold), (m0, q0) = mass_after(-0.5), mass_after(0.0)
    deficit = RC * DZ * 0.5
    np.testing.assert_allclose(m_cold - m0, deficit / cfg.L_f, rtol=1e-8)
    np.testing.assert_allclose(q_cold - q0, -deficit / DT, rtol=1e-8)


@pytest.mark.parametrize("scheme, water_type, skin", [
    ("auto", "II", None), ("jerlov_2band", "I", None), ("jerlov_2band", "III", 0.3),
    ("sweeney_2band", "II", None), ("ohlmann_2003", "II", None)])
def test_top_cell_heat_is_what_the_core_puts_there(scheme, water_type, skin):
    """Against the lat-lon core's own surface forcing, at a live thickness that
    differs from column to column (0 = land)."""
    nz = 4
    dz = jnp.array([2.0, 10.0, 25.0, 0.0])
    # column 1 has one wet cell only: all the light stays in it
    h_k = dz[:, None] * jnp.ones((4, nz)).at[1, 1:].set(0.0)
    q_net, sw = jnp.full(4, -100.0), jnp.full(4, 200.0)
    chl = jnp.full(4, 0.3) if scheme in ("sweeney_2band", "ohlmann_2003") else None
    mask = (dz > 0.0).astype(h_k.dtype)
    z = SimpleNamespace(dz_ref=jnp.full(nz, 10.0), z_half_ref=-10.0 * jnp.arange(nz + 1.0))
    zero = jnp.zeros((4, nz))
    out = _bc_external_surface_forcing(
        zero, zero, zero, zero,
        SimpleNamespace(tau_x=None, tau_y=None, q_net=q_net, sw_down=sw, salt_flux=None, chl=chl),
        zero, zero, zero, zero, h_k, z, jnp.ones(4), None, constants.rho_ocean, mask,
        mask[:, None] * jnp.ones((4, nz)), shortwave_scheme=scheme,
        shortwave_water_type=water_type, shortwave_skin_fraction=skin)
    core = out[2][:, 0] * constants.rho_ocean * constants.c_sw * dz
    mine = top_cell_surface_heat(q_net, sw, h_k, scheme=scheme, water_type=water_type,
                                 skin_fraction=skin, chl=chl)
    np.testing.assert_allclose(mine[:3], core[:3], rtol=1e-9)
    assert mine.dtype == q_net.dtype


def test_top_cell_heat_keeps_float32():
    q = jnp.full(3, -100.0, jnp.float32)
    out = top_cell_surface_heat(q, q * -2.0, jnp.full((3, 2), 10.0, jnp.float64))
    assert out.dtype == jnp.float32
