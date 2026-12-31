"""#3483: over an ocean with salinity, sea ice freezes at the point of the surface salinity
in run_omip.py and in the coupled driver; the fixed -1.8 C only where it is named."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import textwrap
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.coupler.config import CouplerConfig
from legoesm.coupler.coupler import make_coupler
from legoesm.coupler.ocean_forcing import omip_sea_ice_surface_forcing
from legoesm.driver.coupled_config import CoupledConfig
from legoesm.driver.coupled_esm_driver import CoupledESMDriver
from legoesm.ice.config import SeaIceConfig
from legoesm.land.config import LandConfig
from legoesm.ocean.eos import freezing_point, ice_freezing_temperature_K

_HERE = Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location("_frz_" + name, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


tile = _load("test_omip_sea_ice_coupling")
owns = _load("test_coupler_atm_owns")
S_ROW = jnp.asarray([5.0, 15.0, 30.0, 35.0])


@pytest.fixture(autouse=True)
def _fp64():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _new_ice(scheme):
    """Open water at -1 C, salinities 5..35, a cold dark sky."""
    S = jnp.broadcast_to(S_ROW, tile.SHAPE)
    atm = tile._atm(240.0)._replace(sw_down=jnp.zeros(tile.SHAPE), lw_down=jnp.full(tile.SHAPE, 150.0))
    sf0, fw0 = tile._open_ocean_forcing()
    ice0, cfg = tile._ice_state(0.0, 0.0, 271.0), SeaIceConfig()
    ice, fw, sf = omip_sea_ice_surface_forcing(
        ice_state=ice0, ice_config=cfg, atm=atm, ocean_sst_K=jnp.full(tile.SHAPE, constants.T_freeze - 1.0),
        open_ocean_sf=sf0, open_ocean_fw=fw0, dt=tile.DT,
        ocean_freezing_temperature_K=ice_freezing_temperature_K(S, scheme, 1.0))
    return np.asarray(ice.h_ice.data * ice.concentration.data) * cfg.rho_ice, ice, fw, sf, sf0, cfg


def test_new_ice_follows_the_salinity_and_its_water_and_heat_close():
    mass, ice, fw, sf, sf0, cfg = _new_ice("unesco")
    freezes = np.asarray(freezing_point(S_ROW, scheme="unesco")) >= constants.T_freeze - 1.0
    assert 0 < freezes.sum() < 4
    np.testing.assert_array_equal(mass > 0, np.broadcast_to(freezes, mass.shape))
    np.testing.assert_allclose(np.asarray(fw.ice_fw) * tile.DT + mass, 0.0, atol=1e-10)
    exchange = np.asarray(sf.q_net - (1.0 - ice.concentration.data) * sf0.q_net)
    np.testing.assert_allclose(np.abs(exchange) * tile.DT, cfg.L_f * mass, rtol=1e-10, atol=1e-6)
    assert not np.any(_new_ice("constant")[0] > 0)          # -1 C is above the fixed -1.8 C


@pytest.mark.parametrize("owned", [False, True])
def test_coupler_hands_the_point_to_the_ice_tile(owned):
    """Open water at 271.5 K freezes when its own point is 272 K, not at the fixed 271.35 K."""
    step = make_coupler(CouplerConfig(), LandConfig(), owns.ICE_CFG, owns.LAKE_CFG,
                        **(dict(atm_owns=("land", "ocean")) if owned else {}))
    s0 = owns._state()
    kw = dict(owned_forcing=owns._booked_from(s0, 0.0, 150.0)) if owned else {}

    def ice(T_f):
        return np.asarray(step(s0, owns._forcing(sw=0.0, lw=150.0), owns.TILES, owns.SST, owns.ZU, owns.ZU,
                               owns.DT, ocean_freezing_temperature_K=T_f, **kw)[0].ice.concentration.data)
    open_water = np.asarray(s0.ice.concentration.data) == 0
    fixed = ice(None)
    assert not np.any(fixed[open_water] > 0)
    np.testing.assert_array_equal(fixed, ice(jnp.full(owns.SHAPE, constants.T_freeze_ocean)))
    assert np.all(ice(jnp.full(owns.SHAPE, 272.0))[open_water] > 0)


def _driver(scheme="unesco", dynamic=True, S=None, wet=None, o2a=None):
    d = SimpleNamespace(coupled_cfg=CoupledConfig(ice_freeze_scheme=scheme), _is_dynamic_ocean=dynamic,
                        _ocean_spmd_mesh=None, _ocean_land_mask=wet, _grid_remapper=SimpleNamespace(o2a=o2a),
                        _ocean_state=SimpleNamespace(S=SimpleNamespace(data=S)))
    for n in ("_ice_freeze_scheme", "_ocean_freezing_point_K"):
        setattr(d, n, getattr(CoupledESMDriver, n).__get__(d))
    return d


def test_driver_point_is_the_default_from_the_surface_salinity():
    assert CoupledConfig().ice_freeze_scheme == "unesco"
    S = jnp.stack([S_ROW, S_ROW + 20.0], -1)                # the deep level must not be read
    wet = jnp.asarray([1.0, 1.0, 1.0, 0.0])
    got = np.asarray(_driver(S=S, wet=wet)._ocean_freezing_point_K())
    np.testing.assert_allclose(got[:3], np.asarray(freezing_point(S_ROW, scheme="unesco"))[:3], atol=1e-12)
    assert got[3] == constants.T_freeze_ocean               # land keeps the fixed value
    assert _driver("constant", S=S, wet=wet)._ocean_freezing_point_K() is None
    assert _driver(dynamic=False)._ocean_freezing_point_K() is None      # slab: no salinity


def test_remap_is_the_mean_of_the_wet_cells():
    """All-sea cells: the map of the SST, so water at its point stays at it.  Coast: no land
    value enters.  No water: the fixed value."""
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.coupler.grid_remap import attach_wet_masks, make_grid_remapper, remap_field
    atm, ocn = create_latlon_grid(8), create_latlon_grid(16)
    shape = ocn.grid_shape_2d
    S = 34.0 - 20.0 * np.random.default_rng(0).random(shape)
    wet = np.ones(shape); wet[:, : shape[1] // 2 + 1] = 0.0          # an odd coast cuts coarse cells
    r = attach_wet_masks(make_grid_remapper(atm, ocn), atm, ocn, jnp.asarray(wet))
    got = np.asarray(_driver(S=jnp.asarray(S)[..., None], wet=jnp.asarray(wet), o2a=r.o2a)._ocean_freezing_point_K())
    own = freezing_point(jnp.asarray(S), scheme="unesco")
    share = np.asarray(remap_field(jnp.asarray(wet), r.o2a))
    sea, coast = share > 1 - 1e-12, (share > 1e-12) & (share < 1 - 1e-12)
    assert sea.any() and coast.any() and (share == 0).any()
    np.testing.assert_allclose(got[sea], np.asarray(remap_field(own, r.o2a))[sea], atol=1e-10)
    np.testing.assert_array_equal(got[share == 0], constants.T_freeze_ocean)
    # another salinity on land changes nothing; one salinity in the sea gives its point exactly
    point = lambda S: np.asarray(_driver(S=jnp.asarray(np.where(wet > 0, S, 60.0))[..., None],
                                         wet=jnp.asarray(wet), o2a=r.o2a)._ocean_freezing_point_K())
    np.testing.assert_array_equal(point(S), got)
    np.testing.assert_allclose(point(5.0)[coast], float(freezing_point(jnp.asarray(5.0), scheme="unesco")), atol=1e-10)


def test_both_coupled_lanes_pass_the_point():
    calls = [n for f in (CoupledESMDriver._owned_segment, CoupledESMDriver._segment_hook)
             for n in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(f))))
             if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "_step_surface"]
    assert len(calls) == 2
    for c in calls:
        assert "_ocean_freezing_point_K" in ast.dump(
            next(k.value for k in c.keywords if k.arg == "ocean_freezing_temperature_K"))


def test_coupled_checkpoint_names_the_scheme_and_says_when_it_changes(tmp_path, caplog):
    t1 = _load("test_track1_coupled_spmd_and_ad")
    d = t1._make_stub_driver(tmp_path, t1._flat_ocean_config(), ocean_spmd=False)
    arrays = d.coupled_checkpoint_arrays()
    assert str(arrays["_ckpt_freezing_scheme"]) == "unesco"
    p = tmp_path / "coupled_day_0001.npz"

    def warnings():
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            d.load_coupled_checkpoint(1.0, tmp_path)
        return [r.getMessage() for r in caplog.records if "freezing point" in r.getMessage()]
    np.savez(p, **arrays)
    assert warnings() == []
    np.savez(p, **{k: v for k, v in arrays.items() if k != "_ckpt_freezing_scheme"})
    assert "'constant'" in warnings()[0]                    # made before the option: fixed value
    np.savez(p, **{**arrays, "_ckpt_freezing_scheme": np.asarray("linear_S")})
    assert "'linear_S'" in warnings()[0]


def test_cli_and_unknown_scheme():
    from scripts.run import run_coupled, run_omip
    assert run_omip.parse_args(["--grid", "latlon"]).ice_freeze_scheme == "unesco"
    assert run_omip.parse_args(["--grid", "latlon", "--ice-freeze-scheme", "constant"]).ice_freeze_scheme == "constant"
    src = inspect.getsource(run_coupled)
    assert '"--ice-freeze-scheme"' in src and 'overrides["ice_freeze_scheme"]' in src
    assert "ice_freeze_scheme not in VALID_FREEZE_SCHEMES" in inspect.getsource(CoupledESMDriver)


scan = _load("test_run_omip_sea_ice_scan")


def _interp_step(ro, model, state, js, *ice, **raw):
    """One step of the driver's default loop (forcing interpolated in the scan); ``raw``
    replaces forcing records by a number."""
    stack, runoff, meta = ro._preload_jra55_raw_records(0, 1, 300.0, js)
    stack = {**stack, **{k: jnp.full_like(stack[k], v) for k, v in raw.items()}}
    return ro._build_jra55_block_fn_interp(model, js, 300.0)(1)(
        state, stack, runoff, meta["record_days"], jnp.float64(meta["block_start_day"]),
        jnp.float64(meta["block_start_day_forcing"]), *ice)


@pytest.mark.parametrize("scheme", ["unesco", "constant"])
def test_run_omip_freeze_cap_uses_the_salinity(tmp_path, scheme):
    model, state, js = scan._setup(tmp_path, sea_ice=False)
    js["ice_freeze_scheme"] = scheme
    state = state._replace(T=state.T.replace(data=state.T.data.at[..., 0].set(-5.0)),
                           S=state.S.replace(data=state.S.data.at[..., 0].add(-10.0)))
    ro = scan.run_omip
    atm, runoff = ro._preload_jra55_forcing_block(0, 1, 300.0, js)
    zone = np.asarray(js["sponge_gamma_2d"]) > 0
    for new in (ro._build_jra55_block_fn(model, js, 300.0)(state, atm, runoff, jnp.int32(0)),
                _interp_step(ro, model, state, js),
                ro._apply_freeze_cap(state, js)):
        S0 = new.S.data[..., 0]
        want = (np.full(S0.shape, constants.T_freeze_ocean) if scheme == "constant"
                else np.asarray(freezing_point(S0, scheme=scheme))) - constants.T_freeze
        assert zone.any()
        np.testing.assert_allclose(np.asarray(new.T.data[..., 0])[zone], want[zone], atol=1e-10)


def test_run_omip_ice_tile_uses_the_salinity(tmp_path):
    """Both JRA55 loops make ice in brackish water at -1 C that the fixed point leaves open."""
    ro = scan.run_omip
    model, state, js = scan._setup(tmp_path, sea_ice=True)
    state = state._replace(T=state.T.replace(data=state.T.data.at[..., 0].set(-1.0)),
                           S=state.S.replace(data=state.S.data.at[..., 0].set(5.0)))
    atm, runoff = ro._preload_jra55_forcing_block(0, 1, 300.0, js)
    atm = {**atm, **{k: jnp.full_like(atm[k], v) for k, v in
                     dict(T_lowest=250.0, q_lowest=1e-4, lw_down=150.0, sw_down=0.0).items()}}   # polar night

    def ice(scheme):
        js["ice_freeze_scheme"] = scheme
        for new in (ro._build_jra55_block_fn(model, js, 300.0)(
                        state, atm, runoff, jnp.int32(0), js["ice_state_init"]),
                    _interp_step(ro, model, state, js, js["ice_state_init"], tas=250.0, huss=1e-4, rlds=150.0, rsds=0.0)):
            yield np.asarray(new[1].concentration.data)
    for fixed, own in zip(ice("constant"), ice("unesco")):
        assert not np.any(fixed > 0) and np.any(own > 0)


def test_run_omip_restart_names_the_scheme(tmp_path, monkeypatch):
    ro = scan.run_omip
    _, state, _ = scan._setup(tmp_path, sea_ice=False)
    for scheme in (None, "unesco"):
        monkeypatch.setattr(ro, "_FREEZING_SCHEME", [scheme])
        f = ro._save_restart(state, 1.0, 3, tmp_path / str(scheme))
        ro._join_restart_writer()
        with np.load(f) as z:
            assert ("freezing_scheme" in z) == (scheme is not None)
            assert scheme is None or str(z["freezing_scheme"]) == scheme
