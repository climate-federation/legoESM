"""``--frazil`` wires the frazil closure into the JRA55 block scan.

Non-vacuous by construction: a column seeded 0.5 K below the freezing point on
its top two levels stays supercooled through one forced step with the flag
off (the slab tile disables the freeze cap and nothing else warms it), and is
lifted to the freezing point with ice deposited in the slab tile with the flag
on, the latent heat matching the ice mass.  Shares the tiny lat-lon JRA55
fixture of the sea-ice scan tests (the block builder is lane-agnostic; the
ico9 launcher selects the flag for MPAS).
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("xarray")
pytest.importorskip("zarr")

_HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "_sea_ice_scan_frazil", _HERE / "test_run_omip_sea_ice_scan.py")
_scan = importlib.util.module_from_spec(_spec)
sys.modules["_sea_ice_scan_frazil"] = _scan
_spec.loader.exec_module(_scan)
run_omip = _scan.run_omip

jax.config.update("jax_enable_x64", True)


def _setup(tmp_path, *, frazil: bool, sea_ice: bool = True, scheme: str = "unesco", H: float = 1000.0,
           lead: str = "ice_skin"):
    cache = _scan._make_synthetic_cache(tmp_path, n_lat=8, n_lon=16, n_records=64)
    grid, z_coord, _, model, _ = _scan._make_tiny_latlon_setup(n_lat=8, n_lon=16)
    T_woa, S_woa = _scan._make_woa_like_targets(grid, nlev=4)
    state = run_omip._init_rest_state("latlon", grid, z_coord, H_max=1000.0)
    state = state._replace(H_bathy=state.H_bathy.replace(data=jnp.full_like(state.H_bathy.data, H)))
    args = _scan._argparse_namespace(jra55_cache=str(cache))
    args.jra55_sea_ice = sea_ice
    args.frazil = frazil
    # "ice_skin" here isolates the frazil closure: under "nemo_qlead" the ice
    # step itself freezes supercooled water (held below, both together).
    args.ice_lead_freeze_source = lead
    args.ice_freeze_scheme = scheme
    js = run_omip._setup_jra55_forcing_state(
        args, grid, "latlon", z_coord=z_coord, T_woa=T_woa, S_woa=S_woa)
    js.setdefault("frazil_z_coord", z_coord)               # for _p_dbar; read only with frazil on
    return model, state, js


def _freezing_C(S, p_dbar, scheme):
    from legoesm import constants
    from legoesm.ocean.eos import freezing_point
    return np.asarray(freezing_point(jnp.asarray(S), jnp.asarray(p_dbar) * 1e4, scheme=scheme)) - constants.T_freeze


def _p_dbar(state, js):
    from legoesm import constants
    from legoesm.ocean.vertical import compute_layer_thickness
    dz = np.asarray(compute_layer_thickness(state.eta.data, state.H_bathy.data, js["frazil_z_coord"]),
                    dtype=np.float64)[3, 5]
    return constants.rho_ocean * constants.g * (np.cumsum(dz) - 0.5 * dz)[:2] * 1e-4


def _supercool(state, js, scheme, j=3, i=5, depth_K=0.5):
    tf_C = _freezing_C(np.asarray(state.S.data)[j, i, :2], _p_dbar(state, js), scheme)
    T = np.asarray(state.T.data).copy()
    T[j, i, :2] = tf_C - depth_K
    return state._replace(T=state.T.replace(data=jnp.asarray(T))), tf_C


@pytest.mark.parametrize("frazil, scheme, H", [
    (False, "unesco", 1000.0), (False, "constant", 1000.0), (True, "unesco", 1000.0), (True, "constant", 1000.0),
    (True, "unesco", 500.0)])     # half the reference thickness: the cells' own pressure counts (0.14 K)
def test_supercooled_column_makes_ice_only_with_frazil(tmp_path, frazil, scheme, H):
    from legoesm import constants
    from legoesm.ocean.vertical import compute_layer_thickness
    model, state, js = _setup(tmp_path, frazil=frazil, scheme=scheme, H=H)
    assert js["enable_frazil"] is frazil
    # This wiring test asserts exact equilibrium. The smooth production
    # default's remelt gap is covered separately by test_frazil_rule5.
    if frazil:
        assert js["frazil_config"].freezing_scheme == scheme
        js["frazil_config"] = js["frazil_config"]._replace(supercooling_switch_width_K=0.0)
    state, tf_C = _supercool(state, js, scheme)
    dt = 300.0
    block_fn = run_omip._build_jra55_block_fn(model, js, dt)
    atm_stack, runoff_stack = run_omip._preload_jra55_forcing_block(0, 1, dt, js)
    ice0 = js["ice_state_init"]
    s1, ice1 = block_fn(state, atm_stack, runoff_stack, jnp.int32(0), ice0)
    T_col = np.asarray(s1.T.data)[3, 5, :2]
    V = lambda ice: np.asarray(ice.h_ice.data) * np.asarray(ice.concentration.data)
    dV = float((V(ice1) - V(ice0))[3, 5])
    assert np.all(np.isfinite(np.asarray(s1.T.data)))
    if not frazil:
        assert np.all(T_col < tf_C), T_col
        assert dV == 0.0
        return
    # The tracer is potential temperature; the closure equilibrates the IN-SITU
    # temperature at the freezing point, so the tracer
    # sits below it by the adiabatic offset.  Invert exactly as the driver does.
    from legoesm.ocean.eos import in_situ_temperature
    # the pressure of the closure: before its ice (metres here) left through sea level
    eta = s1.eta.data + dV * js["ice_config"].rho_ice / model.config.rho_0
    p_dbar = _p_dbar(s1._replace(eta=s1.eta.replace(data=eta)), js)
    tf_C = _freezing_C(np.asarray(s1.S.data)[3, 5, :2], p_dbar, scheme)      # saltier after freezing
    T_insitu = np.asarray(in_situ_temperature(
        jnp.asarray(np.asarray(s1.S.data)[3, 5, :2]), jnp.asarray(T_col), jnp.asarray(p_dbar)))
    # Water from the level below replaces what froze.  It is at the freezing point of its
    # own pressure, colder than that of the level above: allow its share of the layer.
    h1 = np.asarray(compute_layer_thickness(s1.eta.data, s1.H_bathy.data, js["frazil_z_coord"]))[3, 5]
    share = dV * js["ice_config"].rho_ice / model.config.rho_0 / h1[0]
    assert np.all(T_insitu >= tf_C - 1e-4 - share * (tf_C[0] - tf_C[1])), (T_col, T_insitu)
    assert dV > 0.0, dV
    # Enthalpy closure at the column, against the frazil-off trajectory so the
    # forced step's own heating cancels: rho*cp*d(sum(T*h)) == Lf * ice mass.
    model0, state0, js0 = _setup(tmp_path / "off", frazil=False, scheme=scheme, H=H)
    state0, _ = _supercool(state0, js0, scheme)
    s0, _ = run_omip._build_jra55_block_fn(model0, js0, dt)(
        state0, atm_stack, runoff_stack, jnp.int32(0), js0["ice_state_init"])
    h0 = np.asarray(compute_layer_thickness(s0.eta.data, s0.H_bathy.data, js["frazil_z_coord"]))[3, 5]
    q_ocean = constants.rho_ocean * constants.c_sw * float(
        np.sum(np.asarray(s1.T.data)[3, 5] * h1 - np.asarray(s0.T.data)[3, 5] * h0))
    ice_mass = dV * js["ice_config"].rho_ice
    # The closure conserves cp*M*T with the frozen mass leaving the liquid.
    q_ice = ice_mass * constants.L_f
    assert q_ocean == pytest.approx(q_ice, rel=5e-3), (q_ocean, q_ice)
    # Water: the frozen mass left the column through sea level.
    d_eta = float((np.asarray(s1.eta.data) - np.asarray(s0.eta.data))[3, 5])
    assert d_eta == pytest.approx(-ice_mass / model.config.rho_0, rel=1e-6)
    # Nothing happens away from the seeded column.
    assert float(np.abs(V(ice1) - V(ice0)).sum()) == pytest.approx(abs(dV), rel=1e-12)


def test_frazil_requires_the_slab_tile(tmp_path):
    with pytest.raises(SystemExit, match="requires --jra55-sea-ice"):
        _setup(tmp_path, frazil=True, sea_ice=False)


@pytest.mark.parametrize("lead", ["ice_skin", "nemo_qlead"])
def test_ice_from_the_water_books_water_salt_and_latent_heat_once(tmp_path, lead):
    """Frazil against the same step without it, on the layers as they are afterwards.

    The column has one temperature and nearly one salinity; the layered one is below."""
    _budget(tmp_path, layered=False, lead=lead)


def test_ice_takes_its_water_from_the_layer_that_froze(tmp_path):
    """Cold fresh water on warm salty water (#3505): the ice leaves with the salt and heat
    of the frozen layer, not with those of the column mean."""
    _budget(tmp_path, layered=True)


def _budget(tmp_path, layered, lead="ice_skin"):
    from legoesm import constants
    from legoesm.ocean.vertical import compute_layer_thickness

    def run(frazil, lead=lead):
        model, state, js = _setup(tmp_path / f"{frazil}{lead}", frazil=frazil, lead=lead)
        model = type(model)(model.grid, model.z_coord,
                            model.config._replace(fix_volume=False))
        if frazil:
            js["frazil_config"] = js["frazil_config"]._replace(supercooling_switch_width_K=0.0)
        # one temperature in the column: no heat moves with the thickness
        tf_C = _freezing_C(np.asarray(state.S.data)[3, 5, :1], _p_dbar(state, js)[:1], "unesco")
        T = np.asarray(state.T.data).copy()
        T[3, 5, :] = tf_C - 0.05
        if layered:
            T[3, 5, 1:] = 3.0
            S = np.asarray(state.S.data).copy()
            S[3, 5, 1:] += 3.0
            state = state._replace(S=state.S.replace(data=jnp.asarray(S)))
        state = state._replace(T=state.T.replace(data=jnp.asarray(T)))
        atm, runoff = run_omip._preload_jra55_forcing_block(0, 1, 300.0, js)
        ice0 = js["ice_state_init"]
        s, ice = run_omip._build_jra55_block_fn(model, js, 300.0)(
            state, atm, runoff, jnp.int32(0), ice0)
        h = np.asarray(compute_layer_thickness(s.eta.data, s.H_bathy.data, model.z_coord),
                       dtype=np.float64)
        # whole-grid sums (area weighted, in units of the seeded column): the
        # step's barotropic flow moves the withdrawn water to the neighbours
        area = np.asarray(model.grid.area_T, dtype=np.float64)
        w = area / area[3, 5]
        total = lambda x: float((x * w).sum())
        m = [total(np.asarray(i.h_ice.data) * np.asarray(i.concentration.data))
             * js["ice_config"].rho_ice for i in (ice0, ice)]
        rho = model.config.rho_0
        return (m[1] - m[0], rho * total(h.sum(-1)), rho * 1e-3 * total((h * np.asarray(s.S.data)).sum(-1)),
                rho * constants.c_sw * total((h * np.asarray(s.T.data)).sum(-1)),
                float(np.asarray(s.S.data)[3, 5].mean()))

    ice, water, salt, heat, S = run(True)
    # reference: the same step forming no ice at all ("ice_skin" over open water, no closure)
    none, water0, salt0, heat0, _ = run(False, "ice_skin")
    assert none == 0.0 < ice
    assert water - water0 == pytest.approx(-ice, rel=1e-6)
    assert abs(salt - salt0) < 1e-2 * (1e-3 * S * ice)
    assert heat - heat0 == pytest.approx(constants.L_f * ice, rel=5e-3)
    if lead == "nemo_qlead":
        # the ice step alone freezes the supercooled top cell; the closure after
        # it finds nothing left, so the water is frozen once, not twice
        alone = run(False, lead)
        assert alone[0] == pytest.approx(ice, rel=1e-6)
        assert alone[1] - water0 == pytest.approx(-ice, rel=1e-6)
        assert alone[3] - heat0 == pytest.approx(constants.L_f * ice, rel=5e-3)


def _one_step(tmp_path, frazil, top_K, deep_K):
    """One nemo_qlead step with the top two layers at their freezing points plus
    ``top_K`` / ``deep_K``: (ice gained [kg/m2, grid sum], heat of the ocean
    [J/m2, grid sum], supercooling left in the two layers [K])."""
    from legoesm import constants
    from legoesm.ocean.vertical import compute_layer_thickness

    model, state, js = _setup(tmp_path / f"{frazil}{top_K}{deep_K}", frazil=frazil,
                              lead="nemo_qlead")
    model = type(model)(model.grid, model.z_coord, model.config._replace(fix_volume=False))
    if frazil:
        # "direct": ice frozen at depth goes up unmelted, so it can be counted
        js["frazil_config"] = js["frazil_config"]._replace(
            supercooling_switch_width_K=0.0, rising_frazil="direct")
    tf = _freezing_C(np.asarray(state.S.data)[3, 5, :2] + np.array([0.0, 3.0]),
                     _p_dbar(state, js), "unesco")
    T = np.asarray(state.T.data).copy()
    T[3, 5, :2] = tf + np.array([top_K, deep_K])
    S = np.asarray(state.S.data).copy()
    S[3, 5, 1:] += 3.0                     # salt keeps the warm water on top
    state = state._replace(T=state.T.replace(data=jnp.asarray(T)),
                           S=state.S.replace(data=jnp.asarray(S)))
    atm, runoff = run_omip._preload_jra55_forcing_block(0, 1, 300.0, js)
    ice0 = js["ice_state_init"]
    s, ice = run_omip._build_jra55_block_fn(model, js, 300.0)(
        state, atm, runoff, jnp.int32(0), ice0)
    area = np.asarray(model.grid.area_T, dtype=np.float64)
    w = area / area[3, 5]
    V = lambda i: np.asarray(i.h_ice.data) * np.asarray(i.concentration.data)
    mass = js["ice_config"].rho_ice * float(((V(ice) - V(ice0)) * w).sum())
    h = np.asarray(compute_layer_thickness(s.eta.data, s.H_bathy.data, model.z_coord))
    heat = model.config.rho_0 * constants.c_sw * float(((h * np.asarray(s.T.data)).sum(-1) * w).sum())
    tf1 = _freezing_C(np.asarray(s.S.data)[3, 5, :2], _p_dbar(s, js), "unesco")
    return mass, heat, np.maximum(tf1 - np.asarray(s.T.data)[3, 5, :2], 0.0)


def test_lead_ice_and_frazil_freeze_each_supercooled_layer_once(tmp_path):
    """--frazil with the default nemo_qlead (#3520 with #3505): the ice step
    runs first and freezes the TOP cell's deficit, the closure after the ocean
    step freezes what is left, at any depth."""
    from legoesm import constants
    step = lambda frazil, top, deep: _one_step(tmp_path, frazil, top, deep)
    warm, cold = 0.02, -0.05
    # top cell only: the closure adds nothing (not frozen twice)
    top_on, top_off = step(True, cold, warm), step(False, cold, warm)
    assert top_on[0] == pytest.approx(top_off[0], rel=1e-6)
    assert top_off[0] > 0.0
    # deeper cell only: the ice step does not see it, the closure does
    deep_on, deep_off = step(True, warm, cold), step(False, warm, cold)
    assert deep_off[0] == 0.0 < deep_on[0]
    assert deep_off[2][1] > 0.01 and deep_on[2][1] < 2e-3
    # both: the two shares add, nothing is left below freezing, and the ocean
    # gained the latent heat of all of it
    both_on, both_off = step(True, cold, cold), step(False, cold, cold)
    assert both_off[0] < both_on[0]
    assert np.all(both_on[2] < 2e-3), both_on[2]
    assert both_on[1] - both_off[1] == pytest.approx(
        constants.L_f * (both_on[0] - both_off[0]), rel=2e-2)


@pytest.mark.parametrize("closure", ["none", "real_freshwater"])
def test_frazil_needs_a_volume_that_takes_its_water(tmp_path, closure):
    model, _, js = _setup(tmp_path, frazil=True)
    model = type(model)(model.grid, model.z_coord, model.config._replace(
        freshwater_closure=closure, fix_volume=False))
    with pytest.raises(ValueError, match="out of the sea level"):
        run_omip._build_jra55_block_fn(model, js, 300.0)
