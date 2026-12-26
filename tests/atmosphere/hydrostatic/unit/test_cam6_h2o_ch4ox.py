"""CAM6 prescribed H2O source from CH4 oxidation: unit conversion, water and
dry-mass budget through the MPAS lane's physics water-mass application, the
offline adapter (CAM fill_in_months, linear-p), the reader and the
per-step time blend and linear-p interpolation."""
from __future__ import annotations

import importlib.util
import pathlib

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.cam6_h2o_ch4ox import (  # noqa: E402
    h2o_ch4ox_on_levels, h2o_ch4ox_tendency, make_cam6_h2o_ch4ox_physics,
)
from legoesm.grids.vertical import make_cam6_l32_levels  # noqa: E402

xr = pytest.importorskip("xarray")
_PY = pathlib.Path(__file__).resolve().parents[4] / "scripts" / "data" / "adapt_cesm_forcing.py"


def _adapter():
    spec = importlib.util.spec_from_file_location("adapt_cesm_forcing", _PY)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _column(ncol=5, scale=1.0e3):
    coord = make_cam6_l32_levels()
    rng = np.random.default_rng(1)
    p_s = jnp.asarray(9.6e4 + 6e3 * rng.random(ncol))
    nlev = coord.n_levels
    T = jnp.asarray(200.0 + 90.0 * np.linspace(0.0, 1.0, nlev)[None, :]
                    + rng.standard_normal((ncol, nlev)))
    prod = jnp.asarray(scale * rng.random((ncol, nlev)))       # molecules/cm3/s
    return coord, p_s, T, prod


_PLEV = np.array([50.0, 3.0e3, 2.0e4, 6.0e4, 9.0e4])   # file levels, Pa


def _records(ncol, scale, w=0.3):
    """Two bracketing records on ``_PLEV`` and the step's time weight."""
    rng = np.random.default_rng(2)
    lo, hi = scale * rng.random((2, ncol, _PLEV.size))
    return {"h2o_ch4ox_lo": jnp.asarray(lo), "h2o_ch4ox_hi": jnp.asarray(hi),
            "h2o_ch4ox_plev": jnp.asarray(_PLEV), "h2o_ch4ox_w": jnp.asarray(w)}


def _by_hand(f, p_full):
    """Time blend and per-column np.interp (linear p, end values held)."""
    rec = np.asarray(f["h2o_ch4ox_lo"]) + float(f["h2o_ch4ox_w"]) * (
        np.asarray(f["h2o_ch4ox_hi"]) - np.asarray(f["h2o_ch4ox_lo"]))
    return np.stack([np.interp(np.asarray(p_full)[i], _PLEV, rec[i])
                     for i in range(rec.shape[0])])


def test_on_levels_is_time_blend_then_linear_p():
    coord, p_s, _, _ = _column()
    f = _records(p_s.size, 1.0)
    p_full = coord.pressure_at_full(p_s)
    got = h2o_ch4ox_on_levels(f["h2o_ch4ox_lo"], f["h2o_ch4ox_hi"],
                              f["h2o_ch4ox_w"], f["h2o_ch4ox_plev"], p_full)
    np.testing.assert_allclose(np.asarray(got), _by_hand(f, p_full), rtol=1e-13)


def test_column_water_equals_molecules_produced():
    """sum_k dq/dt dp/g [kg/m2/s] = molecules produced per m2 per s times the
    H2O molecular mass, the layer depth from hydrostatic balance on the ideal
    gas counted in molecules (dz = dp k_B T N_A / (g p M_dry))."""
    coord, p_s, T, prod = _column()
    p = coord.pressure_at_full(p_s)
    dp = coord.layer_thickness_dp(p_s)
    got = jnp.sum(h2o_ch4ox_tendency(prod, T, p) * dp, -1) / constants.g
    dz = dp * constants.k_B * T * constants.N_A / (constants.g * p * constants.M_dry)
    want = jnp.sum(prod * 1.0e6 * dz, -1) * constants.M_h2o / constants.N_A
    np.testing.assert_allclose(np.asarray(got), np.asarray(want), rtol=1e-13, atol=0)
    assert float(jnp.min(got)) > 0.0


def test_lane_water_mass_routing_closes():
    """RULE 0: one step through the lane's apply_physics_water_mass gains
    exactly dt * column production in water, keeps dry mass, and the module
    leaves T and the surface-pressure tendency untouched."""
    from types import SimpleNamespace

    from legoesm.core.conservation import apply_physics_water_mass
    from legoesm.core.field import Field
    coord, p_s, T, _ = _column()                 # records 1e9: >> fp64 cancellation
    dt = 1800.0
    q = jnp.full(T.shape, 4.0e-6)
    fld = lambda x, n: Field(data=x, name=n, dims=("cell", "lev"), units="")  # noqa: E731
    state = SimpleNamespace(
        T=fld(T, "T"), p_s=Field(data=p_s, name="p_s", dims=("cell",), units="Pa"),
        u=fld(jnp.zeros_like(T), "u"), v=None,
        phis=Field(data=jnp.zeros_like(p_s), name="phis", dims=("cell",), units=""),
        tracers={"q_v": fld(q, "q_v"), "q_c": fld(jnp.zeros_like(q), "q_c")})
    f = _records(p_s.size, 1.0e9)
    prod = jnp.asarray(_by_hand(f, coord.pressure_at_full(p_s)))
    tend = make_cam6_h2o_ch4ox_physics()(state, None, coord, forcing=f)
    assert float(jnp.max(jnp.abs(tend.dT_dt.data))) == 0.0
    assert float(jnp.max(jnp.abs(tend.dp_s_dt.data))) == 0.0
    tr, ps1 = apply_physics_water_mass(
        {k: v.data for k, v in state.tracers.items()},
        tend.tracer_tendencies, p_s + dt * tend.dp_s_dt.data, coord, dt)

    def masses(trs, ps):
        dp = coord.layer_thickness_dp(ps)
        w = sum(trs[k] for k in ("q_v", "q_c"))
        return jnp.sum(w * dp, -1) / constants.g, jnp.sum((1.0 - w) * dp, -1) / constants.g

    w0, d0 = masses({k: v.data for k, v in state.tracers.items()}, p_s)
    w1, d1 = masses(tr, ps1)
    dp0 = coord.layer_thickness_dp(p_s)
    produced = dt * jnp.sum(prod * 1.0e6 * dp0 * constants.k_B * T
                            / (constants.g * coord.pressure_at_full(p_s)), -1
                            ) * constants.M_h2o / constants.M_dry
    np.testing.assert_allclose(np.asarray(w1 - w0), np.asarray(produced), rtol=1e-10, atol=0)
    np.testing.assert_allclose(np.asarray(d1), np.asarray(d0), rtol=1e-14, atol=0)


def test_physics_refuses_missing_forcing():
    coord, p_s, T, _ = _column()
    from types import SimpleNamespace

    from legoesm.core.field import Field
    state = SimpleNamespace(T=Field(data=T, name="T", dims=("c", "l"), units="K"),
                            p_s=Field(data=p_s, name="p_s", dims=("c",), units="Pa"))
    with pytest.raises(ValueError, match="no h2o_ch4ox forcing"):
        make_cam6_h2o_ch4ox_physics()(state, None, coord, forcing={})
    state.tracers = {}
    with pytest.raises(ValueError, match="needs a q_v tracer"):
        make_cam6_h2o_ch4ox_physics()(state, None, coord,
                                      forcing=_records(p_s.size, 1.0))


def test_fill_in_months_is_cams_year_weight():
    m = _adapter()
    fy = np.repeat([1970, 1980, 2010, 2013, 2015], 12)
    fm = np.tile(np.arange(1, 13), 5)
    i1, i2, w = m.cam_fill_in_months(fy, fm, 1979, 7)
    assert (fy[i1], fy[i2], fm[i1], fm[i2]) == (1970, 1980, 7, 7) and w == pytest.approx(0.1)
    assert m.cam_fill_in_months(fy, fm, 2014, 1)[2] == 0.5
    i1, i2, w = m.cam_fill_in_months(fy, fm, 1980, 3)
    assert i1 == i2 and w == 1.0
    with pytest.raises(ValueError, match="brackets"):
        m.cam_fill_in_months(fy, fm, 1969, 1)


def _source_ds():
    """Two decadal years, 3 hybrid levels, 2 lat x 4 lon, PS varying in lon."""
    hyam = np.array([0.001, 0.05, 0.0]); hybm = np.array([0.0, 0.3, 0.95])
    lat = np.array([-30.0, 30.0]); lon = np.arange(4) * 90.0
    date = np.array([y * 10000 + mo * 100 + 16 for y in (1970, 1980) for mo in range(1, 13)])
    lev = np.arange(3)
    val = np.zeros((24, 3, 2, 4))
    val[:12] = 100.0
    val[12:] = 200.0 + np.arange(3)[None, :, None, None] * 10.0 + lon[None, None, None, :] / 90.0
    ps = np.broadcast_to(1.0e5 + (lon - 135.0) * 10.0, (24, 2, 4)).copy()
    return xr.Dataset(
        {"CH4_CHML": (("time", "lev", "lat", "lon"), val, {"units": "/cm3/s"}),
         "PS": (("time", "lat", "lon"), ps), "hyam": (("lev",), hyam),
         "hybm": (("lev",), hybm), "P0": ((), 1.0e5),
         "date": (("time",), date),
         "time": (("time",), np.full(24, 59783.5), {"units": "days since 0001-01-01"})},
        coords={"lat": lat, "lon": lon, "lev": lev})


def test_adapter_fills_years_linear_p_zonal_mean_and_dates(tmp_path):
    m = _adapter()
    out = m.adapt_h2o_ch4ox(_source_ds(), 1979, 1980)
    assert out["H2O_CH4OX"].dims == ("time", "plev", "lat")
    assert out.sizes["time"] == 24
    np.testing.assert_allclose(out["time"].values[0], (1979 - 1850) * 365 + 15)
    np.testing.assert_allclose(out["plev"].values, [100.0, 5000.0 + 3.0e4, 9.5e4])
    x = out["H2O_CH4OX"].values
    # top level: pure pressure, exact; 1979 = 0.1*1970 + 0.9*1980, zonal mean
    np.testing.assert_allclose(x[:12, 0, :], 0.1 * 100.0 + 0.9 * (200.0 + 1.5), rtol=1e-14)
    np.testing.assert_allclose(x[12:, 0, :], 200.0 + 1.5, rtol=1e-14)
    # mid level: linear in p from each column's own PS (not log-p)
    src = _source_ds()
    want = []
    for j in range(4):
        pcol = src.hyam.values * 1e5 + src.hybm.values * src.PS.values[12, 0, j]
        want.append(np.interp(3.5e4, pcol, src.CH4_CHML.values[12, :, 0, j]))
    np.testing.assert_allclose(x[0, 1, 0], 0.1 * 100.0 + 0.9 * np.mean(want), rtol=1e-12)
    f = tmp_path / "h2o.nc"
    out.to_netcdf(f)
    from legoesm.forcing.external import h2o_ch4ox_records, h2o_ch4ox_time_index
    lat_rad = jnp.deg2rad(jnp.array([30.0]))
    p_mid = jnp.array([[100.0, 0.5 * (5000.0 + 3.5e4) + 0.5 * 100.0, 2.0e5]])
    # every step, not every day: 1979-07-16 00 UTC is record 6, 12 UTC is
    # half a day further along the 31-day bracket to 1979-08-16
    assert h2o_ch4ox_time_index(str(f), 196.0, 1979) == pytest.approx(6.0, abs=1e-12)
    assert h2o_ch4ox_time_index(str(f), 196.5, 1979) == pytest.approx(6.0 + 0.5 / 31.0,
                                                                      abs=1e-12)
    lo, hi, plev = h2o_ch4ox_records(str(f), 6, lat_rad)
    np.testing.assert_allclose(hi[0], x[7, :, 1], rtol=1e-12)
    got = np.asarray(h2o_ch4ox_on_levels(jnp.asarray(lo), jnp.asarray(hi), 0.0,
                                         jnp.asarray(plev), p_mid))
    xj = x[6, :, 1]                     # 1979-07-16, lat 30
    np.testing.assert_allclose(got[0, 0], xj[0], rtol=1e-12)
    w = (p_mid[0, 1] - 100.0) / (3.5e4 - 100.0)
    np.testing.assert_allclose(got[0, 1], (1 - w) * xj[0] + w * xj[1], rtol=1e-12)
    np.testing.assert_allclose(got[0, 2], xj[2], rtol=1e-12)
    # a one-year file serves that year, and is never cycled into the next
    f1 = tmp_path / "h2o_1979.nc"
    m.adapt_h2o_ch4ox(_source_ds(), 1979, 1979).to_netcdf(f1)
    assert h2o_ch4ox_time_index(str(f1), 196.0, 1979) == pytest.approx(6.0, abs=1e-12)
    with pytest.raises(ValueError, match="outside its coverage"):
        h2o_ch4ox_time_index(str(f1), 400.0, 1979)


def test_make_physics_adds_source_only_on_mpas():
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    with pytest.raises(ValueError, match="MPAS column lane"):
        make_physics(PhysicsConfig(cam6_h2o_ch4ox=True), model_type="hydrostatic", dt=300.0)


def test_validate_strict_refuses_source_off_column_lane():
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="cam6_h2o_ch4ox_file runs only"):
        ExperimentConfig(cam6_h2o_ch4ox_file="/x.nc").validate_strict()


def test_two_methane_water_sources_are_refused():
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.methane_oxidation import MethoxConfig
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="both methane water sources"):
        make_physics(PhysicsConfig(cam6_h2o_ch4ox=True, methox=MethoxConfig(enabled=True)),
                     model_type="mpas", dt=300.0)
    with pytest.raises(ValueError, match="both methane water sources"):
        ExperimentConfig(cam6_h2o_ch4ox_file="/x.nc", ifs_methox=True).validate_strict()


def test_column_loop_refreshes_the_source_when_it_is_the_only_forcing():
    """Every ``if`` enclosing the per-step refresh in the MPAS column loop
    admits a run whose only external forcing is the source (else physics
    raises "no h2o_ch4ox forcing" on step one)."""
    import ast
    import inspect
    import textwrap

    from legoesm.driver.model_driver import ModelDriver
    tree = ast.parse(textwrap.dedent(inspect.getsource(ModelDriver._run_column)))

    def path_to(node, target, chain):
        if node is target:
            return chain
        for child in ast.iter_child_nodes(node):
            got = path_to(child, target, chain + [node])
            if got is not None:
                return got
        return None

    sets = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Subscript) and isinstance(t.slice, ast.Constant)
                    and t.slice.value == "h2o_ch4ox_lo" for t in n.targets)]
    assert len(sets) == 1
    gates = [n for n in path_to(tree, sets[0], []) if isinstance(n, ast.If)]
    assert gates

    class Off(dict):                    # every other name / attribute unset
        def __missing__(self, k):
            return None

    class Obj:
        def __init__(self, f):
            self.cam6_h2o_ch4ox_file = f

        def __getattr__(self, k):
            return None

    def opens(g, f):
        return bool(eval(compile(ast.Expression(g.test), "<gate>", "eval"),  # noqa: S307
                         {}, Off(cfg=Obj(f), self=Obj(None))))
    for g in gates:
        assert opens(g, "/x.nc"), ast.unparse(g.test)
    assert not opens(gates[-1], None)

