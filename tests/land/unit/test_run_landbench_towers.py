"""LandBench tower driver: plant types, configuration, spin-up, submission layout (stand-in model), and the real model over some hours."""
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import yaml

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))
from legoesm import constants  # noqa: E402
from legoesm.core.coupling_fields import AtmToSurface  # noqa: E402
from legoesm.grids.surfdata_schema import write_surfdata  # noqa: E402
from legoesm.land import multilayer_land as ml  # noqa: E402
from legoesm.land.soil_thermal import soil_layer_enthalpy  # noqa: E402
from legoesm.land.surface_params import CLM5_PFT_NAMES as NAMES  # noqa: E402
from scripts.run import run_landbench_towers as lt  # noqa: E402

jnp = lt.jnp


def cover(**kw):
    x = np.zeros(17)
    for k, v in kw.items():
        x[NAMES.index(k)] = v
    return x


@pytest.mark.parametrize("igbp, koppen, cells, name, source", [
    ("ENF", "Dfc", {}, "needleleaf_evergreen_boreal", "class"),
    ("ENF", "Cfb", {"crop_c3": 1}, "needleleaf_evergreen_temperate", "class"),
    ("EBF", "Am", {}, "broadleaf_evergreen_tropical", "class"),
    ("CSHs", "Csa", {}, "broadleaf_deciduous_temperate_shrub", "class"),
    ("GRA", "Cfa", {"c3_grass": 0.3, "c4_grass": 0.2}, "c3_grass", "class"),
    ("GRA", "BSh", {"c3_grass": 0.2, "c4_grass": 0.3}, "c4_grass", "class"),
    ("GRA", "BSh", {"c3_grass": 0.2, "c4_grass": 0.2}, "c3_grass", "class"),
    ("CRO", "Dfa", {"crop_c3": 0.2, "crop_c4": 0.6}, "crop_c4", "class"),
    ("DBF", "Aw", {"c4_grass": 0.9}, "broadleaf_deciduous_tropical", "class"),
    ("WET", "Dfc", {"c3_arctic_grass": 0.6, "bare_soil": 0.4}, "c3_arctic_grass", "map"),
    ("", "", {"crop_c3": 0.6}, "crop_c3", "map"),
    ("GRA", "", {"crop_c3": 0.6}, "crop_c3", "map"),
])
def test_plant_type(igbp, koppen, cells, name, source):
    p, s = lt.plant_type(igbp, koppen, cover(**cells))
    assert (NAMES[p], s) == (name, source)


def test_configuration_is_the_template_without_the_tuned_values():
    template = yaml.safe_load(lt.TEMPLATE.read_text())
    d = lt.configuration()
    assert set(template["physics"]) - set(d["physics"]) == set(lt.TUNED)
    assert all(d["physics"][k] == template["physics"][k] for k in d["physics"])
    assert (d["physics"]["surface_scheme"], d["physics"]["bulk_scheme"], d["physics"]["enable_freeze_thaw"]) == ("two_leaf_canopy", "most", True)


def test_forcing_covers_whole_years_on_the_model_clock(monkeypatch):
    monkeypatch.setattr(lt, "tower_forcing", lambda store, sites, start, n, co2: (sites, pd.date_range(start, periods=n, freq="30min")))
    (f, day), time = lt.forcing_of(["x"], (2003, 2004))
    assert f == ["x"] and (time[0], time[-1]) == (pd.Timestamp("2003-01-01"), pd.Timestamp("2004-12-31 23:30"))
    assert day[:3].tolist() == [0, 1 / 48, 2 / 48] and day[-1] == pytest.approx(365 - 1 / 48) and float(day.max()) < 365


class State(NamedTuple):
    theta_soil: np.ndarray
    T_soil: np.ndarray
    snow: np.ndarray


class Relaxing:
    """Stand-in: per cycle soil water, temperature and snow move a fixed share of the way to a target; one rejected step per cycle."""

    def __init__(self, water, temperature=None, snow=None):
        self.share = [np.asarray(x)[:, None] for x in (water, temperature or water, snow or water)]

    def start(self, t_air):
        n = len(t_air)
        return State(np.full((n, 2), 0.2), np.broadcast_to(np.asarray(t_air)[:, None], (n, 2)), np.zeros((n, 1)))

    def above(self, s):
        return s.snow[:, 0]

    def spin(self, s, xs):
        return State(*(x + a * (t - x) for x, a, t in zip(s, self.share, (0.3, 280, 100)))), np.ones(len(s.snow), int)


def test_spin_up_stops_when_every_tower_has_settled():
    xs = (type("F", (), {"T_lowest": np.full((4, 2), 290.0)}), None)
    # the change of cycle k is 10 K x 0.5**k: below 0.01 K for the first time in cycle 10; with a share of 0.9 it is 9 K x 0.1**(k - 1): cycle 4
    s, t = lt.spin_up(Relaxing([0.5, 0.9]), xs)
    assert t.cycles.tolist() == [10, 4] == t.spinup_rejected_steps.tolist() and t.settled.all()
    assert t.last_change_T[0] == pytest.approx(10 * 0.5**10) and t.last_change_theta[0] == pytest.approx(0.1 * 0.5**10) and t.last_change_above[0] == pytest.approx(100 * 0.5**10)
    # the second tower keeps the state of its own last cycle, whatever the first one needs
    np.testing.assert_allclose(s.T_soil[:, 0], [280 + 10 * 0.5**10, 280 + 10 * 0.1**4], rtol=1e-12)
    t = lt.spin_up(Relaxing([0.05, 0.9]), xs)[1]
    assert t.cycles.tolist() == [lt.MAX_CYCLES, 4] and t.settled.tolist() == [False, True]


@pytest.mark.parametrize("slow, cycle", [("water", 11), ("snow", 11), ("temperature", 17)])
def test_each_part_of_the_state_can_hold_a_tower_back(slow, cycle):
    # soil water 0.03 x 0.7**(k - 1) < 0.001, snow 30 x 0.7**(k - 1) < 1, temperature 3 x 0.7**(k - 1) < 0.01
    share = {"water": [0.999], "temperature": [0.999], "snow": [0.999], slow: [0.3]}
    assert lt.spin_up(Relaxing(**share), (type("F", (), {"T_lowest": np.full((4, 1), 290.0)}), None))[1].cycles.tolist() == [cycle]


SITES = ["AA-One", "BB-Two", "CC-Tri"]


@pytest.fixture
def small(tmp_path, monkeypatch):
    """Two years, three towers; the stand-in model writes numbers that say site, variable and step."""
    csv, split = tmp_path / "sites.csv", tmp_path / "split.json"
    pd.DataFrame({"site": SITES, "lat": [10.0, 20, 30], "lon": 0.0}).to_csv(csv, index=False)
    split.write_text('{"train": ["AA-One", "CC-Tri"], "test_space": ["BB-Two"]}')
    xr.Dataset({"igbp": ("site", ["GRA", "ENF", ""]), "koppen": ("site", ["Cfb", "Dfb", ""])}, coords={"site": SITES}).to_zarr(tmp_path / "towers.zarr")
    for k, v in (("SITES", csv), ("SPLITS", split), ("TOWERS", tmp_path / "towers.zarr")):
        monkeypatch.setattr(lt.st, k, v)
    monkeypatch.setattr(lt, "YEARS", (2000, 2001))

    class Model:
        reject, missing, rejected_steps = None, None, 18  # in each of the two years; 35 of 35,088 steps are allowed

        def __init__(self, sites, *_):
            self.sites, self.plants = sites, [(13, "class")] * len(sites)
            self.code = np.array([SITES.index(s) for s in sites]) * 1e6

        def water(self, s):
            return np.zeros(len(self.sites))

        def run(self, s, xs):
            n = len(xs)
            o = {v: self.code + 1e5 * i + np.asarray(xs)[:, None] % 9e4 for i, v in enumerate(lt.SUBMITTED)}
            o |= {k: np.zeros((n, len(self.sites))) for k in ("rejected", "unsolved", "G_corrected_by", "water_in")}
            if Model.reject in self.sites:
                o["rejected"][:Model.rejected_steps, self.sites.index(Model.reject)] = True
            if Model.missing in self.sites:
                o["TS_F_MDS_1"][7, self.sites.index(Model.missing)] = np.inf
            return s, o

    def forcing_of(sites, years):
        time = pd.date_range(f"{years[0]}-01-01", f"{years[1] + 1}-01-01", freq="30min", inclusive="left")
        return ((time - pd.Timestamp("2000-01-01")) / pd.Timedelta("30min")).values, time
    monkeypatch.setattr(lt, "Towers", Model)
    monkeypatch.setattr(lt, "forcing_of", forcing_of)
    monkeypatch.setattr(lt, "spin_up", lambda m, xs: (None, pd.DataFrame({"cycles": 7, "settled": [s != "CC-Tri" for s in m.sites]})))
    return tmp_path / "sub.zarr", Model


def test_parts_fill_the_submission(small):
    out, _ = small
    lt.init(out)
    lt.run(out, "1/2")
    with pytest.raises(ValueError, match="1 rows for 3 towers"):
        lt.check(out)
    lt.run(out, "0/2")
    r, d = lt.check(out), xr.open_zarr(out)
    n = 48 * (366 + 365)
    assert d.sizes == {"site": 3, "time": n} and d.site.values.tolist() == SITES and d.attrs["time_convention"] == lt.bt.TIME_CONVENTION
    for i, v in enumerate(lt.SUBMITTED):
        assert d[v].attrs["units"] == lt.st.UNITS[v]
        np.testing.assert_array_equal(d[v].values, (np.arange(3)[:, None] * 1e6 + 1e5 * i + np.arange(n) % 9e4).astype("f4"))
    assert set(json.loads(d.attrs["configuration"])) == {"physics", "surfdata"} and d.attrs["timestep_s"] == 1800  # not the template's own weather and time step
    assert d.attrs["unsettled"] == ["CC-Tri"] and r.index.tolist() == SITES and (r.cycles == 7).all()


def test_an_interrupted_rerun_does_not_pass_for_the_first_run(small, monkeypatch):
    out, model = small
    lt.init(out)
    lt.run(out, "0/1")
    monkeypatch.setattr(model, "run", lambda *_: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        lt.run(out, "0/1")
    with pytest.raises(ValueError):
        lt.check(out)


def test_one_store_one_split_one_version(small, monkeypatch):
    out, _ = small
    lt.init(out)
    lt.run(out, "0/1")
    with pytest.raises(ValueError, match="another number of parts"):
        lt.run(out, "0/2")
    lt.check(out)
    with pytest.MonkeyPatch.context() as mp:  # the template changed, nothing committed
        mp.setattr(lt, "configuration", lambda d=lt.configuration(): {**d, "physics": {**d["physics"], "soil_depth_m": 4.0}})
        with pytest.raises(ValueError, match="another version"):
            lt.run(out, "0/1")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(lt, "FORCING", "elsewhere.zarr")
        with pytest.raises(ValueError, match="another version.*forcing"):
            lt.run(out, "0/1")
    monkeypatch.setattr(lt.bt, "_git_sha", lambda: "other")
    with pytest.raises(ValueError, match="another version"):
        lt.run(out, "0/1")


@pytest.mark.parametrize("what", ["reject", "missing"])
def test_a_bad_step_is_not_a_submission(small, what, monkeypatch):
    out, model = small
    monkeypatch.setattr(model, what, "BB-Two")
    lt.init(out)
    lt.run(out, "0/1")
    with pytest.raises(ValueError, match="(?s)not a submission.* 1 towers.*BB-Two"):
        lt.check(out)


def test_a_few_held_steps_are_listed(small, monkeypatch):
    out, model = small
    monkeypatch.setattr(model, "reject", "BB-Two")
    monkeypatch.setattr(model, "rejected_steps", 17)
    lt.init(out)
    lt.run(out, "0/1")
    assert lt.check(out).rejected_steps.tolist() == [0, 34, 0]


@pytest.mark.parametrize("reverted, held, unsolved", [(False, False, False), (True, False, False), (False, True, False), (False, False, True)])
def test_every_output_goes_to_its_variable(monkeypatch, reverted, held, unsolved):
    """Exact mapping, units and signs, with a stand-in physics step whose outputs are all different."""
    out = {"lhflx": 100.0, "shflx": 50.0, "Rnet": -1.0, "GPP": 12.0 * 0.0864, "ET": 86.4, "runoff": 2e-3}
    own = type("Own", (), {"Rn_ext": 170.0, "G_soil": 13.0, "held": held, "fallback": unsolved})
    monkeypatch.setattr(lt, "physics_step", lambda *a, **k: ("new", None, reverted, out, own))
    m = lt.Towers.__new__(lt.Towers)
    m.step_fn = m.multilayer = m.cfg = m.lat = m.year = None
    m.params = lambda theta, doy, year: (None, None)
    m.sensor = lambda s: (0.30, 285.0) if s == "new" else (0.20, 283.0)

    class Old(str):
        theta_soil = np.zeros((1, 2))
    new, o = m.step(Old("old"), (type("F", (), {"precip_total": 5e-3}), 1.0))
    net = -1 if held else 170  # a held step: the radiation of the surface it kept
    expected = {"LE_F_MDS": 100, "H_F_MDS": 50, "NETRAD": net, "G_F_MDS": net - 150, "GPP_NT_VUT_REF": 0 if held or unsolved else 1, "SWC_F_MDS_1": 25, "TS_F_MDS_1": 284 - constants.T_freeze,
                "rejected": reverted or held, "unsolved": unsolved, "G_corrected_by": net - 163, "water_in": (5e-3 - 1e-3 - 2e-3) * 1800}
    assert new == "new" and o == {k: pytest.approx(v) for k, v in expected.items()}


def test_real_model_closes_its_budgets(tmp_path, monkeypatch):
    """Column A: warm grass.  Column B: cold needleleaf forest whose map cell is an ice sheet with a lake."""
    lat, lon, soil = np.linspace(-85, 85, 8), np.linspace(0, 337.5, 16), lambda v: np.full((7, 8, 16), v)
    pft, lai = np.zeros((1, 17, 8, 16)), np.full((12, 17, 8, 16), 2.0)
    pft[0, 0] = 100.0  # bare everywhere, and no land at all in the north: the towers' own classes must win
    land, lake, ice = np.full((1, 8, 16), 100.0), np.zeros((1, 8, 16)), np.zeros((1, 8, 16))
    land[:, lat > 50], lake[:, lat > 50], ice[:, lat > 50] = 0, 10, 90
    write_surfdata(str(tmp_path / "s.nc"), lat=lat, lon=lon, soil_dz=np.full(7, 0.2), sand_pct=soil(40.0), clay_pct=soil(20.0), organic_carbon_pct=soil(5.0), bulk_density=soil(1300.0),
                   soil_color=np.full((8, 16), 8.0), year=np.array([2015.0]), f_land=land, f_lake=lake, f_glacier=ice,
                   pft_frac=pft, monthly_lai=lai, monthly_sai=0 * lai, monthly_height_top=0 * lai, monthly_height_bot=0 * lai)
    m = lt.Towers(["A", "B"], np.array([35.0, 62.0]), np.array([8.0, 25.0]), ["GRA", "ENF"], ["Cfb", "Dfc"], surfdata=str(tmp_path / "s.nc"))
    n = 48
    h = np.arange(n)[:, None] / 2 + 0.25
    sun, one = np.maximum(np.cos((h - 12) / 12 * np.pi), 0), np.ones((n, 2))
    t = np.array([[290.0, 255.0]]) + 5 * np.cos((h - 14) / 12 * np.pi)
    rain = np.where((h > 3) & (h < 6), 5e-4, 0) * one
    f = AtmToSurface(**{k: jnp.asarray(v * one) for k, v in dict(
        sw_down=700 * sun * [1, 0.1], lw_down=[300, 200], precip_total=rain, precip_snow=rain * [0, 1], T_lowest=t, q_lowest=[0.007, 0.0005], u_lowest=3, v_lowest=0, p_lowest=1e5, p_surface=1e5,
        rho_lowest=1.2, cos_zenith=0.8 * sun, co2_ppmv=380, has_radiation=1, has_precipitation=1).items()})
    s0 = m.start(jnp.asarray([288.0, 255.0]))
    np.testing.assert_allclose(s0.T_soil, np.array([[288.0], [255.0]]) * np.ones((2, 10)))
    np.testing.assert_allclose(s0.theta_soil / m.cfg.hydraulics.theta_sat, 0.5)
    land0, lai0 = m.params(s0.theta_soil[:, 0], 0.0, m.year)
    assert np.allclose(lai0, 2) and np.allclose(land0.FNonVeg, 0) and float(land0.ALB_VIS[1]) < 0.3  # vegetated, not ice

    def keep_soil(s, x):
        new, o = m.step(s, x)
        return new, o | {"T": new.T_soil, "theta": new.theta_soil}
    s1, o = lt.jax.jit(lambda s, xs: lt.jax.lax.scan(keep_soil, s, xs))(s0, (f, jnp.asarray(180 + h[:, 0] / 24)))
    o = {k: np.asarray(v) for k, v in o.items()}
    assert [NAMES[p] for p, _ in m.plants] == ["c3_grass", "needleleaf_evergreen_boreal"]
    assert not o["rejected"].any() and all(np.isfinite(o[v]).all() for v in lt.SUBMITTED)
    # water: what came in minus what left is what the column holds more
    np.testing.assert_allclose(np.asarray(m.water(s1) - m.water(s0)), o["water_in"].sum(0), atol=1e-6)
    assert o["water_in"].sum(0)[1] > 3 and float(s1.snow_depth[1]) > 3 and float(s1.snow_depth[0]) == 0
    # energy: G is the heat that arrived in the soil within the step, at the water content of the heat solve (column A, no snow)
    t_soil, soil = np.concatenate([s0.T_soil[None], o["T"]])[:, :1], lt.jax.tree.map(lambda x: x[:1] if getattr(x, "ndim", 0) else x, m.cfg.hydraulics)
    heat = lambda t: np.array([soil_layer_enthalpy(a, b[:1], m.dz, soil, m.cfg.thermal).sum() for a, b in zip(t, o["theta"])])
    np.testing.assert_allclose(o["G_F_MDS"][:, 0], (heat(t_soil[1:]) - heat(t_soil[:-1])) / 1800, atol=0.5)
    assert o["NETRAD"][24, 0] > 200 and o["G_F_MDS"][24, 0] > 0 > o["G_F_MDS"][4, 0]
    # photosynthesis by day only, in umol m-2 s-1: a leaf area of 2 fixes some 5 to 40
    assert 5 < o["GPP_NT_VUT_REF"][24, 0] < 40 and o["GPP_NT_VUT_REF"][2, 0] < 0.5
    # sensors: at 5 cm, start and end averaged, and only liquid water
    z = np.asarray(lt.make_soil_grid(m.cfg.soil_grid).z_node)
    assert float(jnp.asarray(z) @ m.at_sensor) == pytest.approx(lt.SENSOR_DEPTH) and float(m.at_sensor.sum()) == pytest.approx(1)
    last = lambda x: np.interp(lt.SENSOR_DEPTH, z, np.asarray(x))
    assert last(s1.T_soil[0]) - constants.T_freeze == pytest.approx(o["TS_F_MDS_1"][-1, 0], abs=0.3)
    assert o["SWC_F_MDS_1"][-1, 0] == pytest.approx(100 * last(s1.theta_soil[0]), abs=0.5)
    assert o["SWC_F_MDS_1"][-1, 1] < 0.5 * 100 * last(s1.theta_soil[1])  # frozen
    # a step the land model holds stores nothing: G of the snow-free column gives back only the heat from below, at noon too
    hold = ml._hold_unsolved_columns
    monkeypatch.setattr(ml, "_hold_unsolved_columns", lambda *a, **k: hold(*a[:3], a[3]._replace(converged=jnp.zeros(2, bool)), *a[4:], **{**k, "fallback_ok": False}))
    s2, o = m.step(s1, (lt.jax.tree.map(lambda x: x[24], f), 180.5))
    assert np.asarray(o["rejected"]).all() and np.array_equal(s2.T_soil, s1.T_soil) and np.array_equal(s2.theta_soil, s1.theta_soil)
    assert float(o["NETRAD"][0]) > 200 and float(o["G_F_MDS"][0]) == pytest.approx(-m.cfg.thermal.Q_geothermal, abs=1e-9)
    np.testing.assert_allclose(o["water_in"], 0, atol=1e-12)
    assert (np.asarray(o["LE_F_MDS"]) == 0).all() and (np.asarray(o["GPP_NT_VUT_REF"]) == 0).all()
