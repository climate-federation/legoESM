"""LandBench tower driver: plant types, configuration, spin-up, submission layout (stand-in model), and the real model over some hours."""
import sys
from pathlib import Path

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


class Relaxing:
    """Stand-in: soil water and temperature move a fixed share of the way to a target per cycle."""

    def __init__(self, share):
        self.share = np.asarray(share)[:, None]

    def start(self, t_air):
        n = len(self.share)
        return type("S", (), {"theta_soil": np.full((n, 2), 0.2), "T_soil": np.broadcast_to(np.asarray(t_air)[:, None], (n, 2))})

    def spin(self, s, xs):
        return type("S", (), {"theta_soil": s.theta_soil + self.share * (0.3 - s.theta_soil), "T_soil": s.T_soil + self.share * (280 - s.T_soil)})


def test_spin_up_stops_when_every_tower_has_settled():
    xs = (type("F", (), {"T_lowest": np.full((4, 2), 290.0)}), None)
    s, cycles, settled, dw, dt = lt.spin_up(Relaxing([0.5, 0.9]), xs)
    # the change of cycle k is 10 K x 0.5**k: below 0.01 K for the first time in cycle 10
    assert cycles == 10 and settled.all() and dt[0] == pytest.approx(10 * 0.5**10) and dw[0] == pytest.approx(0.1 * 0.5**10)
    s, cycles, settled, dw, dt = lt.spin_up(Relaxing([0.05, 0.9]), xs)
    assert cycles == lt.MAX_CYCLES and settled.tolist() == [False, True]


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
        reject = missing = None

        def __init__(self, sites, *_):
            self.sites, self.plants = sites, [(13, "class")] * len(sites)
            self.code = np.array([SITES.index(s) for s in sites]) * 1e6

        def water(self, s):
            return np.zeros(len(self.sites))

        def run(self, s, xs):
            n = len(xs)
            o = {v: self.code + 1e5 * i + np.asarray(xs)[:, None] % 9e4 for i, v in enumerate(lt.SUBMITTED)}
            o |= {"rejected": np.zeros((n, len(self.sites)), bool), "water_in": np.zeros((n, len(self.sites)))}
            if Model.reject in self.sites:
                o["rejected"][5, self.sites.index(Model.reject)] = True
            if Model.missing in self.sites:
                o["TS_F_MDS_1"][7, self.sites.index(Model.missing)] = np.nan
            return s, o

    def forcing_of(sites, years):
        time = pd.date_range(f"{years[0]}-01-01", f"{years[1] + 1}-01-01", freq="30min", inclusive="left")
        return ((time - pd.Timestamp("2000-01-01")) / pd.Timedelta("30min")).values, time
    monkeypatch.setattr(lt, "Towers", Model)
    monkeypatch.setattr(lt, "forcing_of", forcing_of)
    monkeypatch.setattr(lt, "spin_up", lambda m, xs: (None, 7, np.array([s != "CC-Tri" for s in m.sites]), np.zeros(len(m.sites)), np.zeros(len(m.sites))))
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
    assert d.attrs["settled"] == ["AA-One", "BB-Two"] and r.index.tolist() == SITES and (r.cycles == 7).all()


@pytest.mark.parametrize("what", ["reject", "missing"])
def test_a_bad_step_is_not_a_submission(small, what, monkeypatch):
    out, model = small
    monkeypatch.setattr(model, what, "BB-Two")
    lt.init(out)
    lt.run(out, "0/1")
    with pytest.raises(ValueError, match="(?s)not a submission.* 1 towers.*BB-Two"):
        lt.check(out)


def test_real_model_closes_its_budgets(tmp_path):
    lat, lon, soil = np.linspace(-85, 85, 8), np.linspace(0, 337.5, 16), lambda v: np.full((7, 8, 16), v)
    pft, lai = np.zeros((1, 17, 8, 16)), np.full((12, 17, 8, 16), 2.0)
    pft[0, 0] = 100.0  # bare everywhere: the towers' own classes must win
    write_surfdata(str(tmp_path / "s.nc"), lat=lat, lon=lon, soil_dz=np.full(7, 0.2), sand_pct=soil(40.0), clay_pct=soil(20.0), organic=soil(5.0), bulk_density=soil(1300.0),
                   soil_color=np.full((8, 16), 8.0), year=np.array([2015.0]), f_land=np.full((1, 8, 16), 100.0), f_lake=np.zeros((1, 8, 16)), f_glacier=np.zeros((1, 8, 16)),
                   pft_frac=pft, monthly_lai=lai, monthly_sai=0 * lai, monthly_height_top=0 * lai, monthly_height_bot=0 * lai)
    m = lt.Towers(["A", "B"], np.array([45.0, 60.0]), np.array([8.0, 25.0]), ["GRA", "ENF"], ["Cfb", "Dfc"], surfdata=str(tmp_path / "s.nc"))
    n = 48
    h = np.arange(n)[:, None] / 2 + 0.25
    sun, one = np.maximum(np.cos((h - 12) / 12 * np.pi), 0), np.ones((n, 2))
    t = np.array([[290.0, 255.0]]) + 5 * np.cos((h - 14) / 12 * np.pi)
    rain = np.where((h > 3) & (h < 6), 5e-4, 0) * one
    f = AtmToSurface(**{k: jnp.asarray(v * one) for k, v in dict(
        sw_down=700 * sun * [1, 0.1], lw_down=[300, 200], precip_total=rain, precip_snow=rain * [0, 1], T_lowest=t, q_lowest=[0.007, 0.0005], u_lowest=3, v_lowest=0, p_lowest=1e5, p_surface=1e5,
        rho_lowest=1.2, cos_zenith=0.8 * sun, co2_ppmv=380, has_radiation=1, has_precipitation=1).items()})
    s0 = m.start(jnp.asarray([288.0, 255.0]))
    s1, o = m.run(s0, (f, jnp.asarray(180 + h[:, 0] / 24)))
    o = {k: np.asarray(v) for k, v in o.items()}
    assert [NAMES[p] for p, _ in m.plants] == ["c3_grass", "needleleaf_evergreen_boreal"]
    assert not o["rejected"].any() and all(np.isfinite(o[v]).all() for v in lt.SUBMITTED)
    # water: what came in minus what left is what the column holds more
    np.testing.assert_allclose(np.asarray(m.water(s1) - m.water(s0)), o["water_in"].sum(0), atol=1e-6)
    assert o["water_in"].sum(0)[1] > 3 and float(s1.snow_depth[1]) > 3 and float(s1.snow_depth[0]) == 0
    # energy: the canopy solver leaves some W/m2 in a step, nothing on average
    assert (np.abs((o["NETRAD"] - o["LE_F_MDS"] - o["H_F_MDS"] - o["G_F_MDS"]).mean(0)) < 2).all()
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
