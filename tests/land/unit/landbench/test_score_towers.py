"""Tower scorer: known answers for every score, matched sampling, site groups, and baselines that cannot see the test data."""
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/validate/landbench"))
import score_towers as st  # noqa: E402

DAYS = pd.date_range("2015-01-01", "2016-12-31")
N = len(DAYS)
W = 2 * np.pi * (DAYS.dayofyear.values - 0.5) / np.where(DAYS.is_leap_year, 366, 365)
SHIFT = 2 * np.pi / 365.25  # one day of annual phase
HOUR = np.arange(48) / 2
SUN = np.tile(1000 * np.maximum(np.sin(np.pi * (HOUR + 0.25 - 6) / 12), 0), (N, 1))
LE, H, RN, G, NEE, GPP = st.DIURNAL


def dt(minutes, years=(2015, 2016)):
    return xr.DataArray(np.full(len(years), minutes), dims="year", coords={"year": list(years)})


def noise(shape, seed=0):
    return np.random.default_rng(seed).normal(size=shape)


def one(obs, mod, minutes=30, days=DAYS, sun=SUN):
    return {r["variable"]: r for r in st.score_window(obs, mod, sun, dt(minutes), days)}


def test_daily_scores_known_answers():
    anomaly = noise(N)
    fit = st.harmonics(DAYS)
    anomaly -= fit @ np.linalg.lstsq(fit, anomaly, rcond=None)[0]
    o = 10 + 5 * np.cos(W - 1) + anomaly
    r = st.daily_scores(o, o + 3, DAYS)
    assert r["bias"] == pytest.approx(3) and r["rmse"] == pytest.approx(3) and r["nrmse"] == pytest.approx(3 / o.std())
    assert (r["anom_corr"], r["amp_ratio"], r["phase_days"]) == pytest.approx((1, 1, 0), abs=1e-9)
    r = st.daily_scores(o, 10 + 7.5 * np.cos(W - 1 - 20 * SHIFT) - anomaly, DAYS)
    assert (r["anom_corr"], r["amp_ratio"], r["phase_days"]) == pytest.approx((-1, 1.5, 20), abs=1e-6)  # late = positive
    r = st.daily_scores(o, 10 + 5 * np.cos(W - 1 + 20 * SHIFT), DAYS)
    assert (r["phase_days"], r["abs_phase_days"]) == pytest.approx((-20, 20), abs=1e-6)
    r = st.daily_scores(o, np.full(N, 10.0), DAYS)
    assert r["anom_corr"] == 0 and r["amp_ratio"] == pytest.approx(0, abs=1e-9) and "phase_days" not in r
    weak = st.daily_scores(0.4 * np.cos(W) + anomaly, o, DAYS)
    assert "anom_corr" in weak and "amp_ratio" not in weak
    assert "anom_corr" not in st.daily_scores(o[:270], o[:270], DAYS[:270])  # nine calendar months
    for noise_level, expected in ((0.9e-3, 0), (1.1e-3, 1)):  # FLAT: a model with next to no variability has no skill
        r = st.daily_scores(o, 10 + noise_level * (5 * np.cos(W - 1) + anomaly), DAYS)
        assert r["anom_corr"] == pytest.approx(expected) and ("phase_days" in r) == bool(expected)


@pytest.mark.parametrize("level", [0.0, 0.1, -17.3])
def test_a_constant_tower_record_has_errors_but_no_skill_scores(level):
    r = st.daily_scores(np.full(N, level) * (1 + 1e-8 * noise(N)), np.full(N, level + 1), DAYS)
    assert r["bias"] == pytest.approx(1) and r["rmse"] == pytest.approx(1)
    assert not {"nrmse", "anom_corr", "amp_ratio", "phase_days"} & set(r)


@pytest.mark.parametrize("minutes", [30, 60])
def test_a_perfect_model_scores_zero_and_unmeasured_steps_do_not_count(minutes):
    truth = {v: 50 + 20 * np.cos(W)[:, None] + SUN / 10 + noise((N, 48), i) for i, v in enumerate(st.UNITS)}
    if minutes == 60:  # the tower reports hour means of what the model resolves by half-hours
        obs = {v: np.repeat(x.reshape(N, 24, 2).mean(2), 2, 1) * np.where(np.arange(48) % 2, np.nan, 1) for v, x in truth.items()}
    else:
        obs = {v: x.copy() for v, x in truth.items()}
    gap = np.random.default_rng(9).random((N, 48)) < 0.1
    mod = {v: np.where(gap & (minutes == 30), 1e6, x) for v, x in truth.items()}  # absurd where the tower has no value
    for v in obs:
        obs[v][gap] = np.nan
    r = one(obs, mod, minutes)
    assert set(r) == set(st.UNITS)
    for v, x in r.items():
        assert x["n_days"] > 500 and x["rmse"] == pytest.approx(0, abs=1e-9) and x["anom_corr"] == pytest.approx(1)
        assert sum(k.startswith("diurnal") for k in x) == (4 if v in st.DIURNAL else 0)
        assert all(x[k] == pytest.approx(0, abs=1e-9) for k in x if k.startswith("diurnal"))


def test_diurnal_rmse_and_season():
    o = np.tile(SUN[:1], (N, 1)) + noise((N, 48))
    summer = np.isin(DAYS.month, (6, 7, 8))[:, None]
    r = one({**{v: o for v in st.UNITS}}, {LE: o + 10 * summer})[LE]
    assert r["diurnal_rmse_JJA"] == pytest.approx(10) and r["diurnal_rmse_DJF"] == pytest.approx(0, abs=1e-9)
    first = np.arange(N)[:, None] < 365  # hourly in 2015, half-hourly in 2016; the model is 10 too high in 2015 only
    mixed = {v: np.where(first & (np.arange(48) % 2 == 1), np.nan, np.where(first, 7.0, o)) for v in st.UNITS}
    r = {x["variable"]: x for x in st.score_window(mixed, {LE: np.where(first, 17.0, o)}, SUN, dt(30).copy(data=[60, 30]), DAYS)}[LE]
    assert r["diurnal_rmse_JJA"] == pytest.approx(5)  # not sqrt(5^2 / 2): both half-hours carry the hourly year
    late = one({v: o for v in st.UNITS}, {LE: np.roll(o, 2, 1)})[LE]
    assert late["rmse"] == pytest.approx(0, abs=1e-9) and late["diurnal_rmse_MAM"] > 50  # only the cycle sees a one-hour shift


def test_carbon_is_scored_on_measured_daytime_steps():
    o = 5 + SUN / 100 + np.cos(W)[:, None] + noise((N, 48))
    day = SUN > 0
    obs = {v: np.where(day, o, np.nan) for v in st.UNITS}
    r = one(obs, {v: np.where(day, o + 2, 1e6) for v in st.UNITS})
    assert set(r) == set(st.CARBON)  # no night value: no 24-h day
    assert r[NEE]["bias"] == pytest.approx(2) and r[NEE]["n_days"] == N and r[NEE]["diurnal_rmse_SON"] == pytest.approx(2)
    some_night = day | (np.random.default_rng(1).random((N, 48)) < 0.2)
    r = one({v: np.where(some_night, o, np.nan) for v in st.UNITS}, {v: np.where(day, o + 2, o + 50) for v in st.UNITS})
    assert set(r) == set(st.CARBON) and r[GPP]["bias"] == pytest.approx(2)  # measured night values do not enter the daytime mean
    assert r[GPP]["diurnal_rmse_SON"] == pytest.approx(2)  # nor the mean cycle
    few = day & (np.cumsum(day, 1) <= 0.4 * day.sum(1)[:, None])
    assert one({**obs, NEE: np.where(few, o, np.nan)}, {NEE: o}) == {}


def test_missing_model_values():
    o = {v: 5 + noise((N, 48)) for v in st.UNITS}
    o[LE][3, 7] = np.nan
    m = o[LE].copy()
    one(o, {LE: m})
    m[4, 7] = np.nan
    with pytest.raises(ValueError, match="no model value at 1 measured steps, first on 2015-01-05"):
        one(o, {LE: m})
    daily = np.zeros(N)
    assert set(one(o, {LE: daily, GPP: daily})) == {LE}  # daily submissions carry no daytime means
    daily[9] = np.nan
    with pytest.raises(ValueError, match="first on 2015-01-10"):
        one(o, {LE: daily})


def test_closure_adjusted_bias():
    rn = 100 + 50 * np.cos(W)[:, None] + noise((N, 48))
    obs = {v: 0.0 * rn for v in st.UNITS} | {RN: rn, G: 0.1 * rn, LE: 0.8 * 0.6 * 0.9 * rn, H: 0.8 * 0.4 * 0.9 * rn}
    r = one(obs, {LE: 0.6 * 0.9 * rn, H: obs[H], RN: rn})
    assert r[LE]["bias_closure"] == pytest.approx(0, abs=1e-9) and r[LE]["bias"] > 5
    assert r[H]["bias_closure"] == pytest.approx(-0.25 * obs[H].mean()) and "bias_closure" not in r[RN]


def test_persist():
    o = np.full((60, 48), np.nan)
    o[2, 0], o[3, 0], o[40, 1] = 1, 2, 7
    p = st.persist(o, np.full((60, 48), -9.0))
    assert p[:, 0].tolist() == [-9] * 3 + [1] + [2] * 30 + [-9] * 26  # never the day itself; day 33 is the last within 30 days
    assert p[40, 1] == -9 and p[41, 1] == 7


def test_bin_fits_and_class_fits():
    days = pd.date_range("2010-01-01", "2012-12-31")
    c = noise((48, 5))
    y = st.harmonics(days) @ c.T
    y[:, 3] = np.nan
    y[np.ix_(np.arange(len(days)) % 6 != 0, [4, 6])] = np.nan  # 183 values in all months: enough
    y[days >= "2012-12-01", 4] = np.nan  # 178: too few
    y[days.month > 9, 5] = np.nan  # nine months
    f = st.bin_fits(y, days)
    assert np.isfinite(y[:, [4, 6]]).sum(0).tolist() == [178, 183] and np.isnan(f[3:6]).all()
    np.testing.assert_allclose(np.delete(f, [3, 4, 5], 0), np.delete(c, [3, 4, 5], 0), atol=1e-9)
    north = np.broadcast_to([1.0, 2, 3, 4, 5], (48, 5))
    fits = np.stack([north, north, st.south(north, -30.0), north + 10, np.full((48, 5), np.nan)])
    got = st.class_fits(fits, ["GRA", "GRA", "GRA", "ENF", "ENF"], [10, 20, -30, 5, 5])
    np.testing.assert_allclose(got["GRA"], north)  # the southern site is turned before averaging
    np.testing.assert_allclose(got["ENF"], north + 2.5)  # one fitted site: mean over all sites
    np.testing.assert_allclose(got[""], got["ENF"])
    jan, jul = (st.harmonics(pd.DatetimeIndex([x])) for x in ("2011-01-01T00", "2011-07-02T00"))
    np.testing.assert_allclose(jan @ st.south(north, -1.0).T, jul @ north.T, atol=0.1)


def table(rmse, variables=tuple(st.UNITS)):
    """Per-site table of three sites; the climatology error is 10, 40 and 20."""
    return pd.DataFrame([{"site": f"S{i}", "group": g, "variable": v, "n_days": 200 + i, "obs_mean": 5.0 + i, "obs_std": 2.0, "rmse": rmse(v, g, i)}
                         for v in variables for g in st.GROUPS for i in range(3)])


def test_headline():
    base = (10.0, 40.0, 20.0)
    clim = table(lambda v, g, i: base[i])
    share = {"NETRAD": .5, "LE_F_MDS": .5, "H_F_MDS": .5, "G_F_MDS": .5, "NEE_VUT_REF": .2, "GPP_NT_VUT_REF": .2, "RECO_NT_VUT_REF": .2,
             "SWC_F_MDS_1": -.4, "TS_F_MDS_1": -.4}  # energy, carbon, soil, spelt out
    extra = {"new_time": 0.0, "new_place": 0.1, "both": 0.5, "no_record": 9.0}
    assert set(st.UNITS) == set(share) == {v for x in st.VARIABLE_GROUPS.values() for v in x}
    model = table(lambda v, g, i: base[i] * (1 - (share[v] - extra[g] + (0.3, 0, -5)[i])))  # best, middle and worst site
    h = st.headline(model, clim)
    assert h.loc[LE].to_dict() == pytest.approx({**{g: 0.5 - x for g, x in extra.items()}, "overall": 0.3})  # the middle site, not a ratio of medians
    assert h.loc[["energy", "carbon", "soil"], "new_time"].tolist() == pytest.approx([0.5, 0.2, -0.4])
    assert h.loc["all", "new_time"] == pytest.approx(0.1)  # groups weigh the same, not variables (0.2 over the nine)
    assert h.loc["all", "overall"] == pytest.approx(0.1 - 0.2)  # mean of three site groups, no_record left out
    assert st.headline(model, clim.sample(frac=1, random_state=0)).equals(h)
    part = st.headline(model[~model.variable.isin(["SWC_F_MDS_1", *st.CARBON])], clim)
    assert part.loc["soil", "new_time"] == pytest.approx(-0.2) and part.loc["carbon", "new_time"] == 0  # not scored = climatology
    assert part.loc["all", "new_time"] == pytest.approx(0.1) and np.isnan(part.loc[NEE, "new_time"])
    some = st.headline(model[model.group != "both"], clim)
    assert np.isnan(some.loc["all", "overall"]) and some.loc["all", "new_place"] == pytest.approx(0.0, abs=1e-12)
    assert st.headline(clim, clim).loc["all", "overall"] == 0

    def put(t, column, value):
        t = t.copy()
        t.loc[7, column] = value
        return t
    for a, b in ((model, clim[1:]), (model[1:], clim), (model, put(clim, "n_days", 9)), (model, put(clim, "obs_mean", 5.1)), (model, put(clim, "obs_std", 2.1)),
                 (model, put(clim, "rmse", 0.0)), (model, put(clim, "rmse", np.inf)), (put(model, "rmse", np.nan), clim), (put(model, "rmse", np.inf), clim)):
        with pytest.raises(ValueError, match="do not match the climatology baseline"):
            st.headline(a, b)


SITE = {"AA-New": 0, "AA-Tim": 1, "AA-Two": 2, "AA-Tri": 3, "BB-Hld": 4, "CC-Sou": 5}  # AA-New: no training record


def make_store(path, tweak=None):
    time = pd.date_range("2013-01-01", "2016-12-31T23:30", freq="30min")
    days, ns = time[::48], len(SITE)
    sun = np.tile(SUN[0], len(days))
    w = 2 * np.pi * time.dayofyear.values / 365.25
    v = {k: np.stack([20 + i + 10 * np.cos(w + np.pi * (x == "CC-Sou")) + sun / 50 + noise(len(time), 10 * i + j) for x, i in SITE.items()])
         for j, k in enumerate(st.UNITS)}
    for a in v.values():
        a[0, time.year < 2015] = np.nan
        a[SITE["AA-Two"], 1::2] = np.nan  # an hourly tower
    if tweak:
        tweak(v, time)
    ds = xr.Dataset({k: (("site", "time"), a.astype("float32")) for k, a in v.items()},
                    coords={"site": list(SITE), "time": time, "year": [2013, 2014, 2015, 2016], "igbp": ("site", ["GRA"] * 4 + ["GRA", ""])})
    ds["SW_IN_POT"] = ("site", "time"), np.tile(sun.astype("float32"), (ns, 1))
    ds["dt_native_year"] = ("site", "year"), np.array([[0, 0, 30, 30]] + [[30] * 4] * (ns - 1))
    ds["dt_native_year"][SITE["AA-Two"]] = 60
    ds.to_zarr(path, mode="w")
    return ds


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("towers")
    (d / "splits.json").write_text(json.dumps({"test_space": ["BB-Hld"], "test_years": [2015, 2016]}))
    pd.DataFrame({"site": list(SITE), "lat": [50.0] * 5 + [-35.0]}).to_csv(d / "sites.csv", index=False)
    kw = {"splits": d / "splits.json", "sites": d / "sites.csv"}
    ds = make_store(d / "t.zarr")
    st.baselines(d / "base", towers=str(d / "t.zarr"), **kw)
    return d, ds, kw


def scoring(d, kw):
    return {**kw, "towers": str(d / "t.zarr"), "climatology": d / "base/scores_climatology/sites.csv"}


def test_groups_and_baseline_scores(world):
    d, ds, kw = world
    kw = scoring(d, kw)
    st.score(str(d / "base/climatology.zarr"), d / "s", **kw)
    assert pd.read_csv(d / "s/headline.csv", index_col="skill").loc["all"].abs().max() < 1e-4  # climatology against itself
    r = pd.read_csv(d / "s/sites.csv")
    got = r[r.variable == LE].set_index(["group", "site"]).n_days
    assert got.to_dict() == {("no_record", "AA-New"): 731, ("new_time", "AA-Tim"): 731, ("new_time", "AA-Two"): 731, ("new_time", "AA-Tri"): 731,
                             ("new_time", "CC-Sou"): 731, ("new_place", "BB-Hld"): 730, ("both", "BB-Hld"): 731}
    le = r[(r.variable == LE) & (r.group == "new_time")]
    assert le.bias.abs().max() < 0.05 and le.amp_ratio.between(0.98, 1.02).all() and (le.phase_days.abs() < 1).all() and (le.anom_corr.abs() < 0.2).all()
    # an unseen grassland gets the mean of the fitted grassland sites 1, 2, 3: level 22 against its own 20 and 24
    assert r[(r.variable == LE) & r.site.isin(["AA-New", "BB-Hld"])].groupby("site").bias.mean().to_dict() == pytest.approx({"AA-New": 2, "BB-Hld": -2}, abs=0.1)
    with pytest.raises(ValueError, match="BB-Hld new_place LE_F_MDS: no model value"):
        st.score(str(d / "base/persistence.zarr"), d / "p", **kw)
    s = st.score(str(d / "base/persistence.zarr"), d / "p", groups=("new_time", "no_record"), past_targets=True, **kw)
    h = pd.read_csv(d / "p/headline.csv", index_col="skill")
    assert list(h) == ["new_time", "no_record", "overall"] and np.isfinite(h.loc["all", "new_time"]) and np.isnan(h.loc["all", "overall"])
    assert json.loads((d / "p/run.json").read_text())["uses_past_targets"] is True
    a, b = (pd.read_csv(d / x / "sites.csv").query("group == 'new_time' and variable == @LE").set_index("site").rmse for x in ("p", "s"))
    assert h.loc[LE, "new_time"] == pytest.approx((1 - a / b).median(), abs=1e-4) and abs(h.loc[LE, "new_time"]) > 0.01
    p = zarr.open_group(d / "base/persistence.zarr", mode="r")[LE][SITE["AA-Two"]]
    np.testing.assert_array_equal(p[1::2], p[::2])  # an hourly value stands for both half-hours
    np.testing.assert_array_equal(p[48::2], ds[LE].values[SITE["AA-Two"], :-48:2])
    n = s[(s.variable == LE) & (s.score == "rmse")].set_index("group")
    assert n["count"].to_dict() == {"new_time": 4, "no_record": 1}


def test_baselines_never_use_held_out_or_same_day_targets(world):
    d, _, kw = world

    def tweak(v, time):
        for a in v.values():
            a[SITE["BB-Hld"]] += 1000
            a[:, time.year >= 2015] += np.where(time[time.year >= 2015] >= pd.Timestamp("2016-07-01"), 1000, 0)
    make_store(d / "u.zarr", tweak)
    st.baselines(d / "base2", towers=str(d / "u.zarr"), **kw)
    a, b = ({k: zarr.open_group(d / x / f"{k}.zarr", mode="r")[LE][:] for k in ("climatology", "persistence")} for x in ("base", "base2"))
    np.testing.assert_array_equal(a["climatology"], b["climatology"])
    j = ((pd.Timestamp("2016-07-01") - pd.Timestamp("2013-01-01")).days + 1) * 48  # first day that may know the changed values
    np.testing.assert_array_equal(a["persistence"][:, :j], b["persistence"][:, :j])
    assert (np.abs(b["persistence"][:4, j:] - a["persistence"][:4, j:]) > 900).all()
    assert np.isnan(a["persistence"][SITE["BB-Hld"]]).all()


def test_submission_checks(world):
    d, ds, kw = world
    kw = {**scoring(d, kw), "out": d / "x"}
    with pytest.raises(ValueError, match="overwrite the climatology reference"):
        st.score(str(d / "base/climatology.zarr"), **{**kw, "out": d / "base/scores_climatology"})
    (d / "old").mkdir()
    pd.read_csv(d / "base/scores_climatology/sites.csv").to_csv(d / "old/sites.csv")
    run = json.loads((d / "base/scores_climatology/run.json").read_text())
    for change in ({"scorer": "of last week"}, {"climatology": "a model, not the baseline"}):
        (d / "old/run.json").write_text(json.dumps({**run, **change}))
        with pytest.raises(ValueError, match="is not the climatology baseline as scored by this version"):
            st.score(str(d / "base/climatology.zarr"), **{**kw, "climatology": d / "old/sites.csv"})
    m = ds[[LE]].copy(deep=True)
    m[LE][SITE["AA-Two"], 1::2] = m[LE].values[SITE["AA-Two"], ::2]
    m.to_zarr(d / "nounit.zarr", mode="w")
    with pytest.raises(ValueError, match="units None"):
        st.score(str(d / "nounit.zarr"), **kw)
    m[LE].attrs["units"] = "W m-2"
    m.isel(time=slice(1, None)).to_zarr(d / "short.zarr", mode="w")
    with pytest.raises(ValueError, match="BB-Hld new_place LE_F_MDS: no model value at 1 measured steps"):
        st.score(str(d / "short.zarr"), **kw)
    m.isel(time=slice(None, None, 2)).to_zarr(d / "hourly.zarr", mode="w")
    with pytest.raises(ValueError, match="without gaps"):
        st.score(str(d / "hourly.zarr"), **kw)
    m.isel(time=np.r_[0, 48:m.sizes["time"]]).to_zarr(d / "chopped.zarr", mode="w")  # its first two stamps are one day apart
    with pytest.raises(ValueError, match="without gaps"):
        st.score(str(d / "chopped.zarr"), **kw)
    day = m.fillna(0).resample(time="1D").mean()
    day[LE].attrs["units"] = "W m-2"
    day[GPP] = day[LE].assign_attrs(units=st.UNITS[GPP])
    # a daily carbon flux, a misspelt name, and a coordinate that only looks like a submitted variable
    day.assign(LE=day[LE]).set_coords(LE).to_zarr(d / "none.zarr", mode="w")
    with pytest.raises(ValueError, match=r"nothing scored: .*'LE'"):
        st.score(str(d / "none.zarr"), **kw)
    for bad in (day[[GPP]].expand_dims(member=48).transpose("site", "time", "member"), day.isel(site=[*range(len(SITE)), 1])):
        bad.to_zarr(d / "dims.zarr", mode="w")  # 48 members are not 48 half-hours; a site may appear once
        with pytest.raises(ValueError, match="expected time only"):
            st.score(str(d / "dims.zarr"), **kw)
    day.assign(LE=day[LE]).to_zarr(d / "daily.zarr", mode="w")
    st.score(str(d / "daily.zarr"), **kw)
    run = json.loads((d / "x/run.json").read_text())
    assert run["scored"] == [LE] and sorted(run["not_scored"]) == sorted([GPP, "LE"])
    assert run["not_submitted"] == [v for v in st.UNITS if v not in (LE, GPP)] and run["uses_past_targets"] is False
