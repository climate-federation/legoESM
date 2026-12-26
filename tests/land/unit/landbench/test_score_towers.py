"""Tower scorer: known answers for every score, matched sampling, site groups, and baselines that cannot see the test data."""
import functools
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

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


def one(obs, mod, minutes=30, days=DAYS, sun=SUN, clim=-99.0):
    steps = dt(minutes) if np.isscalar(minutes) else dt(30).copy(data=minutes)
    return {r["variable"]: r for r in st.score_window(obs, mod, {v: np.full((len(days), 48), clim) for v in mod}, sun, steps, days)}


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
    r = one(mixed, {LE: np.where(first, 17.0, o)}, [60, 30])[LE]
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


def test_skill_uses_climatology_on_the_same_steps_and_days():
    o = {v: np.where(SUN > 0, 7.0, 3.0) + 0.1 * noise((N, 48), i) for i, v in enumerate(st.UNITS)}
    for v in o:
        o[v][:, ::7] = np.nan  # the climatology is right at night and 2 too low by day; so are its means over measured steps
    o[LE][100:200] = np.nan
    clim = {v: np.where(SUN > 0, 5.0, 3.0) for v in o}
    rows = {r["variable"]: r for r in st.score_window(o, {LE: o[LE] + 0.25, GPP: o[GPP] - 0.5}, clim, SUN, dt(30), DAYS)}
    assert rows[GPP]["rmse_clim"] == pytest.approx(2, abs=0.01) and rows[GPP]["skill"] == pytest.approx(0.75, abs=0.01)  # daytime means
    share = 24 / 48  # half of the steps are day
    assert rows[LE]["rmse_clim"] == pytest.approx(2 * share, abs=0.01) and rows[LE]["skill"] == pytest.approx(0.75, abs=0.01) and rows[LE]["n_days"] == N - 100
    day = {r["variable"]: r for r in st.score_window(o, {LE: np.full(N, 5.0)}, clim, SUN, dt(30), DAYS)}[LE]  # a daily submission: same reference
    assert day["rmse_clim"] == rows[LE]["rmse_clim"]
    dead = st.score_window({v: np.full((N, 48), 3.0) for v in o}, {LE: np.zeros((N, 48))}, {LE: np.full((N, 48), 3.0)}, SUN, dt(30), DAYS)
    assert dead[0]["rmse"] == 3 and "skill" not in dead[0]  # a dead sensor does not stop the run and gives no skill
    for bad, base in ((o[LE], o[LE]), (np.full((N, 48), 1e200), clim[LE])):
        with np.errstate(over="ignore"), pytest.raises(ValueError, match="skill is undefined"):
            st.score_window(o, {LE: np.nan_to_num(bad)}, {LE: np.nan_to_num(base)}, SUN, dt(30), DAYS)
    with pytest.raises(ValueError, match="no climatology value at"):
        st.score_window(o, {LE: clim[LE]}, {LE: np.where(np.arange(N)[:, None] == 9, np.nan, clim[LE])}, SUN, dt(30), DAYS)


SOIL = "SWC_F_MDS_1"


def process(obs, mod, met=None, minutes=30, clim=None):
    met = {"VPD": np.tile(HOUR, (N, 1)), "SW_IN": SUN, "TA": np.repeat(-np.cos(W)[:, None], 48, 1), "VPD_flag": 0 * SUN, "SW_IN_flag": 0 * SUN, **(met or {})}
    return {r["variable"]: r for r in st.process_rows(obs, mod, clim or {v: np.full((N, 48), 1.0) for v in mod}, met, SUN, dt(minutes), DAYS)}


def every_step(x):
    return np.repeat(np.asarray(x, float)[:, None], 48, 1)


def moist_tower(rank_to_ef):
    """Tower with Rnet 200 W m-2 whose LE / (LE + H) is a function of the rank (0 to 1) of its soil water."""
    rank = np.random.default_rng(3).permutation(N) / (N - 1)
    ef = every_step(rank_to_ef(rank))
    return rank, {**{v: np.full((N, 48), 200.0) for v in st.UNITS}, SOIL: every_step(10 + 20 * rank), LE: 150 * ef, H: 150 * (1 - ef)}


def test_evaporative_fraction_against_soil_water():
    rank, obs = moist_tower(lambda r: 0.2 + 0.1 * np.floor(5 * r * (N - 1) / N))  # 0.2, 0.3 ... 0.6 in the five bins
    r = process(obs, {**obs, SOIL: 3 * obs[SOIL] ** 2})["EF_SWC"]  # another level and scale: the same response
    assert r["n_days"] == N and r["curve_rmse"] == pytest.approx(0, abs=1e-9) and r["soil_rank_corr"] == pytest.approx(1)
    wrong_days = process(obs, {**obs, SOIL: 100 - obs[SOIL]})["EF_SWC"]  # 0.6 ... 0.2 instead of 0.2 ... 0.6
    assert wrong_days["curve_rmse"] == pytest.approx(np.sqrt(0.08), abs=2e-3) and wrong_days["soil_rank_corr"] == pytest.approx(-1)
    constant = process(obs, {**obs, SOIL: 0 * obs[SOIL]})["EF_SWC"]  # one ratio, 0.4, everywhere
    assert constant["curve_rmse"] == pytest.approx(np.sqrt(0.02), abs=2e-3) and constant["soil_rank_corr"] == 0
    none = process(obs, {**obs, LE: 0 * SUN, H: 0 * SUN})["EF_SWC"]["curve_rmse"]  # no flux: the end of EF_RANGE further from the tower, 2 or (for 0.6) -1
    assert none == pytest.approx(np.sqrt(np.mean(np.array([1.8, 1.7, 1.6, 1.5, 1.6]) ** 2)), abs=2e-3)
    assert "EF_SWC" not in process({**obs, LE: 0 * SUN + 150, H: 0 * SUN - 100}, obs)  # a measured fraction of 3
    assert process(obs, {**obs, LE: 900 + SUN, H: -800 - SUN})["EF_SWC"]["curve_rmse"] == pytest.approx(np.sqrt(np.mean((2 - np.arange(2, 7) / 10) ** 2)), abs=2e-3)
    ref = process(obs, obs, clim={**obs, SOIL: 0 * obs[SOIL]})["EF_SWC"]
    assert ref["curve_rmse"] == 0 and ref["curve_rmse_clim"] == constant["curve_rmse"] and ref["soil_rank_corr_clim"] == 0


def test_evaporative_fraction_uses_common_daytime_steps_and_sunny_days():
    rank, obs = moist_tower(lambda r: 0.2 + 0.5 * r)
    perfect = {v: x.copy() for v, x in obs.items()}
    gap = np.random.default_rng(4).random((N, 48)) < 0.2
    for v, g in ((LE, gap), (H, np.roll(gap, 5, 1)), (SOIL, np.roll(gap, 9, 1))):
        obs[v] = np.where(g, np.nan, obs[v])
        perfect[v] = np.where(g | (SUN == 0), 1e6, perfect[v])  # absurd at night and where the tower has no value
    any_gap = gap | np.roll(gap, 5, 1) | np.roll(gap, 9, 1)
    keep = (SUN > 0) & ~any_gap
    n = (keep.sum(1) >= 0.5 * (SUN > 0).sum(1)).sum()
    assert 200 < n < N
    model = {v: np.where(keep, x, 1e6) for v, x in perfect.items()}  # one absurd value at a step not common to all would show
    r = process(obs, model)["EF_SWC"]
    assert r["n_days"] == n and r["curve_rmse"] == pytest.approx(0, abs=1e-9)
    for count, there in ((199, False), (200, True)):
        dark = {**obs, RN: every_step(np.where(np.arange(N) < N - count, 99.9, 100.1))}
        assert ("EF_SWC" in process({**dark, LE: moist_tower(lambda r: r)[1][LE], H: moist_tower(lambda r: r)[1][H], SOIL: every_step(rank)}, perfect)) == there
    few_levels = {**obs, SOIL: np.where(np.isnan(obs[SOIL]), np.nan, every_step(np.floor(4 * rank)))}  # four levels cannot fill five bins
    assert "EF_SWC" not in process(few_levels, perfect)


def test_photosynthesis_against_vpd():
    vpd = np.random.default_rng(5).permutation(N * 48).reshape(N, 48) / 100.0
    lit = SUN > 300
    order = np.full((N, 48), np.nan)
    order[lit] = st.bins(vpd[lit])
    obs = {**{v: np.full((N, 48), np.nan) for v in st.UNITS}, GPP: np.where(lit, 12.0 - 2 * order, np.where(SUN > 0, 8.0, np.nan))}  # 12, 10 ... 4: mean 8
    model = np.where(lit, obs[GPP], 1e6)
    met = {"VPD": vpd}
    r = process(obs, {GPP: 2 * model}, met)["GPP_VPD"]
    assert r["n_steps"] == lit.sum() and r["curve_rmse"] == pytest.approx(0, abs=1e-9) and r["mean_ratio"] == pytest.approx(2)
    flat = process(obs, {GPP: np.where(lit, 5.0, 1e6)}, met)["GPP_VPD"]
    assert flat["curve_rmse"] == pytest.approx(np.sqrt(np.mean(np.array([4, 2, 0, -2, -4]) ** 2)) / 8, abs=2e-3)
    assert process(obs, {GPP: 0 * SUN}, met)["GPP_VPD"]["curve_rmse"] == pytest.approx(np.sqrt(1 + np.mean(np.array([4, 2, 0, -2, -4]) ** 2) / 64), abs=2e-3)
    # filled forcing, dull light and the days without growth stay out: absurd model values there change nothing
    for name in ("VPD_flag", "SW_IN_flag"):
        half = np.arange(N) % 2 == 1
        r = process(obs, {GPP: np.where(half[:, None], 1e6, model)}, {**met, name: every_step(half)})["GPP_VPD"]
        assert r["n_steps"] == lit[~half].sum() and r["mean_ratio"] == pytest.approx(1, abs=1e-2)
    winter = np.arange(N) % 3 == 0
    r = process({**obs, GPP: np.where(winter[:, None], 0.25 * obs[GPP], obs[GPP])}, {GPP: np.where(winter[:, None], 1e6, model)}, met)["GPP_VPD"]
    assert r["n_steps"] == lit[~winter].sum() and r["mean_ratio"] == pytest.approx(1)
    for count, there in ((999, False), (1000, True)):
        measured = np.zeros(N * 48, bool)
        measured[np.flatnonzero(lit.ravel())[:count]] = True
        assert ("GPP_VPD" in process(obs, {GPP: model}, {**met, "VPD_flag": np.where(measured.reshape(N, 48), 0, 1)})) == there


def test_errors_on_dry_days():
    def dry_rows(*a):
        return {k: v for k, v in process(*a).items() if "dry" in k}
    rank = np.random.default_rng(6).permutation(N) / (N - 1)
    warm = np.isin(DAYS.month, range(4, 10))  # with TA = -cos(annual phase)
    obs = {**{v: np.full((N, 48), 50.0) for v in st.UNITS}, SOIL: every_step(10 + rank)}
    dry = np.zeros(N, bool)
    dry[warm] = rank[warm] <= np.quantile(rank[warm], 0.1)
    model = {v: every_step(np.where(dry, 57.0, np.where(warm, 48.0, 1e3))) for v in (LE, GPP)}
    r = dry_rows(obs, model)
    assert set(r) == {"LE_dry_days", "GPP_dry_days"} and dry.sum() == 37
    for x in r.values():
        assert x["n_days"] == 37 and (x["bias_dry"], x["rmse_dry"], x["bias_dry_minus_other"], x["rmse_dry_minus_other"]) == pytest.approx((7, 7, 9, 5))
        assert x["bias_dry_clim"] == pytest.approx(-49)
    gaps = np.random.default_rng(7).random((N, 48)) < 0.2  # absurd model values where the tower has none
    assert dry_rows({**obs, LE: np.where(gaps, np.nan, obs[LE])}, {LE: np.where(gaps, 1e6, model[LE])})["LE_dry_days"]["rmse_dry"] == pytest.approx(7)
    south = dry_rows(obs, model, {"TA": np.repeat(np.cos(W)[:, None], 48, 1)})["LE_dry_days"]
    assert south["bias_dry"] > 500  # there October to March is the warm half
    assert process(obs, {v: x[:, 0] for v, x in model.items()}) == {}  # a daily submission
    night = {**obs, LE: np.where(SUN > 0, obs[LE], np.nan)}  # daytime steps are enough; the model at night does not count
    assert dry_rows(night, {LE: np.where(SUN > 0, model[LE], 1e6)})["LE_dry_days"]["bias_dry"] == pytest.approx(7)
    for days, there in ((290, False), (291, True)):  # 29 or 30 dry days
        few = np.where((np.cumsum(warm) <= days)[:, None], obs[SOIL], np.nan)
        assert bool(dry_rows({**obs, SOIL: few}, model)) == there
    assert dry_rows({**obs, SOIL: 0 * SUN}, model) == {}  # soil water that never changes has no dry days
    for level, there in ((0.19, True), (0.21, False)):  # days that share the lowest value, up to twice the share DRY
        assert bool(dry_rows({**obs, SOIL: every_step(np.maximum(rank, np.quantile(rank[warm], level)))}, model)) == there


@pytest.mark.parametrize("name", ["EF_SWC", "GPP_VPD", "LE_dry_days", "GPP_dry_days"])
def test_process_scores_of_an_hourly_tower(name):
    """The tower reports hour means of what the model resolves by half-hours: a perfect model has no error."""
    rank, obs = moist_tower(lambda r: 0.2 + 0.5 * r)
    truth = {**obs, LE: obs[LE] + SUN / 50, GPP: 5 + SUN / 100 + every_step(rank)}
    tower = {v: np.repeat(x.reshape(N, 24, 2).mean(2), 2, 1) * np.where(np.arange(48) % 2, np.nan, 1) for v, x in truth.items()}
    r = process(tower, truth, minutes=60)[name]
    assert {k: v for k, v in r.items() if "rmse" in k and "clim" not in k and "other" not in k} == pytest.approx({"curve_rmse" if "dry" not in name else "rmse_dry": 0}, abs=1e-9)


def test_headline():
    share = {"NETRAD": .8, "LE_F_MDS": .6, "H_F_MDS": .4, "G_F_MDS": .2, "NEE_VUT_REF": .3, "GPP_NT_VUT_REF": .2, "RECO_NT_VUT_REF": .1,
             "SWC_F_MDS_1": -.7, "TS_F_MDS_1": -.1}  # energy .5, carbon .2, soil -.4
    extra = {"new_time": 0.0, "new_place": 0.1, "both": 0.5, "no_record": 9.0}
    assert set(st.UNITS) == set(share) == {v for x in st.VARIABLE_GROUPS.values() for v in x}
    rows = pd.DataFrame([{"site": f"S{i}", "group": g, "variable": v, "skill": share[v] - extra[g] + (0.3, 0, -5)[i]}
                         for v in share for g in extra for i in range(3)])  # best, middle and worst site
    h = st.headline(rows)
    assert h.loc[LE].to_dict() == pytest.approx({**{g: 0.6 - x for g, x in extra.items()}, "overall": 0.4})  # the middle site
    assert h.loc[["energy", "carbon", "soil"], "new_time"].tolist() == pytest.approx([0.5, 0.2, -0.4])
    assert h.loc["all", "new_time"] == pytest.approx(0.1)  # groups weigh the same, not variables (0.2 over the nine)
    assert h.loc["all", "overall"] == pytest.approx(0.1 - 0.2)  # mean of three site groups, no_record left out
    part = st.headline(rows[~rows.variable.isin(["SWC_F_MDS_1", *st.CARBON])])
    assert part.loc["soil", "new_time"] == pytest.approx(-0.05) and part.loc["carbon", "new_time"] == 0  # not scored = climatology
    assert part.loc["all", "new_time"] == pytest.approx(0.15) and np.isnan(part.loc[NEE, "new_time"])
    dead = rows[rows.group != "both"], pd.DataFrame([{"site": "S0", "group": "both", "variable": LE, "skill": np.nan}])  # only a constant record there
    assert st.headline(pd.concat(dead)).loc[["energy", "all"], "both"].tolist() == [0, 0] and np.isfinite(st.headline(pd.concat(dead)).loc["all", "overall"])
    process = pd.DataFrame([{"site": "S0", "group": "both", "variable": "GPP_VPD", "curve_rmse": 0.1}])  # a group with nothing but a process score
    assert "both" not in st.headline(pd.concat([rows[rows.group != "both"], process]))
    some = st.headline(rows[rows.group != "both"])
    assert np.isnan(some.loc["all", "overall"]) and some.loc["all", "new_place"] == pytest.approx(0.0, abs=1e-12)


def skills(values, group="new_time", variable=RN):
    return pd.DataFrame([{"site": s, "group": group, "variable": variable, "skill": x} for s, x in values.items()])


def test_bootstrap_draws_whole_clusters():
    splits = {"clusters": [["A", "B"]], "test_space": ["H1", "H2"]}
    known, held = skills({"A": 0.0, "B": 10.0, "C": 4.0}), skills({"H1": 1.0, "H2": 2.0}, "both")
    (b,) = st.bootstrap([pd.concat([known, held])], splits)
    # two units, {A, B} and C: both draws the cluster (1/4) gives the median of 0, 0, 10, 10; else 4.  Single towers would also give 0, 2, 7, 10
    share = b[RN, "new_time"].value_counts(normalize=True)
    assert set(share.index) == {4.0, 5.0} and share[5.0] == pytest.approx(0.25, abs=0.04) and len(b) == st.N_DRAWS == 2000
    share = b[RN, "both"].value_counts(normalize=True)  # the held-out towers are drawn apart, always two of them
    assert set(share.index) == {1.0, 1.5, 2.0} and share[1.5] == pytest.approx(0.5, abs=0.04)
    pd.testing.assert_frame_equal(b, st.bootstrap([pd.concat([known, held])], splits)[0])  # the same numbers every time
    shifted = pd.concat([known, held]).assign(skill=lambda x: x.skill - 0.25)
    b, c = st.bootstrap([pd.concat([known, held]), shifted], splits)  # the same draws for both models
    assert np.allclose((b - c)[RN][["new_time", "both"]], 0.25)
    process = pd.DataFrame([{"site": "A", "group": "both", "variable": "GPP_VPD", "curve_rmse": 0.1}])
    pd.testing.assert_frame_equal(st.bootstrap([pd.concat([known, held, process])], splits)[0], b)


def test_bootstrap_without_enough_towers():
    splits = {"clusters": [["A", "B"]], "test_space": []}
    rows = pd.concat([skills({"A": 0.1, "B": 0.3, "C": 0.2, "D": 0.2}), skills({"A": 0.5, "B": 0.6}, variable=LE), skills({"A": 0.4, "C": 0.6}, variable=GPP)])
    (b,) = st.bootstrap([rows], splits)
    b = b.xs("new_time", axis=1, level="group")
    assert b[RN].notna().all() and b[LE].isna().all()  # LE rests on one cluster: no spread to see
    assert 0 < b[GPP].isna().sum() < 400 and (b[GPP].isna() == b["carbon"].isna()).all()  # a draw of D alone (1 in 27) has no GPP: not 0
    assert b["energy"].isna().all() and b["all"].isna().all() and (b["soil"] == 0).all()  # soil water and temperature were never scored
    dead = pd.concat([rows, skills({x: np.nan for x in "ABCD"}, "both")])  # a site group with constant records only
    assert (st.headline(dead).loc["all", "both"], st.bootstrap([dead], splits)[0]["all", "both"].isna().all()) == (0, True)
    assert st.headline(rows).loc[["energy", "soil"], "new_time"].tolist() == pytest.approx([(0.2 + 0.55) / 4, 0])


def test_compare(tmp_path):
    x = np.arange(12) / 12
    (tmp_path / "splits.json").write_text(json.dumps({"clusters": [], "test_space": []}))
    run = {"towers": "t", "towers_built": "1", "climatology": "c", "climatology_git_sha": "g", "splits_sha256": st.digest(tmp_path / "splits.json")}
    for name, y, change in (("a", x, {}), ("b", 0.3 + x ** 2, {}), ("c", x, {"splits_sha256": "other"}), ("d", x, {"splits_sha256": "other"}), ("e", x, {"towers": "other"}), ("f", x, {"towers_built": "2"})):
        (tmp_path / name).mkdir()
        skills({f"T{i}": v for i, v in enumerate(y)}).to_csv(tmp_path / name / "sites.csv", index=False)
        (tmp_path / name / "run.json").write_text(json.dumps({**run, **change}))
    ab, ba = (st.compare(tmp_path / p, tmp_path / q, tmp_path / "out.csv", tmp_path / "splits.json").loc[RN].loc["new_time"] for p, q in ("ab", "ba"))
    assert ab.value == pytest.approx(5.5 / 12 - (0.3 + (25 + 36) / 288)) and ab.low < ab.value < ab.high < 0  # medians of the 6th and 7th tower
    assert ba.tolist() == pytest.approx([-ab.value, -ab.high, -ab.low], abs=2e-3)
    for other, what in (("c", "splits_sha256"), ("e", "'towers'"), ("f", "towers_built")):
        with pytest.raises(ValueError, match=what):
            st.compare(tmp_path / "a", tmp_path / other, tmp_path / "x.csv", tmp_path / "splits.json")
    (tmp_path / "f/run.json").write_text(json.dumps({k: v for k, v in run.items() if k != "towers_built"}))
    with pytest.raises(ValueError, match="towers_built"):  # neither says it: older scores
        st.compare(tmp_path / "f", tmp_path / "f", tmp_path / "x.csv", tmp_path / "splits.json")
    with pytest.raises(ValueError, match="splits_sha256"):  # alike, but not with this split
        st.compare(tmp_path / "c", tmp_path / "d", tmp_path / "x.csv", tmp_path / "splits.json")


def test_interval():
    x = pd.DataFrame({("a", "g"): np.arange(1001.0), ("b", "g"): np.r_[np.nan, np.arange(1000.0)]})
    r = st.interval(pd.Series({("a", "g"): 400.0, ("b", "g"): 1.0, ("c", "g"): np.nan}), x)
    assert r.loc[("a", "g")].tolist() == [400, 25, 975] and r.loc[("b", "g"), "value"] == 1 and r.loc[("b", "g"), ["low", "high"]].isna().all() and len(r) == 2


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
    ds.attrs = {"time_convention": st.bt.TIME_CONVENTION, "run_start_utc": f"build of {path.name}"}
    ds.to_zarr(path, mode="w")
    warmth = np.cos(w[None] + np.pi * (np.array(list(SITE)) == "CC-Sou")[:, None])
    met = {"VPD": 10 + warmth, "SW_IN": np.tile(sun, (ns, 1)), "TA": 10 - 10 * warmth, "VPD_flag": 0 * warmth, "SW_IN_flag": 0 * warmth}
    xr.Dataset({k: (("site", "time"), a.astype("float32")) for k, a in met.items()}, coords={"site": list(SITE), "time": time}).to_zarr(path.with_name("met.zarr"), mode="w")
    return ds


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("towers")
    (d / "splits.json").write_text(json.dumps({"train": [x for x in SITE if x != "BB-Hld"], "test_space": ["BB-Hld"], "test_years": [2015, 2016], "clusters": [["AA-Tim", "AA-Two"]]}))
    pd.DataFrame({"site": list(SITE), "lat": [50.0] * 5 + [-35.0]}).to_csv(d / "sites.csv", index=False)
    kw = {"splits": d / "splits.json", "sites": d / "sites.csv"}
    ds = make_store(d / "t.zarr")
    st.baselines(d / "base", towers=str(d / "t.zarr"), **kw)
    return d, ds, kw


def scoring(d, kw):
    return {**kw, "towers": str(d / "t.zarr"), "climatology": str(d / "base/climatology.zarr"), "forcing": str(d / "met.zarr")}


def test_groups_and_baseline_scores_from_the_command_line(world, monkeypatch, capsys):
    d, _, kw = world
    monkeypatch.setattr(st, "score", functools.partial(st.score, towers=str(d / "t.zarr"), forcing=str(d / "met.zarr"), **kw))  # the
    monkeypatch.setattr(st, "baselines", functools.partial(st.baselines, towers=str(d / "t.zarr"), **kw))  # shared stores do not exist here
    st.main(["score", str(d / "base/persistence.zarr"), "--out", str(d / "cli"), "--uses-past-targets", "yes", "--groups", "new_time",
             "--climatology", str(d / "base/climatology.zarr")])
    run = json.loads((d / "cli/run.json").read_text())
    assert run["groups"] == ["new_time"] and run["uses_past_targets"] is True and "energy" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        st.main(["score", str(d / "base/persistence.zarr"), "--out", str(d / "cli")])  # past targets not declared
    st.main(["baselines", "--out", str(d / "base_cli")])
    assert (d / "base_cli/climatology.zarr").is_dir()


def test_groups_and_baseline_scores(world, monkeypatch):
    d, ds, kw = world
    kw = scoring(d, kw)
    st.score(str(d / "base/climatology.zarr"), d / "s", past_targets=False, **kw)
    assert pd.read_csv(d / "s/headline.csv", index_col="skill").loc["all"].tolist() == [0] * 5  # climatology against itself
    r = pd.read_csv(d / "s/sites.csv")
    got = r[r.variable == LE].set_index(["group", "site"]).n_days
    assert got.to_dict() == {("no_record", "AA-New"): 731, ("new_time", "AA-Tim"): 731, ("new_time", "AA-Two"): 731, ("new_time", "AA-Tri"): 731,
                             ("new_time", "CC-Sou"): 731, ("new_place", "BB-Hld"): 730, ("both", "BB-Hld"): 731}
    process = r[~r.variable.isin(st.UNITS)].groupby("variable").apply(lambda x: sorted(set(x.group)), include_groups=False)
    assert process.to_dict() == {k: ["both", "new_place", "new_time", "no_record"] for k in ("GPP_VPD", "LE_dry_days", "GPP_dry_days")}  # Rnet stays below MIN_RNET here
    assert (r.curve_rmse == r.curve_rmse_clim).sum() == (r.variable == "GPP_VPD").sum() == 7 and (r.rmse_dry.dropna() == r.rmse_dry_clim.dropna()).all()
    assert not set(process.index) & set(pd.read_csv(d / "s/headline.csv").skill)
    le = r[(r.variable == LE) & (r.group == "new_time")]
    assert le.bias.abs().max() < 0.05 and le.amp_ratio.between(0.98, 1.02).all() and (le.phase_days.abs() < 1).all() and (le.anom_corr.abs() < 0.2).all()
    # an unseen grassland gets the mean of the fitted grassland sites 1, 2, 3: level 22 against its own 20 and 24
    assert r[(r.variable == LE) & r.site.isin(["AA-New", "BB-Hld"])].groupby("site").bias.mean().to_dict() == pytest.approx({"AA-New": 2, "BB-Hld": -2}, abs=0.1)
    with pytest.raises(ValueError, match="BB-Hld new_place LE_F_MDS: no model value"):
        st.score(str(d / "base/persistence.zarr"), d / "p", past_targets=True, **kw)
    s = st.score(str(d / "base/persistence.zarr"), d / "p", groups=("new_time", "no_record"), past_targets=True, **kw)
    h = pd.read_csv(d / "p/headline.csv", index_col="skill")
    assert list(h) == ["new_time", "no_record", "overall"] and np.isfinite(h.loc["all", "new_time"]) and np.isnan(h.loc["all", "overall"])
    assert json.loads((d / "p/run.json").read_text())["uses_past_targets"] is True
    a, b = (pd.read_csv(d / x / "sites.csv").query("group == 'new_time' and variable == @LE").set_index("site").rmse for x in ("p", "s"))
    assert h.loc[LE, "new_time"] == pytest.approx((1 - a / b).median(), abs=1e-4) and abs(h.loc[LE, "new_time"]) > 0.01
    u = pd.read_csv(d / "p/uncertainty.csv", index_col=["skill", "group"])
    assert u.loc[("all", "new_time"), "value"] == h.loc["all", "new_time"] and u.loc[("all", "new_time"), ["low", "high"]].isna().all()  # one draw in 256 is AA-New alone
    assert pd.read_csv(d / "s/uncertainty.csv", index_col=["skill", "group"]).loc[("all", "both")].isna().tolist() == [False, True, True]  # one held-out tower
    monkeypatch.setattr(st, "SPLITS", None)
    c = st.compare(d / "p", d / "s", d / "difference.csv", splits=kw["splits"])  # persistence minus climatology, whose skill is 0
    assert set(c.index.get_level_values("group")) == {"new_time", "no_record"} and np.allclose(c.loc["all"].loc["new_time"], u.loc["all"].loc["new_time"], atol=1e-4, equal_nan=True)
    assert len(pd.read_csv(d / "difference.csv")) == len(c)
    (d / "s2").mkdir()
    (d / "s2/run.json").write_text(json.dumps({**json.loads((d / "s/run.json").read_text()), "climatology_git_sha": "another"}))
    with pytest.raises(ValueError, match="climatology_git_sha"):
        st.compare(d / "p", d / "s2", d / "x.csv", splits=kw["splits"])
    p = zarr.open_group(d / "base/persistence.zarr", mode="r")[LE][SITE["AA-Two"]]
    np.testing.assert_array_equal(p[1::2], p[::2])  # an hourly value stands for both half-hours
    np.testing.assert_array_equal(p[48::2], ds[LE].values[SITE["AA-Two"], :-48:2])
    n = s[(s.variable == LE) & (s.score == "rmse")].set_index("group")
    assert n["count"].to_dict() == {"new_time": 4, "no_record": 1}


def test_process_scores_alone_are_refused(world, monkeypatch):
    d, _, kw = world
    monkeypatch.setattr(st, "pool", lambda: ThreadPoolExecutor(1))  # other processes would not see the next line
    monkeypatch.setattr(st, "MIN_DAYS", 10 ** 6)
    with pytest.raises(ValueError, match="nothing scored"):
        st.score(str(d / "base/climatology.zarr"), d / "none", past_targets=False, **scoring(d, kw))
    assert not (d / "none").exists()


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
    kw = {**scoring(d, kw), "out": d / "x", "past_targets": False}
    with pytest.raises(ValueError, match="is not the LandBench climatology baseline"):
        st.score(str(d / "base/climatology.zarr"), **{**kw, "climatology": str(d / "base/persistence.zarr")})
    make_store(d / "corrected.zarr")  # a rebuilt tower store, or another split, needs a new climatology
    (d / "other.json").write_text(json.dumps({"train": ["AA-New", "AA-Two", "AA-Tri", "CC-Sou"], "test_space": ["BB-Hld", "AA-Tim"], "test_years": [2015, 2016]}))
    for change in ({"towers": str(d / "corrected.zarr")}, {"splits": d / "other.json"}):
        with pytest.raises(ValueError, match="fitted for another tower store or split"):
            st.score(str(d / "base/climatology.zarr"), **{**kw, **change})  # an old baseline as the submission
        with pytest.raises(ValueError, match="for this tower store and split"):
            st.score(str(d / "corrected.zarr"), **{**kw, **change})  # an old baseline as the reference
    for k in ("climatology", "persistence"):  # the first baselines did not say what they were fitted on
        old = xr.open_zarr(d / f"base/{k}.zarr").load()
        del old.attrs["fitted_on"]
        old.to_zarr(d / f"old_{k}.zarr", consolidated=False)
        with pytest.raises(ValueError, match="fitted for another tower store or split"):
            st.score(str(d / f"old_{k}.zarr"), **kw)
    (d / "gap.json").write_text(json.dumps({"train": [x for x in SITE if x != "BB-Hld"], "test_space": ["BB-Hld"], "test_years": [2014, 2016]}))
    with pytest.raises(ValueError, match="not consecutive"):
        st.score(str(d / "base/climatology.zarr"), **{**kw, "splits": d / "gap.json"})
    table = pd.read_csv(kw["sites"])
    for name, bad in (("twice", pd.concat([table, table[:1]])), ("short", table[1:]), ("extra", pd.concat([table, pd.DataFrame({"site": ["ZZ-New"], "lat": [1.0]})]))):
        bad.to_csv(d / f"{name}.csv")
        for f in (lambda k: st.score(str(d / "base/climatology.zarr"), **k), lambda k: st.baselines(d / "none", towers=k["towers"], splits=k["splits"], sites=k["sites"])):
            with pytest.raises(ValueError, match="do not list the same towers"):
                f({**kw, "sites": d / f"{name}.csv"})
    m = ds[[LE]].copy(deep=True)
    m.assign_attrs(time_convention="UTC").to_zarr(d / "utc.zarr", mode="w")
    with pytest.raises(ValueError, match="time_convention 'UTC'"):
        st.score(str(d / "utc.zarr"), **kw)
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
    st.score(str(d / "daily.zarr"), **{**kw, "forcing": str(d / "nowhere.zarr")})  # only the process scores of half-hourly values need it
    run = json.loads((d / "x/run.json").read_text())
    assert run["scored"] == [LE] and sorted(run["not_scored"]) == sorted([GPP, "LE"])
    assert run["not_submitted"] == [v for v in st.UNITS if v not in (LE, GPP)] and run["uses_past_targets"] is False
