"""LandBench tower scores: a model against measured eddy-covariance values, and the two trivial baselines it has to beat.

A submission is a zarr store with dims (site, time), the variable names and units of UNITS, and times in the tower's local
standard time stamping the START of each 30-min step (or of each day: then only the 24-h variables are scored), which it
must declare as its attribute time_convention = "TIMESTAMP_START, local standard time".  A variable
may be absent; a missing value at a measured step is an error, never skipped.

Groups: new_time = known site, test years; new_place = held-out site, training years; both = held-out site, test years;
no_record = site outside the held-out list but without any measured training-period value, test years.
Scores per site and variable (summary = median and 25-75 % range over sites):
  daily   LE, H, Rnet, G, soil water, soil temperature: 24-h mean, model and tower through the store's own rule over the
          same measured steps (a daily submission is compared as it is).  NEE, GPP, RECO: mean over the measured daytime steps (night values are mostly filtered out).
          bias, rmse, nrmse = rmse / observed std; bias_closure = bias against LE or H divided by the site's
          (LE + H) / (Rnet - G), a sensitivity to the unclosed energy balance, not a score.
  season  each series minus its own fit (mean + annual + semi-annual harmonics): anom_corr; amp_ratio, phase_days
          (positive = model late) and abs_phase_days (to rank by) of the annual term, where the observed annual cycle stands out.  phase_days is empty for a
          model without an annual cycle: compare its site count with that of amp_ratio before comparing medians.
  diurnal RMSE between the mean diurnal cycles of a season over the half-hours with enough measurements (NEE and GPP: over
          daytime steps only, like their daily means).
Carbon days are sampled at the same steps in both series, which alone gives a climatology an anom_corr of about 0.3: read
the carbon anom_corr against the climatology baseline, not against 0.
Headline: skill = 1 - rmse / rmse_clim (0 = no better than climatology, 1 = perfect), daily values, per site, where rmse_clim is
the error of the climatology baseline computed in the same run from the same steps and days; median over sites; mean over the variables of each VARIABLE_GROUPS entry; mean over the three; mean over new_time, new_place and both.
no_record is shown, not averaged in.  A variable that was not or could not be scored counts as skill 0, as if climatology
had been submitted.  Without one of the site groups there is no overall number.
Uncertainty of the headline (uncertainty.csv): 95 % interval over N_DRAWS bootstrap samples of the towers.  Whole clusters of the split
(towers within 40 km) are drawn with replacement, held-out and other towers apart, the same draw for all variables and site
groups.  `compare` does it for the difference of two models over the same draws; an interval without 0 means that another sample of
such towers would hardly turn the ranking.  It covers the choice of towers, not that of the years or a model's random seed.  No
interval is given where a scored variable rests on a single cluster or a draw loses it; with few towers (count in summary.csv) it is rough.

Process scores, beside the headline and never in it; each also for the climatology (<score>_clim), the value to read it against.
Model and tower use the same measured steps; curves have N_BINS bins with equal numbers of values, equal values share a bin.
  EF_SWC        evaporative fraction LE / (LE + H) against soil water: per day the means over the common measured daytime steps,
                days with Rnet > MIN_RNET, per bin the ratio of the sums (one day with LE + H near 0 cannot spoil it).  Tower and
                model are each binned by their OWN soil water, whose levels differ between depths: the curve shows the response,
                soil_rank_corr (rank correlation of the two soil waters) whether the model is dry on the right days.
                A model whose soil water never changes gets one ratio in all bins; a tower whose ratios leave EF_RANGE is not scored.
  GPP_VPD       GPP, divided by its mean, against the measured VPD: half-hours with measured GPP, VPD and SW_IN > MIN_SUN, on days
                with GPP above GROWING of its 95th percentile.  mean_ratio = model / tower mean GPP.
                (A model is divided by at least 0.1 % of the tower's mean, so one without GPP is not perfect.)
  LE_dry_days, GPP_dry_days   errors of the daytime means on the DRY share of days with the lowest measured soil water within the six
                warmest calendar months, and the same minus the errors on the other days of these months.  The days are chosen from the tower alone, so a
                model that is dry at another time counts as wrong: these are errors on dry days, not a pure response.
                Days with equal soil water stay together; a tower where that selects more than twice DRY is not scored.
They need half-hourly values: a daily submission gets none.

Baselines: climatology = the same harmonics per half-hour, fitted on the site's training years, or the mean fit of the
training sites of its vegetation class; persistence = the same half-hour of the last earlier measured day, else climatology.
Persistence uses past targets, so held-out sites are left empty: score it with --groups new_time no_record.

Run (Slurm): score_towers.py baselines --out DIR | score_towers.py score MODEL.zarr --out DIR
--uses-past-targets yes|no [--groups ...] [--climatology STORE.zarr] | score_towers.py compare SCORES_A SCORES_B --out FILE.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xarray as xr
import zarr

_REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO / "scripts/data/landbench"))
import build_tower_store as bt  # noqa: E402

TOWERS = "/burg/glab/projects/LandBench/towers_hh.zarr"
FORCING = "/burg/glab/projects/LandBench/forcing/towers_met_hh.zarr"
MET = ("VPD", "SW_IN", "TA", "VPD_flag", "SW_IN_flag")
SPLITS = _REPO / "docs/landbench/splits_v2.json"
SITES = _REPO / "docs/landbench/tower_sites.csv"  # towers with coordinates, hence with forcing
UNITS = {"LE_F_MDS": "W m-2", "H_F_MDS": "W m-2", "NETRAD": "W m-2", "G_F_MDS": "W m-2", "NEE_VUT_REF": "umolCO2 m-2 s-1",
         "GPP_NT_VUT_REF": "umolCO2 m-2 s-1", "RECO_NT_VUT_REF": "umolCO2 m-2 s-1", "SWC_F_MDS_1": "%", "TS_F_MDS_1": "degC"}
CARBON = ("NEE_VUT_REF", "GPP_NT_VUT_REF", "RECO_NT_VUT_REF")
DIURNAL = ("LE_F_MDS", "H_F_MDS", "NETRAD", "G_F_MDS", "NEE_VUT_REF", "GPP_NT_VUT_REF")
HEADLINE_GROUPS = ("new_time", "new_place", "both")
GROUPS = (*HEADLINE_GROUPS, "no_record")
TITLE = "LandBench tower baseline: {}"
CLIMATOLOGY = "/burg/glab/projects/LandBench/baselines/towers/climatology.zarr"
VARIABLE_GROUPS = {"energy": ("NETRAD", "LE_F_MDS", "H_F_MDS", "G_F_MDS"), "carbon": CARBON, "soil": ("SWC_F_MDS_1", "TS_F_MDS_1")}
HEADLINE_ROWS = [*UNITS, *VARIABLE_GROUPS, "all"]
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
# All voted (author, codex, GLM; 2026-12-25)
MIN_DAYS, MIN_MONTHS = 180, 10  # scored days per site and variable; calendar months for anything seasonal
MIN_DAY_FRACTION = 0.5          # measured part of the daytime steps for a carbon day
MIN_BIN = 10                    # values per half-hour of a mean diurnal cycle; half of the half-hours must reach it
MIN_AMPLITUDE = 0.5             # observed annual amplitude / std of the anomalies, for amp_ratio and phase_days
MIN_CLOSURE_DAYS = 90
N_DRAWS, INTERVAL = 2000, (0.025, 0.975)
N_BINS = 5
MIN_RNET = 100.0                # W m-2, daytime mean of an EF day
MIN_SUN = 300.0                 # W m-2
GROWING = 0.3                   # of the 95th percentile of daily GPP
DRY = 0.1                       # share of the days with the lowest soil water
MIN_EF_DAYS, MIN_GPP_STEPS, MIN_DRY_DAYS = 200, 1000, 30
EF_RANGE = (-1.0, 2.0)          # a ratio of a model beyond it counts as its nearer end, one without LE + H > 0 as the end further from the tower's
MIN_CLASS = 3                   # fitted sites for a class climatology
MAX_AGE = 30                    # days that persistence looks back
FLOAT32 = 1e-6                  # relative resolution of the stores
FLAT = 1e-3                     # model variability / observed variability below which the model has none


def harmonics(days) -> np.ndarray:
    """(day, 5): 1, cos and sin of the annual, cos and sin of the semi-annual cycle."""
    w = 2 * np.pi * (days.dayofyear.values - 0.5) / np.where(days.is_leap_year, 366, 365)
    return np.stack([np.ones(len(w)), np.cos(w), np.sin(w), np.cos(2 * w), np.sin(2 * w)], 1)


def native_steps(dt, days) -> np.ndarray:
    """(day, 48) bool: steps at which the tower reports.  dt: native minutes per year (0 = no data that year)."""
    d = dt.reindex(year=days.year.values, fill_value=0).values[:, None]
    return (d == 30) | ((d == 60) & (np.arange(48) % 2 == 0))


def to_native(x, native) -> np.ndarray:
    """Half-hourly model on the tower's steps: an hourly tower value stands for the whole hour."""
    x = x.copy()
    hourly = native[:, 0] & ~native[:, 1]
    x[hourly, ::2] = (x[hourly, ::2] + x[hourly, 1::2]) / 2
    return np.where(native, x, np.nan)


def day_mean(x, sw, dt, days) -> np.ndarray:
    """24-h means by the rule of towers_daily.zarr."""
    t = {"time": pd.date_range(days[0], periods=x.size, freq="30min")}
    a, s = (xr.DataArray(z.ravel(), dims="time", coords=t) for z in (x, sw))
    return bt.daily_from_measured(a, sw_in_pot=s, dt_minutes=dt).values


def daytime_mean(x, sw, native) -> np.ndarray:
    """Mean over the measured daytime steps of each day with at least MIN_DAY_FRACTION of them."""
    day = native & (sw > 0)
    ok, n = day & np.isfinite(x), day.sum(1)
    keep = (n > 0) & (ok.sum(1) >= MIN_DAY_FRACTION * n) & ~(native & ~np.isfinite(sw)).any(1)
    return np.where(keep, np.where(ok, x, 0.0).sum(1) / np.maximum(ok.sum(1), 1), np.nan)


def daily_scores(o, m, days) -> dict:
    """Scores of daily series on the days where o is finite."""
    k = np.isfinite(o)
    o, m, days = o[k], m[k], days[k]
    r = {"n_days": len(o), "obs_mean": o.mean(), "obs_std": o.std(), "bias": (m - o).mean(), "rmse": np.sqrt(np.mean((m - o) ** 2))}
    if np.ptp(o) <= FLOAT32 * np.abs(o).max():  # a constant tower record: nothing to normalise with or correlate to
        return r
    r["nrmse"] = r["rmse"] / r["obs_std"]
    if days.month.nunique() >= MIN_MONTHS:
        x = harmonics(days)
        (co, cm) = (np.linalg.lstsq(x, y, rcond=None)[0] for y in (o, m))
        ro, rm = o - x @ co, m - x @ cm
        r["anom_corr"] = np.corrcoef(ro, rm)[0, 1] if rm.std() > FLAT * ro.std() else 0.0
        zo, zm = co[1] + 1j * co[2], cm[1] + 1j * cm[2]
        if abs(zo) >= MIN_AMPLITUDE * ro.std():
            r["amp_ratio"] = abs(zm) / abs(zo)
            if abs(zm) > FLAT * abs(zo):
                r["phase_days"] = np.angle(zm / zo) * 365.25 / (2 * np.pi)
                r["abs_phase_days"] = abs(r["phase_days"])  # signed shifts near half a year cancel in a median
    return r


def diurnal_scores(o, m, possible, days) -> dict:
    """RMSE between the season-mean diurnal cycles at the measured steps among the possible ones."""
    r = {}
    for s, months in SEASONS.items():
        k = np.isin(days.month, months)
        ok, steps = np.isfinite(o[k]) & possible[k], possible[k].any(0)
        use = ok.sum(0) >= MIN_BIN
        if steps.any() and use.sum() >= steps.sum() / 2:
            d = np.where(ok, m[k] - o[k], 0.0).sum(0)[use] / ok.sum(0)[use]
            r[f"diurnal_rmse_{s}"] = np.sqrt(np.mean(d ** 2))
    return r


def score_window(obs, mod, clim, sw, dt, days) -> list[dict]:
    """obs, clim (the climatology baseline): variable -> (day, 48); mod: variable -> (day, 48) or (day,); sw: potential
    radiation; one row per scored variable."""
    native, rows = native_steps(dt, days), []
    daily = {v: day_mean(o, sw, dt, days) for v, o in obs.items() if v not in CARBON}
    closure = np.nan
    if all(v in daily for v in bt.TARGETS[:4]):
        le, h, rn, g = (daily[v] for v in bt.TARGETS[:4])
        k = np.isfinite(le + h + rn + g)
        if k.sum() >= MIN_CLOSURE_DAYS and (rn - g)[k].sum() > 0:
            closure = (le + h)[k].sum() / (rn - g)[k].sum()

    def matched(v, x, who):
        """(daily series of the half-hourly x over the tower's measured steps, x on those steps)"""
        x = to_native(x, native)
        if (lost := np.isfinite(obs[v]) & ~np.isfinite(x)).any():
            missing(v, lost, who)
        x = np.where(np.isfinite(obs[v]), x, np.nan)
        return (daytime_mean(x, sw, native) if v in CARBON else day_mean(x, sw, dt, days)), x

    def missing(v, lost, who):
        raise ValueError(f"{v}: no {who} value at {int(lost.sum())} measured steps, first on {days[np.argwhere(lost)[0][0]].date()}")
    for v, m in mod.items():
        half_hourly = m.ndim == 2
        if v in CARBON and not half_hourly:
            continue
        o = obs[v]
        od = daytime_mean(o, sw, native) if v in CARBON else daily[v]
        if half_hourly:
            md, m = matched(v, m, "model")
        else:
            md, lost = m, np.isfinite(od) & ~np.isfinite(m)
            if lost.any():
                missing(v, lost, "model")
        if np.isfinite(od).sum() < MIN_DAYS:
            continue
        r = {"variable": v, **daily_scores(od, md, days)}
        r["rmse_clim"] = np.sqrt(np.nanmean((matched(v, clim[v], "climatology")[0] - od) ** 2))
        if "nrmse" in r:  # a constant tower record (a dead sensor) has no skill score
            if not (np.isfinite(r["rmse"]) and 0 < r["rmse_clim"] < np.inf):
                raise ValueError(f"{v}: rmse {r['rmse']}, of climatology {r['rmse_clim']}: skill is undefined")
            r["skill"] = 1 - r["rmse"] / r["rmse_clim"]
        if v in ("LE_F_MDS", "H_F_MDS") and closure > 0:
            r["bias_closure"] = r["bias"] + r["obs_mean"] * (1 - 1 / closure)
        if half_hourly and v in DIURNAL:
            possible = native & (sw > 0) if v in CARBON else native  # hourly years fill both half-hours, or they would weigh on :00 only
            r |= diurnal_scores(*(both_halves(z, native) for z in (o, m, possible)), days)
        rows.append(r)
    return rows


def bins(x) -> np.ndarray:
    """Number of the equal-count bin of every value; equal values share a bin."""
    return ((pd.Series(x).rank().values - 0.5) / len(x) * N_BINS).astype(int)


def ef_curve(soil, le, h) -> np.ndarray:
    """LE / (LE + H) per bin of soil water, NaN without LE + H > 0; a bin without days takes the ratio of all days."""
    k = bins(soil)
    le, both = (np.where(np.bincount(k, minlength=N_BINS) > 0, np.bincount(k, x, N_BINS), x.sum()) for x in (le, le + h))
    return np.divide(le, both, out=np.full(N_BINS, np.nan), where=both > 0)


def process_rows(obs, mod, clim, met, sw, dt, days) -> list[dict]:
    """Process scores (see the top) of one window, one row per process; met: the forcing MET as (day, 48); the rest as in score_window."""
    le, h, rn, water, gpp = "LE_F_MDS", "H_F_MDS", "NETRAD", "SWC_F_MDS_1", "GPP_NT_VUT_REF"
    native, rows = native_steps(dt, days), []
    half_hourly = {v for v, x in mod.items() if x.ndim == 2}
    model, ref = ({v: to_native(s[v], native) for v in half_hourly} for s in (mod, clim))

    def add(name, scores, **n):
        rows.append({"variable": name, **n, **scores(model), **{f"{k}_clim": x for k, x in scores(ref).items()}})

    def rms(x):
        return np.sqrt(np.mean(x ** 2))

    same = np.where(np.isfinite(obs[le] + obs[h] + obs[rn] + obs[water]), 1.0, np.nan)
    use = daytime_mean(obs[rn] * same, sw, native) > MIN_RNET
    if {le, h, water} <= half_hourly and use.sum() >= MIN_EF_DAYS:
        def day_values(s):
            return [daytime_mean(s[v] * same, sw, native)[use] for v in (water, le, h)]
        o = day_values(obs)
        tower, (low, high) = ef_curve(*o), EF_RANGE
        if len(set(bins(o[0]))) == N_BINS and ((tower >= low) & (tower <= high)).all():
            def ef(s):
                m = day_values(s)
                a, b = (pd.Series(x[0]).rank() for x in (o, m))
                c = ef_curve(*m)
                c = np.where(np.isnan(c), np.where(tower > (low + high) / 2, low, high), np.clip(c, low, high))
                return {"curve_rmse": rms(c - tower), "soil_rank_corr": a.corr(b) if b.nunique() > 1 else 0.0}
            add("EF_SWC", ef, n_days=int(use.sum()))

    daily = daytime_mean(obs[gpp], sw, native)
    if gpp in half_hourly and np.isfinite(daily).any():
        k = native & np.isfinite(obs[gpp]) & (met["VPD_flag"] == 0) & (met["SW_IN_flag"] == 0) & (met["SW_IN"] > MIN_SUN)
        k &= (daily > GROWING * np.nanpercentile(daily, 95))[:, None]
        b, level = bins(met["VPD"][k]), obs[gpp][k].mean() if k.any() else 0.0
        if k.sum() >= MIN_GPP_STEPS and len(set(b)) == N_BINS and level > 0:
            def curve(x):
                return np.bincount(b, x) / np.bincount(b) / max(x.mean(), 1e-3 * level)
            add("GPP_VPD", lambda s: {"curve_rmse": rms(curve(s[gpp][k]) - curve(obs[gpp][k])), "mean_ratio": s[gpp][k].mean() / level}, n_steps=int(k.sum()))

    warmest = pd.Series(met["TA"].mean(1)).groupby(days.month).mean().nlargest(6).index
    soil = daytime_mean(obs[water], sw, native)
    for v in [v for v in (le, gpp) if v in half_hourly]:
        o = daytime_mean(obs[v], sw, native)
        k = np.isfinite(o + soil) & np.isin(days.month, warmest)
        dry = soil[k] <= np.quantile(soil[k], DRY) if k.any() else np.zeros(0, bool)
        if MIN_DRY_DAYS <= dry.sum() <= 2 * DRY * len(dry):
            def errors(s):
                e = (daytime_mean(np.where(np.isfinite(obs[v]), s[v], np.nan), sw, native) - o)[k]
                a, b = ({"bias_dry": x.mean(), "rmse_dry": rms(x)} for x in (e[dry], e[~dry]))
                return a | {f"{n}_minus_other": a[n] - b[n] for n in a}
            add({le: "LE_dry_days", gpp: "GPP_dry_days"}[v], errors, n_days=int(dry.sum()))
    return rows


def years(splits, time):
    """(training years, test years): training is everything in the store before the first test year."""
    test = splits["test_years"]
    if test != list(range(test[0], test[-1] + 1)):
        raise ValueError(f"test years {test} are not consecutive")
    return list(range(pd.Timestamp(time[0]).year, min(test))), test


def window(a, y) -> np.ndarray:
    """(day, 48) values of a half-hourly series over the calendar years y."""
    return a.sel(time=slice(f"{y[0]}-01-01", f"{y[-1]}-12-31T23:30")).values.reshape(-1, 48).astype(float)


def is_daily(time) -> bool:
    """Cadence of a submission; the whole axis must have it, or a gap could pass a half-hourly store off as a daily one."""
    steps = {pd.Timedelta(x) for x in np.unique(np.diff(time))}
    if steps not in ({pd.Timedelta("30min")}, {pd.Timedelta("1D")}):
        raise ValueError(f"time steps {sorted(map(str, steps))[:3]}: a submission is half-hourly or daily, without gaps")
    return steps == {pd.Timedelta("1D")}


def model_window(ds, v, site, days, daily) -> np.ndarray:
    axis = days if daily else pd.date_range(days[0], periods=48 * len(days), freq="30min")
    x = ds[v].sel(site=site)
    if x.dims != ("time",):  # an extra dimension, or a site listed twice
        raise ValueError(f"{site} {v}: dimensions {x.dims} after choosing the site, expected time only")
    x = x.reindex(time=axis).values.astype(float)
    return x if daily else x.reshape(-1, 48)


def score_site(args) -> list[dict]:
    towers, model, climatology, forcing, site, held, groups, splits, daily = args
    t, ds, base = xr.open_zarr(towers, chunks=None).sel(site=site), xr.open_zarr(model, chunks=None), xr.open_zarr(climatology, chunks=None)
    met = None if daily else xr.open_zarr(forcing, chunks=None).sel(site=site)
    train, test = years(splits, t.time.values)
    if held:
        todo = {"new_place": train, "both": test}
    else:
        seen = any(np.isfinite(window(t[v], train)).any() for v in UNITS) if (t.dt_native_year.sel(year=train) > 0).any() else False
        todo = {"new_time" if seen else "no_record": test}
    rows = []
    for g, y in todo.items():
        if g in groups:
            days = pd.date_range(f"{y[0]}-01-01", f"{y[-1]}-12-31")
            obs = {v: window(t[v], y) for v in UNITS}
            mod = {v: model_window(ds, v, site, days, daily) for v in UNITS if v in ds.data_vars}
            clim = {v: model_window(base, v, site, days, False) for v in mod}
            try:
                r = score_window(obs, mod, clim, window(t.SW_IN_POT, y), t.dt_native_year, days)
                if not daily:
                    r += process_rows(obs, mod, clim, {v: window(met[v], y) for v in MET}, window(t.SW_IN_POT, y), t.dt_native_year, days)
            except ValueError as e:
                raise ValueError(f"{site} {g} {e}") from e
            rows += [{"site": site, "group": g, **x} for x in r]
    return rows


def pool():
    return ProcessPoolExecutor(int(os.environ.get("SLURM_CPUS_PER_TASK", 1)), mp_context=get_context("spawn"))


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Median, quartiles and number of sites per group, variable and score."""
    x = rows.melt(["site", "group", "variable"], var_name="score").dropna(subset="value")
    return x.groupby(["group", "variable", "score"]).value.describe()[["count", "25%", "50%", "75%"]].reset_index()


def roll_up(skill, zero) -> np.ndarray:
    """(..., UNITS, GROUPS) median skills -> (..., HEADLINE_ROWS, GROUPS and "overall"): the means of the headline.  zero (UNITS, GROUPS): not
    scored, counts as skill 0; any other NaN makes its means NaN."""
    filled, names = np.where(zero, 0.0, skill), list(UNITS)
    means = [filled[..., [names.index(v) for v in x], :].mean(-2) for x in VARIABLE_GROUPS.values()]
    means = np.stack([*means, np.mean(means, 0)], -2)
    out = np.concatenate([skill, means], -2)
    return np.concatenate([out, out[..., [GROUPS.index(g) for g in HEADLINE_GROUPS]].mean(-1, keepdims=True)], -1)


def wide(rows) -> pd.DataFrame:
    """Skill of every tower (rows) for every variable of UNITS and site group (columns)."""
    columns = pd.MultiIndex.from_product([UNITS, GROUPS], names=["variable", "group"])
    return rows[rows.variable.isin(list(UNITS))].set_index(["site", "variable", "group"]).skill.unstack(["variable", "group"]).reindex(columns=columns)


def median(x) -> np.ndarray:
    """(UNITS, GROUPS) medians over the towers."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns without any tower
        return np.nanmedian(x, 0).reshape(len(UNITS), len(GROUPS))


def not_scored(rows, skill) -> np.ndarray:
    """(UNITS, GROUPS): no skill although the site group has towers."""
    return np.isnan(skill) & np.isin(GROUPS, rows.group[rows.variable.isin(list(UNITS))])


def headline(rows) -> pd.DataFrame:
    """Skill per site group (columns, and "overall") for every variable, every variable group and "all" of them."""
    skill = median(wide(rows).values)
    out = pd.DataFrame(roll_up(skill, not_scored(rows, skill)), index=pd.Index(HEADLINE_ROWS, name="skill"), columns=[*GROUPS, "overall"])
    return out.drop(columns=[g for g in GROUPS if out[g].isna().all()])


def bootstrap(tables, splits: dict) -> list[pd.DataFrame]:
    """Headlines of N_DRAWS samples of the towers, (draw, (skill, group)) for each of the tables of site scores; the same draws for all."""
    cluster = {x: str(i) for i, c in enumerate(splits["clusters"]) for x in c}
    skills = [wide(t) for t in tables]
    towers = skills[0].index.union(skills[-1].index)
    unit = np.array([cluster.get(x, x) for x in towers])
    members = {c: np.flatnonzero(unit == c) for c in sorted(set(unit))}
    held, rng = {cluster.get(x, x) for x in splits["test_space"]}, np.random.default_rng(0)
    strata = [[c for c in members if (c in held) == h] for h in (True, False)]
    drawn = [np.concatenate([members[c] for s in strata if s for c in rng.choice(s, len(s))]) for _ in range(N_DRAWS)]
    names = pd.MultiIndex.from_product([HEADLINE_ROWS, [*GROUPS, "overall"]], names=["skill", "group"])
    out = []
    for rows, x in zip(tables, (s.reindex(towers).values for s in skills)):
        single = np.array([len(set(unit[np.isfinite(c)])) == 1 for c in x.T]).reshape(len(UNITS), len(GROUPS))
        samples = np.where(single, np.nan, np.stack([median(x[d]) for d in drawn]))
        full = median(x)
        zero = not_scored(rows, full) & ~np.isnan(full).all(0)  # a site group without any score: nothing to draw
        out.append(pd.DataFrame(roll_up(samples, zero).reshape(N_DRAWS, -1), columns=names))
    return out


def interval(value: pd.Series, samples: pd.DataFrame) -> pd.DataFrame:
    """value with its INTERVAL over the samples; none where a sample lacks it."""
    low, high = (samples.quantile(q).where(samples.notna().all()) for q in INTERVAL)
    return pd.DataFrame({"value": value, "low": low, "high": high}).rename_axis(["skill", "group"]).dropna(subset="value")


def digest(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def compare(a, b, out, splits=SPLITS) -> pd.DataFrame:
    """Difference of the headlines of two folders of scores, a minus b, for the site groups of both, with its interval over the same draws."""
    x, y = (json.loads((pathlib.Path(d) / "run.json").read_text()) for d in (a, b))
    differ = [k for k in ("towers", "towers_built", "climatology", "climatology_git_sha", "splits_sha256") if x.get(k) is None or x.get(k) != y.get(k)]
    if differ or x.get("splits_sha256") != digest(splits):
        raise ValueError(f"{a} and {b} were not scored alike, or not with {splits}: {differ or 'splits_sha256'}")
    tables = [pd.read_csv(pathlib.Path(x) / "sites.csv") for x in (a, b)]
    x, y = bootstrap(tables, json.loads(pathlib.Path(splits).read_text()))
    r = interval((headline(tables[0]) - headline(tables[1])).stack(future_stack=True), x - y)
    r.to_csv(out, float_format="%.4f")
    return r


def load_split(splits, sites) -> tuple[dict, pd.DataFrame]:
    """(split, table of its towers); raises unless every tower of the table is in exactly one of the two sets."""
    s, listed = json.loads(pathlib.Path(splits).read_text()), pd.read_csv(sites)
    if sorted(listed.site) != sorted(s["train"] + s["test_space"]):
        raise ValueError(f"{sites} and {splits} do not list the same towers, each once")
    return s, listed


def fitted_on(towers, splits: dict) -> dict:
    """What a climatology depends on: the tower store, the training years and the sites kept out of the fit."""
    t = xr.open_zarr(towers)
    train, _ = years(splits, t.time.values)
    return {"towers": str(towers), "towers_built": t.attrs.get("run_start_utc", ""), "train": [train[0], train[-1]],
            "held_out": sorted(splits["test_space"])}


def score(model, out, *, past_targets, groups=GROUPS, towers=TOWERS, splits=SPLITS, sites=SITES, climatology=CLIMATOLOGY, forcing=FORCING) -> pd.DataFrame:
    """Write sites.csv, summary.csv, headline.csv and run.json to out; returns the summary.  past_targets: does the model
    read measured targets of earlier days?"""
    (s, listed), ds, base = load_split(splits, sites), xr.open_zarr(model), xr.open_zarr(climatology).attrs
    ours = "fitted_on" in ds.attrs or str(ds.attrs.get("title")).startswith(TITLE.format(""))  # the first ones lack fitted_on
    if ours and ds.attrs.get("fitted_on") != fitted_on(towers, s):
        raise ValueError(f"{model} is a baseline fitted for another tower store or split")
    if base.get("title") != TITLE.format("climatology") or base.get("fitted_on") != fitted_on(towers, s):
        raise ValueError(f"{climatology} is not the LandBench climatology baseline for this tower store and split: run the baselines command")
    if ds.attrs.get("time_convention") != bt.TIME_CONVENTION:
        raise ValueError(f"time_convention {ds.attrs.get('time_convention')!r}, expected {bt.TIME_CONVENTION!r}")
    for v in ds.data_vars:
        if v in UNITS and ds[v].attrs.get("units") != UNITS[v]:
            raise ValueError(f"{v}: units {ds[v].attrs.get('units')!r}, expected {UNITS[v]!r}")
    daily = is_daily(ds.time.values)
    jobs = [(towers, model, climatology, forcing, x, x in s["test_space"], groups, s, daily) for x in listed.site]
    with pool() as ex:
        rows = pd.DataFrame([r for x in ex.map(score_site, jobs) for r in x])
    if rows.empty or not rows.variable.isin(list(UNITS)).any():  # process scores alone make no headline
        raise ValueError(f"nothing scored: {model} has {list(ds.data_vars)}; known are {list(UNITS)}, carbon fluxes only half-hourly")
    scored = [v for v in UNITS if v in set(rows.variable)]
    r, h, out = summary(rows), headline(rows), pathlib.Path(out)
    u = interval(h.stack(future_stack=True), bootstrap([rows], s)[0])
    run = json.dumps({
        "model": str(model), "towers": str(towers), "towers_built": base["fitted_on"]["towers_built"], "splits": str(splits), "splits_sha256": digest(splits), "sites": str(sites), "climatology": str(climatology),
        "climatology_git_sha": base["git_sha"], "groups": list(groups), "git_sha": bt._git_sha(), "uses_past_targets": past_targets,
        "scored": scored, "not_scored": [v for v in ds.data_vars if v not in scored], "not_submitted": [v for v in UNITS if v not in ds.data_vars]})
    out.mkdir(parents=True, exist_ok=True)  # nothing is written before every check has passed
    rows.to_csv(out / "sites.csv", index=False, float_format="%.12g")
    r.to_csv(out / "summary.csv", index=False, float_format="%.6g")
    h.to_csv(out / "headline.csv", float_format="%.4f")
    u.to_csv(out / "uncertainty.csv", float_format="%.4f")
    (out / "run.json").write_text(run)
    return r


def both_halves(x, native) -> np.ndarray:
    """Hourly days: the hour's value in both of its half-hours."""
    x = x.copy()
    hourly = native[:, 0] & ~native[:, 1]
    x[hourly, 1::2] = x[hourly, ::2]
    return x


def bin_fits(o, days) -> np.ndarray:
    """(48, 5) harmonic coefficients per half-hour of the day; NaN where the values are too few or miss a season."""
    ok, x = np.isfinite(o).astype(float), harmonics(days)
    months = (ok.T @ (days.month.values[:, None] == np.arange(1, 13)) > 0).sum(1)
    good, c = (ok.sum(0) >= MIN_DAYS) & (months >= MIN_MONTHS), np.full((48, 5), np.nan)
    a, b = np.einsum("db,di,dj->bij", ok, x, x), np.einsum("db,di->bi", np.nan_to_num(o), x)
    c[good] = np.linalg.solve(a[good], b[good][..., None])[..., 0]
    return c


def south(c, lat) -> np.ndarray:
    """Shift coefficients (..., 5) by half a year where lat < 0: the annual terms change sign."""
    return np.where((np.asarray(lat) < 0)[..., None, None], c * np.array([1, -1, -1, 1, 1]), c)


def class_fits(fits, igbp, lat) -> dict[str, np.ndarray]:
    """Vegetation class -> (48, 5) mean of the site fits (site, 48, 5) in northern phase; "" and small classes: all sites."""
    f, igbp = south(fits, lat), np.asarray(igbp)

    def mean(x):
        n = np.isfinite(x).sum(0)
        return np.where(n > 0, np.nansum(x, 0) / np.maximum(n, 1), np.nan), n
    every, _ = mean(f)
    if not np.isfinite(every).all():
        raise ValueError("a half-hour without any fitted training site")
    out = {"": every}
    for c in set(igbp) - {""}:
        m, n = mean(f[igbp == c])
        out[c] = np.where(n >= MIN_CLASS, m, every)
    return out


def persist(o, fallback) -> np.ndarray:
    """(day, 48): the value of the same half-hour on the last EARLIER day that has one, at most MAX_AGE days back."""
    d = np.arange(len(o))[:, None]
    last = np.maximum.accumulate(np.where(np.isfinite(o), d, -MAX_AGE - 1), 0)
    prev = np.vstack([np.full((1, o.shape[1]), -MAX_AGE - 1), last[:-1]])
    return np.where(d - prev <= MAX_AGE, np.take_along_axis(o, np.maximum(prev, 0), 0), fallback)


def fit_site(args) -> np.ndarray:
    """(variable, 48, 5) own fits on the training years; all NaN at held-out sites, whose values are never read."""
    towers, site, held, train = args
    if held:
        return np.full((len(UNITS), 48, 5), np.nan)
    t = xr.open_zarr(towers, chunks=None).sel(site=site)
    days = pd.date_range(f"{train[0]}-01-01", f"{train[-1]}-12-31")
    native = native_steps(t.dt_native_year, days)
    return np.stack([bin_fits(both_halves(window(t[v], train), native), days) for v in UNITS])


def predict_site(args) -> None:
    towers, out, i, site, held, coef, days = args
    t, x = xr.open_zarr(towers, chunks=None).sel(site=site), harmonics(days)
    native, y = native_steps(t.dt_native_year, days), [days[0].year, days[-1].year]
    clim, pers = (zarr.open_group(out / f"{k}.zarr", mode="r+") for k in ("climatology", "persistence"))
    for v, c in zip(UNITS, coef):
        p = x @ c.T
        clim[v][i] = p.ravel().astype(np.float32)
        if not held:
            pers[v][i] = persist(both_halves(window(t[v], y), native), p).ravel().astype(np.float32)


def create_store(out, sites, time, variables, **attrs) -> None:
    """An empty submission; fails if it exists."""
    xr.Dataset(coords={"site": sites, "time": time}, attrs={"time_convention": bt.TIME_CONVENTION, "git_sha": bt._git_sha(), **attrs}).to_zarr(out, mode="w-", consolidated=False)
    g = zarr.open_group(out)
    for v in variables:
        g.create_array(v, shape=(len(sites), len(time)), chunks=(1, bt.TIME_CHUNK), dtype="float32", fill_value=np.nan, dimension_names=("site", "time"), attributes={"units": UNITS[v]})
    zarr.consolidate_metadata(out)


def baselines(out, towers=TOWERS, splits=SPLITS, sites=SITES) -> None:
    (s, listed), t, out = load_split(splits, sites), xr.open_zarr(towers), pathlib.Path(out)  # latitudes: the store's have gaps
    names, lat = listed.site.values.astype(str), listed.lat.values
    igbp, held = t.igbp.sel(site=names).values.astype(str), np.isin(names, s["test_space"])
    train, test = years(s, t.time.values)
    days = pd.date_range(f"{train[0]}-01-01", f"{test[-1]}-12-31")
    with pool() as ex:
        own = np.stack(list(ex.map(fit_site, [(towers, x, h, train) for x, h in zip(names, held)])))  # site, variable, 48, 5
        coef = own.copy()
        for j in range(len(UNITS)):
            c = class_fits(own[:, j], igbp, lat)
            other = south(np.stack([c.get(k, c[""]) for k in igbp]), lat)
            coef[:, j] = np.where(np.isfinite(own[:, j]), own[:, j], other)
        for k in ("climatology", "persistence"):
            create_store(out / f"{k}.zarr", names, pd.date_range(days[0], periods=48 * len(days), freq="30min"), UNITS, title=TITLE.format(k), fitted_on=fitted_on(towers, s))
        list(ex.map(predict_site, [(towers, out, i, x, h, coef[i], days) for i, (x, h) in enumerate(zip(names, held))]))


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("baselines").add_argument("--out", required=True)
    q = sub.add_parser("score")
    q.add_argument("model")
    q.add_argument("--out", required=True)
    q.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    q.add_argument("--uses-past-targets", choices=["yes", "no"], required=True, help="does the model read measured targets of earlier days?")
    q.add_argument("--climatology", default=CLIMATOLOGY, help="store of the climatology baseline")
    q = sub.add_parser("compare")
    q.add_argument("a")
    q.add_argument("b")
    q.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.cmd == "baselines":
        baselines(a.out)
    elif a.cmd == "compare":
        print(compare(a.a, a.b, a.out).round(3).to_string())
    else:
        r = score(a.model, a.out, groups=a.groups, climatology=a.climatology, past_targets=a.uses_past_targets == "yes")
        r["value"] = [f"{m:.3g} [{lo:.3g}, {hi:.3g}] n={int(n)}" for n, lo, m, hi in r[["count", "25%", "50%", "75%"]].values]
        print(r.pivot(index=["variable", "score"], columns="group", values="value").to_string())
        for k, v in json.loads((pathlib.Path(a.out) / "run.json").read_text()).items():
            print(f"{k}: {v}")
        print(pd.read_csv(pathlib.Path(a.out) / "headline.csv").to_string(index=False))


if __name__ == "__main__":
    main()
