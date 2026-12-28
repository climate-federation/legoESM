"""LandBench tower forcing (``forcing/towers_met_hh.zarr``) as model input.

Steps are 30 min, stamped at their start in the tower's LOCAL STANDARD time on
the real (Gregorian) calendar; nothing is shifted to UTC and nothing is
interpolated.  Only the solar zenith angle needs UTC, and only there the site's
offset is applied (at the centre of the step).

Humidity: vapour pressure = saturation over water - VPD, with the curve the
store's own gap filling uses (:func:`legoesm.thermo.saturation_vapor_pressure`).
A measured VPD a little above that saturation (instrument formulas differ) gives
zero vapour, never a negative one.
CO2: the benchmark's global monthly mean, constant within a month.
Heights: the store has none, so the model takes its configured reference height.
"""
from __future__ import annotations

import csv

import jax.numpy as jnp
import numpy as np
import pandas as pd
import zarr

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.forcing.cru_jra import SNOW_RAIN_RAMP_K, snow_fraction
from legoesm.land.forcing.solar import cos_solar_zenith
from legoesm.thermo import moist_air_density, saturation_vapor_pressure

STEP_S = 1800.0
UNITS = {"TA": "degC", "VPD": "hPa", "PA": "kPa", "WS": "m s-1", "SW_IN": "W m-2", "LW_IN": "W m-2", "P": "mm per 30 min"}
TIME_CONVENTION = "TIMESTAMP_START, local standard time"


def read_co2(path) -> dict[tuple[int, int], float]:
    """(year, month) -> ppm from the benchmark's ``co2_global_monthly.csv``."""
    with open(path) as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {(int(r["year"]), int(r["month"])): float(r["co2_ppm"]) for r in rows}


def noleap_day(time: pd.DatetimeIndex) -> np.ndarray:
    """Day of a 365-day year (1 = 1 January, whole numbers), as the solar and monthly-climatology routines count:
    29 February repeats day 59, so every later date has the same number in all years."""
    d = time.dayofyear.values
    return d - (time.is_leap_year & (d > 59))  # coeff-ok: calendar, 28 February is day 59


def model_day(time: pd.DatetimeIndex) -> np.ndarray:
    """Days since 1 January 00:00 in a 365-day year, with the hour as a fraction: the land driver's clock for monthly maps."""
    return noleap_day(time) - 1 + (time.hour.values + time.minute.values / 60) / 24  # coeff-ok: 24 hours in a day


def tower_forcing(store, sites, start, n_steps: int, co2: dict) -> tuple[AtmToSurface, pd.DatetimeIndex]:
    """Forcing (step, site) of ``n_steps`` steps from the local time ``start``, and the start times of the steps.

    Raises on a site or step the store does not have, on other units, and on any non-finite value.
    """
    g = zarr.open_group(str(store), mode="r")
    if g.attrs.get("time_convention") != TIME_CONVENTION:
        raise ValueError(f"{store}: time_convention {g.attrs.get('time_convention')!r}, expected {TIME_CONVENTION!r}")
    names = [str(s) for s in g["site"][:]]
    if missing := sorted(set(sites) - set(names)):
        raise ValueError(f"{store} has no forcing for {missing}")
    row = np.array([names.index(s) for s in sites])
    place = {k: g[k][:][row].astype(np.float64) for k in ("lat", "lon", "utc_offset_h")}
    if not all(np.isfinite(v).all() for v in place.values()):
        raise ValueError(f"{store}: a site without coordinates or UTC offset among {list(sites)}")
    unit, _, origin = g["time"].attrs["units"].partition(" since ")
    if unit != "minutes":
        raise ValueError(f"{store}: time in {unit}")
    time = pd.date_range(start, periods=n_steps, freq="30min")
    first = int((time[0] - pd.Timestamp(origin)) / pd.Timedelta("30min"))
    stamps = g["time"][first:first + n_steps] if first >= 0 else np.zeros(0)
    if not np.array_equal(stamps, (time - pd.Timestamp(origin)) // pd.Timedelta("1min")):
        raise ValueError(f"{store} does not cover {time[0]} .. {time[-1]}")
    x = {}
    for v, units in UNITS.items():
        if g[v].attrs["units"] != units:
            raise ValueError(f"{store} {v}: units {g[v].attrs['units']!r}, expected {units!r}")
        x[v] = np.stack([g[v][int(i), first:first + n_steps] for i in row], 1).astype(np.float64)
        if not np.isfinite(x[v]).all():
            raise ValueError(f"{store} {v}: {int((~np.isfinite(x[v])).sum())} missing values")

    t_k, p = x["TA"] + constants.T_freeze, x["PA"] * 1000.0
    e = np.maximum(np.asarray(saturation_vapor_pressure(jnp.asarray(t_k))) - x["VPD"] * 100.0, 0.0)
    q = constants.epsilon * e / (p - (1.0 - constants.epsilon) * e)
    rain = x["P"] / STEP_S
    utc = time.values[:, None] + (STEP_S / 2 - np.round(place["utc_offset_h"] * 3600)).astype("timedelta64[s]")[None]  # centre of the step
    utc = pd.DatetimeIndex(utc.ravel())
    hour = (utc.hour + utc.minute / 60).values.reshape(n_steps, -1)
    lat, lon = (np.deg2rad(place[k])[None] for k in ("lat", "lon"))
    cosz = np.asarray(cos_solar_zenith(lat, lon, noleap_day(utc).reshape(n_steps, -1), hour))  # 0 at night
    ppm = np.array([co2[y, m] for y, m in zip(time.year, time.month)])[:, None]
    if not (np.isfinite(ppm) & (ppm > 0)).all():
        raise ValueError(f"CO2 missing between {time[0]} and {time[-1]}")
    full = np.ones_like(t_k)
    fields = dict(
        sw_down=x["SW_IN"], lw_down=x["LW_IN"], precip_total=rain,
        precip_snow=rain * np.asarray(snow_fraction(t_k, ramp_k=SNOW_RAIN_RAMP_K)),
        T_lowest=t_k, q_lowest=q, u_lowest=x["WS"], v_lowest=0 * full, p_lowest=p, p_surface=p,
        rho_lowest=np.asarray(moist_air_density(t_k, p, q)), cos_zenith=cosz, co2_ppmv=ppm * full,
        has_radiation=full, has_precipitation=full)
    return AtmToSurface(**{k: jnp.asarray(v, jnp.float64) for k, v in fields.items()}), time
