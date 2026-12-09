#!/usr/bin/env python3
"""AMIP validation suite: sanity, conservation, seasonal biases, cross-sections,
Taylor diagram, 250 hPa kinetic-energy spectra, tropical OLR Hovmoller and
storm tracks for one legoESM run.

    amip_validation_suite.py --run RUN_DIR --out OUT_DIR [--sections a,b,...]

Sections: sanity, energy, seasonal, sections, taylor, spectra, hovmoller, storm.
Writes OUT/png/*.png, OUT/summary.json and OUT/summary.md, and the arrays of every
zonal-line figure and latitude-pressure section to OUT/compare_arrays.json (references
once, in OUT/../compare_reference_arrays.json).

References (each overridable on the command line; a missing reference prints a
WARNING and the model is plotted alone):
  ERA5 1979 (year-matched): monthly psl, zg, ua, va, ta, hus, hur and daily z,
      OLR staged at 1 deg from the Levante ERA5 pool (--era5-1979);
      tas from the ClimateEval ERA5 tree (--era5).
  GPCP 1979 precipitation (--gpcp).
  CERES-EBAF full record (2000-) TOA fluxes (--ceres): no 1979 data exist.
  CMIP6 AMIP 1979, r1i1p1f* lowest f, for the Taylor diagram (--cmip6-root).
  --ref-year Y or Y0-Y1 moves the ERA5 and CMIP6 references to that year or window (a later year of a
  multi-year run, or its mean annual cycle); see ref_tag below.
Observations are binned onto the model's 2.5 deg CMOR grid with
``regional_bias.bin_to_model`` (cos-lat area weights), the reduction every
other amip_bias script uses.  Global means are cos-lat weighted.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import pathlib
import re
import warnings

import numpy as np

from legoesm import constants

_DIR = pathlib.Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


rb = _load("regional_bias")
cme = _load("cmip6_ensemble_bias")
FS = _load("figure_scales")          # colour maps and colour-bar limits of the comparison figures

SEASONS = {"DJF": [1, 2, 12], "JJA": [6, 7, 8], "ANN": list(range(1, 13))}
ERA5_1979 = "/work/bb1596/b309178/diffESM/obs/era5_1979"
SECTIONS = ["sanity", "energy", "seasonal", "sections", "taylor", "spectra",
            "hovmoller", "storm"]
# Bellucci et al. (2010) southern ITCZ box (20S-0, 100W-150W) for the double-ITCZ index.
DITCZ_BOX = (-20.0, 0.0, 210.0, 260.0)


def warn(msg):
    print(f"WARNING: {msg}", flush=True)


# ------------------------------------------------------------- statistics ----
def wmean(f, lat, mask=None):
    """cos-lat weighted mean over finite (and masked) cells of a (..., lat, lon) field."""
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], f.shape[-2:])
    ok = np.isfinite(f) & (True if mask is None else mask)
    w = np.where(ok, w, 0.0)
    return float(np.sum(np.where(ok, f, 0.0) * w) / np.sum(w))


def taylor_stats(m, o, lat):
    """(pattern correlation, sigma_m / sigma_o, centred RMSE / sigma_o), cos-lat weighted."""
    ok = np.isfinite(m) & np.isfinite(o)
    dm = m - wmean(m, lat, ok)
    do = o - wmean(o, lat, ok)
    sm = np.sqrt(wmean(dm ** 2, lat, ok))
    so = np.sqrt(wmean(do ** 2, lat, ok))
    r = wmean(dm * do, lat, ok) / (sm * so)
    crmse = np.sqrt(wmean((dm - do) ** 2, lat, ok))
    return float(r), float(sm / so), float(crmse / so)


def bandpass_fft(x, dt_days, lo_days, hi_days, axis=0):
    """Ideal FFT band-pass keeping periods in [lo_days, hi_days] along ``axis``."""
    n = x.shape[axis]
    f = np.fft.rfftfreq(n, d=dt_days)
    with np.errstate(divide="ignore"):
        per = np.where(f > 0, 1.0 / f, np.inf)
    keep = (per >= lo_days) & (per <= hi_days)
    shape = [1] * x.ndim
    shape[axis] = f.size
    X = np.fft.rfft(x - x.mean(axis=axis, keepdims=True), axis=axis)
    return np.fft.irfft(X * keep.reshape(shape), n=n, axis=axis)


def remove_harmonics(x, nharm=3, axis=0):
    """Remove the time mean and the first ``nharm`` annual harmonics (one-year record)."""
    X = np.fft.rfft(x, axis=axis)
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(0, nharm + 1)
    X[tuple(sl)] = 0.0
    return np.fft.irfft(X, n=x.shape[axis], axis=axis)


def wk_east_west(hov, dt_days=1.0, kmax=3, pmin=30.0, pmax=96.0):
    """Eastward / westward power ratio of a (time, lon) field in the MJO band.

    Zonal wavenumbers 1..kmax, periods pmin..pmax days (Waliser et al. 2009).
    A wave moving east has phase lon - c t with c > 0.
    """
    nt, nx = hov.shape
    x = hov * np.hanning(nt)[:, None]
    P = np.abs(np.fft.fft2(x)) ** 2              # axes (freq, wavenumber)
    fr = np.fft.fftfreq(nt, d=dt_days)
    k = np.fft.fftfreq(nx, d=1.0 / nx)
    with np.errstate(divide="ignore"):
        per = np.abs(1.0 / fr)
    band = (per >= pmin) & (per <= pmax)
    F, K = np.meshgrid(fr, k, indexing="ij")
    B = band[:, None] & (np.abs(K) >= 1) & (np.abs(K) <= kmax)
    # numpy fft2 kernel exp(-2 pi i (f t + k x / N)): exp(i(k x - w t)), k, w > 0
    # (eastward) peaks at (f < 0, k > 0), its conjugate at (f > 0, k < 0) -> F*K < 0.
    east = P[B & (F * K < 0)].sum()
    west = P[B & (F * K > 0)].sum()
    return float(east / west)


def ke_spectrum(grid, vor_hat, div_hat):
    """Rotational and divergent kinetic energy per total wavenumber n.

    E(n) proportional to sum_m c_m |X_nm|^2 / (n (n + 1)), c_0 = 1, c_m>0 = 2,
    then scaled so that the sum over n equals the Gaussian-weighted global mean
    0.5 |V|^2 of the wind synthesised from the same coefficients
    (``gaussian.uv_from_vordiv``): Parseval by construction.  Returns
    (n, E_rot, E_div, scale_rot / scale_div); the last is 1 for an
    orthogonal transform and is the instrument check.
    """
    from legoesm.grids import gaussian as gs
    nmax = grid.n_max
    n_of = np.concatenate([[n] * (n + 1) for n in range(nmax + 1)])
    m_of = np.concatenate([np.arange(n + 1) for n in range(nmax + 1)])
    c = np.where(m_of == 0, 1.0, 2.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = np.where(n_of > 0, 1.0 / (n_of * (n_of + 1.0)), 0.0)

    def raw(X):
        return np.bincount(n_of, weights=c * inv * np.abs(np.asarray(X)) ** 2, minlength=nmax + 1)

    gw = np.asarray(grid.weights)

    def grid_ke(vh, dh):
        uc, vc = gs.uv_from_vordiv(grid, vh, dh)
        cl = np.asarray(grid.cos_lat)[:, None]
        ke = 0.5 * ((np.asarray(uc) / cl) ** 2 + (np.asarray(vc) / cl) ** 2)
        return float(np.sum(ke.mean(axis=1) * gw) / np.sum(gw))

    zero = np.zeros_like(np.asarray(vor_hat))
    er, ed = raw(vor_hat), raw(div_hat)
    sr = grid_ke(vor_hat, zero) / er.sum()
    sd = grid_ke(zero, div_hat) / ed.sum() if ed.sum() > 0 else sr
    return np.arange(nmax + 1), er * sr, ed * sd, float(sr / sd)


# ---------------------------------------------------------------- loaders ----
class Run:
    def __init__(self, run_dir):
        import xarray as xr
        self.dir = pathlib.Path(run_dir)
        self.name = self.dir.name
        self.xr = xr
        lf = self._file("fx", "sftlf")
        d = xr.open_dataset(lf)
        self.lat = np.asarray(d.lat, float)
        self.lon = np.asarray(d.lon, float) % 360.0
        self.land = np.asarray(d.sftlf) > 50.0

    def _file(self, table, var):
        fs = sorted(glob.glob(str(self.dir / "cmor" / table / f"{var}_{table}_*.nc")))
        if not fs:
            raise FileNotFoundError(f"{self.dir}/cmor/{table}/{var}_*")
        return fs[-1]

    def has(self, table, var):
        return bool(glob.glob(str(self.dir / "cmor" / table / f"{var}_{table}_*.nc")))

    def mon(self, var, plev=None, table="Amon"):
        """(12, lat, lon) or (12, plev, lat, lon) monthly field, months 1..12."""
        d = self.xr.open_dataset(self._file(table, var))
        v = d[var]
        if plev is not None:
            v = v.sel(plev=plev, method="nearest")
            assert abs(float(v.plev) - plev) < 1.0, (var, float(v.plev))
        mon = v["time"].dt.month.values
        assert sorted(mon.tolist()) == list(range(1, 13)), f"{var}: months {mon}"
        return np.asarray(v, float)[np.argsort(mon)]

    def plevs(self, var):
        return np.asarray(self.xr.open_dataset(self._file("Amon", var)).plev, float)

    def day(self, table, var):
        d = self.xr.open_dataset(self._file(table, var))
        v = d[var]
        out = np.asarray(v, float)
        plev = float(v.plev) if "plev" in v.coords and v.plev.size == 1 else None
        if out.ndim == 4:
            out = out[:, 0]
        return out, plev

    def manifest(self):
        return json.load(open(self.dir / "run_manifest.json"))


def season(a, s):
    """Mean of a (12, ...) array over a season's months."""
    return a[[m - 1 for m in SEASONS[s]]].mean(axis=0)


def regrid_obs(arr, rlat, rlon, R, label):
    rlat = np.asarray(rlat, float)
    rlon = np.asarray(rlon, float) % 360.0
    if rlat[0] > rlat[-1]:
        rlat = rlat[::-1]
        arr = arr[..., ::-1, :]
    if arr.ndim == 2:
        return rb.bin_to_model(arr, rlat, rlon, R.lat, R.lon, label=label)
    return np.stack([regrid_obs(a, rlat, rlon, R, label) for a in arr])


def dvar(d, name):
    """Data variable ``name`` of an ERA5 file, case-insensitive (cdo -t ecmwf writes MSL, Z, ...)."""
    hit = [k for k in d.data_vars if k.lower() == name.lower()]
    if len(hit) != 1:
        raise KeyError(f"{name} not uniquely in {list(d.data_vars)}")
    return d[hit[0]]


def olr_from_ttr(a):
    """ERA5 top net thermal radiation accumulation [J m-2, negative up] -> OLR [W m-2].

    The accumulation period is not in the file; pick the divisor (1 h or 24 h)
    whose global mean OLR is physical (150-350 W m-2) and refuse otherwise.
    """
    m = -float(np.nanmean(a))
    for sec in (1.0, 3600.0, 86400.0):
        if 150.0 <= m / sec <= 350.0:
            return -a / sec, sec
    raise ValueError(f"ERA5 ttr mean {-m:.4g} matches no accumulation period")


def era5_1979(R, fname, var, scale=1.0, plev=None, root=ERA5_1979):
    """(12, lat, lon) or (12, plev, lat, lon) ERA5 1979 field on the model grid, or None."""
    import xarray as xr
    root, fname = remap_era5(root, fname)
    p = pathlib.Path(root) / fname
    if not p.exists():
        warn(f"ERA5 1979 file missing: {p}")
        return None
    d = xr.open_dataset(p)
    v = dvar(d, var)
    lev = [c for c in v.dims if c not in ("time", "lat", "lon")]
    if plev is not None:
        v = v.sel({lev[0]: plev if float(d[lev[0]].max()) > 2000 else plev / 100.0}, method="nearest")
    a = np.asarray(v, float) * scale
    out = regrid_obs(a.reshape(-1, *a.shape[-2:]), d.lat, d.lon, R, f"ERA5 {var}")
    return out.reshape(*a.shape[:-2], R.lat.size, R.lon.size)


def era5_levels_pa(root, fname):
    import xarray as xr
    d = xr.open_dataset(pathlib.Path(root) / fname)
    lev = [c for c in d.dims if c not in ("time", "lat", "lon", "bnds")][0]
    p = np.asarray(d[lev], float)
    return p * (100.0 if p.max() < 2000 else 1.0)


def ref_clim(var, R, src, months, last_year=None, scale=1.0, first_year=None):
    try:
        out = rb._ref_clim(var, months, R.lat, R.lon, src=src, last_year=last_year,
                           first_year=first_year)
    except (SystemExit, OSError, ValueError, KeyError) as e:
        warn(f"reference {var} from {src} unusable: {e}")
        return None
    if out is None:
        warn(f"reference {var} not found under {src}")
        return None
    return out * scale


def ref_period(src, var):
    """'YYYY-MM to YYYY-MM' from the reference file name(s) under src/var (obs4MIPs / native6 time stamps)."""
    fs = sorted(glob.glob(f"{src}/{var}/*.nc"))
    stamps = [m.groups() for f in fs for m in [re.search(r"_(\d{6})\d*-(\d{6})\d*\.nc$", pathlib.Path(f).name)] if m]
    if not stamps:
        return "period unknown"
    a, b = min(s[0] for s in stamps), max(s[1] for s in stamps)
    return f"{a[:4]}-{a[4:]} to {b[:4]}-{b[4:]}"


# ------------------------------------------------- reference year (--ref-year) ----
# The suite's ERA5 references are year-matched to 1979 by default.  --ref-year Y (one later year of a multi-year
# run) or Y0-Y1 (a multi-year mean annual cycle, e.g. agu_talk_1130/combine_years.py) takes them instead from the
# ClimateEval tree over those years and from the staged files --era5-years/<tag>/<v>_<mon|day>_<tag>.nc; a file
# not staged there is missing, and the figure shows legoESM without it (the suite's missing-reference rule).
# The below-ground mask keeps ERA5 1979 surface pressure.  Default 1979: every path and label as before.
def ref_tag(args):
    """'1979' (default), 'Y' or 'Y0-Y1': the year or window of the ERA5 references and the CMIP6 Taylor dots."""
    t = str(getattr(args, "ref_year", "1979"))
    if not re.fullmatch(r"\d{4}(-\d{4})?", t):
        raise SystemExit(f"--ref-year {t!r}: expected YYYY or YYYY-YYYY")
    return t


def set_strict(args):
    """Switch the module to --strict-ref (ERA5_REMAP) or back off; a strict 1979 is refused (it would change nothing
    but the labels of the original suite)."""
    global ERA5_REMAP
    if getattr(args, "strict_ref", False):
        if ref_tag(args) == "1979":
            raise SystemExit("--strict-ref needs --ref-year other than 1979")
        ERA5_REMAP = (str(args.era5_years), ref_tag(args))
    else:
        ERA5_REMAP = None


def ref_span(args):
    """(first, last) calendar year of the reference tag."""
    t = ref_tag(args)
    return year_span(t) if "-" in t else (int(t), int(t))


def era5_staged(args, base, kind="mon"):
    """(root, file name) of the staged ERA5 file of variable ``base`` for the reference tag: 1979 under
    --era5-1979 (unchanged), any other tag under --era5-years/<tag>/."""
    t = ref_tag(args)
    if t == "1979":
        return args.era5_1979, f"{base}_{kind}_1979.nc"
    return f"{args.era5_years}/{t}", f"{base}_{kind}_{t}.nc"


# --strict-ref (with --ref-year Y0-Y1 or Y): ERA5 is the reference of EVERY panel.  Files the suites read under their
# ERA5 1979 names (*_mon_1979.nc, *_day_1979.nc: the below-ground mask's surface pressure, the stratosphere suite's
# fields) are read as --era5-years/<tag>/*_<tag>.nc, figure text "ERA5 1979" is relabelled "ERA5 <tag>" on saving,
# and radiation, precipitation and surface fluxes get ERA5's own fields of the same months as the main reference
# (CERES / GPCP kept as a second line).  Off (None) by default: nothing changes.
ERA5_REMAP = None          # (years root, tag)


def remap_era5(root, fname):
    """(root, file name), redirected to the reference tag under --strict-ref for an ERA5 1979 file name."""
    if ERA5_REMAP is not None and re.search(r"_(mon|day)_1979\.nc$", str(fname)):
        r, t = ERA5_REMAP
        return f"{r}/{t}", re.sub(r"_1979\.nc$", f"_{t}.nc", str(fname))
    return root, fname


def relabel_era5(text):
    """'ERA5 1979' -> 'ERA5 <tag>' under --strict-ref (not 'ERA5 1979-1999' and other ranges)."""
    if ERA5_REMAP is None:
        return text
    return re.sub(r"ERA5 1979(?![-\d])", f"ERA5 {ERA5_REMAP[1]}", text)


# ERA5 monthly means of daily forecast accumulations (pool sf/fc/1M), staged as <base>_mon_<tag>.nc: to the CMOR
# name, units and sign (ECMWF fluxes are positive downward; e is negative for evaporation).  The accumulation period
# is found from ttr with olr_from_ttr and used for every field of the same files.
ERA5_ACC = {"ttr": ("rlut", -1.0), "ttrc": ("rlutcs", -1.0), "tisr": ("rsdt", 1.0),
            "tp": ("pr", 1000.0), "e": ("evspsbl", -1000.0), "slhf": ("hfls", -1.0), "sshf": ("hfss", -1.0)}


ERA5_ALIAS = {"tisr": ("si",)}


def era5_flux(R, args, name):
    """(12, lat, lon) ERA5 field of the reference tag in CMOR units (W m-2; kg m-2 s-1 for pr, evspsbl) for
    name in rlut, rlutcs, rsdt, rsut, rsutcs, pr, evspsbl, hfls, hfss; None if a file is missing."""
    def raw(base):
        root, fn = era5_staged(args, base)
        for name in (base,) + ERA5_ALIAS.get(base, ()):          # cdo -t ecmwf writes tisr as SI
            try:
                return era5_1979(R, fn, name, 1.0, root=root)
            except KeyError:
                continue
        raise KeyError(f"{fn}: none of {(base,) + ERA5_ALIAS.get(base, ())}")
    ttr = raw("ttr")
    if ttr is None:
        return None
    _, sec = olr_from_ttr(ttr)
    if name in ("rsut", "rsutcs"):
        tisr, tsr = raw("tisr"), raw("tsr" if name == "rsut" else "tsrc")
        return None if tisr is None or tsr is None else (tisr - tsr) / sec
    base = [k for k, v in ERA5_ACC.items() if v[0] == name][0]
    a = ttr if base == "ttr" else raw(base)
    return None if a is None else a * ERA5_ACC[base][1] / sec


def era5_years_kw(args):
    """ref_clim year bounds for the ClimateEval ERA5 tree: last_year=1979 for 1979 (as before; the tree starts at
    REF_MIN_YEAR = 1979), else first_year..last_year of the tag."""
    if ref_tag(args) == "1979":
        return {"last_year": 1979}
    a, b = ref_span(args)
    return {"first_year": a, "last_year": b}


# ------------------------------------------------------- plotted arrays ----
# Every zonal-line figure and latitude-pressure section records the arrays it plots
# (model, reference, coordinates, units, season keys) in ARRAYS / REFS; write_arrays()
# saves them per run (OUT/compare_arrays.json) and the references once, shared
# (OUT/../compare_reference_arrays.json).  Values are rounded to ARRAY_SIG significant digits.
ARRAY_SIG = 4
# CMOR pressure-level output and ERA5 pressure levels both carry values below the ground (extrapolated by
# the writer / the reanalysis).  A zonal-mean point (p, lat) is masked (NaN, blank in the figures) where fewer
# than ABOVE_GROUND_MIN_FRACTION of the longitudes have p <= the annual-mean surface pressure, in the model OR
# in ERA5 1979: one mask, applied to the model and to every ERA5 reference alike (zonal_ground_mask).
ABOVE_GROUND_MIN_FRACTION = 0.5
BELOW_GROUND_NOTE = ("below-ground points masked (blank): fewer than half of the longitudes above the annual-mean surface "
                     "pressure in legoESM or ERA5 1979; the same mask on model and ERA5")
# every comparison of stratospheric water vapour with ERA5 carries this
ERA5_H2O_NOTE = ("ERA5 stratospheric humidity is poorly constrained (a reanalysis product, no HALOE/MLS/SWOOSH "
                 "assimilated): treat H2O differences above ~100 hPa as indicative only")


def above_ground_fraction(ps, plev):
    """(plev, lat) fraction of longitudes with plev <= ps; ps (lat, lon) [Pa], plev [Pa]."""
    return (np.asarray(ps, float)[None] >= np.asarray(plev, float)[:, None, None]).mean(-1)


def zonal_ground_mask(plev, ps_maps, frac=ABOVE_GROUND_MIN_FRACTION):
    """(plev, lat) True = masked: for ANY of the surface-pressure maps fewer than frac of the longitudes lie
    above the ground.  A non-finite ps raises (missing data is not a below-ground point)."""
    out = np.zeros((np.size(plev), np.shape(ps_maps[0])[0]), bool)
    for ps in ps_maps:
        if not np.isfinite(ps).all():
            raise ValueError("surface pressure has non-finite values: cannot build the below-ground mask")
        out |= above_ground_fraction(ps, plev) < frac
    return out


_GROUND = {}


def ground_mask(R, plev, root=ERA5_1979):
    """zonal_ground_mask on the model grid from the run's annual-mean ps and ERA5 1979's annual-mean sp
    (ps_mon_1979.nc under root, binned to the model grid like every other ERA5 map).  Missing ERA5 ps raises."""
    key = (str(R.dir), str(root))
    if key not in _GROUND:
        e = era5_1979(R, "ps_mon_1979.nc", "sp", root=root)
        if e is None:
            raise FileNotFoundError(f"ERA5 1979 surface pressure {root}/ps_mon_1979.nc needed for the below-ground mask")
        _GROUND[key] = (R.mon("ps").mean(0), e.mean(0))
    return zonal_ground_mask(plev, _GROUND[key])


def masked_rmse(d, mask):
    """Unweighted RMS of d over the points the (plev, lat) mask keeps; a non-finite kept point gives NaN (missing
    data is never skipped)."""
    return float(np.sqrt(np.mean(np.asarray(d, float)[~np.asarray(mask, bool)] ** 2)))


def masked(f, mask):
    """f (..., plev, lat) with the (plev, lat) mask set to NaN; None stays None."""
    return None if f is None else np.where(mask, np.nan, f)
ARRAYS = {"lines": {}, "sections": {}}
REFS = {}
REF_FILE = "compare_reference_arrays.json"


def rnd(a, sig=ARRAY_SIG):
    """Nested lists of floats rounded to ``sig`` significant digits; NaN / inf -> None."""
    a = np.asarray(a, float)
    if a.ndim == 0:
        return float(f"{a:.{sig}g}") if np.isfinite(a) else None
    return [rnd(x, sig) for x in a]


def record(kind, fig, var, units, lat, model, ref=None, ref_label=None, p=None, ref_lat=None, ref_p=None, note=None, extra=None,
           ref_sd=None):
    """Record the arrays a figure plots.  kind 'lines': model[season] has shape (lat,);
    kind 'sections': (p, lat) with p in Pa.  ref (same season keys) may sit on its own ref_lat / ref_p;
    ref_sd (same keys and shapes): the reference's year-to-year standard deviation, stored beside it."""
    assert kind in ARRAYS, kind
    lat = np.asarray(lat, float)
    want = (lat.size,) if kind == "lines" else (np.size(p), lat.size)
    for s, a in model.items():
        assert np.shape(a) == want, (fig, var, s, np.shape(a), want)
    key = f"{fig}/{var}"
    ent = {"units": units, "lat": rnd(lat, 6), "model": {s: rnd(a) for s, a in model.items()}, "ref": None}
    if p is not None:
        ent["p_hPa"] = rnd(np.asarray(p, float) / 100.0, 6)
    if note:
        ent["note"] = note
    if extra:
        ent.update(extra)
    if ref is not None:
        rl = lat if ref_lat is None else np.asarray(ref_lat, float)
        rp = p if ref_p is None else ref_p
        rwant = (rl.size,) if kind == "lines" else (np.size(rp), rl.size)
        for s, a in ref.items():
            assert np.shape(a) == rwant, (fig, var, "ref", s, np.shape(a), rwant)
        r = {"label": ref_label, "units": units, "lat": rnd(rl, 6), "ref": {s: rnd(a) for s, a in ref.items()}}
        if ref_sd is not None:
            r["ref_sd"] = {s: rnd(a) for s, a in ref_sd.items()}
        if rp is not None:
            r["p_hPa"] = rnd(np.asarray(rp, float) / 100.0, 6)
        REFS[key] = r
        ent["ref"] = {"key": key, "file": "shared", "label": ref_label}
    ARRAYS[kind][key] = ent


def merge_refs(shared, mine):
    """Merge this run's reference entries into the shared table.  Returns (merged, conflicts):
    a key already present with different content is a conflict and is NOT overwritten."""
    merged = dict(shared)
    conflicts = []
    for k, v in mine.items():
        if k not in merged:
            merged[k] = v
        elif json.dumps(merged[k], sort_keys=True) != json.dumps(v, sort_keys=True):
            conflicts.append(k)
    return merged, conflicts


def write_arrays(out, run_name):
    """Merge this process's recorded arrays into OUT/compare_arrays.json and the shared reference file."""
    import fcntl
    import os
    import tempfile
    out = pathlib.Path(out)
    shared_p = out.parent / REF_FILE
    with open(out.parent / (REF_FILE + ".lock"), "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        shared = json.load(open(shared_p)) if shared_p.exists() else {"format": "legoesm compare reference arrays v1", "entries": {}}
        merged, conflicts = merge_refs(shared["entries"], REFS)
        shared["entries"] = merged
        fd, tmp = tempfile.mkstemp(dir=out.parent, suffix=".tmp")
        with os.fdopen(fd, "w") as f:
            json.dump(shared, f, separators=(",", ":"))
        os.chmod(tmp, 0o644)            # mkstemp creates 0600; the shared file is read by other tools
        os.replace(tmp, shared_p)
        fcntl.flock(lk, fcntl.LOCK_UN)
    p = out / "compare_arrays.json"
    cur = json.load(open(p)) if p.exists() else {}
    if cur.get("run") != run_name:
        cur = {}
    cur.update({"format": "legoesm compare arrays v1", "run": run_name, "reference_file": f"../{REF_FILE}",
                "rounding": f"{ARRAY_SIG} significant digits; null = no data"})
    for kind in ("lines", "sections"):
        cur.setdefault(kind, {}).update(ARRAYS[kind])
    cur.setdefault("local_refs", {})
    for k in conflicts:            # this run's reference differs from the shared one: keep it with the run
        warn(f"reference {k} differs from the shared copy: stored in this run's file")
        cur["local_refs"][k] = REFS[k]
        cur["lines" if k in cur["lines"] else "sections"][k]["ref"]["file"] = "run"
    for k in REFS:
        if k not in conflicts:
            cur["local_refs"].pop(k, None)
    with open(p, "w") as f:
        json.dump(cur, f, separators=(",", ":"))
    chk = json.load(open(shared_p))["entries"]      # lost-update check: every shared key must be there
    miss = [k for k in REFS if k not in conflicts and k not in chk]
    if miss:
        raise RuntimeError(f"shared reference file lost entries {miss}")
    print(f"arrays: {p} ({p.stat().st_size / 1e3:.0f} kB), shared references {shared_p} ({shared_p.stat().st_size / 1e3:.0f} kB)", flush=True)


# ---------------------------------------------------------------- plotting ----
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def coast(ax, R):
    ax.contour(R.lon, R.lat, R.land.astype(float), levels=[0.5], colors="k", linewidths=0.4)


def save(fig, out, name):
    if ERA5_REMAP is not None:
        from matplotlib.text import Text
        for t in fig.findobj(Text):
            t.set_text(relabel_era5(t.get_text()))
    p = out / "png" / name
    fig.savefig(p, dpi=150, bbox_inches="tight")
    _plt().close(fig)
    return str(p)


def map_rows(R, rows, title, units, key, out, name, contour=None, ref_name="reference", diff_name="bias"):
    """rows = [(label, model, obs or None)]; columns model / obs / bias.  ``ref_name`` names the second
    column and ``diff_name`` the third (the CMIP6 multi-model page compares with a model mean, not an observation).
    Colours and limits: figure_scales entry ``key`` (one data scale for every row, one difference scale)."""
    plt = _plt()
    sc = FS.get(key)
    vmin, vmax, lim = sc.lo, sc.hi, sc.blim
    low = None
    if os.environ.get("FIGURE_SCALES_STATS") and key.endswith(("psl", "zg500")):
        low = np.asarray(R.xr.open_dataset(R._file("fx", "orog")).orog, float) <= 1500.0
    FS.record(key, [x for _, m, o in rows for x in (m, o)], [m - o for _, m, o in rows if o is not None], low=low)
    fig, axs = plt.subplots(len(rows), 3, figsize=(15, 3.1 * len(rows)), squeeze=False)
    pcd = pcb = None
    for i, (lab, m, o) in enumerate(rows):
        for j, (f, t) in enumerate(((m, "legoESM"), (o, ref_name))):
            ax = axs[i, j]
            if f is None:
                ax.text(0.5, 0.5, "reference not available", ha="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            pcd = ax.pcolormesh(R.lon, R.lat, f, cmap=sc.cmap, vmin=vmin, vmax=vmax, shading="auto")
            if contour is not None:
                ax.contour(R.lon, R.lat, f, levels=contour, colors="k", linewidths=0.5)
            coast(ax, R)
            ax.set_title(f"{lab} {t}: mean {wmean(f, R.lat):.2f}", fontsize=9)
        ax = axs[i, 2]
        if o is None:
            ax.set_axis_off()
            continue
        d = m - o
        pcb = ax.pcolormesh(R.lon, R.lat, d, cmap=sc.bcmap, vmin=-lim, vmax=lim, shading="auto")
        coast(ax, R)
        rmse = np.sqrt(wmean(d ** 2, R.lat))
        ax.set_title(f"{lab} {diff_name}: mean {wmean(d, R.lat):+.2f}, RMSE {rmse:.2f}", fontsize=9)
    # bars below the panels (beside them they would cover the long difference-panel titles)
    fig.subplots_adjust(hspace=0.4)
    FS.bars(fig, [(pcd, axs[:, :2], units), (pcb, axs[:, 2], units)], orientation="horizontal", shrink=0.8,
            fraction=0.035 if len(rows) > 1 else 0.06, pad=0.06 if len(rows) > 1 else 0.12, aspect=40, extend="both", each=False)
    fig.suptitle(title)
    return save(fig, out, name)


# ---------------------------------------------------------------- sections ----
def sec_sanity(R, args, out, S):
    plt = _plt()
    man = R.manifest()
    x64 = man.get("reproducibility", {}).get("jax_x64_enabled")
    prec = man.get("config", {}).get("resolved_config", {}).get("precision")
    S["x64_enabled"] = bool(x64)
    S["precision"] = prec
    if not x64:
        warn("run_manifest says JAX_ENABLE_X64 was NOT enabled")
    # a year cut from a multi-year run may have no daily diagnostics file (the run keeps only its last year's):
    # then the CFL, dry-mass, energy and moisture panels are left out and the CMOR / checkpoint panels remain
    ts = np.load(R.dir / "timeseries.npz") if (R.dir / "timeseries.npz").exists() else None
    if ts is None:
        warn("no timeseries.npz: CFL, dry-mass, daily energy and moisture panels left out")
    days = None if ts is None else ts["days"]
    log = (R.dir / "run.log").read_text(errors="ignore") if (R.dir / "run.log").exists() else ""
    m = re.search(r"dx_min=([\d.]+) km.*?CFL\(dt=([\d.]+)s\)", log)
    dx, dt = (float(m.group(1)) * 1e3, float(m.group(2))) if m else (None, None)
    cfl = ts["max_wind"] * dt / dx if m and ts is not None else None
    if cfl is not None:
        S["cfl_adv_max"] = float(cfl.max())
        S["cfl_adv_first30_max"] = float(cfl[:30].max())
        S["cfl_adv_last90_max"] = float(cfl[-90:].max())
        S["cfl_stable"] = bool(cfl.max() < 1.0)
    elif ts is not None:
        warn("dx_min / dt not found in run.log; CFL series not computed")
    tas, _ = R.day("day", "tas")
    tas_g = np.array([wmean(t, R.lat) for t in tas])
    ps, _ = R.day("CFday", "ps")
    ps_g = np.array([wmean(p, R.lat) for p in ps]) / 100.0
    ke_d, ke = kinetic_energy_series(R)
    if ke is not None and ref_tag(args) != "1979":
        # checkpoint 'day' counts from 1 Jan 1979 (noleap, as the CMOR time axis): day of the reference year
        ke_d = ke_d - 365.0 * (ref_span(args)[0] - 1979)
    era_tas = ref_clim_monthly_global("tas", R, args.era5, 1979, **era5_years_kw(args))
    S["tas_global_ann"] = float(tas_g.mean())
    S["ps_global_drift_hPa"] = float(ps_g[-30:].mean() - ps_g[:30].mean())
    if ts is not None:
        S["dry_mass_ps_drift_hPa"] = float((ts["dry_mass_ps"][-1] - ts["dry_mass_ps"][0]) / 100.0) \
            if ts["dry_mass_ps"].max() > 2000 else float(ts["dry_mass_ps"][-1] - ts["dry_mass_ps"][0])
    if ke is not None:
        S["ke_MJ_m2_first_month"] = float(ke[ke_d <= 31].mean())
        S["ke_MJ_m2_last_6_months_trend_per_month"] = float(np.polyfit(ke_d[ke_d > 182] / 30.4, ke[ke_d > 182], 1)[0])
    fig, axs = plt.subplots(3, 2, figsize=(13, 10))
    ax = axs[0, 0]
    ax.plot(np.arange(1, tas_g.size + 1), tas_g, label="legoESM daily")
    if era_tas is not None:
        ax.plot(np.array([15, 45, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349]), era_tas, "ko-", label=f"ERA5 {ref_tag(args)} monthly")
        S["tas_global_bias_ann"] = float(tas_g.mean() - np.mean(era_tas))
    ax.set_title("Global-mean near-surface air temperature [K]")
    ax.legend()
    axs[0, 1].plot(np.arange(1, ps_g.size + 1), ps_g, label="surface pressure (CMOR daily)")
    axs[0, 1].set_title(f"Global-mean surface pressure [hPa]; drift last-first month {S['ps_global_drift_hPa']:+.3f}")
    if ke is not None:
        axs[1, 0].plot(ke_d, ke, "o-")
        axs[1, 0].set_title("Total kinetic energy [MJ m-2] (5-day checkpoints)")
    if cfl is not None:
        axs[1, 1].plot(days, cfl)
        axs[1, 1].axhline(1.0, color="r", ls="--")
        axs[1, 1].set_title(f"Advective CFL = max|V| dt / dx_min (dt {dt:.0f} s, dx {dx / 1e3:.0f} km); max {cfl.max():.2f}")
    if ts is not None:
        axs[2, 0].plot(days, ts["energy_toa_net"], label="TOA net")
        axs[2, 0].plot(days, ts["energy_dE_dt"], label="atmospheric energy tendency")
        axs[2, 0].set_title("Daily energy terms [W m-2]")
        axs[2, 0].legend()
        axs[2, 1].plot(days, ts["moisture_residual"])
        axs[2, 1].set_title("Daily moisture residual (model units)")
    else:
        for a in (axs[1, 1], axs[2, 0], axs[2, 1]):
            a.text(0.5, 0.5, "no daily diagnostics file for this year\n(CFL, energy and moisture series not available)",
                   ha="center", va="center", transform=a.transAxes)
    for a in axs.flat:
        a.set_xlabel(f"day of {ref_tag(args)}")
    fig.suptitle(f"{R.name}: spin-up, stationarity and stability")
    fig.subplots_adjust(hspace=0.45)
    S.setdefault("figures", []).append(save(fig, out, "sanity_timeseries.png"))


def ref_clim_monthly_global(var, R, src, year, **years):
    """12 global monthly means of the reference; ``years`` (first_year / last_year) replaces last_year=year."""
    vals = []
    for mo in range(1, 13):
        f = ref_clim(var, R, f"{src}", [mo], **(years or {"last_year": year}))
        if f is None:
            return None
        vals.append(wmean(f, R.lat))
    return np.array(vals)


def kinetic_energy_series(R):
    """Column-integrated global-mean KE [MJ m-2] from the 5-day checkpoints."""
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
    from legoesm.grids.vertical import make_cam6_l32_levels
    from legoesm.grids.voronoi import create_voronoi_mesh
    cks = sorted(glob.glob(str(R.dir / "checkpoint_day_*.npz")))
    if not cks:
        warn("no checkpoints: kinetic energy series skipped")
        return None, None
    z0 = np.load(cks[0])
    nc = z0["T"].shape[0]
    level = int(round(np.log((nc - 2) / 10) / np.log(4)))
    mesh = create_voronoi_mesh(level)
    assert np.asarray(mesh.areaCell).size == nc, (level, nc)
    area = np.asarray(mesh.areaCell)
    vg = make_cam6_l32_levels()
    A, B = np.asarray(vg.A_half), np.asarray(vg.B_half)
    p0 = float(vg.p_ref)
    days, ke = [], []
    for f in cks:
        z = np.load(f)
        ps = z["p_s"]
        ph = A[None, :] * (p0 if A.max() < 2.0 else 1.0) + B[None, :] * ps[:, None]
        dp = np.abs(np.diff(ph, axis=1))
        k = np.asarray(kinetic_energy_cell_3d(z["u"], mesh))
        if k.shape != dp.shape:
            k = k.T
        days.append(float(z["day"]))
        ke.append(float(np.sum(k * dp / constants.g, axis=1) @ area / area.sum()) / 1e6)
    return np.array(days), np.array(ke)


def sec_energy(R, args, out, S):
    rsdt, rsut, rlut = (R.mon(v).mean(0) for v in ("rsdt", "rsut", "rlut"))
    net = rsdt - rsut - rlut
    S["toa_net_model"] = wmean(net, R.lat)
    c = [ref_clim(v, R, args.ceres, SEASONS["ANN"]) for v in ("rsdt", "rsut", "rlut")]
    if all(x is not None for x in c):
        S["toa_net_ceres"] = wmean(c[0] - c[1] - c[2], R.lat)
        S["toa_net_minus_ceres"] = S["toa_net_model"] - S["toa_net_ceres"]
        S["toa_within_1Wm2_of_ceres"] = bool(abs(S["toa_net_minus_ceres"]) <= 1.0)
    pr = R.mon("pr").mean(0) * 86400.0
    ev = R.mon("evspsbl").mean(0) * 86400.0
    S["P_mm_day"] = wmean(pr, R.lat)
    S["E_mm_day"] = wmean(ev, R.lat)
    S["P_minus_E_mm_day"] = S["P_mm_day"] - S["E_mm_day"]
    S["P_minus_E_relative"] = S["P_minus_E_mm_day"] / S["P_mm_day"]
    # atmospheric closure: TOA net minus net flux into the surface
    # (rsds - rsus + rlds - rlus - hfss - hfls - L_f prsn, down positive), as ebudget.py
    sfc = sum(sg * R.mon(v).mean(0) for v, sg in (("rsds", 1), ("rsus", -1), ("rlds", 1), ("rlus", -1),
                                                   ("hfss", -1), ("hfls", -1)))
    sfc = sfc - constants.L_f * R.mon("prsn").mean(0)
    S["surface_net_into_surface"] = wmean(sfc, R.lat)
    S["atmosphere_energy_residual_Wm2"] = S["toa_net_model"] - S["surface_net_into_surface"]
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))
    axs[0].plot(R.lat, net.mean(1), label=f"legoESM ({S['toa_net_model']:+.1f})")
    if "toa_net_ceres" in S:
        axs[0].plot(R.lat, (c[0] - c[1] - c[2]).mean(1), "k", label=f"CERES-EBAF ({S['toa_net_ceres']:+.1f})")
    if getattr(args, "strict_ref", False):
        fe = [era5_flux(R, args, k) for k in ("rsdt", "rsut", "rlut")]
        if all(x is not None for x in fe):
            ne = (fe[0] - fe[1] - fe[2]).mean(0)
            S["toa_net_era5"] = wmean(ne, R.lat)
            axs[0].plot(R.lat, ne.mean(1), "C2", label=f"ERA5 {ref_tag(args)} (reanalysis model field) ({S['toa_net_era5']:+.1f})")
    axs[0].axhline(0, color="gray", lw=0.5)
    axs[0].set_title("Zonal-mean TOA net radiation [W m-2]")
    axs[0].legend()
    record("lines", "energy_water_closure", "toa_net", "W m-2", R.lat, {"ANN": net.mean(1)},
           None if "toa_net_ceres" not in S else {"ANN": (c[0] - c[1] - c[2]).mean(1)},
           f"CERES-EBAF {ref_period(args.ceres, 'rsut')} climatology")
    record("lines", "energy_water_closure", "p_minus_e", "mm/day", R.lat, {"ANN": pr.mean(1) - ev.mean(1)}, note="model only")
    axs[1].plot(R.lat, pr.mean(1) - ev.mean(1), label=f"P-E (global {S['P_minus_E_mm_day']:+.4f} mm/day)")
    axs[1].axhline(0, color="gray", lw=0.5)
    axs[1].set_title("Zonal-mean P - E [mm/day]")
    axs[1].legend()
    for a in axs:
        a.set_xlabel("latitude")
    S.setdefault("figures", []).append(save(fig, out, "energy_water_closure.png"))


def sec_seasonal(R, args, out, S):
    # GPCP v3.3 starts in 1983: no year-matched 1979 field exists, so its full record is used.
    gpcp = {s: ref_clim("pr", R, args.gpcp, SEASONS[s], scale=86400.0) for s in SEASONS}
    pr = R.mon("pr") * 86400.0
    rows = [(s, season(pr, s), gpcp[s]) for s in SEASONS]
    S.setdefault("figures", []).append(map_rows(R, rows, f"{R.name}: precipitation vs GPCP 1983-2024 [mm/day]", "mm/day", "seasonal_pr", out, "seasonal_pr.png"))
    trop_land = R.land & (np.abs(R.lat)[:, None] <= 20)
    # zonal-mean lines (model, reference, model minus reference), drawn together in zonal_lines.png below
    zl = []
    for s, m, o in rows:
        if o is not None:
            S[f"pr_{s}_tropical_land_bias"] = wmean(m - o, R.lat, trop_land)
        zl.append((f"pr_{s}", f"{s} precipitation", "mm/day", m, o, "GPCP v3.3 1983-2024"))
    box = (R.lat[:, None] >= DITCZ_BOX[0]) & (R.lat[:, None] <= DITCZ_BOX[1]) & \
          (R.lon[None, :] >= DITCZ_BOX[2]) & (R.lon[None, :] <= DITCZ_BOX[3])
    S["double_itcz_box_pr_model"] = wmean(season(pr, "ANN"), R.lat, box)
    if gpcp["ANN"] is not None:
        S["double_itcz_box_pr_gpcp"] = wmean(gpcp["ANN"], R.lat, box)
        S["double_itcz_index"] = S["double_itcz_box_pr_model"] - S["double_itcz_box_pr_gpcp"]
    # cloud radiative effects (positive = warming): SW = rsutcs - rsut, LW = rlutcs - rlut
    for kind, (cs, al) in (("SW", ("rsutcs", "rsut")), ("LW", ("rlutcs", "rlut"))):
        m = R.mon(cs) - R.mon(al)
        rows = []
        for s in SEASONS:
            a = ref_clim(cs, R, args.ceres, SEASONS[s])
            b = ref_clim(al, R, args.ceres, SEASONS[s])
            o = None if a is None or b is None else a - b
            rows.append((s, season(m, s), o))
            if o is not None:
                S[f"{kind}_CRE_{s}_global_bias"] = wmean(season(m, s) - o, R.lat)
        S["figures"].append(map_rows(R, rows, f"{R.name}: {kind} cloud radiative effect vs CERES-EBAF (2000-) [W m-2]", "W m-2", f"seasonal_{kind.lower()}cre", out, f"seasonal_{kind.lower()}cre.png"))
        sc = (R.lat[:, None] >= -30) & (R.lat[:, None] <= -10) & (R.lon[None, :] >= 260) & (R.lon[None, :] <= 290)
        if kind == "SW" and rows[-1][2] is not None:
            S["SW_CRE_ANN_bias_Sc_Peru"] = wmean(rows[-1][1] - rows[-1][2], R.lat, sc & ~R.land)
    tas = R.mon("tas")
    rows = []
    for s in SEASONS:
        o = ref_clim("tas", R, args.era5, SEASONS[s], **era5_years_kw(args))
        mm = np.where(R.land, season(tas, s), np.nan)
        rows.append((s, mm, None if o is None else np.where(R.land, o, np.nan)))
        if o is not None:
            S[f"tas_land_{s}_bias"] = wmean(season(tas, s) - o, R.lat, R.land)
            mid = R.land & (np.abs(R.lat)[:, None] >= 30) & (np.abs(R.lat)[:, None] <= 60)
            S[f"tas_land_midlat_{s}_bias"] = wmean(season(tas, s) - o, R.lat, mid)
    S["figures"].append(map_rows(R, rows, f"{R.name}: land 2 m temperature vs ERA5 {ref_tag(args)} [K]", "K", "seasonal_tas_land", out, "seasonal_tas_land.png"))
    psl = R.mon("psl") / 100.0
    root, fn = era5_staged(args, "psl")
    e = era5_1979(R, fn, "msl", 0.01, root=root)
    rows = [(s, season(psl, s), None if e is None else season(e, s)) for s in SEASONS]
    # reduction to sea level differs between models over high terrain: also report it masked
    low = np.asarray(R.xr.open_dataset(R._file("fx", "orog")).orog, float) <= 1500.0
    for s, m, o in rows:
        if o is not None:
            S[f"psl_{s}_rmse_hPa"] = float(np.sqrt(wmean((m - o) ** 2, R.lat)))
            S[f"psl_{s}_rmse_hPa_below1500m"] = float(np.sqrt(wmean((m - o) ** 2, R.lat, low)))
    S["figures"].append(map_rows(R, rows, f"{R.name}: sea-level pressure vs ERA5 {ref_tag(args)} [hPa]", "hPa", "seasonal_psl", out, "seasonal_psl.png", contour=np.arange(960, 1050, 8)))
    zg = R.mon("zg", plev=50000.0)
    root, fn = era5_staged(args, "z")
    e = era5_1979(R, fn, "z", 1.0 / constants.g, plev=50000.0, root=root)
    rows = [(s, season(zg, s), None if e is None else season(e, s)) for s in SEASONS]
    for s, m, o in rows:
        if o is not None:
            S[f"zg500_{s}_bias_m"] = wmean(m - o, R.lat)
            S[f"zg500_{s}_rmse_m"] = float(np.sqrt(wmean((m - o) ** 2, R.lat)))
    S["figures"].append(map_rows(R, rows, f"{R.name}: 500 hPa geopotential height vs ERA5 {ref_tag(args)} [m]", "m", "seasonal_zg500", out, "seasonal_zg500.png", contour=np.arange(4800, 6000, 80)))
    zonal_lines(R, args, out, S, zl)


def zonal_lines(R, args, out, S, zl):
    """zonal_lines.png: annual zonal means against latitude (model, reference, model minus reference)."""
    ann = SEASONS["ANN"]
    ceres = f"CERES-EBAF {ref_period(args.ceres, 'rsut')} climatology"

    def cre(cs, al):
        a, b = ref_clim(cs, R, args.ceres, ann), ref_clim(al, R, args.ceres, ann)
        return None if a is None or b is None else a - b

    e_psl = era5_1979(R, era5_staged(args, "psl")[1], "msl", 0.01, root=era5_staged(args, "psl")[0])
    # ERA5 eastward turbulent surface stress: monthly mean of the daily accumulation [N m-2 s] / 86400 s,
    # positive eastward on the surface = CMOR tauu (surface_downward_eastward_stress, positive down)
    e_tau = era5_1979(R, era5_staged(args, "ewss")[1], "ewss", 1.0 / 86400.0, root=era5_staged(args, "ewss")[0])
    E5, yk = f"ERA5 {ref_tag(args)}", era5_years_kw(args)
    items = [("tas", "2 m air temperature", "K", R.mon("tas").mean(0),
              ref_clim("tas", R, args.era5, ann, **yk), E5),
             ("psl", "Sea-level pressure", "hPa", R.mon("psl").mean(0) / 100.0,
              None if e_psl is None else e_psl.mean(0), E5),
             ("rlut", "Outgoing longwave radiation", "W m-2", R.mon("rlut").mean(0), ref_clim("rlut", R, args.ceres, ann), ceres),
             ("swcre", "SW cloud radiative effect", "W m-2", (R.mon("rsutcs") - R.mon("rsut")).mean(0), cre("rsutcs", "rsut"), ceres),
             ("lwcre", "LW cloud radiative effect", "W m-2", (R.mon("rlutcs") - R.mon("rlut")).mean(0), cre("rlutcs", "rlut"), ceres),
             ("prw", "Precipitable water", "kg m-2", R.mon("prw").mean(0), ref_clim("prw", R, args.era5, ann, **yk), E5),
             ("clt", "Total cloud cover", "%", R.mon("clt").mean(0), ref_clim("clt", R, args.era5, ann, **yk), E5),
             ("tauu", "Eastward surface wind stress", "N m-2", R.mon("tauu").mean(0) if R.has("Amon", "tauu") else None,
              None if e_tau is None else e_tau.mean(0), f"{E5} ewss / 86400 s")]
    items += zl
    if getattr(args, "strict_ref", False):
        items = strict_flux_items(R, args, items)
    notes = {"tauu": "positive = eastward stress on the surface\n(model tauu, ERA5 ewss: same sign); all surfaces",
             "swcre": "clear-sky minus all-sky, positive = warming", "lwcre": "clear-sky minus all-sky, positive = warming",
             "clt": "cloud definitions differ between\nmodel and reanalysis"}
    plt = _plt()
    ncol = 4
    nrow = -(-len(items) // ncol)
    fig = plt.figure(figsize=(5 * ncol, 5.4 * nrow))
    gsp = fig.add_gridspec(2 * nrow, ncol, height_ratios=[2.2, 1.0] * nrow, hspace=0.55, wspace=0.3)
    prm, pro = {}, {}
    for i, (key, name, units, m, o, olab, *second) in enumerate(items):
        r, c = 2 * (i // ncol), i % ncol
        ax, axb = fig.add_subplot(gsp[r, c]), fig.add_subplot(gsp[r + 1, c])
        if m is None:                      # the run's CMOR output lacks this variable (older runs: tauu)
            ax.set_title(f"{name} [{units}]", fontsize=9)
            for a in (ax, axb):
                a.text(0.5, 0.5, "not in this run's output", ha="center", va="center", transform=a.transAxes)
                a.set_axis_off()
            continue
        zm = m.mean(1)
        ax.plot(R.lat, zm, "C0", label=f"legoESM, global {wmean(m, R.lat):.4g}")
        if o is not None:
            zo = o.mean(1)
            ax.plot(R.lat, zo, "k", label=f"{olab}, global {wmean(o, R.lat):.4g}")
            if second and second[0] is not None:      # --strict-ref: the observation product as a second line
                ax.plot(R.lat, second[0].mean(1), color="0.55", ls="--", lw=1, label=f"{second[1]}, global {wmean(second[0], R.lat):.4g}")
            axb.plot(R.lat, zm - zo, "C3")
            axb.set_title(f"legoESM - reference; global {wmean(m - o, R.lat):+.3g}", fontsize=8)
        else:
            axb.text(0.5, 0.5, "reference not available", ha="center", va="center", transform=axb.transAxes)
            zo = None
        axb.axhline(0, color="0.5", lw=0.6)
        ax.set_title(f"{name} [{units}]" + (f"\n{notes[key]}" if key in notes else ""), fontsize=9)
        ax.legend(fontsize=7)
        axb.set_xlabel("latitude")
        for a in (ax, axb):
            a.set_xlim(-90, 90)
            a.set_xticks(np.arange(-90, 91, 30))
        if key.startswith("pr_"):          # the three precipitation seasons are saved as one entry below
            prm[key[3:]], pro[key[3:]] = zm, zo
            continue
        record("lines", "zonal_lines", key, units, R.lat, {"ANN": zm}, None if zo is None else {"ANN": zo}, olab, note=notes.get(key))
    if prm:
        record("lines", "zonal_lines", "pr", "mm/day", R.lat, prm,
               None if any(v is None for v in pro.values()) else pro,
               f"ERA5 {ref_tag(args)}" if getattr(args, "strict_ref", False) else "GPCP v3.3 1983-2024")
    fig.suptitle(f"{R.name}: zonal means against latitude, {ref_tag(args)} (annual unless named; global means cos-latitude weighted)"
                 + ("\nERA5 radiation, precipitation, evaporation and surface heat fluxes are model-produced fields of the reanalysis, "
                    "not observations; CERES / GPCP dashed grey" if getattr(args, "strict_ref", False) else ""))
    S.setdefault("figures", []).append(save(fig, out, "zonal_lines.png"))


def strict_flux_items(R, args, items):
    """--strict-ref: radiation, precipitation and surface-flux zonal lines against ERA5 of the same months (main
    reference), the CERES / GPCP climatology kept as a second line; plus reflected shortwave, net TOA, evaporation
    and the surface heat fluxes against ERA5.  A missing ERA5 field leaves the item as it was."""
    E5 = f"ERA5 {ref_tag(args)}"
    F = {k: era5_flux(R, args, k) for k in ("rlut", "rlutcs", "rsdt", "rsut", "rsutcs", "pr", "evspsbl", "hfls", "hfss")}
    eref = {"rlut": None if F["rlut"] is None else F["rlut"].mean(0),
            "swcre": None if F["rsut"] is None or F["rsutcs"] is None else (F["rsutcs"] - F["rsut"]).mean(0),
            "lwcre": None if F["rlut"] is None or F["rlutcs"] is None else (F["rlutcs"] - F["rlut"]).mean(0)}
    out = []
    for it in items:
        key = it[0]
        if key in eref and eref[key] is not None:
            it = (*it[:4], eref[key], E5, it[4], it[5])
        elif key.startswith("pr_") and F["pr"] is not None:
            it = (*it[:4], season(F["pr"], key[3:]) * 86400.0, E5, it[4], it[5])
        out.append(it)
    def add(key, name, units, m, e, sc=1.0):
        if e is not None:
            out.append((key, name, units, m * sc, e.mean(0) * sc, E5))
    add("rlutcs", "Clear-sky outgoing longwave", "W m-2", R.mon("rlutcs").mean(0), F["rlutcs"])
    if out[-1][0] == "rlutcs":
        c = ref_clim("rlutcs", R, args.ceres, SEASONS["ANN"])
        out[-1] = (*out[-1], c, f"CERES-EBAF {ref_period(args.ceres, 'rsut')} climatology")
    add("rsut", "Reflected shortwave at the top", "W m-2", R.mon("rsut").mean(0), F["rsut"])
    if F["rsdt"] is not None and F["rsut"] is not None and F["rlut"] is not None:
        add("toa_net", "Net downward radiation at the top", "W m-2", (R.mon("rsdt") - R.mon("rsut") - R.mon("rlut")).mean(0),
            F["rsdt"] - F["rsut"] - F["rlut"])
    add("evspsbl", "Evaporation", "mm/day", R.mon("evspsbl").mean(0), F["evspsbl"], 86400.0)
    add("hfls", "Latent heat flux, upward", "W m-2", R.mon("hfls").mean(0), F["hfls"])
    add("hfss", "Sensible heat flux, upward", "W m-2", R.mon("hfss").mean(0), F["hfss"])
    return out


def sec_sections(R, args, out, S):
    from matplotlib.ticker import MaxNLocator
    plt = _plt()
    p = R.plevs("ta")
    keep = p >= 1000.0
    G = ground_mask(R, p[keep], args.era5_1979)                # (plev, lat) True = below ground, both sides
    gx = {"below_ground_mask": G.astype(int).tolist()}         # 1 = masked on purpose (null elsewhere = missing data)
    items = [("ua", "ua_mon_1979.nc", "u", 1.0, "m/s"),
             ("ta", "ta_mon_1979.nc", "t", 1.0, "K"),
             ("hus", "hus_mon_1979.nc", "q", 1000.0, "g/kg"),
             ("hur", "hur_mon_1979.nc", "r", 1.0, "%")]
    for var, fn, ev, sc, units in items:
        m = R.mon(var)[:, keep] * sc                      # (12, plev, lat, lon)
        if var == "hur" and np.nanmax(m) <= 1.5:
            m = m * 100.0
        zm = masked(np.nanmean(m, axis=-1), G)
        root, fn = era5_staged(args, fn.split("_mon_")[0])
        zo = masked(era5_zonal_on_plev(R, root, fn, ev, sc, p[keep]), G)
        seas = ("DJF", "JJA") if var == "ua" else ("ANN", "DJF", "JJA")
        fig, axs = plt.subplots(len(seas), 3, figsize=(16, 4 * len(seas)))
        record("sections", f"section_{var}", var, units, R.lat, {s: season(zm, s) for s in seas},
               None if zo is None else {s: season(zo, s) for s in seas}, f"ERA5 {ref_tag(args)}", p=p[keep],
               note=BELOW_GROUND_NOTE + ("; " + ERA5_H2O_NOTE if var in ("hus", "hur") else ""), extra=gx)
        # one colour scale for every data panel (legoESM and ERA5, all seasons) and one for the differences
        key = f"section_{var}"
        fsc, lev, dlev = FS.get(key), FS.data_levels(key), FS.bias_levels(key)
        FS.record(key, [season(x, s) for x in (zm, zo) if x is not None for s in seas],
                  [] if zo is None else [season(zm, s) - season(zo, s) for s in seas])
        pcd = pcb = None
        for i, s in enumerate(seas):
            mm = season(zm, s)
            oo = None if zo is None else season(zo, s)
            for j, (f, t) in enumerate(((mm, "legoESM"), (oo, f"ERA5 {ref_tag(args)}"))):
                ax = axs[i, j]
                if f is None:
                    ax.set_axis_off()
                    continue
                pcd = ax.contourf(R.lat, p[keep] / 100.0, f, levels=lev, cmap=fsc.cmap, extend="both")
                ax.set_yscale("log")
                ax.invert_yaxis()
                ax.set_title(f"{s} {var} {t}")
            ax = axs[i, 2]
            if oo is not None:
                d = mm - oo
                pcb = ax.contourf(R.lat, p[keep] / 100.0, d, levels=dlev, cmap=fsc.bcmap, extend="both")
                ax.set_yscale("log")
                ax.invert_yaxis()
                ax.set_title(f"{s} {var} legoESM - ERA5 [{units}]")
                S[f"{var}_{s}_zonal_rmse"] = masked_rmse(d, G)
            else:
                ax.set_axis_off()
        FS.bars(fig, [(pcd, axs[:, :2], units), (pcb, axs[:, 2], units)], shrink=0.8, each=False)
        if var == "ua":
            u = season(zm, "ANN")
            S["jet_max_ua_NH"] = float(np.nanmax(u[:, R.lat > 0]))
            S["jet_max_ua_SH"] = float(np.nanmax(u[:, R.lat < 0]))
            if zo is not None:
                uo = season(zo, "ANN")
                S["jet_max_ua_NH_era5"] = float(np.nanmax(uo[:, R.lat > 0]))
                S["jet_max_ua_SH_era5"] = float(np.nanmax(uo[:, R.lat < 0]))
        if var == "ta":
            k100 = int(np.argmin(np.abs(p[keep] - 10000.0)))
            trop = np.abs(R.lat) <= 20
            S["ta_100hPa_tropics_model"] = float(np.average(season(zm, "ANN")[k100, trop], weights=np.cos(np.deg2rad(R.lat[trop]))))
            if zo is not None:
                S["ta_100hPa_tropics_era5"] = float(np.average(season(zo, "ANN")[k100, trop], weights=np.cos(np.deg2rad(R.lat[trop]))))
        fig.suptitle(f"{R.name}: zonal-mean {var}\n{BELOW_GROUND_NOTE}" + (f"\n{ERA5_H2O_NOTE}" if var in ("hus", "hur") else ""), fontsize=11)
        for a in axs[:, :2].flat:
            a.set_ylabel("hPa")
        S.setdefault("figures", []).append(save(fig, out, f"section_{var}.png"))
    # mean meridional mass streamfunction psi = 2 pi a cos(phi) / g * int_0^p [v] dp
    # [v] below ground is masked; the trapezoid reads it as 0 (psi held constant below the ground) and psi is masked there
    v = masked(np.nanmean(R.mon("va")[:, keep], axis=-1), G)            # (12, plev, lat)
    vo = masked(era5_zonal_on_plev(R, *era5_staged(args, "va"), "v", 1.0, p[keep]), G)
    sf = lambda vv, s: masked(streamfunction(season(vv, s), R.lat, p[keep]), G)
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    record("sections", "section_psi", "psi", "1e10 kg/s", R.lat,
           {s: sf(v, s) / 1e10 for s in ("DJF", "JJA")},
           None if vo is None else {s: sf(vo, s) / 1e10 for s in ("DJF", "JJA")},
           f"ERA5 {ref_tag(args)}", p=p[keep], note="integrates [v] from the top; below-ground [v] read as 0; " + BELOW_GROUND_NOTE, extra=gx)
    fsc = FS.get("section_psi")
    FS.record("section_psi", [sf(x, s) / 1e10 for x in (v, vo) if x is not None for s in ("DJF", "JJA")],
              [] if vo is None else [(sf(v, s) - sf(vo, s)) / 1e10 for s in ("DJF", "JJA")])
    pcd = pcb = None
    for i, s in enumerate(("DJF", "JJA")):
        for j, (vv, t) in enumerate(((v, "legoESM"), (vo, f"ERA5 {ref_tag(args)}"))):
            ax = axs[i, j]
            if vv is None:
                ax.set_axis_off()
                continue
            psi = sf(vv, s) / 1e10
            pcd = ax.contourf(R.lat, p[keep] / 100.0, psi, levels=FS.data_levels("section_psi", 24), cmap=fsc.cmap, extend="both")
            ax.invert_yaxis()
            ax.set_title(f"{s} psi {t}: max {np.nanmax(psi):+.1f}, min {np.nanmin(psi):+.1f}")
            S[f"psi_{s}_{'model' if j == 0 else 'era5'}_max"] = float(np.nanmax(psi))
            S[f"psi_{s}_{'model' if j == 0 else 'era5'}_min"] = float(np.nanmin(psi))
        ax = axs[i, 2]
        if vo is not None:
            d = (sf(v, s) - sf(vo, s)) / 1e10
            pcb = ax.contourf(R.lat, p[keep] / 100.0, d, levels=FS.bias_levels("section_psi", 16), cmap=fsc.bcmap, extend="both")
            ax.invert_yaxis()
            ax.set_title(f"{s} psi legoESM - ERA5")
        else:
            ax.set_axis_off()
    FS.bars(fig, [(pcd, axs[:, :2], "1e10 kg/s"), (pcb, axs[:, 2], "1e10 kg/s")], shrink=0.8, each=False)
    fig.suptitle(f"{R.name}: mean meridional mass streamfunction (Hadley and Ferrel cells)\n{BELOW_GROUND_NOTE}", fontsize=11)
    S["figures"].append(save(fig, out, "section_psi.png"))


def streamfunction(v, lat, p, logp_spline=False):
    """psi(p, lat) = 2 pi a cos(lat) / g * integral from model top to p of [v] dp (p ascending).

    Default: trapezoid in p with NaN read as 0.  logp_spline=True: integral of the cubic spline of v p in
    ln p (exact for v ~ 1/p, accurate on coarse level sets such as the CMOR 5-10-20-30-50-70-100 hPa);
    a column with any non-finite v is NaN throughout."""
    order = np.argsort(p)
    if logp_spline:
        from scipy.interpolate import CubicSpline
        ps, vs = p[order], np.asarray(v, float)[order]
        cum = np.full(vs.shape, np.nan)
        ok = np.isfinite(vs).all(0)
        x = np.log(ps)
        anti = CubicSpline(x, vs[:, ok] * ps[:, None], axis=0).antiderivative()
        cum[:, ok] = anti(x) - anti(x[0])
    else:
        ps, vs = p[order], np.nan_to_num(v[order])
        cum = np.concatenate([np.zeros((1, vs.shape[1])),
                              np.cumsum(0.5 * (vs[1:] + vs[:-1]) * np.diff(ps)[:, None], axis=0)])
    psi = 2 * np.pi * constants.R_earth * np.cos(np.deg2rad(lat))[None, :] / constants.g * cum
    out = np.empty_like(psi)
    out[order] = psi
    return out


def era5_zonal_on_plev(R, root, fname, var, scale, plevs_pa):
    """(12, plev, lat) ERA5 1979 zonal mean on the model latitudes and the given levels, or None."""
    import xarray as xr
    root, fname = remap_era5(root, fname)
    pth = pathlib.Path(root) / fname
    if not pth.exists():
        warn(f"ERA5 1979 file missing: {pth}")
        return None
    d = xr.open_dataset(pth)
    lev = [c for c in dvar(d, var).dims if c not in ("time", "lat", "lon")][0]
    pe = np.asarray(d[lev], float) * (100.0 if float(d[lev].max()) < 2000 else 1.0)
    zm = np.asarray(dvar(d, var).mean("lon"), float) * scale          # (12, lev, lat)
    elat = np.asarray(d.lat, float)
    if elat[0] > elat[-1]:
        elat, zm = elat[::-1], zm[..., ::-1]
    out = np.full((zm.shape[0], plevs_pa.size, R.lat.size), np.nan)
    for k, pk in enumerate(plevs_pa):
        j = np.flatnonzero(np.abs(pe - pk) < 1.0)
        if j.size != 1:
            continue
        out[:, k, :] = cme.lat_bin_zonal(zm[:, j[0], :], elat, R.lat)
    return out


TAYLOR_VARS = [("psl", None, "psl_mon_1979.nc", "msl", 1.0),
               ("tas", None, None, None, None),
               ("pr", None, None, None, None),
               ("ua250", 25000.0, "ua_mon_1979.nc", "u", 1.0),
               ("zg500", 50000.0, "z_mon_1979.nc", "z", 1.0 / constants.g),
               ("rlut", None, None, None, None)]


def taylor_obs(R, args, name, plev, fn, ev, sc):
    if name in ("psl", "ua250", "zg500"):
        root, fn = era5_staged(args, fn.split("_mon_")[0])
        e = era5_1979(R, fn, ev, sc, plev=plev, root=root)
        return None if e is None else e.mean(0), f"ERA5 {ref_tag(args)}"
    if name == "tas":
        return ref_clim("tas", R, args.era5, SEASONS["ANN"], **era5_years_kw(args)), f"ERA5 {ref_tag(args)}"
    if name == "pr":
        return ref_clim("pr", R, args.gpcp, SEASONS["ANN"]), "GPCP 1983-2024"
    return ref_clim("rlut", R, args.ceres, SEASONS["ANN"]), "CERES-EBAF"


def sec_taylor(R, args, out, S):
    plt = _plt()
    a, b = ref_span(args)
    window = [(y, m) for y in range(a, b + 1) for m in range(1, 13)]
    models = cme.list_models(args.cmip6_root) if pathlib.Path(args.cmip6_root).is_dir() else {}
    if not models:
        warn(f"no CMIP6 AMIP models under {args.cmip6_root}: Taylor diagram shows legoESM only")
    res = {}
    for name, plev, fn, ev, sc in TAYLOR_VARS:
        o, olab = taylor_obs(R, args, name, plev, fn, ev, sc)
        if o is None:
            warn(f"Taylor: no reference for {name}")
            continue
        base = name.rstrip("0123456789") if name[-3:].isdigit() else name
        m = R.mon(base, plev=plev).mean(0)
        res[name] = {"ref": olab, "legoESM": taylor_stats(m, o, R.lat), "cmip6": {}}
        for mod, (inst, mem) in models.items():
            got = cme.model_files(args.cmip6_root, inst, mod, mem, base)
            if got is None:
                continue
            try:
                f, la, lo = cme.window_mean(got[2], base, window, plev=plev)
                fm = rb.bin_to_model(f, la, lo, R.lat, R.lon, label=f"{mod} {base}")
            except (LookupError, SystemExit, OSError, ValueError) as e:
                print(f"  Taylor {name}: {mod} excluded ({e})")
                continue
            res[name]["cmip6"][mod] = taylor_stats(fm, o, R.lat)
        print(f"Taylor {name}: legoESM {res[name]['legoESM']}, {len(res[name]['cmip6'])} CMIP6 models", flush=True)
    S["taylor"] = res
    fig = plt.figure(figsize=(14, 9))
    cols = plt.cm.tab10(np.arange(len(res)))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    rmax = 1.75
    for crm in (0.25, 0.5, 0.75, 1.0):
        th = np.linspace(0, np.pi, 300)
        x, y = 1.0 + crm * np.cos(th), crm * np.sin(th)
        ok = (x >= 0) & (np.hypot(x, y) <= rmax)
        ax.plot(np.arctan2(y[ok], x[ok]), np.hypot(x[ok], y[ok]), color="0.7", lw=0.6, ls="--")
    for c, (name, r) in zip(cols, res.items()):
        for mod, (cr, sd, _) in r["cmip6"].items():
            ax.plot(np.arccos(np.clip(cr, -1, 1)), sd, "o", color=c, ms=3, alpha=0.35)
        cr, sd, rm = r["legoESM"]
        ax.plot(np.arccos(np.clip(cr, -1, 1)), sd, "*", color=c, ms=16, mec="k", label=f"{name} (r {cr:.2f}, sd {sd:.2f}, cRMSE {rm:.2f})")
    ax.plot(0, 1, "k^", ms=10)
    ax.set_rmax(rmax)
    corr_ticks = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99])
    ax.set_xticks(np.arccos(corr_ticks))
    ax.set_xticklabels([f"{t:g}" for t in corr_ticks])
    ax.set_xlabel("normalised standard deviation")
    ax.text(np.deg2rad(45), rmax * 1.08, "pattern correlation", ha="center")
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=9)
    ax.set_title(f"{R.name}: Taylor diagram, {ref_tag(args)} annual mean (stars legoESM, dots CMIP6 AMIP {ref_tag(args)}; dashed: centred RMSE)", pad=30)
    S.setdefault("figures", []).append(save(fig, out, "taylor.png"))
    for name, r in res.items():
        allm = list(r["cmip6"].values())
        if allm:
            rmse = sorted(x[2] for x in allm)
            S[f"taylor_{name}_crmse_rank"] = f"{1 + sum(x < r['legoESM'][2] for x in rmse)} of {len(rmse) + 1}"


def sec_spectra(R, args, out, S):
    """250 hPa rotational / divergent KE spectra from the 5-day checkpoints."""
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm.core.operators_voronoi import curl_vertex, divergence_cell
    from legoesm.grids import gaussian as gs
    from legoesm.grids.vertical import make_cam6_l32_levels
    from legoesm.grids.voronoi import create_voronoi_mesh
    from scipy.spatial import cKDTree
    cks = sorted(glob.glob(str(R.dir / "checkpoint_day_*.npz")))
    cks = [c for c in cks if int(re.search(r"day_(\d+)", c).group(1)) > args.spinup_days]
    if not cks:
        warn("no checkpoints after spin-up: spectra skipped")
        return
    z0 = np.load(cks[0])
    nc = z0["T"].shape[0]
    level = int(round(np.log((nc - 2) / 10) / np.log(4)))
    mesh = create_voronoi_mesh(level)
    assert np.asarray(mesh.areaCell).size == nc
    vg = make_cam6_l32_levels()
    A = np.asarray(vg.A_half)
    B = np.asarray(vg.B_half)
    p0 = float(vg.p_ref)
    pmid = 0.5 * ((A[1:] + A[:-1]) * (p0 if A.max() < 2.0 else 1.0) + (B[1:] + B[:-1]) * 1.0e5)
    k = int(np.argmin(np.abs(pmid - 25000.0)))
    S["spectra_model_level_hPa"] = float(pmid[k] / 100.0)
    grid = gs.create_gaussian_grid(args.spectral_nmax)
    glat, glon = np.asarray(grid.lat2d).ravel(), np.asarray(grid.lon2d).ravel()

    def xyz(la, lo):
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)

    tgt = xyz(glat, glon)

    def idw(src_lat, src_lon):
        d, i = cKDTree(xyz(np.asarray(src_lat), np.asarray(src_lon))).query(tgt, k=3)
        w = 1.0 / np.maximum(d, 1e-12)
        return i, w / w.sum(1, keepdims=True)

    iv, wv = idw(mesh.latVertex, mesh.lonVertex)
    ic, wc = idw(mesh.latCell, mesh.lonCell)
    er_all, ed_all, chk = [], [], []
    for f in cks:
        u = np.load(f)["u"]
        ue = u[:, k] if u.shape[0] != 32 else u[k]
        zv = np.asarray(curl_vertex(ue, mesh))
        dc = np.asarray(divergence_cell(ue, mesh))
        zg = (zv[iv] * wv).sum(1).reshape(grid.n_lat, grid.n_lon)
        dg = (dc[ic] * wc).sum(1).reshape(grid.n_lat, grid.n_lon)
        n, er, ed, ratio = ke_spectrum(grid, gs.sh_analysis(grid, zg), gs.sh_analysis(grid, dg))
        er_all.append(er)
        ed_all.append(ed)
        chk.append(ratio)
    er, ed = np.mean(er_all, 0), np.mean(ed_all, 0)
    S["spectra_n_snapshots"] = len(cks)
    S["spectra_parseval_scale_ratio_rot_div"] = float(np.mean(chk))
    dx = float(np.sqrt(np.mean(np.asarray(mesh.areaCell))))
    n_mesh = 2 * np.pi * constants.R_earth / (2 * dx)
    S["spectra_mesh_dx_km"] = dx / 1e3
    S["spectra_mesh_nyquist_n"] = float(n_mesh)

    def slope(e, lo, hi):
        s = (n >= lo) & (n <= hi) & (e > 0)
        return float(np.polyfit(np.log(n[s]), np.log(e[s]), 1)[0])

    S["spectra_rot_slope_n10_40"] = slope(er, 10, 40)
    S["spectra_div_slope_n10_40"] = slope(ed, 10, 40)
    hi = n >= 0.6 * n_mesh
    S["spectra_tail_rot_uptick"] = bool(hi.sum() > 3 and slope(er, int(0.6 * n_mesh), int(min(n_mesh, n.max()))) > -1.0)
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(n[1:], er[1:], label=f"rotational (slope n10-40 {S['spectra_rot_slope_n10_40']:.2f})")
    ax.loglog(n[1:], ed[1:], label=f"divergent (slope n10-40 {S['spectra_div_slope_n10_40']:.2f})")
    ref = er[10] if er[10] > 0 else 1.0
    nn = np.arange(10, n.max() + 1, dtype=float)
    ax.loglog(nn, ref * (nn / 10) ** -3, "k--", lw=0.8, label="n^-3")
    ax.loglog(nn, ref * 0.05 * (nn / 10) ** (-5 / 3), "k:", lw=0.8, label="n^-5/3")
    ax.axvline(n_mesh, color="r", lw=0.8, label=f"mesh 2dx (n {n_mesh:.0f})")
    ax.set_xlabel("total wavenumber n")
    ax.set_ylabel("kinetic energy per wavenumber [m2 s-2]")
    ax.set_title(f"{R.name}: KE spectra on model level near {S['spectra_model_level_hPa']:.0f} hPa, mean of {len(cks)} 5-day snapshots")
    ax.legend(fontsize=8)
    S.setdefault("figures", []).append(save(fig, out, "ke_spectra_250.png"))


def sec_hovmoller(R, args, out, S):
    plt = _plt()
    if not R.has("day", "rlut") and ref_tag(args) != "1979":
        # a multi-year mean annual cycle carries monthly fields only: the monthly latitude-month figure alone
        warn("no daily OLR in this run folder: OLR Hovmoller left out, latitude-month figure only")
        hovmoller_zonal(R, args, out, S)
        return
    olr, _ = R.day("day", "rlut")
    trop = np.abs(R.lat) <= 15
    w = np.cos(np.deg2rad(R.lat[trop]))
    hov = np.tensordot(olr[:, trop, :], w / w.sum(), axes=([1], [0]))    # (time, lon)
    anom = remove_harmonics(hov, 3)
    S["mjo_east_west_ratio_model"] = wk_east_west(anom)
    obs = None
    p = pathlib.Path(era5_staged(args, "ttr", "day")[0]) / era5_staged(args, "ttr", "day")[1]
    if p.exists():
        import xarray as xr
        d = xr.open_dataset(p)
        v = dvar(d, "ttr")
        a = np.asarray(v, float)
        if a.ndim == 4:
            a = a[:, 0]
        a, sec = olr_from_ttr(a)
        S["era5_ttr_accumulation_s"] = sec
        elat = np.asarray(d.lat, float)
        sel = np.abs(elat) <= 15
        we = np.cos(np.deg2rad(elat[sel]))
        ho = np.tensordot(a[:, sel, :], we / we.sum(), axes=([1], [0]))
        S["era5_olr_tropics_mean"] = float(ho.mean())
        lon_e = np.asarray(d.lon, float) % 360.0
        ho = np.stack([np.interp(R.lon, lon_e, h, period=360.0) for h in ho])
        obs = remove_harmonics(ho, 3)
        S["mjo_east_west_ratio_era5"] = wk_east_west(obs)
    else:
        warn(f"ERA5 daily OLR missing ({p}): Hovmoller shows legoESM only")
    fig, axs = plt.subplots(1, 2, figsize=(13, 9), sharey=True)
    for ax, (h, t) in zip(axs, ((anom, "legoESM"), (obs, f"ERA5 {ref_tag(args)}"))):
        if h is None:
            ax.set_axis_off()
            continue
        pc = ax.contourf(R.lon, np.arange(1, h.shape[0] + 1), h, levels=np.linspace(-60, 60, 25), cmap="RdBu_r", extend="both")
        ax.set_title(f"{t}: OLR anomaly 15S-15N [W m-2]")
        ax.set_xlabel("longitude")
    axs[0].set_ylabel(f"day of {ref_tag(args)}")
    fig.colorbar(pc, ax=axs, shrink=0.6)
    fig.suptitle(f"{R.name}: tropical OLR Hovmoller (annual cycle removed); MJO east/west power ratio "
                 f"legoESM {S['mjo_east_west_ratio_model']:.2f}" + (f", ERA5 {S['mjo_east_west_ratio_era5']:.2f}" if obs is not None else ""))
    S.setdefault("figures", []).append(save(fig, out, "hovmoller_olr.png"))
    hovmoller_zonal(R, args, out, S)


def ocean_zonal_mean(f, ocean):
    """Zonal mean over ocean cells of (..., lat, lon); NaN at latitudes with no ocean cell."""
    n = ocean.sum(-1)
    s = np.where(ocean, f, 0.0).sum(-1)
    return np.where(n > 0, s / np.where(n > 0, n, 1), np.nan)


def hovmoller_zonal(R, args, out, S):
    """hovmoller_zonal.png: latitude x month annual cycle of rain (GPCP), 200 hPa u (ERA5 1979), sea ice (prescribed)."""
    plt = _plt()
    mo = np.arange(1, 13)
    pr = R.mon("pr").mean(-1) * 86400.0                                   # (12, lat)
    g = [ref_clim("pr", R, args.gpcp, [m], scale=86400.0) for m in mo]
    gp = None if any(x is None for x in g) else np.stack(g).mean(-1)
    u = R.mon("ua", plev=20000.0).mean(-1)
    e = era5_1979(R, era5_staged(args, "ua")[1], "u", 1.0, plev=20000.0, root=era5_staged(args, "ua")[0])
    ue = None if e is None else e.mean(-1)
    ice = ocean_zonal_mean(R.mon("siconc", table="SImon"), ~R.land)       # (12, lat), %
    fig, axs = plt.subplots(3, 3, figsize=(17, 13))
    for r, (m, o, name, units, olab, key) in enumerate((
            (pr, gp, "precipitation", "mm/day", "GPCP v3.3 1983-2024 climatology", "latmonth_pr"),
            (u, ue, "200 hPa zonal wind", "m/s", f"ERA5 {ref_tag(args)}", "latmonth_ua200"))):
        fsc = FS.get(key)
        FS.record(key, [m, o], [] if o is None else [m - o])
        pcd = pcb = None
        for c, (f, t) in enumerate(((m, f"legoESM {ref_tag(args)}"), (o, olab))):
            ax = axs[r, c]
            if f is None:
                ax.text(0.5, 0.5, "reference not available", ha="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            pcd = ax.contourf(mo, R.lat, f.T, levels=FS.data_levels(key, 24), cmap=fsc.cmap, extend="both")
            ax.set_title(f"{t}: zonal-mean {name} [{units}]", fontsize=9)
        ax = axs[r, 2]
        if o is None:
            ax.set_axis_off()
        else:
            pcb = ax.contourf(mo, R.lat, (m - o).T, levels=FS.bias_levels(key, 16), cmap=fsc.bcmap, extend="both")
            ax.set_title(f"legoESM - reference, {name} [{units}]", fontsize=9)
        FS.bars(fig, [(pcd, axs[r, :2], units), (pcb, axs[r, 2:3], units)])
    for c, (lo, hi, t) in enumerate(((-90, -50, "Southern Ocean"), (50, 90, "Arctic"))):
        ax = axs[2, c]
        pc = ax.contourf(mo, R.lat, ice.T, levels=np.arange(0, 101, 10), cmap="Blues")
        ax.set_ylim(lo, hi)
        ax.set_title(f"{t}: sea-ice concentration, ocean-cell zonal mean [%]", fontsize=9)
        fig.colorbar(pc, ax=ax)
    axs[2, 2].set_axis_off()
    axs[2, 2].text(0.5, 0.5, "Sea ice is PRESCRIBED FORCING\n(the AMIP sea-ice file), not model skill.\nNo reference panel: the model\nreproduces its input.",
                   ha="center", va="center", fontsize=12, transform=axs[2, 2].transAxes)
    for a in axs.flat:
        if a.axison:
            a.set_xticks(mo)
            a.set_xticklabels("JFMAMJJASOND")
    for a in axs[:, 0]:
        a.set_ylabel("latitude")
    fig.suptitle(f"{R.name}: annual cycle by latitude (monthly zonal means)")
    fig.subplots_adjust(hspace=0.3)
    S.setdefault("figures", []).append(save(fig, out, "hovmoller_zonal.png"))


def sec_storm(R, args, out, S):
    zg, plev = R.day("day", "zg")
    lev = int(round(plev / 100.0)) if plev else None
    if lev != 500:
        warn(f"daily zg is at {lev} hPa, not 500 hPa: storm tracks use {lev} hPa "
             "(enable daily zg500 in the CMOR day table)")
    S["storm_track_level_hPa"] = lev
    sd = bandpass_fft(zg, 1.0, 2.0, 6.0).std(axis=0)
    o = None
    p = pathlib.Path(era5_staged(args, "z", "day")[0]) / era5_staged(args, "z", "day")[1]
    if p.exists():
        import xarray as xr
        d = xr.open_dataset(p)
        zv = dvar(d, "z")
        levc = [c for c in zv.dims if c not in ("time", "lat", "lon")][0]
        lv = d[levc]
        v = zv.sel({levc: lev * (100 if float(lv.max()) > 2000 else 1)}, method="nearest")
        assert abs(float(v[levc]) - lev * (100 if float(lv.max()) > 2000 else 1)) < 1.0, float(v[levc])
        a = np.asarray(v, float) / constants.g
        a = regrid_obs(a, d.lat, d.lon, R, "ERA5 daily z")
        o = bandpass_fft(a, 1.0, 2.0, 6.0).std(axis=0)
    else:
        warn(f"ERA5 daily z missing ({p})")
    # the level lies below ground where orography exceeds ~1500 m (850 hPa) / ~5000 m (500 hPa):
    # the model has no signal there and ERA5 is extrapolated, so both are masked
    orog = np.asarray(R.xr.open_dataset(R._file("fx", "orog")).orog, float)
    below = orog > (1500.0 if lev == 850 else 5000.0)
    sd = np.where(below, np.nan, sd)
    if o is not None:
        o = np.where(below, np.nan, o)
    S["storm_masked_fraction"] = float(below.mean())
    nh = (R.lat[:, None] >= 30) & (R.lat[:, None] <= 60) & ~below
    sh = (R.lat[:, None] <= -30) & (R.lat[:, None] >= -60) & ~below
    S["storm_sd_NH_model"] = wmean(sd, R.lat, nh)
    S["storm_sd_SH_model"] = wmean(sd, R.lat, sh)
    if o is not None:
        S["storm_sd_NH_era5"] = wmean(o, R.lat, nh)
        S["storm_sd_SH_era5"] = wmean(o, R.lat, sh)
    rows = [(ref_tag(args), sd, o)]
    S.setdefault("figures", []).append(map_rows(R, rows, f"{R.name}: storm tracks, std of 2-6 day band-passed {lev} hPa height [m]", "m", "storm_tracks", out, "storm_tracks.png"))


# ------------------------------------------------- CMIP6 multi-model mean ----
# Optional section "mmm" (not run by default): legoESM against the CMIP6 AMIP multi-model mean (MMM) of the SAME
# months, from the per-model cache of ``cmip6_ensemble_bias.py --build-cache`` (--cmip6-cache).  Every plot uses
# the LARGEST set of models carrying all its fields and names its differences from the FIXED set (models with every
# monthly field except cloud liquid / ice water).  Per point, the MMM and the inter-model spread (sample standard
# deviation, ddof=1, as cmip6_ensemble_bias) are taken over that set only where every member has a value
# (cmip6_ensemble_bias.ensemble_stats' rule); points where one member lacks a value are blank, never averaged past.
OPTIONAL_SECTIONS = ["mmm"]
ERA5_YEARS = "/work/bb1596/b309178/diffESM/amip_runs/amip5y_presc_l79/eval/era5"   # staged ERA5 <year>/<v>_mon_<year>.nc


def year_span(Y):
    """(first, last) calendar year of a window tag: 1979 -> (1979, 1979); "1979-1983" -> (1979, 1983)."""
    if isinstance(Y, str):
        a, b = Y.split("-")
        return int(a), int(b)
    return int(Y), int(Y)


class Ensemble:
    """The CMIP6 cache of one window, checked against the run (same months, same grid)."""

    def __init__(self, cache, R):
        import cftime
        self.dir = pathlib.Path(cache)
        inv = json.load(open(self.dir / "inventory.json"))
        if not inv.get("complete") or "fixed_set" not in inv:
            raise SystemExit(f"{cache}: partial CMIP6 cache (built with --only); no fixed set")
        self.window = [tuple(x) for x in inv["window"]]
        d = R.xr.open_dataset(R._file("Amon", "tas"), decode_times=False)
        t = d["time"]
        dates = cftime.num2date(np.asarray(t), t.attrs["units"], t.attrs.get("calendar", "standard"))
        mine = sorted({(x.year, x.month) for x in dates})
        if mine != self.window:
            raise SystemExit(f"run months {mine} differ from the CMIP6 cache window {self.window}")
        years = sorted({y for y, _ in self.window})
        if len(years) != 1 or [m for _, m in self.window] != list(range(1, 13)):
            raise SystemExit(f"the multi-model section needs one full calendar year, not {self.window}")
        self.year = years[0]
        # a multi-year mean annual cycle (combine_years): the run and the cache carry the 12 calendar months of the
        # mean, stamped with the first year; self.year becomes the tag "Y0-Y1" (references then averaged over Y0..Y1)
        if inv.get("years") and len(inv["years"]) > 1:
            self.year = f"{inv['years'][0]}-{inv['years'][-1]}"
        if not (np.allclose(inv["lat"], R.lat) and np.allclose(inv["lon"], R.lon)):
            raise SystemExit("run grid differs from the CMIP6 cache grid")
        self.plev = np.asarray(inv["plev"], float)
        self.models = inv["models"]
        self.fixed = list(inv["fixed_set"])
        self.label = inv["label"]
        self._z = {}

    def ok(self, *keys):
        """Models carrying every key (the largest set for a plot of those fields)."""
        return sorted(m for m, r in self.models.items() if all(r["status"].get(k) == "ok" for k in keys))

    def get(self, model, key):
        if model not in self._z:
            self._z[model] = np.load(self.dir / f"{model}.npz")
        return np.asarray(self._z[model][key], dtype=np.float64)

    def stack(self, key, models, fn=None):
        """(n_model, ...) array of one key, or of fn(get) for a derived quantity."""
        return np.stack([self.get(m, key) if fn is None else fn(lambda k, m=m: self.get(m, k)) for m in models])

    def note(self, models):
        """{'n', 'extra', 'missing'} against the fixed set: the caption text of a plot's model set."""
        s = set(models)
        return {"n": len(models), "extra": sorted(s - set(self.fixed)), "missing": sorted(set(self.fixed) - s),
                "models": list(models)}


def set_text(nt, width=None):
    """'N = 37 (fixed set)' or 'N = 39; extra: A, B; missing: C'; wrapped at ``width`` characters for a figure title."""
    if width:
        import textwrap
        return textwrap.fill(set_text(nt), width)
    if not nt["extra"] and not nt["missing"]:
        return f"N = {nt['n']} CMIP6 models (the fixed set)"
    t = f"N = {nt['n']} CMIP6 models"
    if nt["extra"]:
        t += "; extra: " + ", ".join(nt["extra"])
    if nt["missing"]:
        t += "; missing: " + ", ".join(nt["missing"])
    return t


def mmm_stats(stack):
    """(MMM, sd) over axis 0, NaN wherever any member is NaN (one cell set for both)."""
    stack = np.asarray(stack, float)
    ok = np.isfinite(stack).all(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.where(ok, stack.mean(axis=0), np.nan)
        s = np.where(ok, stack.std(axis=0, ddof=1), np.nan) if stack.shape[0] > 1 else np.full(m.shape, np.nan)
    return m, s


# derived page quantities: name -> (cache keys, function of get, units, legoESM function of R, display scale)
def _q(keys, f, units, scale=1.0):
    return keys, f, units, scale


MMM_Q = {
    "rsdt": _q(["mon_rsdt"], lambda g: g("mon_rsdt"), "W m-2"),
    "rsut": _q(["mon_rsut"], lambda g: g("mon_rsut"), "W m-2"),
    "rlut": _q(["mon_rlut"], lambda g: g("mon_rlut"), "W m-2"),
    "net_toa": _q(["mon_rsdt", "mon_rsut", "mon_rlut"], lambda g: g("mon_rsdt") - g("mon_rsut") - g("mon_rlut"), "W m-2"),
    "swcre": _q(["mon_rsutcs", "mon_rsut"], lambda g: g("mon_rsutcs") - g("mon_rsut"), "W m-2"),
    "lwcre": _q(["mon_rlutcs", "mon_rlut"], lambda g: g("mon_rlutcs") - g("mon_rlut"), "W m-2"),
    "clt": _q(["mon_clt"], lambda g: g("mon_clt"), "%"),
    "clwvi": _q(["mon_clwvi"], lambda g: g("mon_clwvi"), "kg m-2"),
    "clivi": _q(["mon_clivi"], lambda g: g("mon_clivi"), "kg m-2"),
    "tas": _q(["mon_tas"], lambda g: g("mon_tas"), "K"),
    "prw": _q(["mon_prw"], lambda g: g("mon_prw"), "kg m-2"),
    "pr": _q(["mon_pr"], lambda g: g("mon_pr"), "mm/day", 86400.0),
    "evspsbl": _q(["mon_evspsbl"], lambda g: g("mon_evspsbl"), "mm/day", 86400.0),
    "psl": _q(["mon_psl"], lambda g: g("mon_psl"), "hPa", 0.01),
    "hfls": _q(["mon_hfls"], lambda g: g("mon_hfls"), "W m-2"),
    "hfss": _q(["mon_hfss"], lambda g: g("mon_hfss"), "W m-2"),
    "rsds": _q(["mon_rsds"], lambda g: g("mon_rsds"), "W m-2"),
    "rsus": _q(["mon_rsus"], lambda g: g("mon_rsus"), "W m-2"),
    "rlds": _q(["mon_rlds"], lambda g: g("mon_rlds"), "W m-2"),
    "rlus": _q(["mon_rlus"], lambda g: g("mon_rlus"), "W m-2"),
    "tauu": _q(["mon_tauu"], lambda g: g("mon_tauu"), "N m-2"),
    "ua200": _q(["lev_ua200"], lambda g: g("lev_ua200"), "m/s"),
    "zg500": _q(["lev_zg500"], lambda g: g("lev_zg500"), "m"),
    "p_minus_e": _q(["mon_pr", "mon_evspsbl"], lambda g: g("mon_pr") - g("mon_evspsbl"), "mm/day", 86400.0),
}
MMM_NAMES = {"rsdt": "Incoming solar at the top", "rsut": "Reflected solar at the top", "rlut": "Outgoing longwave",
             "net_toa": "Net downward radiation at the top", "swcre": "Shortwave cloud radiative effect",
             "lwcre": "Longwave cloud radiative effect", "clt": "Total cloud cover", "clwvi": "Cloud condensed water path (liquid + ice)",
             "clivi": "Cloud ice water path", "tas": "2 m air temperature", "prw": "Precipitable water",
             "pr": "Precipitation", "evspsbl": "Evaporation", "psl": "Sea-level pressure",
             "hfls": "Latent heat flux (upward)", "hfss": "Sensible heat flux (upward)",
             "rsds": "Downward solar at the surface", "rsus": "Upward solar at the surface",
             "rlds": "Downward longwave at the surface", "rlus": "Upward longwave at the surface",
             "tauu": "Eastward surface wind stress", "ua200": "200 hPa zonal wind", "zg500": "500 hPa geopotential height",
             "p_minus_e": "Precipitation minus evaporation"}


def lego_q(R, name):
    """(12, lat, lon) legoESM field of a page quantity, display units."""
    if name == "ua200":
        return R.mon("ua", plev=20000.0)
    if name == "zg500":
        return R.mon("zg", plev=50000.0)
    keys, _, _, sc = MMM_Q[name]
    vals = {k[4:]: R.mon(k[4:]) for k in keys}
    return MMM_Q[name][1](lambda k: vals[k[4:]]) * sc


def mmm_obs(R, args, name, months, Y):
    """(lat, lon) observation of a page quantity over the calendar months, display units, or (None, None).

    The suite's references: CERES-EBAF and GPCP as climatologies (no 1979/1980 data), ERA5 year-matched
    (ClimateEval tree for tas, prw, clt, evspsbl, clivi; staged files for psl and the stress; ERA5 surface fluxes
    from the regional_bias tree)."""
    ceres = f"CERES-EBAF {ref_period(args.ceres, 'rsut')} climatology"
    era = dict(first_year=year_span(Y)[0], last_year=year_span(Y)[1])
    if name in ("rsdt", "rsut", "rlut"):
        return ref_clim(name, R, args.ceres, months), ceres
    if name in ("net_toa", "swcre", "lwcre"):
        a, b, c = (("rsdt", "rsut", "rlut"), ("rsutcs", "rsut", None), ("rlutcs", "rlut", None))[["net_toa", "swcre", "lwcre"].index(name)]
        x = [ref_clim(v, R, args.ceres, months) if v else 0.0 for v in (a, b, c)]
        if any(v is None for v in x):
            return None, None
        return x[0] - x[1] - x[2], ceres
    if name == "pr":
        return ref_clim("pr", R, args.gpcp, months, scale=86400.0), "GPCP v3.3 1983-2024 climatology"
    if name in ("tas", "prw", "clt", "evspsbl", "clivi"):
        o = ref_clim(name, R, args.era5, months, scale=86400.0 if name == "evspsbl" else 1.0, **era)
        if o is not None and name == "clt" and np.nanmax(o) <= 1.5:
            o = o * 100.0
        return o, f"ERA5 {Y}"
    if name in ("hfls", "hfss", "rsds", "rsus", "rlds", "rlus"):
        return ref_clim(name, R, rb.ERA5_BB, months, **era), f"ERA5 {Y}"
    root = args.era5_1979 if Y == 1979 else f"{args.era5_years}/{Y}"
    if name == "psl":
        e = era5_1979(R, f"psl_mon_{Y}.nc", "msl", 0.01, root=root)
        return (None, None) if e is None else (e[[m - 1 for m in months]].mean(0), f"ERA5 {Y}")
    if name == "tauu":
        e = era5_1979(R, f"ewss_mon_{Y}.nc", "ewss", 1.0 / 86400.0, root=root)
        return (None, None) if e is None else (e[[m - 1 for m in months]].mean(0), f"ERA5 {Y} ewss / 86400 s")
    if name == "zg500":
        e = era5_1979(R, f"z_mon_{Y}.nc", "z", 1.0 / constants.g, plev=50000.0, root=root)
        return (None, None) if e is None else (e[[m - 1 for m in months]].mean(0), f"ERA5 {Y}")
    if name == "ua200":
        e = era5_1979(R, f"ua_mon_{Y}.nc", "u", 1.0, plev=20000.0, root=root)
        return (None, None) if e is None else (e[[m - 1 for m in months]].mean(0), f"ERA5 {Y}")
    return None, None


def _mmm_q(E, name, models):
    """(n_model, 12, lat, lon) CMIP6 stack of a page quantity, display units."""
    keys, f, _, sc = MMM_Q[name]
    return E.stack(None, models, fn=f) * sc


# mapped fields; colours and limits: figure_scales "mmm_map_<name>"
MMM_MAPS = ["rsut", "rlut", "net_toa", "swcre", "lwcre", "clt", "clwvi", "clivi", "tas", "prw", "pr", "evspsbl",
            "psl", "hfls", "hfss", "rsds", "rlds", "zg500"]


def mmm_global(R, args, E, out, S, M):
    """Global (cos-lat) annual means: legoESM, every CMIP6 model, MMM, sd, range, observation."""
    plt = _plt()
    names = ["rsdt", "rsut", "rlut", "net_toa", "swcre", "lwcre", "clt", "clwvi", "clivi", "tas", "prw", "pr",
             "evspsbl", "psl", "hfls", "hfss", "rsds", "rsus", "rlds", "rlus"]
    rows = {}
    for nm in names:
        mods = E.ok(*MMM_Q[nm][0])
        st = _mmm_q(E, nm, mods).mean(1)                           # (n, lat, lon) annual
        g = np.array([wmean(x, R.lat) for x in st])
        o, olab = mmm_obs(R, args, nm, SEASONS["ANN"], E.year)
        rows[nm] = {"legoESM": wmean(lego_q(R, nm).mean(0), R.lat), "mmm": float(g.mean()), "sd": float(g.std(ddof=1)),
                    "min": float(g.min()), "max": float(g.max()), "argmin": mods[int(g.argmin())], "argmax": mods[int(g.argmax())],
                    "models": dict(zip(mods, g.round(5).tolist())), "obs": None if o is None else wmean(o, R.lat),
                    "obs_label": olab, "units": MMM_Q[nm][2], "set": E.note(mods)}
    M["global"] = rows
    ncol = 4
    nrow = -(-len(names) // ncol)
    fig, axs = plt.subplots(nrow, ncol, figsize=(18, 2.3 * nrow))
    for ax, nm in zip(axs.flat, names):
        r = rows[nm]
        vals = np.array(list(r["models"].values()))
        ax.plot(vals, np.zeros_like(vals), "o", color="0.55", ms=5, alpha=0.6, label="each CMIP6 model")
        ax.errorbar([r["mmm"]], [0.35], xerr=[r["sd"]], fmt="D", color="C0", ms=8, capsize=4, label="CMIP6 mean ± 1 sd")
        ax.plot([r["legoESM"]], [0.7], "*", color="C3", ms=15, mec="k", label="legoESM")
        if r["obs"] is not None:
            ax.axvline(r["obs"], color="k", ls="--", lw=1, label="observation")
        ax.set_ylim(-0.4, 1.1)
        ax.set_yticks([])
        ax.set_title(f"{MMM_NAMES[nm]} [{r['units']}]\nlegoESM {r['legoESM']:.4g}, CMIP6 {r['mmm']:.4g} (N={r['set']['n']})", fontsize=9)
    for ax in axs.flat[len(names):]:
        ax.set_axis_off()
    axs.flat[0].legend(fontsize=7, loc="upper left", ncol=2)
    fig.suptitle(f"{R.name}: global annual means, {E.label} (cos-latitude weighted); grey dots each CMIP6 AMIP model, "
                 f"blue the multi-model mean ± 1 standard deviation, red legoESM, dashed observation", fontsize=11)
    fig.subplots_adjust(hspace=0.9)
    S.setdefault("figures", []).append(save(fig, out, "mmm_global.png"))


def mmm_maps(R, args, E, out, S, M):
    """Maps, annual and the two solstice seasons: legoESM, MMM, legoESM - MMM; RMS against the observation for both."""
    M["maps"] = {}
    for nm in MMM_MAPS:
        mods = E.ok(*MMM_Q[nm][0])
        lego = lego_q(R, nm)
        mm, sd = mmm_stats(_mmm_q(E, nm, mods))                # (12, lat, lon)
        lim = FS.get(f"mmm_map_{nm}").blim                      # the plotted difference limit (page caption)
        rows = [(s, season(lego, s), season(mm, s)) for s in SEASONS]
        nt = E.note(mods)
        rec = {"set": nt, "units": MMM_Q[nm][2], "lim": lim}
        for s in SEASONS:
            d = season(lego, s) - season(mm, s)
            ok = np.isfinite(d)
            rec[f"{s}_mean_diff"] = wmean(d, R.lat)
            rec[f"{s}_rms_diff"] = float(np.sqrt(wmean(d ** 2, R.lat)))
            rec[f"{s}_blank_frac"] = float(1.0 - ok.mean())
            o, olab = mmm_obs(R, args, nm, SEASONS[s], E.year)
            if o is not None:
                both = ok & np.isfinite(o)
                rec[f"{s}_rms_vs_obs_legoESM"] = float(np.sqrt(wmean((season(lego, s) - o) ** 2, R.lat, both)))
                rec[f"{s}_rms_vs_obs_mmm"] = float(np.sqrt(wmean((season(mm, s) - o) ** 2, R.lat, both)))
                rec["obs_label"] = olab
        M["maps"][nm] = rec
        title = (f"{R.name}: {MMM_NAMES[nm]} [{MMM_Q[nm][2]}], {E.label}\nlegoESM | CMIP6 AMIP multi-model mean "
                 f"({set_text(nt, 150)}) | legoESM - CMIP6 mean")
        S.setdefault("figures", []).append(map_rows(R, rows, title, MMM_Q[nm][2], f"mmm_map_{nm}", out, f"mmm_map_{nm}.png",
                                                    ref_name="CMIP6 mean", diff_name="legoESM - CMIP6 mean"))


def _band(ax, x, m, s, color, label):
    ax.plot(x, m, color=color, label=label)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.2, lw=0)


def mmm_seasonal(R, args, E, out, S, M):
    """Global-mean monthly cycle (legoESM, MMM +- 1 sd, observation) and the latitude x month cycle of rain and
    200 hPa wind (the suite's hovmoller_zonal fields)."""
    plt = _plt()
    names = ["tas", "pr", "evspsbl", "prw", "clt", "rsut", "rlut", "net_toa", "psl"]
    mo = np.arange(1, 13)
    fig, axs = plt.subplots(3, 3, figsize=(16, 11))
    M["seasonal"] = {}
    for ax, nm in zip(axs.flat, names):
        mods = E.ok(*MMM_Q[nm][0])
        st = _mmm_q(E, nm, mods)
        g = np.array([[wmean(x, R.lat) for x in mdl] for mdl in st])           # (n, 12)
        lg = np.array([wmean(x, R.lat) for x in lego_q(R, nm)])
        _band(ax, mo, g.mean(0), g.std(0, ddof=1), "C0", f"CMIP6 mean ± 1 sd (N={len(mods)})")
        ax.plot(mo, lg, "C3", lw=2, label="legoESM")
        ob = [mmm_obs(R, args, nm, [m], E.year) for m in mo]
        if all(o is not None for o, _ in ob):
            ax.plot(mo, [wmean(o, R.lat) for o, _ in ob], "k--", label=ob[0][1])
        ax.set_xticks(mo)
        ax.set_xticklabels("JFMAMJJASOND")
        ax.set_title(f"{MMM_NAMES[nm]} [{MMM_Q[nm][2]}]", fontsize=10)
        ax.legend(fontsize=7)
        M["seasonal"][nm] = {"set": E.note(mods), "legoESM": lg.tolist(), "mmm": g.mean(0).tolist(), "sd": g.std(0, ddof=1).tolist()}
    fig.suptitle(f"{R.name}: global-mean monthly cycle, {E.label} (band: ±1 inter-model standard deviation)")
    fig.subplots_adjust(hspace=0.35)
    S.setdefault("figures", []).append(save(fig, out, "mmm_seasonal_cycle.png"))
    # latitude x month (zonal means), as hovmoller_zonal
    fig, axs = plt.subplots(2, 3, figsize=(17, 9))
    for r, nm in enumerate(("pr", "ua200")):
        key = f"mmm_latmonth_{nm}"
        fsc = FS.get(key)
        mods = E.ok(*MMM_Q[nm][0])
        lz = lego_q(R, nm).mean(-1)
        mz, _ = mmm_stats(_mmm_q(E, nm, mods).mean(-1))
        FS.record(key, [lz, mz], [lz - mz])
        for c, (f, t) in enumerate(((lz, "legoESM"), (mz, f"CMIP6 mean (N={len(mods)})"))):
            pcd = axs[r, c].contourf(mo, R.lat, f.T, levels=FS.data_levels(key, 24), cmap=fsc.cmap, extend="both")
            axs[r, c].set_title(f"{t}: zonal-mean {MMM_NAMES[nm]} [{MMM_Q[nm][2]}]", fontsize=9)
        pcb = axs[r, 2].contourf(mo, R.lat, (lz - mz).T, levels=FS.bias_levels(key, 16), cmap=fsc.bcmap, extend="both")
        axs[r, 2].set_title(f"legoESM - CMIP6 mean [{MMM_Q[nm][2]}]", fontsize=9)
        FS.bars(fig, [(pcd, axs[r, :2], MMM_Q[nm][2]), (pcb, axs[r, 2:3], MMM_Q[nm][2])])
        M["seasonal"][f"latmonth_{nm}"] = {"set": E.note(mods)}
    for a in axs.flat:
        a.set_xticks(mo)
        a.set_xticklabels("JFMAMJJASOND")
    fig.suptitle(f"{R.name}: annual cycle by latitude (monthly zonal means), {E.label}")
    S["figures"].append(save(fig, out, "mmm_lat_month.png"))


def mmm_zonal(R, args, E, out, S, M):
    """Annual (and DJF/JJA rain) zonal means: legoESM, MMM +- 1 sd, observation; lower panel legoESM - MMM."""
    plt = _plt()
    items = [(n, "ANN") for n in ("tas", "psl", "rsut", "rlut", "swcre", "lwcre", "prw", "clt", "evspsbl", "hfls",
                                   "hfss", "tauu", "net_toa", "p_minus_e")] + [("pr", s) for s in ("ANN", "DJF", "JJA")]
    ncol = 4
    nrow = -(-len(items) // ncol)
    fig = plt.figure(figsize=(5 * ncol, 5.4 * nrow))
    gsp = fig.add_gridspec(2 * nrow, ncol, height_ratios=[2.2, 1.0] * nrow, hspace=0.55, wspace=0.3)
    M["zonal"] = {}
    for i, (nm, s) in enumerate(items):
        r, c = 2 * (i // ncol), i % ncol
        ax, axb = fig.add_subplot(gsp[r, c]), fig.add_subplot(gsp[r + 1, c])
        mods = E.ok(*MMM_Q[nm][0])
        lz = season(lego_q(R, nm), s).mean(-1)
        st = np.stack([season(x, s).mean(-1) for x in _mmm_q(E, nm, mods)])
        mz, sz = mmm_stats(st)
        ax.plot(R.lat, lz, "C3", lw=2, label="legoESM")
        _band(ax, R.lat, mz, sz, "C0", f"CMIP6 mean ± 1 sd (N={len(mods)})")
        o, olab = mmm_obs(R, args, nm, SEASONS[s], E.year)
        if o is not None:
            ax.plot(R.lat, o.mean(-1), "k--", lw=1, label=olab)
        axb.plot(R.lat, lz - mz, "C3")
        axb.fill_between(R.lat, -sz, sz, color="C0", alpha=0.2, lw=0)
        axb.axhline(0, color="0.5", lw=0.6)
        axb.set_title("legoESM - CMIP6 mean (band: ±1 sd)", fontsize=8)
        ax.set_title(f"{s} {MMM_NAMES[nm]} [{MMM_Q[nm][2]}]", fontsize=9)
        ax.legend(fontsize=7)
        for a in (ax, axb):
            a.set_xlim(-90, 90)
            a.set_xticks(np.arange(-90, 91, 30))
        axb.set_xlabel("latitude")
        out_sd = np.abs(lz - mz) > sz
        M["zonal"][f"{nm}_{s}"] = {"set": E.note(mods), "frac_lat_outside_1sd": float(np.average(out_sd, weights=np.cos(np.deg2rad(R.lat))))}
    fig.suptitle(f"{R.name}: zonal means against latitude, {E.label} (annual unless named); band ±1 inter-model sd")
    S.setdefault("figures", []).append(save(fig, out, "mmm_zonal_lines.png"))


def mmm_sections(R, args, E, out, S, M):
    """Pressure-latitude sections (ta, ua, hus, hur, mass streamfunction): legoESM, MMM, legoESM - MMM.
    Below-ground mask as the suite's sections (legoESM and ERA5 1979 surface pressure); RMS against ERA5 for both."""
    from matplotlib.ticker import MaxNLocator
    plt = _plt()
    p = R.plevs("ta")
    if not np.allclose(p, E.plev):
        raise SystemExit("run pressure levels differ from the CMIP6 cache levels")
    keep = p >= 1000.0
    G = ground_mask(R, p[keep], args.era5_1979)
    M["sections"] = {}
    era_root = args.era5_1979 if E.year == 1979 else f"{args.era5_years}/{E.year}"
    items = [("ua", "u", 1.0, "m/s"), ("ta", "t", 1.0, "K"), ("hus", "q", 1000.0, "g/kg"), ("hur", "r", 1.0, "%")]
    for var, ev, sc, units in items:
        m = R.mon(var)[:, keep] * sc
        if var == "hur" and np.nanmax(m) <= 1.5:
            m = m * 100.0
        zl = masked(np.nanmean(m, axis=-1), G)
        mods = E.ok(f"zm_{var}")
        st = masked(E.stack(f"zm_{var}", mods)[:, :, keep] * sc, G)
        zm, _ = mmm_stats(st)
        zo = masked(era5_zonal_on_plev(R, era_root, f"{var}_mon_{E.year}.nc", ev, sc, p[keep]), G)
        seas = ("DJF", "JJA") if var == "ua" else ("ANN", "DJF", "JJA")
        fig, axs = plt.subplots(len(seas), 3, figsize=(16, 4 * len(seas)))
        rec = {"set": E.note(mods), "units": units}
        key = f"mmm_section_{var}"
        fsc, lev, dlev = FS.get(key), FS.data_levels(key), FS.bias_levels(key)
        FS.record(key, [season(x, s) for x in (zl, zm) for s in seas], [season(zl, s) - season(zm, s) for s in seas])
        for i, s in enumerate(seas):
            mm, oo = season(zl, s), season(zm, s)
            for j, (f, t) in enumerate(((mm, "legoESM"), (oo, f"CMIP6 mean (N={len(mods)})"))):
                pcd = axs[i, j].contourf(R.lat, p[keep] / 100.0, f, levels=lev, cmap=fsc.cmap, extend="both")
                axs[i, j].set_yscale("log")
                axs[i, j].invert_yaxis()
                axs[i, j].set_title(f"{s} {var} {t}")
            d = mm - oo
            pcb = axs[i, 2].contourf(R.lat, p[keep] / 100.0, d, levels=dlev, cmap=fsc.bcmap, extend="both")
            axs[i, 2].set_yscale("log")
            axs[i, 2].invert_yaxis()
            axs[i, 2].set_title(f"{s} {var} legoESM - CMIP6 mean [{units}]")
            both = G | ~np.isfinite(d)
            rec[f"{s}_rms_diff"] = masked_rmse(d, both)
            rec[f"{s}_blank_beyond_ground_frac"] = float((~np.isfinite(d) & ~G).sum() / (~G).sum())
            if zo is not None:
                oe = season(zo, s)
                ok = G | ~np.isfinite(d) | ~np.isfinite(oe)
                rec[f"{s}_rms_vs_era5_legoESM"] = masked_rmse(mm - oe, ok)
                rec[f"{s}_rms_vs_era5_mmm"] = masked_rmse(oo - oe, ok)
        M["sections"][var] = rec
        FS.bars(fig, [(pcd, axs[:, :2], units), (pcb, axs[:, 2], units)], shrink=0.8, each=False)
        for a in axs[:, :2].flat:
            a.set_ylabel("hPa")
        fig.suptitle(f"{R.name}: zonal-mean {var}, {E.label}; CMIP6 AMIP {set_text(rec['set'], 150)}\n{BELOW_GROUND_NOTE}; "
                     "also blank where one CMIP6 model has no value", fontsize=10)
        S.setdefault("figures", []).append(save(fig, out, f"mmm_section_{var}.png"))
    # streamfunction of each model's [v] (suite's streamfunction: below-ground [v] read as 0), then the mean
    v = masked(np.nanmean(R.mon("va")[:, keep], axis=-1), G)
    mods = E.ok("zm_va")
    vs = masked(E.stack("zm_va", mods)[:, :, keep], G)
    has = np.isfinite(vs).all(axis=0) | G[None]                                 # (12, plev, lat)
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    rec = {"set": E.note(mods)}
    fsc = FS.get("mmm_section_psi")
    for i, s in enumerate(("DJF", "JJA")):
        pl = masked(streamfunction(season(v, s), R.lat, p[keep]), G) / 1e10
        ps_ = np.stack([masked(streamfunction(season(x, s), R.lat, p[keep]), G) for x in vs]) / 1e10
        pm = np.where(season(has.astype(float), s) == 1.0, ps_.mean(0), np.nan)
        FS.record("mmm_section_psi", [pl, pm], [pl - pm])
        for j, (f, t) in enumerate(((pl, "legoESM"), (pm, f"CMIP6 mean (N={len(mods)})"))):
            pcd = axs[i, j].contourf(R.lat, p[keep] / 100.0, f, levels=FS.data_levels("mmm_section_psi", 24), cmap=fsc.cmap, extend="both")
            axs[i, j].invert_yaxis()
            axs[i, j].set_title(f"{s} psi {t}: max {np.nanmax(f):+.1f}, min {np.nanmin(f):+.1f}")
            rec[f"{s}_{'legoESM' if j == 0 else 'mmm'}_max"] = float(np.nanmax(f))
            rec[f"{s}_{'legoESM' if j == 0 else 'mmm'}_min"] = float(np.nanmin(f))
        pcb = axs[i, 2].contourf(R.lat, p[keep] / 100.0, pl - pm, levels=FS.bias_levels("mmm_section_psi", 16), cmap=fsc.bcmap, extend="both")
        axs[i, 2].invert_yaxis()
        axs[i, 2].set_title(f"{s} psi legoESM - CMIP6 mean")
    FS.bars(fig, [(pcd, axs[:, :2], "1e10 kg/s"), (pcb, axs[:, 2], "1e10 kg/s")], shrink=0.8, each=False)
    M["sections"]["psi"] = rec
    fig.suptitle(f"{R.name}: mean meridional mass streamfunction, {E.label}; CMIP6 {set_text(rec['set'], 150)}\n{BELOW_GROUND_NOTE}", fontsize=10)
    S["figures"].append(save(fig, out, "mmm_section_psi.png"))


def mmm_taylor(R, args, E, out, S, M):
    """Taylor diagram of the suite's fields: every CMIP6 model a dot, the MMM a diamond, legoESM a star."""
    plt = _plt()
    keymap = {"psl": "mon_psl", "tas": "mon_tas", "pr": "mon_pr", "ua250": "lev_ua250", "zg500": "lev_zg500", "rlut": "mon_rlut"}
    sc = {"psl": 1.0, "pr": 1.0}
    res = {}
    root = args.era5_1979 if E.year == 1979 else f"{args.era5_years}/{E.year}"
    for name, plev, fn, ev, s in TAYLOR_VARS:
        if E.year == 1979:
            o, olab = taylor_obs(R, args, name, plev, fn, ev, s)
        elif name in ("psl", "ua250", "zg500"):
            e = era5_1979(R, fn.replace("1979", str(E.year)), ev, s, plev=plev, root=root)
            o, olab = (None if e is None else e.mean(0)), f"ERA5 {E.year}"
        elif name == "tas":
            o, olab = ref_clim("tas", R, args.era5, SEASONS["ANN"], first_year=year_span(E.year)[0], last_year=year_span(E.year)[1]), f"ERA5 {E.year}"
        elif name in ("pr", "rlut"):
            o, olab = taylor_obs(R, args, name, plev, fn, ev, s)
        else:
            o, olab = None, None
        if o is None:
            warn(f"mmm Taylor: no {E.year} reference for {name}")
            continue
        base = name.rstrip("0123456789") if name[-3:].isdigit() else name
        lego = R.mon(base, plev=plev).mean(0)
        mods = E.ok(keymap[name])
        st = E.stack(keymap[name], mods).mean(1) * sc.get(name, 1.0)
        mm, _ = mmm_stats(st)
        res[name] = {"ref": olab, "legoESM": taylor_stats(lego, o, R.lat), "mmm": taylor_stats(mm, o, R.lat),
                     "cmip6": {m: taylor_stats(x, o, R.lat) for m, x in zip(mods, st)}, "set": E.note(mods)}
    M["taylor"] = res
    fig = plt.figure(figsize=(14, 9))
    cols = plt.cm.tab10(np.arange(len(res)))
    ax = fig.add_subplot(111, projection="polar")
    ax.set_thetamin(0)
    ax.set_thetamax(90)
    rmax = 1.75
    for crm in (0.25, 0.5, 0.75, 1.0):
        th = np.linspace(0, np.pi, 300)
        x, y = 1.0 + crm * np.cos(th), crm * np.sin(th)
        ok = (x >= 0) & (np.hypot(x, y) <= rmax)
        ax.plot(np.arctan2(y[ok], x[ok]), np.hypot(x[ok], y[ok]), color="0.7", lw=0.6, ls="--")
    for c, (name, r) in zip(cols, res.items()):
        for mod, (cr, sd, _) in r["cmip6"].items():
            ax.plot(np.arccos(np.clip(cr, -1, 1)), sd, "o", color=c, ms=3, alpha=0.35)
        cr, sd, rm = r["mmm"]
        ax.plot(np.arccos(np.clip(cr, -1, 1)), sd, "D", color=c, ms=9, mec="k", label=f"{name} CMIP6 mean, N={r['set']['n']} (r {cr:.2f}, sd {sd:.2f}, cRMSE {rm:.2f})")
        cr, sd, rm = r["legoESM"]
        ax.plot(np.arccos(np.clip(cr, -1, 1)), sd, "*", color=c, ms=16, mec="k", label=f"{name} legoESM (r {cr:.2f}, sd {sd:.2f}, cRMSE {rm:.2f}) vs {r['ref']}")
    ax.plot(0, 1, "k^", ms=10)
    ax.set_rmax(rmax)
    corr_ticks = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99])
    ax.set_xticks(np.arccos(corr_ticks))
    ax.set_xticklabels([f"{t:g}" for t in corr_ticks])
    ax.set_xlabel("normalised standard deviation")
    ax.text(np.deg2rad(45), rmax * 1.08, "pattern correlation", ha="center")
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.0), fontsize=8)
    ax.set_title(f"{R.name}: Taylor diagram, {E.label} annual mean (stars legoESM, diamonds CMIP6 multi-model mean, "
                 "dots single CMIP6 models; dashed: centred RMSE)", pad=30)
    S.setdefault("figures", []).append(save(fig, out, "mmm_taylor.png"))
    for name, r in res.items():
        rm = sorted(x[2] for x in r["cmip6"].values())
        S[f"mmm_taylor_{name}_crmse_rank"] = f"{1 + sum(x < r['legoESM'][2] for x in rm)} of {len(rm) + 1}"


def mmm_daily(R, args, E, out, S, M):
    """Daily data: tropical OLR (Hovmoller of annual-cycle-removed anomalies, east/west power ratio in the MJO
    band, anomaly standard deviation by longitude) and storm tracks (2-6 day band-passed height), per model then
    averaged, for the CMIP6 models that publish the daily field."""
    plt = _plt()
    M["daily"] = {}
    olr, _ = R.day("day", "rlut")
    trop = np.abs(R.lat) <= cme.MMM_HOV_LAT
    w = np.cos(np.deg2rad(R.lat[trop]))
    la = remove_harmonics(np.tensordot(olr[:, trop, :], w / w.sum(), axes=([1], [0])), 3)
    mods = E.ok("day_rlut")
    an = {m: remove_harmonics(E.get(m, "day_rlut"), 3) for m in mods}
    ratio = {m: wk_east_west(a) for m, a in an.items()}
    lr = wk_east_west(la)
    era = None
    # ERA5 daily OLR of the same year (later years staged under --era5-years/<year>/ like the monthly files)
    p = pathlib.Path(args.era5_1979) / "ttr_day_1979.nc" if E.year == 1979 else pathlib.Path(args.era5_years) / str(E.year) / f"ttr_day_{E.year}.nc"
    if p.exists():
        d = R.xr.open_dataset(p)
        a = np.asarray(dvar(d, "ttr"), float)
        a = a[:, 0] if a.ndim == 4 else a
        a, _ = olr_from_ttr(a)
        elat = np.asarray(d.lat, float)
        sel = np.abs(elat) <= cme.MMM_HOV_LAT
        we = np.cos(np.deg2rad(elat[sel]))
        ho = np.tensordot(a[:, sel, :], we / we.sum(), axes=([1], [0]))
        lon_e = np.asarray(d.lon, float) % 360.0
        era = remove_harmonics(np.stack([np.interp(R.lon, lon_e, h, period=360.0) for h in ho]), 3)
    # day-by-day mean only over models whose calendar days are legoESM's own (365 days, same month/day sequence)
    tfile = R.xr.open_dataset(R._file("day", "rlut"), decode_times=R.xr.coders.CFDatetimeCoder(use_cftime=True))
    ldays = [(t.month, t.day) for t in tfile["time"].values]
    same = [m for m in mods if [(int(x[1]), int(x[2])) for x in E.get(m, "day_rlut_dates")] == ldays]
    hm, _ = mmm_stats(np.stack([an[m] for m in same])) if len(same) > 1 else (None, None)
    sd_l = la.std(0)
    sd_m = np.stack([an[m].std(0) for m in mods])
    M["daily"]["olr"] = {"set": E.note(mods), "set_hovmoller": E.note(same), "ratio_legoESM": lr, "ratio_models": ratio,
                         "ratio_mmm_of_models": float(np.mean(list(ratio.values()))),
                         "ratio_era5": None if era is None else wk_east_west(era),
                         "calendars": {m: E.models[m]["notes"].get("day_rlut_calendar") for m in mods}}
    fig = plt.figure(figsize=(17, 13))
    gsp = fig.add_gridspec(2, 2, height_ratios=[2.2, 1.0], hspace=0.3)
    for j, (h, t) in enumerate(((la, "legoESM"), (hm, f"mean of {len(same)} CMIP6 models' anomalies"))):
        ax = fig.add_subplot(gsp[0, j])
        if h is None:
            ax.set_axis_off()
            continue
        pc = ax.contourf(R.lon, np.arange(1, h.shape[0] + 1), h, levels=np.linspace(-60, 60, 25), cmap="RdBu_r", extend="both")
        ax.set_title(f"{t}: OLR anomaly 15S-15N [W m-2]", fontsize=10)
        ax.set_xlabel("longitude")
        ax.set_ylabel(f"day of {E.year}")
    fig.colorbar(pc, ax=fig.axes[:2], shrink=0.6)
    ax = fig.add_subplot(gsp[1, 0])
    vals = np.array(list(ratio.values()))
    ax.plot(vals, np.zeros_like(vals), "o", color="0.55", ms=6, alpha=0.6, label="each CMIP6 model")
    ax.errorbar([vals.mean()], [0.35], xerr=[vals.std(ddof=1)], fmt="D", color="C0", ms=8, capsize=4, label="CMIP6 mean ± 1 sd")
    ax.plot([lr], [0.7], "*", color="C3", ms=15, mec="k", label="legoESM")
    if era is not None:
        ax.axvline(wk_east_west(era), color="k", ls="--", label=f"ERA5 {E.year}")
    ax.axvline(1.0, color="0.6", lw=0.6)
    ax.set_ylim(-0.4, 1.1)
    ax.set_yticks([])
    ax.set_title(f"MJO-band east/west power ratio (wavenumbers 1-3, 30-96 days), N={len(mods)}", fontsize=10)
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gsp[1, 1])
    ax.plot(R.lon, sd_l, "C3", lw=2, label="legoESM")
    _band(ax, R.lon, sd_m.mean(0), sd_m.std(0, ddof=1), "C0", f"CMIP6 mean ± 1 sd (N={len(mods)})")
    if era is not None:
        ax.plot(R.lon, era.std(0), "k--", label=f"ERA5 {E.year}")
    ax.set_xlabel("longitude")
    ax.set_title("standard deviation of the daily OLR anomaly, 15S-15N [W m-2]", fontsize=10)
    ax.legend(fontsize=8)
    fig.suptitle(f"{R.name}: tropical OLR from daily data, {E.year}, annual cycle (3 harmonics) removed; CMIP6 {set_text(E.note(mods), 150)}\n"
                 f"Hovmoller mean only over the {len(same)} models with legoESM's 365-day calendar sequence "
                 "(averaging unsynchronised weather keeps only the part forced by the sea-surface temperature)", fontsize=10)
    S.setdefault("figures", []).append(save(fig, out, "mmm_daily_olr.png"))
    # storm tracks
    zg, plev = R.day("day", "zg")
    lev = int(round(plev / 100.0))
    if abs(plev - cme.MMM_DAILY["zg"]) > 1.0:
        raise SystemExit(f"run daily zg at {lev} hPa, CMIP6 cache at {cme.MMM_DAILY['zg'] / 100:g} hPa")
    orog = np.asarray(R.xr.open_dataset(R._file("fx", "orog")).orog, float)
    below = orog > (1500.0 if lev == 850 else 5000.0)
    sl = np.where(below, np.nan, bandpass_fft(zg, 1.0, 2.0, 6.0).std(axis=0))
    mods = E.ok("day_zg")
    st = np.stack([np.where(below, np.nan, bandpass_fft(E.get(m, "day_zg"), 1.0, 2.0, 6.0).std(axis=0)) for m in mods])
    sm, ss = mmm_stats(st)
    o = None
    pz = pathlib.Path(args.era5_1979) / "z_day_1979.nc" if E.year == 1979 else pathlib.Path(args.era5_years) / str(E.year) / f"z_day_{E.year}.nc"
    if pz.exists():
        d = R.xr.open_dataset(pz)
        zv = dvar(d, "z")
        levc = [c for c in zv.dims if c not in ("time", "lat", "lon")][0]
        lv = d[levc]
        vv = zv.sel({levc: lev * (100 if float(lv.max()) > 2000 else 1)}, method="nearest")
        o = np.where(below, np.nan, bandpass_fft(regrid_obs(np.asarray(vv, float) / constants.g, d.lat, d.lon, R, "ERA5 daily z"), 1.0, 2.0, 6.0).std(axis=0))
    nt = E.note(mods)
    nh = (R.lat[:, None] >= 30) & (R.lat[:, None] <= 60) & np.isfinite(sm)
    sh = (R.lat[:, None] <= -30) & (R.lat[:, None] >= -60) & np.isfinite(sm)
    M["daily"]["storm"] = {"set": nt, "level_hPa": lev, "blank_beyond_terrain_frac": float((~np.isfinite(sm) & ~below).mean()),
                           "NH_legoESM": wmean(sl, R.lat, nh), "NH_mmm": wmean(sm, R.lat, nh), "SH_legoESM": wmean(sl, R.lat, sh),
                           "SH_mmm": wmean(sm, R.lat, sh), "NH_era5": None if o is None else wmean(o, R.lat, nh),
                           "SH_era5": None if o is None else wmean(o, R.lat, sh)}
    rows = [(str(E.year), sl, sm)]
    S["figures"].append(map_rows(R, rows, f"{R.name}: storm tracks, std of 2-6 day band-passed {lev} hPa height [m], {E.year}; "
                                 f"CMIP6 {set_text(nt, 150)}; terrain above 1500 m blank", "m", "mmm_storm_tracks", out, "mmm_storm_tracks.png",
                                 ref_name="CMIP6 mean", diff_name="legoESM - CMIP6 mean"))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ax.plot(R.lat, np.nanmean(sl, -1), "C3", lw=2, label="legoESM")
        _band(ax, R.lat, np.nanmean(sm, -1), np.nanmean(ss, -1), "C0", f"CMIP6 mean ± 1 sd (N={len(mods)})")
        if o is not None:
            ax.plot(R.lat, np.nanmean(o, -1), "k--", label=f"ERA5 {E.year}")
    ax.set_xlabel("latitude")
    ax.set_xlim(-90, 90)
    ax.set_title(f"Zonal mean storm-track strength, {lev} hPa, {E.year} [m] (terrain above 1500 m left out)", fontsize=10)
    ax.legend(fontsize=8)
    S["figures"].append(save(fig, out, "mmm_storm_zonal.png"))


# ------------------------------------- CMIP6 multi-model mean: stratosphere ----
# Counterparts of the stratosphere suite's figures that CMIP6 AMIP monthly output supports.  Both sides are
# computed THE SAME WAY from monthly means on the 19 standard CMOR pressure levels, up to legoESM's top model
# level (the stratosphere suite uses legoESM's 5-day checkpoints on model levels; those have no CMIP6
# equivalent).  Residual circulation and heat flux use the stationary-eddy flux of the monthly means only.
def _strat_mod():
    return _load("amip_stratosphere_suite")


def _zm_lego(R, var, keep, sc=1.0):
    return np.nanmean(R.mon(var)[:, keep], axis=-1) * sc


def _cap(f, lat, lo, hi):
    s = (lat >= lo) & (lat <= hi)
    w = np.cos(np.deg2rad(lat[s]))
    return (f[..., s] * w).sum(-1) / w.sum()


def _tem(ss, v, vT, T, p, lat):
    """(psi* [1e9 kg/s], w* [m/s]) of one (plev, lat) set; NaN arrays when a column has a gap."""
    _, psi, w = ss.residual_circulation(v, vT, T, p, lat)
    return psi / 1e9, w


def _seas_or_month(a, key):
    return season(a, key) if isinstance(key, str) else a[key]


def mmm_strat(R, args, E, out, S, M):
    """Stratosphere: overview sections to legoESM's top, residual circulation (TEM, stationary eddies), polar caps,
    stratospheric winds, cold point and entry water vapour, UTLS (T, u, N2, tropopause), tape recorder,
    upper-tropospheric moisture split and the heat-flux scatter."""
    ss = _strat_mod()
    plt = _plt()
    VG = ss.vertical_grid(R.manifest())
    p = R.plevs("ta")
    lat = R.lat
    keep = p >= VG["p_top_mid"]
    pk = p[keep]
    G = ground_mask(R, pk, args.era5_1979)
    MS = M.setdefault("strat", {})
    MS["levels_hPa"] = (pk / 100.0).tolist()
    MS["top_hPa"] = VG["p_top_mid"] / 100.0
    era_root = args.era5_1979 if E.year == 1979 else f"{args.era5_years}/{E.year}"
    L = {v: _zm_lego(R, v, keep) for v in ("ta", "ua", "va")}
    L["hus"] = _zm_lego(R, "hus", keep)
    L["vT"] = cme.stationary_eddy_flux(R.mon("va")[:, keep], R.mon("ta")[:, keep])
    sets = {}

    def ens(var):
        mods = E.ok(f"zm_{var}")
        sets[var] = E.note(mods)
        return mods, E.stack(f"zm_{var}", mods)[:, :, keep]
    C = {}
    for v in ("ta", "ua", "hus"):
        C[v] = ens(v)
    mods_tem = E.ok("zm_ta", "zm_va", "zm_vT")
    TEMst = {k: E.stack(f"zm_{k}", mods_tem)[:, :, keep] for k in ("ta", "va", "vT")}
    # the TEM integrates from legoESM's top down to 300 hPa: a model with no value somewhere there is left out (named)
    upk = pk <= 30000.0
    fin = np.all([np.isfinite(TEMst[k][:, :, upk]).all(axis=(1, 2, 3)) for k in TEMst], axis=0)
    MS["tem_left_out_no_value_above_300hPa"] = [m for m, f in zip(mods_tem, fin) if not f]
    mods_tem = [m for m, f in zip(mods_tem, fin) if f]
    TEMst = {k: x[fin] for k, x in TEMst.items()}
    sets["tem"] = E.note(mods_tem)
    Te = era5_zonal_on_plev(R, era_root, f"ta_mon_{E.year}.nc", "t", 1.0, pk)
    ue = era5_zonal_on_plev(R, era_root, f"ua_mon_{E.year}.nc", "u", 1.0, pk)

    def vax(ax, pmax=100000.0, pmin=None):
        ss.vaxis(ax, VG, pmax=pmax, pmin=pmin)

    # --- 1 overview: T and u, DJF and JJA, to legoESM's top
    fig, axs = plt.subplots(4, 3, figsize=(17, 18))
    for j, (v, name, key) in enumerate((("ta", "T [K]", "mmm_strat_overview_T"), ("ua", "u [m/s]", "mmm_strat_overview_u"))):
        mm, _ = mmm_stats(masked(C[v][1], G))
        lg = masked(L[v], G)
        fsc = FS.get(key)
        FS.record(key, [season(x, s) for x in (lg, mm) for s in ("DJF", "JJA")], [season(lg, s) - season(mm, s) for s in ("DJF", "JJA")])
        for i, s in enumerate(("DJF", "JJA")):
            for jc, (f, t) in enumerate(((lg, "legoESM"), (mm, f"CMIP6 mean (N={sets[v]['n']})"))):
                ax = axs[2 * j + i, jc]
                pcd = ax.contourf(lat, pk / 100.0, season(f, s), levels=FS.data_levels(key, 24), cmap=fsc.cmap, extend="both")
                vax(ax)
                ax.set_title(f"{s} {t} {name}")
            ax = axs[2 * j + i, 2]
            d = season(lg, s) - season(mm, s)
            pcb = ax.contourf(lat, pk / 100.0, d, levels=FS.bias_levels(key), cmap=fsc.bcmap, extend="both")
            vax(ax)
            ax.set_title(f"{s} legoESM - CMIP6 mean {name}")
            FS.bars(fig, [(pcd, axs[2 * j + i, :2], name), (pcb, axs[2 * j + i, 2:3], name)])
            MS[f"overview_{v}_{s}_rms_diff_100hPa_to_top"] = masked_rmse(d, np.broadcast_to((pk > 10000.0)[:, None], d.shape))
    fig.suptitle(f"{R.name}: stratosphere overview from monthly means on the standard levels up to legoESM's top ({VG['p_top_mid'] / 100:.1f} hPa, "
                 f"sponge shaded), {E.label}\nT: CMIP6 {set_text(sets['ta'], 150)}\nu: CMIP6 {set_text(sets['ua'], 150)}", fontsize=10)
    fig.subplots_adjust(hspace=0.35)
    S.setdefault("figures", []).append(save(fig, out, "mmm_strat_overview.png"))

    # --- 2 residual circulation (TEM from monthly means, stationary eddies), from 300 hPa up
    up = pk <= 30000.0
    pu = pk[up]
    k70 = int(np.argmin(np.abs(pu - 7000.0)))
    k100 = int(np.argmin(np.abs(pu - 10000.0)))
    periods = {"ANN": "ANN", "DJF": "DJF", "JJA": "JJA"}

    def tem_all(v, vT, T):
        out_ = {}
        for key in list(periods) + list(range(12)):
            out_[key] = _tem(ss, _seas_or_month(v, key)[up], _seas_or_month(vT, key)[up], _seas_or_month(T, key)[up], pu, lat)
        return out_
    TL = tem_all(L["va"], L["vT"], L["ta"])
    TM = [tem_all(TEMst["va"][n], TEMst["vT"][n], TEMst["ta"][n]) for n in range(len(mods_tem))]

    def flux(psi_w, k):
        w = psi_w[1][k]
        s_, n_ = ss.turnaround_latitudes(w, lat)
        return ss.upward_mass_flux(w, lat, pu[k], s_, n_) / 1e9
    fig, axs = plt.subplots(4, 3, figsize=(17, 18))
    for i, s in enumerate(("ANN", "DJF", "JJA")):
        pl = TL[s][0]
        pm, _ = mmm_stats(np.stack([t[s][0] for t in TM]))
        fsc = FS.get("mmm_bdc_psi_star")
        FS.record("mmm_bdc_psi_star", [pl, pm], [pl - pm])
        for jc, (f, t) in enumerate(((pl, "legoESM"), (pm, f"CMIP6 mean (N={len(mods_tem)})"))):
            pcd = axs[i, jc].contourf(lat, pu / 100.0, f, levels=FS.data_levels("mmm_bdc_psi_star"), cmap=fsc.cmap, extend="both")
            vax(axs[i, jc], pmax=30000.0)
            axs[i, jc].set_title(f"{s} residual streamfunction psi* [1e9 kg/s], {t}", fontsize=10)
        pcb = axs[i, 2].contourf(lat, pu / 100.0, pl - pm, levels=FS.bias_levels("mmm_bdc_psi_star", 16), cmap=fsc.bcmap, extend="both")
        vax(axs[i, 2], pmax=30000.0)
        axs[i, 2].set_title(f"{s} legoESM - CMIP6 mean psi*", fontsize=10)
        FS.bars(fig, [(pcd, axs[i, :2], "1e9 kg/s"), (pcb, axs[i, 2:3], "1e9 kg/s")])
    ax = axs[3, 0]
    wl = TL["ANN"][1][k70] * 1e3
    wm = np.stack([t["ANN"][1][k70] for t in TM]) * 1e3
    m_, s_ = mmm_stats(wm)
    ax.plot(lat, wl, "C3", lw=2, label="legoESM")
    _band(ax, lat, m_, s_, "C0", f"CMIP6 mean ± 1 sd (N={len(mods_tem)})")
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlim(-90, 90)
    ax.set_ylim(-1.5, 1.5)                     # w* = .../cos(lat) grows without bound at the poles
    ax.set_title("annual w* at 70 hPa [mm/s] (axis cut at ±1.5)", fontsize=10)
    ax.legend(fontsize=8)
    mo = np.arange(1, 13)
    rec = {"set": sets["tem"]}
    for ax, k, pl_ in ((axs[3, 1], k70, 70), (axs[3, 2], k100, 100)):
        fl = np.array([flux(TL[m], k) for m in range(12)])
        fm = np.array([[flux(t[m], k) for m in range(12)] for t in TM])
        ok = np.isfinite(fm).all(1)
        ax.plot(mo, fl, "C3o-", lw=2, label="legoESM")
        _band(ax, mo, fm[ok].mean(0), fm[ok].std(0, ddof=1), "C0", f"CMIP6 mean ± 1 sd (N={int(ok.sum())})")
        ax.set_xticks(mo)
        ax.set_xticklabels("JFMAMJJASOND")
        ax.set_title(f"tropical upward mass flux at {pl_} hPa [1e9 kg/s]", fontsize=10)
        ax.legend(fontsize=8)
        rec[f"massflux_{pl_}hPa_annual_legoESM"] = float(np.nanmean(fl))
        rec[f"massflux_{pl_}hPa_annual_mmm"] = float(fm[ok].mean())
        rec[f"massflux_{pl_}hPa_annual_sd"] = float(fm[ok].mean(1).std(ddof=1))
        rec[f"massflux_{pl_}hPa_models_without_turnaround"] = [m for m, o in zip(mods_tem, ok) if not o]
    rec["wstar70_tropics_legoESM_mm_s"] = float(np.nanmean(wl[np.abs(lat) < 20]))
    rec["wstar70_tropics_mmm_mm_s"] = float(np.nanmean(m_[np.abs(lat) < 20]))
    MS["bdc"] = rec
    fig.suptitle(f"{R.name}: residual (Brewer-Dobson) circulation, {E.label}: TEM from MONTHLY means with the stationary-eddy heat flux only, "
                 f"for legoESM and every CMIP6 model alike (the stratosphere suite uses 5-day legoESM snapshots)\nCMIP6 {set_text(sets['tem'], 150)}", fontsize=10)
    fig.subplots_adjust(hspace=0.35)
    S["figures"].append(save(fig, out, "mmm_bdc.png"))

    # --- 3 polar caps
    Tg_l = masked(L["ta"], G)
    Tst = masked(C["ta"][1], G)
    Teg = None if Te is None else masked(Te, G)
    fig, axs2 = plt.subplots(2, 4, figsize=(18, 10.5), sharey=True)
    for ax, ax0, (hem, s, lab) in zip(axs2[1], axs2[0], ((1, "DJF", "60-90N winter (DJF)"), (1, "MAM", "60-90N spring (MAM)"),
                                                         (-1, "JJA", "60-90S winter (JJA)"), (-1, "SON", "60-90S spring (SON)"))):
        mos = {"DJF": [1, 2, 12], "MAM": [3, 4, 5], "JJA": [6, 7, 8], "SON": [9, 10, 11]}[s]
        lo, hi = (60, 90) if hem > 0 else (-90, -60)
        capm = lambda F: _cap(F[..., [m - 1 for m in mos], :, :].mean(-3), lat, lo, hi)
        bl = capm(Tg_l)
        bm = capm(Tst)                       # (n, plev)
        mu, sd = mmm_stats(bm)
        ax0.plot(bl, pk / 100.0, "C3o-", label="legoESM")
        ax0.plot(mu, pk / 100.0, "C0-", label=f"CMIP6 mean ± 1 sd (N={sets['ta']['n']})")
        ax0.fill_betweenx(pk / 100.0, mu - sd, mu + sd, color="C0", alpha=0.2, lw=0)
        ax.plot(bl - mu, pk / 100.0, "C3o-", label="legoESM - CMIP6 mean")
        ax.fill_betweenx(pk / 100.0, -sd, sd, color="C0", alpha=0.2, lw=0, label="±1 inter-model sd")
        if Teg is not None:
            bo = capm(Teg)
            ax0.plot(bo, pk / 100.0, "ks-", ms=3, label=f"ERA5 {E.year}")
            ax.plot(mu - bo, pk / 100.0, "k^--", ms=4, label=f"CMIP6 mean - ERA5 {E.year}")
        k50 = int(np.argmin(np.abs(pk - 5000.0)))
        hs = "N" if hem > 0 else "S"
        MS[f"polar_cap_T_50hPa_{hs}_{s}"] = {"legoESM": float(bl[k50]), "mmm": float(mu[k50]), "sd": float(sd[k50]),
                                            "era5": None if Teg is None else float(bo[k50])}
        vax(ax0)
        vax(ax)
        ax0.set_title(f"{lab}: T [K]")
        ax0.legend(fontsize=7)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlim(-25, 25)
        ax.set_title(lab)
        ax.set_xlabel("difference [K]")
        ax.legend(fontsize=7)
    fig.suptitle(f"{R.name}: polar-cap temperature, {E.label} (top: profiles; bottom: legoESM minus the CMIP6 mean, band ±1 inter-model sd)\n"
                 f"CMIP6 {set_text(sets['ta'], 150)}; levels with a below-ground latitude in the cap masked", fontsize=10)
    S["figures"].append(save(fig, out, "mmm_polar_cap.png"))

    # --- 4 stratospheric winds: QBO check and the zero-wind line at 60S / 60N (monthly)
    um_l = L["ua"]
    um_m, _ = mmm_stats(C["ua"][1])
    figw, axw = plt.subplots(3, 2, figsize=(13, 15))
    tr = np.abs(lat) <= 5
    sel = (pk <= 10000.0) & (pk >= 1000.0)
    for ax, (u, t) in zip(axw[0], ((um_l, "legoESM"), (um_m, f"CMIP6 mean (N={sets['ua']['n']})"))):
        q = u[:, sel][:, :, tr].mean(-1).T
        pc = ax.contourf(mo, pk[sel] / 100.0, q, levels=np.linspace(-30, 30, 25), cmap="RdBu_r", extend="both")
        ax.contour(mo, pk[sel] / 100.0, q, levels=[0], colors="k")
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_title(f"{t}: u 5S-5N [m/s] (QBO check)", fontsize=10)
        figw.colorbar(pc, ax=ax)
    for row, (hs, c), order, names in ((1, ("S", -60), [6, 7, 8, 9, 10, 11, 0, 1], ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb"]),
                                        (2, ("N", 60), [9, 10, 11, 0, 1, 2, 3, 4], ["Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"])):
        i60 = np.abs(lat - c) <= 2.5
        for ax, (u, t) in zip(axw[row], ((um_l, "legoESM"), (um_m, f"CMIP6 mean (N={sets['ua']['n']})"))):
            z = u[:, :, i60].mean(-1).T
            pc = ax.contourf(np.arange(len(order)), pk / 100.0, z[:, order], levels=np.linspace(-40, 80, 25), cmap="RdBu_r", extend="both")
            ax.contour(np.arange(len(order)), pk / 100.0, z[:, order], levels=[0], colors="k", linewidths=2)
            if ue is not None:
                ax.contour(np.arange(len(order)), pk / 100.0, ue[:, :, i60].mean(-1).T[:, order], levels=[0], colors="g", linewidths=2, linestyles="--")
            ax.set_xticks(np.arange(len(order)))
            ax.set_xticklabels(names)
            vax(ax, pmax=20000.0)
            ax.set_title(f"{t}: u at 60{hs} [m/s], zero line bold" + (f"; green dashed: ERA5 {E.year} zero line" if ue is not None else ""), fontsize=9)
            figw.colorbar(pc, ax=ax)
            for pl in (1000.0, 2000.0, 5000.0):
                k = int(np.argmin(np.abs(pk - pl)))
                MS[f"zero_wind_60{hs}_{int(pl / 100)}hPa_month_{'legoESM' if t == 'legoESM' else 'mmm'}"] = ss.zero_crossing_month(z[k, order], order)
    figw.suptitle(f"{R.name}: stratospheric winds from monthly means, {E.label}; CMIP6 {set_text(sets['ua'], 150)}\n"
                  "the suite's bottom row (10 hPa wind every 5 days) is left out: legoESM's daily wind output is at 850 hPa only", fontsize=10)
    figw.subplots_adjust(hspace=0.35)
    S["figures"].append(save(figw, out, "mmm_strat_winds.png"))

    # --- 5 cold point and 100 hPa water vapour, 10S-10N, from the standard levels on both sides
    eq = (lat >= -10) & (lat <= 10)
    tp_ = lambda T: _cap(T, lat, -10, 10)                       # (..., 12, plev)
    cpl = np.array([ss.cold_point(tp_(L["ta"])[m], pk) for m in range(12)])
    Tmods = C["ta"][1]
    cpm = np.array([[ss.cold_point(tp_(Tmods[n])[m], pk) for m in range(12)] for n in range(Tmods.shape[0])])
    k100 = int(np.argmin(np.abs(pk - 10000.0)))
    mods_q = C["hus"][0]
    to_mr = lambda q: q / (1.0 - q)                              # CMIP6 specific humidity -> mixing ratio (legoESM q_v), as the suite does for ERA5
    hl = tp_(L["hus"])[:, k100] * ss.PPMV_PER_KGKG_H2O
    hm = tp_(to_mr(C["hus"][1]))[:, :, k100] * ss.PPMV_PER_KGKG_H2O
    cpe = ss.era5_cold_point(pathlib.Path(args.era5_1979) / "ta_mon_1979.nc") if E.year == 1979 else None
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, yl, ym, t in ((axs[0], cpl[:, 0], cpm[..., 0], "Cold-point temperature 10S-10N [K]"),
                          (axs[1], cpl[:, 1] / 100, cpm[..., 1] / 100, "Cold-point pressure [hPa]"),
                          (axs[2], hl, hm, "H2O at 100 hPa, 10S-10N [ppmv]")):
        for y in ym:
            ax.plot(mo, y, color="0.75", lw=0.6)
        _band(ax, mo, ym.mean(0), ym.std(0, ddof=1), "C0", f"CMIP6 mean ± 1 sd (N={ym.shape[0]})")
        ax.plot(mo, yl, "C3o-", lw=2, label="legoESM (same levels)")
        ax.set_title(t, fontsize=10)
        ax.set_xticks(mo)
        ax.set_xticklabels("JFMAMJJASOND")
    if cpe is not None:
        axs[0].plot(mo, cpe[:, 0], "ks--", ms=3, label="ERA5 1979 (37 levels)")
        axs[1].plot(mo, cpe[:, 1] / 100, "ks--", ms=3, label="ERA5 1979")
    axs[1].invert_yaxis()
    for a in axs:
        a.legend(fontsize=7)
    MS["cold_point"] = {"set_T": sets["ta"], "set_q": sets["hus"], "T_legoESM": float(cpl[:, 0].mean()), "T_mmm": float(cpm[..., 0].mean()),
                        "T_sd": float(cpm[..., 0].mean(1).std(ddof=1)), "p_hPa_legoESM": float(cpl[:, 1].mean() / 100), "p_hPa_mmm": float(cpm[..., 1].mean() / 100),
                        "h2o100_legoESM": float(hl.mean()), "h2o100_mmm": float(hm.mean()), "h2o100_sd": float(hm.mean(1).std(ddof=1)),
                        "T_era5_37lev": None if cpe is None else float(cpe[:, 0].mean())}
    fig.suptitle(f"{R.name}: tropical cold point and entry water vapour, {E.label}; both sides from monthly zonal means on the standard levels "
                 f"(150, 100, 70, 50 hPa near the tropopause; the stratosphere suite uses legoESM's model levels), parabolic refinement in ln p\n"
                 f"T: CMIP6 {set_text(sets['ta'], 150)}; H2O: {set_text(sets['hus'], 150)}; grey lines single models", fontsize=9)
    fig.subplots_adjust(top=0.78)
    S["figures"].append(save(fig, out, "mmm_cold_point.png"))

    # --- 6 UTLS 400-30 hPa: T, u, N2 with the WMO tropopause of the zonal-mean profiles
    sl = (pk <= 40000.0) & (pk >= 3000.0)

    def n2(Tz):
        th = Tz * (constants.p_ref / pk[:, None]) ** constants.kappa
        return -(constants.g ** 2 * pk[:, None]) / (constants.R_d * Tz * th) * np.gradient(th, pk, axis=0)
    trop_l = lambda T2: np.array([ss.wmo_tropopause(T2[:, i], pk) for i in range(lat.size)])
    fig, axs = plt.subplots(6, 3, figsize=(17, 26))
    tpr = {}
    for i, s in enumerate(("DJF", "JJA")):
        Tl_s = season(L["ta"], s)
        Tm_s = np.stack([season(x, s) for x in C["ta"][1]])
        Tmm, _ = mmm_stats(Tm_s)
        ul_s, um_s = season(L["ua"], s), mmm_stats(np.stack([season(x, s) for x in C["ua"][1]]))[0]
        Nl, Nm = n2(Tl_s) * 1e4, mmm_stats(np.stack([n2(x) for x in Tm_s]))[0] * 1e4
        tl = trop_l(Tl_s)
        tm_each = np.stack([trop_l(x) for x in Tm_s])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tmm = np.nanmean(tm_each, 0)
        tpr[s] = (tl, tmm)
        for j, (nm, a, b, key) in enumerate((("T [K]", Tl_s, Tmm, "mmm_utls_T"), ("u [m/s]", ul_s, um_s, "mmm_utls_u"), ("N² [1e-4 s-2]", Nl, Nm, "mmm_utls_N2"))):
            fsc, lev = FS.get(key), FS.data_levels(key)
            FS.record(key, [a[sl], b[sl]], [(a - b)[sl]])
            for jc, (f, t, tt) in enumerate(((a, "legoESM", tl), (b, f"CMIP6 mean (N={sets['ta']['n'] if j != 1 else sets['ua']['n']})", tmm))):
                ax = axs[3 * i + j, jc]
                pcd = ax.contourf(lat, pk[sl] / 100.0, f[sl], levels=lev, cmap=fsc.cmap, extend="both")
                ax.plot(lat, tt / 100.0, "w-", lw=2)
                ax.set_yscale("log")
                ax.set_ylim(400, 30)
                ax.set_title(f"{s} {t} {nm}", fontsize=10)
            ax = axs[3 * i + j, 2]
            pcb = ax.contourf(lat, pk[sl] / 100.0, (a - b)[sl], levels=FS.bias_levels(key), cmap=fsc.bcmap, extend="both")
            ax.plot(lat, tl / 100.0, "k-", lw=1.5)
            ax.plot(lat, tmm / 100.0, "k--", lw=1.5)
            ax.set_yscale("log")
            ax.set_ylim(400, 30)
            ax.set_title(f"{s} legoESM - CMIP6 mean {nm}\ntropopause solid legoESM, dashed CMIP6 mean", fontsize=9)
            FS.bars(fig, [(pcd, axs[3 * i + j, :2], None), (pcb, axs[3 * i + j, 2:3], None)])
    for a in axs[:, 0]:
        a.set_ylabel("hPa")
    trop = np.abs(lat) <= 20
    MS["utls"] = {"set": sets["ta"], **{f"tropopause_hPa_tropics_{s}_{w}": float(np.nanmean(v[trop]) / 100) for s, (tl, tmm) in tpr.items()
                                       for w, v in (("legoESM", tl), ("mmm", tmm))}}
    fig.suptitle(f"{R.name}: upper troposphere / lower stratosphere (400-30 hPa), {E.label}; WMO tropopause of the zonal-mean seasonal profiles "
                 f"on both sides (the suite: per column for legoESM)\nCMIP6 {set_text(sets['ta'], 150)}", fontsize=10)
    fig.subplots_adjust(hspace=0.4)
    S["figures"].append(save(fig, out, "mmm_utls.png"))

    # --- 7 tape recorder: 10S-10N water vapour anomaly 100-10 hPa, linear trend removed (suite's method)
    tsel = (pk <= 10000.0) & (pk >= 1000.0)
    Pt = pk[tsel]

    def tape(Q):
        tr_ = _cap(Q[:, tsel], lat, -10, 10) * ss.PPMV_PER_KGKG_H2O
        x = np.arange(12.0)
        slope = np.polyfit(x, tr_, 1)[0]
        tr_ = tr_ - np.outer(x - x.mean(), slope)
        return tr_ - tr_.mean(0), 12 * slope
    al, dl_ = tape(L["hus"])
    am_all = [tape(to_mr(q)) for q in C["hus"][1]]
    am = np.mean([a for a, _ in am_all], 0)
    fig, axs = plt.subplots(1, 4, figsize=(21, 4.8))
    for ax, (a, t) in zip(axs[:2], ((al, "legoESM"), (am, f"mean of {len(am_all)} CMIP6 models' anomalies"))):
        pc = ax.contourf(mo, Pt / 100.0, a.T, levels=np.linspace(-1.5, 1.5, 13), cmap="BrBG", extend="both")
        vax(ax, pmax=10000.0, pmin=1000.0)
        ax.set_title(f"{t}: H2O anomaly 10S-10N [ppmv]", fontsize=10)
        fig.colorbar(pc, ax=ax)
    for ax, j, lab in ((axs[2], 0, "normalised amplitude"), (axs[3], 1, "phase lag [months]")):
        def amp_lag(a):
            amp, ph = ss.annual_harmonic(a + 0.0, axis=0)
            km = int(np.argmax(amp))
            z = (ss.logp_height(Pt) - ss.logp_height(Pt[km])) / 1e3
            return z, (amp / amp[km], (ph - ph[km] + 6.0) % 12.0 - 6.0)[j]
        for a, _ in am_all:
            z, y = amp_lag(a)
            ax.plot(y, z, color="0.75", lw=0.6)
        z, y = amp_lag(al)
        ax.plot(y, z, "C3o-", lw=2, label="legoESM")
        ax.set_xlabel(lab)
        ax.set_ylabel("km above level of maximum amplitude")
        ax.legend(fontsize=8)
    axs[2].set_title("amplitude decay (grey: single CMIP6 models)", fontsize=10)
    axs[3].set_title("phase lag (grey: single CMIP6 models)", fontsize=10)
    MS["tape"] = {"set": sets["hus"], "drift_ppmv_per_year_legoESM": dict(zip([f"{int(x / 100)}hPa" for x in Pt], dl_.round(3).tolist())),
                  "drift_ppmv_per_year_mmm": dict(zip([f"{int(x / 100)}hPa" for x in Pt], np.mean([d for _, d in am_all], 0).round(3).tolist()))}
    fig.suptitle(f"{R.name}: water-vapour tape recorder, {E.label}, monthly means on the standard levels 100-10 hPa, linear trend removed; "
                 f"CMIP6 {set_text(sets['hus'], 150)}", fontsize=10)
    fig.subplots_adjust(top=0.82)
    S["figures"].append(save(fig, out, "mmm_tape_recorder.png"))

    # --- 8 upper-tropospheric moisture split against the CMIP6 mean (suite's split, CMIP6 mean as the reference)
    Pq = (pk >= 7000.0) & (pk <= 50000.0)
    mods_qt = E.ok("zm_hus", "zm_ta")
    qst = to_mr(E.stack("zm_hus", mods_qt)[:, :, keep][:, :, Pq]).mean(1)
    tst = E.stack("zm_ta", mods_qt)[:, :, keep][:, :, Pq].mean(1)
    qmm, tmm2 = mmm_stats(qst)[0], mmm_stats(tst)[0]
    ql, tl2 = L["hus"][:, Pq].mean(0), L["ta"][:, Pq].mean(0)
    tot, tpart, rpart = ss.moisture_split(ql, qmm, tl2, tmm2, pk[Pq])
    bands = (("10S-10N", -10, 10), ("10-30N", 10, 30), ("10-30S", -30, -10), ("30-60N", 30, 60), ("30-60S", -60, -30))
    fig, axs2 = plt.subplots(2, len(bands), figsize=(4.2 * len(bands), 10), sharey=True)
    resq = {}
    for ax, ax0, (name, lo, hi) in zip(axs2[1], axs2[0], bands):
        bm = lambda x: _cap(x, lat, lo, hi)
        ax0.plot(bm(ql) * ss.PPMV_PER_KGKG_H2O, pk[Pq] / 100, "C3o-", label="legoESM")
        ax0.plot(bm(qmm) * ss.PPMV_PER_KGKG_H2O, pk[Pq] / 100, "C0s-", ms=3, label=f"CMIP6 mean (N={len(mods_qt)})")
        for x in qst:
            ax0.plot(bm(x) * ss.PPMV_PER_KGKG_H2O, pk[Pq] / 100, color="0.8", lw=0.5)
        ax0.set_xscale("log")
        ax0.set_yscale("log")
        ax0.set_ylim(500, 70)
        ax0.set_title(f"{name}: H2O [ppmv]")
        ax.plot(bm(tot), pk[Pq] / 100, "k-o", label="total ln(q/q_CMIP6)")
        ax.plot(bm(tpart), pk[Pq] / 100, "r-s", label="temperature part")
        ax.plot(bm(rpart), pk[Pq] / 100, "b-^", label="relative-humidity part")
        ax.axvline(0, color="0.5", lw=0.6)
        ax.set_yscale("log")
        ax.set_ylim(500, 70)
        ax.set_title(name)
        ax.set_xlabel("percent (100 x ln ratio)")
        resq[name] = {f"{int(x / 100)}hPa": [float(a), float(b), float(c)] for x, a, b, c in zip(pk[Pq], bm(tot), bm(tpart), bm(rpart))}
    axs2[1, 0].legend(fontsize=8)
    axs2[0, 0].legend(fontsize=8)
    MS["ut_moisture_split"] = {"set": E.note(mods_qt), "total_T_RH_pct": resq}
    fig.suptitle(f"{R.name}: annual upper-tropospheric water vapour of legoESM against the CMIP6 mean, {E.label}, split into temperature and "
                 f"relative-humidity parts (saturation over ice); CMIP6 {set_text(E.note(mods_qt), 150)}; grey lines single models", fontsize=10)
    S["figures"].append(save(fig, out, "mmm_ut_moisture_split.png"))

    # --- 9 heat-flux scatter (Eyring Fig. 3) with the stationary-eddy flux of the monthly means
    k100 = int(np.argmin(np.abs(pk - 10000.0)))
    k50 = int(np.argmin(np.abs(pk - 5000.0)))

    def hf(vT, T):
        return {"NH": (float(np.mean([_cap(vT[m, k100], lat, 40, 80) for m in (0, 1)])), float(np.mean([_cap(T[m, k50], lat, 60, 90) for m in (1, 2)]))),
                "SH": (float(np.mean([_cap(vT[m, k100], lat, -80, -40) for m in (6, 7)])), float(np.mean([_cap(T[m, k50], lat, -90, -60) for m in (7, 8)])))}
    hl_ = hf(L["vT"], L["ta"])
    hm_ = {m: hf(TEMst["vT"][n], TEMst["ta"][n]) for n, m in enumerate(mods_tem)}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    for ax, h, lab in ((axs[0], "NH", "NH: [v*T*] 100 hPa 40-80N (Jan-Feb) vs T 50 hPa 60-90N (Feb-Mar)"),
                       (axs[1], "SH", "SH: [v*T*] 100 hPa 40-80S (Jul-Aug) vs T 50 hPa 60-90S (Aug-Sep)")):
        x = np.array([v[h][0] for v in hm_.values()])
        y = np.array([v[h][1] for v in hm_.values()])
        ax.plot(x, y, "o", color="0.55", label=f"CMIP6 models (N={len(x)})")
        ax.plot(x.mean(), y.mean(), "D", color="C0", ms=9, mec="k", label="CMIP6 mean")
        ax.plot(*hl_[h], "r*", ms=16, mec="k", label="legoESM")
        ax.set_xlabel("stationary-eddy heat flux of monthly means [K m/s]")
        ax.set_ylabel("polar cap T [K]")
        ax.set_title(lab, fontsize=9)
        ax.legend(fontsize=8)
    MS["heatflux"] = {"set": sets["tem"], "legoESM": hl_, "models": hm_}
    fig.suptitle(f"{R.name}: wave forcing vs polar temperature (after Eyring et al. 2006, Fig. 3), {E.label}; monthly-mean (stationary) eddy heat "
                 "flux only, on both sides: the suite's transient flux needs daily v and T at 100 hPa, which legoESM writes only at 850 hPa\n"
                 f"CMIP6 {set_text(sets['tem'], 150)}", fontsize=9)
    fig.subplots_adjust(top=0.82)
    S["figures"].append(save(fig, out, "mmm_heatflux_scatter.png"))


# ------------------------------------- CMIP6 multi-model mean: RMSE portrait ----
# Relative RMS error per model and field (area-weighted RMS of the annual-mean error against the observation,
# divided by the median over the ranked CMIP6 models, i.e. those with all 8 scored fields), the scorer's statistic
# (cmip6_ensemble_bias.ensemble_stats / area_rms, one cell set per field) on this page's 2.5 deg grid.
PORTRAIT_SCORED = ["albedo", "rsut", "rlut", "clt", "tas", "prw", "evspsbl", "pr"]
PORTRAIT_EXTRA = ["psl", "rsds", "rlds", "hfss", "hfls", "swcre", "lwcre", "ua250", "zg500"]


def portrait_fields(R, args, E, name):
    """(legoESM annual field, CMIP6 models, (n, lat, lon) annual stack, reference, reference label) or None."""
    ann = SEASONS["ANN"]
    bm = cme.bm
    if name == "albedo":
        mods = E.ok("mon_rsut", "mon_rsdt")
        lego = bm._toa_albedo(R.mon("rsut").mean(0), R.mon("rsdt").mean(0))[0]
        st = np.stack([bm._toa_albedo(E.get(m, "mon_rsut").mean(0), E.get(m, "mon_rsdt").mean(0))[0] for m in mods])
        ref = bm._ref_clim("albedo", ann, R.lat, R.lon, bm.SPEC["albedo"][0])
        return lego, mods, st, ref, bm.SPEC["albedo"][1]
    if name in bm.SPEC and name in MMM_Q:                     # scorer variables + ERA5 surface radiation / sensible heat
        sc = bm._DISPLAY_SCALE.get(name, 1.0)
        mods = E.ok(f"mon_{name}")
        ref = bm._ref_clim(name, ann, R.lat, R.lon, bm.SPEC[name][0])
        if ref is None:
            return None
        return R.mon(name).mean(0) * sc, mods, E.stack(f"mon_{name}", mods).mean(1) * sc, ref * sc, bm.SPEC[name][1]
    if name == "hfls":
        mods = E.ok("mon_hfls")
        ref = rb._ref_clim("hfls", ann, R.lat, R.lon, src=rb.ERA5_BB)
        return None if ref is None else (R.mon("hfls").mean(0), mods, E.stack("mon_hfls", mods).mean(1), ref, "ERA5")
    if name in ("swcre", "lwcre", "psl"):
        o, olab = mmm_obs(R, args, name, ann, E.year)
        if o is None:
            return None
        mods = E.ok(*MMM_Q[name][0])
        return lego_q(R, name).mean(0), mods, _mmm_q(E, name, mods).mean(1), o, olab
    if name in ("ua250", "zg500"):
        var, plev, fn, ev, sc = {"ua250": ("ua", 25000.0, "ua_mon", "u", 1.0), "zg500": ("zg", 50000.0, "z_mon", "z", 1.0 / constants.g)}[name]
        root = args.era5_1979 if E.year == 1979 else f"{args.era5_years}/{E.year}"
        e = era5_1979(R, f"{fn}_{E.year}.nc", ev, sc, plev=plev, root=root)
        if e is None:
            return None
        mods = E.ok(f"lev_{name}")
        return R.mon(var, plev=plev).mean(0), mods, E.stack(f"lev_{name}", mods).mean(1), e.mean(0), f"ERA5 {E.year}"
    raise ValueError(f"unknown portrait field {name!r}")


def relative_rmse(lego, ref, stack, lat):
    """(legoESM RMS, [model RMS]) over the one cell set where all carry a value (the scorer's rule)."""
    st = cme.ensemble_stats(lego, ref, stack)
    v = st["valid"]
    return cme.area_rms(st["b_lego"], lat, v), [cme.area_rms(np.nan_to_num(b), lat, v) for b in st["b_mod"]]


def mmm_metrics(R, args, E, out, S, M):
    """Annual-mean relative RMS errors (the score's statistic, kept as a check) and the Gleckler portrait."""
    cols, rms, refl, lego = [], {}, {}, {}
    for nm in PORTRAIT_SCORED + PORTRAIT_EXTRA:
        got = portrait_fields(R, args, E, nm)
        if got is None:
            warn(f"portrait: no reference for {nm}")
            continue
        lf, mods, st, ref, olab = got
        lr, mr = relative_rmse(lf, ref, st, R.lat)
        cols.append(nm)
        rms[nm] = dict(zip(mods, mr))
        lego[nm] = lr
        refl[nm] = olab
    models = sorted({m for nm in cols for m in rms[nm]})
    full = [m for m in models if all(m in rms[nm] for nm in PORTRAIT_SCORED)]
    # normalise every column by the median over the RANKED models (those with all 8 scored fields), the
    # project score's rule, so the bracketed 8-field means are that score on this page's grid
    med = {nm: float(np.median([rms[nm][m] for m in full if m in rms[nm]])) for nm in cols}
    score = {m: float(np.mean([rms[nm][m] / med[nm] for nm in PORTRAIT_SCORED])) for m in full}
    lego_score = float(np.mean([lego[nm] / med[nm] for nm in PORTRAIT_SCORED]))
    order = sorted(full, key=lambda m: score[m]) + sorted(m for m in models if m not in full)
    rows = ["legoESM"] + order
    A = np.full((len(rows), len(cols)), np.nan)
    for j, nm in enumerate(cols):
        A[0, j] = lego[nm] / med[nm]
        for i, m in enumerate(order, 1):
            if m in rms[nm]:
                A[i, j] = rms[nm][m] / med[nm]
    M["metrics"] = {"columns": cols, "references": refl, "median_rms": med, "legoESM_rms": lego,
                    "legoESM_ratio": dict(zip(cols, A[0].round(4).tolist())), "score8_legoESM": lego_score,
                    "score8_models": score, "n_score8": len(full), "set_score8": E.note(full),
                    "n_per_column": {nm: len(rms[nm]) for nm in cols},
                    "rms_models": {nm: {m: round(x, 6) for m, x in rms[nm].items()} for nm in cols}}
    # the figure is the Gleckler portrait below (user 30 Nov); these annual-mean ratios stay as the check
    # that this page's statistics reproduce the project's 8-variable score
    mmm_gleckler(R, args, E, out, S, M)


# ------------------------------------------------- Gleckler et al. (2008) portrait ----
# Relative error E' = (E - median_models E) / median_models E, E = space-time RMS error of the 12 monthly means of
# the window year against the reference, area weighted, all months and grid points together, global; rows =
# fields, columns = legoESM, the multi-model mean and median fields, then each CMIP6 model alphabetically.
GLECKLER_FIELDS = ["albedo", "rsut", "rlut", "swcre", "lwcre", "clt", "rsds", "rlds", "hfss", "hfls", "pr", "evspsbl",
                   "prw", "tas", "psl", "ua850", "ua250", "ua200", "ta850", "ta200", "zg500", "hus850"]
GLECKLER_LEVEL = {"ua850": ("ua", 85000.0, "ua_mon", "u", 1.0), "ua250": ("ua", 25000.0, "ua_mon", "u", 1.0),
                  "ua200": ("ua", 20000.0, "ua_mon", "u", 1.0), "ta850": ("ta", 85000.0, "ta_mon", "t", 1.0),
                  "ta200": ("ta", 20000.0, "ta_mon", "t", 1.0), "zg500": ("zg", 50000.0, "z_mon", "z", 1.0 / constants.g),
                  "hus850": ("hus", 85000.0, "hus_mon", "q", 1.0)}


def spacetime_rmse(f, ref, valid, lat):
    """Area-weighted RMS over all (month, cell) pairs where ``valid``; f, ref, valid (12, lat, lon)."""
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[None, :, None], f.shape)
    w = np.where(valid, w, 0.0)
    return float(np.sqrt(np.sum(np.where(valid, (f - ref) ** 2, 0.0) * w) / np.sum(w)))


def gleckler_relative(lego, ref, stack, lat):
    """E' for legoESM, the mean-model field, the median-model field and each model, over ONE (month, cell) set where
    legoESM, the reference and every model carry a value; the normaliser is the median E of the models."""
    stack = np.asarray(stack, float)
    valid = np.isfinite(lego) & np.isfinite(ref) & np.isfinite(stack).all(axis=0)
    e_mod = np.array([spacetime_rmse(x, ref, valid, lat) for x in stack])
    med = float(np.median(e_mod))
    e = {"legoESM": spacetime_rmse(lego, ref, valid, lat), "mean": spacetime_rmse(stack.mean(0), ref, valid, lat),
         "median": spacetime_rmse(np.median(stack, axis=0), ref, valid, lat)}
    rel = {k: (v - med) / med for k, v in e.items()}
    return e, rel, (e_mod - med) / med, med, float(valid.mean())


def gleckler_fields(R, args, E, name):
    """(legoESM (12, lat, lon), models, (n, 12, lat, lon), [(reference (12, lat, lon), label), ...]) or None."""
    bm = cme.bm
    mo = list(range(1, 13))
    Y = E.year
    root = args.era5_1979 if Y == 1979 else f"{args.era5_years}/{Y}"
    if name == "albedo":
        mods = E.ok("mon_rsut", "mon_rsdt")
        lego = bm._toa_albedo(R.mon("rsut"), R.mon("rsdt"))[0]
        st = np.stack([bm._toa_albedo(E.get(m, "mon_rsut"), E.get(m, "mon_rsdt"))[0] for m in mods])
        ref = np.stack([bm._ref_clim("albedo", [m], R.lat, R.lon, bm.SPEC["albedo"][0]) for m in mo])
        return lego, mods, st, [(ref, bm.SPEC["albedo"][1] + " climatology")]
    if name in GLECKLER_LEVEL:
        var, plev, fn, ev, sc = GLECKLER_LEVEL[name]
        e = era5_1979(R, f"{fn}_{Y}.nc", ev, sc, plev=plev, root=root)
        if e is None:
            return None
        mods = E.ok(f"lev_{name}")
        return R.mon(var, plev=plev), mods, E.stack(f"lev_{name}", mods), [(e, f"ERA5 {Y}")]
    if name in ("rsut", "rlut", "clt", "tas", "prw", "evspsbl", "pr", "rsds", "rlds", "hfss"):
        sc = bm._DISPLAY_SCALE.get(name, 1.0)
        refs = [(np.stack([bm._ref_clim(name, [m], R.lat, R.lon, bm.SPEC[name][0]) for m in mo]) * sc, bm.SPEC[name][1] + " climatology (whole record from 1979)")]
        if name == "clt":                      # second reference the suite already uses: ERA5 of the same year
            alt = [ref_clim("clt", R, args.era5, [m], first_year=year_span(Y)[0], last_year=year_span(Y)[1]) for m in mo]
            if all(a is not None for a in alt):
                alt = np.stack(alt)
                refs.append((alt * 100.0 if np.nanmax(alt) <= 1.5 else alt, f"ERA5 {Y}"))
        mods = E.ok(f"mon_{name}")
        return R.mon(name) * sc, mods, E.stack(f"mon_{name}", mods) * sc, refs
    if name == "hfls":
        mods = E.ok("mon_hfls")
        ref = np.stack([rb._ref_clim("hfls", [m], R.lat, R.lon, src=rb.ERA5_BB) for m in mo])
        return R.mon("hfls"), mods, E.stack("mon_hfls", mods), [(ref, "ERA5 climatology (whole record from 1979)")]
    if name in ("swcre", "lwcre", "psl"):
        ob = [mmm_obs(R, args, name, [m], Y) for m in mo]
        if any(o is None for o, _ in ob):
            return None
        mods = E.ok(*MMM_Q[name][0])
        return lego_q(R, name), mods, _mmm_q(E, name, mods), [(np.stack([o for o, _ in ob]), ob[0][1])]
    raise ValueError(f"unknown Gleckler field {name!r}")


def mmm_gleckler(R, args, E, out, S, M):
    plt = _plt()
    from matplotlib.colors import Normalize
    from matplotlib.patches import Polygon, Rectangle
    rows, res = [], {}
    for nm in GLECKLER_FIELDS:
        got = gleckler_fields(R, args, E, nm)
        if got is None:
            warn(f"Gleckler: no {E.year} reference for {nm}")
            continue
        lego, mods, st, refs = got
        r = {"models": mods, "set": E.note(mods), "refs": []}
        for ref, lab in refs:
            e, rel, rel_mod, med, frac = gleckler_relative(lego, ref, st, R.lat)
            r["refs"].append({"label": lab, "E": e, "rel": rel, "rel_models": dict(zip(mods, rel_mod.round(4).tolist())),
                              "median_E": med, "valid_fraction": frac})
        rows.append(nm)
        res[nm] = r
    allm = sorted({m for nm in rows for m in res[nm]["models"]}, key=str.lower)
    cols = ["legoESM", "mean", "median"] + allm
    norm = Normalize(-0.5, 0.5)
    cmap = plt.get_cmap("RdBu_r")
    fig, ax = plt.subplots(figsize=(3.0 + 0.27 * len(cols), 2.2 + 0.3 * len(rows)))
    for i, nm in enumerate(rows):
        r = res[nm]
        for j, c in enumerate(cols):
            vals = []
            for k, rr in enumerate(r["refs"]):
                vals.append(rr["rel"].get(c) if c in ("legoESM", "mean", "median") else rr["rel_models"].get(c))
            x0, y0 = j, i
            if all(v is None for v in vals):
                ax.add_patch(Rectangle((x0, y0), 1, 1, fc="0.82", ec="white", lw=0.5))
                continue
            if len(vals) == 1:
                ax.add_patch(Rectangle((x0, y0), 1, 1, fc=cmap(norm(vals[0])), ec="white", lw=0.5))
            else:                              # upper-left triangle primary, lower-right alternate (y axis inverted)
                ax.add_patch(Polygon([(x0, y0), (x0 + 1, y0), (x0, y0 + 1)], fc=cmap(norm(vals[0])), ec="white", lw=0.5))
                ax.add_patch(Polygon([(x0 + 1, y0), (x0 + 1, y0 + 1), (x0, y0 + 1)], fc=cmap(norm(vals[1])), ec="white", lw=0.5))
            if c == "legoESM":
                ax.text(x0 + 0.5, y0 + 0.5, "/".join(f"{v:+.2f}" for v in vals), ha="center", va="center", fontsize=5.5)
    ax.add_patch(Rectangle((0, 0), 1, len(rows), fill=False, ec="k", lw=2.2))
    ax.axvline(3, color="k", lw=1.2)
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    lab = {"albedo": "TOA albedo", "swcre": "SW CRE", "lwcre": "LW CRE"}
    ax.set_yticks(np.arange(len(rows)) + 0.5, [f"{lab.get(n, n)} (N={res[n]['set']['n']})" for n in rows], fontsize=7)
    ax.set_xticks(np.arange(len(cols)) + 0.5, ["legoESM", "mean model", "median model"] + allm, rotation=90, fontsize=7)
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.tick_params(length=0)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=ax, shrink=0.6, extend="both", label="relative error E' = (E - median E of the CMIP6 models) / median E")
    alt = [n for n in rows if len(res[n]["refs"]) > 1]
    ax.set_title(f"{R.name}: portrait of relative errors after Gleckler, Taylor and Doutriaux (2008), {E.label}\n"
                 "E = area-weighted space-time RMS error of the 12 monthly means against the reference, global; blue better than the typical model; "
                 "grey = not published" + (f"; split cells ({', '.join(alt)}): upper-left " + res[alt[0]]["refs"][0]["label"]
                                            + ", lower-right " + res[alt[0]]["refs"][1]["label"] if alt else ""), fontsize=8)
    M["gleckler"] = {"rows": rows, "columns": cols, "fields": res}
    S.setdefault("figures", []).append(save(fig, out, "mmm_gleckler.png"))


def sec_mmm(R, args, out, S):
    if not args.cmip6_cache:
        raise SystemExit("section mmm needs --cmip6-cache (cmip6_ensemble_bias.py --build-cache output)")
    E = Ensemble(args.cmip6_cache, R)
    M = S.setdefault("mmm", {})
    M.update({"window": E.label, "year": E.year, "fixed_set": E.fixed, "cache": str(E.dir)})
    parts = [p.strip() for p in args.mmm_parts.split(",") if p.strip()]
    for part in parts:
        print(f"   mmm {part}", flush=True)
        globals()[f"mmm_{part}"](R, args, E, out, S, M)


MMM_PARTS = ["metrics", "global", "maps", "seasonal", "zonal", "sections", "taylor", "daily", "strat"]


def write_summary(out, S, R):
    json.dump(S, open(out / "summary.json", "w"), indent=1, default=float)
    lines = [f"# AMIP validation summary: {R.name}", ""]
    for k, v in S.items():
        if k in ("figures", "taylor", "mmm"):
            continue
        lines.append(f"- {k}: {v:.4g}" if isinstance(v, float) else f"- {k}: {v}")
    if "taylor" in S:
        lines += ["", "| field | reference | r | sd ratio | centred RMSE |", "|---|---|---|---|---|"]
        for k, r in S["taylor"].items():
            c, s, e = r["legoESM"]
            lines.append(f"| {k} | {r['ref']} | {c:.3f} | {s:.3f} | {e:.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory (contains cmor/, timeseries.npz, checkpoints)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--era5", default=rb.ERA5, help="ClimateEval ERA5 monthly tree")
    ap.add_argument("--era5-1979", dest="era5_1979", default=ERA5_1979, help="staged ERA5 1979 files")
    ap.add_argument("--ceres", default=rb.CERES)
    ap.add_argument("--gpcp", default=rb.GPCP if hasattr(rb, "GPCP") else "/work/bd1179/b309141/climateeval_input/observation_GPCP/mon")
    ap.add_argument("--cmip6-root", dest="cmip6_root", default=cme.CMIP6_AMIP)
    ap.add_argument("--spinup-days", dest="spinup_days", type=int, default=30)
    ap.add_argument("--spectral-nmax", dest="spectral_nmax", type=int, default=106)
    ap.add_argument("--cmip6-cache", dest="cmip6_cache", default=None,
                    help="section mmm: CMIP6 per-model cache of the run's window (cmip6_ensemble_bias.py --build-cache)")
    ap.add_argument("--mmm-parts", dest="mmm_parts", default=",".join(MMM_PARTS),
                    help=f"section mmm: which figure groups ({','.join(MMM_PARTS)})")
    ap.add_argument("--era5-years", dest="era5_years", default=ERA5_YEARS,
                    help="section mmm: staged ERA5 <year>/<v>_mon_<year>.nc for years other than 1979")
    ap.add_argument("--strict-ref", dest="strict_ref", action="store_true",
                    help="with --ref-year other than 1979: ERA5 of that year / window as the reference of every panel "
                         "(below-ground mask, ERA5 radiation / precipitation / surface fluxes as main reference)")
    ap.add_argument("--ref-year", dest="ref_year", default="1979",
                    help="ERA5 / CMIP6 reference year (YYYY) or window (YYYY-YYYY) of the standard sections; default 1979. "
                         "Other tags read the ClimateEval tree over those years and --era5-years/<tag>/; unstaged files are left out")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    secs = [s.strip() for s in args.sections.split(",") if s.strip()]
    bad = [s for s in secs if s not in SECTIONS + OPTIONAL_SECTIONS]
    if bad:
        raise SystemExit(f"unknown section(s) {bad}; choose from {SECTIONS + OPTIONAL_SECTIONS}")
    badp = [p for p in args.mmm_parts.split(",") if p.strip() and p.strip() not in MMM_PARTS]
    if badp:
        raise SystemExit(f"unknown mmm part(s) {badp}; choose from {MMM_PARTS}")
    out = pathlib.Path(args.out)
    (out / "png").mkdir(parents=True, exist_ok=True)
    R = Run(args.run)
    S = {"run": str(R.dir), "sections": secs}
    if ref_tag(args) != "1979":
        S["reference_year"] = ref_tag(args)
    set_strict(args)
    if args.strict_ref:
        S["strict_reference"] = True
    if (out / "summary.json").exists():
        old = json.load(open(out / "summary.json"))
        if old.get("run") == S["run"]:
            old.update(S)
            S = old
            S["figures"] = [f for f in S.get("figures", []) if pathlib.Path(f).exists()]
            S.pop("daily_energy_residual_mean_Wm2", None)
    for s in secs:
        print(f"== {s}", flush=True)
        try:
            globals()[f"sec_{s}"](R, args, out, S)
            S.get("failed_sections", {}).pop(s, None)     # a rerun that succeeds clears an old failure
            if S.get("failed_sections") == {}:
                S.pop("failed_sections")
        except Exception as e:          # one failed section must not lose the rest
            warn(f"section {s} failed: {type(e).__name__}: {e}")
            S.setdefault("failed_sections", {})[s] = f"{type(e).__name__}: {e}"
        S["figures"] = sorted(set(S.get("figures", [])))
        write_summary(out, S, R)
    write_arrays(out, R.name)
    print(json.dumps({k: v for k, v in S.items() if k not in ("figures", "taylor", "mmm")}, indent=1, default=float))


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
