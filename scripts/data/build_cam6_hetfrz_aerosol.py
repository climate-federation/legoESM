"""Build the CNT freezing aerosol npz (``hetfrz_aerosol_file``) for ``cirrus_mixed_phase_standin="cam6_hetfrz"``.

Two sources.  ``--cam-h0 GLOB``: twelve monthly history files (h0) of one year of the original CAM6 with MAM4.
The 14 constituents outside droplets are its monthly means; HETFRZ_IMMERSED_FIELDS, the soot, fine-dust and
coarse-dust particles inside droplets per kg of CLOUDY air, are the monthly means of the numbers its own freezing
routine used (bc_c1_num, dst_c1_num, dst_c3_num [#/cm3], grid mean) over air density and stratiform cloud cover.
The history has no AST, the cover the freezing routine and the microphysics see; CLOUD - CONCLD equals it except where
CAM cut stratiform + convective cloud at 1.  Limits of the monthly quotient: it misses that dust plumes and clouds
coincide, and below COVER_MIN it falls short of the number in the rare cloud.

``--cesm2-dir DIR --ratio R``: HYBRID forcing (HANDOFF votes 20-22): the 14 MAM4 constituents hetfrz_classnuc_cam reads come from the CESM2.2 PPE
member-000 climatology (the model's sha256-pinned cam6_aerosol_dir, 3-year mean per calendar month), except dust
(dst_a1 + dst_a3) and black carbon (bc_a1 + bc_a4), which are CESM2 AMIP AERmon mmrdust / mmrbc
(r1i1p1f1, v20190319), year-matched (Jan-May 1980, Jun-Dec 1979; B3), vertically interpolated from CESM2's own
pressures onto the PPE's (B15), read as interstitial + cloud-borne totals (B14): interstitial = total/(1+r), split
into modes by the PPE's per-cell-level fractions (B1; a zero PPE pair falls back to that level's global-mean
fraction, counted and printed, B2).  Mode numbers and the other species are the PPE's (B4).  The cloud-borne ratio
r and the MAM4 properties (HetfrzProps) are stored in the file; record dates are the PPE climatology's (B16).
Mapped onto the MPAS cells with CAM tracer_data horizontal weights, as the cirrus aerosol file.

    python build_cam6_hetfrz_aerosol.py --ppe-dir DIR --cam-h0 'RUN/case.cam.h0.1979-*.nc' --resolution 6 --out OUT.npz
    python build_cam6_hetfrz_aerosol.py --ppe-dir DIR --cesm2-dir DIR --ratio 1.0 --resolution 6 --out OUT.npz
"""
from __future__ import annotations

import argparse
import glob
import json
import subprocess
from pathlib import Path

import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.cam6_hetfrz_classnuc import (
    HETFRZ_FIELDS, HETFRZ_IMMERSED_FIELDS, hetfrz_props)
from legoesm.atmosphere.physics.microphysics.cam6_nucleate_ice import PER_CM3

COVER_MIN = 0.05      # [-] monthly cloud cover below which the number per cloudy air is not raised further
IMMERSED_H0 = dict(zip(HETFRZ_IMMERSED_FIELDS, ("bc_c1_num", "dst_c1_num", "dst_c3_num")))   # [#/cm3], grid mean
YEAR_OF_MONTH = (1980,) * 5 + (1979,) * 7     # vote 20 B3: the Jan-1980 and Jul-1979 arms see their own months
PAIRS = {"dust": ("dst_a1", "dst_a3", "mmrdust"), "bc": ("bc_a1", "bc_a4", "mmrbc")}


def cesm2_month_index(dates, month0, year):
    """Index of the CESM2 monthly record of 0-based ``month0`` in ``year`` (cftime dates)."""
    hits = [i for i, d in enumerate(dates) if d.year == year and d.month == month0 + 1]
    if len(hits) != 1:
        raise ValueError(f"CESM2 file has {len(hits)} records for {year}-{month0 + 1:02d}")
    return hits[0]


def split_modes(total, ppe_a, ppe_b, ratio):
    """Interstitial ``(a, b)`` from the interstitial + cloud-borne ``total`` (..., lev, lat, lon): total/(1+ratio)
    split by the PPE fraction a/(a+b); where the PPE pair is 0 the level's mean fraction over the non-zero cells.
    Returns ``(a, b, n_fallback)``."""
    den = ppe_a + ppe_b
    pos = den > 0.0
    frac = np.where(pos, ppe_a / np.where(pos, den, 1.0), np.nan)
    n_fb = int((~pos).sum())
    if n_fb:
        lev_mean = np.nanmean(frac, axis=(-2, -1), keepdims=True)
        if not np.isfinite(lev_mean).all():
            raise ValueError("a level has no cell with a non-zero PPE pair: no fraction to fall back on")
        frac = np.where(pos, frac, lev_mean)
    inter = total / (1.0 + ratio)
    return frac * inter, (1.0 - frac) * inter, n_fb


def per_cloudy_kg(num_cm3, T, p, cover):
    """Particles inside droplets per kg of CLOUDY air [1/kg] from their grid-mean number [#/cm3], temperature [K],
    pressure [Pa] and stratiform cloud cover [-]."""
    return num_cm3 * PER_CM3 * constants.R_d * T / p / np.maximum(cover, COVER_MIN)


def read_cam_history(paths):
    """``(fields, PS, lat, lon, hyam, hybm, P0)`` from the twelve monthly CAM6 history files of one year, January
    first: HETFRZ_FIELDS and HETFRZ_IMMERSED_FIELDS ``(12, lev, lat, lon)``, PS ``(12, lat, lon)`` [Pa].  Refuses
    other months or years, a grid that changes, other units and missing values."""
    import cftime
    from netCDF4 import Dataset
    if len(paths) != 12:
        raise ValueError(f"expected 12 monthly files, found {len(paths)}: {paths}")
    fields, ps, first, year = {k: [] for k in HETFRZ_FIELDS + HETFRZ_IMMERSED_FIELDS}, [], None, None
    for i, path in enumerate(paths):
        with Dataset(path) as d:
            t = d["time"]
            mid = cftime.num2date(float(np.mean(d["time_bnds"][0])), t.units, t.calendar)
            year = mid.year if year is None else year
            if t.size != 1 or (mid.year, mid.month) != (year, i + 1):
                raise ValueError(f"{path}: expected the mean of month {i + 1} of {year}, found {t.size} records "
                                 f"around {mid}")

            def get(v):
                x = d[v][0]
                if np.ma.is_masked(x):
                    raise ValueError(f"{path}: {v} has {np.ma.count_masked(x)} missing values")
                return np.asarray(x, np.float64)
            grid = [np.asarray(d[v][:], np.float64) for v in ("lat", "lon", "hyam", "hybm")] + [float(d["P0"][...])]
            first = grid if first is None else first
            if not all(np.array_equal(x, y) for x, y in zip(grid, first)):
                raise ValueError(f"{path}: grid or hybrid coefficients differ from {paths[0]}")
            p = grid[4] * grid[2][:, None, None] + grid[3][:, None, None] * get("PS")[None]
            for k in HETFRZ_FIELDS:
                fields[k].append(get(k))
            for k, v in IMMERSED_H0.items():
                if d[v].units.replace("^", "") != "#/cm3":
                    raise ValueError(f"{path}: {v} is in {d[v].units!r}, expected #/cm3")
                fields[k].append(per_cloudy_kg(get(v), get("T"), p, get("CLOUD") - get("CONCLD")))
            ps.append(get("PS"))
    return ({k: np.stack(v) for k, v in fields.items()}, np.stack(ps), *grid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppe-dir", required=True, help="cam6_aerosol_dir (MAM4 property files; PPE climatology)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--cam-h0", help="glob of the 12 monthly history files of one CAM6 year")
    src.add_argument("--cesm2-dir", help=".../CESM2/amip/r1i1p1f1/AERmon")
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--ratio", type=float, help="cloud-borne / interstitial (vote 20 B5), with --cesm2-dir")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if (a.ratio is None) != (a.cesm2_dir is None):
        ap.error("--ratio goes with --cesm2-dir, and only with it")
    import cftime
    from netCDF4 import Dataset

    from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as C
    from legoesm.atmosphere.physics.microphysics.cam6_modal_aerosol import load_cam6_mode_props
    from legoesm.atmosphere.physics.radiation.rrtmgp.optics.cam_lininterp import lininterp_2d
    from legoesm.grids.voronoi import create_voronoi_mesh

    def write(fields, ps, lat, lon, hyam, hybm, p0, meta, extra):
        mesh = create_voronoi_mesh(a.resolution)
        lon_w, lat_w = C.horizontal_weights(lat, lon, np.asarray(mesh.latCell), np.asarray(mesh.lonCell))
        out = {k: lininterp_2d(v, lon_w, lat_w) for k, v in {**fields, "PS": ps}.items()}
        for k, v in out.items():
            if not (np.isfinite(v).all() and (v >= 0.0).all()):
                raise ValueError(f"{k}: non-finite or negative after mapping")
        props = hetfrz_props(load_cam6_mode_props(a.ppe_dir))
        out.update(hyam=hyam, hybm=hybm, P0=np.asarray(p0), date=np.asarray(C.CAM_CLIM_DATES, np.int64), **extra,
                   **{k: np.asarray(v) for k, v in props._asdict().items()})
        repo = Path(__file__).resolve().parents[2]
        meta["git"] = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip()
        meta["ppe_dir"] = str(a.ppe_dir)
        np.savez(a.out, meta=json.dumps(meta), **out)
        print({k: np.shape(v) for k, v in out.items()})
        return out

    if a.cam_h0:
        paths = sorted(glob.glob(a.cam_h0))
        out = write(*read_cam_history(paths), {"cam_h0": paths, "cover_min": COVER_MIN}, {})
        for k in HETFRZ_IMMERSED_FIELDS:
            print(k, "per kg of cloudy air, median, global max", float(np.median(out[k])), float(out[k].max()))
        return
    if not (np.isfinite(a.ratio) and a.ratio >= 0.0):
        raise ValueError(f"--ratio {a.ratio} must be finite and >= 0")
    months = range(12)
    ppe = {v: C.read_monthly_climatology(a.ppe_dir, v, months) for v in ("PS",) + HETFRZ_FIELDS}
    plat, plon = ppe["PS"][1], ppe["PS"][2]
    hyam, hybm, p0 = C.read_hybrid_coefficients(a.ppe_dir)
    pin_ppe = p0 * hyam[None, :, None, None] + ppe["PS"][0][:, None] * hybm[None, :, None, None]  # (12, lev, lat, lon)
    fields = {v: ppe[v][0] for v in HETFRZ_FIELDS}
    meta = {"cesm2": {}, "fallback_cells": {}, "ratio": a.ratio, "year_of_month": YEAR_OF_MONTH}
    for name, (fa, fb, var) in PAIRS.items():
        path = sorted(glob.glob(f"{a.cesm2_dir}/{var}/gn/*/{var}_*.nc"))
        if len(path) != 1:
            raise ValueError(f"expected one {var} file, found {path}")
        with Dataset(path[0]) as d:
            d.set_auto_mask(False)
            if not (np.array_equal(d["lat"][:], plat) and np.array_equal(d["lon"][:], plon)):
                raise ValueError(f"{var}: grid differs from the PPE's")
            if not (np.array_equal(d["a"][:] * float(d["p0"][...]), hyam * p0) and np.array_equal(d["b"][:], hybm)):
                raise ValueError(f"{var}: hybrid coefficients differ from the PPE's")
            t = d["time"]
            dates = cftime.num2date(t[:], t.units, t.calendar)
            idx = [cesm2_month_index(dates, m, YEAR_OF_MONTH[m]) for m in months]
            raw = np.asarray(d[var][idx], np.float64)                      # (12, lev, lat, lon)
            ps = np.asarray(d["ps"][idx], np.float64)
            if not (np.isfinite(raw).all() and (raw >= 0.0).all() and (raw < 1.0).all()):
                raise ValueError(f"{var}: non-finite, negative or fill values")
        pin_c = p0 * hyam[None, :, None, None] + ps[:, None] * hybm[None, :, None, None]
        mv = lambda x: np.moveaxis(x, 1, -1)  # noqa: E731
        tot = np.moveaxis(np.asarray(C.vert_interp(mv(pin_c), mv(pin_ppe), mv(raw))), -1, 1)
        fields[fa], fields[fb], n_fb = split_modes(tot, fields[fa], fields[fb], a.ratio)
        meta["cesm2"][var] = {"file": path[0], "records": [str(dates[i]) for i in idx]}
        meta["fallback_cells"][name] = n_fb
        print(f"{var}: {n_fb} cell-levels with a zero PPE pair (level-mean fraction used)")
    out = write(fields, ppe["PS"][0], plat, plon, hyam, hybm, p0, meta, {"cloudborne_ratio": np.asarray(a.ratio)})
    for k in ("dst_a1", "dst_a3", "bc_a1", "bc_a4"):
        print(k, "global max", float(out[k].max()), "PPE max", float(ppe[k][0].max()))


if __name__ == "__main__":
    main()
