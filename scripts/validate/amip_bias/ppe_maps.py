#!/usr/bin/env python3
"""PPE map triplets on the 5-degree CMOR grid, and run-minus-control maps.

Per run: one row per variable, three panels -- model, observation,
model minus observation.  Per non-control run (``--runs CTL RUN ...``): one row
per variable, three panels -- control minus observation, run minus
observation, run minus control -- all on the SAME symmetric colour scale, so
an improvement shows up as the second panel paler than the first.

Variables and their references (``VARS``):

    rsut, rlut            CERES-EBAF        (bias_maps.SPEC)
    swcre = rsutcs - rsut CERES-EBAF        (same sign as CERES CRE: negative
    lwcre = rlutcs - rlut CERES-EBAF         SW = cooling, positive LW = warming)
    pr                    GPCP              (mm/day for display)
    tas, prw              ERA5
    clt                   ESA-CCI CLOUD     (bias_maps.SPEC)
    lwp                   MAC-LWP v1        model = monthly CMOR clwvi - clivi
                                            (diagnostic cloud liquid, no rain,
                                            incl. the cloud scheme's in-cloud
                                            floor); obs = cloud-only LWP over
                                            ice-free ocean, so the comparison
                                            is ocean-only by obs coverage
    low_cf                CALIPSO-GOCCP     model = max layer cloud fraction
                          cllcalipso        with full-level p in 700-950 hPa at
                                            the FINAL checkpoint (one instant),
                                            area-weighted centre-binned from
                                            the mesh (``ppe_score``); obs =
                                            lidar-simulator cover 680-1000 hPa

Every reduction is the scorer's: observations are binned with
``regional_bias.bin_to_model`` (``ppe_score.obs_field`` for the gappy
obs4MIPs sets: a 5-degree box is NaN unless every native cell in it has data),
both sides of a panel are restricted to the cells where BOTH carry a value
(``bias_maps._common_mask``), and every printed mean is the cos-lat area mean
of ``regional_bias.region_mean`` over those cells.

Colour scales are FIXED per variable (``VARS``: field range, symmetric bias
limit), not percentiles, so the maps of two runs can be compared by eye.

Usage:
  ppe_maps.py --runs CTL [RUN ...] --month M --out DIR [--mesh NPZ]
              [--window START END [--cadence-from RUN A B]]
              [--vars ...] [--regions "GLOBAL" "Sc Peru" ...]
RUN / CTL are paths relative to $LEGOESM_AMIP_RUNS.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import pathlib
import sys

import numpy as np

_DIR = pathlib.Path(__file__).resolve().parent


def _load(name):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ps = _load("ppe_score")
bm = _load("bias_maps")
rb = ps.rb

# var: (plain name, display units, display scale, field range, bias limit, cmap)
# Bias limits of the variables bias_maps already maps are ITS limits; the field
# ranges and the four new limits are fixed here.
VARS = {
    "rsut": ("reflected SW (TOA)", "W m-2", 1.0, (0.0, 250.0),
             bm.SPEC["rsut"][3], "viridis"),
    "rlut": ("outgoing LW (TOA)", "W m-2", 1.0, (150.0, 300.0),
             bm.SPEC["rlut"][3], "inferno"),
    "swcre": ("SW cloud radiative effect", "W m-2", 1.0, (-150.0, 0.0),
              40.0, "Blues_r"),
    "lwcre": ("LW cloud radiative effect", "W m-2", 1.0, (0.0, 80.0),
              20.0, "Reds"),
    "pr": ("precipitation", "mm day-1", 86400.0, (0.0, 12.0),
           bm.SPEC["pr"][3], "YlGnBu"),
    "tas": ("2 m air temperature", "K", 1.0, (230.0, 305.0),
            bm.SPEC["tas"][3], "RdYlBu_r"),
    "prw": ("column water vapour", "kg m-2", 1.0, (0.0, 60.0),
            bm.SPEC["prw"][3], "YlGnBu"),
    "lwp": ("cloud liquid water path", "kg m-2", 1.0, (0.0, 0.25),
            0.1, "Blues"),
    "low_cf": ("low-cloud fraction", "1", 1.0, (0.0, 1.0), 0.4, "Greys_r"),
    "clt": ("total cloud cover", "%", 1.0, (0.0, 100.0),
            bm.SPEC["clt"][3], "Greys_r"),
}
REF_LABEL = {"rsut": "CERES-EBAF", "rlut": "CERES-EBAF", "swcre": "CERES-EBAF",
             "lwcre": "CERES-EBAF", "pr": "GPCP", "tas": "ERA5", "prw": "ERA5",
             "lwp": "MAC-LWP", "low_cf": "CALIPSO-GOCCP", "clt": "ESA-CCI"}


def ref_label(var):
    """REF_LABEL, with the clear-sky reference on the CRE rows (their
    clear-sky term follows ``--clearsky-reference``)."""
    if var in ("swcre", "lwcre"):
        return f"{REF_LABEL[var]} ({rb.clearsky_label()})"
    return REF_LABEL[var]


# ---------------------------------------------------------------- loaders
def model_fields(run, variables, mesh=None, window=None, cadence=None):
    """{var: field on the CMOR grid}, months, lat, lon.  CMOR means through
    ``ppe_score.monthly_fields`` (or ``ppe_score.window_fields`` over model
    days START+1..END when ``window`` is given); low_cf from the run's final
    checkpoint (``checkpoint_day_<END>`` with a window)."""
    if window is None:
        f, months, lat, lon = ps.monthly_fields(run)
    else:
        f, months, lat, lon, _src = ps.window_fields(run, *window, cadence)
    lon = np.asarray(lon) % 360.0
    out = {}
    for v in variables:
        if v == "swcre" and {"rsut", "rsutcs"} <= set(f):
            out[v] = f["rsutcs"] - f["rsut"]
        elif v == "lwcre" and {"rlut", "rlutcs"} <= set(f):
            out[v] = f["rlutcs"] - f["rlut"]
        elif v == "low_cf":
            if mesh is None:
                continue
            cks = sorted(glob.glob(f"{rb.ROOT}/{run}/checkpoint_day_*.npz"
                                   if window is None else
                                   f"{rb.ROOT}/{run}/checkpoint_day_{window[1]:04d}.npz"))
            if not cks:
                raise SystemExit(f"FATAL: {run}: no checkpoint for low_cf")
            cols = ps.mesh_columns(cks[-1], mesh)
            out[v] = ps.bin_mesh_to_grid(cols["ckpt_low_cf"], mesh["lat"],
                                         mesh["lon"], mesh["area"], lat, lon)
        elif v in f:
            out[v] = f[v]
    return out, months, np.asarray(lat), lon


def obs_fields(variables, months, lat, lon):
    """{var: observation on the CMOR grid (NaN where not covered)}; a variable
    whose reference is absent is left out and reported."""
    out = {}
    for v in variables:
        if v in ("rsut", "rlut", "pr", "tas", "prw", "clt"):
            ob = bm._ref_clim(v, months, lat, lon, bm.SPEC[v][0])
        elif v in ("swcre", "lwcre"):
            up = "rsut" if v == "swcre" else "rlut"
            # no src: the clear-sky term follows --clearsky-reference
            a = rb._ref_clim(f"{up}cs", months, lat, lon)
            b = rb._ref_clim(up, months, lat, lon, src=rb.CERES)
            ob = None if a is None or b is None else a - b
        elif v == "lwp":
            ob = ps.obs_field("MAC-LWP_lwp", months, lat, lon)
        elif v == "low_cf":
            ob = ps.obs_field("CALIPSO-GOCCP_cllcalipso", months, lat, lon)
        else:
            raise SystemExit(f"FATAL: unknown variable {v!r}")
        if ob is None or isinstance(ob, str):
            print(f"  {v}: no {ref_label(v)} reference ({ob}) -- skipped")
            continue
        out[v] = np.asarray(ob, dtype=np.float64)
    return out


# ------------------------------------------------------------- statistics
def area_mean(field, lat, lon, region="GLOBAL", land=None):
    """cos-lat area mean over the region's cells that carry a value (None if
    none do) -- ``regional_bias.region_mean`` with the finite mask.  With
    ``land`` (sftlf mask), a ``regional_bias.LAND_ONLY`` region keeps land
    cells only, as ``regional_bias`` / ``ppe_score`` score it."""
    valid = np.isfinite(field)
    if land is not None and region in rb.LAND_ONLY:
        valid = valid & land
    try:
        return rb.region_mean(np.where(valid, field, 0.0), lat, lon,
                              rb.REGIONS[region], valid=valid)
    except SystemExit:
        return None


def stats_label(field, lat, lon, regions, fmt="+.3g"):
    parts = []
    for r in regions:
        m = area_mean(field, lat, lon, r)
        parts.append(f"{r} {'n/a' if m is None else format(m, fmt)}")
    return "  ".join(parts)


# ----------------------------------------------------------------- figures
def _figure(rows, suptitle, out):
    """rows: [(var, [(field, title, kind), x3])]; kind 'field' or 'bias'."""
    import cartopy.crs as ccrs
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(rows), 3, figsize=(13.5, 2.9 * len(rows)),
                             subplot_kw={"projection": ccrs.Robinson(central_longitude=180)},
                             constrained_layout=True, squeeze=False)
    for i, (var, panels, lat, lon) in enumerate(rows):
        name, units, _s, (lo, hi), blim, cmap = VARS[var]
        for j, (fld, title, kind) in enumerate(panels):
            if kind == "field":
                m = bm._panel(axes[i, j], lon, lat, fld, title, cmap, lo, hi, units)
            else:
                m = bm._panel(axes[i, j], lon, lat, fld, title, "RdBu_r",
                              -blim, blim, units)
            fig.colorbar(m, ax=axes[i, j], shrink=0.8, pad=0.01,
                         label=f"{var} [{units}]")
    fig.suptitle(f"{suptitle}; {rb.clearsky_label()}", fontsize=10)
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    print(f"  wrote {out}")
    return out


def triplets(run, mf, of, lat, lon, regions, out_dir):
    """Model / obs / bias rows; returns (png, {var: {region: bias}})."""
    rows, summary = [], {}
    for var in VARS:
        if var not in mf or var not in of:
            continue
        s = VARS[var][2]
        f, o = bm._common_mask(mf[var] * s, of[var] * s)
        d = f - o
        summary[var] = {r: area_mean(d, lat, lon, r) for r in regions}
        print(f"  {run} {var} bias: " + stats_label(d, lat, lon, regions))
        rows.append((var, [
            (f, f"{run}: {VARS[var][0]}\n" + stats_label(f, lat, lon, regions, ".4g"), "field"),
            (o, f"{ref_label(var)}\n" + stats_label(o, lat, lon, regions, ".4g"), "field"),
            (d, f"model - {ref_label(var)}\n" + stats_label(d, lat, lon, regions), "bias"),
        ], lat, lon))
    if not rows:
        raise SystemExit(f"FATAL: {run}: nothing to plot")
    png = _figure(rows, f"{run}: model | observation | model - observation "
                  "(means over cells both carry; cos-lat weights)",
                  pathlib.Path(out_dir) / f"maps_{pathlib.Path(run).name}.png")
    return png, summary


def difference(run, ctl, mf, cf, of, lat, lon, regions, out_dir, land=None):
    """Control bias / run bias / run - control rows, one symmetric scale per
    variable.  All three panels use the cells where control, run AND obs
    carry a value, so the two bias numbers describe the same area.  ``land``
    (optional sftlf mask) makes the SUMMARY means of LAND_ONLY regions
    land-only (``area_mean``); panel titles are unchanged."""
    rows, summary = [], {}
    for var in VARS:
        if var not in mf or var not in cf:
            continue
        s = VARS[var][2]
        m, c = mf[var] * s, cf[var] * s
        o = of[var] * s if var in of else np.full_like(m, np.nan)
        both = np.isfinite(m) & np.isfinite(c) & (np.isfinite(o) if var in of else True)
        m, c, o = (np.where(both, x, np.nan) for x in (m, c, o))
        dc, dm, dd = c - o, m - o, m - c
        summary[var] = {r: {"ctl_bias": area_mean(dc, lat, lon, r, land),
                            "run_bias": area_mean(dm, lat, lon, r, land),
                            "run_minus_ctl": area_mean(dd, lat, lon, r, land)}
                        for r in regions}
        ref, name = ref_label(var), pathlib.Path(run).name
        rows.append((var, [
            (dc, f"CONTROL - {ref}: {VARS[var][0]}\n" + stats_label(dc, lat, lon, regions), "bias"),
            (dm, f"{name} - {ref}\n" + stats_label(dm, lat, lon, regions), "bias"),
            (dd, "run - CONTROL\n" + stats_label(dd, lat, lon, regions), "bias"),
        ], lat, lon))
    if not rows:
        raise SystemExit(f"FATAL: {run} vs {ctl}: nothing to plot")
    png = _figure(rows, f"{pathlib.Path(run).name} vs CONTROL "
                  f"{pathlib.Path(ctl).name}: control bias | run bias | "
                  "run - control (one colour scale per row)",
                  pathlib.Path(out_dir) / f"diff_{pathlib.Path(run).name}"
                  f"_minus_{pathlib.Path(ctl).name}.png")
    return png, summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", nargs="+", required=True,
                    help="control first, then members / arms")
    ap.add_argument("--month", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mesh", default=ps.DEFAULT_MESH)
    ap.add_argument("--window", nargs=2, type=int, metavar=("START", "END"),
                    help="mean over model days START+1..END (ppe_score)")
    ap.add_argument("--cadence-from", nargs=3, metavar=("RUN", "A", "B"))
    ap.add_argument("--no-checkpoint", action="store_true",
                    help="skip low_cf (needs the final checkpoint + mesh)")
    ap.add_argument("--vars", nargs="+", default=list(VARS), choices=list(VARS))
    ap.add_argument("--regions", nargs="+", default=["GLOBAL"],
                    choices=list(rb.REGIONS))
    rb.add_clearsky_argument(ap)
    a = ap.parse_args(argv)
    rb.set_clearsky_reference(a.clearsky_reference)
    mesh = None if a.no_checkpoint else ps.load_mesh(a.mesh)
    cad = (ps.measure_cadence(a.cadence_from[0], int(a.cadence_from[1]),
                              int(a.cadence_from[2])) if a.cadence_from else None)
    win = tuple(a.window) if a.window else None
    fields, grid = {}, None
    for run in a.runs:
        mf, months, lat, lon = model_fields(run, a.vars, mesh, win, cad)
        if months != [a.month]:
            raise SystemExit(f"FATAL: {run} covers months {months}, "
                             f"--month {a.month}")
        if grid is not None and not (np.allclose(lat, grid[0])
                                     and np.allclose(lon, grid[1])):
            raise SystemExit(f"FATAL: {run} grid differs from {a.runs[0]}")
        grid = (lat, lon)
        fields[run] = mf
    lat, lon = grid
    of = obs_fields(a.vars, [a.month], lat, lon)
    summary = {"month": a.month, "window_days": a.window, "regions": a.regions,
               "clearsky_ref": rb.clearsky_label(),
               "triplets": {},
               "difference": {}, "png": {}}
    for run in a.runs:
        png, s = triplets(run, fields[run], of, lat, lon, a.regions, a.out)
        summary["triplets"][run], summary["png"][run] = s, png.name
    ctl = a.runs[0]
    for run in a.runs[1:]:
        png, s = difference(run, ctl, fields[run], fields[ctl], of, lat, lon,
                            a.regions, a.out)
        summary["difference"][run] = s
        summary["png"][f"{run}-{ctl}"] = png.name
    p = pathlib.Path(a.out) / "maps_summary.json"
    p.write_text(json.dumps(summary, indent=1))
    print(f"  wrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
