"""OceanBench predictability probe analysis: regional ensemble spread growth and its time scale.

Reads the members written by the trainer's ``OWB_ENSEMBLE`` probe (``ens_<date>_mNN.npz``: daily
surface T, S, u, v, sea level and T near 100 m), computes per region and field the area-weighted
mean ensemble variance per day, its plateau (mean over the last ``--plateau-days``), the day it
first reaches half the plateau (tau_50, the voted primary predictability time) and its ratio to
ORAS5's interannual variance for the same calendar days (1993-2017), and plots the curves together
with the gradient size vs rollout length from the ``OWB_GRAD_ONLY`` logs.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

REGIONS = {   # (lat_min, lat_max, lon_min, lon_max) boxes, lon 0..360; midlatitudes exclude the WBC boxes
    "tropics": [(-20, 20, 0, 360)],
    "midlatitudes": [(20, 50, 0, 360), (-50, -20, 0, 360)],
    "western boundary currents": [(30, 45, 280, 310), (30, 45, 135, 170), (-45, -30, 15, 40),
                                  (-45, -30, 300, 320)],
    "Southern Ocean": [(-70, -50, 0, 360)],
}
FIELDS = ("T0", "S0", "u0", "v0", "eta", "T100")


def region_mask(lat, lon, name):
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    box = lambda b: (la >= b[0]) & (la < b[1]) & (lo >= b[2]) & (lo < b[3])
    m = np.zeros(la.shape, bool)
    for b in REGIONS[name]:
        m |= box(b)
    if name == "midlatitudes":
        m &= ~region_mask(lat, lon, "western boundary currents")
    return m


def centred(name, x):
    """u faces (.., 180, 361) and v faces (.., 181, 360) to cell centres; others unchanged."""
    if name == "u0":
        return 0.5 * (x[..., :, :-1] + x[..., :, 1:])
    if name == "v0":
        return 0.5 * (x[..., :-1, :] + x[..., 1:, :])
    return x


def oras5_faces_centred(name, x, um0, vm0):
    """ORAS5 cell-centre currents processed as the model's: centres -> C-grid faces exactly as the
    trainer's ``day_to_fields`` (mean of the two neighbours, edge v faces copy the edge row, times
    the model's surface face masks ``um0`` (lat, lon+1) / ``vm0`` (lat+1, lon)) -> back to centres.
    Returns (centres, ok): a closed face is 0 as in the model; a centre is ok only where every
    open face next to it has finite ORAS5 on both sides. Other fields: (x, finite)."""
    if name not in ("u0", "v0"):
        return x, np.isfinite(x)
    if name == "u0":
        lo, hi = np.concatenate([x[..., -1:], x], -1), np.concatenate([x, x[..., :1]], -1)
        m = um0 > 0
    else:
        lo, hi = np.concatenate([x[..., :1, :], x], -2), np.concatenate([x, x[..., -1:, :]], -2)
        m = vm0 > 0
    face_ok = ~m | (np.isfinite(lo) & np.isfinite(hi))
    face = np.where(m & face_ok, 0.5 * (lo + hi), 0.0)
    return centred(name, face), centred(name, face_ok.astype(float)) == 1.0


def demean(x, w):
    return x - (np.where(w > 0, x, 0.0) * w).sum(axis=(-2, -1), keepdims=True) / w.sum()


def spread_curve(members, w):
    """Area-weighted mean over the region of the per-cell ensemble variance (ddof 1), per day.
    ``members`` (M, days, lat, lon), ``w`` (lat, lon) weights (zero outside region/dry)."""
    v = np.var(members, axis=0, ddof=1)
    return (v * w).sum(axis=(-2, -1)) / w.sum()


def tau_half_plateau(curve, plateau_days):
    """First day (1-based) the curve reaches half its plateau (mean of its last ``plateau_days``);
    None if it never does."""
    plateau = float(np.mean(curve[-plateau_days:]))
    hit = np.nonzero(curve >= 0.5 * plateau)[0]
    return (int(hit[0]) + 1 if hit.size else None), plateau


def oras5_samples(store, date0, days, field_index, name, wet, um0, vm0, years=range(1993, 2018),
                  every=30):
    """ORAS5 at the trajectory's calendar days (sampled every ``every`` days; saved index k is
    day k + 1) for ``years``, processed as the model side. Returns (ok, samples): ``ok`` (lat, lon)
    = wet and valid in every year and sample (the shared scoring mask), ``samples`` a list of
    (years, lat, lon) arrays, zero where not ok."""
    if days < every:
        raise SystemExit(f"{date0}: {days} days is shorter than the {every}-day ORAS5 sampling")
    md0 = np.datetime64(date0, "D")
    ok, out = wet > 0, []
    for k in range(every - 1, days, every):
        mmdd = str(md0 + np.timedelta64(k + 1, "D"))[4:]
        fs = [Path(store) / f"{y}{mmdd}.npy" for y in years]
        x = np.stack([np.load(f, mmap_mode="r")[field_index].astype(np.float64) for f in fs if f.exists()])
        x, good = oras5_faces_centred(name, x, um0, vm0)
        ok &= good.all(axis=0)
        out.append(x)
    return ok, [np.where(ok, x, 0.0) for x in out]


def interannual_var(samples, w, name):
    """Area-weighted (``w``) regional mean of the per-cell interannual variance, averaged over the
    samples; sea level demeaned per year over the same weights as the model side."""
    vals = []
    for x in samples:
        if name == "eta":
            x = demean(x, w)
        vals.append((np.var(x, axis=0, ddof=1) * w).sum() / w.sum())
    return float(np.mean(vals))


def grad_rows(logs):
    """(days, max |raw-space parameter gradient| over samples) from OWB_GRAD_ONLY logs."""
    rows = {}
    for f in logs:
        for m in re.finditer(r"days (\d+) loss ([-0-9.eEnaif]+) raw-space grad (\{.*?\})", Path(f).read_text()):
            g = json.loads(re.sub(r"\b(-?)inf\b", r"\1Infinity", m[3].replace("'", '"')).replace("nan", "NaN"))
            d = int(m[1])
            gm = max(abs(v) for v in g.values()) if all(np.isfinite(v) for v in g.values()) else np.inf
            rows[d] = max(rows.get(d, 0.0), gm)     # a diverged gradient reports inf
    return sorted(rows.items())


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ens-dir", type=Path, nargs="+", required=True)
    p.add_argument("--store", type=Path, required=True)
    p.add_argument("--grad-logs", type=Path, nargs="*", default=[])
    p.add_argument("--plateau-days", type=int, default=60)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-truncated", action="store_true")
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = dict(zip(FIELDS, ("#0072B2", "#E69F00", "#009E73", "#56B4E9", "#D55E00", "#CC79A7")))
    nlev = 75
    store_index = {"T0": 0, "S0": nlev, "u0": 2 * nlev, "v0": 3 * nlev, "eta": 4 * nlev}
    res = {}
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    groups = {}
    for d in a.ens_dir:
        for f in sorted(d.glob("ens_*_m*.npz")):
            groups.setdefault(re.search(r"ens_(\d{4}-\d{2}-\d{2})_m", f.name)[1], []).append(f)
    for di, (date0, files) in enumerate(sorted(groups.items())):
        names = [f.name for f in files]
        if len(set(names)) != len(names) or len(files) < 2:
            raise SystemExit(f"{date0}: need >= 2 distinct members, got {names}")
        zs = [np.load(f) for f in files]
        if len({float(z["sigma"]) for z in zs}) != 1 or len({str(z["params"]) for z in zs}) != 1:
            raise SystemExit(f"{date0}: members differ in noise or parameters")
        lens = [z["T0"].shape[0] for z in zs]
        req = {int(z["requested_days"]) for z in zs}
        print(f"{date0}: {len(zs)} members, days {lens}, requested {sorted(req)}")
        if (len(req) != 1 or set(lens) != req) and not a.allow_truncated:
            raise SystemExit(f"{date0}: members incomplete ({lens} of {sorted(req)} days; a member went "
                             f"non-finite); --allow-truncated to analyse the common days")
        n = min(lens)
        lat = zs[0]["lat"]
        lon = np.arange(360.0)   # model centres 0..359, as the store
        cosw = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, 360))
        for fname in FIELDS:
            wet = zs[0]["wet100"] if fname == "T100" else zs[0]["wet0"]
            idx = int(zs[0]["k100"]) if fname == "T100" else store_index[fname]
            ok, samples = oras5_samples(a.store, date0, n, idx, fname, wet, zs[0]["um0"], zs[0]["vm0"])
            xm = np.stack([centred(fname, z[fname][:n].astype(np.float64)) for z in zs])
            for ri, rname in enumerate(REGIONS):
                w = cosw * region_mask(lat, lon, rname) * ok   # one scoring mask, both sides
                x = demean(xm, w) if fname == "eta" else xm
                c = spread_curve(x, w)
                tau, plat = tau_half_plateau(c, a.plateau_days)
                clim = interannual_var(samples, w, fname)
                hit = np.nonzero(c >= 0.5 * clim)[0] if clim else np.array([])
                if tau is None:
                    print(f"WARNING {date0} {rname} {fname}: never reaches half its plateau {plat:.3g}")
                res[f"{date0} {rname} {fname}"] = {"tau50_days": tau, "plateau_var": plat,
                                                   "tau_half_oras5_days": int(hit[0]) + 1 if hit.size else None,
                                                   "oras5_interannual_var": clim,
                                                   "plateau_over_oras5": None if not clim else plat / clim,
                                                   "scored_cells": int((w > 0).sum())}
                axx = ax.flat[ri]
                axx.semilogy(np.arange(1, n + 1), c / (clim or plat), "-" if di == 0 else "--",
                             color=cols[fname], label=f"{fname}" if di == 0 else None)
                if tau:
                    axx.plot(tau, c[tau - 1] / (clim or plat), "o", color=cols[fname], ms=4)
        for ri, rname in enumerate(REGIONS):
            ax.flat[ri].set_title(f"{rname} (solid {sorted(groups)[0]}, dashed later starts)", fontsize=9)
            ax.flat[ri].set_xlabel("days"); ax.flat[ri].set_ylabel("spread variance / ORAS5 interannual")
            ax.flat[ri].grid(alpha=.3, which="both")
    ax.flat[0].legend(fontsize=7)
    g = grad_rows(a.grad_logs)
    if g:
        ax.flat[4].semilogy([r[0] for r in g], [r[1] for r in g], "o-", color="#000000")
        ax.flat[4].set_xlabel("rollout length [days]"); ax.flat[4].set_ylabel("max |dLoss/dparam| (raw)")
        ax.flat[4].set_title("gradient size vs rollout length (trained params)", fontsize=9)
        ax.flat[4].grid(alpha=.3, which="both")
    ax.flat[5].axis("off")
    fig.tight_layout()
    fig.savefig(a.out.with_suffix(".png"), dpi=120)
    a.out.with_suffix(".json").write_text(json.dumps({"spread": res, "grad": g}, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
