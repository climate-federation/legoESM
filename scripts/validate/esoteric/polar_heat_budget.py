"""Polar-cap heat budget of the top model levels from a series of MPAS atmosphere checkpoints.

Per cap and level: area-mean T, area-mean cached radiative heating (the tendency of the
last full radiation solve before the checkpoint, a snapshot, K/day), coldest cell, and
the area share below the gas-optics table floor. Between consecutive checkpoints: the
observed cap-mean dT/dt and the residual dT/dt - mean(Q_rad at both ends), i.e. all
non-radiative heating (dynamics, diffusion, other physics). The residual is approximate:
Q_rad is two snapshots, not a time mean; the end-point spread |dQ| is printed, but equal
end points can still hide variation inside the interval. The table floor is read from the run's active LW gas-optics lookup.

Usage: polar_heat_budget.py OUT_DIR MESH_LEVEL DAY [DAY ...]
"""
import sys
from pathlib import Path

import numpy as np

from _common import apply_run_precision, band_mask, band_means, find_key, load_manifest

CAPS = [(-90, -70), (-90, -60), (60, 90), (70, 90)]
LEVELS = range(5)
SEC_PER_DAY = 86400.0


def table_floor_k(gas_tables):
    """Lowest temperature of the run's LW gas-optics table; gas optics (incl. the Planck
    source) clamps colder layers to it (rrtmgp/optics/gas_optics.py, _clip_to_table_range)."""
    import xarray as xr
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import gas_table_files

    lw = gas_table_files(gas_tables)[0]
    if not lw:
        raise ValueError(f"gas-table set {gas_tables!r} names no file (solver uses a private "
                         "default); cannot read its floor")
    opener = xr.open_zarr if lw.endswith(".zarr") else xr.open_dataset
    with opener(lw) as ds:
        return float(ds["temp_ref"].min())


def level_pressure_hpa(vgrid, p_ref, p_s):
    """Full-level pressure [hPa] from the stored (A_half, B_half) pair and a surface pressure [Pa]."""
    p_half = vgrid[0] * p_ref + vgrid[1] * p_s
    return 0.5 * (p_half[:-1] + p_half[1:]) / 100.0


def cap_stats(T, q_rad, lat, area, t_floor, caps=CAPS, levels=LEVELS):
    """Per cap and level: mean T [K], mean Q_rad [K/day], min T [K], area share below t_floor."""
    lv = list(levels)
    tm = band_means(T[:, lv], lat, area, caps)
    qm = band_means(q_rad[:, lv] * SEC_PER_DAY, lat, area, caps)
    tmin = np.empty_like(tm)
    cold = np.empty_like(tm)
    for i, (a, b) in enumerate(caps):
        m = band_mask(lat, a, b)
        tmin[i] = T[m][:, lv].min(axis=0)
        cold[i] = (area[m][:, None] * (T[m][:, lv] < t_floor)).sum(axis=0) / area[m].sum()
    return tm, qm, tmin, cold


def budget(days, t_mean, q_mean):
    """Per interval: dT/dt, mean of end-point Q_rad, residual (non-radiative), |end-point Q_rad difference|; all K/day."""
    days = np.asarray(days, np.float64)
    dt = np.diff(days)
    if np.any(dt <= 0):
        raise ValueError(f"days must increase: {days}")
    dtdt = np.diff(t_mean, axis=0) / dt[:, None, None]
    q_mid = 0.5 * (q_mean[1:] + q_mean[:-1])
    return dtdt, q_mid, dtdt - q_mid, np.abs(np.diff(q_mean, axis=0))


def main(argv):
    import json

    from legoesm import constants
    from legoesm.grids.voronoi import create_voronoi_mesh

    out, lev, days = Path(argv[0]), int(argv[1]), [int(d) for d in argv[2:]]
    cfg = json.loads((out / "experiment_config.json").read_text())
    t_floor = table_floor_k(find_key(cfg, "rrtmgp_gas_tables"))
    apply_run_precision(load_manifest(out))
    mesh = create_voronoi_mesh(lev)
    lat = np.degrees(np.asarray(mesh.latCell)); area = np.asarray(mesh.areaCell)
    stats, vgrid0 = [], None
    for d in days:
        ck = np.load(out / f"checkpoint_day_{d:04d}.npz")
        if float(ck["day"]) != float(d):
            raise ValueError(f"checkpoint_day_{d:04d} is stamped day {float(ck['day']):g}")
        T, q = np.asarray(ck["T"]), np.asarray(ck["physstate_rad_heating"])
        if T.shape != q.shape or T.shape[0] != mesh.nCells:
            raise ValueError(f"layout mismatch: T {T.shape}, Q_rad {q.shape}, mesh {mesh.nCells}")
        if not (np.all(np.isfinite(T)) and np.all(np.isfinite(q))):
            raise ValueError(f"non-finite T or Q_rad at day {d}")
        vg = np.asarray(ck["meta_vgrid"])
        if vgrid0 is None:
            vgrid0 = vg
        elif not np.array_equal(vg, vgrid0):
            raise ValueError(f"checkpoint day {d} has a different vertical grid")
        p_s = float(np.sum(np.asarray(ck["p_s"]) * area) / area.sum())
        p_hpa = level_pressure_hpa(vg, constants.p_ref, p_s)
        stats.append(cap_stats(T, q, lat, area, t_floor))
    tm, qm = np.array([s[0] for s in stats]), np.array([s[1] for s in stats])
    print(f"cells at |lat|=90: {int(np.sum(np.abs(lat) >= 90.0 - 1e-9))}")
    print(f"levels k (0 = top), pressure [hPa] at day {days[-1]} global-mean p_s:", " ".join(f"{k}:{p_hpa[k]:.1f}" for k in LEVELS))
    print(f"caps: {CAPS}; Q_rad = cached snapshot of last full radiation solve; floor {t_floor:g} K (LW table temp_ref min)")
    for d, (t, q, tmin, cold) in zip(days, stats):
        for i, cap in enumerate(CAPS):
            print(f"day {d:4d} cap {cap[0]:+d}..{cap[1]:+d} | T " + " ".join(f"{x:6.1f}" for x in t[i])
                  + " | Q_rad K/day " + " ".join(f"{x:+6.2f}" for x in q[i])
                  + " | Tmin " + " ".join(f"{x:6.1f}" for x in tmin[i])
                  + " | area<floor " + " ".join(f"{x:.3f}" for x in cold[i]))
    if len(days) > 1:
        dtdt, qmid, res, dq = budget(days, tm, qm)
        for j in range(len(days) - 1):
            for i, cap in enumerate(CAPS):
                print(f"days {days[j]}-{days[j + 1]} cap {cap[0]:+d}..{cap[1]:+d} | dT/dt "
                      + " ".join(f"{x:+6.2f}" for x in dtdt[j, i]) + " | Q_rad "
                      + " ".join(f"{x:+6.2f}" for x in qmid[j, i]) + " | non-rad residual est. "
                      + " ".join(f"{x:+6.2f}" for x in res[j, i]) + " | end-point |dQ| "
                      + " ".join(f"{x:5.2f}" for x in dq[j, i]))


if __name__ == "__main__":
    main(sys.argv[1:])
