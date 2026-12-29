#!/usr/bin/env python
"""Analytic slow-pool reset of a land restart after one spin-up forcing cycle.

TRENDY spin-up (GCB2026): cycle the 1901-1920 climate at fixed 1700 CO2, then
reset wood and the three SOM pools to the linear steady state of that cycle and
run further cycles until |global NBP| < 0.1 PgC/yr.  The reset reuses
:func:`legoesm.land.carbon.spinup.analytic_slow_pool_equilibrium` with the
cycle-MEAN pools and cycle-MEAN fluxes, so each turnover is
``k = integrated loss / integrated pool`` over the whole cycle:
every annual tape slot of the given files counts equally.

Inputs are the ``annual`` tape files of the cycle's segments, which must carry
the driver's slow-pool tapes (``a_wood wood_litter wood_deficit_draw wood_fire
wood_harvest lit_to_som som_active_fire som_*_loss``, 0 without fire or harvest,
and the start-of-step pools ``C_wood C_som_*``), and the end-of-cycle restart.
Harvest is an amount, not a rate: the wood at rest is what the rest of its growth
sustains, and none where people take all of it.  Fast pools (labile, foliage,
root, litter) and the products are kept from the restart.  A pool with
zero loss keeps its restart value.  A LAND column with a negative or non-finite
restart pool, cycle mean or reset pool refuses the whole reset (each listed,
nothing written); a non-land column keeps its restart pools.

Budget (RULE 0): the reset is a deliberate re-initialisation, not a flux; the
carbon it adds or removes is printed per pool in PgC and booked as the ledger
term ``analytic_reset`` (PgC) in the restart metadata.  With ``--previous-tapes``
the cycle-mean top-soil water and temperature are compared with the previous
cycle (reported, not gated).

Usage::

    python scripts/data/spinup_slow_pool_reset.py \\
        --restart cycle1/seg4/restart_1921_d000h00.npz \\
        --tapes cycle1/seg*/lmip_biophys.annual.nc \\
        --output cycle1/restart_reset.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FLUXES = ("a_wood", "wood_litter", "lit_to_som", "som_active_loss",
          "som_slow_loss", "som_passive_loss", "wood_deficit_draw", "wood_fire", "som_active_fire", "wood_harvest")
SLOW_POOLS = ("C_wood", "C_som_active", "C_som_slow", "C_som_passive")
SOIL_VARS = ("theta_soil_top", "T_soil_top")
_DAYS_PER_YEAR = 365.0


def cycle_means(paths, names):
    """Per-column mean over every time slot of every file -> {name: (ncol,)},
    plus the (lat, lon, land_fraction) of the first file."""
    import xarray as xr

    sums, n, grid = {k: 0.0 for k in names}, 0, None
    for p in paths:
        with xr.open_dataset(p, decode_times=False) as ds:
            missing = [k for k in names if k not in ds]
            if missing:
                raise ValueError(f"{p}: tape lacks {missing}")
            for k in names:
                a = np.asarray(ds[k].values, dtype=np.float64)
                sums[k] = sums[k] + a.reshape(a.shape[0], -1).sum(axis=0)
            n += int(ds[names[0]].shape[0])
            g = (np.asarray(ds.lat.values), np.asarray(ds.lon.values),
                 np.asarray(ds.land_fraction.values))
            if grid is None:
                grid = g
            elif not all(np.array_equal(a, b) for a, b in zip(grid, g)):
                raise ValueError(f"{p}: grid differs from {paths[0]}")
    return {k: v / n for k, v in sums.items()}, grid, n


def reset_slow_pools(pools, means, carbon_cfg, *, return_raw=False):
    """Equilibrium wood + SOM pools from cycle means; restart value where none.

    ``pools``: end-of-cycle ``{C_*: (ncol,)}``; ``means``: cycle means of the
    slow pools and fluxes.  Returns the new ``{C_wood, C_som_*}``.
    """
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)     # restart stocks are float64
    from legoesm.land.carbon.config import CarbonState
    from legoesm.land.carbon.fire import clm5_fire_params
    from legoesm.land.carbon.spinup import SlowPoolFluxes, analytic_slow_pool_equilibrium

    every_type = clm5_fire_params(np.eye(17), np.ones(17))
    if np.any(every_type.killed_lit) or np.any(every_type.burnt_som_active):
        raise ValueError("som_active_fire holds more than killed wood, the only part that scales with wood")
    ref = {f: jnp.asarray(pools[f]) for f in CarbonState._fields}
    ref.update({f: jnp.asarray(means[f]) for f in SLOW_POOLS})
    # Wood loses its litter, the respiration it pays (the NPP-deficit draw) and what
    # fire burns or kills: its turnover uses the total loss L.  Of the equilibrium
    # input a_wood the active soil gets the humified part of the litter and of the wood
    # that fire killed (som_active_fire), each by its share of L.  The shared solver
    # hands it cwd_eff * a_wood, so the difference goes into lit_to_som.
    # The litter of harvested trees is in lit_to_som already.
    flux = {f: np.asarray(means[f], dtype=np.float64) for f in FLUXES}
    flux["a_wood"] = np.maximum(flux["a_wood"] - flux["wood_harvest"], 0.0)
    total_loss = flux["wood_litter"] + flux["wood_deficit_draw"] + flux["wood_fire"]
    to_soil = carbon_cfg.cwd_humification_eff * flux["wood_litter"] + flux["som_active_fire"]
    flux["lit_to_som"] = flux["lit_to_som"] + flux["a_wood"] * np.where(
        total_loss > 0.0, to_soil / np.where(total_loss > 0.0, total_loss, 1.0) - carbon_cfg.cwd_humification_eff, 0.0)
    flux["wood_litter"] = total_loss
    eq = analytic_slow_pool_equilibrium(
        CarbonState(**ref),
        SlowPoolFluxes(**{f: jnp.asarray(flux[f]) * _DAYS_PER_YEAR
                          for f in SlowPoolFluxes._fields}),
        carbon_cfg.cwd_humification_eff, carbon_cfg.f_active_to_slow,
        carbon_cfg.f_slow_to_passive)
    loss = {"C_wood": "wood_litter", "C_som_active": "som_active_loss",
            "C_som_slow": "som_slow_loss", "C_som_passive": "som_passive_loss"}
    # A non-finite input anywhere in a column's cascade keeps ALL its slow pools
    # (a NaN upstream loss would otherwise gate the pools below it to zero).
    col_ok = np.all([np.isfinite(np.asarray(means[f])) for f in FLUXES + SLOW_POOLS], axis=0)
    out, raw = {}, {}
    for f in SLOW_POOLS:
        new = raw[f] = np.asarray(getattr(eq, f))
        # eps of analytic_slow_pool_equilibrium: a ~zero-loss pool came back as
        # its cycle MEAN; keep the end-of-cycle restart value there instead.
        ok = col_ok & np.isfinite(new) & (flux[loss[f]] * _DAYS_PER_YEAR > 1e-9)
        out[f] = np.where(ok, new, np.asarray(pools[f]))
    return (out, raw) if return_raw else out


def refused_columns(pools, means, raw, land):
    """{column: [fields]} of land columns with a negative or non-finite restart
    pool, cycle-mean input or equilibrium pool ``raw`` (before the zero-loss /
    non-finite keep); one refuses the whole reset.  The NPP-deficit draw is a
    stock-difference residual whose roundoff can be slightly negative: it is
    checked for finiteness only, and the total wood loss it enters for sign."""
    signed = {**{f"restart {f}": pools[f] for f in pools},
              **{f"mean {f}": means[f] for f in FLUXES + SLOW_POOLS
                 if f != "wood_deficit_draw"},
              "mean wood loss": sum(np.asarray(means[f]) for f in ("wood_litter", "wood_deficit_draw", "wood_fire")),
              **{f"reset {f}": raw[f] for f in SLOW_POOLS}}
    bad = {}
    for name, a in signed.items():
        a = np.asarray(a, dtype=np.float64)
        for c in np.flatnonzero(land & ~(np.isfinite(a) & (a >= 0.0))):
            bad.setdefault(int(c), []).append(name)
    d = np.asarray(means["wood_deficit_draw"], dtype=np.float64)
    for c in np.flatnonzero(land & ~np.isfinite(d)):
        bad.setdefault(int(c), []).append("mean wood_deficit_draw")
    return bad


def cell_area_m2(lat_deg, lon_deg):
    """(nlat, nlon) cell areas of the model's own lat-lon grid, checked against
    the tape's cell centres."""
    from legoesm.grids.latlon import create_latlon_grid

    g = create_latlon_grid(lat_deg.size)
    if not (np.allclose(np.rad2deg(np.asarray(g.lat2d)[:, 0]), lat_deg)
            and np.asarray(g.area).shape == (lat_deg.size, lon_deg.size)):
        raise ValueError("tape grid is not the model's lat-lon grid")
    return np.asarray(g.area, dtype=np.float64)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--restart", required=True, help="end-of-cycle restart .npz")
    ap.add_argument("--tapes", nargs="+", required=True, help="the cycle's annual tape files")
    ap.add_argument("--previous-tapes", nargs="*", default=[],
                    help="previous cycle's annual tapes (soil repeat report)")
    ap.add_argument("--output", required=True, help="reset restart .npz to write")
    args = ap.parse_args(argv)

    from legoesm.land.carbon.config import CarbonConfig, CarbonState

    carbon_cfg = CarbonConfig()   # the driver runs the default CarbonConfig
    rs = np.load(args.restart, allow_pickle=False)
    payload = {k: rs[k] for k in rs.files}
    pools = {f: np.asarray(payload[f"carbon_{f}"], dtype=np.float64)
             for f in CarbonState._fields}
    means, (lat, lon, lf), n_slots = cycle_means(args.tapes, FLUXES + SLOW_POOLS)
    if means["C_wood"].shape != pools["C_wood"].shape:
        raise ValueError("tape columns do not match restart columns")
    new, raw = reset_slow_pools(pools, means, carbon_cfg, return_raw=True)
    land = lf.reshape(-1) > 0
    bad = refused_columns(pools, means, raw, land)
    new = {f: np.where(land, new[f], pools[f]) for f in SLOW_POOLS}   # non-land kept
    if bad:
        lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
        lat2, lon2 = lat2.reshape(-1), lon2.reshape(-1)
        for c, fields in bad.items():
            print(f"REFUSED column {c} (lat {lat2[c]:.2f}, lon {lon2[c]:.2f}): "
                  f"negative or non-finite {', '.join(fields)}")
        print(f"reset refused: {len(bad)} land column(s); nothing written")
        return 2

    w = (cell_area_m2(lat, lon) * lf).reshape(-1)[land] / 1e15   # m2 -> PgC per gC/m2
    delta = {f: float(np.sum((new[f] - pools[f])[land] * w)) for f in SLOW_POOLS}
    for f in SLOW_POOLS:
        print(f"{f:14s} {np.sum(pools[f][land] * w):9.2f} -> {np.sum(new[f][land] * w):9.2f} PgC "
              f"(reset adds {delta[f]:+.2f})")
    analytic_reset = sum(delta.values())
    print(f"ledger term analytic_reset: {analytic_reset:+.4f} PgC "
          f"({n_slots} annual slots averaged)")

    if args.previous_tapes:
        cur, _, _ = cycle_means(args.tapes, SOIL_VARS)
        prev, _, _ = cycle_means(args.previous_tapes, SOIL_VARS)
        for v in SOIL_VARS:
            d = np.abs(cur[v] - prev[v])[land]
            if not np.all(np.isfinite(d)):
                print(f"cycle-to-cycle |d {v}|: {int(np.sum(~np.isfinite(d)))} "
                      "land columns non-finite")
                continue
            print(f"cycle-to-cycle |d {v}|: max {np.max(d):.4g}, "
                  f"land-area mean {np.sum(d * w) / np.sum(w):.4g}")

    for f in SLOW_POOLS:
        payload[f"carbon_{f}"] = new[f]
    meta = json.loads(str(payload["metadata_json"]))
    meta["carbon_slow_pool_reset"] = {
        "from_restart": str(args.restart), "tapes": [str(p) for p in args.tapes],
        "n_annual_slots": n_slots, "added_PgC": delta,
        "ledger": {"analytic_reset_PgC": analytic_reset},
        "cwd_humification_eff": carbon_cfg.cwd_humification_eff,
        "f_active_to_slow": carbon_cfg.f_active_to_slow,
        "f_slow_to_passive": carbon_cfg.f_slow_to_passive,
    }
    payload["metadata_json"] = np.asarray(json.dumps(meta))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **payload)
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
