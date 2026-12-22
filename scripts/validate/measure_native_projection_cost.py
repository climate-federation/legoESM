#!/usr/bin/env python
"""What closing the budgets on the emulator's grid does to EXACT dycore output.

The dycore conserves air, vapour and closed energy on its cube, but remapped
input and output need not have equal totals on the Gaussian grid.  The stores
are fp32, so the cube's change is reported twice: from the fp64 budgets of
the run, and from the stored state, which is what the remap starts from.  For each
pair this remaps both native states, reports the totals' change over the
step on both grids, applies the emulator's final step
(``conserve_native_totals``) to the exact output, and compares the change it
makes with each field's spread per level (the 1 % accuracy target).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]


def _script(rel):
    spec = importlib.util.spec_from_file_location(Path(rel).stem, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def projection_cost(start, end, geometry, q_width, hours):
    """``(record, cost)``: budget changes and corrections, and per field the
    area-weighted RMSE of the correction over the output's spread, per level
    (None where the output has no spread)."""
    from legoesm.ml.conservation import conserve_native_totals, native_totals
    area = np.asarray(geometry[3], dtype=np.float64)
    a, b = (native_totals(s, *geometry) for s in (start, end))
    fixed = conserve_native_totals(end, a, *geometry, q_width=q_width)
    after = native_totals(fixed, *geometry)
    mean = lambda x: np.einsum("ij,ij...->...", area / area.sum(), np.asarray(x))  # noqa: E731
    cost = {}
    for k, y in end.items():
        spread = np.sqrt(mean((y - mean(y)) ** 2))
        rmse = np.sqrt(mean((np.asarray(fixed[k]) - y) ** 2))
        # None: a level without spread has no relative error
        cost[k] = [float(r / s) if s > 0 else None
                   for r, s in zip(np.atleast_1d(rmse), np.atleast_1d(spread))]
    flux = area.sum() * 3600.0 * hours
    return dict(
        air_rel=float(b["air"] / a["air"] - 1), vapour_rel=float(b["vapour"] / a["vapour"] - 1),
        energy_w_m2=float((b["energy"] - a["energy"]) / flux),
        energy_after_w_m2=float((after["energy"] - a["energy"]) / flux),
        ps_increment_pa=float(mean(fixed["ps"] - end["ps"])),
        t_increment_k=float(mean(fixed["t"] - end["t"]).mean())), cost


def worst_cost(costs, name):
    """Per level the largest defined cost over the samples; NaN if none is."""
    x = np.array([c[name] for c in costs], dtype=float)
    worst = np.where(np.isnan(x), -np.inf, x).max(axis=0)
    return np.where(np.isneginf(worst), np.nan, worst)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stores", nargs="+", required=True)
    ap.add_argument("--n-max", type=int, required=True)
    ap.add_argument("--dealiasing", required=True)
    ap.add_argument("--q-width", type=float, required=True)
    ap.add_argument("--out", required=True, help="path stem of the .json and .png")
    args = ap.parse_args(argv)

    import jax
    import xarray as xr
    jax.config.update("jax_enable_x64", True)
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64())
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoConfig, FV3DuoDynamicsModel
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    from legoesm.grids.factory import create_fv3_duo_grid
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    probe = _script("scripts/bench/bench_fv3_duo_era5_nh_3h.py")
    remap = _script("scripts/data/remap_fv3_duo_pairs_to_gaussian.py")

    src = Path(args.stores[0]).parent
    settings = json.loads((src / "settings.json").read_text())
    static = np.load(src / "grid_static.npz")
    n = settings["resolution"]
    ng = 3
    height = np.asarray(static["surface_height_m"], dtype=np.float64).reshape(6, n, n)
    cube = create_fv3_duo_grid(n, ng, phis6=FV3_GRAV * np.pad(
        height, ((0, 0), (ng, ng), (ng, ng)), mode="edge"))
    dyn = FV3DuoDynamicsModel(cube, FV3DuoConfig(hydrostatic=False, km=settings["km"],
                                                 eta=settings["eta"]))
    view = probe.make_view(dyn, stack_held_suarez_metrics(cube.ctx_np)[0])
    grid, weights = remap.build_remap(static["lon_deg"], static["lat_deg"],
                                      args.n_max, args.dealiasing)
    lon, lat = (np.deg2rad(static[k]).reshape(6, n, n) for k in ("lon_deg", "lat_deg"))
    phis = FV3_GRAV * remap.remap_scalar(
        height, weights)
    geometry = (phis, static["ak_pa"], static["bk"], np.asarray(grid.grid_area, dtype=np.float64))
    ci = slice(cube.ng, cube.ng + n)

    def on_gaussian(ds, tag):
        full = {k: np.asarray(ds[f"{tag}_{k}"].values, dtype=np.float64)
                for k in ("delp", "delz", "pt", "w", "q", "u", "v")}
        budget = probe.budgets(dyn, {"state": full, "q": [np.asarray(
            ds[f"{tag}_q"].values, dtype=np.float64)]}, view)
        winds = [np.asarray(x)[:, ci, ci] for x in view(full)[:2]]
        inner = {k: full[k] if k == "delz" else full[k][:, ci, ci]
                 for k in ("delp", "delz", "pt", "w", "q")}
        return remap.remap_native(inner, winds, float(static["ptop_pa"]), lon, lat, grid,
                                  weights), budget["closed_energy"]

    records, costs = [], []
    for store in args.stores:
        ds = xr.open_zarr(store)
        (start, e0), (end, e1) = on_gaussian(ds, "in_state"), on_gaussian(ds, "state")
        rec, cost = projection_cost(start, end, geometry, args.q_width, float(ds.attrs["hours"]))
        sample = json.loads(ds.attrs["sample"])
        flux = 3600.0 * ds.attrs["hours"] * np.asarray(static["area_m2"], np.float64).sum()
        rec.update(store=store, cube_stored_energy_w_m2=float((e1 - e0) / flux),
                   cube_energy_w_m2=float((sample["budgets_end"]["closed_energy"]
                                           - sample["budgets_start"]["closed_energy"]) / flux))
        records.append(rec)
        costs.append(cost)
        print(json.dumps(rec), {k: f"{100 * np.nanmax(np.array(v, dtype=float)):.2e} %"
                                for k, v in cost.items()}, flush=True)
    Path(args.out + ".json").write_text(json.dumps(
        dict(args=vars(args), records=records, cost=costs), indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5))
    for i, (key, c, label) in enumerate((
            ("cube_energy_w_m2", "#0072B2", "dycore's cube, 64-bit run"),
            ("cube_stored_energy_w_m2", "#009E73", "dycore's cube, 32-bit store"),
            ("energy_w_m2", "#D55E00", "emulator's Gaussian grid"))):
        ax.bar(np.arange(len(records)) + 0.27 * (i - 1), [r[key] for r in records], 0.27,
               color=c, label=label)
    ax.set(xlabel="sample", ylabel="energy change over the step (W/m²)")
    ax.legend()
    p_mid = np.diff(static["ak_pa"]) / 2 + static["ak_pa"][:-1] + 1e5 * (
        static["bk"][:-1] + np.diff(static["bk"]) / 2)
    for k, c in (("t", "#D55E00"), ("q", "#009E73")):
        bx.plot(100 * worst_cost(costs, k), p_mid / 100, color=c, label=k)
    bx.axvline(1.0, color="k", ls="--", label="1 % target")
    bx.set(xscale="log", yscale="log", xlabel="largest correction / field spread (%)",
           ylabel="pressure (hPa)")
    bx.invert_yaxis()
    bx.legend()
    fig.suptitle(f"Closing budgets on exact dycore output: C{n} L{settings['km']}, "
                 f"{settings['hours']:g} h, {len(records)} samples")
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=150)


if __name__ == "__main__":
    main()
