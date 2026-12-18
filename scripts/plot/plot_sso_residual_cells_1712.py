#!/usr/bin/env python
"""#1712: per-cell sgh on a pinned MPAS mesh -- old block file vs cell
footprint std vs residual below an effective-resolution cutoff.

Builds the footprint and residual fields with
``scripts/data/build_subgrid_orography_cells.py`` (one source read, the
residual derived from the same footprint moments), prints area-weighted
<sgh^2> ratios (the launch-stress scaling tau_0 ~ sgh^2, before the Froude
cap) against the old field, and plots zonal means. With --model-topography,
also evaluates RMS about the actual file-based model terrain, using the same
loader, mask and smoothing count as the driver. This is a static diagnostic,
not evidence for drag retuning or production adoption. Subtracting a terrain
value constant inside a cell leaves central variance unchanged; RMS additionally
contains the squared difference between the fine-terrain mean and model height.

    plot_sso_residual_cells_1712.py --mesh-file M.npz --mesh-sha256 H \
        --source etopo_0p25.nc --var elevation --old-cells sgh_old_cells.npz \
        --out-dir DIR [--cutoff-dx 3.5]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OKABE = {"old": "#000000", "foot": "#E69F00", "resid": "#0072B2", "model": "#009E73"}
BANDS = {"global": (-90, 90), "30-70N": (30, 70), "40-60S": (-60, -40)}


def ratios(fields, lat_deg, area, land):
    out = {}
    for band, (lo, hi) in BANDS.items():
        m = (lat_deg >= lo) & (lat_deg <= hi) & land
        ref = np.sum(area[m] * fields["old"][m] ** 2)
        if not ref > 0.0:   # empty band or zero baseline: no ratio exists
            raise ValueError(f"band {band}: baseline <sgh^2> is {ref!r}")
        out[band] = {k: float(np.sum(area[m] * v[m] ** 2) / ref) for k, v in fields.items()}
    return out


def zonal(v, lat_deg, area, edges):
    n = len(edges) - 1
    i = np.clip(np.digitize(lat_deg, edges) - 1, 0, n - 1)   # 90N in the last bin
    w = np.bincount(i, weights=area, minlength=n)[:n]
    with np.errstate(invalid="ignore", divide="ignore"):   # empty bin -> NaN, not 0
        return np.where(w > 0, np.bincount(i, weights=area * v, minlength=n)[:n] / w, np.nan)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mesh-file", required=True)
    p.add_argument("--mesh-sha256", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--var", default="z")
    p.add_argument("--old-cells", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cutoff-dx", type=float, default=3.5)
    p.add_argument("--precision", choices=("fp32", "fp64"), default=None,
                   help="mesh precision policy; explicit for model-terrain comparisons")
    p.add_argument("--model-topography", help="actual model elevation source [m], file-based lane")
    p.add_argument("--model-land-mask-file", default="",
                   help="actual model mask; empty uses the terrain-derived fraction")
    p.add_argument("--model-smoothing-passes", type=int, default=None,
                   help="actual model's topo_smoothing; required with --model-topography")
    a = p.parse_args(argv)
    if a.model_topography:
        if a.precision is None:
            p.error("--model-topography requires explicit --precision")
        if a.model_smoothing_passes is None or a.model_smoothing_passes < 0:
            p.error("--model-topography requires --model-smoothing-passes >= 0")
    elif a.model_land_mask_file or a.model_smoothing_passes is not None:
        p.error("model mask/smoothing requires --model-topography")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
    from build_subgrid_orography_cells import build
    from legoesm.grids.voronoi_mesh_file import load_voronoi_mesh
    from legoesm.grids.topography import load_subgrid_orography_cells
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    if a.precision is not None:
        set_policy(getattr(PrecisionPolicy, a.precision)())
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"sgh_resid{a.cutoff_dx:g}dx_cells.npz")
    resid, mean, _ = build(a.mesh_file, a.mesh_sha256, a.source, out, var=a.var,
                        resolved_cutoff_dx=a.cutoff_dx)
    with np.load(out) as d:
        foot = np.asarray(d["sgh_footprint"], dtype=np.float64)
    mesh = load_voronoi_mesh(a.mesh_file, expected_sha256=a.mesh_sha256)
    old = load_subgrid_orography_cells(a.old_cells, foot.size, a.mesh_sha256)
    lat = np.rad2deg(np.asarray(mesh.latCell, dtype=np.float64))
    area = np.asarray(mesh.areaCell, dtype=np.float64)
    fields = {"old": old, "foot": foot, "resid": resid}
    model_record = None
    if a.model_topography:
        from legoesm import constants
        from legoesm.grids.topography import TopographyConfig, load_real_topography
        phis, f_land = load_real_topography(mesh, config=TopographyConfig(
            source="file", path=a.model_topography,
            land_mask_path=a.model_land_mask_file,
            smoothing_passes=a.model_smoothing_passes))
        model_height = np.asarray(phis, dtype=np.float64).ravel() / constants.g
        if model_height.shape != mean.shape or not np.all(np.isfinite(model_height)):
            raise ValueError("model terrain must be finite and match the pinned mesh")
        fields["model"] = np.hypot(foot, mean - model_height)
        model_record = {"topography": os.path.abspath(a.model_topography),
                        "land_mask_file": os.path.abspath(a.model_land_mask_file)
                        if a.model_land_mask_file else "",
                        "smoothing_passes": a.model_smoothing_passes,
                        "loader": "load_real_topography (file-based MPAS driver path)",
                        "n_model_land_cells": int(np.count_nonzero(np.asarray(f_land) > 0))}
    # land proxy: cells whose mean max(z, 0) is > 0 (ocean residuals next to
    # high land are > 0 but the model's land fraction removes them at launch)
    land = mean > 0.0
    if not land.any():
        raise SystemExit("no cell with mean elevation > 0")
    fields = {k: np.where(land, v, 0.0) for k, v in fields.items()}
    r = ratios(fields, lat, area, land)
    mean_land = {k: float(np.sum(area[land] * v[land]) / np.sum(area[land]))
                 for k, v in fields.items()}
    rec = {"n_cells": int(foot.size), "cutoff_dx": a.cutoff_dx,
           "sgh2_ratio_vs_old": r, "mean_sgh_land_m": mean_land,
           "land_proxy": "cell mean max(z,0) > 0", "mesh_file": os.path.abspath(a.mesh_file),
           "mesh_sha256": a.mesh_sha256, "source": os.path.abspath(a.source),
           "old_cells": os.path.abspath(a.old_cells)}
    rec["created_utc"] = datetime.now(timezone.utc).isoformat()
    rec["source_var"] = a.var
    rec["jax_platforms"] = os.environ.get("JAX_PLATFORMS", "")
    rec["mesh_storage_dtype"] = str(np.dtype(get_policy().storage))
    rec["model_terrain"] = model_record
    rec["statistic"] = "RMS about a cell-constant terrain; central variance equals footprint variance"
    rec["git_sha"] = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"],
        cwd=Path(__file__).resolve().parents[2], text=True).strip()
    rec["git_dirty"] = bool(subprocess.check_output(
        ["git", "-c", "safe.directory=*", "status", "--porcelain", "--untracked-files=no"],
        cwd=Path(__file__).resolve().parents[2], text=True).strip())
    inputs = [a.mesh_file, a.source, a.old_cells]
    if a.model_topography:
        inputs.append(a.model_topography)
    if a.model_land_mask_file:
        inputs.append(a.model_land_mask_file)
    rec["input_sha256"] = {}
    for path in inputs:
        with open(path, "rb") as stream:
            rec["input_sha256"][os.path.abspath(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    if model_record is not None:
        # Same population and weighting as the established global comparison.
        rec["top_hat_minus_model_mse_land_m2"] = float(np.sum(
            area[land] * (fields["resid"][land] ** 2 - fields["model"][land] ** 2))
            / np.sum(area[land]))
    print(json.dumps(rec, indent=1))
    with open(os.path.join(a.out_dir, "sgh_ratios_1712.json"), "x") as stream:
        json.dump(rec, stream, indent=1)

    edges = np.arange(-90.0, 90.1, 5.0)
    mid = 0.5 * (edges[1:] + edges[:-1])
    lab = {"old": f"old: {os.path.basename(a.old_cells)}",
           "foot": f"cell-footprint std of {os.path.basename(a.source)}",
           "resid": f"residual below {a.cutoff_dx:g}-dx top-hat (this PR)"}
    lab["model"] = "RMS about actual model terrain (configured file/mask/smoothing)"
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k, v in fields.items():
        ax[0].plot(mid, zonal(v, lat, area, edges), color=OKABE[k], label=lab[k])
        ax[1].plot(mid, zonal(v ** 2, lat, area, edges) / 1e4, color=OKABE[k])
    ax[0].set_ylabel("zonal-mean sgh [m] (cells with mean elev. 0 set to 0)")
    ax[1].set_ylabel(r"zonal-mean sgh$^2$ [10$^4$ m$^2$]  ($\tau_0\propto$ sgh$^2$)")
    for x in ax:
        x.set_xlabel("latitude [deg N]")
        x.set_xlim(-90, 90)
        x.grid(alpha=0.3)
    ax[0].legend(fontsize=7, loc="upper left")
    g = r["global"]
    fig.suptitle(f"#1712 per-cell sgh, mesh {os.path.basename(a.mesh_file)}, {foot.size} cells, "
                 f"real terrain, static field, land proxy -- global <sgh^2> vs old: footprint "
                 f"{g['foot']:.2f}x, residual {g['resid']:.2f}x", fontsize=9)
    fig.tight_layout()
    png = os.path.join(a.out_dir, "sso_residual_cells_1712.png")
    with open(png, "xb") as stream:
        fig.savefig(stream, format="png", dpi=130)
    plt.close(fig)
    print("wrote", png)


if __name__ == "__main__":
    main()
