"""Net zonal force, torque and kinetic-energy work of the lateral-viscosity (A_h)
term on a saved OceanBench state, for several viscosity shapes and both
placements of the latitude factors.

Every output carries the producing git SHA and the sha256 of each input.

Usage (one GPU, via SLURM):
    python scripts/validate/ocean_fidelity/oceanbench_viscosity_momentum.py \
        --run-meta RUN/run_meta.json --state-npz SCORE/eval_fields.npz \
        --params-jsonl START.jsonl --setup-dir SCRATCH --out-json OUT.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

CASES = (
    ("uniform A, no cos", dict(A_h_lat_scaling=False, A_h_eq_boost=1.0, A_h_scale_placement="outside")),
    ("cos only, outside", dict(A_h_eq_boost=1.0, A_h_scale_placement="outside")),
    ("cos + 4x/5deg, outside", dict(A_h_eq_boost=4.0, A_h_eq_sigma_deg=5.0, A_h_scale_placement="outside")),
    ("cos only, inside", dict(A_h_eq_boost=1.0, A_h_scale_placement="inside")),
    ("cos + 4x/5deg, inside", dict(A_h_eq_boost=4.0, A_h_eq_sigma_deg=5.0, A_h_scale_placement="inside")),
)


def momentum_summary(fu, fv, U, V, lat, ocean_area):
    """fu (n_lat, n_lon, nz) and fv (n_lat+1, n_lon, nz): A_h force per cell [N];
    U, V the velocities on the same faces [m/s]; lat [rad]; ocean_area (n_lat,) [m2]."""
    c = np.cos(lat)[:, None, None]
    torque, gross = float((fu * c).sum()), float(np.abs(fu * c).sum())
    work_rows = (fu * U).sum((1, 2))
    return {
        "net_zonal_force_N": float(fu.sum()),
        "torque_share_of_gross": torque / gross,
        "force_per_ocean_area_Pa": float(fu.sum()) / float(ocean_area.sum()),
        "ke_work_TW": float((fu * U).sum() + (fv * V).sum()) / 1e12,
        "positive_work_lat_rows": int((work_rows > 0).sum()),
        "finite": bool(np.isfinite(fu).all() and np.isfinite(fv).all()),
    }


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("--run-meta", "--state-npz", "--params-jsonl", "--setup-dir", "--out-json"):
        ap.add_argument(a, required=True)
    args = ap.parse_args(argv)

    os.environ.setdefault("DIAG_OMIP_ARGV", "")
    from legoesm import constants as C
    from legoesm.ocean.fidelity.provenance import git_sha
    import legoesm.training.oras5_ocean as O
    from scripts.run import train_ocean_wb_physics as T

    stamp = {"git_sha": git_sha(),
             "inputs": {p: _sha256(p) for p in (args.run_meta, args.state_npz, args.params_jsonl)}}
    omip_argv = json.load(open(args.run_meta))["omip_argv"]
    omip_argv[omip_argv.index("--output") + 1] = str(Path(args.setup_dir) / "setup")
    model, st, grid, _z, dt = T.capture_model(omip_argv)
    f = np.load(args.state_npz)
    st = O.set_state_fields(st, {k: f["trained_" + k] for k in ("T", "S", "u", "v", "eta")})
    params = json.loads(open(args.params_jsonl).readline())["params"]

    R = float(grid.radius)
    lat = np.asarray(grid.lat, dtype=np.float64)
    lat = lat if np.abs(lat).max() < 2 else np.deg2rad(lat)
    n_lat, n_lon = lat.size, int(grid.n_lon)
    dl = np.pi / n_lat
    h = np.asarray(model.z_coord.h_partial) * f["wet3"]
    hu = np.minimum(h, np.roll(h, 1, 1))
    area = (R * dl) ** 2 * np.cos(lat)[:, None, None]
    latv = np.concatenate([[lat[0] - dl / 2], lat + dl / 2])
    hv = np.zeros((n_lat + 1, n_lon, h.shape[2]))
    hv[1:-1] = np.minimum(h[:-1], h[1:])
    areav = (R * dl) ** 2 * np.clip(np.cos(latv), 0, None)[:, None, None]
    U, V = f["trained_u"][:, :n_lon], f["trained_v"]
    ocean_area = (area[..., 0] * (hu[..., 0] > 0)).sum(1)

    results = {}
    for name, kw in CASES:
        _, dg = model.tendencies_with_diagnostics(
            st, dt=dt, config=model.config.replace_flat(**params, **kw))
        a_u, a_v = (np.asarray(getattr(x, "data", x)) for x in (dg.Ah_lap_u, dg.Ah_lap_v))
        fu = C.rho_ocean * a_u[:, :n_lon] * hu * area
        fv = C.rho_ocean * a_v * hv * areav
        results[name] = momentum_summary(fu, fv, U, V, lat, ocean_area)
        print(name, results[name], flush=True)
    Path(args.out_json).write_text(json.dumps({**stamp, "cases": results}, indent=1))
    print("MOMENTUM_DONE", stamp["git_sha"])


if __name__ == "__main__":
    main()
