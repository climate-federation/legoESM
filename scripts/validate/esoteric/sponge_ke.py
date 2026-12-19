"""Kinetic energy removed by the MPAS top Rayleigh sponge, from atmosphere checkpoints.

The sponge multiplies every edge-normal wind by exp(-k_lev*dt) after each step
(model_driver, ``_sponge_decay``), with k_lev = k_max * sigma_sponge_taper(sigma_full,
sigma_top), and returns no heat. The TRiSK cell kinetic energy (Ringler 2010 eq. 63,
the model's ``kinetic_energy_cell_3d``) is quadratic in the edge winds, so one step
removes exactly (1 - exp(-2 k dt)) of each level's KE; this script reports that loss
per second, mass-weighted with the hydrostatic layer dp/g and averaged over the sphere.
It is a sponge-only estimate from the saved state: one sponge multiply applied to the
checkpoint winds (which are already damped; undoing the last multiply instead would give
expm1(2 k dt), larger by 2 k dt ~ 1e-3 relative at 0.2/day and dt 225 s).

The mesh is the run's own saved, hash-pinned grid.mpas_mesh_file (same cells and edges in
the same order on every machine). A run whose mesh was regenerated from grid.resolution
is refused: a regenerated SCVT mesh is not bitwise portable (its cell order moves across
machines), and the checkpoint carries nothing that could prove the order matches.
Provenance (this script's git SHA, the run's commit, sha256 of every input) is printed.

Usage: sponge_ke.py RUN_OUT_DIR DAY [DAY ...]
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from _common import apply_run_precision, find_key, load_manifest

TOP_LEVELS_PRINTED = 8


def sponge_rate_per_s(sigma_full, coeff_per_day, sigma_top):
    """Rayleigh rate k [1/s] per level, the expression the MPAS lane applies."""
    from legoesm.core.sponge import sigma_sponge_taper

    k_max = coeff_per_day / 86400.0
    return np.asarray(k_max * sigma_sponge_taper(np.asarray(sigma_full), max(sigma_top, 1e-6)), np.float64)


def sponge_ke_loss(u_edge, p_s, mesh, coord, coeff_per_day, sigma_top, dt):
    """Per-level KE loss [W/m2 of sphere], shape (nlev,), for one state."""
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d

    k = sponge_rate_per_s(coord.sigma_full, coeff_per_day, sigma_top)
    lost_per_s = -np.expm1(-2.0 * k * dt) / dt                       # (nlev,)
    ke = np.asarray(kinetic_energy_cell_3d(jnp.asarray(u_edge), mesh))  # J/kg
    dp = np.asarray(coord.layer_thickness_dp(jnp.asarray(p_s)))        # Pa
    area = np.asarray(mesh.areaCell)
    col = np.tensordot(area, ke * dp / constants.g, axes=(0, 0)) / area.sum()  # J/m2 per level
    return col * lost_per_s


def _vertical_coord(cfg, meta_vgrid):
    from legoesm.grids.vertical import make_cam6_l32_levels

    name = find_key(cfg, "vertical_coord")
    if name != "cam_l32":
        raise ValueError(f"vertical_coord {name!r}: only cam_l32 is rebuilt here")
    coord = make_cam6_l32_levels()
    ref = np.stack([np.asarray(coord.A_half, np.float64), np.asarray(coord.B_half, np.float64)])
    if meta_vgrid.shape != ref.shape or not np.allclose(meta_vgrid, ref, rtol=0.0, atol=5e-7):
        raise ValueError("checkpoint meta_vgrid differs from CAM6 L32")
    return coord


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv):
    from legoesm import constants
    from legoesm.grids.voronoi_mesh_file import load_voronoi_mesh_for_run
    from legoesm.io.git_provenance import git_provenance

    out, days = Path(argv[0]), [int(d) for d in argv[1:]]
    if not days:
        raise SystemExit("give at least one checkpoint day")
    cfg = json.loads((out / "experiment_config.json").read_text())
    if find_key(cfg, "sponge_enabled") is not True:
        raise SystemExit("run has sponge_enabled != true: nothing to measure")
    coeff, sig_top = float(find_key(cfg, "sponge_coeff_per_day")), float(find_key(cfg, "sponge_sigma_top"))
    dt = float(cfg["dycore"]["dt"])
    if cfg["grid"]["grid_type"] != "mpas":
        raise SystemExit(f"grid_type {cfg['grid']['grid_type']!r}: only MPAS runs")
    mesh_file = cfg["grid"].get("mpas_mesh_file")
    if not mesh_file:
        raise SystemExit("run regenerated its mesh (no grid.mpas_mesh_file): its cell/edge order "
                         "cannot be reproduced here, so the KE would use the wrong geometry")
    level = int(cfg["grid"]["resolution"])
    manifest = load_manifest(out)
    prec = apply_run_precision(manifest)
    mesh = load_voronoi_mesh_for_run(
        mesh_file, resolution=level, expected_sha256=cfg["grid"].get("mpas_mesh_sha256", ""),
        radius=constants.R_earth, variable=bool(cfg["grid"].get("mpas_mesh_variable", False)))
    gp = git_provenance(__file__)
    print(f"provenance: probe {gp.commit or 'unknown'}{' (dirty)' if gp.dirty else ''}, run commit "
          f"{(manifest.get('legoESM') or {}).get('commit') or 'unknown'}, "
          f"config {out / 'experiment_config.json'} sha256 {_sha256(out / 'experiment_config.json')}, "
          f"mesh {mesh_file} sha256 {cfg['grid']['mpas_mesh_sha256']}")
    print(f"sponge {coeff:g}/day above sigma {sig_top:g}, dt {dt:g} s, mesh level {level}, precision {prec}")
    totals = []
    for d in days:
        ck_path = out / f"checkpoint_day_{d:04d}.npz"
        print(f"input {ck_path} sha256 {_sha256(ck_path)}")
        ck = np.load(ck_path, allow_pickle=True)
        if float(ck["day"]) != float(d):
            raise ValueError(f"checkpoint_day_{d:04d} is stamped day {float(ck['day']):g}")
        u, ps = np.asarray(ck["u"]), np.asarray(ck["p_s"])
        if u.shape[0] != mesh.nEdges or ps.shape[0] != mesh.nCells:
            raise ValueError(f"layout mismatch: u {u.shape}, p_s {ps.shape}")
        if not (np.all(np.isfinite(u)) and np.all(np.isfinite(ps))):
            raise ValueError(f"non-finite state on day {d}")
        coord = _vertical_coord(cfg, np.asarray(ck["meta_vgrid"], np.float64))
        lv = sponge_ke_loss(u, ps, mesh, coord, coeff, sig_top, dt)
        totals.append(lv.sum())
        print(f"day {d:4d}  KE loss {lv.sum():.4f} W/m2  by level k=0..{TOP_LEVELS_PRINTED - 1}: "
              + " ".join(f"{x:.4f}" for x in lv[:TOP_LEVELS_PRINTED]))
    t = np.array(totals)
    print(f"snapshot mean {t.mean():.4f} W/m2, min {t.min():.4f}, max {t.max():.4f} over {len(t)} "
          f"checkpoints (days {days[0]}..{days[-1]})")


if __name__ == "__main__":
    main(sys.argv[1:])
