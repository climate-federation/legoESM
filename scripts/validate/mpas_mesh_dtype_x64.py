"""Measure what the float32 MPAS mesh does to x64 runs on the default policy (#2768).

Under ``JAX_ENABLE_X64=1`` with the DEFAULT precision policy (fp32 storage,
i.e. no ``apply_precision`` call -- every pytest run), Voronoi mesh geometry
is stored in float32.  This probe records:

* the dtype of every float mesh field under the default and fp64 policies,
  and the max relative change float64 -> float32 per field;
* the leaf dtypes of a baroclinic-wave state built on the default mesh;
* the MPAS PE prognostics after N steps from ONE float64 state, stepped on
  the float32 mesh vs the float64 mesh (max |diff| / max |field|), and the
  area-weighted surface-pressure (mass) change on each mesh.

Writes JSON (with git SHA) and an npz of the per-step differences.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    import jax
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_mpas

    default_storage = str(np.dtype(get_policy().storage))
    m32 = create_voronoi_mesh(4)
    sigma = create_sigma_coordinate(8)
    s_mixed = baroclinic_wave_init_mpas(m32, sigma, perturbed=True)
    set_policy(PrecisionPolicy.fp64())
    m64 = create_voronoi_mesh(4)
    s64 = baroclinic_wave_init_mpas(m64, sigma, perturbed=True)

    fields = {}
    for k in m64._fields:
        v64, v32 = getattr(m64, k), getattr(m32, k)
        if getattr(v64, "dtype", None) is None or np.dtype(v64.dtype).kind != "f":
            continue
        x64, x32 = np.asarray(v64, np.float64), np.asarray(v32, np.float64)
        sc = max(float(np.max(np.abs(x64))), 1e-300)
        fields[k] = dict(dtype_default=str(np.asarray(v32).dtype),
                         dtype_fp64=str(np.asarray(v64).dtype),
                         max_rel=float(np.max(np.abs(x32 - x64)) / sc))
    state_dtypes = {
        p: str(np.asarray(l).dtype) for p, l in
        ((jax.tree_util.keystr(kp), l) for kp, l in
         jax.tree_util.tree_flatten_with_path(s_mixed)[0])}

    cfg = MPASPrimitiveEquationConfig()
    dt = 600.0
    runs = {}
    for tag, mesh in (("mesh_fp64", m64), ("mesh_fp32", m32)):
        model = MPASPrimitiveEquationModel(mesh, sigma, cfg)
        s, traj = s64, []
        for _ in range(a.steps):
            s = model.step(s, dt)
            traj.append({k: np.asarray(getattr(s, k).data, np.float64)
                         for k in ("u", "T", "p_s")})
        runs[tag] = traj
    rel = {k: [float(np.max(np.abs(r32[k] - r64[k]))
                     / np.max(np.abs(r64[k])))
               for r32, r64 in zip(runs["mesh_fp32"], runs["mesh_fp64"])]
           for k in ("u", "T", "p_s")}
    # Each arm's mass on its OWN cell areas (the fixer conserves against those).
    area = {"mesh_fp64": np.asarray(m64.areaCell, np.float64),
            "mesh_fp32": np.asarray(m32.areaCell, np.float64)}
    ps0 = np.asarray(s64.p_s.data, np.float64)
    mass = {tag: [float(np.sum(area[tag] * r["p_s"])
                        / np.sum(area[tag] * ps0) - 1.0) for r in traj]
            for tag, traj in runs.items()}
    out_dtypes = {tag: str(np.asarray(
        MPASPrimitiveEquationModel(mesh, sigma, cfg).step(s64, dt).T.data).dtype)
        for tag, mesh in (("mesh_fp64", m64), ("mesh_fp32", m32))}
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                         text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    res = dict(sha=sha, default_policy_storage=default_storage,
               integrator=cfg.time_integrator, dt=dt, n_cells=m64.nCells,
               nlev=8, steps=a.steps, mesh_fields=fields,
               state_on_default_mesh_dtypes=state_dtypes,
               step_output_T_dtype=out_dtypes, rel_diff=rel, rel_mass_change=mass)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: res[k] for k in (
        "default_policy_storage", "state_on_default_mesh_dtypes",
        "step_output_T_dtype")}, indent=1))
    print("rel_diff last step", {k: v[-1] for k, v in rel.items()})
    print("mass", {k: v[-1] for k, v in mass.items()})


if __name__ == "__main__":
    main()
