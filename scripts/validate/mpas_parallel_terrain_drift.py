"""Measure static-terrain drift through the MPI and sharded MPAS PE steps (#2766).

The serial MPAS lanes pin ``phis`` (#2764); this probe measures the two
parallel step paths: the mpi4jax step (``--arm mpi``, run under 2 ranks) and
the shard_map step on 4 CPU devices, default and wide-halo
(``--arm sharded_default|sharded_wide``).  Per integrator and precision it
records, after ONE step over an isolated 2 km mountain:

* ``max_ulp`` / ``n_moved``: largest terrain change in units of the local
  float spacing, and how many owned cells moved;
* ``stage_variants``: how many distinct terrain arrays the stage tendencies
  saw, minus the number of ranks/devices (0 = every stage saw the input).

and saves the fp64 5-step prognostics (``--npz``) so a before/after pair can
be differenced.  Provenance (git SHA, argv) is stamped into the JSON.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np

_REAL: dict = {}
INTEGS = ["ssp_rk3", "ssp_rk3_scan", "ssp_rk34", "ssp_rk54", "ssp_rk54_scan", "rk4"]


def _state(mesh, nl):
    import jax
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.core.field import Field
    from legoesm.core.state import MPASHydrostaticState
    lat = jnp.asarray(mesh.latCell, jnp.float64)
    lon = jnp.asarray(mesh.lonCell, jnp.float64)
    r = jnp.arccos(jnp.clip(jnp.sin(np.pi / 6) * jnp.sin(lat)
                            + jnp.cos(np.pi / 6) * jnp.cos(lat)
                            * jnp.cos(lon - 1.5 * np.pi), -1.0, 1.0))
    zs = 2000.0 * jnp.exp(-(r / 0.4) ** 2)
    u = jax.random.normal(jax.random.PRNGKey(1), (mesh.nEdges, nl))
    return MPASHydrostaticState(
        u=Field(data=u, name="u", dims=("nEdges", "nlev"), units="m/s"),
        T=Field(data=jnp.full((mesh.nCells, nl), 250.0), name="T",
                dims=("nCells", "nlev"), units="K"),
        p_s=Field(data=constants.p_ref * jnp.exp(-zs / 7300.0), name="p_s",
                  dims=("nCells",), units="Pa"),
        phis=Field(data=constants.g * zs, name="phis", dims=("nCells",),
                   units="m2/s2"))


def _to32(s):
    import jax
    import jax.numpy as jnp
    return jax.tree.map(
        lambda x: x.astype(jnp.float32)
        if jnp.issubdtype(jnp.asarray(x).dtype, jnp.floating) else x, s)


def _ulp(t0, t1):
    t0, t1 = np.asarray(t0), np.asarray(t1)
    d = np.abs(t1.astype(np.float64) - t0.astype(np.float64))
    sp = np.spacing(np.abs(t0)).astype(np.float64)
    return float(np.max(d / sp)), int(np.sum(t1 != t0))


def _build(arm, integ, mesh_g, sigma, seen):
    """Return (step(state)->state, state0 in that arm's layout, owned(arr))."""
    import jax
    import numpy as _np
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pem
    cfg = pem.MPASPrimitiveEquationConfig(time_integrator=integ)

    def spy_fn(real):
        def spy(s, *a, **k):
            jax.debug.callback(lambda t: seen.append(_np.asarray(t)), s.phis.data)
            return real(s, *a, **k)
        return spy

    if arm == "mpi":
        from mpi4py import MPI
        from legoesm.parallel.voronoi_mpi import (
            make_voronoi_mpi_step, make_voronoi_partition_layout,
            scatter_state_voronoi)
        from legoesm.parallel.voronoi_partition import partition_cells_geometric
        comm = MPI.COMM_WORLD
        owner = partition_cells_geometric(mesh_g, comm.Get_size())
        lay = make_voronoi_partition_layout(
            mesh_g, comm.Get_rank(), comm.Get_size(), cell_owner=owner)
        model = pem.MPASPrimitiveEquationModel(mesh_g, sigma, cfg)
        pem.mpas_model_tendencies = spy_fn(_REAL.setdefault("t", pem.mpas_model_tendencies))
        step = make_voronoi_mpi_step(model, lay, sigma, cfg)
        s0 = scatter_state_voronoi(_state(mesh_g, sigma.n_levels), lay.partition)
        own = _np.asarray(lay.owned_mask_cells)
        return (lambda s: step(s, 120.0)), s0, (lambda a: _np.asarray(a)[own])
    from legoesm.parallel.mesh import create_voronoi_device_mesh, replicate_pytree
    from legoesm.parallel.sharded_dynamics import make_voronoi_sharded_step
    os.environ["LEGOESM_MPAS_WIDE_HALO"] = "1" if arm == "sharded_wide" else "0"
    dev = create_voronoi_device_mesh(nCells=mesh_g.nCells, nEdges=mesh_g.nEdges,
                                     nVertices=mesh_g.nVertices, n_devices=4)
    model = pem.MPASPrimitiveEquationModel(replicate_pytree(mesh_g, dev), sigma, cfg)
    model.sharded_tendency_fn = spy_fn(pem.mpas_model_tendencies)
    step = make_voronoi_sharded_step(model, dev, halo_strategy="ppermute")
    return (lambda s: step(s, 120.0)), _state(mesh_g, sigma.n_levels), np.asarray


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True,
                    choices=["mpi", "sharded_default", "sharded_wide"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--npz", required=True)
    a = ap.parse_args()
    import jax
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1 (fp64 arm)"
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    rank = 0
    if a.arm == "mpi":
        from mpi4py import MPI
        rank = MPI.COMM_WORLD.Get_rank()
        mesh = create_voronoi_mesh(3, lloyd_iterations=3)
        n_parts = MPI.COMM_WORLD.Get_size()
    else:
        from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
        mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(4), 4)
        n_parts = 4
    sigma = create_sigma_coordinate(5)
    rows, arrays = [], {}
    integs = [i for i in INTEGS if not (a.arm == "sharded_wide" and i.endswith("_scan"))]
    for integ in integs:
        for prec in ("fp64", "fp32"):
            seen: list = []
            try:
                step, s0, own = _build(a.arm, integ, mesh, sigma, seen)
                if prec == "fp32":
                    s0 = _to32(s0)
                s1 = jax.block_until_ready(step(s0))
                jax.effects_barrier()
                assert np.asarray(s0.phis.data).dtype == np.dtype(
                    np.float64 if prec == "fp64" else np.float32)
                ulp, moved = _ulp(own(s0.phis.data), own(s1.phis.data))
                var = len({t.tobytes() for t in seen}) - (1 if a.arm == "mpi" else n_parts)
                row = dict(integ=integ, prec=prec, max_ulp=ulp, n_moved=moved,
                           n_cells=int(own(s0.phis.data).size),
                           stage_calls=len(seen), stage_variants=var)
                if prec == "fp64":
                    s = s0
                    for _ in range(5):
                        s = step(s)
                    for k in ("u", "T", "p_s", "phis"):
                        arrays[f"{integ}_{k}"] = np.asarray(getattr(s, k).data)
            except Exception as e:  # recorded, not hidden
                row = dict(integ=integ, prec=prec, error=f"{type(e).__name__}: {e}"[:300])
            rows.append(row)
            if rank == 0:
                print(json.dumps(row), flush=True)
    if a.arm == "mpi":
        a.out = a.out.replace(".json", f"_r{rank}.json")
        a.npz = a.npz.replace(".npz", f"_r{rank}.npz")
    import legoesm.parallel as _lp
    pkg = os.path.dirname(_lp.__path__[0])  # provenance of the CODE that ran
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                         text=True, cwd=pkg).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", ":/packages"],
                           capture_output=True, text=True,
                           cwd=pkg).stdout.strip()
    with open(a.out, "w") as f:
        json.dump(dict(arm=a.arm, pkg=pkg, sha=sha, packages_dirty=bool(dirty),
                       argv=sys.argv, rows=rows), f, indent=1)
    np.savez(a.npz, **arrays)


if __name__ == "__main__":
    main()
