"""Static terrain stays bitwise static through the sharded MPAS PE step (#2766).

Serial lanes were pinned in #2764.  The shard_map step had the same defect:
SSP-RK stage combinations moved the zero-tendency ``phis`` by 1-10 ULP per
step (default halo) and, on the wide-halo path, the stage tendencies saw a
drifted terrain even where the returned terrain happened to be exact.
Measured with ``scripts/validate/mpas_parallel_terrain_drift.py``.

Run with ``XLA_FLAGS=--xla_force_host_platform_device_count=4``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.field import Field

N_DEV = 4
# rk4 is the control: its ``x + c*0`` updates were already exact.
INTEGS = ["ssp_rk34", "ssp_rk54", "rk4"]


def _state(mesh, nl):
    """fp64 state over an isolated 2 km mountain at (30N, 270E)."""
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


@pytest.fixture(scope="module")
def mesh_sigma():
    if len(jax.devices("cpu")) < N_DEV:
        pytest.skip(f"needs XLA_FLAGS=--xla_force_host_platform_device_count={N_DEV}")
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
    return (reorder_voronoi_for_sharding(create_voronoi_mesh(4), N_DEV),
            create_sigma_coordinate(5))


def _run(mesh, sigma, wide, integ, prec, monkeypatch):
    """One sharded step; returns (state0, state1, terrain seen by every stage
    tendency on every device, halo rows included)."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pem
    from legoesm.parallel.mesh import create_voronoi_device_mesh, replicate_pytree
    from legoesm.parallel.sharded_dynamics import make_voronoi_sharded_step
    monkeypatch.setenv("LEGOESM_MPAS_WIDE_HALO", "1" if wide else "0")
    dev = create_voronoi_device_mesh(nCells=mesh.nCells, nEdges=mesh.nEdges,
                                     nVertices=mesh.nVertices, n_devices=N_DEV)
    model = pem.MPASPrimitiveEquationModel(
        replicate_pytree(mesh, dev), sigma,
        pem.MPASPrimitiveEquationConfig(time_integrator=integ))
    seen: list = []

    def spy(s, *a, **k):
        jax.debug.callback(lambda t: seen.append(np.asarray(t)), s.phis.data)
        return pem.mpas_model_tendencies(s, *a, **k)

    model.sharded_tendency_fn = spy
    step = make_voronoi_sharded_step(model, dev, halo_strategy="ppermute")
    assert step._wide_halo_effective is wide
    s0 = _state(mesh, sigma.n_levels)
    if prec == "fp32":
        s0 = jax.tree.map(lambda x: x.astype(jnp.float32)
                          if jnp.issubdtype(x.dtype, jnp.floating) else x, s0)
    s1 = jax.block_until_ready(step(s0, 120.0))
    jax.effects_barrier()
    return s0, s1, seen


@pytest.mark.parametrize("prec", ["fp64", "fp32"])
@pytest.mark.parametrize("integ", INTEGS)
@pytest.mark.parametrize("wide", [False, True], ids=["default_halo", "wide_halo"])
def test_sharded_step_keeps_terrain_bitwise(mesh_sigma, wide, integ, prec,
                                            monkeypatch):
    if prec == "fp64" and not jax.config.jax_enable_x64:
        pytest.skip("fp64 arm needs JAX_ENABLE_X64=1")
    mesh, sigma = mesh_sigma
    s0, s1, seen = _run(mesh, sigma, wide, integ, prec, monkeypatch)
    t0, t1 = np.asarray(s0.phis.data), np.asarray(s1.phis.data)
    assert t0.dtype == np.dtype(np.float64 if prec == "fp64" else np.float32)
    assert t1.dtype == t0.dtype
    n_moved = int(np.sum(t1 != t0))
    assert n_moved == 0, f"{integ}/{prec}: terrain moved on {n_moved} cells"
    assert np.all(np.isfinite(np.asarray(s1.u.data)))
    assert seen, "spy never ran: test would be vacuous"
    got = {t.tobytes() for t in seen}
    # Reference: the per-device local terrain (halo rows included) under
    # classical RK4, whose ``x + c*0`` stages are exact on main too, so it
    # is the exchanged INPUT terrain.  Every stage must see exactly that.
    if integ == "rk4":
        assert len(got) == N_DEV
        return
    _, _, ref = _run(mesh, sigma, wide, "rk4", prec, monkeypatch)
    want = {t.tobytes() for t in ref}
    assert len(want) == N_DEV
    assert got == want, (
        f"{integ}/{prec}: stage tendencies saw {len(got - want)} terrain "
        f"arrays that are not the input terrain ({len(seen)} calls)")
