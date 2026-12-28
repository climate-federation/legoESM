"""Ragged (``ragged_all_to_all``) against coloured ``ppermute`` halo exchange of the MPAS ocean SPMD lane.

XLA:CPU cannot compile ``ragged-all-to-all``.  The CPU tests run in a fresh
process with 4 host devices (Shardy, ``-W error::DeprecationWarning``):

* ``check_fill`` / ``check_step`` give JAX's OWN ``ragged_all_to_all`` primitive
  a CPU lowering with the semantics its docstring states (``emulate_on_cpu``).
  Schedules, packing, JAX's JVP and transpose rule and the whole ocean step
  execute; only the collective itself is emulated.
* the lowering test counts collectives in the StableHLO of the real operation.
* on a CPU without the emulation the lane refuses ragged.

``test_gpu_*`` runs ``check_fill`` and ``check_step`` on the real collective
(needs >= 2 CUDA GPUs, skipped elsewhere).
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

jax = pytest.importorskip("jax")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _n_cuda() -> int:
    try:
        return len(jax.devices("cuda"))
    except RuntimeError:
        return 0


def _run_4dev_subprocess(script: str) -> None:
    env = os.environ | {"JAX_PLATFORMS": "cpu", "JAX_USE_SHARDY_PARTITIONER": "1",
                        "XLA_FLAGS": "--xla_force_host_platform_device_count=4"}
    env.pop("LEGOESM_MPAS_RAGGED_HALO", None)
    prelude = "import sys; sys.path.insert(0, 'tests/parallel')\nimport test_mpas_ocean_spmd_ragged as t\n"
    res = subprocess.run([sys.executable, "-W", "error::DeprecationWarning", "-c", prelude + script],
                         cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
    print(res.stdout)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def _emulated_ragged_all_to_all(operand, output, input_offsets, send_sizes, output_offsets,
                                recv_sizes, *, axis_name, axis_index_groups):
    """The semantics stated in the docstring of ``jax.lax.ragged_all_to_all``.
    Rows a receiver expects beyond what the sender sends come out as NaN."""
    import jax.numpy as jnp
    assert axis_index_groups is None
    me = jax.lax.axis_index(axis_name)
    rows, i_off, n_sent, o_off = (jax.lax.all_gather(x, axis_name)
                                  for x in (operand, input_offsets, send_sizes, output_offsets))
    for src in range(rows.shape[0]):
        k = jnp.arange(output.shape[0]) - o_off[src, me]
        got = rows[src][jnp.clip(i_off[src, me] + k, 0, operand.shape[0] - 1)]
        got = jnp.where((k < n_sent[src, me])[:, None], got, jnp.nan)
        output = jnp.where(((k >= 0) & (k < recv_sizes[src]))[:, None], got, output)
    return output


def allow_ragged_on_cpu() -> None:
    """Lift the lane's refusal in this process (lowering needs no backend support)."""
    from legoesm.parallel import voronoi_spmd_ocean
    voronoi_spmd_ocean.RAGGED_HALO_UNSUPPORTED = frozenset()


def emulate_on_cpu() -> None:
    """Let ``jax.lax.ragged_all_to_all`` compile on this process's CPU devices."""
    from jax.interpreters import mlir
    mlir.register_lowering(jax.lax.ragged_all_to_all_p,
                           mlir.lower_fun(_emulated_ragged_all_to_all, multiple_results=False),
                           platform="cpu")
    allow_ragged_on_cpu()


def _precision():
    """float64 states under x64 (x64 alone leaves them float32), float32 otherwise."""
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64() if jax.config.jax_enable_x64 else PrecisionPolicy.fp32())


def check_fill(depth: int, n_dev: int) -> None:
    """Every local row (owned and halo) of a cell and an edge buffer, and the
    gradient of a quadratic loss over those rows, are the same bits after both
    exchanges, and equal the values picked from the global arrays.  Small
    integers keep every sum exact, so no tolerance is needed."""
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import PartitionSpec as P
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.parallel.shard_map_compat import shard_map
    from legoesm.parallel.sharded_dynamics import ppermute_halo_fill, ragged_halo_fill_entity
    from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout, disarm_mpas_ocean_spmd)

    _precision()
    mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=3), n_dev, edge_order="block")
    rng = np.random.default_rng(depth)
    dtype = jnp.result_type(float)
    glob = [rng.integers(1, 100, (n, w)).astype(dtype) for n, w in ((mesh.nCells, 3), (mesh.nEdges, 2))]
    res = {}
    try:
        for transport in ("ppermute", "ragged"):
            lay = build_mpas_ocean_spmd_layout(mesh, n_dev, halo_depth=depth, halo_transport=transport)
            assert lay.halo_transport == transport
            sizes = lay.max_lc, lay.max_le
            weight = [rng_w.integers(1, 9, (n_dev, m, g.shape[1])).astype(dtype)
                      for rng_w in [np.random.default_rng(9)] for m, g in zip(sizes, glob)]

            def body(c, e, sl, lay=lay):
                if lay.halo_transport == "ragged":
                    c = ragged_halo_fill_entity(c, *sl[0], lay.max_lc)
                    e = ragged_halo_fill_entity(e, *sl[1], lay.max_le)
                else:
                    c, e = ppermute_halo_fill(c, e, sl, lay.ppermute_perms, lay.max_lc, lay.max_le)
                return c[None], e[None]

            fill = shard_map(body, mesh=lay.dev_config.mesh, out_specs=P("device"), check_vma=False,
                             in_specs=(P("device"), P("device"),
                                       jax.tree.map(lambda _: P("device"), lay.halo_args)))
            owned = [jax.device_put(g, lay.cell_sharding) for g in glob]
            loc = jax.jit(fill)(*owned, lay.halo_args)
            grad = jax.jit(jax.grad(lambda x, sl: sum(
                jnp.sum(w * a ** 2) for w, a in zip(weight, fill(*x, sl)))))(owned, lay.halo_args)
            res[transport] = [np.asarray(a) for a in (*loc, *grad)]
    finally:
        disarm_mpas_ocean_spmd()
    for name, a, b in zip(("cells", "edges", "cell gradient", "edge gradient"),
                          res["ragged"], res["ppermute"]):
        np.testing.assert_array_equal(a, b, err_msg=name)
    for loc, grad, g, idx, w, per in zip(res["ragged"][:2], res["ragged"][2:], glob,
                                         (lay.gather_cells, lay.gather_edges), weight,
                                         (lay.cells_per, lay.edges_per)):
        filled = loc[..., 0] != 0
        n_halo = filled[:, per:].sum(axis=1)
        print(f"depth {depth}: {per} owned rows, halo rows per device {n_halo.tolist()} of {g.shape[0]}")
        assert (n_halo > 0).all()
        np.testing.assert_array_equal(loc[filled], g[idx[filled]])
        expected = np.zeros_like(g)
        np.add.at(expected, idx[filled], 2 * (w * loc)[filled])
        np.testing.assert_array_equal(grad, expected)


def check_step(depth: int, n_dev: int, n_steps: int) -> None:
    """``n_steps`` ocean steps from a state that varies in space: the owned rows
    are the same bits with both exchanges, the gradient with respect to cells
    (T) and edges (u) agrees to round-off, and the warm ragged step refuses the
    knobs that only the coloured rounds honour."""
    import jax.numpy as jnp
    import numpy as np
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star
    from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
    from legoesm.parallel.voronoi_spmd_ocean import (
        build_mpas_ocean_spmd_layout, disarm_mpas_ocean_spmd, make_sharded_mpas_ocean_step,
        mask_padded_cells, n_real_cells, shard_state_mpas_ocean_spmd)

    _precision()
    mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=2), n_dev, edge_order="block")
    n_real = n_real_cells(mesh)
    z_coord = create_ocean_z_star(n_levels=4, H_max=1000.0)
    config = MPASOceanConfig(
        barotropic_solver="implicit_cn",
        barotropic_implicit_pcg_variant="standard",
        barotropic_implicit_pcg_precond="gpoly",
        barotropic_implicit_pcg_poly_sweeps=min(4, depth + 2),   # what this depth allows
        barotropic_implicit_pcg_fixed_iters=4,
    )
    state = mask_padded_cells(rest_state_mpas_ocean(mesh, z_coord, H_max=1000.0), n_real)
    # A row in the wrong halo slot must change the result.
    rng = np.random.default_rng(42)
    dtype = state.T.data.dtype
    assert dtype == jnp.result_type(float)
    mask_c = np.asarray(state.land_mask.data)
    c1, c2 = (np.asarray(c) for c in mesh.cellsOnEdge)
    mask_e = np.where((c1 >= 0) & (c2 >= 0), mask_c[np.maximum(c1, 0)] * mask_c[np.maximum(c2, 0)], 0.0)
    noise = {f: jnp.asarray(amp * rng.standard_normal(getattr(state, f).data.shape)
                            * (m if f == "eta" else m[:, None]), dtype)
             for f, amp, m in (("T", 1.5, mask_c), ("S", 0.3, mask_c), ("eta", 0.2, mask_c), ("u", 0.1, mask_e))}
    state = state._replace(**{f: getattr(state, f).replace(data=getattr(state, f).data + d)
                              for f, d in noise.items()})
    model = MPASOceanModel(mesh, z_coord, config)
    w = {f: jnp.asarray(rng.standard_normal(getattr(state, f).data.shape), dtype) for f in ("T", "u", "eta")}

    def run(transport):
        lay = build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real, nlev=4,
                                           halo_depth=depth, halo_transport=transport)
        step = make_sharded_mpas_ocean_step(model, lay, land_mask=state.land_mask.data)
        st = shard_state_mpas_ocean_spmd(state, lay)

        def rollout(t_arr, u_arr, aux):
            cur = st._replace(T=st.T.replace(data=t_arr), u=st.u.replace(data=u_arr))
            for _ in range(n_steps):
                cur = step(cur, 60.0, aux=aux)
            return cur

        def loss(t_arr, u_arr, aux):
            cur = rollout(t_arr, u_arr, aux)
            return sum(jnp.sum(getattr(cur, f).data * w[f]) for f in w)

        out = rollout(st.T.data, st.u.data, step.aux)
        if transport == "ragged":     # compiled and run: the next call only hits the warm cache
            for knob, value in (("LEGOESM_MPAS_HALO_NOCOMM", "1"), ("LEGOESM_MPAS_HALO_NOSTAGE", "1"),
                                ("LEGOESM_MPAS_HALO_BALLAST", "2"), ("LEGOESM_MPAS_HALO_BALLAST", "0")):
                os.environ[knob] = value
                try:
                    with pytest.raises(NotImplementedError, match=knob):
                        step(st, 60.0, aux=step.aux)
                    with pytest.raises(NotImplementedError, match=knob):
                        make_sharded_mpas_ocean_step(model, lay)
                finally:
                    del os.environ[knob]
        return out, jax.jit(jax.grad(loss, argnums=(0, 1)))(st.T.data, st.u.data, step.aux)

    try:
        out_pp, g_pp = run("ppermute")
        out_rg, g_rg = run("ragged")
    finally:
        disarm_mpas_ocean_spmd()
    for f in ("u", "T", "S", "eta", "w"):
        a, b = (np.asarray(getattr(o, f).data) for o in (out_rg, out_pp))
        assert np.isfinite(b).all() and np.ptp(b) > 0, f
        np.testing.assert_array_equal(a, b, err_msg=f)
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5
    for a, b in zip(g_rg, g_pp):
        a, b = np.asarray(a), np.asarray(b)
        print(f"depth {depth}, {n_steps} steps, {dtype}: largest gradient {np.abs(b).max():.3e}, "
              f"largest difference {np.abs(a - b).max():.3e}")
        assert np.abs(b).max() > 0
        np.testing.assert_allclose(a, b, rtol=tol, atol=tol)


@pytest.mark.parametrize("depth", [1, 3])
def test_fill_rows_and_gradient_equal_ppermute(depth):
    _run_4dev_subprocess(f"t.emulate_on_cpu(); t.check_fill({depth}, 4)")


@pytest.mark.parametrize("depth", [1, 3])
def test_ocean_step_and_gradient_equal_ppermute(depth):
    _run_4dev_subprocess(f"t.emulate_on_cpu(); t.check_step({depth}, 4, 2)")


@pytest.fixture
def _restore_policy():
    from legoesm.core.precision import get_policy, set_policy
    prev = get_policy()
    yield
    set_policy(prev)


@pytest.mark.skipif(_n_cuda() < 2, reason="requires >= 2 CUDA GPUs")
@pytest.mark.parametrize("depth", [1, 3])
def test_gpu_fill_rows_and_gradient_equal_ppermute(depth, _restore_policy):
    check_fill(depth, min(_n_cuda(), 4))


@pytest.mark.skipif(_n_cuda() < 2, reason="requires >= 2 CUDA GPUs")
def test_gpu_ocean_step_and_gradient_equal_ppermute(_restore_policy):
    check_step(2, min(_n_cuda(), 4), 3)


def test_ragged_is_refused_where_the_backend_lacks_it():
    """CPU: a direct request raises, ``auto`` and the default keep ppermute, typos raise."""
    _run_4dev_subprocess("""
import os
import pytest
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
from legoesm.parallel.voronoi_spmd_ocean import build_mpas_ocean_spmd_layout, disarm_mpas_ocean_spmd

mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=2), 4)

def transport(env=None, **kw):
    os.environ.pop("LEGOESM_MPAS_RAGGED_HALO", None)
    if env is not None:
        os.environ["LEGOESM_MPAS_RAGGED_HALO"] = env
    lay = build_mpas_ocean_spmd_layout(mesh, 4, **kw)
    assert len(lay.ppermute_perms) > 0
    return lay.halo_transport

try:
    assert [transport(e) for e in (None, "", "0", "auto")] == ["ppermute"] * 4
    assert transport("1", halo_transport="ppermute") == "ppermute"
    with pytest.raises(NotImplementedError, match="cpu backend cannot compile"):
        transport("1")
    with pytest.raises(NotImplementedError, match="cpu backend cannot compile"):
        transport(halo_transport="ragged")
    with pytest.raises(ValueError, match="LEGOESM_MPAS_RAGGED_HALO"):
        transport("bogus")
    with pytest.raises(ValueError, match="halo_transport"):
        transport(halo_transport="bogus")
finally:
    disarm_mpas_ocean_spmd()
""")


def test_ragged_collectives_in_the_lowered_step():
    """StableHLO of the real operation: one ``ragged_all_to_all`` per entity
    class, one in the transpose (none when the halo carries no gradient), and
    a whole step whose halo ``collective_permute`` rounds are gone."""
    _run_4dev_subprocess("""
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
from legoesm.ocean.init_mpas import rest_state_mpas_ocean
from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.vertical import create_ocean_z_star
from legoesm.parallel.shard_map_compat import shard_map
from legoesm.parallel.sharded_dynamics import ragged_halo_fill_entity
from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
from legoesm.parallel.voronoi_spmd_ocean import (
    build_mpas_ocean_spmd_layout, disarm_mpas_ocean_spmd, make_sharded_mpas_ocean_step,
    mask_padded_cells, n_real_cells, shard_state_mpas_ocean_spmd)

assert jax.config.jax_use_shardy_partitioner is True
t.allow_ragged_on_cpu()       # lowering only: XLA:CPU could not compile these programs
n_dev = 4
mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=2), n_dev, edge_order="block")
z_coord = create_ocean_z_star(n_levels=4, H_max=1000.0)
config = MPASOceanConfig(
    barotropic_solver="implicit_cn", barotropic_implicit_pcg_variant="standard",
    barotropic_implicit_pcg_precond="gpoly", barotropic_implicit_pcg_fixed_iters=2, K_zeta_bih=0.0)
state = mask_padded_cells(rest_state_mpas_ocean(mesh, z_coord, H_max=1000.0), n_real_cells(mesh))
model = MPASOceanModel(mesh, z_coord, config)

def count(fn, *args):
    txt = jax.jit(fn).lower(*args).as_text()
    return txt.count("ragged_all_to_all"), txt.count("collective_permute")

try:
    step_counts = {}
    for transport in ("ppermute", "ragged"):
        lay = build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real_cells(mesh), nlev=4,
                                           halo_transport=transport)
        step = make_sharded_mpas_ocean_step(model, lay, land_mask=state.land_mask.data)
        st = shard_state_mpas_ocean_spmd(state, lay)
        step_counts[transport] = count(lambda s, aux: step(s, 60.0, aux=aux), st, step.aux)
    loss = lambda T, aux: jnp.sum(step(st._replace(T=st.T.replace(data=T)), 60.0, aux=aux).T.data ** 2)
    n_grad, _ = count(jax.grad(loss), st.T.data, step.aux)
    print("step (ragged_all_to_all, collective_permute):", step_counts, "gradient:", n_grad)
    assert step_counts["ppermute"][0] == 0 and step_counts["ragged"][0] >= 10
    assert step_counts["ragged"][1] < step_counts["ppermute"][1]
    assert n_grad > step_counts["ragged"][0]          # forward and transpose

    for x, sl, m, per in ((st.T.data, lay.halo_args[0], lay.max_lc, lay.cells_per),
                          (st.u.data, lay.halo_args[1], lay.max_le, lay.edges_per)):
        def halo_sum(stop, x, sl, m=m, per=per):
            def body(x, sl):
                halo = ragged_halo_fill_entity(x, *sl, m)[per:]
                return jnp.sum(jax.lax.stop_gradient(halo) if stop else halo, axis=0, keepdims=True)
            return jnp.sum(shard_map(body, mesh=lay.dev_config.mesh, out_specs=P("device"), check_vma=False,
                                     in_specs=(P("device"), jax.tree.map(lambda _: P("device"), sl)))(x, sl))
        assert count(lambda x, sl: halo_sum(False, x, sl), x, sl) == (1, 0)
        # a linear loss needs no forward exchange, so the one left is the transpose
        assert count(jax.grad(lambda x, sl: halo_sum(False, x, sl)), x, sl) == (1, 0)
        assert count(jax.grad(lambda x, sl: halo_sum(True, x, sl)), x, sl) == (0, 0)
finally:
    disarm_mpas_ocean_spmd()
""")


def test_step_cache_key_holds_the_field_dtypes():
    """Switching T from float32 to bfloat16 on a warm step unpacks T as
    bfloat16 inside ``_step_impl`` (the packed buffer keeps its dtype)."""
    _run_4dev_subprocess("""
import jax.numpy as jnp
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
from legoesm.ocean.init_mpas import rest_state_mpas_ocean
from legoesm.ocean.mpas_config import MPASOceanConfig
from legoesm.ocean.vertical import create_ocean_z_star
from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
from legoesm.parallel.voronoi_spmd_ocean import (
    build_mpas_ocean_spmd_layout,
    disarm_mpas_ocean_spmd,
    make_sharded_mpas_ocean_step,
    mask_padded_cells,
    n_real_cells,
    shard_state_mpas_ocean_spmd,
)

n_dev = 4
mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=2), n_dev)
n_real = n_real_cells(mesh)
z_coord = create_ocean_z_star(n_levels=4, H_max=1000.0)
config = MPASOceanConfig(
    barotropic_solver="implicit_cn",
    barotropic_implicit_pcg_variant="standard",
    barotropic_implicit_pcg_precond="gpoly",
    barotropic_implicit_pcg_fixed_iters=2,
)
state = mask_padded_cells(rest_state_mpas_ocean(mesh, z_coord, H_max=1000.0), n_real)
seen_T_dtypes = []

class _ProbeModel(MPASOceanModel):
    def _step_impl(self, local_state, dt, **kwargs):
        seen_T_dtypes.append(local_state.T.data.dtype)
        return local_state

model = _ProbeModel(mesh, z_coord, config)
try:
    lay = build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real, nlev=4, halo_transport="ppermute")
    step = make_sharded_mpas_ocean_step(model, lay, land_mask=state.land_mask.data)
    st_f32 = shard_state_mpas_ocean_spmd(state, lay)
    out_f32 = step(st_f32, 60.0, aux=step.aux)
    assert out_f32.T.data.dtype == jnp.float32

    st_bf16 = st_f32._replace(T=st_f32.T.replace(data=st_f32.T.data.astype(jnp.bfloat16)))
    out_bf16 = step(st_bf16, 60.0, aux=step.aux)
    assert out_bf16.T.data.dtype == jnp.bfloat16
finally:
    disarm_mpas_ocean_spmd()

assert seen_T_dtypes == [jnp.float32, jnp.bfloat16]
""")


def test_ab_matrix_launcher_drift_gate_runs(tmp_path):
    """The Python gate embedded in the A/B launcher accepts a clean record and rejects a drifting one."""
    import json
    import re

    text = (REPO_ROOT / "scripts/cluster/scaling_levante/ocean_mpas_spmd_ab_matrix.sbatch").read_text()
    (gate,) = re.findall(r'"\$PY" -c \'\n(.*?)\' "\$OUTDIR', text, flags=re.S)
    rec = dict(steady_median_ms=1.5, halo_transport="ragged", finite_ok=True,
               volume_drift_m=1e-9, heat_rel_drift=1e-9, salt_rel_drift=1e-9)
    for salt, ok in ((1e-9, True), (1e-2, False), (float("nan"), False)):
        path = tmp_path / "arm.jsonl"
        path.write_text(json.dumps(rec | {"salt_rel_drift": salt}) + "\n")
        run = subprocess.run([sys.executable, "-c", gate, str(path), "1e-3", "1e-3"],
                             capture_output=True, text=True)
        assert (run.returncode == 0) is ok, run.stderr
        assert "gate: ms=1.5 transport=ragged" in run.stdout, run.stderr
