"""Tests for ragged (grouped-P2P) halo transport in MPAS ocean SPMD.

XLA:CPU has no ``ragged-all-to-all`` execution thunk, so CPU CI verifies:
  1. Schedule equivalence (cell + edge transfer multisets match coloured
     ``ppermute`` on a padded Voronoi mesh) WITH a planted-bug non-vacuity
     control that proves the check fires.
  2. Env-var dispatch + CPU platform gate (``LEGOESM_MPAS_RAGGED_HALO=1``
     resolves cleanly to ``ppermute`` on CPU; invalid values raise).
  3. Loud refusal of ppermute-only measurement knobs in ragged mode,
     including ``BALLAST="0"`` and knobs set AFTER a warm JIT compilation.
  4. Fresh-subprocess StableHLO + Shardy + ``jax.grad`` lowering on 4 emulated
     CPU devices (``JAX_USE_SHARDY_PARTITIONER=1``, ``-W error::DeprecationWarning``):
     - direct per-entity ragged calls emit 1 ``ragged_all_to_all`` (0
       ``collective_permute``) for cell-only / edge-only and 2 for ``_both``;
     - non-vacuous backward transpose check: linear halo-only loss lowers
       ``ragged_all_to_all`` purely from the VJP transpose, and stopping
       gradients through the halo drops the backward ``ragged_all_to_all``
       count to 0;
     - full ``spmd_step`` (with explicit ``aux`` operand) lowers with
       ``ragged_all_to_all`` and fewer ``collective_permute`` ops than
       ``ppermute`` (only CPU butterfly scalar reductions remain);
     - end-to-end ``ppermute`` execution + ``jax.grad`` under Shardy.
  5. GPU-only execution gate (skipped on CPU): forward bit-parity and
     ``jax.grad`` parity of ragged vs ``ppermute`` on >= 2 CUDA GPUs.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

jax = pytest.importorskip("jax")

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _has_multi_cuda() -> bool:
    try:
        devs = jax.devices("cuda")
        return len(devs) >= 2
    except Exception:
        return False


def _run_4dev_subprocess(script: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_USE_SHARDY_PARTITIONER"] = "1"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-W", "error::DeprecationWarning", "-c", script],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ocean_ragged_schedule_matches_ppermute_with_nonvacuity():
    """Ragged and ppermute ocean layouts transfer the exact same cell and edge
    (src, dst, owned_row, local_pos) multisets; corrupting one recv_pos fails."""
    script = """
import collections
import numpy as np
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
from legoesm.parallel.voronoi_spmd_ocean import (
    build_mpas_ocean_spmd_layout,
    disarm_mpas_ocean_spmd,
    n_real_cells,
)

n_dev = 4
mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=2), n_dev)
n_real = n_real_cells(mesh)
try:
    lay_pp = build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real, halo_transport="ppermute")
    lay_rg = build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real, halo_transport="ragged")
finally:
    disarm_mpas_ocean_spmd()

assert lay_pp.halo_transport == "ppermute"
assert lay_rg.halo_transport == "ragged"
assert lay_rg.ppermute_perms == []
assert len(lay_rg.halo_args) == 2
assert lay_rg.has_cell_halo and lay_rg.has_edge_halo

def pp_multiset(lay, entity):
    max_l = lay.max_lc if entity == "cells" else lay.max_le
    c = collections.Counter()
    for r, perm in enumerate(lay.ppermute_perms):
        sc, rc, se, re = lay.halo_args[r]
        sa = np.asarray(sc if entity == "cells" else se)
        ra = np.asarray(rc if entity == "cells" else re)
        for src, dst in perm:
            for j in range(sa.shape[1]):
                pos = int(ra[dst, j])
                if pos < max_l:
                    c[(src, dst, int(sa[src, j]), pos)] += 1
    return c

def rg_multiset(ent_args, max_l):
    si, io, ss, oo, rs, rp = (np.asarray(a) for a in ent_args)
    assert (ss == rs.T).all()
    c = collections.Counter()
    for src in range(n_dev):
        for dst in range(n_dev):
            n = int(ss[src, dst])
            if n == 0:
                continue
            i0, o0 = int(io[src, dst]), int(oo[src, dst])
            for k in range(n):
                pos = int(rp[dst, o0 + k])
                assert pos < max_l
                c[(src, dst, int(si[src, i0 + k]), pos)] += 1
    for d in range(n_dev):
        assert (rp[d, int(rs[d].sum()):] == max_l).all()
    return c

for idx, (ent, max_l) in enumerate((("cells", lay_pp.max_lc), ("edges", lay_pp.max_le))):
    ms_pp = pp_multiset(lay_pp, ent)
    ms_rg = rg_multiset(lay_rg.halo_args[idx], max_l)
    assert len(ms_pp) > 0, f"vacuous {ent} schedule"
    assert ms_pp == ms_rg, f"{ent} transfer multiset mismatch"

# Non-vacuity control: corrupt one real recv_pos entry and prove the check fires
bad_args = list(lay_rg.halo_args[0])
rp_bad = np.asarray(bad_args[5]).copy()
rp_bad[0, 0] = (rp_bad[0, 0] + 1) % lay_pp.max_lc
bad_args[5] = rp_bad
assert pp_multiset(lay_pp, "cells") != rg_multiset(tuple(bad_args), lay_pp.max_lc), (
    "planted recv_pos corruption was not detected"
)
"""
    res = _run_4dev_subprocess(script)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_ocean_ragged_env_cpu_fallback_and_validation():
    """LEGOESM_MPAS_RAGGED_HALO=1 resolves to ppermute on CPU; invalid values raise."""
    script = """
import os
import pytest
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.parallel.voronoi_partition import reorder_voronoi_for_sharding
from legoesm.parallel.voronoi_spmd_ocean import (
    build_mpas_ocean_spmd_layout,
    disarm_mpas_ocean_spmd,
    n_real_cells,
)

n_dev = 4
mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=2), n_dev)
n_real = n_real_cells(mesh)
try:
    os.environ["LEGOESM_MPAS_RAGGED_HALO"] = "1"
    lay = build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real)
    assert lay.halo_transport == "ppermute"
    assert lay.halo_transport_requested == "1"
    assert len(lay.ppermute_perms) > 0

    os.environ["LEGOESM_MPAS_RAGGED_HALO"] = "bogus"
    with pytest.raises(ValueError, match="LEGOESM_MPAS_RAGGED_HALO"):
        build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real)

    os.environ["LEGOESM_MPAS_RAGGED_HALO"] = "0"
    with pytest.raises(ValueError, match="halo_transport"):
        build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real, halo_transport="bogus")
finally:
    os.environ.pop("LEGOESM_MPAS_RAGGED_HALO", None)
    disarm_mpas_ocean_spmd()
"""
    res = _run_4dev_subprocess(script)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_ocean_ragged_shardy_hlo_counts_grad_and_knob_refusal():
    """Under Shardy (JAX_USE_SHARDY_PARTITIONER=1, -W error::DeprecationWarning):
    - direct per-entity ragged fills emit 1 ragged_all_to_all (0 collective_permute)
      for cell-only / edge-only and 2 for _both;
    - non-vacuous VJP transpose check: linear halo-only loss lowers ragged_all_to_all
      in backward, and stop_gradient on the received halo drops it to 0;
    - full spmd_step (explicit aux operand) forward & jax.grad lower cleanly with
      ragged_all_to_all and fewer collective_permute ops than ppermute;
    - ppermute-only measurement knobs (including BALLAST=0 and post-compile env
      changes) fail loudly in ragged mode;
    - end-to-end ppermute execution + jax.grad run cleanly under Shardy.
    """
    script = """
import os
import jax
import jax.numpy as jnp
import numpy as np
import pytest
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
    build_mpas_ocean_spmd_layout,
    disarm_mpas_ocean_spmd,
    make_sharded_mpas_ocean_step,
    mask_padded_cells,
    n_real_cells,
    shard_state_mpas_ocean_spmd,
)

assert jax.config.jax_use_shardy_partitioner is True

n_dev = 4
mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=2), n_dev)
n_real = n_real_cells(mesh)
z_coord = create_ocean_z_star(n_levels=4, H_max=1000.0)
config = MPASOceanConfig(
    barotropic_solver="implicit_cn",
    barotropic_implicit_pcg_variant="standard",
    barotropic_implicit_pcg_precond="gpoly",
    barotropic_implicit_pcg_fixed_iters=2,
    K_zeta_bih=0.0,
)
state = mask_padded_cells(rest_state_mpas_ocean(mesh, z_coord, H_max=1000.0), n_real)
model = MPASOceanModel(mesh, z_coord, config)

try:
    # 1. Direct per-entity ragged lowering counts (observing received halo rows)
    lay_rg = build_mpas_ocean_spmd_layout(
        mesh, n_dev, n_cells_real=n_real, nlev=4, halo_transport="ragged")
    c_spec = jax.tree.map(lambda _: P("device"), lay_rg.halo_args[0])
    e_spec = jax.tree.map(lambda _: P("device"), lay_rg.halo_args[1])

    def _cell_only(x, c_sl):
        loc = ragged_halo_fill_entity(x, *c_sl, lay_rg.max_lc)
        return jnp.sum(loc[lay_rg.cells_per:], axis=0, keepdims=True)

    def _edge_only(u, e_sl):
        loc = ragged_halo_fill_entity(u, *e_sl, lay_rg.max_le)
        return jnp.sum(loc[lay_rg.edges_per:], axis=0, keepdims=True)

    def _both_fn(x, u, c_sl, e_sl):
        xc = ragged_halo_fill_entity(x, *c_sl, lay_rg.max_lc)
        ue = ragged_halo_fill_entity(u, *e_sl, lay_rg.max_le)
        return (jnp.sum(xc[lay_rg.cells_per:], axis=0, keepdims=True),
                jnp.sum(ue[lay_rg.edges_per:], axis=0, keepdims=True))

    sh_c = jax.jit(shard_map(_cell_only, mesh=lay_rg.dev_config.mesh,
                             in_specs=(P("device"), c_spec), out_specs=P("device"), check_vma=False))
    sh_e = jax.jit(shard_map(_edge_only, mesh=lay_rg.dev_config.mesh,
                             in_specs=(P("device"), e_spec), out_specs=P("device"), check_vma=False))
    sh_b = jax.jit(shard_map(_both_fn, mesh=lay_rg.dev_config.mesh,
                             in_specs=(P("device"), P("device"), c_spec, e_spec),
                             out_specs=(P("device"), P("device")), check_vma=False))

    st_sh = shard_state_mpas_ocean_spmd(state, lay_rg)
    c_txt = sh_c.lower(st_sh.T.data, lay_rg.halo_args[0]).as_text()
    e_txt = sh_e.lower(st_sh.u.data, lay_rg.halo_args[1]).as_text()
    b_txt = sh_b.lower(st_sh.T.data, st_sh.u.data, lay_rg.halo_args[0], lay_rg.halo_args[1]).as_text()
    assert c_txt.count("ragged_all_to_all") == 1 and "collective_permute" not in c_txt
    assert e_txt.count("ragged_all_to_all") == 1 and "collective_permute" not in e_txt
    assert b_txt.count("ragged_all_to_all") == 2 and "collective_permute" not in b_txt

    # 1b. Non-vacuous VJP transpose check: linear halo-only loss needs NO forward
    #     ragged_all_to_all for backward; stopping gradients drops count to 0.
    def _cell_halo_stopped(x, c_sl):
        loc = ragged_halo_fill_entity(x, *c_sl, lay_rg.max_lc)
        return jnp.sum(jax.lax.stop_gradient(loc[lay_rg.cells_per:]), axis=0, keepdims=True)

    sh_c_stop = jax.jit(shard_map(_cell_halo_stopped, mesh=lay_rg.dev_config.mesh,
                                  in_specs=(P("device"), c_spec), out_specs=P("device"), check_vma=False))
    vjp_ok = jax.jit(jax.grad(lambda x, c_sl: jnp.sum(sh_c(x, c_sl)))).lower(
        st_sh.T.data, lay_rg.halo_args[0]).as_text()
    vjp_stop = jax.jit(jax.grad(lambda x, c_sl: jnp.sum(sh_c_stop(x, c_sl)))).lower(
        st_sh.T.data, lay_rg.halo_args[0]).as_text()
    assert vjp_ok.count("ragged_all_to_all") == 1
    assert vjp_stop.count("ragged_all_to_all") == 0

    # 2. Full ocean spmd_step forward + jax.grad lowering under Shardy (explicit aux)
    step_rg = make_sharded_mpas_ocean_step(model, lay_rg, land_mask=state.land_mask.data)
    aux_rg = step_rg.aux

    def _fwd(st, aux):
        return step_rg(st, 60.0, aux=aux)

    fwd_txt = jax.jit(_fwd).lower(st_sh, aux_rg).as_text()
    assert fwd_txt.count("ragged_all_to_all") >= 10

    def _loss(T_arr, aux):
        st2 = st_sh._replace(T=st_sh.T.replace(data=T_arr))
        out = step_rg(st2, 60.0, aux=aux)
        return jnp.sum(out.T.data ** 2) + jnp.sum(out.eta.data ** 2)

    bwd_txt = jax.jit(jax.grad(_loss)).lower(st_sh.T.data, aux_rg).as_text()
    assert "ragged_all_to_all" in bwd_txt

    # 3. Ppermute-only measurement knobs fail loudly at build AND after warm compile
    for k, v in (("LEGOESM_MPAS_HALO_NOCOMM", "1"),
                 ("LEGOESM_MPAS_HALO_NOSTAGE", "1"),
                 ("LEGOESM_MPAS_HALO_BALLAST", "2"),
                 ("LEGOESM_MPAS_HALO_BALLAST", "0")):
        os.environ[k] = v
        try:
            with pytest.raises(NotImplementedError, match=k):
                make_sharded_mpas_ocean_step(model, lay_rg, land_mask=state.land_mask.data)
            with pytest.raises(NotImplementedError, match=k):
                step_rg(st_sh, 60.0, aux=aux_rg)
        finally:
            os.environ.pop(k, None)

    # 4. End-to-end ppermute execution + jax.grad under Shardy (zero DeprecationWarning),
    #    warm-cache dtype sensitivity (bf16 after fp32 preserves bf16), and verify
    #    ragged eliminated all halo collective_permute ops vs ppermute.
    lay_pp = build_mpas_ocean_spmd_layout(
        mesh, n_dev, n_cells_real=n_real, nlev=4, halo_transport="ppermute")
    step_pp = make_sharded_mpas_ocean_step(model, lay_pp, land_mask=state.land_mask.data)
    st_pp = shard_state_mpas_ocean_spmd(state, lay_pp)
    fwd_pp_txt = jax.jit(lambda s, a: step_pp(s, 60.0, aux=a)).lower(st_pp, step_pp.aux).as_text()
    assert fwd_pp_txt.count("ragged_all_to_all") == 0
    assert fwd_txt.count("collective_permute") < fwd_pp_txt.count("collective_permute")
    out_pp = step_pp(st_pp, 60.0, aux=step_pp.aux)
    assert bool(jnp.all(jnp.isfinite(out_pp.T.data)))
    g_pp = jax.jit(jax.grad(
        lambda t, a: jnp.sum(step_pp(st_pp._replace(T=st_pp.T.replace(data=t)), 60.0, aux=a).T.data ** 2)
    ))(st_pp.T.data, step_pp.aux)
    assert bool(jnp.all(jnp.isfinite(g_pp)))
finally:
    disarm_mpas_ocean_spmd()
"""
    res = _run_4dev_subprocess(script)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_ocean_spmd_empty_both_and_dtype_cache_key():
    """Verify (1) MPASOceanHaloRefresh.both((), ()) returns ((), ()) without
    calling jnp.result_type() on an empty sequence, and (2) spmd_step's JIT
    cache key includes per-field dtypes so switching T from float32 to bfloat16
    on a warm step unpacks T as bfloat16 inside _step_impl."""
    script = """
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
seen_empty = []
seen_T_dtypes = []

class _ProbeModel(MPASOceanModel):
    def _step_impl(self, local_state, dt, **kwargs):
        hr = kwargs.get("halo_refresh")
        assert hr is not None
        seen_empty.append(hr.both((), ()))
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

assert seen_empty == [((), ()), ((), ())]
assert seen_T_dtypes == [jnp.float32, jnp.bfloat16]
"""
    res = _run_4dev_subprocess(script)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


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


@pytest.mark.skipif(not _has_multi_cuda(), reason="requires >= 2 CUDA GPUs for ragged_all_to_all execution")
def test_ocean_ragged_vs_ppermute_gpu_parity_and_grad():
    """On >= 2 CUDA GPUs, ragged and ppermute ocean steps on a spatially varying
    state (non-uniform T, S, u, eta) over 3 steps must be bit-identical forward
    and match in jax.grad w.r.t. both cells (T) and edges (u) to round-off."""
    import jax.numpy as jnp
    import numpy as np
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

    n_dev = 2
    mesh = reorder_voronoi_for_sharding(create_voronoi_mesh(subdivision_level=2), n_dev)
    n_real = n_real_cells(mesh)
    z_coord = create_ocean_z_star(n_levels=4, H_max=1000.0)
    config = MPASOceanConfig(
        barotropic_solver="implicit_cn",
        barotropic_implicit_pcg_variant="standard",
        barotropic_implicit_pcg_precond="gpoly",
        barotropic_implicit_pcg_fixed_iters=4,
    )
    state = mask_padded_cells(rest_state_mpas_ocean(mesh, z_coord, H_max=1000.0), n_real)
    # Spatially varying perturbations on T, S, eta, u so a mis-routed halo slot
    # changes the result (non-vacuous parity + AD).
    rng = np.random.default_rng(42)
    mask_c = np.asarray(state.land_mask.data)
    c1, c2 = np.asarray(mesh.cellsOnEdge[0]), np.asarray(mesh.cellsOnEdge[1])
    mask_e = np.where((c1 >= 0) & (c2 >= 0), mask_c[np.maximum(c1, 0)] * mask_c[np.maximum(c2, 0)], 0.0)
    T0 = np.asarray(state.T.data) + 1.5 * rng.standard_normal(state.T.data.shape) * mask_c[:, None]
    S0 = np.asarray(state.S.data) + 0.3 * rng.standard_normal(state.S.data.shape) * mask_c[:, None]
    eta0 = 0.2 * rng.standard_normal(state.eta.data.shape) * mask_c
    u0 = 0.1 * rng.standard_normal(state.u.data.shape) * mask_e[:, None]
    state = state._replace(
        T=state.T.replace(data=jnp.asarray(T0, dtype=state.T.data.dtype)),
        S=state.S.replace(data=jnp.asarray(S0, dtype=state.S.data.dtype)),
        eta=state.eta.replace(data=jnp.asarray(eta0, dtype=state.eta.data.dtype)),
        u=state.u.replace(data=jnp.asarray(u0, dtype=state.u.data.dtype)),
    )
    model = MPASOceanModel(mesh, z_coord, config)
    w_T = jnp.asarray(rng.standard_normal(state.T.data.shape), dtype=state.T.data.dtype)
    w_u = jnp.asarray(rng.standard_normal(state.u.data.shape), dtype=state.u.data.dtype)
    w_eta = jnp.asarray(rng.standard_normal(state.eta.data.shape), dtype=state.eta.data.dtype)

    def _run(transport):
        lay = build_mpas_ocean_spmd_layout(mesh, n_dev, n_cells_real=n_real, nlev=4, halo_transport=transport)
        step = make_sharded_mpas_ocean_step(model, lay, land_mask=state.land_mask.data)
        st = shard_state_mpas_ocean_spmd(state, lay)

        def _rollout(t_arr, u_arr, a):
            cur = st._replace(T=st.T.replace(data=t_arr), u=st.u.replace(data=u_arr))
            for _ in range(3):
                cur = step(cur, 60.0, aux=a)
            return cur

        out = _rollout(st.T.data, st.u.data, step.aux)

        def _loss(t_arr, u_arr, a):
            cur = _rollout(t_arr, u_arr, a)
            return (jnp.sum(cur.T.data * w_T)
                    + jnp.sum(cur.u.data * w_u)
                    + jnp.sum(cur.eta.data * w_eta))

        g_T, g_u = jax.jit(jax.grad(_loss, argnums=(0, 1)))(st.T.data, st.u.data, step.aux)
        return out, g_T, g_u

    try:
        out_pp, gT_pp, gu_pp = _run("ppermute")
        out_rg, gT_rg, gu_rg = _run("ragged")
    finally:
        disarm_mpas_ocean_spmd()

    for fld in ("u", "T", "S", "eta", "w"):
        np.testing.assert_array_equal(
            np.asarray(getattr(out_rg, fld).data),
            np.asarray(getattr(out_pp, fld).data),
            err_msg=f"ragged vs ppermute forward mismatch on {fld}",
        )
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5
    np.testing.assert_allclose(np.asarray(gT_rg), np.asarray(gT_pp), rtol=tol, atol=tol)
    np.testing.assert_allclose(np.asarray(gu_rg), np.asarray(gu_pp), rtol=tol, atol=tol)
