"""Unit and multi-device SPMD tests for device-resident 3-D WOA nudging and
spin-up velocity drag in ``scripts/run/run_omip_core2.py`` (scaling-M2 inc. 2).

Verifies:
1. Exact fp64 numerical parity against host NumPy formulas + fp32 state with
   fp64 climatology targets (preserves fp32 dtype and matches global totals).
2. RULE 0 budgets:
   - WOA nudging heat/salt budget & dry-cell invariance.
   - Spin-up drag momentum and kinetic-energy sink budgets.
3. Multi-device lat-band SPMD sharding preservation (``PartitionSpec("lat", None, None)``
   kept on device, including staggered ``v`` -> ``v_lower`` round-trip).
4. Rank-2 MPAS edge velocity (no ``v`` attribute, preserving ``staggering="edge"``)
   and end-to-end ``jax.grad`` differentiability.
5. Regression guard that ``_spmd_mesh`` is initialized before ``if args.n_gpus > 1:``.
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.field import Field
import scripts.run.run_omip_core2 as _omip2
from scripts.run.run_omip_core2 import (
    _apply_spinup_drag_device,
    _apply_woa_nudge_device,
    _spinup_drag_kernel,
    _stage_woa_nudge_device,
    _woa_nudge_kernel,
)


@pytest.fixture
def x64_enabled():
    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", prev)


class _DummyOceanState(NamedTuple):
    T: Field
    S: Field
    u: Field
    v: Field | None = None


class _DummyMPASState(NamedTuple):
    T: Field
    S: Field
    u: Field  # rank-2 (nEdges, nlev), no `v` attribute at all


def _make_state(n_lat=8, n_lon=12, n_lev=4, *, include_v=True, dtype=np.float64):
    rng = np.random.default_rng(42)
    T = Field(jnp.asarray(280.0 + 10.0 * rng.standard_normal((n_lat, n_lon, n_lev)), dtype=dtype),
              name="T", dims=("lat", "lon", "z"), units="K")
    S = Field(jnp.asarray(35.0 + 1.0 * rng.standard_normal((n_lat, n_lon, n_lev)), dtype=dtype),
              name="S", dims=("lat", "lon", "z"), units="psu")
    u = Field(jnp.asarray(0.2 * rng.standard_normal((n_lat, n_lon, n_lev)), dtype=dtype),
              name="u", dims=("lat", "lon", "z"), units="m/s")
    v = (Field(jnp.asarray(0.2 * rng.standard_normal((n_lat, n_lon, n_lev)), dtype=dtype),
               name="v", dims=("lat", "lon", "z"), units="m/s")
         if include_v else None)
    return _DummyOceanState(T=T, S=S, u=u, v=v)


def test_woa_nudge_device_parity_fp64_fp32_and_grad(x64_enabled):
    """Verify exact fp64 parity, dry-cell invariance, fp32 state + fp64 target
    dtype preservation, and jax.grad compatibility."""
    st = _make_state(8, 12, 4, dtype=np.float64)
    rng = np.random.default_rng(7)
    nudge_T = 282.0 + 5.0 * rng.standard_normal((8, 12, 4))
    nudge_S = 34.5 + 0.5 * rng.standard_normal((8, 12, 4))
    mask2d = (rng.uniform(size=(8, 12)) > 0.25).astype(np.float64)
    nudge_m3 = mask2d[..., None]
    dV = (1.0 + rng.uniform(size=(8, 12, 4))) * 1e9
    alpha = 1800.0 / (30.0 * 86400.0)

    # Reference host NumPy update (fp64)
    T_ref = np.asarray(st.T.data) + alpha * (nudge_T - np.asarray(st.T.data)) * nudge_m3
    S_ref = np.asarray(st.S.data) + alpha * (nudge_S - np.asarray(st.S.data)) * nudge_m3

    # Device update (fp64)
    nT_d, nS_d, nm_d = _stage_woa_nudge_device(
        nudge_T, nudge_S, nudge_m3, T_dtype=st.T.data.dtype, S_dtype=st.S.data.dtype,
    )
    st_new = _apply_woa_nudge_device(st, nT_d, nS_d, nm_d, alpha)

    assert st_new.T.name == "T" and st_new.S.name == "S"
    assert st_new.T.data.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(st_new.T.data), T_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(st_new.S.data), S_ref, rtol=1e-13, atol=1e-13)

    # Global heat/salt totals match host reference to machine roundoff
    np.testing.assert_allclose(
        float(np.sum(np.asarray(st_new.T.data) * dV)), float(np.sum(T_ref * dV)), rtol=1e-13
    )
    np.testing.assert_allclose(
        float(np.sum(np.asarray(st_new.S.data) * dV)), float(np.sum(S_ref * dV)), rtol=1e-13
    )

    # Dry-cell invariance
    dry = np.broadcast_to((mask2d == 0.0)[..., None], T_ref.shape)
    np.testing.assert_array_equal(np.asarray(st_new.T.data)[dry], np.asarray(st.T.data)[dry])
    np.testing.assert_array_equal(np.asarray(st_new.S.data)[dry], np.asarray(st.S.data)[dry])

    # fp32 state + fp64 climatology targets: stays fp32, global totals match to fp32 precision
    st32 = _make_state(8, 12, 4, dtype=np.float32)
    nT_32, nS_32, nm_32 = _stage_woa_nudge_device(
        nudge_T, nudge_S, nudge_m3, T_dtype=st32.T.data.dtype, S_dtype=st32.S.data.dtype,
    )
    st32_new = _apply_woa_nudge_device(st32, nT_32, nS_32, nm_32, alpha)
    assert st32_new.T.data.dtype == jnp.float32
    assert st32_new.S.data.dtype == jnp.float32
    T32_ref = (np.asarray(st32.T.data, dtype=np.float64)
               + alpha * (nudge_T - np.asarray(st32.T.data, dtype=np.float64)) * nudge_m3)
    np.testing.assert_allclose(np.asarray(st32_new.T.data), T32_ref, rtol=1e-6, atol=1e-5)

    # End-to-end jax.grad: d(sum(T_new))/dT == 1 - alpha * mask
    gT = jax.grad(lambda T_in: jnp.sum(_woa_nudge_kernel(T_in, st.S.data, nT_d, nS_d, nm_d, alpha)[0]))(st.T.data)
    np.testing.assert_allclose(np.asarray(gT), np.broadcast_to(1.0 - alpha * nudge_m3, st.T.data.shape), rtol=1e-13)


def test_spinup_drag_device_parity_ke_budget_mpas_staggering_and_grad(x64_enabled):
    """Verify exact parity, momentum + KE sink budgets, rank-2 MPAS edge
    velocity preserving staggering='edge' with no `v` attribute, and jax.grad."""
    st = _make_state(8, 12, 4, include_v=True, dtype=np.float64)
    df = float(np.exp(-1800.0 / (5.0 * 86400.0)))
    dV = np.ones((8, 12, 4), dtype=np.float64) * 2.5e9

    st_new = _apply_spinup_drag_device(st, df)
    np.testing.assert_allclose(np.asarray(st_new.u.data), np.asarray(st.u.data) * df, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(st_new.v.data), np.asarray(st.v.data) * df, rtol=1e-14, atol=1e-14)

    # Kinetic energy sink closure: KE_new - KE_old == (df^2 - 1) * KE_old
    ke_old = 0.5 * float(np.sum((np.asarray(st.u.data) ** 2 + np.asarray(st.v.data) ** 2) * dV))
    ke_new = 0.5 * float(np.sum((np.asarray(st_new.u.data) ** 2 + np.asarray(st_new.v.data) ** 2) * dV))
    np.testing.assert_allclose(ke_new - ke_old, (df * df - 1.0) * ke_old, rtol=1e-13, atol=1e-13)

    # Rank-2 MPAS state with NO `v` attribute and staggering="edge"
    rng = np.random.default_rng(9)
    u_mpas = Field(
        jnp.asarray(0.15 * rng.standard_normal((64, 4)), dtype=np.float64),
        name="u", dims=("nEdges", "z"), units="m/s", staggering="edge",
    )
    st_mpas = _DummyMPASState(T=st.T, S=st.S, u=u_mpas)
    st_mpas_new = _apply_spinup_drag_device(st_mpas, df)
    assert st_mpas_new.u.staggering == "edge"
    assert st_mpas_new.u.dims == ("nEdges", "z")
    np.testing.assert_allclose(np.asarray(st_mpas_new.u.data), np.asarray(u_mpas.data) * df, rtol=1e-14)

    # jax.grad: d(sum(u * df))/du == df
    gu = jax.grad(lambda u_in: jnp.sum(_spinup_drag_kernel(u_in, df)))(st.u.data)
    np.testing.assert_allclose(np.asarray(gu), np.full_like(st.u.data, df), rtol=1e-14)


def test_single_gpu_spmd_mesh_initialized_before_branch():
    """Regression guard (Claude/Codex blocker): `_spmd_mesh = None` must be
    initialized before `if args.n_gpus > 1:` so single-GPU/MPAS runs never hit
    UnboundLocalError."""
    src = inspect.getsource(_omip2.main)
    pos_init = src.find("_spmd_mesh = None")
    pos_branch = src.find("if args.n_gpus > 1:")
    assert pos_init != -1, "_spmd_mesh = None initialization missing in main()"
    assert pos_branch != -1 and pos_init < pos_branch


def test_sharded_woa_nudge_and_drag_preserve_lat_spmd_sharding_subprocess():
    """2-device emulated CPU subprocess verifying that lat-band sharded T, S, u,
    and staggered v_lower retain PartitionSpec('lat', None, None) through
    device-resident WOA nudging and spin-up drag, and match host NumPy (including
    the reconstructed zero north-pole v row)."""
    code = """
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
from typing import NamedTuple

from legoesm.core.field import Field
from scripts.run.run_omip_core2 import (
    _apply_spinup_drag_device,
    _apply_woa_nudge_device,
    _stage_woa_nudge_device,
)

jax.config.update("jax_enable_x64", True)
assert len(jax.devices()) == 2
mesh = Mesh(np.array(jax.devices()), axis_names=("lat",))
lat_sharding = NamedSharding(mesh, P("lat", None, None))

class _St(NamedTuple):
    T: Field
    S: Field
    u: Field
    v: Field

rng = np.random.default_rng(123)
n_lat, n_lon, n_lev = 8, 10, 4
T0 = 285.0 + 3.0 * rng.standard_normal((n_lat, n_lon, n_lev))
S0 = 35.0 + 0.5 * rng.standard_normal((n_lat, n_lon, n_lev))
u0 = 0.1 * rng.standard_normal((n_lat, n_lon, n_lev))
# Full staggered v has (n_lat + 1, n_lon, n_lev) with north-pole wall row == 0.
v_full = np.zeros((n_lat + 1, n_lon, n_lev), dtype=np.float64)
v_full[:-1] = 0.1 * rng.standard_normal((n_lat, n_lon, n_lev))
v_lower = v_full[:-1]

nudge_T = 284.0 + 2.0 * rng.standard_normal((n_lat, n_lon, n_lev))
nudge_S = 34.8 + 0.4 * rng.standard_normal((n_lat, n_lon, n_lev))
nudge_m3 = (rng.uniform(size=(n_lat, n_lon)) > 0.2).astype(np.float64)[..., None]

st = _St(
    T=Field(jax.device_put(T0, lat_sharding), name="T", dims=("lat", "lon", "z"), units="K"),
    S=Field(jax.device_put(S0, lat_sharding), name="S", dims=("lat", "lon", "z"), units="psu"),
    u=Field(jax.device_put(u0, lat_sharding), name="u", dims=("lat", "lon", "z"), units="m/s"),
    v=Field(jax.device_put(v_lower, lat_sharding), name="v", dims=("lat", "lon", "z"), units="m/s"),
)

nT_d, nS_d, nm_d = _stage_woa_nudge_device(
    nudge_T, nudge_S, nudge_m3, T_dtype=st.T.data.dtype, S_dtype=st.S.data.dtype, mesh=mesh,
)
assert nT_d.sharding.spec == P("lat", None, None)
assert nS_d.sharding.spec == P("lat", None, None)
assert nm_d.sharding.spec == P("lat", None, None)

alpha = 0.01
df = 0.995
st1 = _apply_woa_nudge_device(st, nT_d, nS_d, nm_d, alpha)
st2 = _apply_spinup_drag_device(st1, df)

for name, fld in (("T", st2.T), ("S", st2.S), ("u", st2.u), ("v", st2.v)):
    assert fld.data.sharding.spec == P("lat", None, None), f"{name} lost sharding: {fld.data.sharding.spec}"

np.testing.assert_allclose(np.asarray(st2.T.data), T0 + alpha * (nudge_T - T0) * nudge_m3, rtol=1e-13, atol=1e-13)
np.testing.assert_allclose(np.asarray(st2.S.data), S0 + alpha * (nudge_S - S0) * nudge_m3, rtol=1e-13, atol=1e-13)
np.testing.assert_allclose(np.asarray(st2.u.data), u0 * df, rtol=1e-14, atol=1e-14)
# Reconstruct staggered v_full with zero north-pole wall row and compare against v_full * df
v_gathered = np.concatenate([np.asarray(st2.v.data), np.zeros((1, n_lon, n_lev))], axis=0)
np.testing.assert_allclose(v_gathered, v_full * df, rtol=1e-14, atol=1e-14)
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
