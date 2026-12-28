"""Tests for ``column_mesh`` sharding across convection, microphysics, and
turbulence in ``PhysicsPipeline.physics_step_no_rad``."""

from __future__ import annotations

import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest


def test_physics_pipeline_nonrad_column_sharding_multidevice_subprocess():
    """2-device emulated CPU test verifying that when ``column_mesh`` is set:
    1. Convection, microphysics, and turbulence kernels all receive inputs
       sharded along ``P("col", ...)`` (both eager and inside ``jax.jit``).
    2. Output tendencies (dT_dt, dq_v_dt, dq_c_dt, du_dt, dv_dt, precip) match
       the unsharded ``column_mesh=None`` pipeline to fp64 roundoff (1e-12).
    3. ``jax.grad`` through ``physics_step_no_rad`` with ``column_mesh`` matches
       ``column_mesh=None`` to 1e-11.
    4. Non-divisible ``ncol`` raises a loud ``ValueError``.
    """
    code = """
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np

from legoesm.driver.config import ExperimentConfig
from legoesm.driver.physics_pipeline import build_physics_pipeline
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.parallel.column_shard import create_column_mesh

jax.config.update("jax_enable_x64", True)
assert len(jax.devices()) == 2

class _Sigma:
    def __init__(self, nlev):
        self.sigma_full = jnp.linspace(0.1, 0.95, nlev)
        self.sigma_half = jnp.linspace(0.05, 1.0, nlev + 1)
        self.dsigma = jnp.diff(self.sigma_half)
    def pressure_at_full(self, p_s):
        return p_s[..., None] * self.sigma_full
    def pressure_at_half(self, p_s):
        return p_s[..., None] * self.sigma_half
    def layer_thickness_dp(self, p_s):
        return p_s[..., None] * self.dsigma

nlev = 6
grid = create_cubed_sphere(n=2)  # ncol = 6 * 2 * 2 = 24 (divisible by 2)
sigma = _Sigma(nlev)
cfg = ExperimentConfig(
    radiation="none",
    convection="sbm",
    microphysics="kessler",
    turbulence="louis",
    diurnal_cycle=False,
)

pipe_serial = build_physics_pipeline(grid, sigma, cfg)
mesh = create_column_mesh(n_devices=2)
pipe_sharded = build_physics_pipeline(grid, sigma, cfg)
pipe_sharded.column_mesh = mesh

# Wrap convection, microphysics, and turbulence on pipe_sharded to record
# input shardings on the eager call (proves non-vacuity).
seen = {}
orig_conv = pipe_sharded.convection_fn
orig_micro = pipe_sharded.micro_fn
orig_turb = pipe_sharded.turbulence_fn

def _wrap_conv(*args, **kwargs):
    T_in = kwargs.get("T", args[0] if args else None)
    seen["conv_T"] = getattr(getattr(T_in, "sharding", None), "spec", None)
    return orig_conv(*args, **kwargs)

def _wrap_micro(*args, **kwargs):
    # Check stage-specific inputs NOT already sharded at the top of compute_nonrad_tendencies
    hyd = kwargs.get("hydrometeors")
    seen["micro_qc"] = getattr(getattr(hyd.q_c, "sharding", None), "spec", None)
    seen["micro_rho"] = getattr(getattr(kwargs.get("rho"), "sharding", None), "spec", None)
    seen["micro_dz"] = getattr(getattr(kwargs.get("dz"), "sharding", None), "spec", None)
    return orig_micro(*args, **kwargs)

def _wrap_turb(*args, **kwargs):
    # Check stage-specific turbulence inputs NOT already sharded upstream
    seen["turb_u"] = getattr(getattr(kwargs.get("u"), "sharding", None), "spec", None)
    seen["turb_v"] = getattr(getattr(kwargs.get("v"), "sharding", None), "spec", None)
    seen["turb_Tsfc"] = getattr(getattr(kwargs.get("T_sfc"), "sharding", None), "spec", None)
    return orig_turb(*args, **kwargs)

pipe_sharded.convection_fn = _wrap_conv
pipe_sharded.micro_fn = _wrap_micro
pipe_sharded.turbulence_fn = _wrap_turb

rng = np.random.default_rng(7)
shape_2d = (6, 2, 2)
shape_3d = (6, 2, 2, nlev)
T = jnp.asarray(250.0 + 35.0 * np.linspace(0.0, 1.0, nlev)[None, None, None, :]
                + rng.normal(0.0, 1.0, shape_3d))
p_s = jnp.asarray(1.0e5 + 500.0 * rng.standard_normal(shape_2d))
q_v = jnp.asarray(0.008 * np.linspace(0.05, 1.0, nlev)[None, None, None, :]
                  * np.ones(shape_3d))
q_c = jnp.asarray(1.0e-4 * np.ones(shape_3d))
q_r = jnp.asarray(1.0e-5 * np.ones(shape_3d))
u = jnp.asarray(5.0 + rng.standard_normal(shape_3d))
v = jnp.asarray(2.0 + rng.standard_normal(shape_3d))
T_sfc = jnp.asarray(290.0 + rng.standard_normal(shape_2d))
lat = jnp.asarray(grid.lat)
lon = jnp.asarray(grid.lon)
zeros_3d = jnp.zeros(shape_3d)
zeros_2d = jnp.zeros(shape_2d)

kwargs = dict(
    T=T, p_s=p_s, q_v=q_v, q_c=q_c, q_r=q_r,
    conv_prog=None, u=u, v=v, sst=T_sfc, sic=zeros_2d,
    lat=lat, dt=600.0,
    dT_dt_rad=zeros_3d, sw_net_sfc=zeros_2d, lw_net_sfc=zeros_2d,
    sw_up_toa=zeros_2d, lw_up_toa=zeros_2d, sw_down_toa=zeros_2d,
)

out_serial = pipe_serial.physics_step_no_rad(**kwargs)
out_sharded = pipe_sharded.physics_step_no_rad(**kwargs)

# 1. Non-vacuity: every stage-specific input (not just upstream T) received P("col", ...)
for key in ("conv_T", "micro_qc", "micro_rho", "micro_dz", "turb_u", "turb_v"):
    assert seen.get(key) == P("col", None), f"{key} sharding was {seen.get(key)}, expected P('col', None)"
assert seen.get("turb_Tsfc") == P("col",), f"turb_Tsfc sharding was {seen.get('turb_Tsfc')}, expected P('col',)"

# 2. Exact fp64 parity between sharded and serial outputs (all tendencies + fluxes)
for field in ("dT_dt", "dq_v_dt", "dq_c_dt", "dq_r_dt", "du_dt", "dv_dt", "precip", "shflx", "lhflx"):
    v_s = np.asarray(getattr(out_serial, field))
    v_p = np.asarray(getattr(out_sharded, field))
    assert np.all(np.isfinite(v_p)), f"non-finite in {field}"
    np.testing.assert_allclose(v_p, v_s, rtol=1e-12, atol=1e-12)

# Restore unwrapped kernels for JIT + HLO sharding + grad test
pipe_sharded.convection_fn = orig_conv
pipe_sharded.micro_fn = orig_micro
pipe_sharded.turbulence_fn = orig_turb

# 3. JIT HLO non-vacuity + jax.grad parity (proves tracer-safe with_sharding_constraint)
@jax.jit
def _loss_serial(T_in):
    kw = dict(kwargs, T=T_in)
    o = pipe_serial.physics_step_no_rad(**kw)
    return jnp.sum(o.dT_dt ** 2) + jnp.sum(o.dq_v_dt ** 2) + jnp.sum(o.du_dt ** 2)

@jax.jit
def _loss_sharded(T_in):
    kw = dict(kwargs, T=T_in)
    o = pipe_sharded.physics_step_no_rad(**kw)
    return jnp.sum(o.dT_dt ** 2) + jnp.sum(o.dq_v_dt ** 2) + jnp.sum(o.du_dt ** 2)

# The compiled program holds half of the 24 columns per device.  (The text of the
# lowered program names the constraint in the dialect of JAX's partitioner.)
half = f"f64[12,{nlev}]"
assert half in _loss_sharded.lower(T).compile().as_text(), "columns are not split"
assert half not in _loss_serial.lower(T).compile().as_text()

g_serial = jax.grad(_loss_serial)(T)
g_sharded = jax.grad(_loss_sharded)(T)
assert np.all(np.isfinite(np.asarray(g_sharded)))
np.testing.assert_allclose(np.asarray(g_sharded), np.asarray(g_serial), rtol=1e-11, atol=1e-11)

# 4. Loud ValueError on non-divisible ncol
try:
    pipe_sharded._shard_col_tree(jnp.ones((25, nlev)), ncol=25)
    raise AssertionError("expected ValueError for non-divisible ncol=25")
except ValueError as e:
    assert "divisible" in str(e)
"""
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cpu"
    env["JAX_ENABLE_X64"] = "1"
    env["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert res.returncode == 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
