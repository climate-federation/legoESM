"""Issue #2841: lat-lon C-grid SW mass-fixer budget residual, clamp vs no clamp.

One step (dt=60 s) of a rest state, h=1000 m with one 1 m cell, on a
32-row lat-lon grid; the fixer target is set so the uniform correction is
``c`` metres.  "before" re-applies the removed final op ``max(h, 0)`` to the
fixed output; "after" is the model output.  Run with JAX_ENABLE_X64=1.
"""
import sys

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from legoesm import constants
from legoesm.grids.latlon import create_latlon_grid
from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
    CGridLatLonShallowWaterConfig, CGridLatLonShallowWaterModel,
    CGridLatLonShallowWaterState,
)

assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
out_png = sys.argv[1]
grid = create_latlon_grid(n_lat=32, radius=constants.R_earth, omega=constants.Omega)
area = grid.area.astype(jnp.float64)
h = jnp.full(area.shape, 1000.0).at[area.shape[0] // 2, 0].set(1.0)
state = CGridLatLonShallowWaterState(
    h=h, u=jnp.zeros((area.shape[0], area.shape[1] + 1)),
    v=jnp.zeros((area.shape[0] + 1, area.shape[1])), h_s=jnp.zeros_like(h))
dt = 60.0
h_new = CGridLatLonShallowWaterModel(
    grid, CGridLatLonShallowWaterConfig(fix_mass=False)).step(state, dt).h
model = CGridLatLonShallowWaterModel(grid, CGridLatLonShallowWaterConfig(fix_mass=True))
cs = [-0.25, -0.5, -0.9, -1.5, -2.0, -3.0, -5.0, -7.0, -10.0]
floor = 1e-18  # plot floor for exact zeros on a log axis
before, after = [], []
for c in cs:
    target = jnp.sum(h_new * area) + c * jnp.sum(area)
    out = model.step(state, dt, target_mass=target).h
    for arr, hh in ((after, out), (before, jnp.maximum(out, 0.0))):
        r = abs(float(jnp.sum(hh * area) - target)) / float(target)
        arr.append(max(r, floor))
    print(f"c={c:6.2f} m  min(h_new)+c={float(jnp.min(h_new))+c:8.3f}  "
          f"before={before[-1]:.3e}  after={after[-1]:.3e}")
fig, ax = plt.subplots(figsize=(6, 4))
x = [-c for c in cs]
ax.semilogy(x, before, "o-", color="#E69F00", label="before: clamp max(h,0)")
ax.semilogy(x, after, "s-", color="#0072B2", label="after: clamp removed")
ax.axvline(float(jnp.min(h_new)), color="#999999", ls=":",
           label="shallowest cell depth")
ax.set_xlabel("uniform fixer correction |c| [m]")
ax.set_ylabel("relative mass budget residual |M - M_target|/M_target [-]")
ax.set_title("#2841 lat-lon SW fixer, synthetic rest state, 1 step,\n"
             f"32x{area.shape[1]} grid, {len(cs)} corrections (floor {floor:g})",
             fontsize=9)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(out_png, dpi=130)
print("wrote", out_png)
