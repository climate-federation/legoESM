"""Three steps of a small ocean for every pairing of vertical and horizontal momentum terms: python bitwise.py run <out.npz> (REPO on the path) | compare <old> <new>."""
import sys
import numpy as np
if sys.argv[1] == "compare":
    a, b = np.load(sys.argv[2]), np.load(sys.argv[3]); assert set(a.files) == set(b.files)
    for n in sorted({k.split("/")[0] for k in a.files}): d = max(float(np.abs(a[k] - b[k]).max()) for k in a.files if k.split("/")[0] == n); same = all(np.array_equal(a[k], b[k]) for k in a.files if k.split("/")[0] == n); print(f"{n:55s} {'IDENTICAL' if same else 'DIFFERENT'} largest difference {d:.3e}")
    sys.exit()
import jax.numpy as jnp
from legoesm.grids.latlon import create_latlon_geometry
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel as M
from legoesm.ocean.init_latlon_cgrid import rest_state_latlon_cgrid_ocean
from legoesm.ocean.state import LatLonCGridOceanConfig as C
from legoesm.ocean.vertical import create_ocean_z_star
g = create_latlon_geometry(20, 40); z = create_ocean_z_star(n_levels=8, H_max=4000., dz_surface=10., dz_deep=500.); s0 = rest_state_latlon_cgrid_ocean(g, z, T_water_init_C=20., T_deep=2., S_uniform=35., H_max=4000.)
u = np.asarray(s0.u.data); j, i, k = np.meshgrid(*(np.arange(n) for n in u.shape), indexing="ij"); u = .5 * np.sin(2 * np.pi * i / (u.shape[1] - 1)) * np.cos(np.pi * k / u.shape[2]) * np.asarray(s0.u_mask.data)[..., None]; s0 = s0._replace(u=s0.u.replace(data=jnp.asarray(u)))
stage = dict(adaptive_implicit_vertadv=True); nemo = dict(vertical_momentum_scheme="nemo_advective"); rk3 = dict(momentum_time_integrator="rk3", barotropic_slow_forcing_depth_evaluation="min_rule_live")
A = {"default": {}, "default + stage": stage, "default + stage + three-stage step": stage | rk3, "flux form + stage": stage | dict(momentum_advection="flux_form"), "WENO + stage": stage | dict(momentum_advection="weno5"), "centred full": dict(vertical_momentum_scheme="centered_full"),
     "NEMO form": nemo, "NEMO form + three-stage step": nemo | rk3, "NEMO form + stage (the change)": stage | nemo, "NEMO form + stage + three-stage step (the change)": stage | nemo | rk3}
out = {}
for n, o in A.items():
    m, s = M(g, z, C().replace_flat(**o)), s0
    for _ in range(3): s = m.step(s, dt=600.)
    out |= {f"{n}/{q}": np.asarray(getattr(s, q).data) for q in ("u", "v", "eta", "T", "S")}; print(n, "largest current", float(np.abs(out[n + "/u"]).max()), flush=True)
np.savez(sys.argv[2], **out)
