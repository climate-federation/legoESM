"""Oracle fixture for CAM's stratospheric-aerosol cut (prescribed_strataero_adv, use_chemtrop false branch):
the CAM6 translation's zeroing on random columns.  Usage: make_strat_fixture.py <cesm-jax root> <out.npz>."""
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
import jax.numpy as jnp  # noqa: E402
from cesm_jax.cam.chemistry.utils import prescribed_strataero as ps  # noqa: E402

rng = np.random.default_rng(20261202)
ncol, pver = 48, 12
pmid = np.sort(rng.uniform(500.0, 1.0e5, (ncol, pver)), axis=1)
pmid[0, 5] = 30000.0  # the polar threshold itself
lat = np.deg2rad(np.concatenate([rng.uniform(-90.0, 90.0, ncol - 4), [50.0, -50.0, 50.0001, 0.0]]))
trop = rng.integers(1, pver + 1, ncol); trop[:3] = (-1, 1, pver)  # Fortran 1-based level, -1 = not found
data = [rng.uniform(1e-12, 1e-9, (ncol, pver)) for _ in range(3)] + [rng.uniform(1e-8, 1e-6, (ncol, pver)) for _ in range(3)] \
    + [rng.uniform(0.0, 1e-8, (ncol, pver))]
fields = [dict(units=u, data=jnp.asarray(d)) for u, d in zip(["kg/kg"] * 3 + ["m"] * 3 + ["cm2/cm3"], data)]
ps.advance_trcdata = lambda *a, **k: None  # the fields above stand for the interpolated file data
out = ps.prescribed_strataero_adv(fields, None, dict(pmid=jnp.asarray(pmid), lat=jnp.asarray(lat)), None, 0, jnp.asarray(trop))
np.savez(sys.argv[2], pmid=pmid, lat=lat, trop_lev_fortran=trop, mass=np.stack(data[:3]), diameter=np.stack(data[3:6]),
         mass_out=np.stack([np.asarray(out[f"VOLC_MMR{k}"]) for k in (1, 2, 3)]),
         radius_out=np.stack([np.asarray(out[f"VOLC_RAD_GEOM{k}"]) for k in (1, 2, 3)]))
print("wrote", sys.argv[2], "kept fraction", float((np.asarray(out["VOLC_MMR1"]) > 0).mean()))
