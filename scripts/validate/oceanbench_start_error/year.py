"""One-year run (the trainer's own probe) with changed settings: SETUP as in full.py; "smooth" is not used."""
import json, os, sys
sys.path[:0] = [os.environ["REPO"] + "/scripts/run", "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27/decay"]
import jax.numpy as jnp
import train_ocean_wb_physics as T
from decay import inside

from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as PE

S = json.loads(os.environ["SETUP"]); probe = T.ens_probe; FLUX = PE._flux_form_vertical_momentum_advection
if S.get("upwind_advective"): PE._flux_form_vertical_momentum_advection = lambda u, w, h, face_active=None: FLUX(u, w, h, face_active=face_active) - u * FLUX(jnp.ones_like(u), w, h, face_active=face_active)          # -w du/dz
assert not set(S["static"]) & set(S["values"])
def changed(a, O, params, base_cfg, state0, run_day, *rest):
    model = inside(inside(run_day)["step"])["model"]
    if S.get("no_polar_filter"): model._apply_polar_filter = lambda s, dt: s
    return probe(a, O, params, base_cfg, state0, lambda c, cfg, f: run_day(c, cfg.replace_flat(**S["static"], **S["values"]), f), *rest)
T.ens_probe = changed
print("SETUP", S, flush=True); T.main(sys.argv[1:])
