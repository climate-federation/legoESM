"""One arm of the tripole check (rules in prereg.txt): the driver builds the model from the production card's own flags, then rest + ORAS5 temperature and salinity, constant ERA5 stress."""
import json, os, sys, time
REPO, ARM, STEPS, DT, OUT = os.environ["REPO"], os.environ["ARM"], int(os.environ["STEPS"]), float(os.environ.get("DT", 150)), os.environ["OUT"]
MESH, HERE = "data/grids/eORCA1.2_mesh_mask.nc", "/work/bb1596/b381103/diffESM/oceanbench_retrain/nemomean/"
FLAGS = f"""--grid tripole --mesh {MESH} --dt {DT:g} --min-levels 2 --C-smag-lap 0 --smag-cfl-safety 0.125 --A-h 2e4 --A-h-profile-file {OUT}/ahm_{ARM}.nc --lateral-side-bc no_slip
 --vertical-momentum-scheme nemo_advective --ke-gradient-scheme hollingsworth --ew-cyclic-overlap --nemo-vertical --nemo-vertical-file {OUT}/vert_{ARM}.nc --partial-cell --pgf-scheme smc03 --momentum-rk3
 --barotropic-slow-forcing-depth-evaluation min_rule_live --tracer-advection superbee --bottom-drag-scheme nemo_quadratic --woa-init --woa-t {HERE}t.nc --woa-s {HERE}s.nc
 --tripole-vmix tke --tke-surface-bc nemo_dirichlet --tke-surface-bc-level nemo_z0 --tke-mxl-choice 4 --tke-prognostic --tke-kappa-convention veros_sqrte --tke-langmuir-rhs-coupling nemo_pre_solve
 --tke-shear-production nemo_face_native_nbb2 --tke-shear-avm-weighting nemo_face --tke-prandtl-mode nemo_ri
 --convection enhanced_diffusion --convection-K-conv 100 --convection-K-bg 0 --convection-n2-mode nemo_bn2 --convection-n2-eos teos10 --convection-trigger hard --convection-n2-threshold=-1e-12 --convection-evd-composition nemo_replace
 --gm-treguier --gm-kappa-min 0 --gm-slope-scheme nemo_iso_lap --gm-slope-positions nemo_native --gm-bolus-advection through_fct --gm-msc-stabilize --redi-coefficient nemo21 --redi-aht0 900""".split()
if ARM != "explicit": FLAGS.append("--adaptive-implicit-vertadv")
sys.argv = ["run_omip_core2.py", *FLAGS]; sys.path[:0] = [REPO, REPO + "/scripts/run"]
import numpy as np, jax, jax.numpy as jnp
from scipy.interpolate import RegularGridInterpolator
import netCDF4
os.makedirs(OUT, exist_ok=True)
with netCDF4.Dataset(f"{OUT}/ahm_{ARM}.nc", "w") as d:            # stand-in for eddy_viscosity_3D.nc (other machine): 20000 m2/s, 1000 at the equator, 7 degrees wide
    for n, k in (("z", 2), ("y", 181), ("x", 4)): d.createDimension(n, k)
    la = np.repeat(np.arange(-90., 91.)[:, None], 4, 1); d.createVariable("nav_lat", "f8", ("y", "x"))[:] = la; d.createVariable("ahmf_3d", "f8", ("z", "y", "x"))[:] = np.stack([2e4 * (1 - .95 * np.exp(-(la / 7)**2))] * 2)
with netCDF4.Dataset(MESH) as m, netCDF4.Dataset(f"{OUT}/vert_{ARM}.nc", "w") as d:   # like the card's domain_cfg.nc: layer thicknesses, no gdept_1d
    q = np.asarray(m["e3t_1d"][:]).ravel(); d.createDimension("z", q.size); d.createVariable("e3t_1d", "f8", ("z",))[:] = q
import run_omip_core2 as R
from legoesm.ocean.state import OceanSurfaceForcing


class Built(Exception): pass


def catch(*a, _real=R.build_tripole, **k): raise Built(_real(*a, **k))


R.build_tripole = catch; t0 = time.time()
try: R.main()
except Built as b: grid, z, model, state, H = b.args[0]
c = model.config; print("ARM", ARM, "| scheme", c.vertical_momentum_scheme, "stage", c.adaptive_implicit_vertadv, "momentum", c.momentum_time_integrator, c.ke_gradient_scheme, "barotropic", c.barotropic.barotropic_solver, "| built in", round(time.time() - t0), "s", flush=True)
own = {n: m.__file__ for n, m in list(sys.modules.items()) if (n.startswith("legoesm") or n.startswith("run_omip")) and getattr(m, "__file__", None)}; foreign = {n: f for n, f in own.items() if not f.startswith(REPO + "/")}; print("MODULES", len(own), "from", REPO, "| foreign", foreign, flush=True); assert len(own) > 50 and not foreign
assert c.vertical_momentum_scheme == "nemo_advective" and c.adaptive_implicit_vertadv == (ARM != "explicit") and state.u.data.dtype == jnp.float64
q = np.load(HERE + "stress.npz"); lon = np.r_[q["lon"][-1] - 360, q["lon"], q["lon"][0] + 360]; at = np.stack([np.clip(np.rad2deg(np.asarray(grid.lat_T)), q["lat"][0], q["lat"][-1]), np.rad2deg(np.asarray(grid.lon_T)) % 360], -1)
tau = [jnp.asarray(RegularGridInterpolator((q["lat"], lon), np.c_[q[k][:, -1:], q[k], q[k][:, :1]])(at)) for k in ("tau_e", "tau_n")]; force = OceanSurfaceForcing(tau_x=tau[0], tau_y=tau[1])
os.makedirs(OUT, exist_ok=True); CK, KEEP, first = f"{OUT}/state_{ARM}.npz", int(os.environ.get("KEEP", 2880)), 0        # full state every 5 days; a later job goes on from it
if os.path.exists(CK):                                          # one step (thrown away) gives the state its final structure, then the saved arrays go in
    k = np.load(CK); like, tree = jax.tree.flatten(model.step(state, DT, surface_forcing=force)); kept = [k[f"x{i}"] for i in range(len(k.files) - 1)]
    assert [(x.shape, x.dtype) for x in map(np.asarray, like)] == [(x.shape, x.dtype) for x in kept]; state, first = jax.tree.unflatten(tree, [jnp.asarray(x) for x in kept]), int(k["n"]); print("GOES ON from step", first, flush=True)
log = open(f"{OUT}/{ARM}.jsonl", "a" if first else "w"); Q = int(round(21600 / DT))                      # fields every 6 hours on day 1, then daily
um, vm = (np.asarray(getattr(state, k).data) for k in ("u_mask", "v_mask"))


def save(n):                                                     # thickness-weighted depth mean at the faces from the cells' thickness (the shallower side, as in the model), sea level, surface current
    from legoesm.ocean.dynamics.latlon_cgrid_operators import min_cell_to_uface, min_cell_to_vface
    h = jnp.asarray(np.asarray(z.h_partial if getattr(z, "h_partial", None) is not None else z.dz_ref) * np.ones(state.T.data.shape)); hu, hv = min_cell_to_uface(h), min_cell_to_vface(h, grid)
    U, V = (np.asarray((getattr(state, k).data * f).sum(-1) / jnp.maximum(f.sum(-1), 1e-10)) for k, f in (("u", hu), ("v", hv)))
    ke = [float((getattr(state, k).data**2 * f * a[..., None]).sum() / (f * a[..., None]).sum()) / 2 for k, f, a in (("u", hu, grid.dx_u * grid.dy_u), ("v", hv, grid.dx_v * grid.dy_v))]          # mean kinetic energy, m2/s2
    np.savez(f"{OUT}/{ARM}_{n:05d}.npz", ke=sum(ke), dyu=np.asarray(grid.dy_u), U=U, V=V, Hu=np.asarray(hu.sum(-1)), Hv=np.asarray(hv.sum(-1)), eta=np.asarray(state.eta.data), us=np.asarray(state.u.data[..., 0]), vs=np.asarray(state.v.data[..., 0]), sst=np.asarray(state.T.data[..., 0]),
             lat=np.asarray(grid.lat_T), lon=np.asarray(grid.lon_T), area=np.asarray(grid.area_T), mask=np.asarray(state.land_mask.data), um=um, vm=vm, seconds=n * DT)


t1 = time.time()
for n in range(first + 1, STEPS + 1):
    state = model.step(state, DT, surface_forcing=force)
    if n in (1, 2, 5, 20) or n % 48 == 0 or n == STEPS:
        u, v = (np.abs(np.asarray(getattr(state, k).data)) for k in ("u", "v")); a, b = u.max(), v.max(); w = np.unravel_index((u if a > b else v).argmax(), (u if a > b else v).shape)
        r = dict(step=n, hours=n * DT / 3600, umax=float(a), vmax=float(b), where=[int(i) for i in w], eta=float(np.abs(np.asarray(state.eta.data)).max()), wall=round(time.time() - t1, 1)); print(ARM, json.dumps(r), flush=True); log.write(json.dumps(r) + "\n"); log.flush()
        if not np.isfinite(a + b) or max(a, b) > 20: print("STOP: unstable", flush=True); break
    if n % Q == 0 and (n <= 4 * Q or n % (4 * Q) == 0): save(n)
    if n % KEEP == 0:
        try: np.savez(CK + ".part.npz", n=n, **{f"x{i}": np.asarray(x) for i, x in enumerate(jax.tree.leaves(state))}); os.replace(CK + ".part.npz", CK)
        except Exception as e: print("RESTART FILE FAILED", n, repr(e), flush=True)          # must not end the run
else: save(STEPS)
if ARM != "explicit":                                            # the depth mean of the term against the wind's push, by latitude
    from legoesm.ocean.dynamics.latlon_cgrid_operators import min_cell_to_uface
    _, d = model.tendencies_with_diagnostics(state, surface_forcing=force, dt=DT); h = jnp.asarray(np.asarray(z.h_partial if getattr(z, "h_partial", None) is not None else z.dz_ref) * np.ones(state.T.data.shape)); hu = np.asarray(min_cell_to_uface(h)); Hu = np.maximum(hu.sum(-1), 1.)
    la = np.rad2deg(np.asarray(grid.lat_T)); la = np.c_[la, la[:, :1]]; wt = um * np.asarray(grid.dx_u * grid.dy_u); term = 86400 * (np.asarray(d.vertadv_u.data) * hu).sum(-1) / Hu; t = np.asarray(tau[0]); t = np.c_[t, t[:, :1]]; push = 86400 * t / 1026. / Hu
    for lo, hi in ((-90, 90), (-10, 10), (10, 60), (-60, -10)): m = wt * (la > lo) * (la < hi) * (Hu > 50); rms = lambda x: float(np.sqrt((m * x**2).sum() / m.sum())); print("TERM", ARM, f"{lo}..{hi}", "vertical term", f"{rms(term):.3e}", "wind", f"{rms(push):.3e}", "m/s per day, ratio", f"{rms(term) / rms(push):.3f}", flush=True)
print("PAIR_DONE", ARM, STEPS, "steps in", round(time.time() - t1), "s")
