"""Does reverse-mode AD flow through the 32-tracer coupled MARBL?

marbl_step_3d takes cfg as a runtime argument and maps over columns with
jax.lax.map, so the gradient can be taken with respect to MarblConfig
directly.  This runs a handful of the deepest columns from a spin-up
restart for a few steps, takes d(surface Chl)/d(parameter) by AD, and
compares against centred finite differences.

Run with no PARAMS to list the config fields; then set PARAMS to a
comma-separated subset.
"""
import os, sys
os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from legoesm.ocean.biogeochemistry.marbl.config import (
    MarblConfig, MarblTracers, TRACER_NAMES)
from legoesm.ocean.biogeochemistry.marbl.driver3d import (
    Marbl2DForcing, marbl_step_3d)

RESTART = os.environ.get(
    "RESTART", "/work/bb1596/b384036/diffESM/legoesm_ggn_newcopy/results/"
    "marbl_L60_spinup/latlon/180x360/restart_day001920.npz")
GRID = os.environ.get(
    "GRID", "/work/bb1596/b384036/diffESM/data/marbl_grid_1deg_L60.npz")
NCOL = int(os.environ.get("NCOL", "24"))
NSTEPS = int(os.environ.get("NSTEPS", "4"))
DT = float(os.environ.get("DT", "3600.0"))
NITER = int(os.environ.get("NITER", "50"))

cfg0 = MarblConfig()
scal = [f for f in cfg0._fields
        if isinstance(getattr(cfg0, f), (int, float))
        and not isinstance(getattr(cfg0, f), bool)]
if not os.environ.get("PARAMS"):
    print(f"MarblConfig has {len(cfg0._fields)} fields, "
          f"{len(scal)} plain scalars:\n")
    for f in scal:
        print(f"  {f:28s} {getattr(cfg0, f)!r}")
    print(f"\n{len(TRACER_NAMES)} tracers: {', '.join(TRACER_NAMES)}")
    print("\nset PARAMS=a,b,c to run the check")
    sys.exit(0)
PARAMS = [p.strip() for p in os.environ["PARAMS"].split(",") if p.strip()]
bad = [p for p in PARAMS if p not in scal]
if bad:
    sys.exit(f"not scalar fields of MarblConfig: {bad}")

z = np.load(RESTART, allow_pickle=True)
g = np.load(GRID, allow_pickle=True)
dz_ref = np.asarray(g["dz"], float)
nlev = len(dz_ref)
zt = np.cumsum(dz_ref) - 0.5 * dz_ref
zw = np.cumsum(dz_ref)

mask = np.asarray(z["land_mask"], float) > 0.5
H = np.asarray(z["H_bathy"], float)
kmt = np.searchsorted(zw, H.ravel()).astype(int)
kmt = np.where(mask.ravel(), np.clip(kmt, 1, nlev), 0)
pick = np.argsort(-kmt)[:NCOL]
print(f"{NCOL} columns, wet levels {kmt[pick].min()}-{kmt[pick].max()} "
      f"of {nlev}; day {float(z['time_days']):.0f}")

def grab(name, shape3=True):
    a = np.asarray(z[name], float)
    a = a.reshape(-1, nlev) if shape3 else a.reshape(-1)
    return a[pick]

bgc0 = MarblTracers(**{k: jnp.asarray(grab(f"biogeo_{k}"))[None, :, :]
                       for k in TRACER_NAMES})
T = jnp.asarray(grab("T"))[None, :, :]
S = jnp.asarray(grab("S"))[None, :, :]
lev = np.arange(nlev)[None, :]
h_k = jnp.asarray(np.where(lev < kmt[pick][:, None], dz_ref[None, :], 0.0))[None, :, :]

one = jnp.ones((1, NCOL))
forcing = Marbl2DForcing(
    sw_net=one * 120.0, u10_sqr=one * 49.0, atm_press=one * 1.0,
    ifrac=one * 0.0, xco2=one * 400.0, dust_flux=one * 2.0e-11,
    iron_flux=one * 4.0e-9, nox_flux=one * 2.0e-8, nhy_flux=one * 2.0e-8)

CHL = [k for k in TRACER_NAMES if k.endswith("Chl")]
print(f"objective: surface {' + '.join(CHL)}\n")


def scalar(theta):
    cfg = cfg0._replace(**{p: theta[i] for i, p in enumerate(PARAMS)})
    zt_j, zw_j, dz_j = (jnp.asarray(zt), jnp.asarray(zw),
                        jnp.asarray(dz_ref))

    def body(b, _):
        b, _d = marbl_step_3d(b, T, S, h_k, forcing, zt_j, zw_j, dz_j,
                              cfg, DT, n_iter=NITER, batch_size=NCOL)
        return b, None

    # scan, not an unrolled loop: MARBL's column path is ~2600 lines, so
    # NSTEPS unrolled copies plus the reverse pass exceed what XLA's JIT
    # can compile.  scan builds one step regardless of NSTEPS.
    if os.environ.get('REMAT'):
        body = jax.checkpoint(body)
    b, _ = jax.lax.scan(body, bgc0, None, length=NSTEPS)
    return sum(jnp.sum(getattr(b, k)[..., 0]) for k in CHL)


theta0 = jnp.array([float(getattr(cfg0, p)) for p in PARAMS])
print("theta0:", {p: float(v) for p, v in zip(PARAMS, theta0)})
j0 = scalar(theta0)
print(f"forward: {float(j0):.8e}   ({NSTEPS} steps of {DT:.0f} s)\n")

gr = jax.grad(scalar)(theta0)
if os.environ.get("GRADONLY"):
    import time as _t
    t0 = _t.time()
    g = np.asarray(jax.device_get(gr), float)
    for p_, v_ in zip(PARAMS, g):
        print(f"  {p_:26s} {v_:+.12e}")
    print(f"  |grad| = {np.linalg.norm(g):.6e}   "
          f"max |g| = {np.abs(g).max():.6e}   "
          f"finite = {np.isfinite(g).all()}")
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          f"marbl_window_n{NSTEPS}.npz"),
             params=np.array(PARAMS), grad=g, J0=float(j0),
             theta0=np.asarray(theta0), nsteps=NSTEPS, ncol=NCOL, dt=DT,
             day=float(z["time_days"]), secs=_t.time() - t0)
    print(f"saved marbl_window_n{NSTEPS}.npz")
    sys.exit(0)

print("  param                      AD grad      FD(1e-4)      FD(1e-6)   rel.dev")
ok = True
ad, fd4, fd6 = [], [], []
for i, p in enumerate(PARAMS):
    row = [f"  {p:22s} {float(gr[i]):+13.5e}"]
    fds = []
    for hh in (1e-4, 1e-6):
        d = max(abs(float(theta0[i])), 1.0) * hh
        fd = (scalar(theta0.at[i].add(d)) - scalar(theta0.at[i].add(-d))) / (2 * d)
        fds.append(float(fd)); row.append(f" {float(fd):+13.5e}")
    ad.append(float(gr[i])); fd4.append(fds[0]); fd6.append(fds[1])
    ref = max(abs(fds[0]), abs(fds[1]), 1e-30)
    dev = abs(float(gr[i]) - fds[0]) / ref
    row.append(f" {dev:9.2e}")
    if dev > 1e-3:
        ok = False
    print("".join(row))
print("\nVERDICT:", "AD agrees with finite differences" if ok
      else "MISMATCH -- investigate before building on this")

np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                      f"marbl_verify_n{NSTEPS}.npz"),
         params=np.array(PARAMS), ad=np.asarray(ad), fd4=np.asarray(fd4),
         fd6=np.asarray(fd6), theta0=np.asarray(theta0), J0=float(j0),
         nsteps=NSTEPS, ncol=NCOL, dt=DT, day=float(z["time_days"]))
print("saved marbl_verify_n%d.npz" % NSTEPS)


# ---------------------------------------------------------------- h sweep
HS = os.environ.get("HSWEEP")
if HS:
    hs = [float(x) for x in HS.split(",")]
    sw = np.zeros((len(PARAMS), len(hs)))
    print("\nstep-size sweep")
    for i, p in enumerate(PARAMS):
        for k, hh in enumerate(hs):
            d = max(abs(float(theta0[i])), 1.0) * hh
            fd = (scalar(theta0.at[i].add(d))
                  - scalar(theta0.at[i].add(-d))) / (2 * d)
            sw[i, k] = float(fd)
            dv = abs(float(gr[i]) - float(fd)) / max(abs(float(gr[i])), 1e-30)
            print(f"  {p:26s} h={hh:8.1e}  fd={float(fd):+.12e}  dev={dv:.3e}")
    np.savez(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "marbl_hsweep.npz"),
             params=np.array(PARAMS), hs=np.asarray(hs), fd=sw,
             ad=np.asarray(ad), theta0=np.asarray(theta0),
             nsteps=NSTEPS, ncol=NCOL, dt=DT, day=float(z["time_days"]))
    print("saved marbl_hsweep.npz")
