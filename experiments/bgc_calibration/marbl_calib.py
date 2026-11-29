"""Gradient-based calibration of MARBL parameters against observations.

Same model capture as marbl_grad2.py: run_omip builds the production model,
the time loop is intercepted, and the coupled step (physics, transport,
vertical mixing, biogeochemistry) is scanned with a theta-dependent MARBL
stepper.  The objective is the area-weighted log-space misfit of surface
chlorophyll against the ESA-CCI monthly climatology, optionally with an NPP
term.  L-BFGS-B descends on the reverse-mode gradient.

env  NBLOCK     blocks of 12 steps in the calibration window
     MAXITER    L-BFGS iterations (default 40)
     WNPP       weight on the NPP term (default 0, chlorophyll only)
     RESUME     1 to continue from marbl_calib_state.npz
"""
import os, sys, glob, time, json
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize

LEGO = "/work/bb1596/b384036/diffESM/legoesm_ggn_newcopy"
BG = "/work/bb1596/b384036/b384036/bgc_grad"
DATA = "/work/bb1596/b384036/diffESM/data"
sys.path.insert(0, os.path.join(LEGO, "scripts"))
sys.path.insert(0, os.path.join(LEGO, "src"))
os.chdir(LEGO)

NB = int(os.environ.get("NBLOCK", "6"))
MAXIT = int(os.environ.get("MAXITER", "40"))
WNPP = float(os.environ.get("WNPP", "0.0"))
RESUME = os.environ.get("RESUME", "0") == "1"
METHOD = os.environ.get("METHOD", "lbfgs")      # lbfgs | simulate
NSIM = int(os.environ.get("NSIM", "100"))        # simulations per member
MEMBER = int(os.environ.get("MEMBER", "-1"))   # -1 = defaults, >=0 = ensemble
NMEMBER = int(os.environ.get("NMEMBER", "30"))
TAG = "" if MEMBER < 0 else f"_m{MEMBER:02d}"

# (name, lo, hi, target) -- target None means a plain scalar field of
# MarblConfig; otherwise the name is a multiplier on that tuple field,
# applied to all three autotroph types at once.  The growth and light
# parameters are tuples and were missing from the first parameter set,
# which is why surface chlorophyll barely responded.
SPEC = [
    ("m_PCref",        0.5,  2.0, "PCref_per_day"),
    ("m_alphaPI",      0.5,  2.0, "alphaPI_per_day"),
    ("m_thetaN_max",   0.5,  2.0, "thetaN_max"),
    ("m_kFe",          0.3,  3.0, "kFe"),
    ("m_kNO3",         0.3,  3.0, "kNO3"),
    ("m_z_umax",       0.5,  2.0, "z_umax_0_per_day"),
    ("m_mort",         0.5,  2.0, "mort_per_day"),
    ("m_agg_min",      0.3,  3.0, "agg_rate_min"),
    ("f_qsw_par",      0.30, 0.60, None),
    ("Q_10",           1.20, 2.50, None),
    ("z_mort_0_per_day",  0.03, 0.40, None),
    ("z_mort2_0_per_day", 0.10, 1.60, None),
]
from legoesm.ocean.biogeochemistry.marbl.config import MarblConfig as _MC0
_probe = _MC0()
SPEC = [e for e in SPEC if e[3] is None or hasattr(_probe, e[3])]
PARAMS = [e[0] for e in SPEC]
TARGET = {e[0]: e[3] for e in SPEC}
BASE = {e[0]: (None if e[3] is None else np.asarray(getattr(_probe, e[3]), float))
        for e in SPEC}
LO = jnp.array([e[1] for e in SPEC])
HI = jnp.array([e[2] for e in SPEC])
to_unit = lambda th: (th - LO) / (HI - LO)
from_unit = lambda u: LO + u * (HI - LO)

def build_cfg(cfg0, theta):
    """theta -> MarblConfig, expanding multipliers over tuple fields."""
    kw = {}
    for i, nm in enumerate(PARAMS):
        t = TARGET[nm]
        if t is None:
            kw[nm] = theta[i]
        else:
            kw[t] = jnp.asarray(BASE[nm]) * theta[i]
    return cfg0._replace(**kw)

RESTART = os.environ.get("RESTART_FILE") or sorted(glob.glob(os.path.join(
    LEGO, "results/marbl_L60_spinup/latlon/180x360/restart_day*.npz")))[-1]
if not os.path.exists(RESTART):
    raise SystemExit(f"restart not found: {RESTART}")
print("restart:", RESTART, flush=True)

WOA = "/work/bd0854/DATA/ESMValTool2/OBS/Tier2/WOA"
ARGV = f"""run_omip.py
 --grid latlon --resolution 180x360 --nlev 60 --H-max 5500 --dt 300
 --bathymetry {DATA}/bathy/bathy_1deg_etopo_mc.nc --H-min 10
 --smoothing-passes 0 --r-factor-max 0.99
 --north-cap-lat 80 --south-cap-lat -80
 --physics full --water-type II --implicit-vertical-mixing
 --no-gm-redi --gpu-interp
 --forcing-mode jra55_do_tropical --jra55-cache {DATA}/jra55_ryf9091_1deg_noleap.zarr
 --jra55-cycle --jra55-no-sponge --jra55-co2-ppmv 373
 --restoring-timescale 1095 --sss-piston-velocity 5e-7
 --woa-init --woa-t {DATA}/woa13v2_thetao_annual_degC.nc
 --woa-s {WOA}/OBS_WOA_clim_2013v2_Omon_so_200001-200012.nc
 --biogeo marbl --pco2-atm 400
 --marbl-ic {DATA}/marbl_ic_1deg_L60.nc
 --marbl-forcing {DATA}/marbl_forcing_1deg_v2.nc
 --marbl-every 12 --marbl-batch-size {os.environ.get("MARBL_BATCH", "2048")}
 --marbl-diag-days 1000000
 --days 1 --checkpoint-days 1000000
 --restart {RESTART}
 --output results/calib_scratch""".split()

import run_omip as RO
CAP = {}
def _capture(*a, **k):
    CAP.update(model=a[0], state=a[1], z_coord=a[4], dt=a[5],
               jra55_state=k.get("jra55_state"), start_step=k.get("start_step", 0))
    raise SystemExit("__captured__")
RO._run_omip_loop = _capture
sys.argv = ARGV
args = RO.parse_args()
try:
    RO.run_omip_single(args.grid, args)
except SystemExit as e:
    if str(e) != "__captured__":
        raise

model, state = CAP["model"], CAP["state"]
dt, z_coord, jra55_state = float(CAP["dt"]), CAP["z_coord"], CAP["jra55_state"]
step0 = int(CAP["start_step"])

from legoesm.ocean.biogeochemistry.marbl import omip_coupling as OC
from legoesm.ocean.biogeochemistry.marbl.config import MarblConfig
from legoesm.ocean.biogeochemistry.marbl.driver3d import (
    Marbl2DForcing, make_marbl_stepper)
from legoesm.coupler.coupler import ocean_tile_response
from legoesm.coupler.coupling_fields import AtmToSurface
from legoesm import constants as _const

EVERY = int(OC._M["every"])
zt = -np.asarray(z_coord.z_full_ref)
zw = -np.asarray(z_coord.z_half_ref)[1:]
dz = np.asarray(z_coord.dz_ref)
BATCH = int(os.environ.get("MARBL_BATCH", 2048))
coupler_cfg = jra55_state["coupler_cfg"]
co2 = float(jra55_state["co2_ppmv"])
day0 = step0 * dt / 86400.0
mid_day = day0 + NB * EVERY * dt / 86400.0 / 2.0
MONTH = int((mid_day % 365.0) / 365.0 * 12) % 12
print(f"window {NB}x{EVERY} steps = {NB*EVERY*dt/3600:.1f} h from day {day0:.0f}"
      f"  -> climatology month {MONTH+1}", flush=True)

# ---- observations --------------------------------------------------------
import netCDF4 as nc
ds = nc.Dataset(os.path.join(DATA, "obs_1deg_mc_surface_monthly.nc"))
chl_obs = np.asarray(ds["chl_ESACCI"][MONTH], float)
npp_obs = np.asarray(ds["NPP_VGPM"][MONTH], float)
ds.close()
mask = np.asarray(OC._M["mask"], float) > 0.5
R = 6.371e6; dl = np.deg2rad(1.0)
lat = np.linspace(-89.5, 89.5, 180)
area = (R**2*np.cos(np.deg2rad(lat))*dl*dl)[:, None]*np.ones((180, 360))

ok_chl = mask & np.isfinite(chl_obs) & (chl_obs > 0)
W_CHL = jnp.asarray(np.where(ok_chl, area, 0.0))
W_CHL = W_CHL / jnp.sum(W_CHL)
LOG_OBS = jnp.asarray(np.where(ok_chl, np.log(np.maximum(chl_obs, 1e-4)), 0.0))
MMOL_S_TO_G_YR = 12.011e-3 * 3.156e7      # mmol C m-2 s-1 -> g C m-2 yr-1
ok_npp = mask & np.isfinite(npp_obs) & (npp_obs > 0)
W_NPP = jnp.asarray(np.where(ok_npp, area, 0.0))
W_NPP = W_NPP / jnp.sum(W_NPP)
LOG_NPP = jnp.asarray(np.where(ok_npp, np.log(np.maximum(npp_obs, 1e-3)), 0.0))
print(f"NPP: {ok_npp.sum()} cells, obs mean {npp_obs[ok_npp].mean():.1f} gC/m2/yr",
      flush=True)
print(f"chlorophyll: {ok_chl.sum()} cells with observations "
      f"({100*ok_chl.sum()/mask.sum():.0f}% of ocean), "
      f"obs mean {chl_obs[ok_chl].mean():.4f} mg/m3", flush=True)

# ---- forcing -------------------------------------------------------------
block_fn_src = RO._build_jra55_block_fn
if os.environ.get("REMAT_STEP", "1") == "1":
    model._step_impl = jax.checkpoint(model._step_impl, static_argnums=(1,))
block_fn = block_fn_src(model, jra55_state, dt)
atm_stack, runoff_stack = RO._preload_jra55_forcing_block(
    step0, NB*EVERY, dt, jra55_state)
AK = list(atm_stack.keys())
atm_b = {k: atm_stack[k].reshape((NB, EVERY)+atm_stack[k].shape[1:]) for k in AK}
run_b = runoff_stack.reshape((NB, EVERY)+runoff_stack.shape[1:])
bstart = jnp.arange(NB, dtype=jnp.int32)*EVERY + step0

f = OC._M["forcing"]; mk = OC._M["mask"]
DEPK = ("dust_flux", "iron_flux", "nox_flux", "nhy_flux")
dep_b, ifr_b = [], []
for b in range(NB):
    dayb = (step0 + (b+1)*EVERY)*dt/86400.0
    m = int((dayb % 365.0)/365.0*12) % 12
    if f is None:
        z0 = jnp.zeros_like(jnp.asarray(mk, float))
        dep_b.append([z0]*4); ifr_b.append(z0)
    else:
        dep_b.append([f[k][m]*mk for k in DEPK])
        ifr_b.append(f["ifrac"][m] if "ifrac" in f else None)
dep_s = {k: jnp.stack([dep_b[b][i] for b in range(NB)])
         for i, k in enumerate(DEPK)}
ifr_s = jnp.stack(ifr_b) if ifr_b[0] is not None else None
XS = (atm_b, run_b, bstart, dep_s, ifr_s)

cfg0 = MarblConfig()
REMAT_BGC = os.environ.get("REMAT_BGC", "1") == "1"


def model_fields(theta, xs=None, st0=None):
    xs = XS if xs is None else xs
    st0 = state if st0 is None else st0
    """Window-mean surface chlorophyll from the coupled model."""
    cfg = build_cfg(cfg0, theta)
    _m = make_marbl_stepper(cfg, dt*EVERY, zt, zw, dz, batch_size=BATCH)
    marbl = jax.checkpoint(_m) if REMAT_BGC else _m

    def body(carry, xs):
        st, acc, accn = carry
        a, r, s0, dep, ifr = xs
        st = block_fn(st, a, r, s0)
        atm = AtmToSurface(
            **{k: a[k][-1] for k in AK},
            co2_ppmv=jnp.asarray(co2, dtype=a["T_lowest"].dtype),
            has_radiation=jnp.asarray(1.0, dtype=a["T_lowest"].dtype),
            has_precipitation=jnp.asarray(1.0, dtype=a["T_lowest"].dtype))
        sst = st.T.data[..., 0]; ones = jnp.ones_like(sst)
        tile = ocean_tile_response(atm, sst + _const.T_freeze,
                                   jnp.zeros_like(sst), jnp.zeros_like(sst),
                                   coupler_cfg)
        p_s = getattr(atm, "p_surface", None)
        frc = Marbl2DForcing(
            sw_net=atm.sw_down*(1.0 - tile.albedo),
            u10_sqr=atm.u_lowest**2 + atm.v_lowest**2,
            atm_press=(p_s/101325.0) if p_s is not None else ones,
            ifrac=ifr if ifr is not None else jnp.clip((-1.0-sst)/0.8, 0.0, 1.0),
            xco2=co2*ones, **dep)
        bgc, _d = marbl(st.biogeo, st.T.data, st.S.data,
                        OC._layer_thickness(st), frc)
        st = st._replace(biogeo=bgc)
        chl = (bgc.spChl[..., 0] + bgc.diatChl[..., 0] + bgc.diazChl[..., 0])
        npp = jnp.sum(_d.NPP, axis=0) * MMOL_S_TO_G_YR
        return (st, acc + chl, accn + npp), None

    (st, acc, accn), _ = jax.lax.scan(
        jax.checkpoint(body),
        (st0, jnp.zeros((180, 360)), jnp.zeros((180, 360))), xs)
    return acc / NB, accn / NB


def loss_unit(u):
    theta = from_unit(u)
    chl, npp = model_fields(theta)
    d = jnp.log(jnp.maximum(chl, 1e-4)) - LOG_OBS
    J = jnp.sum(W_CHL * d * d)
    if WNPP > 0.0:
        dn = jnp.log(jnp.maximum(npp, 1e-3)) - LOG_NPP
        J = J + WNPP * jnp.sum(W_NPP * dn * dn)
    return J


vg = jax.jit(jax.value_and_grad(loss_unit))
u0 = np.asarray(to_unit(jnp.array(
    [1.0 if TARGET[p] else float(getattr(cfg0, p)) for p in PARAMS])))
U_DEFAULT = u0.copy()
if MEMBER >= 0:
    from scipy.stats import qmc
    lhs = qmc.LatinHypercube(d=len(PARAMS), seed=20261125).random(NMEMBER)
    u0 = np.clip(lhs[MEMBER], 0.02, 0.98)
    print(f"ensemble member {MEMBER} of {NMEMBER}, LHS start point", flush=True)
HIST = {"loss": [], "u": [], "t": []}
STATE_F = os.path.join(BG, f"marbl_calib_state{TAG}.npz")
if RESUME and os.path.exists(STATE_F):
    z = np.load(STATE_F)
    u0 = z["u"][-1]; HIST = {k: list(z[k]) for k in ("loss", "u", "t")}
    print(f"resuming from iteration {len(HIST['loss'])}", flush=True)

t_start = time.time()
def fun(u):
    v, g = vg(jnp.asarray(u))
    v = float(v); g = np.asarray(jax.device_get(g), float)
    HIST["loss"].append(v); HIST["u"].append(np.array(u, float))
    HIST["t"].append(time.time()-t_start)
    th = np.asarray(from_unit(jnp.asarray(u)), float)
    print(f"  it {len(HIST['loss']):3d}  loss {v:.6f}  |g| {np.linalg.norm(g):.4g}"
          f"  {time.time()-t_start:7.1f}s", flush=True)
    print("        " + "  ".join(f"{p}={t:.4g}" for p, t in zip(PARAMS, th)),
          flush=True)
    np.savez(STATE_F, loss=np.array(HIST["loss"]), u=np.array(HIST["u"]),
             t=np.array(HIST["t"]), params=np.array(PARAMS),
             lo=np.asarray(LO), hi=np.asarray(HI))
    return v, g

# ---------------------------------------------------------------- SBI
# Prior-predictive campaign: draw theta from the prior, run the coupled
# model, store low-dimensional summaries.  Written for neural posterior
# estimation, which is trained separately and needs no gradients.
BAND_EDGES = np.arange(-90.0, 91.0, 15.0)
_lat2d = np.repeat(lat[:, None], 360, axis=1)
BANDS = [(mask & np.isfinite(chl_obs) & (chl_obs > 0)
          & (_lat2d >= BAND_EDGES[i]) & (_lat2d < BAND_EDGES[i + 1]))
         for i in range(len(BAND_EDGES) - 1)]
BW = [jnp.asarray(np.where(b, area, 0.0) / max(np.where(b, area, 0.0).sum(), 1e-30))
      for b in BANDS]
BOK = np.array([b.sum() > 50 for b in BANDS])
print(f"summary: {int(BOK.sum())} of {len(BANDS)} latitude bands populated",
      flush=True)

def summaries(chl, npp):
    s_chl = jnp.array([jnp.sum(w * jnp.log(jnp.maximum(chl, 1e-4))) for w in BW])
    s_npp = jnp.array([jnp.sum(w * jnp.log(jnp.maximum(npp, 1e-3))) for w in BW])
    g = jnp.array([jnp.sum(W_CHL * jnp.log(jnp.maximum(chl, 1e-4))),
                   jnp.sum(W_NPP * jnp.log(jnp.maximum(npp, 1e-3)))])
    return jnp.concatenate([s_chl[BOK], s_npp[BOK], g])

if METHOD == "simulate":
    from scipy.stats import qmc
    seed = 777000 + max(MEMBER, 0)
    U = qmc.LatinHypercube(d=len(PARAMS), seed=seed).random(NSIM)
    # pass forcing and initial state as ARGUMENTS, not closures:
    # captured closures are lowered as compile-time constants
    # (8.9 GB at a 5-day window) and blow up host and device memory.
    f_sim = jax.jit(lambda th, xs, st0:
                    summaries(*model_fields(th, xs, st0)))
    obs_vec = np.asarray(summaries(
        jnp.asarray(np.nan_to_num(chl_obs, nan=1e-4)),
        jnp.asarray(np.nan_to_num(npp_obs, nan=1e-3))), float)
    TH, XS_OUT = [], []
    t0 = time.time()
    for i in range(NSIM):
        th = np.asarray(from_unit(jnp.asarray(U[i])), float)
        try:
            x = np.asarray(jax.device_get(
                f_sim(jnp.asarray(th), XS, state)), float)
        except Exception as exc:
            print(f"  sim {i} failed: {exc}", flush=True); continue
        if not np.isfinite(x).all():
            print(f"  sim {i} non-finite, skipped", flush=True); continue
        TH.append(th); XS_OUT.append(x)
        if i % 10 == 0:
            print(f"  sim {i}/{NSIM}  {time.time()-t0:7.1f}s", flush=True)
    outf = os.path.join(BG, f"sbi_sims{TAG}.npz")
    np.savez(outf, theta=np.array(TH), x=np.array(XS_OUT),
             obs=obs_vec, params=np.array(PARAMS),
             lo=np.asarray(LO), hi=np.asarray(HI), nblock=NB, month=MONTH,
             restart=RESTART, seed=seed)
    print(f"\nsaved {len(TH)}/{NSIM} simulations to {outf}")
    raise SystemExit(0)

# ------------------------------------------------- AD vs finite differences
# Verification of the coupled gradient: reverse-mode AD of the calibration
# objective against centred differences, in unit-box coordinates so every
# parameter is perturbed on a comparable scale.
if METHOD == "fdcheck":
    HS = [float(h) for h in os.environ.get("FDH", "1e-3,1e-4").split(",")]
    PART = os.environ.get("FDPART", "ad")   # ad | fd -- never both: the
    # reverse-pass executable needs ~42 GB and a second compiled program
    # will not fit beside it on one GPU.
    if PART == "ad":
        vg = jax.jit(jax.value_and_grad(loss_unit))
        t0 = time.time()
        J0, g = vg(jnp.asarray(u0))
        J0 = float(J0); g = np.asarray(jax.device_get(g), float)
        t_rev = time.time() - t0
        print(f"\nJ = {J0:.8e}   value+grad {t_rev:.1f}s", flush=True)
        for nm, v in zip(PARAMS, g):
            print(f"  {nm:22s} {v:+.12e}", flush=True)
        outf = os.path.join(BG, f"coupled_ad_nb{NB}.npz")
        np.savez(outf, params=np.array(PARAMS), ad=g, u0=np.asarray(u0),
                 J0=J0, nblock=NB, t_rev=t_rev, restart=RESTART, month=MONTH)
        print("saved", outf); raise SystemExit(0)

    f_loss = jax.jit(loss_unit)
    t0 = time.time(); J0 = float(f_loss(jnp.asarray(u0)))
    t_fwd = time.time() - t0
    g = np.full(len(PARAMS), np.nan); t_rev = np.nan
    print(f"\nJ = {J0:.8e}   forward {t_fwd:.1f}s   value+grad {t_rev:.1f}s"
          f"   ratio {t_rev/max(t_fwd,1e-9):.2f}", flush=True)
    fd = np.zeros((len(PARAMS), len(HS)))
    print(f"\n  {'parameter':22s} {'AD':>13s}" +
          "".join(f" {'FD(%g)'%h:>13s}" for h in HS) + f" {'rel dev':>10s}")
    for i, nm in enumerate(PARAMS):
        for k, h in enumerate(HS):
            up = np.array(u0, float); up[i] += h
            um = np.array(u0, float); um[i] -= h
            fd[i, k] = (float(f_loss(jnp.asarray(up)))
                        - float(f_loss(jnp.asarray(um)))) / (2.0 * h)
        ref = max(abs(fd[i, 0]), 1e-30)
        print(f"  {nm:22s} {g[i]:+13.5e}" +
              "".join(f" {fd[i,k]:+13.5e}" for k in range(len(HS))) +
              f" {abs(g[i]-fd[i,0])/ref:10.2e}", flush=True)
    outf = os.path.join(BG, f"coupled_fdcheck_nb{NB}.npz")
    np.savez(outf, params=np.array(PARAMS), ad=g, fd=fd, hs=np.array(HS),
             u0=np.asarray(u0), J0=J0, nblock=NB, t_fwd=t_fwd, t_rev=t_rev,
             restart=RESTART, month=MONTH)
    print(f"\nsaved {outf}")
    raise SystemExit(0)

print("\nbaseline:", flush=True)
v0, _ = fun(u0)
if MAXIT == 0:
    class _R: pass
    res = _R(); res.x = np.asarray(u0); res.fun = v0
    res.message = "baseline evaluation only (MAXITER=0)"
else:
    res = minimize(fun, u0, jac=True, method="L-BFGS-B",
                   bounds=[(0.0, 1.0)]*len(PARAMS),
                   options={"maxiter": MAXIT, "maxcor": 20})
th = np.asarray(from_unit(jnp.asarray(res.x)), float)
print(f"\ndone: {res.message}")
print(f"loss {v0:.6f} -> {res.fun:.6f}  ({100*(1-res.fun/v0):.1f}% reduction)")
print(f"{'parameter':28s} {'default':>10s} {'fitted':>10s} {'lo':>8s} {'hi':>8s}")
for i, p in enumerate(PARAMS):
    print(f"{p:28s} {(1.0 if TARGET[p] else float(getattr(cfg0,p))):10.4g} {th[i]:10.4g}"
          f" {float(LO[i]):8.3g} {float(HI[i]):8.3g}")
out = os.path.join(BG, f"marbl_calib_result{TAG}.npz")
np.savez(out, params=np.array(PARAMS), theta=th, u=np.asarray(res.x),
         loss0=v0, loss=float(res.fun), nblock=NB, month=MONTH,
         restart=RESTART, lo=np.asarray(LO), hi=np.asarray(HI),
         hist_loss=np.array(HIST["loss"]), hist_u=np.array(HIST["u"]))
with open(os.path.join(BG, f"marbl_calib_result{TAG}.json"), "w") as fh:
    json.dump({p: float(t) for p, t in zip(PARAMS, th)}, fh, indent=2)
print("saved", out)
