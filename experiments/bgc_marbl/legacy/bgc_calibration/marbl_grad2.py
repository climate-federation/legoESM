"""Coupled gradient: 32-tracer MARBL on legoESM's ocean core.

Differentiates surface chlorophyll with respect to MARBL parameters through
the production step -- physics, horizontal diffusion, flux-form advection,
implicit vertical mixing and biogeochemistry -- by reusing run_omip.py's own
block function rather than reimplementing it.

The model is built by calling run_omip's setup with the spin-up's argv and
intercepting the time loop, so the configuration is identical by construction.

env:  NBLOCK  number of 12-step blocks (one block = one --marbl-every interval)
      PARAMS  comma-separated MarblConfig scalar fields
      REMAT   1 to rematerialize the block body (default 1)
"""
import os, sys, time
import numpy as np
import jax
import jax.numpy as jnp

LEGO = "/work/bb1596/b384036/diffESM/legoesm_ggn_newcopy"
sys.path.insert(0, os.path.join(LEGO, "scripts"))
sys.path.insert(0, os.path.join(LEGO, "src"))
os.chdir(LEGO)

NB = int(os.environ.get("NBLOCK", "2"))
REMAT = os.environ.get("REMAT", "1") == "1"
REMAT_BGC = os.environ.get("REMAT_BGC", "1") == "1"
PARAMS = [p for p in os.environ.get(
    "PARAMS", "f_qsw_par,z_mort_0_per_day,z_mort2_0_per_day,"
              "parm_labile_ratio,Q_10,parm_kappa_nitrif_per_day,"
              "parm_Fe_scavenge_rate0,auto_mort2_exp").split(",") if p]

D = "/work/bb1596/b384036/diffESM/data"
WOA = "/work/bd0854/DATA/ESMValTool2/OBS/Tier2/WOA"
RDIR = os.path.join(LEGO, "results/marbl_L60_spinup/latlon/180x360")
import glob
RESTART = sorted(glob.glob(os.path.join(RDIR, "restart_day*.npz")))[-1]
print("restart:", RESTART, flush=True)

ARGV = f"""run_omip.py
 --grid latlon --resolution 180x360 --nlev 60 --H-max 5500 --dt 300
 --bathymetry {D}/bathy/bathy_1deg_etopo_mc.nc --H-min 10
 --smoothing-passes 0 --r-factor-max 0.99
 --north-cap-lat 80 --south-cap-lat -80
 --physics full --water-type II --implicit-vertical-mixing
 --no-gm-redi --gpu-interp
 --forcing-mode jra55_do_tropical --jra55-cache {D}/jra55_ryf9091_1deg_noleap.zarr
 --jra55-cycle --jra55-no-sponge --jra55-co2-ppmv 373
 --restoring-timescale 1095 --sss-piston-velocity 5e-7
 --woa-init --woa-t {D}/woa13v2_thetao_annual_degC.nc
 --woa-s {WOA}/OBS_WOA_clim_2013v2_Omon_so_200001-200012.nc
 --biogeo marbl --pco2-atm 400
 --marbl-ic {D}/marbl_ic_1deg_L60.nc
 --marbl-forcing {D}/marbl_forcing_1deg_v2.nc
 --marbl-every 12 --marbl-batch-size 16384 --marbl-diag-days 1000000
 --days 1 --checkpoint-days 1000000
 --restart {RESTART}
 --output results/grad2_scratch""".split()

import run_omip as RO

CAP = {}
def _capture(*a, **k):
    CAP.update(model=a[0], state=a[1], grid=a[3], z_coord=a[4], dt=a[5],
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
print("captured model/state; dt =", CAP["dt"], flush=True)

model, state, dt = CAP["model"], CAP["state"], float(CAP["dt"])
z_coord, jra55_state = CAP["z_coord"], CAP["jra55_state"]
step0 = int(CAP["start_step"])

from legoesm.ocean.biogeochemistry.marbl import omip_coupling as OC
from legoesm.ocean.biogeochemistry.marbl.config import MarblConfig
from legoesm.ocean.biogeochemistry.marbl.driver3d import Marbl2DForcing
from legoesm.ocean.biogeochemistry.marbl.driver3d import make_marbl_stepper
from legoesm.coupler.coupler import ocean_tile_response
from legoesm.coupler.coupling_fields import AtmToSurface
from legoesm import constants as _const

EVERY = int(OC._M["every"])
zt = -np.asarray(z_coord.z_full_ref)
zw = -np.asarray(z_coord.z_half_ref)[1:]
dz = np.asarray(z_coord.dz_ref)
BATCH = int(os.environ.get("MARBL_BATCH", args.marbl_batch_size))
coupler_cfg = jra55_state["coupler_cfg"]
co2 = float(jra55_state["co2_ppmv"])
day0 = step0 * dt / 86400.0
print(f"blocks {NB} x {EVERY} steps = {NB*EVERY*dt/3600:.1f} h from day {day0:.0f}",
      flush=True)

# rematerialize each physics+transport step: the reverse pass otherwise
# holds every advection intermediate for all 32 tracers, for every step.
if os.environ.get('REMAT_STEP', '1') == '1':
    model._step_impl = jax.checkpoint(model._step_impl, static_argnums=(1,))
    print('per-step rematerialization on', flush=True)
block_fn = RO._build_jra55_block_fn(model, jra55_state, dt)
atm_stack, runoff_stack = RO._preload_jra55_forcing_block(
    step0, NB * EVERY, dt, jra55_state)
AK = list(atm_stack.keys())
atm_b = {k: atm_stack[k].reshape((NB, EVERY) + atm_stack[k].shape[1:]) for k in AK}
run_b = runoff_stack.reshape((NB, EVERY) + runoff_stack.shape[1:])
bstart = jnp.arange(NB, dtype=jnp.int32) * EVERY + step0

# deposition + ice fraction per block, resolved on the host
f = OC._M["forcing"]; mask = OC._M["mask"]
DEPK = ("dust_flux", "iron_flux", "nox_flux", "nhy_flux")
dep_b, ifr_b = [], []
for b in range(NB):
    dayb = (step0 + (b + 1) * EVERY) * dt / 86400.0
    m = int((dayb % 365.0) / 365.0 * 12) % 12
    if f is None:
        z0 = jnp.zeros_like(jnp.asarray(mask, float))
        dep_b.append([z0] * 4); ifr_b.append(z0)
    else:
        dep_b.append([f[k][m] * mask for k in DEPK])
        ifr_b.append(f["ifrac"][m] if "ifrac" in f else None)
dep_s = {k: jnp.stack([dep_b[b][i] for b in range(NB)])
         for i, k in enumerate(DEPK)}
ifr_s = (jnp.stack(ifr_b) if ifr_b[0] is not None else None)

cfg0 = MarblConfig()
theta0 = jnp.array([float(getattr(cfg0, p)) for p in PARAMS])
print("theta0:", {p: float(v) for p, v in zip(PARAMS, theta0)}, flush=True)


def objective(theta):
    cfg = cfg0._replace(**{p: theta[i] for i, p in enumerate(PARAMS)})
    _m = make_marbl_stepper(cfg, dt * EVERY, zt, zw, dz, batch_size=BATCH)
    marbl = jax.checkpoint(_m) if REMAT_BGC else _m

    def body(st, xs):
        a, r, s0, dep, ifr = xs
        st = block_fn(st, a, r, s0)
        atm = AtmToSurface(
            **{k: a[k][-1] for k in AK},
            co2_ppmv=jnp.asarray(co2, dtype=a["T_lowest"].dtype),
            has_radiation=jnp.asarray(1.0, dtype=a["T_lowest"].dtype),
            has_precipitation=jnp.asarray(1.0, dtype=a["T_lowest"].dtype))
        sst = st.T.data[..., 0]
        ones = jnp.ones_like(sst)
        tile = ocean_tile_response(atm, sst + _const.T_freeze,
                                   jnp.zeros_like(sst), jnp.zeros_like(sst),
                                   coupler_cfg)
        p_s = getattr(atm, "p_surface", None)
        frc = Marbl2DForcing(
            sw_net=atm.sw_down * (1.0 - tile.albedo),
            u10_sqr=atm.u_lowest ** 2 + atm.v_lowest ** 2,
            atm_press=(p_s / 101325.0) if p_s is not None else ones,
            ifrac=ifr if ifr is not None else jnp.clip((-1.0 - sst) / 0.8, 0.0, 1.0),
            xco2=co2 * ones, **dep)
        bgc, _d = marbl(st.biogeo, st.T.data, st.S.data,
                        OC._layer_thickness(st), frc)
        return st._replace(biogeo=bgc), None

    b = jax.checkpoint(body) if REMAT else body
    xs = (atm_b, run_b, bstart, dep_s, ifr_s)
    st, _ = jax.lax.scan(b, state, xs)
    m = jnp.asarray(OC._M["mask"], st.biogeo.spChl.dtype)
    return jnp.sum((st.biogeo.spChl[..., 0] + st.biogeo.diatChl[..., 0]
                    + st.biogeo.diazChl[..., 0]) * m)


t0 = time.time()
J0 = objective(theta0)
print(f"forward J = {float(J0):.8e}   ({time.time()-t0:.1f} s)", flush=True)

t0 = time.time()
g = np.asarray(jax.device_get(jax.grad(objective)(theta0)), float)
print(f"reverse pass {time.time()-t0:.1f} s\n", flush=True)
for p, v in zip(PARAMS, g):
    print(f"  {p:26s} {v:+.12e}")
print(f"\n  |grad| = {np.linalg.norm(g):.6e}   finite = {np.isfinite(g).all()}")
np.savez("/work/bb1596/b384036/b384036/bgc_grad/marbl_coupled_grad.npz",
         params=np.array(PARAMS), grad=g, J0=float(J0),
         theta0=np.asarray(theta0), nblock=NB, every=EVERY, dt=dt, day=day0)
print("saved /work/bb1596/b384036/b384036/bgc_grad/marbl_coupled_grad.npz")
