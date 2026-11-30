"""Salt-content budget on the cube ocean, production barotropic solver (prereg + logs: enso_logs/cssalt3/)."""
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import sys
from legoesm.core.precision import set_policy, PrecisionPolicy
if "fp64" in sys.argv: set_policy(PrecisionPolicy.fp64())
F = lambda x: jnp.asarray(x, jnp.float64)
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.ocean.vertical import create_ocean_z_star, compute_layer_thickness
from legoesm.ocean.state import OceanConfig
from legoesm.ocean.dynamics.ocean_model import OceanModel
import legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid  # registers fv3sw
from legoesm.ocean.experiments.inertia_gravity_wave import InertiaGravityWaveConfig, create_initial_conditions

grid = create_cubed_sphere(8); z = create_ocean_z_star(n_levels=2, H_max=1000.0)
s0 = create_initial_conditions("cubed_sphere", grid, z, InertiaGravityWaveConfig())
wet = s0.land_mask.data[..., None]
lon = jnp.asarray(grid.lon)[..., None]; lat = jnp.asarray(grid.lat)[..., None]
dye = 35.0 + jnp.where(jnp.abs(lat) < 0.4, 1.0, 0.0) * jnp.where(jnp.abs(lon - 1.0) < 0.6, 1.0, 0.0)
dye = jnp.broadcast_to(dye, s0.S.data.shape) * wet
s_dye = s0._replace(S=s0.S.replace(data=dye))
if "land" in sys.argv:
    ii = jnp.arange(grid.lat.shape[1])[None, :, None] * jnp.ones(grid.lat.shape, int)
    jj = jnp.arange(grid.lat.shape[2])[None, None, :] * jnp.ones(grid.lat.shape, int)
    nn = grid.lat.shape[1]
    blk = (jnp.arange(6)[:, None, None] == 1) & (ii >= nn // 4) & (ii < nn // 2) & (jj >= nn // 4) & (jj < nn // 2)
    lm = jnp.where(blk, 0.0, s0.land_mask.data)
    s_dye = s_dye._replace(land_mask=s_dye.land_mask.replace(data=lm),
                           u=s_dye.u.replace(data=s_dye.u.data * lm[..., None]),
                           v=s_dye.v.replace(data=s_dye.v.data * lm[..., None]),
                           eta=s_dye.eta.replace(data=s_dye.eta.data * lm),
                           S=s_dye.S.replace(data=s_dye.S.data * lm[..., None]))
    wet = lm[..., None]
    print("land cells", int(blk.sum()))
A = jnp.asarray(grid.area, jnp.float64)[..., None] * wet
print("dtypes", s0.S.data.dtype, s0.eta.data.dtype, jnp.asarray(grid.area).dtype)
print("H_bathy min/max", float(s0.H_bathy.data.min()), float(s0.H_bathy.data.max()))
STAG = [a.split("=")[1] for a in sys.argv if a.startswith("stag=")] or ["a_grid"]
NSTEP = int(([a.split("=")[1] for a in sys.argv if a.startswith("steps=")] or ["10"])[0])
NSUB = int(([a.split("=")[1] for a in sys.argv if a.startswith("nsub=")] or ["10"])[0])
ALPHA = [float(a.split("=")[1]) for a in sys.argv if a.startswith("alpha=")]
for stag in STAG:
  for cp in (True,) if len(STAG) > 1 else (False, True):
    kw = dict(barotropic_diffusion_alpha=ALPHA[0]) if ALPHA else {}
    cfg = OceanConfig(A_h=1e2, K_h=0.0, A_v=1e-4, K_v=1e-5, n_barotropic_substeps=NSUB,
                      barotropic_staggering=stag, tracer_advection_constant_preserving=cp, **kw)
    print("stag", stag, "alpha", cfg.barotropic_diffusion_alpha)
    m = OceanModel(grid, z, cfg); s = s_dye
    hk = lambda eta, st: compute_layer_thickness(eta, st.H_bathy.data, z, min_water_column_m=cfg.min_water_column_m)
    C0 = float(jnp.sum(A * F(hk(s.eta.data, s)) * F(s.S.data))); V0 = float(jnp.sum(A * F(hk(s.eta.data, s))))
    tot = dict(dC=0.0, T1=0.0, T2=0.0, M=0.0, dV=0.0)
    for _ in range(NSTEP):
        tend = m.tendencies(s, None, 300.0)
        s1 = m.step(s, 300.0)
        print("step dtypes", s1.S.data.dtype, s1.eta.data.dtype) if _ == 0 else None
        h0 = hk(s.eta.data, s); h1 = hk(s1.eta.data, s1)
        h1bc = hk(s.eta.data + 300.0 * tend.deta_dt.data, s)
        dC = float(jnp.sum(A * (F(h1) * F(s1.S.data) - F(h0) * F(s.S.data))))
        T1 = float(jnp.sum(A * F(h0) * (F(s1.S.data) - F(s.S.data))))
        T2 = float(jnp.sum(A * F(s1.S.data) * (F(h1) - F(h0))))
        M = float(jnp.sum(A * F(s.S.data) * (F(h1) - F(h1bc))))
        dV = float(jnp.sum(A * (F(h1) - F(h0))))
        assert abs(dC - T1 - T2) <= 1e-12 * abs(C0), (dC, T1, T2)
        for k, v in zip(tot, (dC, T1, T2, M, dV)):
            tot[k] += v
        s = s1
        if (_ + 1) % 10 == 0: print(f"  step {_+1}: cum rel dC={tot['dC']/C0:.3e} M={tot['M']/C0:.3e} dV={tot['dV']/V0:.3e}", flush=True)
    print(f"cp={cp}: rel dC={tot['dC']/C0:.3e}  T1={tot['T1']/C0:.3e}  T2={tot['T2']/C0:.3e}  "
          f"M={tot['M']/C0:.3e}  rel dV={tot['dV']/V0:.3e}  dV*Smean/C0={tot['dV']*C0/V0/C0:.3e}")
