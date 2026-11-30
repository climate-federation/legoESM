"""Per-operator kinetic-energy work in the lat-lon active-front channel.

Usage: python latlon_front_work.py ARM [n_steps] [every]
Every `every` steps, on the current state s_n:
  W_x = rho0 * sum_faces h_face A_face u . du_x   [W]   for the explicit operators
        kegrad (-grad KE), pgf (-grad p'/rho0), adv (PV flux + D-term + vertical
        advection + wall filter), visc (lateral viscosity), tend (the model's own
        total explicit baroclinic tendency);
  C_b = -g sum rho' w dV (buoyancy conversion PE->KE, w from continuity);
  dKE/dt actual = (KE(s_{n+1}) - KE(s_n)) / dt, the same face-weighted KE.
If the explicit tendencies explain the actual KE growth, the source is among
them; if not, it is in the step's other stages (barotropic solver, Coriolis
sub-step, implicit vertical mixing, time-stepping weights).
"""
import json
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.ocean.dynamics import ocean_pe_generic as G  # noqa: E402
from legoesm.ocean.dynamics import ocean_pe_latlon_cgrid as L  # noqa: E402

sys.path.insert(0, "scripts/tmp")
import latlon_front_energy as E  # noqa: E402


def face_area(area, u, v):
    au = area if u.shape[1] == area.shape[1] else np.concatenate([area, area[:, :1]], 1)
    av = np.zeros((v.shape[0], area.shape[1]))
    av[1:-1] = 0.5 * (area[:-1] + area[1:])
    return au, av


def work(s, model, dt):
    grid, zc, cfg = model.grid, model.z_coord, model.config
    rho0 = cfg.rho_0
    ops = L.latlon_ocean_pe_operators(s, grid, zc, cfg, dt)
    ops_nv = L.latlon_ocean_pe_operators(s, grid, zc, cfg, dt, skip_lateral_viscosity=True)
    vel = (s.u.data, s.v.data)
    J, h_k, rho_p, p_p = ops.geometry_density()
    h_face, h_metric = ops.face_thickness(h_k, vel)
    div_k, w = G.continuity(vel, h_face, ops.face_masks, ops.grid_ops, zc)
    vel_p = G.baroclinic_split(vel, h_metric, ops.face_masks_2d, ops.depth_mean_divisor)
    ctx = G.OceanPEContext(vel, vel_p, h_k, J, rho_p, w, h_face, h_metric)
    gops = ops.grid_ops
    fm = ops.face_masks
    neg = lambda gr: tuple(-np.asarray(x) * np.asarray(m) for x, m in zip(G._as_tuple(gr), fm))
    zero = tuple(jnp.zeros_like(x) for x in vel)
    terms = {
        "kegrad": neg(gops.gradient(ops.kinetic_energy(vel))),
        "pgf": neg(gops.gradient(p_p / rho0)),
        "adv": tuple(np.asarray(x) * np.asarray(m) for x, m in zip(ops_nv.momentum_terms(zero, ctx), fm)),
    }
    allm = tuple(np.asarray(x) * np.asarray(m) for x, m in zip(ops.momentum_terms(zero, ctx), fm))
    terms["visc"] = tuple(a - b for a, b in zip(allm, terms["adv"]))
    t = L.latlon_cgrid_ocean_baroclinic_tendencies(s, grid, zc, cfg, dt=dt)
    terms["tend"] = (np.asarray(t.du_dt.data), np.asarray(t.dv_dt.data))
    area = np.asarray(grid.area)
    u, v = (np.asarray(x) for x in vel)
    au, av = face_area(area, u, v)
    hu, hv = (np.asarray(x) for x in h_face)
    wts = (rho0 * hu * au[..., None], rho0 * hv * av[..., None])
    out = {k: float(sum(np.sum(wt * q * d) for wt, q, d in zip(wts, (u, v), du)))
           for k, du in terms.items()}
    ke = float(sum(0.5 * np.sum(wt * q * q) for wt, q in zip(wts, (u, v))))
    # buoyancy conversion: w at level interfaces -> cell centres, rho' at centres
    w = np.asarray(w)
    wc = 0.5 * (w[..., :-1] + w[..., 1:]) if w.shape[-1] == np.asarray(rho_p).shape[-1] + 1 else w
    dV = area[..., None] * np.asarray(h_k) * np.asarray(s.land_mask.data)[..., None]
    out["C_b"] = float(-constants.g * np.sum(np.asarray(rho_p) * wc * dV))
    return out, ke


def main():
    arm = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 450
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    kw = dict(E.BASE, **E.ARMS[arm])
    state, model = E.channel(**kw)
    state = state._replace(u=state.u.replace(data=jnp.zeros_like(state.u.data)),
                           v=state.v.replace(data=jnp.zeros_like(state.v.data)))
    dt = E.T._DT
    s = state
    for k in range(n + 1):
        s1 = model.step(s, dt)
        if k % every == 0:
            wk, ke0 = work(s, model, dt)
            _, ke1 = work(s1, model, dt)
            print(json.dumps(dict(step=k, KE=ke0, dKEdt_actual=(ke1 - ke0) / dt, **wk)), flush=True)
        s = s1


if __name__ == "__main__":
    main()
