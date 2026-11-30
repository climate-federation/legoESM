"""Energy time series of the lat-lon active-front channel (test_ab2_scope xfail).

Usage: python latlon_front_energy.py ARM [n_steps] [every]
Arms are config overrides on the test channel (see ARMS).  Prints, every
`every` steps: max|u|, max|v|, KE, PE, E=KE+PE (J), T min/max, eta max.
PE = sum g*rho*z*dV + 0.5*rho0*g*eta^2*area, rho from the model's EOS path.
Clean (conserved) only for a linear EOS; with Wright it is indicative.
"""
import json
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm import constants
from legoesm.core.precision import set_policy, PrecisionPolicy
from legoesm.ocean.eos import LinearEOSConfig

set_policy(PrecisionPolicy.fp64())
sys.path.insert(0, "tests/ocean/unit")
import test_ab2_scope as T  # noqa: E402

LIN = dict(eos="linear", eos_linear=LinearEOSConfig())
BASE = dict(outer_integrator="ab2", ab2_scope="total", bottom_drag_r=0.0)
ARMS = {
    "test": {},
    "lin": LIN,
    "lin_noeta": dict(LIN, barotropic_diffusion_alpha=0.0),
    "lin_nobook": dict(LIN, barotropic_diffusion_book_transport=False),
    "lin_cor_ec": dict(LIN, coriolis_energy_conserving=True),
    "lin_Ah1e5": dict(LIN, A_h=1.0e5),
    "lin_bt30": dict(LIN, n_barotropic_substeps=30),
    "lin_upwind": dict(LIN, tracer_advection="upwind"),
    "lin_fe": dict(LIN, outer_integrator="forward_euler", ab2_scope="total"),
    "lin_passive": dict(eos="linear", eos_linear=LinearEOSConfig(alpha_T=0.0, beta_S=0.0)),
    "lin_f0": dict(LIN, _omega=0.0),
    "lin_bt30": dict(LIN, _nbt=30),
    "lin_bticn": dict(LIN, barotropic_solver="implicit_cn"),
    "lin_rigid": dict(LIN, barotropic_solver="rigid_lid"),
    "lin_rigid_eab2": dict(LIN, barotropic_solver="rigid_lid", coriolis_scheme="explicit_ab2"),
    "lin_fluxform": dict(LIN, momentum_advection="flux_form"),
    "lin_Ah0": dict(LIN, A_h=0.0),
    "lin_trap": dict(LIN, coriolis_time_scheme="trapezoidal"),
    "lin_trapstep": dict(LIN, coriolis_time_scheme="trapezoidal_step"),
    "lin_ecop": dict(LIN, coriolis_baroclinic_operator="energy_conserving"),
    "lin_trap_ecop": dict(LIN, coriolis_time_scheme="trapezoidal",
                          coriolis_baroclinic_operator="energy_conserving"),
    "lin_trapstep_ecop": dict(LIN, coriolis_time_scheme="trapezoidal_step",
                              coriolis_baroclinic_operator="energy_conserving"),
    "test_trapstep_ecop": dict(coriolis_time_scheme="trapezoidal_step",
                               coriolis_baroclinic_operator="energy_conserving"),
    "test_trap": dict(coriolis_time_scheme="trapezoidal"),
    "test_ec_both": dict(coriolis_baroclinic_operator="energy_conserving",
                         barotropic_coriolis="een_metric"),
    "test_bteen": dict(barotropic_coriolis="een_metric"),
    "lin_ecop_bteen": dict(LIN, coriolis_baroclinic_operator="energy_conserving",
                           barotropic_coriolis="een_metric"),
    "lin_ecop_icn_ec": dict(LIN, coriolis_baroclinic_operator="energy_conserving",
                            barotropic_solver="implicit_cn", coriolis_energy_conserving=True),
    "lin_ecop_f0": dict(LIN, coriolis_baroclinic_operator="energy_conserving", _omega=0.0),
    "lin_ecop_trap_icn_ec": dict(LIN, coriolis_baroclinic_operator="energy_conserving",
                                 coriolis_time_scheme="trapezoidal",
                                 barotropic_solver="implicit_cn", coriolis_energy_conserving=True),
}


def channel(_omega=None, _nbt=None, **kw):
    """test_ab2_scope._channel with the grid rotation / barotropic substep
    count exposed (the test helper hard-codes both)."""
    import legoesm.grids.latlon as gl
    from legoesm.ocean.state import LatLonCGridOceanConfig as C
    orig_grid, orig_ff = gl.create_latlon_grid, C.from_flat
    try:
        if _omega is not None:
            gl.create_latlon_grid = lambda *a, **k: orig_grid(*a, omega=_omega, **k)
        if _nbt is not None:
            C.from_flat = classmethod(lambda cls, **k: orig_ff(**dict(k, n_barotropic_substeps=_nbt)))
        return T._channel(**kw)
    finally:
        gl.create_latlon_grid = orig_grid
        C.from_flat = classmethod(orig_ff.__func__)


def energy(s, model):
    grid, zc = model.grid, model.z_coord
    rho0 = model.config.rho_0
    g = constants.g
    area = np.asarray(grid.area)
    H = np.asarray(s.H_bathy.data)
    eta = np.asarray(s.eta.data)
    wet = np.asarray(s.land_mask.data)
    J = np.where(H > 0, (H + eta) / np.where(H > 0, H, 1.0), 1.0)
    dz = np.asarray(zc.dz_ref)[None, None, :] * J[..., None]
    zt = -np.cumsum(dz, axis=-1) + 0.5 * dz + eta[..., None]
    u = np.asarray(s.u.data)
    v = np.asarray(s.v.data)
    uc = 0.5 * (u[:, :-1] + u[:, 1:]) if u.shape[1] == area.shape[1] + 1 else u
    vc = 0.5 * (v[:-1] + v[1:]) if v.shape[0] == area.shape[0] + 1 else v
    dV = area[..., None] * dz * wet[..., None]
    ke = 0.5 * rho0 * np.sum((uc ** 2 + vc ** 2) * dV)
    from legoesm.ocean.eos import make_eos_fn
    cfg = model.config
    eos_fn = make_eos_fn(cfg.eos, cfg.eos_linear, rho0=rho0)
    p = rho0 * g * (-zt)
    rho = np.asarray(eos_fn(s.T.data, s.S.data, jnp.asarray(p)))
    pe = g * np.sum(rho * zt * dV) + 0.5 * rho0 * g * np.sum(eta ** 2 * area * wet)
    Tm = np.asarray(s.T.data)[wet.astype(bool)]
    return dict(umax=float(np.abs(u).max()), vmax=float(np.abs(v).max()), KE=float(ke),
                PE=float(pe), E=float(ke + pe), Tmin=float(Tm.min()), Tmax=float(Tm.max()),
                etamax=float(np.abs(eta).max()))


def main():
    arm = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 700
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 25
    kw = dict(BASE, **ARMS[arm])
    state, model = channel(**kw)
    state = state._replace(u=state.u.replace(data=jnp.zeros_like(state.u.data)),
                           v=state.v.replace(data=jnp.zeros_like(state.v.data)))
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    print(json.dumps(dict(arm=arm, sha=sha, dt=T._DT, kw={k: str(v) for k, v in kw.items()})))
    e0 = energy(state, model)
    print(json.dumps(dict(step=0, **e0)), flush=True)
    s = state
    for k in range(1, n + 1):
        s = model.step(s, T._DT)
        if k % every == 0:
            e = energy(s, model)
            e["dE"] = e["E"] - e0["E"]
            print(json.dumps(dict(step=k, **e)), flush=True)
            if not np.isfinite(e["E"]):
                print(json.dumps(dict(fatal="nonfinite", step=k)))
                break


if __name__ == "__main__":
    main()
