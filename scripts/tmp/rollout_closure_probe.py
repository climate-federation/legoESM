"""Measure RULE 0 exchange imbalances of the differentiable coupled rollout.

Small x64 cases, identity atmosphere step, so every atmosphere change is the
coupling.  Ocean side = the forcing actually handed to ``ocean_model._step_impl``
(recorded via ``jax.debug.callback``).  Prints per-coupling-step imbalances in
J / kg / N s and as global-mean fluxes (W/m², kg/m²/s, N/m²).

On main b6abac2487 (before the closure fix) it measured rain +5.0e-6 kg/m²/s,
C-grid meridional stress 1.0e-3 N/m², apply_momentum_tendency=False 0.031
N/m² (flag since removed), unreturned friction heat 0.23 W/m².
"""

from __future__ import annotations

import subprocess

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.core.precision import PrecisionPolicy, set_policy  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (  # noqa: E402
    CGridLatLonHydrostaticState,
)
from legoesm.core.state import HydrostaticState  # noqa: E402
from legoesm.coupler.functional_rollout import (  # noqa: E402
    CoupledFunctionalCarry,
    coupled_total_energy,
    integrate_coupled_functional,
    make_coupled_functional_step,
)
from legoesm.coupler.grid_remap import make_grid_remapper  # noqa: E402
from legoesm.grids.latlon import create_latlon_grid  # noqa: E402
from legoesm.grids.vertical import create_sigma_coordinate  # noqa: E402
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel  # noqa: E402
from legoesm.ocean.init_latlon_cgrid import (  # noqa: E402
    idealized_bathymetry_latlon_cgrid,
    rest_state_latlon_cgrid_ocean,
)
from legoesm.ocean.simple_ocean import SimpleOceanConfig, init_slab_state  # noqa: E402
from legoesm.ocean.state import LatLonCGridOceanConfig  # noqa: E402
from legoesm.ocean.vertical import create_ocean_z_star  # noqa: E402

N_LEV = 3
DT = 600.0
PRECIP = 1.0e-5  # prescribed precipitation [kg/m²/s]


class _Recorder:
    """Wraps the ocean model; logs the surface forcing each ocean step receives."""

    def __init__(self, model):
        self.m = model
        self.config = model.config
        self.log = []

    def _step_impl(self, st, dt, *, freshwater, surface_forcing):
        sf, fw = surface_forcing, freshwater
        jax.debug.callback(
            lambda *a: self.log.append([np.asarray(x) for x in a]),
            sf.q_net, sf.tau_x, sf.tau_y, fw.precip, fw.evap,
        )
        return self.m._step_impl(st, dt, freshwater=fw, surface_forcing=sf)


def _ocean(grid):
    z = create_ocean_z_star(n_levels=3, H_max=3000.0)
    H, mask = idealized_bathymetry_latlon_cgrid(grid, H_max=3000.0, land_lat_threshold=45.0)
    cfg = LatLonCGridOceanConfig.from_flat(
        barotropic_solver="explicit_substep", n_barotropic_substeps=3,
        momentum_time_integrator="euler", pgf_scheme="smc03",
        implicit_vertical_mixing=True, A_h=2.0e4,
    )
    model = LatLonCGridOceanModel(grid, z, cfg)
    st = rest_state_latlon_cgrid_ocean(
        grid, z, T_water_init_C=16.0, T_deep=4.0, S_uniform=35.0,
        land_mask_override=mask, H_bathy_override=H,
    )
    model.prime_step_caches(st)
    model._ensure_vertex_mask(st)
    return model, st


def _atm(n_lat, n_lon, cgrid):
    s3 = (n_lat, n_lon, N_LEV)
    T = jnp.full(s3, 285.0)
    ps = jnp.full((n_lat, n_lon), 100500.0)
    if cgrid:
        return CGridLatLonHydrostaticState(
            u=jnp.full((n_lat, n_lon + 1, N_LEV), 6.0),
            v=jnp.full((n_lat + 1, n_lon, N_LEV), 3.0).at[0].set(0.0).at[-1].set(0.0),
            T=T, p_s=ps, phis=jnp.zeros((n_lat, n_lon)),
        )
    return HydrostaticState(
        u=jnp.full(s3, 6.0), v=jnp.full(s3, 3.0), T=T, p_s=ps,
        phis=jnp.zeros((n_lat, n_lon)),
    )


def _atm_totals(atm, q_v, sigma, area, cgrid):
    """(enthalpy J, water kg, x-momentum, y-momentum [kg m/s]) of the atmosphere."""
    p_half = sigma.pressure_at_half(atm.p_s)
    m = (p_half[..., 1:] - p_half[..., :-1]) / constants.g * area[..., None]
    H = jnp.sum(m * (constants.c_pd * atm.T + constants.L_v * q_v))
    W = jnp.sum(m * q_v)
    if not cgrid:
        return H, W, jnp.sum(m * atm.u), jnp.sum(m * atm.v)
    # Unique u faces (last column duplicates the first); v faces 1..n_lat-1.
    m_u = 0.5 * (m + jnp.roll(m, 1, axis=1))
    m_v = 0.5 * (m[:-1] + m[1:])
    return H, W, jnp.sum(m_u * atm.u[:, :-1]), jnp.sum(m_v * atm.v[1:-1])


def _case(name, *, cgrid=False, cross_grid=False, slab=False):
    a_grid = create_latlon_grid(n_lat=6, n_lon=12)
    o_grid = create_latlon_grid(n_lat=8, n_lon=16) if cross_grid else a_grid
    sigma = create_sigma_coordinate(n_levels=N_LEV)
    a_area = jnp.asarray(a_grid.area)
    o_area = jnp.asarray(o_grid.area)
    kw = {}
    if cross_grid:
        r = make_grid_remapper(a_grid, o_grid)
        kw = dict(a2o_weights=r.a2o, o2a_weights=r.o2a)
    rec = None
    if slab:
        ost = init_slab_state((o_grid.n_lat, o_grid.n_lon), T_sfc_init=296.0)
        kw["slab_ocean_config"] = SimpleOceanConfig(mode="slab", h_mix=25.0)
    else:
        model, ost = _ocean(o_grid)
        rec = _Recorder(model)
        kw.update(ocean_model=rec, ocean_dt=DT)
    step = make_coupled_functional_step(
        atm_step_fn=lambda s, _dt: s, sigma=sigma, atm_dt=DT, n_atm_substeps=1,
        sw_down=200.0, lw_down=330.0, precip_total=PRECIP,
        atm_cell_area=a_area, **kw,
    )
    atm0 = _atm(a_grid.n_lat, a_grid.n_lon, cgrid)
    q0 = jnp.full(atm0.T.shape, 0.008)
    c0 = CoupledFunctionalCarry(atm_state=atm0, ocean_state=ost, q_v=q0)
    c1 = integrate_coupled_functional(c0, step, n_segments=1, checkpoint=False)
    t0 = _atm_totals(c0.atm_state, q0, sigma, a_area, cgrid)
    t1 = _atm_totals(c1.atm_state, c1.q_v, sigma, a_area, cgrid)
    dH, dW, dMx, dMy = (float(b - a) for a, b in zip(t0, t1))
    A = float(jnp.sum(a_area))
    rad = float(jnp.sum(o_area * c1.net_rad_abs_int))
    if rec is not None:
        q_net, tx, ty, pr, ev = rec.log[-1]
        oa = np.asarray(o_area)
        H_o = float(np.sum(oa * q_net)) * DT - rad      # turbulent heat INTO ocean [J]
        W_o = float(np.sum(oa * (pr - ev))) * DT        # water INTO ocean [kg]
        Mx_o = -float(np.sum(oa * tx)) * DT             # ocean core applies -tau
        My_o = -float(np.sum(oa * ty)) * DT
        mk = np.asarray(ost.land_mask.data if hasattr(ost.land_mask, "data") else ost.land_mask)
        Ao = float(np.sum(oa))
        print(f"  diag: ocean wet frac {np.sum(oa*mk)/Ao:.4f}; ocean-side means: evap {np.sum(oa*ev)/Ao:.4e} "
              f"precip {np.sum(oa*pr)/Ao:.4e} q_net {np.sum(oa*q_net)/Ao:.4e} rad {rad/Ao/DT:.4e}; "
              f"atm-side: evap {dW/A/DT:.4e}; q_net on land rows max {np.max(np.abs(q_net*(1-mk))):.3e}; "
              f"A_atm {A:.6e} A_ocn {Ao:.6e}", flush=True)
        if not cross_grid:
            p_half = sigma.pressure_at_half(atm0.p_s)
            dpl = np.asarray(p_half[..., -1] - p_half[..., -2])
            e_atm = np.asarray(c1.q_v - q0)[..., -1] * dpl / constants.g / DT
            print("  rows mask", mk[:, 0], "\n  E_atm", e_atm[:, 0], "\n  E_ocn", ev[:, 0],
                  "\n  dtypes", q_net.dtype, ev.dtype, flush=True)
    else:  # slab: no water or momentum store; heat via slab T_sfc
        sp = SimpleOceanConfig(mode="slab", h_mix=25.0)
        C = sp.rho_ocean * sp.c_ocean * sp.h_mix
        dTs = c1.ocean_state.T_sfc.data - c0.ocean_state.T_sfc.data
        H_o = float(jnp.sum(o_area * C * dTs)) - rad
        W_o = float(jnp.sum(a_area * c1.slab_water_int))         # into slab reservoir
        Mx_o, My_o = (float(x) for x in jnp.sum(a_area * c1.slab_momentum_int, axis=(1, 2)))

    def _e_atm(st, q):  # moist enthalpy + kinetic energy of the atmosphere only
        zero = init_slab_state(st.p_s.shape, T_sfc_init=0.0)
        c = CoupledFunctionalCarry(atm_state=st, ocean_state=zero, q_v=q)
        return float(coupled_total_energy(c, sigma, a_area, a_area, SimpleOceanConfig()))

    dKE = (_e_atm(c1.atm_state, c1.q_v) - _e_atm(atm0, q0)) - dH
    print(f"  atm KE change {dKE / A / DT:+.4e} W/m2 (included in heat)", flush=True)
    dH = dH + dKE
    res = dict(heat=dH + H_o, water=dW + W_o, mx=dMx + Mx_o, my=dMy + My_o)
    print(
        f"{name}: per step heat {res['heat']:+.4e} J = {res['heat']/A/DT:+.4e} W/m2 "
        f"(atm got {dH/A/DT:+.3e}); water {res['water']:+.4e} kg = {res['water']/A/DT:+.4e} kg/m2/s "
        f"(P={PRECIP:.1e}); mom_x {res['mx']:+.4e} N s = {res['mx']/A/DT:+.4e} N/m2 "
        f"(atm got {dMx/A/DT:+.3e}); mom_y {res['my']:+.4e} N s = {res['my']/A/DT:+.4e} N/m2 "
        f"(atm got {dMy/A/DT:+.3e})",
        flush=True,
    )


if __name__ == "__main__":
    set_policy(PrecisionPolicy.fp64())
    print("git", subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                text=True).stdout.strip(), "x64", jax.config.read("jax_enable_x64"))
    _case("A same-grid collocated 3D ocean, land poleward of 45")
    _case("B cross-grid 6x12 atm / 8x16 ocean, land", cross_grid=True)
    _case("C same-grid C-grid atm, 3D ocean", cgrid=True)
    _case("E slab ocean, collocated atm", slab=True)
