"""record.py: the coupled model with a recorder on the land step (every half hour, all land columns); the model's own numbers are not touched.
REC=folder; python record.py <run_amip arguments>.  rec.rRR.dDDD.npz holds 48 half hours; ``cell`` = global cell, ``owned`` false on copies of a neighbour processor's cells."""
import atexit, os, runpy, sys  # noqa: E401
import numpy as np
import jax, jax.numpy as jnp  # noqa: E401
from legoesm import constants
from legoesm.land import multilayer_land as ml
from legoesm.land.snow_column import SnowColumnState, column_enthalpy
from legoesm.land.soil_grid import make_soil_grid
from legoesm.land.soil_thermal import soil_layer_enthalpy

plain = ml.step_multilayer_land_with_diagnostics
F64 = ("store",)


def terms(s, a, cfg, dt, new, r, d):
    """Fluxes [W/m2, kg/m2/s], state after the step, and what the step leaves open: water [kg/m2], energy [J/m2], surface [W/m2]."""
    nc = s.T_soil.shape[0]; dz = jnp.asarray(make_soil_grid(cfg.soil_grid).dz); z = lambda x: jnp.zeros(nc) if x is None else jnp.broadcast_to(jnp.asarray(x, jnp.float64), (nc,))  # noqa: E731,E702
    get = lambda s, k: z(getattr(s, k, None))  # noqa: E731
    store = lambda s: (s.theta_soil * dz).sum(1) * constants.rho_water + get(s, "surface_water") * constants.rho_water + s.snow_depth + get(s, "W_canopy") + get(s, "W_canopy_snow")  # noqa: E731
    H = lambda s: soil_layer_enthalpy(s.T_soil, s.theta_soil, dz, cfg.hydraulics, cfg.thermal)  # noqa: E731
    soil = (H(new) - H(s) - constants.rho_water * constants.L_f * dz * (new.theta_soil - s.theta_soil)).sum(1)
    rn = z(d.sw_net) + z(d.lw_net); g = rn - r.shflx - r.lhflx  # noqa: E702
    if cfg.snow_scheme == "layered":
        pack = lambda s: column_enthalpy(SnowColumnState(s.snow_ice_layers, s.snow_liq_layers, s.snow_T_layers, s.snow_rho_layers))  # noqa: E731
        heat = pack(new) - pack(s) + soil - dt * (d.snow_ground_heat_applied + cfg.thermal.Q_geothermal) - d.snow_advected_heat; surf = g - d.snow_ground_heat_applied  # noqa: E702
    else:  # one store of ice at the melting point (liquid at the melting point = 0)
        ice = lambda s: s.snow_depth + get(s, "W_canopy_snow")  # noqa: E731
        heat = soil - constants.L_f * (ice(new) - ice(s)) + constants.L_f * dt * (a.precip_snow - z(r.frozen_mass_flux)) - dt * (g + cfg.thermal.Q_geothermal); surf = jnp.zeros(nc)  # noqa: E702
    o = dict(top0=s.T_soil[:, 0], skin=r.T_rad, t2m=jnp.full(nc, jnp.nan) if d.T_2m is None else d.T_2m, tair=a.T_lowest, h=r.shflx, le=r.lhflx, rn=rn, g=g, evap=r.surface_mass_flux, runoff=r.freshwater_flux, rain=a.precip_total, snowf=a.precip_snow, swe=new.snow_depth,
             store=store(new), open_water=store(new) - store(s) - dt * (a.precip_total - r.surface_mass_flux - r.freshwater_flux), open_heat=heat, open_surface=surf, held=z(d.held), fallback=z(d.fallback), rejected=z(d.fallback_rejected), sw=a.sw_down, lw=a.lw_down)
    return {k: z(v) for k, v in o.items()} | {f"T{i}": new.T_soil[:, i] for i in range(6)}


if __name__ == "__main__":
    from legoesm.driver.model_driver import ModelDriver
    OUT, BUF, IDX, DRV, N = os.environ["REC"], [], [], [], [0]; os.makedirs(OUT, exist_ok=True)  # noqa: E702

    def flush():
        if not BUF: return  # noqa: E701
        p = DRV[0]._voronoi_layout.partition; i = np.asarray(IDX[0])  # noqa: E702
        f = f"{OUT}/rec.r{p.rank:02d}.d{N[0]:03d}"; np.savez(f + ".tmp.npz", cell=np.asarray(p.local_cells)[i], owned=i < p.n_owned_cells, **{k: np.stack([b[k] for b in BUF]).astype(np.float64 if k in F64 else np.float32) for k in BUF[0]}); os.replace(f + ".tmp.npz", f + ".npz"); BUF.clear()  # noqa: E702

    def keep(o):
        BUF.append({k: np.asarray(v) for k, v in o.items()})
        if len(BUF) == 48: flush(); N[0] += 1  # noqa: E701,E702

    def step(s, a, cfg, umin, dt, **k):
        out = plain(s, a, cfg, umin, dt, **k); jax.debug.callback(keep, terms(s, a, cfg, dt, out[0], out[1], out[3]), ordered=True); return out  # noqa: E702
    ml.step_multilayer_land_with_diagnostics = step
    scatter0, run0 = ml.scatter_land_columns, ModelDriver._run_column

    def scatter(full, new, idx, n): IDX.append(idx); return scatter0(full, new, idx, n)  # noqa: E702
    ml.scatter_land_columns = scatter

    def run(self, *a, **k): DRV.append(self); return run0(self, *a, **k)  # noqa: E702
    ModelDriver._run_column = run; atexit.register(flush)  # noqa: E702
    S = os.environ["REPO"] + "/scripts/run/run_amip.py"; sys.argv = [S, *sys.argv[1:]]; runpy.run_path(S, run_name="__main__")  # noqa: E702
