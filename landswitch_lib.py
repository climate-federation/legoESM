"""Shared by cells.py and towers.py: production's land of the code in $REPO (config/amip/amip_production.yaml), one change per arm."""
import glob, os, sys, types  # noqa: E401
RP = os.environ["REPO"]; sys.path[:0] = [RP + "/src", *glob.glob(RP + "/packages/*/"), RP]
import numpy as np  # noqa: E402
import jax; jax.config.update("jax_enable_x64", True)  # noqa: E401,E702
import jax.numpy as jnp  # noqa: E402
import equinox as eqx  # noqa: E402
import legoesm  # noqa: E402
assert all(p.startswith(RP + "/") for p in legoesm.__path__), list(legoesm.__path__)
from legoesm import constants  # noqa: E402
from legoesm.core.precision import match_leaf_dtypes  # noqa: E402
from legoesm.driver import model_driver as md  # noqa: E402
from legoesm.driver.run_config_yaml import load_yaml_config  # noqa: E402
from legoesm.land import clm_surface_map as csm  # noqa: E402
from legoesm.land.boundary_data import apply_canopy_updater  # noqa: E402
from legoesm.land.multilayer_land import (  # noqa: E402
    gather_land_columns, init_multilayer_land_state, seed_snow_layers, step_multilayer_land_with_diagnostics)
from legoesm.land.snow_column import SnowColumnState, column_enthalpy  # noqa: E402
from legoesm.land.soil_grid import make_soil_grid  # noqa: E402
from legoesm.land.soil_thermal import soil_layer_enthalpy  # noqa: E402
D = os.path.dirname(os.path.abspath(__file__))
AP = "/work/bb1596/b309178/diffESM/legoesm_ap/data/"
CLM = AP + "clm/surfdata_1.9x2.5_16pfts_CMIP6_simyr2000.nc"
IC = D + "/soil_ic_mpas6_era5T_19790101_v3.npz"
L5, L5C = {"land_snow_scheme": "layered"}, {"land_snow_scheme": "layered", "land_snow_layers": "clm5"}
OM, EX = {"land_soil_heat_scheme": "clm5"}, {"land_canopy_implicit_ground_flux": False}
ARMS = {"A": {}, "Ao": {}, "B": L5, "Bc": L5C, "S": OM, "C": L5 | OM, "Cc": L5C | OM, "K": L5 | OM, "Kc": L5C | OM, "Ks": OM, "Pc": L5C | EX, "Bw": L5C,  # K, Kc, Ks: organic matter with production's calibrated minerals (patch below); Pc: planted, explicit canopy flux
        "old_A": {"land_soil_organic_heat": False, "land_snow_scheme": "bulk"}, "old_O": {"land_snow_scheme": "bulk"}, "old_B": {"land_soil_organic_heat": False}, "old_N": {}, "old_P": EX, "old_Oc": {"land_snow_scheme": "bulk"}, "old_Nc": {}}  # old_Oc, old_Nc: as old_O, old_N with the organic matter of CLM5's own map


def configuration(arm):
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    p = build_arg_parser(); p.set_defaults(**load_yaml_config(RP + "/config/amip/amip_production.yaml", p))  # noqa: E702
    a = [x for k in ("ic-path", "forcing-path", "sic-path", "solar-file", "ozone-file", "ghg-file", "aerosol-file", "volcanic-aerosol-file", "topography") for x in ("--" + k, "/dummy/" + k)]
    a += ["--days", "10", "--output", "/dummy/out", "--clm-surfdata-path", CLM, "--land-mask-file", AP + "clm/sftlf_clm_1.9x2.5.nc", "--surfdata", AP + "legoesm_surfdata_c260716.nc"]
    c = build_config_from_args(_postprocess_args(p.parse_args(a), p))
    print("production says", {k: getattr(c, k, None) for k in ("land_snow_scheme", "land_canopy_implicit_ground_flux", "land_soil_freeze_thaw", "land_canopy_plant_types", "land_update_seconds", "precision")}, flush=True)
    c = c._replace(**ARMS[arm]); print("arm", arm, ARMS[arm], flush=True); return c  # noqa: E702


def tuned_minerals():
    """clm5 soil heat whose mineral part keeps production's plant-type factors (what 3171 mixes the organic matter with)."""
    from legoesm.land.soil_thermal import C_ORGANIC_SOLID, K_ORGANIC_SOLID
    plain, arrays = csm.clm5_soil_thermal_config, csm.multilayer_thermal_arrays

    def f(m, z_mid):
        t = plain(m, z_mid); om = t.organic_frac
        k, c = (x[:, None] for x in arrays(m["pft_fractions"], m["pct_sand"], m["pct_clay"], m["glacier_frac"], csm._TUNED_PFT_KSCALE_MULTILAYER, csm._TUNED_PFT_CSCALE_MULTILAYER, csm.TUNED_GLACIER_CBOOST_MULTILAYER))
        k0, c0 = (x[:, None] for x in arrays(m["pft_fractions"], m["pct_sand"], m["pct_clay"], 0.0 * m["glacier_frac"], csm._TUNED_PFT_KSCALE_MULTILAYER, csm._TUNED_PFT_CSCALE_MULTILAYER, csm.TUNED_GLACIER_CBOOST_MULTILAYER))
        return t._replace(k_solid=k + om * (K_ORGANIC_SOLID - k0), C_soil=c + om * (C_ORGANIC_SOLID - c0))
    csm.clm5_soil_thermal_config = f


def water_without_heat():
    """Probe Bw: the water that moves in the soil brings no heat of its own, as on the path of the bulk snow."""
    import inspect
    from legoesm.land import multilayer_land, soil_thermal
    src = inspect.getsource(soil_thermal.add_moved_water_heat); assert src.count("moved = thomas_solve(") == 1  # noqa: E702
    exec(src.replace("moved = thomas_solve(", "moved = 0.0 * thomas_solve("), soil_thermal.__dict__); multilayer_land.add_moved_water_heat = soil_thermal.add_moved_water_heat  # noqa: E702


def heat_before_water():
    """Probe Ao: production's one store of snow, but the soil's heat is solved with the water of the START of the step, as on the path of the layers (CLM5's order)."""
    from legoesm.land import multilayer_land as ml
    richards, thermal, start = ml.solve_richards, ml.solve_soil_thermal, []

    def r(psi, theta, *a, **k): start.append(theta); return richards(psi, theta, *a, **k)  # noqa: E702

    def t(T, theta, *a, **k):
        if k.get("return_robin_flux"): assert start; theta = start[-1]  # noqa: E701,E702  # the final solve only, after solve_richards in the same step
        return thermal(T, theta, *a, **k)
    ml.solve_richards, ml.solve_soil_thermal = r, t


def clm5_organic_map(lat, lon):
    """3171's own formula with the organic matter of CLM5's map (the 1.9 x 2.5 degree surface file) instead of ours."""
    import xarray as xr
    import legoesm.land.boundary_data as bd
    plain = bd.with_organic_soil_heat; bottom = [.0175, .0451, .0906, .1655, .2891, .4929, .8289, 1.3828, 2.2961, 3.4331]  # of the file's levels [m]  # noqa: E702

    def f(cfg, gsd):
        ds = xr.open_dataset(CLM); o = np.asarray(csm._nearest_regrid(ds["LATIXY"].values[:, 0], ds["LONGXY"].values[0, :], ds["ORGANIC"].values, np.degrees(lat), np.degrees(lon))).T  # noqa: E702
        om = np.clip(o[:, np.minimum(np.searchsorted(bottom, np.asarray(make_soil_grid(cfg.soil_grid).z_node)), 9)] / 130., 0., 1.); own = plain(cfg, gsd).thermal.organic_fraction  # noqa: E702
        print("organic share, our map", np.asarray(own).mean(0).round(2), "CLM5's map", om.mean(0).round(2), flush=True)
        return cfg._replace(thermal=cfg.thermal._replace(organic_fraction=jnp.where(jnp.asarray(own).max(1, keepdims=True) > 0, jnp.asarray(om), 0.)))
    bd.with_organic_soil_heat = f


def tile(arm, lat, lon):
    """(config, land config, start parameters, per-step inputs, carbon) of the columns lat, lon [rad]: every surface map is read column by column."""
    c = configuration(arm)
    if arm in ("K", "Kc", "Ks"): tuned_minerals()  # noqa: E701
    if arm in ("old_Oc", "old_Nc"): clm5_organic_map(lat, lon)  # noqa: E701
    if arm == "Bw": water_without_heat()  # noqa: E701
    if arm == "Ao": heat_before_water()  # noqa: E701
    t = md.build_multilayer_land_tile(c, lat, lon, types.SimpleNamespace(lat=lat, lon=lon, grid_area=np.ones(lat.size)))
    th = t["cfg"].thermal
    print("two-leaf implicit", t["cfg"].surface_scheme.implicit_ground_flux, "snow", t["cfg"].snow_scheme, "scheme", getattr(th, "scheme", "-"), "k_solid mean", float(jnp.mean(jnp.asarray(th.k_solid))), "C_soil mean", float(jnp.mean(jnp.asarray(th.C_soil))),
          "organic", float(jnp.mean(jnp.asarray(getattr(th, "organic_frac", None) if getattr(th, "organic_frac", None) is not None else getattr(th, "organic_fraction", 0) if getattr(th, "organic_fraction", None) is not None else 0.0))), flush=True)
    return c, t, (t["params_update_factory"]().canopy_updater_inputs, t["cfg"], t["params"], t["carbon"], jnp.asarray(lat))


def make_day(year, soil_grid):
    dz = jnp.asarray(make_soil_grid(soil_grid).dz)

    def body(own):
        pre, cfg, par, carb, lat = own; nc = lat.size; flat = lambda x: jnp.broadcast_to(jnp.asarray(x, jnp.float64).reshape(-1) if jnp.ndim(x) else x, (nc,))  # noqa: E731,E702

        def step(s, x):
            a, dy, l_ = x; raw, _ = apply_canopy_updater(pre, s.theta_soil[:, 0], l_, jnp.asarray(year)); p = md._carry_unset_land_params(raw, par)  # noqa: E702
            new, r, _, d = step_multilayer_land_with_diagnostics(s, a, cfg, 1.0, 1800., lat=lat, doy=dy, land_params=p, carbon_state=carb); new = match_leaf_dtypes(new, s)  # noqa: E702
            heat = soil_layer_enthalpy(new.T_soil, new.theta_soil, dz, cfg.hydraulics, cfg.thermal)
            o = dict(top0=s.T_soil[:, 0], top=new.T_soil[:, 0], skin=r.T_rad, h=r.shflx, le=r.lhflx, rn=d.sw_net + d.lw_net, evap=r.surface_mass_flux, runoff=r.freshwater_flux, swe=new.snow_depth, lai=p.LAI, gpp=0. if d.gpp is None else d.gpp, T_2m=d.T_2m,
                     held=d.held, fallback=d.fallback, rejected=d.fallback_rejected, unconverged=d.soil_unconverged)
            if cfg.snow_scheme == "layered" and hasattr(csm, "clm5_soil_thermal_config"):  # RULE 0, as in test_water_and_energy_close_with_snow_layers: snow + soil heat [J/m2 per step], surface [W/m2]
                pack = lambda s: column_enthalpy(SnowColumnState(s.snow_ice_layers, s.snow_liq_layers, s.snow_T_layers, s.snow_rho_layers))  # noqa: E731
                gain = pack(new) - pack(s) + (heat - soil_layer_enthalpy(s.T_soil, s.theta_soil, dz, cfg.hydraulics, cfg.thermal) - constants.rho_water * constants.L_f * dz * (new.theta_soil - s.theta_soil)).sum(1)
                o |= dict(open_column=gain - 1800. * (d.snow_ground_heat_applied + cfg.thermal.Q_geothermal) - d.snow_advected_heat, open_surface=o["rn"] - r.shflx - r.lhflx - d.snow_ground_heat_applied)
            return new, ({k: flat(v) for k, v in o.items()}, new.T_soil, heat)
        return step
    return eqx.filter_jit(lambda s, xs, own: jax.lax.scan(body(own), s, xs))


def numpy_state(s):
    return {f: np.asarray(getattr(s, f)) for f in s._fields if getattr(s, f) is not None and np.ndim(getattr(s, f)) >= 1}


def graft(s, cfg, z):
    """State ``s`` with the fields of ``z``; a pack without layers is divided into layers as the model does it at a restart."""
    same = lambda f: np.shape(z[f]) == np.shape(getattr(s, f))  # noqa: E731
    get = {f: jnp.asarray(z[f], jnp.float64) for f in s._fields if getattr(s, f) is not None and f in z and (same(f) or f != "canopy_x")}
    assert all(same(f) for f in get), {f: (np.shape(z[f]), np.shape(getattr(s, f))) for f in get if not same(f)}
    print("state taken over:", sorted(get), flush=True); s = s._replace(**get)  # noqa: E702
    return seed_snow_layers(s, cfg) if cfg.snow_scheme == "layered" and "snow_T_layers" not in z else s
