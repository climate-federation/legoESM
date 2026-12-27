#!/usr/bin/env python3
"""LandBench: legoESM's land model at the flux towers, written as a submission for scripts/validate/landbench/score_towers.py.

Same model as the global driver (build_physics and physics_step of run_lmip_biophys.py): the two-leaf canopy template TEMPLATE
without its values tuned on ERA5 (TUNED), i.e. literature defaults.  Weather: the benchmark's half-hourly tower forcing and
monthly CO2; 30-min steps in local standard time on the real calendar.  Soil and monthly leaf area: the ~1 degree surface map
at the tower.  Nothing measured at the towers but the weather is read.

Plant type: the tower's IGBP class and Koeppen climate through the table of run_ec_site.py; C4 grass or crop where the map
cell holds more C4 than C3 of that group; the most common type of the map cell where the class is unknown or not in the table.
Lake and glacier shares of the cell are dropped: a tower stands on land.
Spin-up: the years SPINUP repeated from the mean air temperature and half-saturated soil until no layer changes by more than
TOL_THETA and TOL_T, nor the water above the soil (snow, ponds, canopy) by more than TOL_ABOVE, from one cycle to the next; a
tower goes on from its own first settled cycle, or from cycle MAX_CYCLES.  Unsettled towers are listed (attribute "unsettled").
Submitted: fluxes as step means; NETRAD = the radiation the step absorbed (of a held step: that of the surface it kept); G = what
the ground took up at the surface, snow melt included, = NETRAD - LE - H, which is how the land step hands its corrections of the
canopy's ground flux to the air; no photosynthesis in a step without a canopy solution, as in the land step's own carbon exchange;
soil temperature and LIQUID soil water at SENSOR_DEPTH, mean of the values at the start and the end of the step.  Net carbon
exchange and respiration are not modelled (carbon pools off).
All choices voted by author, codex and GLM, 2026-12-25.

Run (Slurm): run_landbench_towers.py init OUT.zarr | run OUT.zarr --part I/N | check OUT.zarr
Towers are independent columns, so any number of parts may run at the same time.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import types

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import xarray as xr  # noqa: E402
import yaml  # noqa: E402
import zarr  # noqa: E402

_REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO / "scripts/data/landbench"), str(_REPO / "scripts/validate/landbench")]
import build_tower_store as bt  # noqa: E402
import score_towers as st  # noqa: E402
from legoesm import constants  # noqa: E402
from legoesm.diagnostics.water_budget import land_water_content_multilayer  # noqa: E402
from legoesm.land.boundary_data import init_land_surface_data, make_step_land_params_updater  # noqa: E402
from legoesm.land.forcing.landbench import STEP_S, model_day, read_co2, tower_forcing  # noqa: E402
from legoesm.land.lmip_config import validate_config  # noqa: E402
from legoesm.land.multilayer_land import init_multilayer_land_state, liquid_soil_water  # noqa: E402
from legoesm.land.soil_grid import make_soil_grid  # noqa: E402
from legoesm.land.surface_params import CLM5_PFT_NAMES  # noqa: E402
from scripts.run.run_ec_site import _CLM_PFT_BY_CLIMATE  # noqa: E402
from scripts.run.run_lmip_biophys import _args_from_config, build_physics, physics_step  # noqa: E402

FORCING = "/burg/glab/projects/LandBench/forcing/towers_met_hh.zarr"
CO2 = _REPO / "docs/landbench/co2_global_monthly.csv"
SURFDATA = "/burg-archive/glab/users/pg2328/legoESM/data/legoesm_surfdata_c260716.nc"
TEMPLATE = _REPO / "templates/land/biophysics/lmip_biophys_2deg.yaml"
TUNED = ("albedo", "glacier_albedo_vis", "glacier_albedo_nir", "root_depth_per_pft", "theta_wp_per_pft", "theta_fc_per_pft")
YEARS, SPINUP, MAX_CYCLES = (2000, 2020), (2000, 2004), 20
TOL_THETA, TOL_T, TOL_ABOVE = 1e-3, 1e-2, 1.0  # m3/m3, K, kg/m2
MAX_REJECTED = 1e-3            # share of a tower's steps that the land model may hold (no usable solution: state kept, LE = 0, H gives back what it received)
SENSOR_DEPTH = 0.05            # m; the store does not say how deep the shallowest sensor is
IGBP_CODE = {"ENF": 0, "EBF": 1, "DNF": 2, "DBF": 3, "MF": 4, "CSH": 5, "OSH": 6, "WSA": 7, "SAV": 8, "GRA": 9, "CRO": 10, "CNM": 12}
BOREAL = ("Dfc", "Dfd", "Dsc", "Dsd", "Dwc", "Dwd", "ET", "EF")
C4_OF = {"c3_grass": "c4_grass", "crop_c3": "crop_c4"}
SUBMITTED = ("LE_F_MDS", "H_F_MDS", "NETRAD", "G_F_MDS", "GPP_NT_VUT_REF", "SWC_F_MDS_1", "TS_F_MDS_1")
UMOL_S = 1 / (12.0e-6 * 86400)  # gC m-2 day-1 -> umolCO2 m-2 s-1, undoing the canopy's own 12 g/mol


def plant_type(igbp: str, koppen: str, cover) -> tuple[int, str]:
    """(CLM5 plant type, "class" or "map") of a tower; cover = fractions (17,) of the map cell."""
    cover = np.asarray(cover)
    if igbp[:3] not in IGBP_CODE or not koppen:
        return int(cover.argmax()), "map"
    climate = "tropical" if koppen[0] == "A" else "boreal" if koppen in BOREAL else "temperate"
    p = _CLM_PFT_BY_CLIMATE[IGBP_CODE[igbp[:3]]][climate]
    if (c4 := C4_OF.get(CLM5_PFT_NAMES[p])) and cover[CLM5_PFT_NAMES.index(c4)] > cover[p]:
        p = CLM5_PFT_NAMES.index(c4)
    return p, "class"


def configuration() -> dict:
    """The template's configuration without its tuned values, with this machine's surface map."""
    d = yaml.safe_load(TEMPLATE.read_text())
    for k in TUNED:
        del d["physics"][k]
    d["surfdata"]["path"] = SURFDATA
    return d


def settings() -> dict:
    """What a store says of its run, the same for all its parts; of the template only what the towers use: weather, years and time step are this file's."""
    return {"configuration": json.dumps({k: v for k, v in configuration().items() if k in ("physics", "surfdata")}), "forcing": FORCING, "spinup_years": list(SPINUP),
            "sensor_depth_m": SENSOR_DEPTH, "timestep_s": STEP_S, "git_sha": bt._git_sha()}


class Towers:
    """The model at some towers: parameters, step function and start state."""

    def __init__(self, sites, lat, lon, igbp, koppen, surfdata=None):
        args = _args_from_config(validate_config(configuration()), argparse.Namespace(output_dir="", n_devices=1, restart_from=""))
        cfg, self.step_fn, self.multilayer, glacier, roots = build_physics(args)
        grid = types.SimpleNamespace(lat=np.deg2rad(lat), lon=np.deg2rad(np.asarray(lon) % 360), grid_area=np.ones(len(sites)))
        self.cfg, _, gsd = init_land_surface_data(args.surfdata if surfdata is None else surfdata, grid, cfg, 1.0, glacier_alb=glacier, pft_root_params=roots)
        cover = np.asarray(gsd.pft_frac)
        if cover.shape[0] != 1:
            raise ValueError("expected a surface map of one year")
        self.sites, self.plants = list(sites), [plant_type(i, k, c) for i, k, c in zip(igbp, koppen, cover[0])]
        lai = np.asarray(gsd.lai_monthly).max(0)[np.arange(len(sites)), [p for p, _ in self.plants]]
        if bad := [s for s, (_, x), v in zip(sites, self.plants, lai) if x == "class" and not v > 0]:
            raise ValueError(f"the map has no leaf area for the plant type of {bad}")
        one = jnp.ones_like(gsd.f_land)
        gsd = gsd._replace(pft_frac=jnp.asarray(np.eye(cover.shape[2])[[p for p, _ in self.plants]][None], cover.dtype), f_land=one, f_lake=0 * one, f_glacier=0 * one)
        self.params, self.lat, self.year = make_step_land_params_updater(gsd, self.cfg.surface_scheme, glacier_alb=glacier, pft_root_params=roots), jnp.asarray(grid.lat), float(gsd.years[0])
        soil = make_soil_grid(self.cfg.soil_grid)
        self.dz = jnp.asarray(soil.dz)
        self.at_sensor = jnp.asarray([np.interp(SENSOR_DEPTH, np.asarray(soil.z_node), e) for e in np.eye(len(soil.dz))])  # weights of the layers
        self.spin = jax.jit(lambda s, xs: jax.lax.scan(self.spin_step, (s, jnp.zeros(len(sites), int)), xs)[0])
        self.run = jax.jit(lambda s, xs: jax.lax.scan(self.step, s, xs))

    def start(self, t_air):
        s = init_multilayer_land_state(len(self.sites), self.cfg)  # half saturation; T_soil is its only temperature
        return s._replace(T_soil=jnp.broadcast_to(jnp.asarray(t_air)[:, None], s.T_soil.shape))

    def sensor(self, s):
        return liquid_soil_water(s.theta_soil, s.T_soil, self.cfg) @ self.at_sensor, s.T_soil @ self.at_sensor

    def water(self, s):
        """All water of the column [kg/m2]."""
        w = land_water_content_multilayer(s.theta_soil, self.dz, s.snow_depth, 1.0, surface_water=s.surface_water)
        return w if s.W_canopy is None else w + s.W_canopy

    def above(self, s):
        """Water above the soil: snow, ponds, canopy [kg/m2]."""
        return self.water(s._replace(theta_soil=0 * s.theta_soil))

    def spin_step(self, carry, x):
        new, o = self.step(carry[0], x)
        return (new, carry[1] + o["rejected"]), None

    def step(self, state, x):
        forcing, doy = x
        land, lai = self.params(state.theta_soil[:, 0], doy, self.year)
        new, _, rejected, v, own = physics_step(self.step_fn, self.multilayer, state, forcing, self.cfg, STEP_S, self.lat, land, lai, doy, None)
        (w0, t0), (w1, t1) = self.sensor(state), self.sensor(new)
        net = jnp.where(own.held, v["Rnet"], own.Rn_ext)  # LE and H of a held step belong to the surface it kept, not to the solution it refused
        g = net - v["lhflx"] - v["shflx"]
        return new, {
            "LE_F_MDS": v["lhflx"], "H_F_MDS": v["shflx"], "NETRAD": net, "G_F_MDS": g, "GPP_NT_VUT_REF": jnp.where(own.held | own.fallback, 0.0, v["GPP"]) * UMOL_S,
            "SWC_F_MDS_1": 50 * (w0 + w1), "TS_F_MDS_1": (t0 + t1) / 2 - constants.T_freeze,
            "rejected": rejected | own.held, "unsolved": own.fallback, "G_corrected_by": g - own.G_soil, "water_in": (forcing.precip_total - v["ET"] / 86400 - v["runoff"]) * STEP_S}


def forcing_of(sites, years, store=FORCING, co2=CO2):
    """((forcing, model day), start times) of whole years as scan input."""
    n = len(pd.date_range(f"{years[0]}-01-01", f"{years[1] + 1}-01-01", freq="30min", inclusive="left"))
    f, time = tower_forcing(store, sites, f"{years[0]}-01-01", n, read_co2(co2))
    return (f, jnp.asarray(model_day(time))), time


def spin_up(m: Towers, xs, max_cycles=MAX_CYCLES) -> tuple:
    """(state, table per tower: cycles, settled, last changes, rejected steps); a settled tower keeps its state, so the result
    does not depend on the towers it is run with."""
    s, n = m.start(xs[0].T_lowest.mean(0)), xs[0].T_lowest.shape[1]
    r = pd.DataFrame({"cycles": 0, "settled": False, "last_change_theta": np.nan, "last_change_T": np.nan, "last_change_above": np.nan, "spinup_rejected_steps": 0}, index=range(n))
    for k in range(1, max_cycles + 1):
        new, rejected = m.spin(s, xs)
        go = ~r.settled.values
        dw, dt = (np.abs(np.asarray(getattr(new, v) - getattr(s, v))).max(1) for v in ("theta_soil", "T_soil"))
        da = np.abs(np.asarray(m.above(new) - m.above(s)))
        now = pd.DataFrame({"cycles": k, "settled": (dw < TOL_THETA) & (dt < TOL_T) & (da < TOL_ABOVE), "last_change_theta": dw, "last_change_T": dt, "last_change_above": da,
                            "spinup_rejected_steps": r.spinup_rejected_steps + np.asarray(rejected)})
        r[go] = now[go]
        s = jax.tree.map(lambda a, b: jnp.where(go.reshape((-1,) + (1,) * (a.ndim - 1)), a, b), new, s)
        print(f"cycle {k}: {r.settled.sum()} of {n} settled, largest change {dw[go].max():.4f} m3/m3, {dt[go].max():.3f} K, {da[go].max():.2f} kg/m2 above the soil", flush=True)
        if r.settled.all():
            break
    return s, r


def init(out) -> None:
    listed = st.load_split(st.SPLITS, st.SITES)[1]
    time = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[1] + 1}-01-01", freq="30min", inclusive="left")
    st.create_store(out, listed.site.values.astype(str), time, SUBMITTED, title="LandBench tower submission: legoESM land model, untuned", **settings())
    (pathlib.Path(out) / "parts").mkdir()


def run(out, part: str, sites=None) -> pd.DataFrame:
    """One part of the towers: spin-up, then YEARS into the store; returns and writes one row per tower."""
    i, n = (int(x) for x in part.split("/"))
    g, t = zarr.open_group(out), xr.open_zarr(st.TOWERS)
    names = [str(x) for x in g["site"][:]]
    todo, done = sites or names[i::n], pathlib.Path(out) / "parts" / f"{i}_of_{n}.csv"
    if other := [f.name for f in done.parent.glob("*.csv") if not f.stem.endswith(f"_of_{n}")]:
        raise ValueError(f"{out} was written in another number of parts ({other[0]}): start a new store")
    if differ := [k for k, v in settings().items() if g.attrs.get(k) != v]:
        raise ValueError(f"{out} was started by another version of the code or its settings ({differ}): start a new store")
    done.unlink(missing_ok=True)  # an interrupted rerun must not pass for the earlier one
    c, t = pd.read_csv(st.SITES).set_index("site").loc[todo], t[["igbp", "koppen"]].sel(site=todo).load()
    m = Towers(todo, c.lat.values, c.lon.values, t.igbp.values.astype(str), t.koppen.values.astype(str))
    xs, _ = forcing_of(todo, SPINUP)
    s, spun = spin_up(m, xs)
    del xs
    time0, rejected, unsolved, residual, correction, largest = pd.Timestamp(f"{YEARS[0]}-01-01"), 0, 0, 0.0, 0.0, 0.0
    for y in range(YEARS[0], YEARS[1] + 1):
        xs, time = forcing_of(todo, (y, y))
        w = m.water(s)
        s, o = m.run(s, xs)
        o = {k: np.asarray(v) for k, v in o.items()}
        first = int((time[0] - time0) / pd.Timedelta("30min"))
        for v in SUBMITTED:
            for j, name in enumerate(todo):
                g[v][names.index(name), first:first + len(time)] = o[v][:, j].astype("f4")
        rejected, unsolved = rejected + o["rejected"].sum(0), unsolved + o["unsolved"].sum(0)
        residual = np.maximum(residual, np.abs(np.asarray(m.water(s) - w) - np.nansum(o["water_in"], 0)))
        c = np.nan_to_num(o["G_corrected_by"])
        correction, largest = np.maximum(correction, np.abs(c.mean(0))), np.maximum(largest, np.abs(c).max(0))
        print(f"{y}: steps rejected so far {int(rejected.sum())}, unsolved {int(unsolved.sum())}, water residual {residual.max():.2e} kg/m2", flush=True)
    r = pd.DataFrame({"site": todo, "plant_type": [CLM5_PFT_NAMES[p] for p, _ in m.plants], "plant_type_from": [x for _, x in m.plants], **spun, "rejected_steps": rejected,
                      "unsolved_steps": unsolved, "water_residual_kg_m2_yr": residual, "G_correction_year_W_m2": correction, "G_correction_step_W_m2": largest})
    r.to_csv(done, index=False)
    return r


def check(out) -> pd.DataFrame:
    """Collect the parts; raises unless every tower ran once, without a missing value and with at most MAX_REJECTED held steps."""
    files = sorted((pathlib.Path(out) / "parts").glob("*.csv"))
    r = pd.concat([pd.read_csv(f) for f in files]).set_index("site")
    g = zarr.open_group(out)
    names = [str(x) for x in g["site"][:]]
    if sorted(r.index) != sorted(names):
        raise ValueError(f"{len(r)} rows for {len(names)} towers in {len(files)} parts")
    r = r.loc[names]
    r["missing"] = [sum(int((~np.isfinite(g[v][i])).sum()) for v in SUBMITTED) for i in range(len(names))]
    r.to_csv(pathlib.Path(out) / "towers.csv")
    g.attrs["unsettled"] = r.index[~r.settled].tolist()
    zarr.consolidate_metadata(out)
    if (bad := r[(r.rejected_steps > MAX_REJECTED * g["time"].shape[0]) | (r.missing > 0)]).size:
        raise ValueError(f"not a submission: too many rejected steps or missing values at {len(bad)} towers\n{bad.to_string()}")
    return r


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["init", "run", "check"])
    p.add_argument("out")
    p.add_argument("--part", default="0/1", help="I/N: every N-th tower, starting with the I-th (from 0)")
    a = p.parse_args(argv)
    if a.cmd == "init":
        init(a.out)
    else:
        print((run(a.out, a.part) if a.cmd == "run" else check(a.out)).to_string())


if __name__ == "__main__":
    main()
