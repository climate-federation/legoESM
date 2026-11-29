"""JAX offline run against CESM2's own MARBL on the same circulation (surface fields and fluxes).

    cd /work/bb1596/b384036/b384036/CESM_1dcolumn && /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/compare_cesm2.py v4 2014
"""
import os, sys
import numpy as np
sys.path.insert(0, "/work/bb1596/b384036/b384036/jax_marbl")
from jax_offline import build
build.setup_paths(verbose=False)
import marbl_global as mg
from jax_offline import cesm2_fields as cf
cf.UNITS.update(chlos=(1e6, ""), phycos=(1e3, ""), zoocos=(1e3, ""), dfeos=(1e6, ""), no3os=(1e3, ""),
                phydiatos=(1e3, ""), phypicoos=(1e3, ""), fgco2=(86400.0 / 12.011e-3 * 1e3, ""))
tag, year = (sys.argv + ["v3", "2014"])[1:3]
g = mg.global_grid(res=1.0)
z = np.load(f"{build.OUT}/jaxglobal_cesm2_1deg_{tag}_{year}.npz")
wet = z["wet"].astype(bool)
area = np.cos(np.deg2rad(g.lat_c))[:, None] * np.ones((1, g.nx))
bands = [("global", -90, 90), ("<50S", -90, -50), ("40-15S", -40, -15), ("5S-5N", -5, 5), ("15-40N", 15, 40), (">45N", 45, 90)]
def mean(f, lo, hi):
    ok = wet & np.isfinite(f) & ((g.lat_c >= lo) & (g.lat_c <= hi))[:, None]
    return float((f * area)[ok].sum() / area[ok].sum())
rows = [("surface chlorophyll [mg/m3]", "chlos", lambda z: z["chl_surf"]),
        ("surface small phyto C [mmol/m3]", "phypicoos", lambda z: z["spC_surf"]),
        ("surface diatom C [mmol/m3]", "phydiatos", lambda z: z["diatC_surf"]),
        ("surface zooplankton C [mmol/m3]", "zoocos", lambda z: z["zooC_surf"]),
        ("surface iron [nM]", "dfeos", lambda z: z["Fe_surf"]),
        ("surface nitrate [mmol/m3]", "no3os", lambda z: z["NO3_surf"]),
        ("NPP [mmol C/m2/d]", "intpp", lambda z: z["NPP"]),
        ("export at 100 m [mmol C/m2/d]", "epc100", lambda z: z["POC_100"]),
        ("air-sea CO2 flux [mmol C/m2/d]", "fgco2", lambda z: z["fco2"])]
print(f"JAX run '{tag}' {year} against CESM2 1995-1999; each cell: JAX / CESM2")
print(f"{'':34s}" + "".join(f"{b[0]:>18s}" for b in bands))
import warnings
warnings.simplefilter("ignore")
for name, var, get in rows:
    try:
        c = np.nanmean(cf.climatology(var, g, 1995, 1999, build.OUT, verbose=False), axis=0)
    except Exception as exc:
        print(f"{name:34s} CESM2 {var} not read: {type(exc).__name__}: {exc}"); continue
    m = np.asarray(get(z), float).mean(axis=0)
    print(f"{name:34s}" + "".join(f"{mean(m, lo, hi):>9.3g} /{mean(c, lo, hi):>7.3g}" for _, lo, hi in bands), flush=True)
