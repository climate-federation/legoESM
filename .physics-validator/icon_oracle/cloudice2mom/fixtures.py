"""Columns for the compiled oracle, using the same base recipe as graupel."""
from pathlib import Path
import runpy

import numpy as np

from oracle import G_ARRAYS

GRAUPEL = runpy.run_path(str(Path(__file__).resolve().parents[1] / "graupel_1mom" / "fixtures.py"))

LATITUDE_RAMP = np.array([0., 24., 25., 27.5, 30., 31., -25., -30., -27.5])


def synthetic():
    a = GRAUPEL["synthetic"]()
    ncol, nlev = a["t"].shape
    rng = np.random.default_rng(GRAUPEL["SEED"])
    a["qni"] = 10.0 ** rng.uniform(0.0, 7.0, (ncol, nlev))
    a["qni"][::5, :] = 0.0
    a["ninact"] = 10.0 ** rng.uniform(0.0, 7.0, (ncol, nlev))
    a["ninact"][::7, :] = 0.0
    a["w"] = rng.uniform(-2.0, 5.0, (ncol, nlev))
    a["w"][::9, :] = 0.0
    lat = np.resize(LATITUDE_RAMP, ncol)
    a["tropicsmask"] = np.clip((30.0 - np.abs(lat)) / 5.0, 0.0, 1.0)
    a["t"][0, :] = [190., 235., 260., 265., 268., 270., 263.15, 258.15, 205., 210., 218., 230.]
    return {k: a[k] for k in G_ARRAYS}


def variants():
    opts, variants = GRAUPEL["variants"]()
    opts.pop("use3dcdnc")
    return opts, [v for v in variants if v[0] not in ("use3dcdnc", "var_rain_n0", "verbose")]
