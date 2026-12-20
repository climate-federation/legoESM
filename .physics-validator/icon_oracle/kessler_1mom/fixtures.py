"""Graupel fixtures projected onto qv, qc, qr and Kessler's options."""
from pathlib import Path
import runpy

from oracle import ARRAYS

RECIPE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "graupel_1mom" / "fixtures.py"))


def synthetic():
    arrays = RECIPE["synthetic"]()
    return {k: arrays[k] for k in ARRAYS}


def variants():
    base, variants = RECIPE["variants"]()
    excluded_opts = {"qi0", "ithermo_water", "use3dcdnc"}
    excluded_cases = {"ithermo_water_0", "use3dcdnc", "var_rain_n0", "verbose"}
    init_keys = {"itype_satpres", "tune_mu_rain", "tune_rain_n0_factor"}
    return ({k: v for k, v in base.items() if k not in excluded_opts},
            [("qc0" if name == "qc0_qi0" else name, {k: v for k, v in init.items() if k in init_keys},
              {k: v for k, v in opts.items() if k not in excluded_opts})
             for name, init, opts in variants if name not in excluded_cases]
            + [("rain_n0_factor", {"tune_rain_n0_factor": 0.1}, {})])


def switch_edges(v0):
    """One-level columns resolving the onset, predictor cap and cloud donor floor."""
    import numpy as np

    presence = 1.0e-15 + 1.0e-9 * np.linspace(0.0, 1.0, 5)
    # With 30 s and no initial rain, the uncapped SB2001 transfer passes
    # through the cloud donor floor near 5% of the relative comparison band.
    cloud = 1.0e-6 * (1.0 + 0.02 * np.linspace(0.040, 0.055, 81))
    # At dz = 0.5 dt v0 (rho qr)**(1/8), the explicit and available fluxes tie.
    depth = 0.5 * 30.0 * v0 * (1.0e-3 ** (1.0 / 8.0))
    limiter = depth * (1.0 + np.linspace(-0.02, 0.02, 9))
    ncol = presence.size + cloud.size + limiter.size
    arrays = RECIPE["synthetic"](ncol=ncol, ke=1)
    arrays.update(t=np.full((ncol, 1), 288.0), p=np.full((ncol, 1), 8.0e4),
                  rho=np.ones((ncol, 1)), qv=np.full((ncol, 1), 1.0e-3),
                  qc=np.concatenate((presence, cloud, np.zeros_like(limiter)))[:, None],
                  qr=np.concatenate((np.full_like(presence, 1.0e-3),
                                     np.zeros_like(cloud), np.full_like(limiter, 1.0e-3)))[:, None],
                  dz=np.concatenate((np.full(presence.size + cloud.size, 100.0), limiter))[:, None])
    return {key: arrays[key] for key in ARRAYS}
