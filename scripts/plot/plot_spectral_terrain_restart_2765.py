"""#2765: spectral column driver over Gaussian terrain, the driver's terrain
product vs the terrain the state carries, before and after the fix.

The restart check compares the state's grid terrain (synthesis of its
truncated ``phis_hat``) with the driver's terrain product, to 1e-6 relative.
Before the fix the Gaussian-mountain product was the UNTRUNCATED bell; after,
it is the truncated field (as file products already were).  The "before"
curve is the untruncated bell evaluated on the same grid (what origin/main
stores as the product), against the same state terrain.

Usage: python scripts/plot/plot_spectral_terrain_restart_2765.py OUT.png
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

# Okabe-Ito
_ORANGE, _BLUE, _GREY = "#E69F00", "#0072B2", "#999999"


def terrain_gaps(out_dir, n_max=10, nlev=5):
    """Per-latitude max |product - state terrain| [m2/s2] before / after,
    the tolerance the restart check applies, and the latitudes [deg]."""
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.grids.gaussian import sh_synthesis
    from legoesm.grids.topography import gaussian_mountain, phis_from_topography

    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="gaussian", resolution=n_max, nlev=nlev),
        dycore=DycoreConfig(model_type="hydrostatic", discretization="spectral",
                            dt=1800.0, time_integrator="ssp_rk54",
                            column_lane=True),
        days=1800.0 / 86400.0, topography="gaussian", radiation="none", convection="none",
        microphysics="none", turbulence="none", gravity_wave_drag="none",
        precision="fp64",
        output=OutputConfig(diag_days=0, checkpoint_days=0,
                            output_dir=str(out_dir)))
    drv = ModelDriver(cfg, output_dir=Path(out_dir))
    drv.setup()
    sg = drv.model.grid                       # native Gaussian grid
    shp = (sg.n_lat, sg.n_lon)
    # the state terrain the restart check reads (grid phis = synthesis of
    # the truncated phis_hat), cross-checked against that synthesis
    state = np.asarray(drv.state.phis.data, np.float64).reshape(shp)
    synth = np.asarray(sh_synthesis(sg, drv.state.native.phis_hat.data),
                       np.float64).reshape(shp)
    assert np.max(np.abs(state - synth)) <= 1e-9 * np.max(np.abs(synth))
    after = np.asarray(drv._phis_data, np.float64).reshape(shp)
    before = np.asarray(phis_from_topography(gaussian_mountain(drv.grid)),
                        np.float64).reshape(shp)
    tol = 1.0e-6 * max(1.0, float(np.max(np.abs(after))))
    lat = np.degrees(np.asarray(sg.lat, np.float64))
    return (lat, np.max(np.abs(before - state), axis=1),
            np.max(np.abs(after - state), axis=1), tol)


def main(out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with tempfile.TemporaryDirectory() as td:
        lat, b, a, tol = terrain_gaps(td)
    floor = 1e-16
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.semilogy(lat, np.maximum(b, floor), "o-", color=_ORANGE,
                label=f"before (main): max {b.max():.0f} m$^2$/s$^2$")
    ax.semilogy(lat, np.maximum(a, floor), "s-", color=_BLUE,
                label=f"after (fix): max {a.max():.1e} m$^2$/s$^2$")
    ax.axhline(tol, color=_GREY, ls="--",
               label=f"restart tolerance {tol:.1e} m$^2$/s$^2$")
    ax.set_xlabel("latitude [deg]")
    ax.set_ylabel("max over longitude |product - state terrain| [m$^2$/s$^2$]")
    ax.set_title("#2765 spectral column T10, Gaussian mountain, t=0\n"
                 f"driver terrain product vs state terrain ({lat.size} lat rows)",
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    print(f"before max {b.max():.6e}  after max {a.max():.6e}  tol {tol:.6e}")
    return b, a, tol


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "terrain_restart_2765.png")
