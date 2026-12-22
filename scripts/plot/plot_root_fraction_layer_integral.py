"""Root fractions per soil layer: midpoint-sampled (pre-#2808) vs layer-integrated.

Left: production 10-layer 3 m LMIP/AMIP soil grid, root_depth = 1 m.
Right: share of roots in the top 5 cm as that range is split into m layers.
Usage: python scripts/plot/plot_root_fraction_layer_integral.py OUT_DIR
"""
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from legoesm.land.config import biophysics_lmip_two_leaf_setup
from legoesm.land.soil_grid import (
    exponential_root_fraction, make_soil_grid, make_soil_grid_custom)

_OKABE_BLUE, _OKABE_ORANGE = "#0072B2", "#E69F00"
_ROOT_DEPTH_M = 1.0


def midpoint_root_fraction(grid, root_depth):
    """The pre-#2808 weights: density at layer midpoints, no thickness."""
    raw = np.exp(-np.asarray(grid.z_node) / root_depth)
    return raw / raw.sum()


def main(out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g = make_soil_grid(biophysics_lmip_two_leaf_setup()["soil_grid"])
    old = midpoint_root_fraction(g, _ROOT_DEPTH_M)
    new = np.asarray(exponential_root_fraction(g.z_interface, _ROOT_DEPTH_M))
    ms = (1, 2, 4, 8, 16)
    deep = (0.10, 0.20, 0.40, 0.80, 1.45)
    ref_old, ref_new = [], []
    for m in ms:
        gm = make_soil_grid_custom(tuple([0.05 / m] * m) + deep)
        ref_old.append(midpoint_root_fraction(gm, _ROOT_DEPTH_M)[:m].sum())
        ref_new.append(float(np.asarray(
            exponential_root_fraction(gm.z_interface, _ROOT_DEPTH_M))[:m].sum()))

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.5))
    k = np.arange(g.n_layers)
    a.bar(k - 0.2, 100 * old, 0.4, color=_OKABE_ORANGE, label="before: midpoint, no dz")
    a.bar(k + 0.2, 100 * new, 0.4, color=_OKABE_BLUE, label="after: layer integral")
    a.set_xticks(k, [f"{100 * float(z):.1f}" for z in g.z_interface[1:]], rotation=45)
    a.set_xlabel("layer bottom depth [cm]")
    a.set_ylabel("root fraction [%]")
    a.set_title("10-layer 3 m production grid, root_depth 1 m")
    a.legend()
    b.plot(ms, 100 * np.array(ref_old), "o-", color=_OKABE_ORANGE, label="before")
    b.plot(ms, 100 * np.array(ref_new), "s-", color=_OKABE_BLUE, label="after")
    b.set_xscale("log", base=2)
    b.set_xlabel("number of layers in top 5 cm")
    b.set_ylabel("root share in top 5 cm [%]")
    b.set_title("grid refinement, root_depth 1 m (exact 5.13 %)")
    b.legend()
    fig.suptitle("Exponential root fractions, synthetic soil grids (#2808), "
                 "analytic, no model run")
    fig.tight_layout()
    path = out / "root_fraction_layer_integral.png"
    fig.savefig(path, dpi=120)
    print(f"layer0 before={100 * old[0]:.2f}% after={100 * new[0]:.3f}%; "
          f"top5cm m=16 before={100 * ref_old[-1]:.2f}% after={100 * ref_new[-1]:.5f}%")
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
