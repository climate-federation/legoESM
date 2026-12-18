"""1-day smoke of a DeepMIP Eocene deck under one terrain-binning arm, on ONE
GPU.  Arms: 'deck' (as the deck says), 'mean_s4' / 'mean_s0' (geography_regrid
binned, 4 / 0 smoothing passes), 'max_s0' (binned_max, no smoothing).  The
2026-12-16 smokes at 7ad2975d2d ran before binned_max existed and patched the
cell max in-process; 'deck' there was the cell mean with 4 passes.  After the run it
prints min surface pressure and terrain max from the day-1 checkpoint.

Usage: python scripts/tmp/smoke_eocene_terrain_arm.py ARM DECK OUT
"""
import importlib.util
import pathlib
import sys

import jax
import numpy as np

from legoesm import constants


def main(arm, deck, out):
    devs = jax.devices()
    print("devices", devs, flush=True)
    if len(devs) != 1 or devs[0].platform != "gpu":
        raise SystemExit(f"need exactly one visible GPU, got {devs}")
    argv = ["--config", deck, "--days", "1", "--output", out]
    arms = {"deck": [], "mean_s4": ["binned", "4"], "mean_s0": ["binned", "0"],
            "max_s0": ["binned_max", "0"]}
    if arm not in arms:
        raise SystemExit(f"unknown arm {arm!r}")
    if arms[arm]:
        argv += ["--geography-regrid", arms[arm][0], "--topo-smoothing", arms[arm][1]]
    spec = importlib.util.spec_from_file_location("rc", "scripts/run/run_coupled.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    rc.main(argv)
    ck = np.load(pathlib.Path(out) / "checkpoint_day_0001.npz")
    p_s, z = np.asarray(ck["p_s"]), np.asarray(ck["phis"]) / constants.g
    print(f"ARM {arm}: finite p_s {bool(np.all(np.isfinite(p_s)))}  min p_s {p_s.min() / 100:.1f} hPa"
          f"  terrain max {z.max():.1f} m", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
