"""Oracle fixture for MG2 snow collects rain (``accrete_rain_snow``) inside the whole call:
runs the cesm-jax translation of CESM 2.2.2 ``micro_mg_tend`` (unmodified code) on the
input columns stored in the fixture itself (``in_*``, the test's ``_columns(t_top_C=-8)``), with
the process as is and with ``accrete_rain_snow`` returning zeros, and stores both sets of tendencies.

    python make_fixture.py --cesm-jax <checkout> --fixture <npz with in_* and relvar> --out <npz>

The test compares the port's sink-on minus sink-off tendencies with these, value for value.
"""
from __future__ import annotations

import argparse
import subprocess
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cesm-jax", required=True)
    ap.add_argument("--fixture", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.cesm_jax)
    from cesm_jax.cam.physics.pumas import micro_mg3_0 as MG   # first: sets XLA flags
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    fx = np.load(a.fixture)
    inputs = {k: fx[k] for k in fx.files if k.startswith("in_")}
    relvar = float(fx["relvar"])
    g = {k[3:]: jnp.asarray(v) for k, v in inputs.items()}
    z, one = jnp.zeros_like(g["T"]), jnp.ones_like(g["T"])
    dp = g["p_half"][:, 1:] - g["p_half"][:, :-1]

    def run():
        r = MG.micro_mg_tend(600.0, g["T"], g["q_v"], z, g["q_i"], z, g["N_i"], g["q_r"], g["q_s"],
                             g["N_r"] / g["rho"], g["N_s"], one * relvar, one, g["p_full"], dp,
                             g["cf"], g["cf"], g["cf"], one, z, z, jnp.full(g["T"].shape + (4,), 1e-6),
                             jnp.zeros(g["T"].shape + (4,)))
        return {k: np.asarray(r[k]) for k in ("tlat", "qvlat", "qrtend", "qstend", "qitend", "nrtend", "nstend",
                                               "nitend", "pracstot", "prect", "preci")}

    on = run()
    saved = MG.U.accrete_rain_snow
    MG.U.accrete_rain_snow = lambda *x, **k: (z, z)
    off = run()
    MG.U.accrete_rain_snow = saved
    sha = subprocess.run(["git", "-C", a.cesm_jax, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    np.savez(a.out, cesm_jax_sha=np.array(sha or "unknown"), relvar=relvar, **inputs,
             **{"on_" + k: v for k, v in on.items()}, **{"off_" + k: v for k, v in off.items()})
    print("wrote", a.out, "pracstot max", float(on["pracstot"].max()))


if __name__ == "__main__":
    main()
