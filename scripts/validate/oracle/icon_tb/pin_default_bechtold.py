"""Pin the Bechtold and Tiedtke defaults in a specified source tree.

Usage: python pin_default_bechtold.py <repo_root> <out.npz>
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


def pin(repo, output):
    # Import the requested checkout even if the runner has another one on PYTHONPATH.
    sys.path[:0] = [str(p) for p in sorted((repo / "packages").iterdir()) if p.is_dir()]
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    os.environ.setdefault("JAX_ENABLE_X64", "1")
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")

    import jax
    import jax.numpy as jnp
    import numpy as np

    from legoesm.atmosphere.physics._ifs_thermo import lego_thermo
    from legoesm.atmosphere.physics._shared import hydrostatic_geopotential
    from legoesm.atmosphere.physics.convection.bechtold import bechtold_convection
    from legoesm.atmosphere.physics.convection.config import BechtoldConfig
    from legoesm.atmosphere.physics.convection.tiedtke import tiedtke_convection

    path = repo / "tests" / "atmosphere" / "oracle_fixtures" / "bechtold_ifs.npz"
    with np.load(path) as fixture:
        fields = {name: jnp.asarray(fixture[f"L32_{name}"])
                  for name in ("T", "q", "p_full", "p_half", "u", "v", "land", "ahfs", "qhfl",
                               "dT_adv", "dq_adv", "dT_other", "omega")}

    def run(fields, config):
        return bechtold_convection(
            fields["T"], fields["q"], fields["p_full"], fields["p_half"], fields["u"], fields["v"],
            jnp.zeros_like(fields["T"]), jnp.zeros_like(fields["land"]), None, 600.0, config,
            shf_w_m2=-fields["ahfs"], lhf_w_m2=-fields["qhfl"] * lego_thermo().RLVTT,
            land_frac=fields["land"], dT_dt_dyn=fields["dT_adv"], dq_dt_dyn=fields["dq_adv"],
            dT_dt_rad=fields["dT_other"] - fields["dT_adv"], omega=fields["omega"],
        )

    geopotential, _ = hydrostatic_geopotential(fields["T"], fields["q"], fields["p_half"])
    tiedtke = jax.jit(tiedtke_convection)(
        fields["T"], fields["q"], fields["p_full"], fields["p_half"], fields["u"], fields["v"], 600.0,
        geopotential=geopotential, omega=fields["omega"], dq_v_dt_dyn=fields["dq_adv"],
        dq_v_dt_pbl=jnp.zeros_like(fields["q"]), surface_moisture_flux=-fields["qhfl"],
        land_frac=fields["land"], sigma=fields["p_full"] / fields["p_half"][:, -1:],
    )
    arrays = {}
    for arm, output_and_state in (
        ("default", run(fields, BechtoldConfig())),
        ("openifs", run(fields, BechtoldConfig(use_ifs_ascent=True, dx_m=13000.0))),
        ("tiedtke", tiedtke),
    ):
        leaves, structure = jax.tree_util.tree_flatten_with_path(output_and_state)
        arrays.update({arm + jax.tree_util.keystr(key): np.asarray(value) for key, value in leaves})
        arrays[f"{arm}_tree"] = np.asarray(str(structure))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pin(args.repo_root.resolve(), args.output.resolve())
