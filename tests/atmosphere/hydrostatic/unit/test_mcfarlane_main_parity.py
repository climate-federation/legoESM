"""``mcfarlane_gwd`` is bit-identical to main da9d4a82b2 after its drag profile
moved into the shared ``cam6_c0_drag_prof`` (also called by ``cam6_ridge``).

Fixture ``tests/atmosphere/oracle_fixtures/mcfarlane_main_da9d4a82b2.npz``:
main's ``mcfarlane_gwd`` outputs on the 14 ``gw_oro_cam6.npz`` columns, fp64,
for the production config (smooth widths), the hard-switch config, and wide
widths (so every RULE 5 width reaches the tendency).  Regenerate from an
unmodified main checkout only:

    cd <main>; PYTHONPATH=<main>/src:$(ls -d <main>/packages/*/ | tr '\n' ':') \
        JAX_ENABLE_X64=1 python <this file> --write <out.npz> <main>

The writer refuses unless McFarlane is imported from <main> and <main> is a
clean checkout of da9d4a82b2.
"""
from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.gravity_wave_drag.config import McFarlaneConfig
from legoesm.atmosphere.physics.gravity_wave_drag.mcfarlane import mcfarlane_gwd

_FX = Path(__file__).resolve().parents[2] / "oracle_fixtures"
_INPUT = _FX / "gw_oro_cam6.npz"
_MAIN = _FX / "mcfarlane_main_da9d4a82b2.npz"
_HARD = 1.0e12

_CONFIGS = {
    "production": McFarlaneConfig(),
    "hard": McFarlaneConfig()._replace(
        min_wind_sharpness=_HARD, softmin_sharpness=_HARD, crit_level_sharpness=_HARD,
        crit_level_floor=0.0, umcfac_abs_width=0.0, umcfac_sign_width=0.0,
        taumin_ramp_width=0.0),
    "wide": McFarlaneConfig()._replace(
        umcfac_abs_width=5.0, umcfac_sign_width=2.0, taumin_ramp_width=1.0e-3),
}


def _outputs(f):
    j = {k: jnp.asarray(f[k]) for k in ("u", "v", "T", "p_full", "p_half", "z_full",
                                        "z_half", "rho", "lat", "sgh", "lf", "q",
                                        "p_ref_half")}
    res = {}
    for name, cfg in _CONFIGS.items():
        out, tau = mcfarlane_gwd(
            j["u"], j["v"], j["T"], j["p_full"], j["p_half"], j["z_full"], j["z_half"],
            j["rho"], j["lat"], float(f["dt"]), cfg, h_topo_col=j["sgh"],
            p_ref_half=j["p_ref_half"], land_frac_col=j["lf"], tracers={"q_v": j["q"]},
            return_stress=True)
        for k in ("du_dt", "dv_dt", "dT_dt", "eps_gwd"):
            res[f"{name}/{k}"] = np.asarray(getattr(out, k))
        res[f"{name}/dq_v_dt"] = np.asarray(out.dq_dt["q_v"])
        res[f"{name}/tau"] = np.asarray(tau)
    return res


@pytest.mark.parametrize("name", sorted(_CONFIGS))
def test_mcfarlane_bit_identical_to_main(name):
    if not jax.config.jax_enable_x64:
        pytest.skip("reference written in fp64 (JAX_ENABLE_X64=1)")
    ref = dict(np.load(_MAIN))
    got = _outputs(dict(np.load(_INPUT)))
    keys = [k for k in ref if k.startswith(name + "/")]
    assert len(keys) == 6
    assert np.abs(ref[f"{name}/du_dt"]).max() > 1e-4      # drag exercised
    for k in keys:
        assert np.array_equal(got[k], ref[k]), (k, float(np.abs(got[k] - ref[k]).max()))


if __name__ == "__main__" and sys.argv[1:2] == ["--write"]:
    import subprocess
    import legoesm.atmosphere.physics.gravity_wave_drag.mcfarlane as _m
    root = Path(sys.argv[3]).resolve()
    assert jax.config.jax_enable_x64, "write in fp64"
    assert Path(_m.__file__).resolve().is_relative_to(root), _m.__file__
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True,
                                    text=True, check=True).stdout.strip()
    assert git("rev-parse", "--short=10", "HEAD") == "da9d4a82b2", "not main da9d4a82b2"
    assert git("status", "--porcelain", "--untracked-files=no") == "", "main checkout dirty"
    np.savez(sys.argv[2], **_outputs(dict(np.load(_INPUT))))
