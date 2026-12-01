"""Attribute the SPEEDY dycore's mass drift (docs/speedy_dycore.md).

SPEEDY zeroes the global-mean (n = 0) ln p_s tendency, which makes
int ln p_s dA -- not the mass int p_s dA -- the scheme's invariant.  This
probe runs Held-Suarez T30L8 twice from the same state:

  A  faithful SPEEDY (n = 0 tendency zeroed);
  B  the same with the n = 0 coefficient of -vbar.grad(ln p_s) restored
     (a PROBE-ONLY arm, never a model option),

and reports per day: rel. drift of mass, rel. drift of int ln p_s, and for A
the Jensen prediction of the mass change from the ln p_s spread at fixed
mean.  Writes <out>/speedy_mass_attribution.json (git SHA + flags).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (  # noqa: E402
    isothermal_rest_state_spectral)
from legoesm.atmosphere.forcing.idealized.held_suarez import (  # noqa: E402
    held_suarez_forcing_spectral)
from legoesm.grids.gaussian import (  # noqa: E402
    sh_analysis, sh_synthesis, spectral_gradient_3d, uv_from_vordiv_3d)


def _restore_mean(orig):
    def tend(state_nl, state_lin, grid, ops, cfg):
        t = orig(state_nl, state_lin, grid, ops, cfg)
        uc, vc = uv_from_vordiv_3d(grid, state_nl.vor_hat.data, state_nl.div_hat.data)
        c = grid.cos_lat[:, None, None]
        px, py = spectral_gradient_3d(grid, state_nl.lnps_hat.data[:, None])
        adv = -(jnp.sum(uc / c * ops.dhs, -1) * px[..., 0]
                + jnp.sum(vc / c * ops.dhs, -1) * py[..., 0])
        return t._replace(lnps=t.lnps.at[0].set(sh_analysis(grid, adv)[0]))
    return tend


def run(days: int, restore: bool):
    orig = sp.speedy_explicit_tendencies
    if restore:
        sp.speedy_explicit_tendencies = _restore_mean(orig)
    try:
        grid = sp.create_speedy_grid(30)
        sigma = sp.speedy_sigma_coordinate(8)
        model = sp.SpeedyPrimitiveEquationModel(grid, sigma)
        s = sp.speedy_rest_state(grid, sigma)
        noise = isothermal_rest_state_spectral(grid, sigma, T_init=0.0)
        s = s._replace(T_hat=s.T_hat.replace(data=s.T_hat.data + noise.T_hat.data))
        area = np.asarray(grid.grid_area)
        A = area.sum()

        def diag(st):
            lnps = np.asarray(sh_synthesis(grid, st.lnps_hat.data))
            mean = (lnps * area).sum() / A
            return (np.exp(lnps) * area).sum(), mean, (np.exp(lnps - mean) * area).sum() / A

        m0, l0, j0 = diag(s)
        rows = []
        for i in range(1, days * 36 + 1):
            s = model.step(s, sp.SPEEDY_T30_DT, physics_fn=held_suarez_forcing_spectral)
            if i % 36 == 0:
                m, lm, j = diag(s)
                # Jensen: M = exp(mean) * int exp(l - mean); at fixed mean the
                # relative mass change is j/j0 - 1
                rows.append(dict(day=i // 36, mass_rel=m / m0 - 1,
                                 mean_lnps_abs=lm - l0, jensen_pred=j / j0 - 1))
        return rows
    finally:
        sp.speedy_explicit_tendencies = orig


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    res = dict(faithful=run(a.days, False), n0_restored=run(a.days, True),
               argv=dict(days=a.days, out=str(a.out)))
    try:
        res["git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 text=True).strip()
    except Exception:  # noqa: BLE001
        res["git_sha"] = "unknown"
    (a.out / "speedy_mass_attribution.json").write_text(json.dumps(res, indent=1))
    for k in ("faithful", "n0_restored"):
        r = res[k][-1]
        print(k, json.dumps(r))


if __name__ == "__main__":
    main()
