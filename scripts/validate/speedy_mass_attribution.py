"""Attribute the SPEEDY dycore's mass drift (docs/speedy_dycore.md).

Runs Held-Suarez T30L8 twice from the same state:

  default    legoESM (n = 0 ln p_s tendency kept: mass-conserving form);
  faithful   ``speedy_mean_lnps_invariant=True`` (SPEEDY zeroes it, so
             int ln p_s -- not the mass -- is invariant),

and reports per day the rel. mass drift, the change of the area-mean ln p_s
and the Jensen prediction of the mass change at fixed mean.  Writes
<out>/speedy_mass_attribution.json (git SHA + flags).
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np  # noqa: E402

from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (  # noqa: E402
    isothermal_rest_state_spectral)
from legoesm.atmosphere.forcing.idealized.held_suarez import (  # noqa: E402
    held_suarez_forcing_spectral)
from legoesm.grids.gaussian import sh_synthesis  # noqa: E402


def run(days: int, faithful: bool):
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    model = sp.SpeedyPrimitiveEquationModel(
        grid, sigma, sp.SpeedyDycoreConfig(speedy_mean_lnps_invariant=faithful))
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


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    res = dict(default=run(a.days, False), faithful=run(a.days, True),
               argv=dict(days=a.days, out=str(a.out)))
    try:
        res["git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 text=True).strip()
    except Exception:  # noqa: BLE001
        res["git_sha"] = "unknown"
    (a.out / "speedy_mass_attribution.json").write_text(json.dumps(res, indent=1))
    for k in ("default", "faithful"):
        r = res[k][-1]
        print(k, json.dumps(r))


if __name__ == "__main__":
    main()
