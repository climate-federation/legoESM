"""Decompose the SPEEDY dycore's per-step mass change on the dycore-gate deck
(T30L8, SPEEDY rest atmosphere + 0.1 K noise, docs/speedy_dycore.md).

For each leapfrog step n-1 -> n+1 (pre-filter increment delta = 2 dt * psdt):
  lin      int p_s(n-1) delta dA / M0          first-order (tendency) part
  nonlin   [M(n+1 pre) - M(n-1)] / M0 - lin    exp nonlinearity of the step
  raw_n    mass change of level n by the RAW filter / M0 (the next n-1)
  raw_np1  mass change of level n+1 by the RAW filter / M0
  si       -2 dt int p_s(n) (Dbar_applied - Dbar(n)) dA / M0, where
           Dbar_applied = -(psdt + vbar.grad ln p_s(n)) is the vertical-mean
           divergence the ln p_s update actually used (SI trapezoid of n-1
           and n+1); measures the time-level mixing of the continuity terms
  spatial  2 dt int p_s(n) psdt_n dA / M0 with psdt_n the all-at-level-n
           explicit tendency (alph = 0 form): the spatial (truncation) residual
and the run's max |M/M0 - 1| for dt, dt/2, dt/4 over the same model time.
The decomposition is of the INTEGRATED n = 0 ln p_s mode
(``mass_diagnostic_lnps_mean=False``, the pre-2026-12-14 default) whose drift
it explains; ``default_drift`` records the current default (n = 0 diagnosed
from the conserved mass: round-off).
Writes <out>/speedy_mass_budget_terms.json (git SHA + flags).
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
from legoesm.timestepping.time_filters import raw_filter_sequential  # noqa: E402
from legoesm.grids.gaussian import (  # noqa: E402
    sh_synthesis, spectral_gradient_3d, uv_from_vordiv_3d)


def _deck():
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    s = sp.speedy_rest_state(grid, sigma)
    nz = isothermal_rest_state_spectral(grid, sigma, T_init=0.0,
                                        perturbation_amplitude=0.1)
    return grid, sigma, s._replace(T_hat=s.T_hat.replace(data=s.T_hat.data + nz.T_hat.data))


def decompose(n_steps: int, dt: float):
    grid, sigma, s0 = _deck()
    cfg = _INTEGRATED
    ops = sp.speedy_operators(grid, sigma, cfg)
    area = np.asarray(grid.grid_area)
    syn = lambda x: np.asarray(sh_synthesis(grid, x))  # noqa: E731
    ps = lambda st: np.exp(syn(st.lnps_hat.data))      # noqa: E731
    M = lambda st: float((ps(st) * area).sum())          # noqa: E731
    M0 = M(s0)

    def vbar_grad(st):
        uc, vc = uv_from_vordiv_3d(grid, st.vor_hat.data, st.div_hat.data)
        c = grid.cos_lat[:, None, None]
        px, py = spectral_gradient_3d(grid, st.lnps_hat.data[:, None])
        return np.asarray(jnp.sum(uc / c * ops.dhs, -1) * px[..., 0]
                          + jnp.sum(vc / c * ops.dhs, -1) * py[..., 0])

    def dbar(st):
        return syn(st.div_hat.data @ ops.dhs)

    carry = sp.speedy_startup(s0, grid, sigma, ops, cfg, dt)
    rows = [dict(step=1, total=M(carry.curr) / M0 - 1)]
    c0 = cfg._replace(alph=0.0)
    for k in range(2, n_steps + 1):
        prev, curr = carry.prev, carry.curr
        t = sp.speedy_step_tendency(curr, prev, grid, ops, cfg, 2 * dt)
        new_pre = sp._advance(prev, t, 2 * dt)
        delta = 2 * dt * syn(t.lnps)
        p_prev, p_n = ps(prev), ps(curr)
        lin = float((p_prev * delta * area).sum()) / M0
        nonlin = (M(new_pre) - M(prev)) / M0 - lin
        d_applied = -(syn(t.lnps) + vbar_grad(curr))
        si = -2 * dt * float((p_n * (d_applied - dbar(curr)) * area).sum()) / M0
        tn = sp.speedy_explicit_tendencies(curr, curr, grid, ops, c0)
        spatial = 2 * dt * float((p_n * syn(tn.lnps) * area).sum()) / M0
        f_n, f_np1 = raw_filter_sequential(sp._prognostic(prev), sp._prognostic(curr),
                                           sp._prognostic(new_pre), cfg.rob, cfg.wil)
        curr_f = sp._with_prognostic(curr, f_n)
        new_f = sp._with_prognostic(new_pre, f_np1)
        raw_n = (M(curr_f) - M(curr)) / M0
        raw_np1 = (M(new_f) - M(new_pre)) / M0
        model = sp.speedy_leapfrog_step(carry, grid, sigma, ops, cfg, dt).curr
        carry = sp.SpeedyCarry(curr_f, new_f)
        # total = base + lin + nonlin + raw_np1 holds by construction (nonlin
        # and raw_np1 are differences); model_total checks that this probe's
        # replay of the step is the model's own leapfrog step
        rows.append(dict(step=k, total=M(new_f) / M0 - 1,
                         model_total=M(model) / M0 - 1, base=M(prev) / M0 - 1,
                         lin=lin, nonlin=nonlin, raw_n=raw_n, raw_np1=raw_np1,
                         si=si, spatial=spatial))
    return rows


#: the n = 0 ln p_s tendency integrated (the mode this probe decomposes)
_INTEGRATED = sp.SpeedyDycoreConfig(mass_diagnostic_lnps_mean=False)


def drift(n_steps: int, dt: float, cfg=_INTEGRATED) -> float:
    grid, sigma, s = _deck()
    m = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    M0 = float(sp.speedy_global_mass(s, grid))
    out = 0.0
    for _ in range(n_steps):
        s = m.step(s, dt)
        out = max(out, abs(float(sp.speedy_global_mass(s, grid)) / M0 - 1))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--dt", type=float, default=sp.SPEEDY_T30_DT)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    res = dict(terms=decompose(a.steps, a.dt),
               dt_scaling={str(a.dt / f): drift(a.steps * f, a.dt / f) for f in (1, 2, 4)},
               default_drift=drift(a.steps, a.dt, sp.SpeedyDycoreConfig()),
               argv=dict(steps=a.steps, dt=a.dt, out=str(a.out)))
    try:
        res["git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 text=True).strip()
    except Exception:  # noqa: BLE001
        res["git_sha"] = "unknown"
    (a.out / "speedy_mass_budget_terms.json").write_text(json.dumps(res, indent=1))
    for r in res["terms"][:6]:
        print({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in r.items()})
    print("dt scaling (max |dM/M| over the same model time):", res["dt_scaling"])
    print("default (n = 0 from the mass) max |dM/M|:", res["default_drift"])


if __name__ == "__main__":
    main()
