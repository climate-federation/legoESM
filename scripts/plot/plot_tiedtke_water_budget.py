"""Before/after column budgets of WRF Tiedtke convection (issue #2850).

Reads two ``scripts/validate/tiedtke_water_budget.py`` outputs (baseline and
fix) and plots, per column, the water residual of the weak-convection case
and the frozen moist-enthalpy residual of the deep case on the same axes.
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_OKABE = {"base": "#D55E00", "fix": "#0072B2"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--fix", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    runs = {"base": np.load(a.base), "fix": np.load(a.fix)}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    panels = (("issue_Ttop240", "resid", 1.0, "water residual [kg m$^{-2}$ s$^{-1}$]",
               "water: int(dq_v+dq_c+dq_i)dp/g + P"),
              ("issue_Ttop200", "efroz", 1.0, "frozen enthalpy residual [W m$^{-2}$]",
               "energy, warm surface: int(c_p dT + L_v dq_v - L_f dq_i)dp/g - L_f snow"),
              ("issue_cold_Tsfc272", "efroz", 1.0, "frozen enthalpy residual [W m$^{-2}$]",
               "energy, 272 K surface (snow reaches ground)"))
    for k, (case, key, _, ylab, ttl) in enumerate(panels):
        for lab, d in runs.items():
            v = np.abs(d[f"{case}/{key}"])
            n = v.size
            ax[k].semilogy(np.arange(n), np.maximum(v, 1e-22), "o-", ms=4,
                           color=_OKABE[lab], label=f"{lab} (sha {str(d['git_sha'])[:8]}, "
                           f"max {v.max():.2e})")
        ax[k].set_xlabel("column index")
        ax[k].set_ylabel("|" + ylab.split(" [")[0] + "| [" + ylab.split(" [")[1])
        ax[k].set_title(f"{ttl}\n{case}, {n} synthetic columns, one 600 s step, fp64",
                        fontsize=9)
        ax[k].legend(fontsize=8)
        ax[k].grid(alpha=0.3)
    fig.suptitle("WRF Tiedtke column budgets, issue #2850: baseline vs fix "
                 "(floor 1e-22 = exact zero)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
