"""Plot the SIM1 pressure-floor census (issue #2769) from census JSONs.

Panel 1: per-step minimum p_eff/pm = max(p_fac, (p1+pm)/pm) vs the
floor p_fac (checked against the p_fac the solver was called with).  Panel 2:
1 - that minimum (log), which separates runs near 1.  Panel 3: floored
cells per step.  Positive-control runs (forced p_fac) are drawn
dashed and labelled as such.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import SymmetricalLogLocator  # noqa: E402

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
             "#D55E00", "#F0E442", "#000000"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--p-fac", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-jsonl", help="forced-floor full-step budget rows")
    a = ap.parse_args(argv)
    n_axes = 5 if a.budget_jsonl else 4
    fig, axes = plt.subplots(n_axes, 1, figsize=(8, 3 * n_axes))
    ax1, ax3, ax2 = axes[:3]
    titles = []
    for i, path in enumerate(a.jsons):
        d = json.load(open(path))
        g, rows = d["args"], d["rows"]
        ctrl = g["p_fac"] is not None
        seen = {v for r in rows for v in r["p_fac_seen"]}
        if not ctrl and seen != {a.p_fac}:
            raise SystemExit(f"{path}: solver p_fac {seen} != --p-fac {a.p_fac}")
        lab = (f"C{g['n']} {g['eta']} L{g['km']} dt={g['dt']:.0f}s"
               + (" synthetic mountain wave" if g.get("case") == "mountain-wave" else "")
               + (f" CONTROL p_fac={g['p_fac']}" if ctrl else ""))
        day = [r["day"] for r in rows]
        ls = "--" if ctrl else "-"
        mk = "o" if len(rows) < 5 else None
        c = OKABE_ITO[i % len(OKABE_ITO)]
        ax1.plot(day, [r["min_ratio"] for r in rows], ls, color=c,
                 marker=mk, label=lab)
        if not ctrl:  # headroom 1 - ratio separates runs that sit near 1
            ax3.plot(day, [1.0 - r["min_ratio"] for r in rows], ls, color=c,
                     label=lab)
        ax2.plot(day, [r["n_floored"] / r["n_cells"] for r in rows], ls,
                 color=c, marker=mk, label=lab)
        for stage in sorted(rows[0].get("work_by_stage", {})):
            work = [r["work_by_stage"][stage] for r in rows]
            stage_label = {"riem_solver_c": "C", "riem_solver3": "D"}.get(stage, stage)
            axes[3].plot(day, [w["signed_mean_J_m2"] for w in work],
                         ls, marker=mk, color=c, alpha=1.0 if stage_label == "D" else 0.5,
                         label=f"{lab}: {stage_label} signed")
            axes[3].plot(day, [w["absolute_mean_J_m2"] for w in work],
                         ":", marker="x" if mk else None, color=c,
                         alpha=1.0 if stage_label == "D" else 0.5,
                         label=f"{lab}: {stage_label} absolute")
        titles.append(f"C{g['n']}L{g['km']}: {len(rows)} steps, "
                      f"{rows[-1]['day']:.5g} days, {g.get('case', 'flat')}, "
                      f"{d.get('started_utc', 'date unrecorded')[:10]}")
    ax1.axhline(a.p_fac, color="k", lw=1, ls=":",
                label=f"floor p_fac={a.p_fac}")
    ax1.set_yscale("log")
    ax1.set_ylabel("min over cells of p_eff/pm\n= max(p_fac, (p1+pm)/pm)  [-]")
    ax1.legend(fontsize=7)
    ax3.axhline(1.0 - a.p_fac, color="k", lw=1, ls=":",
                label=f"floor binds at 1 - p_fac = {1 - a.p_fac:.2f}")
    ax3.set_yscale("log")
    ax3.set_ylabel("1 - min p_eff/pm  [-]")
    ax3.legend(fontsize=7)
    ax2.set_ylabel("fraction of SIM1 cells floored [-]")
    ax2.set_xlabel("model time [days]")
    ax2.legend(fontsize=7)
    axes[3].set_ylabel("per-step column-sample work [J/m²]")
    axes[3].set_xlabel("model time [days]")
    if axes[3].lines:
        # forced controls are ~1e13 times the rounding-level free runs
        axes[3].set_yscale("symlog", linthresh=1e-9)
        axes[3].yaxis.set_major_locator(SymmetricalLogLocator(base=1e3, linthresh=1e-9))
        axes[3].legend(fontsize=6)
    if a.budget_jsonl:
        budgets = [json.loads(line) for line in Path(a.budget_jsonl).read_text().splitlines()]
        if not budgets or not all(np.isfinite([r['on_residual_J_m2'], r['off_residual_J_m2']]).all()
                                  for r in budgets):
            raise ValueError("missing or nonfinite forced-floor budgets")
        x = np.arange(len(budgets))
        ax = axes[4]
        ax.bar(x - 0.18, [r['off_residual_J_m2'] for r in budgets],
               width=0.36, color="#D55E00", label="fixer off")
        ax.bar(x + 0.18, [r['on_residual_J_m2'] for r in budgets],
               width=0.36, color="#0072B2", label="fixer on")
        ax.set_xticks(x, [f"{r['stage']}: {r['sign']}, {r.get('dt_s', float('nan')):g} s\n"
                          f"off {r['off_residual_J_m2']:+.2e}\n"
                          f"on {r['on_residual_J_m2']:+.2e}" for r in budgets], fontsize=7)
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_yscale("symlog", linthresh=1e-6)
        ax.yaxis.set_major_locator(SymmetricalLogLocator(base=1e3, linthresh=1e-6))
        ax.set_ylabel("signed step energy residual [J/m²]")
        ax.set_title(f"Synthetic forced local work, C12 L5; {len(budgets)} cases")
        ax.legend(fontsize=7)
    fig.suptitle("FV3-duo NH SIM1 floor census\n"
                 + "\n".join(titles), fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    plt.close(fig)
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
