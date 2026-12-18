"""Plot the SIM1 pressure-floor census (issue #2769) from census JSONs.

Panel 1: per-step minimum p_eff/pm = max(p_fac, (p1+pm)/pm) vs the
floor p_fac (checked against the p_fac the solver was called with).  Panel 2:
1 - that minimum (log), which separates runs near 1.  Panel 3: floored
cells per step.  Positive-control runs (forced p_fac) are drawn
dashed and labelled as such.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
             "#D55E00", "#F0E442", "#000000"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("jsons", nargs="+")
    ap.add_argument("--p-fac", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    fig, (ax1, ax3, ax2) = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    titles = []
    for i, path in enumerate(a.jsons):
        d = json.load(open(path))
        g, rows = d["args"], d["rows"]
        ctrl = g["p_fac"] is not None
        seen = {v for r in rows for v in r["p_fac_seen"]}
        if not ctrl and seen != {a.p_fac}:
            raise SystemExit(f"{path}: solver p_fac {seen} != --p-fac {a.p_fac}")
        lab = (f"C{g['n']} {g['eta']} L{g['km']} dt={g['dt']:.0f}s"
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
        titles.append(f"C{g['n']}L{g['km']}: {len(rows)} steps")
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
    fig.suptitle("FV3-duo NH DCMIP16 baroclinic wave (real model runs), "
                 "SIM1 floor census\n" + "; ".join(titles), fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
