"""Plot the PR 3516 CPU measurements, including all missing-heat controls."""
import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"centred": "#0072B2", "upwind3": "#D55E00", "noheat": "#009E73"}
LABELS = {"centred": "centred", "upwind3": "upwind3 + heat", "noheat": "upwind3, no heat"}


def read_records(paths):
    records = {"SOUND": [], "ENERGY": []}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            match = re.search(r"(SOUND|ENERGY) (\{.*\})", line)
            if match:
                records[match[1]].append(json.loads(match[2]))
    return records


def draw(records, title):
    sound, energy = records["SOUND"], records["ENERGY"]
    fig, grid = plt.subplots(2 if energy else 1, 2, figsize=(13, 9 if energy else 4.7),
                            constrained_layout=True)
    axes = np.asarray(grid).ravel()
    for i, variant in enumerate(COLORS):
        for damping, offset, marker in ((0.1, -0.07, "o"), (0.0, 0.07, "s")):
            record = next(s for s in sound if s["variant"] == variant and s["damping"] == damping)
            lo, hi = record["seconds_bracket"]
            axes[0].errorbar(i + offset, (lo + hi) / 2, yerr=(hi - lo) / 2,
                             fmt=marker, capsize=5, color=COLORS[variant])
            axes[0].annotate(f"{lo:.4f}–{hi:.4f}", (i + offset, (lo + hi) / 2),
                             xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8)
            if damping:
                initial = record["initial_log_size"]
                values = np.asarray(record["growth_20"], dtype=float) - initial
                axes[1].plot(np.arange(1, len(values) + 1), values,
                             label=LABELS[variant], color=COLORS[variant])
                axes[1].annotate(f"first nonfinite: {record['first_nonfinite']}",
                                 (0.03, 0.88 - i * 0.08), xycoords="axes fraction",
                                 color=COLORS[variant], fontsize=9)
    guard = next(s["guard_seconds"] for s in sound if s["damping"] == 0.1)
    axes[0].axhline(guard, color="black", ls=":", label=f"filtered refusal: {guard:.4f} s")
    axes[0].set(xticks=range(3), xticklabels=[LABELS[v] for v in COLORS],
                ylabel="largest stable acoustic substep [s]",
                title="2,000-step envelope; circles: filter 0.1, squares: off")
    axes[0].set_xlim(-0.6, 2.6)
    axes[0].set_ylim(guard - 0.1, max(s["seconds_bracket"][1] for s in sound) + 0.15)
    axes[1].set(xlabel="acoustic substep", ylabel="log(amplitude / initial amplitude)",
                title="Intentionally unsafe step, filter 0.1 (20 samples)", ylim=(-1, 15))
    for ax, implicit in zip(axes[2:], (False, True)):
        for variant in COLORS:
            for integrator, style in (("ssp_rk3", "-"), ("ws_rk3", "--")):
                rows = sorted((e for e in energy if e["variant"] == variant
                               and e["implicit"] == implicit and e["integrator"] == integrator
                               and e["dt"] == 5.0), key=lambda e: e["elapsed"])
                if rows:
                    ax.plot([e["elapsed"] for e in rows], [e["rate"] for e in rows],
                            marker="o", ms=3, ls=style, color=COLORS[variant],
                            label=f"{LABELS[variant]}, {integrator}")
        ax.axhline(0, color="black", lw=0.6)
        ax.set(xscale="log", yscale="symlog", xlabel="elapsed time [s]",
               ylabel="total energy drift / elapsed time [W/m²]",
               title="implicit vertical" if implicit else "explicit vertical")
        ax.set_yscale("symlog", linthresh=0.05)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", required=True)
    args = parser.parse_args(argv)
    fig = draw(read_records(args.logs), args.title)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
