"""Plot the synthetic ICON ERA5 IC budget audit emitted by the driver test.

Compare the SAME moist fixture with only the terrain-reduction temperature
changed. Inputs are pytest -s logs; this is an IC inventory, not a time trend.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_audit(path, *, marker="IC_BUDGET", moist_only=True):
    """Read the last matching result marker, ignoring pytest source echoes."""
    rows = []
    for line in Path(path).read_text().splitlines():
        pos = line.find(marker + " ")
        # pytest may prefix a result with its filename and progress dots.
        # Reject source echoes and other markers such as VARYING_Q_IC_BUDGET.
        if pos < 0 or (pos and line[pos - 1] not in " ."):
            continue
        payload = line[pos + len(marker) + 1:]
        if payload.startswith("{") and payload.endswith("}"):
            row = json.loads(payload)
            if not moist_only or row["moist"]:
                rows.append(row)
    if not rows:
        raise ValueError(f"No matching {marker} marker in {path}")
    return rows[-1]


def plot_gradients(data, out):
    """Keep the replicated-global parity and public compilation gap separate."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fields = ("vn", "w", "rho", "exner", "theta_v", "exner_pr", "tracer_0", "tracer_1")
    x = list(range(len(fields)))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar([i - 0.2 for i in x], [data[k] for k in fields], width=0.4,
           color="#0072B2", label="Sharded vs replicated global")
    ax.bar([i + 0.2 for i in x], [data["public_" + k] for k in fields], width=0.4,
           color="#D55E00", label="Single device vs replicated global")
    ax.set_yscale("log")
    ax.set_xticks(x, fields)
    ax.set_ylabel("max |gradient difference| / max |reference gradient| [1]")
    ax.set_xlabel("Input group (tracer 1 is the constant passive field)")
    ax.set_title("Synthetic ICON adjoint comparison · IC + one step · 2026-12-18\n"
                 "n=8 input groups; terrain and two passive tracers")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--gradient-log")
    parser.add_argument("--gradient-out")
    args = parser.parse_args(argv)
    if bool(args.gradient_log) != bool(args.gradient_out):
        parser.error("--gradient-log and --gradient-out must be supplied together")
    before, after = read_audit(args.before), read_audit(args.after)
    for key in ("n_columns", "target_mass_kg_m2", "fixture"):
        if before[key] != after[key]:
            raise ValueError(f"Different IC fixtures: {key}")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8))
    fields = (("total_mass_kg_m2", "Total air", "kg/m²"),
              ("dry_mass_kg_m2", "Dry air", "kg/m²"),
              ("water_kg_m2", "Water", "kg/m²"),
              ("surface_pressure_Pa", "Surface pressure", "Pa"))
    for ax, (key, title, unit) in zip(axes, fields):
        values = [before[key], after[key]]
        ax.bar([0, 1], values, color=["#D55E00", "#0072B2"])
        for x, value in enumerate(values):
            ax.annotate(f"{value:+.6g}", (x, value), ha="center",
                        xytext=(0, 5 if value >= 0 else -12), textcoords="offset points")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_xticks([0, 1], ["Dry T", "Virtual T"])
        ax.set_title(title)
        ax.set_ylabel(f"Area mean (state − analytic) [{unit}]")
        ax.margins(y=0.3)
    fig.suptitle(f"Synthetic ICON ERA5 IC audit · 2026-12-18 · n={after['n_columns']} columns\n"
                 "Finite model lid to terrain; existing remapping residuals remain")
    fig.tight_layout()
    fig.savefig(args.out, dpi=160)
    plt.close(fig)
    if args.gradient_log:
        plot_gradients(read_audit(args.gradient_log, marker="GRAD_REL", moist_only=False),
                       args.gradient_out)


if __name__ == "__main__":
    main()
