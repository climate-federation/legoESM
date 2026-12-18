"""Plot where pairs of runs stop being bit-identical, step by step.

Reads the per-step state digests the driver writes when
``LEGOESM_DIGEST_EVERY_STEPS=1`` (``digest_steps_r0.log``: one line per step,
``part=<sha256 prefix>/<leaf count>`` per part of the restart set) for pairs of
run directories, and plots, per pair, the number of parts whose digest differs
at each step.  Prints the first differing step and the parts that differ there.

    python scripts/plot/plot_step_digest_divergence.py \\
        --pair "default A1 vs A2" runs/A1 runs/A2 \\
        --pair "deterministic D1 vs D2" runs/D1 runs/D2 \\
        --dt 225 --title "..." --out fig.png

A pair whose logs share no step is an error (nothing was compared).
"""
from __future__ import annotations

import argparse
import os
import textwrap

# Okabe-Ito
COLOURS = ("#E69F00", "#0072B2", "#009E73", "#CC79A7", "#D55E00", "#56B4E9")


def read_digests(run_dir: str) -> dict[int, dict[str, str]]:
    out: dict[int, dict[str, str]] = {}
    with open(os.path.join(run_dir, "digest_steps_r0.log")) as f:
        for line in f:
            tok = line.split()
            if not tok or not tok[0].startswith("step="):
                continue
            step = int(tok[0][5:])
            if step in out:
                # the driver appends: a rerun into the same directory repeats steps
                raise SystemExit(f"{run_dir}: step {step} logged twice")
            parts = [t.split("=", 1) for t in tok[1:]]
            keys = [k for k, _ in parts]
            if not keys or len(set(keys)) != len(keys):
                raise SystemExit(f"{run_dir}: step {step} has no or repeated parts")
            out[step] = dict(parts)
    return out


def compare(a: dict, b: dict) -> list[tuple[int, list[str]]]:
    """``[(step, [differing parts])]`` over the steps both logs share."""
    steps = sorted(set(a) & set(b))
    if not steps:
        raise SystemExit("the two digest logs share no step")
    rows = []
    for s in steps:
        parts = sorted(set(a[s]) | set(b[s]))
        rows.append((s, [p for p in parts if a[s].get(p) != b[s].get(p)]))
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pair", nargs=3, action="append", required=True,
                   metavar=("LABEL", "RUN_A", "RUN_B"))
    p.add_argument("--dt", type=float, required=True, help="model step [s]")
    p.add_argument("--title", default="")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for k, (label, ra, rb) in enumerate(args.pair):
        rows = compare(read_digests(ra), read_digests(rb))
        first = next(((s, d) for s, d in rows if d), None)
        n_parts = len(next(iter(read_digests(ra).values())))
        print(f"{label}: {len(rows)} steps compared, "
              + (f"first differing step {first[0]} "
                 f"(t = {first[0] * args.dt / 3600:.2f} h), parts {first[1]}"
                 if first else "bit-identical at every step"))
        hours = [s * args.dt / 3600.0 for s, _ in rows]
        ndiff = [len(d) for _, d in rows]
        ax.step(hours, ndiff, where="post", color=COLOURS[k % len(COLOURS)],
                lw=3 - 0.8 * (k % 3), ls=("-", "--", ":")[k % 3], label=f"{label} ({len(rows)} steps)")
    ax.set_xlabel("model time [h]")
    ax.set_ylabel(f"parts of the restart set that differ\n(of {n_parts})")
    ax.set_ylim(bottom=-0.3)
    ax.set_title("\n".join(textwrap.wrap(args.title, 95)), fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
