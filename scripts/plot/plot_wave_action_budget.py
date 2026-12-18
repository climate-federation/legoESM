"""Plot the preregistered synthetic PR 2690 action budgets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_budget(baseline, candidate, output):
    """Show actual before/after operator residuals, not audit potential."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, key, title in zip(axes, ('polar_integrator', 'projection'),
                              ('Polar transport', 'Positivity projection'), strict=True):
        rows = [data[key] for data in (baseline, candidate)]
        initial = np.asarray([row['before']['action_m4_s'] for row in rows])
        final = np.asarray([row['after']['action_m4_s'] for row in rows])
        if not np.all(np.isfinite(initial)) or not np.all(np.isfinite(final)):
            raise ValueError('Nonfinite action budget')
        if initial[0] != initial[1]:
            raise ValueError('Before/after fixtures have different initial action')
        residual = final-initial
        ax.bar(['Before fix', 'After fix'], residual, color=['#D55E00', '#0072B2'])
        ax.axhline(0, color='black', linewidth=.7)
        ax.set_ylabel('Action created, Δ∫ E/ω dA df dθ [m⁴ s]')
        ax.set_title(title)
        for x, value in enumerate(residual):
            ax.annotate(f'{value:+.6g} m⁴ s\n({100*value/initial[x]:+.3g}%)',
                        (x, value), xytext=(0, 8), textcoords='offset points', ha='center')
        ax.margins(y=.3)
    fig.suptitle('Synthetic global wave budgets · 2026-12-18\n8×4 cells × 4 directions × 4 frequencies (n=512); one 1 s step')
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    plot_budget(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()), args.output)


if __name__ == '__main__':
    main()
