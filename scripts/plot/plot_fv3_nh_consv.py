"""Plot the CPU fixer's raw e, lid, H and mass histories without clipping."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_results(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for arm, color in [('off', '#D55E00'), ('on', '#0072B2')]:
        rows = np.asarray(data['histories'][arm])
        t = np.arange(len(rows))*data['dt_s']/60
        rel = rows/rows[0]-1
        axes[0].plot(t, rel[:, 2], 'o-', color=color,
                     label=f'{arm}: final {rel[-1, 2]:+.3e}')
        axes[1].plot(t, rel[:, 3], 'o-', color=color,
                     label=f'{arm}: final {rel[-1, 3]:+.3e}')
    for ax, name in zip(axes, ['H = e + lid pV', 'mass']):
        ax.set(xlabel='model time [min]', ylabel='signed relative change [1]', title=name)
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.suptitle(f"FV3 NH C{data['N']} L{data['km']}, 2026-12-16, "
                 f"N={len(rows)} endpoints ({data.get('kind', 'CPU measurement')})")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('results')
    ap.add_argument('out')
    a = ap.parse_args()
    plot_results(json.loads(Path(a.results).read_text()), a.out)
