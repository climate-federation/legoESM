"""Plot the existing synthetic native TOFD test's measured KE/heat budget."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def plot_budget(log):
    """Use exactly one native test receipt; reject missing/non-finite data."""
    records = [json.loads(line.split('NATIVE_TOFD_BUDGET_W ', 1)[1])
               for line in log.splitlines() if 'NATIVE_TOFD_BUDGET_W ' in line]
    if len(records) != 1:
        raise ValueError('expected exactly one native TOFD budget receipt')
    r = records[0]
    values = [r[k] for k in ('ke_loss', 'heat', 'residual', 'roundoff_bar')]
    if not np.all(np.isfinite(values)) or r['roundoff_bar'] <= 0:
        raise ValueError('budget must be finite with a positive roundoff bar')
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].bar(['Native KE loss', 'Returned heat'], values[:2],
                color=['#0072B2', '#009E73'])
    axes[0].set_ylabel('Global power [W]')
    for i, value in enumerate(values[:2]):
        axes[0].text(i, value, f'{value:.10g}', ha='center', va='bottom', fontsize=8)
    axes[0].set_ylim(0, max(values[:2])*1.15)
    axes[1].axhspan(-r['roundoff_bar'], r['roundoff_bar'], color='#56B4E9', alpha=.3,
                   label=f"Roundoff bar: ±{r['roundoff_bar']:.5g} W")
    axes[1].scatter([0], [r['residual']], color='#D55E00', label=f"Residual: {r['residual']:.5g} W")
    axes[1].set_xticks([0], ['Heat − KE loss'])
    axes[1].set_ylabel('Global budget residual [W]')
    axes[1].legend(fontsize=8, loc='upper center')
    fig.suptitle('TOFD synthetic native MPAS test · one state · 1800 s · fp64 · 2026-12-18')
    fig.tight_layout()
    return fig


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    plot_budget(args.log.read_text()).savefig(args.out, dpi=140)
