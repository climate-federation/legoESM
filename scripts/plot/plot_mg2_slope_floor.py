"""Plot the stamped synthetic MG2 slope-floor width probe (no model run)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('probe', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    data = json.loads(a.probe.read_text())
    x = np.asarray(data['ratios'])
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for key, label, colour in [('0.01', 'Compact width 0.01', '#0072B2'),
                                ('0.1', 'Default compact width 0.1', '#D55E00'),
                                ('0.25', 'Compact width 0.25', '#009E73'),
                                ('lse_0.1', 'LogSumExp width 0.1', '#CC79A7')]:
        y = 100*np.asarray(data['widths'][key]['argument_relative_gap'])
        ax.plot(x, y, 'o-', color=colour, label=label)
    ax.axhline(0., color='black', linestyle='--', label='Hard floor reference')
    ax.set(xlabel='Predicted number / number at floor [1]',
           ylabel='Argument departure from hard floor [%]',
           title=f"Synthetic MG2 switch, {data['timestamp_utc'][:10]}, 7 columns")
    ax.legend(fontsize=8)
    fig.savefig(a.output, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
