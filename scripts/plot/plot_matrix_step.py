"""Plot the measured CPU step timings and dot shares for issue 2762."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('receipt', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args(argv)
    data = json.loads(args.receipt.read_text())
    rows = data['rows']
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    x = np.arange(len(rows))
    labels = [r['kind'].replace('_pe', '').replace('_', ' ') + '\n' +
              ('legacy' if r['gemm'] == '0' else 'GEMM') for r in rows]
    med = np.array([r['median_ms'] for r in rows])
    axes[0].bar(x, med, color=['#0072B2', '#E69F00'] * 2)
    axes[0].errorbar(x, med, yerr=[med - [r['min_ms'] for r in rows],
                                 np.array([r['max_ms'] for r in rows]) - med],
                     fmt='none', color='black', capsize=3)
    for i, v in enumerate(med):
        axes[0].text(i, v, f'{v:.2f}', ha='center', va='bottom')
    axes[0].set_ylabel('Blocked step time (ms): median, min–max')
    shares = [100 * r['attribution']['dot_share']
              if 'dot_share' in r['attribution'] else np.nan for r in rows]
    axes[1].bar(x, shares, color=['#0072B2', '#E69F00'] * 2)
    for i, v in enumerate(shares):
        axes[1].text(i, 0 if np.isnan(v) else v,
                     'UNMEASURED' if np.isnan(v) else f'{v:.1f}%',
                     ha='center', va='bottom')
    axes[1].set_ylabel('Dot interval union / traced whole step (%)')
    axes[1].set_ylim(0, 110)
    for ax in axes:
        ax.set_xticks(x, labels)
        ax.grid(axis='y', alpha=.2)
    g = data['grid']
    fig.suptitle(f"CPU T{g['T']}/L{g['levels']}, {len(rows[0]['clean_ms'])} repeats; "
                 f"2026-12-18; dry dycore / untrained SFNO, synthetic IC")
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
