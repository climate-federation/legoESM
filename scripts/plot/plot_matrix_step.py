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
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout='constrained')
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
    for ax in axes[:2]:
        ax.set_xticks(x, labels)
        ax.grid(axis='y', alpha=.2)
    accuracy = []
    for kind in ('spectral_pe', 'sfno_pe'):
        for quantity in ('output', 'jvp'):
            leaves = data['accuracy'][kind][quantity]
            valid = all(v['finite'] and (v['relative_l2'] is not None or v['max_abs'] == 0)
                        for v in leaves)
            rel = [v['relative_l2'] for v in leaves if v['relative_l2'] is not None]
            value = max(rel, default=0.) if valid else np.nan
            accuracy.append(value)
    display = [max(v, 1e-18) if np.isfinite(v) else np.nan for v in accuracy]
    axes[2].bar(x, display, color='#009E73')
    axes[2].axhline(1e-10, color='#D55E00', linestyle='--', label='Screen: 1e-10')
    axes[2].set_yscale('log')
    axes[2].set_ylim(1e-18, max([v * 20 for v in display if np.isfinite(v)] + [1e-8]))
    axes[2].set_xticks(x, ['Spectral\noutput', 'Spectral\nstate JVP',
                          'SFNO\noutput', 'SFNO\nstate JVP'])
    axes[2].set_ylabel('Legacy vs GEMM: maximum field relative L2 error')
    for i, v in enumerate(accuracy):
        axes[2].text(i, display[i] if np.isfinite(v) else 1e-17,
                     f'{v:.1e}' if np.isfinite(v) else 'UNMEASURED',
                     ha='center', va='bottom')
    axes[2].legend(fontsize=8)
    axes[2].grid(axis='y', alpha=.2)
    axes[2].set_xlabel('Exact zeros displayed at 1e-18; raw values labelled')
    g = data['grid']
    n = data['net_config']
    first, last = data['started_utc'][:10], data['finished_utc'][:10]
    window = first if first == last else f'{first}–{last}'
    fig.suptitle(f"CPU T{g['T']}/L{g['levels']}, SFNO width {n['embed_dim']} / {n['n_blocks']} blocks, "
                 f"{len(rows[0]['clean_ms'])} repeats; "
                 f"{window} UTC; dry dycore / untrained SFNO, synthetic IC")
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
