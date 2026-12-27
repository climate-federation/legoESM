#!/bin/bash
# Usage: bash plot_batched_gradient_storage.sh PYTHON STORAGE_LOG OUTPUT_PNG
# Plot the measured intact / planted de-checkpointing residual-storage controls.
set -euo pipefail
"$1" - "$2" "$3" <<'PY'
import ast
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

rows = {}
for line in Path(sys.argv[1]).read_text().splitlines():
    if 'STORAGE_CONTROL ' in line:
        row = ast.literal_eval(line.split('STORAGE_CONTROL ', 1)[1])
        rows[row['fixture'], row['removed']] = row
names = ['CLUBB / column', 'Sedimentation / fixture', 'MG2 fallout / fixture']
assert set(rows) == {(name, removed) for name in names for removed in (False, True)}
fig, axes = plt.subplots(1, 3, figsize=(10, 4), layout='constrained')
for ax, name in zip(axes, names):
    pair = [rows[name, removed] for removed in (False, True)]
    # Plot each fixture's largest stored residual loop against its own ceiling.
    values = [max(row['bytes']) for row in pair]
    bound = max(pair[0]['ceilings'])
    ax.bar(['Checkpointed', 'Removed\n(control)'], values, color=['#0072B2', '#D55E00'])
    ax.axhline(bound, color='#000000', linestyle='--', label=f'Ceiling: {bound:,.0f} B')
    for i, value in enumerate(values):
        ax.text(i, value, f'{value:,.0f}', ha='center', va='bottom', fontsize=9,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.0))
    ax.set_ylim(0, max(values + [bound]) * 1.2)
    ax.set_title(name + ('\nReal-state fixture' if name.startswith('CLUBB')
                         else '\nSynthetic fixture'))
    ax.set_ylabel('Largest loop residuals [bytes]')
    ax.legend(fontsize=8)
fig.suptitle('Batched-gradient storage controls — 2026-12-18; 3 fixtures × 2 modes\n'
             'Measured JAX residual census, CPU fp64; fixture inputs, no climate integration')
fig.savefig(sys.argv[2], dpi=160)
print('STORAGE_FIGURE', sys.argv[2])
PY
