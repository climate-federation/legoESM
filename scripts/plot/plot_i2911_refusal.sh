#!/bin/bash
# Render pytest's actual outcomes, not a physical budget measurement.
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python - <<'PY'
from pathlib import Path
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D = Path('/scratch/b/b381103/issue_logs/campaign_2026-12-14/i2911')
fixed = (D / 'final_carry.log').read_text()
reverted = (D / 'revert.log').read_text()
assert re.search(r'11 passed', fixed), fixed[-500:]
assert re.search(r'3 failed, 8 deselected', reverted), reverted[-500:]
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar([0, 1], [3, 0], color=['#009E73', '#D55E00'])
ax.set_xticks([0, 1], ['Guard present', 'Guard reverted'])
ax.set_ylim(0, 3.6)
ax.set_yticks([0, 1, 2, 3])
ax.set_ylabel('Refusal checks passed (count)')
ax.set_title('B17 synthetic configuration checks — 2026-12-18\n3 matched checks per arm; no time integration')
for x, val in enumerate([3, 0]):
    ax.text(x, val + .08, f'{val}/3', ha='center')
fig.tight_layout()
fig.savefig(D / 'refusal_controls.png', dpi=150)
(D / 'figure_data.txt').write_text('arm,passed,failed\nguard present,3,0\nguard reverted,0,3\n')
PY
