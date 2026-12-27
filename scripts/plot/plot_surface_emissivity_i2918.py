"""Plot the synthetic, driver-exported tile emission budget from unit tests.

Usage: python plot_surface_emissivity_i2918.py budget.json output.png
No climate statistics or model integration are represented.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

values = json.loads(Path(sys.argv[1]).read_text())
x = np.arange(len(values["labels"]))
fig, (ax, residual) = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
for offset, key, label, colour in (
        (-0.25, "before", "Scalar boundary (before)", "#D55E00"),
        (0., "expected", "Sum of tile emission", "#000000"),
        (0.25, "after", "Per-surface boundary (after)", "#0072B2")):
    ax.bar(x + offset, values[key], width=0.25, label=label, color=colour)
ax.set_ylabel("Emitted longwave (W m$^{-2}$)")
ax.set_title("Synthetic column boundary • 2026-12-18 • 4 surface cases\n"
             "Instantaneous test fixtures; no simulated date window")
ax.set_ylim(0., 1.35 * max(values["before"]))  # room for the legend
ax.legend(fontsize=8, ncols=3, loc="upper center", columnspacing=1.0)
for key, label, colour in (("before", "Before", "#D55E00"),
                           ("after", "After", "#0072B2")):
    residual.plot(x, np.asarray(values[key])-values["expected"],
                  "o-", label=label, color=colour)
residual.axhline(0., color="black", linewidth=0.7)
residual.set_ylabel("Emission closure error (W m$^{-2}$)")
residual.set_xticks(x, values["labels"])
residual.legend()
fig.tight_layout()
fig.savefig(sys.argv[2], dpi=160)
plt.close(fig)
