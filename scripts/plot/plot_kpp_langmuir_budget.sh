#!/usr/bin/env bash
# Render the committed KPP redistribution test's twelve printed residuals.
# Usage: PYTHON=/path/to/python bash this_script TEST_LOG OUTPUT_PNG
set -eu
"${PYTHON:-python3}" - "$1" "$2" <<'PY'
import datetime
import itertools
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

log, output = map(Path, sys.argv[1:])
pattern = r"BUDGET (legacy|vr12_al)/(legacy|cvmix)/(momentum|heat|salt): relative=(\S+)"
rows = re.findall(pattern, log.read_text())
data = {(scheme, structure, quantity): float(value) for scheme, structure, quantity, value in rows}
keys = set(itertools.product(("legacy", "vr12_al"), ("legacy", "cvmix"), ("heat", "salt", "momentum")))
if len(rows) != len(keys) or set(data) != keys or not all(np.isfinite(v) and v >= 0 for v in data.values()):
    raise SystemExit("Expected twelve distinct finite, nonnegative budget residuals")
fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True)
for ax, quantity in zip(axes, ("heat", "salt", "momentum")):
    for i, (scheme, colour) in enumerate((("legacy", "#0072B2"), ("vr12_al", "#E69F00"))):
        values = [data[scheme, structure, quantity] for structure in ("legacy", "cvmix")]
        ax.bar(np.arange(2) + (i - 0.5) * 0.34, values, width=0.34, color=colour, label=scheme)
    ax.axhline(64 * np.finfo(np.float64).eps, color="#D55E00", ls="--", label="64 float64 eps")
    ax.set_xticks([0, 1], ["legacy depth", "CVMix depth"])
    ax.set_title("Zonal momentum" if quantity == "momentum" else quantity.capitalize())
    ax.set_yscale("symlog", linthresh=1e-18)
    ax.grid(axis="y", alpha=0.2)
axes[0].set_ylabel("Relative column budget residual [1]")
axes[-1].legend(fontsize=8)
fig.suptitle(f"Synthetic KPP redistribution tests • {datetime.date.today()} • 24 columns/case")
fig.tight_layout()
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=180)
output.with_suffix(".json").write_text(json.dumps({"source_log": str(log), "residuals": {"/".join(k): v for k, v in data.items()}}, indent=2))
PY
