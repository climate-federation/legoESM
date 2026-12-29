"""Can the repository's associated Legendre functions replace ICON's PlmON?  (RULES.md, vote D11, CLAUDE.md RULE 4)

    python port/legendre_reuse.py [banked dir]

Compares legoesm.grids.gaussian._compute_legendre with the banked PlmON values at the same arguments, raw and after
removing the two known differences of convention: the sign (-1)**m and the factor sqrt(2) for m > 0.
"""
import pathlib
import sys

import numpy as np

from legoesm.grids.gaussian import _compute_legendre

bank = np.load(pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[1] / "banked") / "kernel_plmon.npz")
for label in ("l10", "l60", "l250"):
    lmax, z, icon = int(bank[f"set_{label}"][0]), bank[f"in_{label}"], bank[f"out_{label}"]
    repo = _compute_legendre(lmax, z, np.sqrt((1.0 - z) * (1.0 + z)))[0]
    m = np.concatenate([np.arange(n + 1) for n in range(lmax + 1)])
    conv = repo * np.where(m == 0, 1.0, np.sqrt(2.0) * (-1.0) ** m)
    for name, v in (("raw", repo), ("sign and sqrt(2) removed", conv)):
        d = np.abs(v - icon)
        print(f"LEGENDRE {label} {name}: {int(np.sum(v == icon))} of {icon.size} values equal, max |difference| {np.nanmax(d):.3e}, "
              f"non-finite {int(np.sum(~np.isfinite(v)))}, max |ICON| {np.abs(icon).max():.3e}")
