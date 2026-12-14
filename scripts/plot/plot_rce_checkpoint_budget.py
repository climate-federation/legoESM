"""Water and energy residual of the RCEMIP plane restart loader, old vs new
(#2812/#2813).

Builds the SAME synthetic cloudy plane state the unit test uses
(``tests/unit/test_rce_checkpoint.py``; 4x4x20, a few g/kg of every condensate
species), saves it, reloads it through each restart path with the loader at
``--old`` (e.g. origin/main's ``rce_checkpoint.py``) and with this checkout's,
and plots ``load - checkpoint`` for domain water and energy.

    python scripts/plot/plot_rce_checkpoint_budget.py --old /tmp/old_rce_checkpoint.py \
        --out fig.png
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO / "scripts" / "run"), str(REPO / "tests" / "unit")):
    if p not in sys.path:
        sys.path.insert(0, p)

# (label, n_ckpt, n_tmpl, load kwargs)
PATHS = (
    ("reset, Morrison->Morrison\n(#2812)", 11, 11, {"reset_condensate": True}),
    ("truncate, Morrison->Kessler\n(#2813)", 11, 3, {}),
)


def _module(path):
    spec = importlib.util.spec_from_file_location(f"rce_ckpt_{abs(hash(path))}",
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measure(loader_path):
    """``[(label, dW [kg/m2 domain sum], dE [J/m2 domain sum])]``."""
    import test_rce_checkpoint as t
    mod = _module(loader_path)
    takes_hc = "hc" in inspect.signature(mod.load).parameters
    rows = []
    for label, n_ckpt, n_tmpl, kw in PATHS:
        src, hc = t._state(n_ckpt)
        src = t._cloudy(src)
        with tempfile.TemporaryDirectory() as d:
            path = mod.save(d, 1, 0.0, src)
            tmpl, _ = t._state(n_tmpl)
            out, _, _ = mod.load(path, tmpl, **kw, **({"hc": hc} if takes_hc else {}))
        W0, E0 = t._budget(src, hc)
        W1, E1 = t._budget(out, hc)
        rows.append((label, W1 - W0, E1 - E0, W0))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="pre-fix rce_checkpoint.py")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    old = measure(a.old)
    new = measure(str(REPO / "scripts" / "run" / "rce_checkpoint.py"))
    for (lab, dw0, de0, w), (_, dw1, de1, _) in zip(old, new):
        print(f"{lab.splitlines()[0]}: water old {dw0:+.4e} new {dw1:+.4e} "
              f"kg/m2 (of {w:.4e}); energy old {de0:+.4e} new {de1:+.4e} J/m2")
    x = np.arange(len(PATHS))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, i, unit in ((axes[0], 1, "kg m$^{-2}$"), (axes[1], 2, "J m$^{-2}$")):
        ax.bar(x - 0.2, [r[i] for r in old], 0.4, color="#E69F00",
               label="before fix (origin/main)")
        ax.bar(x + 0.2, [r[i] for r in new], 0.4, color="#0072B2",
               label="after fix")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(x, [p[0] for p in PATHS], fontsize=8)
        ax.set_ylabel(f"load minus checkpoint [{unit}]")
    axes[0].set_title("domain water change at restart")
    axes[1].set_title("domain moist internal energy change at restart")
    axes[0].legend(fontsize=8)
    fig.suptitle("RCEMIP plane restart loader, SYNTHETIC cloudy state "
                 "(4x4x20 cells, sums over the 16 columns, x64)", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
