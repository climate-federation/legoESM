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
import hashlib
import json
import os
import subprocess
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
    ("verified Morrison continuation\n(B10)", 11, 11,
     {"auto_reset_condensate": True, "microphysics": "morrison"}),
)


def _module(path):
    spec = importlib.util.spec_from_file_location(f"rce_ckpt_{abs(hash(path))}",
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def measure(loader_path):
    """Rows: label, water change, energy change, initial water, condensate change.

    Water/condensate: kg/m2 summed over columns; energy: J/m2 likewise.
    """
    import test_rce_checkpoint as t
    mod = _module(loader_path)
    load_params = inspect.signature(mod.load).parameters
    takes_hc = "hc" in load_params
    save_params = inspect.signature(mod.save).parameters
    save_kw = {}
    if "microphysics" in save_params:
        save_kw["microphysics"] = "morrison"
    if "has_n_inact" in save_params:
        save_kw["has_n_inact"] = False
    rows = []
    for label, n_ckpt, n_tmpl, kw in PATHS:
        src, hc = t._state(n_ckpt)
        src = t._cloudy(src)
        with tempfile.TemporaryDirectory() as d:
            path = mod.save(d, 1, 0.0, src, **save_kw)
            load_kw = dict(kw)
            if "auto_reset_condensate" in load_kw and "auto_reset_condensate" not in load_params:
                # Baseline production policy reset every two-moment leg.
                load_kw = {"reset_condensate": True}
            if "has_snow_number" in load_params:
                load_kw["has_snow_number"] = n_tmpl == 11
            tmpl, _ = t._state(n_tmpl)
            out, _, _ = mod.load(path, tmpl, **load_kw, **({"hc": hc} if takes_hc else {}))
        W0, E0 = t._budget(src, hc)
        W1, E1 = t._budget(out, hc)
        # Density is unchanged by the restart; use the live checkpoint rho.
        _, _, _, rho = t._m().live_thermo(src, hc)
        q0 = src.tracers.data[..., 1:min(n_ckpt, 6)].sum(axis=-1)
        q1 = out.tracers.data[..., 1:min(n_tmpl, 6)].sum(axis=-1)
        dC = float((rho * hc.dz * (q1 - q0)).sum())
        rows.append((label, W1 - W0, E1 - E0, W0, dC))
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

    revision = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "rev-parse", "HEAD"], cwd=REPO,
        text=True).strip()
    print(f"git={revision} old_loader_sha256="
          f"{hashlib.sha256(Path(a.old).read_bytes()).hexdigest()}")
    old = measure(a.old)
    new = measure(str(REPO / "scripts" / "run" / "rce_checkpoint.py"))
    for (lab, dw0, de0, w, dc0), (_, dw1, de1, _, dc1) in zip(old, new):
        print(f"{lab.splitlines()[0]}: water old {dw0:+.4e} new {dw1:+.4e} "
              f"kg/m2 (of {w:.4e}); energy old {de0:+.4e} new {de1:+.4e} J/m2; "
              f"condensate old {dc0:+.4e} new {dc1:+.4e} kg/m2")
    a.out.with_suffix(".json").write_text(json.dumps({
        "git_sha": revision,
        "old_loader_sha256": hashlib.sha256(Path(a.old).read_bytes()).hexdigest(),
        "new_loader_sha256": hashlib.sha256(
            (REPO / "scripts/run/rce_checkpoint.py").read_bytes()).hexdigest(),
        "jax_platforms": os.environ.get("JAX_PLATFORMS"),
        "jax_enable_x64": os.environ.get("JAX_ENABLE_X64"),
        "synthetic": True, "shape": [4, 4, 20], "checkpoint_time_s": 0,
        "columns": ["label", "d_water_kg_m2_column_sum", "d_energy_J_m2_column_sum",
                    "initial_water_kg_m2_column_sum", "d_condensate_kg_m2_column_sum"],
        "baseline": old, "candidate": new,
    }, indent=2) + "\n")
    x = np.arange(len(PATHS))
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, i, unit in ((axes[0], 1, "kg m$^{-2}$"),
                        (axes[1], 2, "J m$^{-2}$"),
                        (axes[2], 4, "kg m$^{-2}$")):
        ax.bar(x - 0.2, [r[i] for r in old], 0.4, color="#E69F00",
               label="baseline loader / unconditional reset")
        ax.bar(x + 0.2, [r[i] for r in new], 0.4, color="#0072B2",
               label="after fix")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xticks(x, ["forced reset\nsame scheme", "truncation\nto Kessler",
                          "automatic\nverified same scheme"], fontsize=8)
        ax.set_ylabel(f"load minus checkpoint [{unit}]")
    axes[0].set_title("domain water change at restart")
    axes[1].set_title("domain moist internal energy change at restart")
    axes[2].set_title("domain condensate change at restart")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.94), ncol=2, fontsize=8)
    fig.suptitle("RCEMIP plane restart loader, SYNTHETIC cloudy state "
                 "(4x4x20 cells, 16 columns, x64; checkpoint t=0, no integration)", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(a.out, dpi=130)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
