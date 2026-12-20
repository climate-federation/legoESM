"""Measure default and isolated RULE 5 gaps against each banked column."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from vdiff.port.compare_port import CASES, WIDTHS, banked, run_port, vdiff  # noqa: E402

GAPS = (Path(__file__).resolve().parents[4] / "tests/atmosphere/physics/turbulence"
        / "icon_vdiff_smooth_gaps.json")
DEFAULT = vdiff.IconVdiffConfig()
HARD = vdiff.ICON_VDIFF_HARD_LIMIT

COMPONENTS = {
    "interior": ("variance", "tte", "km", "kh", "kv", "kte", "kth", "factor", "ri", "mixlen"),
    "scalar": ("cbl_height", "theta_bottom", "thetav_bottom", "thetal_bottom", "qsat_bottom",
               "latent_heat_bottom", "factor_surface"),
    "tendency": ("u", "v", "heat", "qv", "ql", "qi", "qvar", "tte", "thvar"),
    "diagnostics": ("kinetic_dissipation", "roughness"),
}


def measure(name):
    bank = banked(name)
    configs = {"default": DEFAULT}
    configs.update({field: HARD._replace(**{field: getattr(DEFAULT, field)}) for field in WIDTHS})
    gaps = {}
    for field, cfg in configs.items():
        state = run_port(bank, cfg)
        diffs = {}
        for key, val in state.items():
            err = np.abs(np.asarray(val) - bank[key])
            if not np.isfinite(err).all():
                raise ValueError(f"{name}/{field}/{key}: nonfinite default gap")
            if key in COMPONENTS:
                for i, label in enumerate(COMPONENTS[key]):
                    diffs[f"{key}.{label}"] = float(np.max(err[..., i], initial=0))
            else:
                diffs[key] = float(np.max(err, initial=0))
        gaps[field] = diffs
    return gaps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    output = {}
    for name in CASES:
        output[name] = measure(name)
        print(f"RESULT smooth gaps {name}", flush=True)
    if args.write:
        GAPS.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
