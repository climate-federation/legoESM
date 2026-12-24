"""RULE 5 gaps of the smooth default of the ICON droplet-number port (vote M8).

Per width field and finite fixture: the port with that field at its default width (the other 0)
against the hard form (bitwise ICON, compare_port.py), x64, under ICON_EXACT_XLA_FLAGS
(tests/atmosphere/conftest.py) with glibc's exp.  Gap of a column = max over levels of
|soft - hard| / |hard| per cell; ``all_default``: both widths at their defaults.  Only non-zero
columns are stored.

    python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON

Also printed, not stored: the largest gap on a 1 Pa pressure sweep with ICON's default numbers
(the fixtures put few pressures inside the 800 hPa band).
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("adn_compare_port", Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
FIELDS = tuple(cp.adn.ICON_AES_DROPLET_NUMBER_HARD_LIMIT)


def widths(field):
    default = {k: getattr(cp.adn.IconAesDropletNumberConfig(), k) for k in FIELDS}
    return default if field == "all_default" else {k: default[k] if k == field else 0.0 for k in FIELDS}


def cell_gap(port, z, field):
    hard, soft = cp.run(port, z), cp.run(port, z, **widths(field))
    if not (np.isfinite(soft).all() and np.all(hard != 0.0)):
        raise FloatingPointError("a smooth output is not finite, or a hard output is 0")
    return np.abs(soft - hard) / np.abs(hard)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--write")
    a = ap.parse_args()
    port, out = cp.load_port(), {}
    p = np.arange(50.0, 110000.0)[None, :].repeat(2, axis=0)
    sweep = dict(in_pfull=p, in_sftlf=np.array([1.0, 0.0]), in_sftgif=np.zeros(2),
                 set_cn=np.array(port.IconAesDropletNumberConfig()[:4]))
    for field in (*FIELDS, "all_default"):
        out[field] = {}
        for name, z in cp.cases(a.fixture_dir):
            if name.endswith("_nonfinite"):
                continue
            gap = cell_gap(port, z, field)
            out[field][name] = {str(i): float(v) for i, v in enumerate(gap.max(axis=1)) if v > 0.0}
            i = np.unravel_index(np.argmax(gap), gap.shape)
            print(f"RESULT gap {field} {name}: max {gap[i]:.6e} at p {z['in_pfull'][i]:.3f} Pa, "
                  f"{len(out[field][name])} columns with a gap")
        g = cell_gap(port, sweep, field)
        for row, surface in enumerate(("land", "sea")):
            k = int(np.argmax(g[row]))
            print(f"RESULT sweep {field} {surface}, ICON's numbers: max {g[row, k]:.6e} at p {p[row, k]:.0f} Pa")
    if a.write:
        Path(a.write).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
