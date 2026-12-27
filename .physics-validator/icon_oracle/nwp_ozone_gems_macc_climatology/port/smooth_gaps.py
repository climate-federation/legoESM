"""RULE 5 gaps of the smoothed ICON NWP ozone port, per fixture column.

Per width field and calc_o3_gems case of the bank: the port with that field at its default (others
0) against all fields 0 (bitwise ICON, compare_port.py), x64, under ICON_EXACT_XLA_FLAGS
(tests/atmosphere/conftest.py).  Gap = max over levels of |soft - hard| / max over levels of |hard|
in the same column.  ``all_default``: every field at its default.  Only non-zero gaps are stored.

    python smooth_gaps.py BANKED_DIR OUT.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("ozone_compare_port", Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
port = cp.PORT
FAMILIES = ("gems_columns", "gems_near_top", "gems_bands")


def configs():
    default = port.IconOzoneConfig()
    out = {f: cp.hard(port)._replace(**{f: getattr(default, f)}) for f in default._fields}
    return dict(out, all_default=default)


def cases(directory):
    """(``family/case``, fixture file, call of the port with a config) of every case ICON completes."""
    kernel = cp.gems_kernel(port)
    for family in FAMILIES:
        z = cp.load(directory, family)
        for c in np.flatnonzero(z["out_nfinish"] == 0):
            zo3, tuning, lat = cp.gems_inputs(port, z, c)
            icpl = int(z["case_icpl_o3_tp"][c])
            yield f"{family}/{z['case_name'][c]}", z, lambda cfg, a=(zo3, tuning, *cp.gems_state(z), lat), i=icpl: (
                np.asarray(kernel(*a, icpl_o3_tp=i, cfg=cfg)))


def measure(directory):
    gaps = {f: {} for f in configs()}
    for name, _, run in cases(directory):
        hard = run(cp.hard(port))
        for f, cfg in configs().items():
            soft = run(cfg)
            if not np.isfinite(soft).all():
                raise FloatingPointError(f"{name} {f}: non-finite ozone")
            gap = np.abs(soft - hard).max(axis=1) / np.abs(hard).max(axis=1)
            if gap.any():
                gaps[f][name] = {str(i): float(v) for i, v in enumerate(gap) if v > 0.0}
    return gaps


def main():
    directory, out = sys.argv[1:]
    gaps = measure(directory)
    bands = cp.load(directory, "gems_bands")["band"]
    for f, per in gaps.items():
        worst = max(((v, n, i) for n, g in per.items() for i, v in g.items()), default=(0.0, "-", "-"))
        print(f"RESULT gap {f}: {sum(map(len, per.values()))} columns with a gap, largest {worst[0]:.3e} "
              f"({worst[1]} column {worst[2]})")
    for i, band in enumerate(bands):
        print(f"RESULT band {band}: " + ", ".join(
            f"{f} {[round(gaps[f].get(f'gems_bands/{c}', {}).get(str(i), 0.0), 8) for c in ('d05_79_2_1', 'd05_79_2_2')]}"
            for f in gaps))
    Path(out).write_text(json.dumps(gaps, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
