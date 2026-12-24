"""RULE 5 gaps of the smoothed MACv2-SP port, per switch field, table, output group and column.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANKED_DIR GAPS_JSON

The port with ONE width field at its default (the others 0), and with all at their default
("all_default"), against the port with all widths 0 (bitwise ICON, compare_port.py), on the
banked inputs of the three tables.  Gap of a column = max over the arrays of the group of
max |smooth - hard| in the column / max |hard| over the whole array.  Groups: "plume" (optical
depth per plume and the plume optics at the kernel wavelengths), "mixed" (optics returned by
the two interfaces), "number" (dNovrN, x_cdnc, cloud_num_fac).  Only non-zero columns are
stored: {field: {"table/group": {column: gap}}}.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("macv2sp_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
sp = cp.port

# {group: {array: its column axis}}
GROUPS = {
    "plume": {"nwp_aod_550": 1, **{f"{v}_wl_{o}": 1 for v in ("nwp", "aes") for o in ("aod", "ssa", "asy")}},
    "mixed": {f"{v}_add_{o}": 0 for v in ("nwp", "aes") for o in ("aod", "ssa", "asy")},
    "number": {"nwp_dnovrn": 1, "aes_dnovrn": 1, "cloud_num_fac": 1, "aes_add_x_cdnc": 0},
}
DEFAULT = sp.MACv2SPConfig()._asdict()
FIELDS = tuple(DEFAULT)


def widths(field):
    return DEFAULT if field == "all_default" else {**sp.ICON_MACV2SP_HARD_LIMIT, field: DEFAULT[field]}


def column_gaps(soft, hard, arrays):
    gap = 0.0
    for key, axis in arrays.items():
        if key in hard:
            s, h = (np.moveaxis(np.asarray(a[key]), axis, 0) for a in (soft, hard))
            if not (np.isfinite(s).all() and np.isfinite(h).all()):
                raise FloatingPointError(f"non-finite output in {key}")
            gap = np.maximum(gap, np.abs(s - h).reshape(s.shape[0], -1).max(axis=1) / np.abs(h).max())
    return gap


def measure(banked, fields=FIELDS + ("all_default",)):
    out = {f: {} for f in fields}
    for name, z in cp.cases(banked):
        hard = cp.evaluate(sp, z, sp.ICON_MACV2SP_HARD_LIMIT)
        for f in fields:
            soft = cp.evaluate(sp, z, widths(f))
            for group, arrays in GROUPS.items():
                gap = np.atleast_1d(column_gaps(soft, hard, arrays))
                out[f][f"{name}/{group}"] = {str(i): float(g) for i, g in enumerate(gap) if g > 0.0}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("banked", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    gaps = measure(a.banked)
    for f, per in gaps.items():
        for case, cols in per.items():
            if cols:
                worst = max(cols, key=cols.get)
                print(f"RESULT gap {f} {case}: max {cols[worst]:.3e} (column {worst}), {len(cols)} columns with a gap")
    a.out.write_text(json.dumps(gaps, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
