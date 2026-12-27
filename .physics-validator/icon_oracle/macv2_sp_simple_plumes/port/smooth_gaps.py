"""RULE 5 gaps of the smoothed MACv2-SP port, per switch field, table, output array and column.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANKED_DIR GAPS_JSON

The port with ONE width field at its default (the others 0), and with all at their default
("all_default"), against the port with all widths 0, both with XLA's own math functions, on the banked
inputs of every table.  (With glibc's functions the port with widths 0 is ICON bitwise, compare_port.py;
with XLA's under the two flags above it differs from ICON by 6.4e-16 relative.)  Gap of a column of an output array = max |smooth - hard| in the
column / max |hard| over the whole array (an array that is zero everywhere in the hard form is
not normalised).  Arrays: those of the bank that a switch reaches; ``*_add_ssa_tau`` and
``*_add_g_ssa_tau``, the scattering moments ssa tau and g ssa tau of the mixed optics, which are what
a radiation scheme uses; ``cloud_num_fac_per_date``, cloud_num_fac with the date pair in place of the
column.  Only non-zero gaps are stored: {field: {"table/array": {column: gap}}}.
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

# {output array: its column axis}
ARRAYS = {"nwp_aod_550": 1, "nwp_dnovrn": 1, "aes_dnovrn": 1, "aes_add_x_cdnc": 0,
          "cloud_num_fac": 1, "cloud_num_fac_per_date": 0,
          **{f"{v}_wl_{o}": 1 for v in ("nwp", "aes") for o in ("aod", "ssa", "asy")},
          **{f"{v}_add_{o}": 0 for v in ("nwp", "aes") for o in ("aod", "ssa", "asy", "ssa_tau", "g_ssa_tau")}}
DEFAULT = sp.MACv2SPConfig()._asdict()
FIELDS = tuple(DEFAULT)


def widths(field):
    return DEFAULT if field == "all_default" else {**sp.ICON_MACV2SP_HARD_LIMIT, field: DEFAULT[field]}


def run(z, wd):
    """The port's outputs of one table plus the derived arrays of ARRAYS."""
    out = {k: np.asarray(v) for k, v in cp.evaluate(sp, z, wd).items()}
    out["cloud_num_fac_per_date"] = out["cloud_num_fac"]
    for v in ("nwp", "aes"):
        if f"{v}_add_aod" in out:
            tau, ssa, asy = (out[f"{v}_add_{o}"] for o in ("aod", "ssa", "asy"))
            out.update({f"{v}_add_ssa_tau": ssa * tau, f"{v}_add_g_ssa_tau": asy * ssa * tau})
    return out


def column_gaps(soft, hard, axis):
    s, h = (np.moveaxis(a, axis, 0) for a in (soft, hard))
    if not (np.isfinite(s).all() and np.isfinite(h).all()):
        raise FloatingPointError("non-finite output")
    return np.abs(s - h).reshape(s.shape[0], -1).max(axis=1) / (np.abs(h).max() or 1.0)


def measure(banked, fields=FIELDS + ("all_default",)):
    out = {f: {} for f in fields}
    for name, z in cp.cases(banked):
        hard = run(z, sp.ICON_MACV2SP_HARD_LIMIT)
        for f in fields:
            soft = run(z, widths(f))
            for key, axis in ARRAYS.items():
                if key in hard:
                    gap = column_gaps(soft[key], hard[key], axis)
                    if gap.any():
                        out[f][f"{name}/{key}"] = {str(i): float(g) for i, g in enumerate(gap) if g > 0.0}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("banked", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    gaps = measure(a.banked)
    for f, per in gaps.items():
        for case, cols in per.items():
            worst = max(cols, key=cols.get)
            print(f"RESULT gap {f} {case}: max {cols[worst]:.3e} (column {worst}), {len(cols)} columns with a gap")
    a.out.write_text(json.dumps(gaps, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
