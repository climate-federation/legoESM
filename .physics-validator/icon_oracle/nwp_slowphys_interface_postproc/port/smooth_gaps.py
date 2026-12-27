"""RULE 5 gaps of the smooth default of physics/icon_slowphys_interface.py (vote C12).

  smooth_gaps.py FIX_DIR [--write GAPS_JSON]

Per width field and banked fixture: the port with that field at its default (others 0) against all
fields 0 (the hard form, bitwise with compiled ICON: compare_port.py).  ``all_default``: every field at
its default.  Per output array and column: max over levels of |smooth - hard| / max |hard| of that array
in that fixture (an array that is 0 everywhere in the hard form is divided by 1).  Only non-zero columns
are stored: gaps[field][fixture][array][column].  The test compares them at 1e-6 relative, 1e-12 absolute.

Run with JAX_ENABLE_X64=1 and XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
(../../GAP_TABLES.md).  The table lives in tests/atmosphere/icon_slowphys_interface_smooth_gaps.json."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("slowphys_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
sp = cp.sp
DEFAULTS = sp.IconSlowphysConfig()._asdict()
FIELDS = tuple(DEFAULTS) + ("all_default",)


def config(field):
    """``field`` at its default and the others 0; ``all_default``; anything else: all 0."""
    if field == "all_default":
        return sp.IconSlowphysConfig()
    return sp.IconSlowphysConfig(**{k: v if k == field else 0.0 for k, v in DEFAULTS.items()})


def cases(fix_dir):
    """Fixtures of the entries with a switch on traced state (conv_pre has none, gwd is wms_drag's)."""
    meta = json.loads((Path(fix_dir) / "meta.json").read_text())
    for name, m in meta.items():
        if name != "constants" and m["entry"] in ("conv_post", "sso", "cldcov"):
            yield name, np.load(Path(fix_dir) / f"{name}.npz"), m


def outputs(z, m, cfg):
    if m["entry"] == "sso":
        _, du, dv = cp.port_sso(z, m, cfg)
        out = {"ddt_u_sso": du, "ddt_v_sso": dv}
    else:
        out = {"conv_post": cp.port_conv_post, "cldcov": cp.port_cldcov}[m["entry"]](z, m, cfg)._asdict()
    return {k: np.asarray(v, np.float64) for k, v in out.items()}


def column_gaps(soft, hard):
    out = {}
    for k, h in hard.items():
        s = soft[k]
        if not (np.isfinite(s).all() and np.isfinite(h).all()):
            raise FloatingPointError(f"non-finite output in {k}")
        g = np.abs(s - h).reshape(h.shape[0], -1).max(axis=1) / (np.abs(h).max() or 1.0)
        if g.any():
            out[k] = {str(i): float(v) for i, v in enumerate(g) if v > 0.0}
    return out


def measure(fix_dir, fields=FIELDS):
    gaps = {f: {} for f in fields}
    for name, z, m in cases(fix_dir):
        hard = outputs(z, m, config(None))
        for f in fields:
            g = column_gaps(outputs(z, m, config(f)), hard)
            if g:
                gaps[f][name] = g
    return gaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--write")
    a = ap.parse_args()
    gaps = measure(a.fixture_dir)
    for f, per in gaps.items():
        for name, arrays in per.items():
            print(f"  gap {f} {name}: " + "; ".join(
                f"{k} max {max(v.values()):.3e} in {len(v)} columns" for k, v in arrays.items()))
        flat = [(x, name, k, i) for name, arrays in per.items() for k, v in arrays.items() for i, x in v.items()]
        print(f"RESULT gap {f}: {len(flat)} non-zero entries, largest {max(flat) if flat else 0.0}")
    if a.write:
        Path(a.write).write_text(json.dumps(gaps, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
