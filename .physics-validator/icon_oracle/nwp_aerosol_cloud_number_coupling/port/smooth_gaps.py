"""RULE 5 gaps of the smoothed ICON aerosol / cloud-droplet-number port (the ICON ports' method,
effective_radius/port/smooth_gaps.py).

Per width field and banked fixture: the port with that field at its default (others 0) vs all fields
0 (the oracle-bitwise hard form); ``all_default``: every field at its default.  Gap per column (per
point for the element-wise routines) = max over the output arrays of max_k |smooth - hard| /
max(max |hard| over the whole fixture array, 1e-300).  Only non-zero gaps are stored.  The tests run it
under the XLA flags of tests/atmosphere/conftest.py (``icon_gaps``), JAX's own exp / log, x64:

    XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \\
        python smooth_gaps.py FIXTURE_DIR OUT_JSON

Not measured: the tables (constant data, always the hard lookup, vote C4) and aerosol_prepare_inas_dust
(not ported).  demott / dust are icon_effective_radius.py's own smooth forms at the same widths.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("aerosol_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
acn = cp.acn
HARD = acn.ICON_AEROSOL_CLOUD_NUMBER_HARD_LIMIT
FIELDS = tuple(HARD)
NOT_MEASURED = {"lookupcreate", "create2d", "inas_dust"}


def widths_of(field):
    """The default widths of ``field`` alone, or of every field (``all_default``)."""
    d = acn.icon_aerosol_cloud_number_widths()
    return d if field == "all_default" else dict(HARD, **{field: d[field]})


def cases(fdir):
    meta = json.loads((Path(fdir) / "meta.json").read_text())
    for name, m in meta.items():
        if m["entry"] not in NOT_MEASURED:
            z = np.load(Path(fdir) / f"{name}.npz")
            yield name, {k[3:]: z[k] for k in z.files if k.startswith("in_") and z[k].ndim}, m


def run(name, arrays, m, widths, c, tabs):
    a = {k: cp.jnp.asarray(v) for k, v in arrays.items()}
    return {k: np.asarray(v, np.float64)
            for k, v in cp.RUNNERS[m["entry"]](name, a, m["scalars"], c, tabs, widths).items()}


def column_gap(soft, hard):
    g = 0.0
    for k, h in hard.items():
        if not (np.isfinite(soft[k]).all() and np.isfinite(h).all()):
            raise FloatingPointError(f"non-finite output in {k}")
        d = np.abs(soft[k] - h).reshape(h.shape[0], -1).max(axis=1)
        g = np.maximum(g, d / max(float(np.abs(h).max()), 1e-300))
    return g


def measure(fdir, fields=FIELDS + ("all_default",)):
    c = acn.icon_aerosol_cloud_number_constants()
    tabs = acn.icon_lookupcreate_segalkhain(c)
    out = {f: {} for f in fields}
    for name, arrays, m in cases(fdir):
        hard = run(name, arrays, m, HARD, c, tabs)
        for f in fields:
            g = column_gap(run(name, arrays, m, widths_of(f), c, tabs), hard)
            out[f][name] = {str(i): float(v) for i, v in enumerate(g) if v > 0.0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("out_json")
    a = ap.parse_args()
    gaps = measure(a.fixture_dir)
    for f, per in gaps.items():
        print(f"RESULT gap {f}: max {max((v for g in per.values() for v in g.values()), default=0.0):.3e} over "
              f"{sum(map(len, per.values()))} columns with a gap; largest per fixture "
              + json.dumps({n: float(f"{max(g.values()):.3e}") for n, g in per.items() if g}))
    Path(a.out_json).write_text(json.dumps(gaps, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
