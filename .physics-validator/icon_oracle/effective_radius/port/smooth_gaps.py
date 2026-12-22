"""RULE 5 gaps of the smoothed ICON effective-radius port (the ICON graupel ports' method,
aes_muphys/port/smooth_gaps.py).

Per smoothing field and banked fixture: the port with that field at its default width
(others 0) vs all fields 0 (the oracle-bitwise hard form), default XLA path, x64.
Gap per column = max over the output arrays of max_k |soft - hard| /
max(max |hard| over the whole fixture array, 1e-300).  ``all_default``: every field at
its default.  Only non-zero columns stored.

    python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("reff_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
ire = cp.ire
FIELDS = tuple(ire.ICON_REFF_HARD_LIMIT)


def default_widths():
    return ire.icon_reff_widths(ire.IconReffConfig())


def one_field(field):
    return dict(ire.ICON_REFF_HARD_LIMIT, **{field: default_widths()[field]})


def cases(fdir):
    meta = json.loads((Path(fdir) / "meta.json").read_text())
    for name, m in meta.items():
        if name.startswith("e_"):   # ICON's failure paths: no output
            continue
        yield name, np.load(Path(fdir) / f"{name}.npz"), m


_SKIP = ("coef", "icoef", "mask")   # static coefficients; the mapping weight is internal


def run_raw(z, m, widths):
    res, _, _ = cp.RUNNERS[m["kind"]](z, m, widths)
    return {k: np.asarray(v, np.float64) for k, v in res.items() if k not in _SKIP}


def run(z, m, widths):
    return run_raw(z, m, dict(widths))


def column_gap(soft, hard):
    g = None
    for k in hard:
        s, h = soft[k].reshape(soft[k].shape[0], -1), hard[k].reshape(hard[k].shape[0], -1)
        if not (np.isfinite(s).all() and np.isfinite(h).all()):
            raise FloatingPointError(f"non-finite output in {k}")
        r = np.abs(s - h).max(axis=1) / max(float(np.abs(h).max()), 1e-300)
        g = r if g is None else np.maximum(g, r)
    return g


def measure(fdir, fields=FIELDS + ("all_default",)):
    out = {f: {} for f in fields}
    for name, z, m in cases(fdir):
        hard = run(z, m, ire.ICON_REFF_HARD_LIMIT)
        for f in fields:
            wd = default_widths() if f == "all_default" else one_field(f)
            g = column_gap(run(z, m, wd), hard)
            out[f][name] = {str(i): float(v) for i, v in enumerate(g) if v > 0.0}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--write")
    a = ap.parse_args()
    gaps = measure(a.fixture_dir)
    for f, per in gaps.items():
        mx = max((max(v.values()) for v in per.values() if v), default=0.0)
        nc = sum(len(v) for v in per.values())
        print(f"RESULT gap {f}: max {mx:.3e} over {nc} columns with a gap")
    for f, per in gaps.items():          # where each field's largest gap sits
        if f == "all_default" or not any(per.values()):
            continue
        name = max(per, key=lambda n: max(per[n].values(), default=0.0))
        z, m = next((zz, mm) for nn, zz, mm in cases(a.fixture_dir) if nn == name)
        hard, soft = run(z, m, ire.ICON_REFF_HARD_LIMIT), run(z, m, one_field(f))
        k = max(hard, key=lambda k: np.abs(soft[k] - hard[k]).max() / max(np.abs(hard[k]).max(), 1e-300))
        i = np.unravel_index(np.argmax(np.abs(soft[k] - hard[k])), hard[k].shape)
        ins = {n[3:]: float(z[n][i]) for n in z.files if n.startswith("in_") and z[n].shape == hard[k].shape
               and n[3:] in ("q", "qtot", "t", "rho", "ncn3d", "clc", "q1", "reff1", "q2", "reff2", "reff")}
        print(f"RESULT where {f}: {name} {k}{tuple(int(x) for x in i)} hard {float(hard[k][i]):.6g} "
              f"soft {float(soft[k][i]):.6g} max|hard| {float(np.abs(hard[k]).max()):.6g} inputs {ins}")
    if a.write:
        Path(a.write).write_text(json.dumps(gaps, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
