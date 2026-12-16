"""RULE 5 gaps of the smoothed ICON cloud-cover port (the ICON graupel ports' method,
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
_spec = importlib.util.spec_from_file_location("cldcov_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
icc = cp.icc
FIELDS = tuple(icc.ICON_CLOUD_COVER_HARD_LIMIT)


def default_widths():
    return icc.icon_cloud_cover_widths(icc.IconCloudCoverConfig())


def one_field(field):
    return dict(icc.ICON_CLOUD_COVER_HARD_LIMIT, **{field: default_widths()[field]})


def cases(fdir):
    meta = json.loads((Path(fdir) / "meta.json").read_text())
    for name, m in meta.items():
        yield name, np.load(Path(fdir) / f"{name}.npz"), m


def run(z, m, widths):
    res, _, _ = cp.RUNNERS[m["kind"]](z, m, dict(widths))
    return {k: np.asarray(v, np.float64) for k, v in res.items()}


def column_gap(soft, hard):
    g = None
    for k in hard:
        s, h = soft[k].reshape(soft[k].shape[0], -1), hard[k].reshape(hard[k].shape[0], -1)
        if not np.isfinite(s).all():
            raise FloatingPointError(f"non-finite smooth output in {k}")
        r = np.abs(s - h).max(axis=1) / max(float(np.abs(h).max()), 1e-300)
        g = r if g is None else np.maximum(g, r)
    return g


def measure(fdir, fields=FIELDS + ("all_default",)):
    out = {f: {} for f in fields}
    for name, z, m in cases(fdir):
        hard = run(z, m, icc.ICON_CLOUD_COVER_HARD_LIMIT)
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
    if a.write:
        Path(a.write).write_text(json.dumps(gaps, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
