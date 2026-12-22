"""Bank per-column RULE 5 gaps on the production JAX math path."""
import argparse
import json
from pathlib import Path
import runpy

import numpy as np

COMPARE = runpy.run_path(str(Path(__file__).with_name("compare_port.py")))
OUT_KEYS, port, read_case, run_port = (COMPARE[k] for k in ("OUT_KEYS", "port", "read_case", "run_port"))
DEFAULTS = port.icon_kessler_widths(port.KesslerConfig())
FAMILIES = tuple(k for k, v in DEFAULTS.items() if v != 0.0)


def column_gap(out, reference, normalizer):
    """Max absolute difference across levels/fields, scaled by each oracle field max with a 1e-12 scale floor."""
    gaps = []
    for key in OUT_KEYS:
        a, b = out[key], reference[key]
        assert np.isfinite(a).all() and np.isfinite(b).all(), key
        per_column = np.abs(a - b).reshape(a.shape[0], -1).max(axis=1)
        gaps.append(per_column / max(np.abs(normalizer[key]).max(), 1.0e-12))
    return np.max(gaps, axis=0)


def column_water_residual(inputs, out, dt):
    """Storage increase plus rain discharge, in kg/m² per step."""
    storage = sum(out[k] - inputs[k] for k in ("qv", "qc", "qr"))
    return np.sum(inputs["rho"] * inputs["dz"] * storage, axis=1) + dt * out["prr_gsp"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    meta = json.loads((args.fixtures / "meta.json").read_text())
    rows = json.loads(args.out.read_text()) if args.case and args.out.exists() else {}
    for name in args.case or meta:
        case = meta[name]
        arrays, oracle, _ = read_case(args.fixtures, name, case)
        _, default = run_port(arrays, case, DEFAULTS)
        gaps = {"default": column_gap(default, oracle, oracle)}
        for family in FAMILIES:
            _, disabled = run_port(arrays, case, dict(DEFAULTS, **{family: 0.0}))
            gaps[family] = column_gap(default, disabled, oracle)
        rows[name] = {k: v.tolist() for k, v in gaps.items()}
        for family, gap in gaps.items():
            print(f"RESULT gap {name} {family}: {np.count_nonzero(gap)}/{gap.size} "
                  f"nonzero, max {gap.max():.10e}", flush=True)
        dt = case["opts"]["zdt"]
        residual = np.max(np.abs(column_water_residual(arrays, default, dt)))
        hard_residual = np.max(np.abs(column_water_residual(arrays, oracle, dt)))
        print(f"RESULT water {name}: default {residual:.10e}, ICON {hard_residual:.10e} kg/m2", flush=True)
    args.out.write_text(json.dumps(rows, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
