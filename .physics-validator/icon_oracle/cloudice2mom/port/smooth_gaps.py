"""Measure RULE 5 gaps per fixture column on the production JAX math path."""
import argparse
import json
import runpy
from pathlib import Path

import numpy as np

COMPARE = runpy.run_path(str(Path(__file__).with_name("compare_port.py")))
OUT_KEYS, case_inputs, port, run_port = (COMPARE[k] for k in ("OUT_KEYS", "case_inputs", "port", "run_port"))


def column_gap(soft, hard):
    """Largest level difference scaled by the hard fixture maximum for each field."""
    gaps = []
    for k in OUT_KEYS:
        a, b = np.asarray(getattr(soft, k)), np.asarray(getattr(hard, k))
        assert np.isfinite(a).all() and np.isfinite(b).all(), k
        column = np.abs(a - b).reshape(a.shape[0], -1).max(axis=1)
        gaps.append(column / max(float(np.abs(b).max()), 1e-300))
    return np.max(gaps, axis=0)


def default_widths():
    return port.icon_cloudice2mom_widths(port.IconCloudice2momConfig())


def widths_for(family):
    defaults = default_widths()
    return defaults if family == "default" else dict(
        port.ICON_CLOUDICE2MOM_HARD_LIMIT, **{family: defaults[family]})


def column_water_residual(fields, out, opts):
    """Column storage change plus fall-out, in kg/m2 over the active subdomain."""
    cs, ks = slice(opts["ivstart"] - 1, opts["ivend"]), slice(opts["kstart"] - 1, None)
    layer_mass = (fields["rho"] * fields["dz"])[cs, ks]
    storage = sum(np.asarray(getattr(out, k))[cs, ks] - fields[k][cs, ks]
                  for k in ("qv", "qc", "qi", "qr", "qs"))
    discharge = opts["zdt"] * sum(np.asarray(getattr(out, k))[cs]
                                 for k in ("prr_gsp", "prs_gsp", "pri_gsp"))
    return (layer_mass * storage).sum(axis=1) + discharge, discharge


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    names = json.loads((args.fixtures / "meta.json").read_text())
    result = {}
    for name in names:
        meta, fields, _ = case_inputs(args.fixtures, name, args.input)
        hard, _ = run_port(fields, meta, port.ICON_CLOUDICE2MOM_HARD_LIMIT)
        result[name] = {}
        for family in (*default_widths(), "default"):
            out, _ = run_port(fields, meta, widths_for(family))
            gap = column_gap(out, hard)
            result[name][family] = gap.tolist()
            print(f"RESULT gap {name} {family}: {np.count_nonzero(gap)}/{gap.size} "
                  f"nonzero, max {gap.max():.10e}", flush=True)
            if family == "default":
                residual, _ = column_water_residual(fields, out, meta["opts"])
                print(f"RESULT water {name}: {max(abs(residual)):.10e} kg/m2", flush=True)
    args.out.write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
