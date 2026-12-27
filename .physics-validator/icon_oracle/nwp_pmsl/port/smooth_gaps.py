"""RULE 5 gaps of the sea level pressure port, per banked column [Pa] (vote C8).

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANKED_DIR [--write JSON]

|smooth - hard limit| with each width field alone at its default (the others 0) and with all at
default (``all``), for every pressure of every case but ``nan_probe``.  The hard limit is the
compiled ICON bit for bit (compare_port.py).  Only non-zero entries are stored, as
``{arm: {case: {pressure: {column: gap}}}}``.
"""
import argparse
import importlib.util
import json
import pathlib

import jax
import numpy as np
from legoesm.atmosphere.physics import icon_pmsl as pm

_spec = importlib.util.spec_from_file_location("pmsl_compare_port", pathlib.Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

DEFAULT = {k: getattr(pm.IconPmslConfig(), k) for k in pm.PMSL_WIDTH_FIELDS}
ARMS = {**{k: {k: v} for k, v in DEFAULT.items()}, "all": DEFAULT}


def pressures(st, args, widths):
    calls = cp.kernels(cp.settings(st, **widths))
    return {k: np.asarray(calls[k](*args[k])) for k in cp.PMSL}


def gaps(directory):
    table, labels = {arm: {} for arm in ARMS}, {}
    for name, fx, st, out in cp.cases(directory):
        if name == "nan_probe":
            continue
        labels[name] = fx["label"]
        args = cp.port_inputs(fx, out)
        hard = pressures(st, args, {})
        for arm, widths in ARMS.items():
            soft = pressures(st, args, widths)
            table[arm][name] = {}
            for k in cp.PMSL:
                gap = np.abs(soft[k] - hard[k])
                assert np.isfinite(gap).all(), (arm, name, k)
                table[arm][name][k] = {str(i): float(gap[i]) for i in np.flatnonzero(gap)}
    return table, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banked")
    ap.add_argument("--write")
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    table, labels = gaps(a.banked)
    for arm, by_case in table.items():
        for name, outs in by_case.items():
            for k, g in outs.items():
                if g:
                    i = max(g, key=g.get)
                    print(f"{arm} {name} {k}: {len(g)} columns, max {g[i]:.3e} Pa in {labels[name][int(i)]}")
    band = table["all"]["smooth_bands"]                 # the switch table of RULES.md
    for i, label in enumerate(labels["smooth_bands"]):
        kernel = str(label).split(":")[0]
        keys = [k for k in cp.PMSL if k.startswith(f"pmsl_{kernel}")] + (["pmsl_dwd"] if kernel == "ifs" else [])
        print(f"BAND {label}: " + " ".join(f"{k[5:]}={band[k].get(str(i), 0.0):.3e}" for k in keys))
    if a.write:
        pathlib.Path(a.write).write_text(json.dumps(table, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
