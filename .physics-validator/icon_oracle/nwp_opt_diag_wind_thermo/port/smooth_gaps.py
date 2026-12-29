"""RULE 5 gaps of the wind, thermodynamic and convection diagnostics: smooth form against ICON's hard form, per banked column.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANKED_DIR [--arms ARM ...] [--write JSON]

|smooth - hard limit| of every output with each width field alone at its default (the others 0) and with all at default
(``all``); the largest over the settings of an output.  The hard limit is the compiled ICON bit for bit (compare_port.py);
here both forms use XLA's own functions.  Only gaps above FLOOR (round-off) are stored: ``{"gap": {arm: {case: {output: {column: gap}}}},
"flag": {arm: {case: {output: [columns]}}}}``; a column is in ``flag`` where one form gives a number and the other none (NaN, or no
inversion).
"""
import argparse
import json
import pathlib
import time

import compare_port as port
import jax
import numpy as np
from legoesm.atmosphere.physics import icon_wind_thermo_diagnostics as wt

DEFAULT = {k: getattr(wt.IconWindThermoDiagConfig(), k) for k in wt.WIND_THERMO_DIAG_WIDTH_FIELDS}
ARMS = {**{k: {k: v} for k, v in DEFAULT.items()}, "all": DEFAULT}
# control, not in the table: bands a million times narrower.  What still differs from the hard form is an error of the smooth one
FLOOR = 1e-12                                           # the absolute tolerance of icon_gaps.check
NARROW = {"narrow": {k: 1e-6 * v for k, v in DEFAULT.items()}}


def by_column(soft, hard):
    """``{column: largest gap}`` and the columns where only one form has a number."""
    soft, hard = (np.asarray(x, dtype=float).reshape(len(hard), -1) for x in (soft, hard))
    none_soft, none_hard = (np.isnan(x) | (x == wt.NO_INVERSION) for x in (soft, hard))
    gap = np.where(none_soft | none_hard, 0.0, np.abs(soft - hard)).max(axis=1)
    return {str(i): float(gap[i]) for i in np.flatnonzero(gap > FLOOR)}, np.flatnonzero((none_soft != none_hard).any(axis=1)).tolist()


def gaps(directory, arms):
    table, labels = {"gap": {arm: {} for arm in arms}, "flag": {arm: {} for arm in arms}}, {}
    for name in port.CASES:
        start, fx = time.time(), port.load(directory, name)[0]
        hard, labels[name] = port.port_arrays(fx, True), fx["label"]
        for arm in arms:
            soft = port.port_arrays(fx, True, **{**ARMS, **NARROW}[arm])
            both = {k: by_column(soft[k], hard[k]) for k in hard}
            table["gap"][arm][name] = {k: v[0] for k, v in both.items() if v[0]}
            table["flag"][arm][name] = {k: v[1] for k, v in both.items() if v[1]}
        print(f"{name}: [{time.time() - start:.0f} s]", flush=True)
    return table, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banked")
    ap.add_argument("--arms", nargs="+", choices=[*ARMS, *NARROW], default=list(ARMS))
    ap.add_argument("--write")
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    table, labels = gaps(a.banked, a.arms)
    for arm, cases in table["gap"].items():
        for name, outs in cases.items():
            for k, g in outs.items():
                i = max(g, key=g.get)
                print(f"{arm} {name} {k}: {len(g)} columns, max {g[i]:.3e} in {labels[name][int(i)]}")
            for k, cols in table["flag"][arm][name].items():
                print(f"{arm} {name} {k}: a number in one form only in {[str(labels[name][i]) for i in cols]}")
        for i, label in enumerate(labels["smooth_bands"]):    # the switch table of RULES.md
            g = " ".join(f"{k}={v[str(i)]:.2e}" for k, v in cases["smooth_bands"].items() if str(i) in v)
            if g:
                print(f"BAND {arm} {label}: {g}")
    if a.write:
        lines = [f'  "{kind}": {{\n' + ",\n".join(
            f'   "{arm}": {{\n' + ",\n".join(f'    "{name}": {json.dumps(outs, allow_nan=False)}' for name, outs in cases.items())
            + "\n   }" for arm, cases in arms.items()) + "\n  }" for kind, arms in table.items()]
        pathlib.Path(a.write).write_text("{\n" + ",\n".join(lines) + "\n}\n")


if __name__ == "__main__":
    main()
