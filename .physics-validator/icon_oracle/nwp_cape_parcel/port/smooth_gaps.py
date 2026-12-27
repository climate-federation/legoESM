"""RULE 5 gaps of the CAPE/CIN parcel port: smooth form against ICON's hard form, per banked column.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANKED_DIR [--arms ARM ...] [--write JSON]

|smooth - hard limit| of every output with each width field alone at its default (the others 0) and with all at default
(``all``).  The hard limit is the compiled ICON bit for bit (compare_port.py); here both forms use XLA's own functions.
Only non-zero entries are stored: ``{"gap": {arm: {case: {output: {column: gap}}}}, "flag": {arm: {case: {output:
[columns]}}}}``; a column is in ``flag`` where one form gives a missing value and the other a number.
"""
import argparse
import json
import pathlib
import time

import compare_port as port
import jax
import numpy as np
from legoesm.atmosphere.physics import icon_cape_parcel as cp

DEFAULT = {k: getattr(cp.IconCapeParcelConfig(), k) for k in cp.CAPE_PARCEL_WIDTH_FIELDS}
ARMS = {**{k: {k: v} for k, v in DEFAULT.items()}, "all": DEFAULT}
# control, not in the table: bands a million times narrower, and ICON's stop of the iteration.  What still differs from the hard
# form is an error of the smooth one or a choice that ICON leaves to round-off
NARROW = {"narrow": {k: 1e-6 * v for k, v in DEFAULT.items() if k != "newton_rel_width"}}
LABELS = ("asc_klcl", "asc_klfc")                       # level numbers: no derivative, no gap; their heights are compared
MISSING = (cp.ICON_MISSING, cp.ICON_MISSING_SNOWLMT)


def outputs(fx, widths):
    """Every output of a case by name, and the heights of the LCL and the LFC of the direct ascent."""
    if "te" not in fx:
        return {name: np.asarray(fn(*args)) for name, fn, args in port.elemental(fx, **widths)}
    out = {}
    for names, fn, args in port.routines(fx, **widths):
        if names == "free":
            cfg = port.configuration(widths, itype_satpres=int(fx["itype"]))
            a = jax.jit(lambda *x: cp.icon_parcel_ascent(*x, int(fx["kmoist"]) - 1, cfg))(*args)      # noqa: B023
            names, got = (*port.ASCENTS["free"], "asc_zlcl", "asc_zlfc"), a
        else:
            got = jax.jit(fn)(*args)
            if names in port.ASCENTS:
                names, got = port.ASCENTS[names], got[0]
        out.update({k: np.asarray(x) for k, x in zip(names, got, strict=True)})
    return {k: x for k, x in out.items() if k not in LABELS}


def by_column(soft, hard):
    """``{column: largest gap}`` and the columns where only one form is missing."""
    assert (np.isnan(soft) == np.isnan(hard)).all()
    flag = np.isin(soft, MISSING) != np.isin(hard, MISSING)
    gap = np.where(flag | np.isnan(hard), 0.0, np.abs(soft - hard)).reshape(len(hard), -1).max(axis=1)
    return {str(i): float(gap[i]) for i in np.flatnonzero(gap)}, np.flatnonzero(flag.reshape(len(hard), -1).any(axis=1)).tolist()


def gaps(directory, arms):
    table, labels = {"gap": {arm: {} for arm in arms}, "flag": {arm: {} for arm in arms}}, {}
    for name in port.CASES:
        start, fx = time.time(), port.load(directory, name)[0]
        hard = outputs(fx, {})
        labels[name] = fx.get("label", np.arange(len(next(iter(hard.values())))))
        for arm in arms:
            soft = outputs(fx, {**ARMS, **NARROW}[arm])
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
                print(f"{arm} {name} {k}: missing in one form only in {[str(labels[name][i]) for i in cols]}")
        if arm in DEFAULT:                                # the switch table of RULES.md
            for i, label in enumerate(labels["smooth_bands"]):
                g = {k: v[str(i)] for k, v in cases["smooth_bands"].items() if str(i) in v}
                g.update({k: "flag" for k, v in table["flag"][arm]["smooth_bands"].items() if i in v})
                print(f"BAND {arm} {label}: " + " ".join(f"{k}={v if v == 'flag' else format(v, '.2e')}" for k, v in g.items()))
    if a.write:
        lines = [f'  "{kind}": {{\n' + ",\n".join(
            f'   "{arm}": {{\n' + ",\n".join(f'    "{name}": {json.dumps(outs, allow_nan=False)}' for name, outs in cases.items())
            + "\n   }" for arm, cases in arms.items()) + "\n  }" for kind, arms in table.items()]
        pathlib.Path(a.write).write_text("{\n" + ",\n".join(lines) + "\n}\n")


if __name__ == "__main__":
    main()
