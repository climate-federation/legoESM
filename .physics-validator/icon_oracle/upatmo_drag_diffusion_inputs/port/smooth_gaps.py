"""RULE 5 gaps of the smooth default of physics/icon_upatmo_drag_diffusion.py (votes S1 to S12 in RULES.md).

For each smooth field alone at its default (the others hard), and for all of them: the port against its own hard form, which is
ICON bitwise (compare_port.py).  x64, XLA's own functions, the fixed flags of tests/atmosphere/conftest.py.  One number per
result and column: the largest |smooth - hard| over the levels, divided by the column's largest |hard|.  Stored where above FLOOR.

Cases: every banked call of the three routines with a smooth form (ion drag, efficiency ramp, vapour update), except the columns
at exactly 55 km (ICON: 0/0); the composed step ``chain``; and ``probe``: SYNTHETIC columns, not oracle output, one inside the band
of every switch and of no other (PROBES), because a bank need not hit a 1 % band.

    python smooth_gaps.py BANK GAPS_JSON
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("upatmo_drag_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

FLOOR = 1.0e-11      # between the rounding differences of the two forms of the Hall term and the smallest gap of a width
ROUNDING = 1.0e-13   # what is below FLOOR must be below this too, else the script stops
DEFAULT = {k: cp.up.IconUpatmoDragConfig._field_defaults[k] for k in cp.HARD}
FIELDS = {**{k: {**cp.HARD, k: v} for k, v in DEFAULT.items()}, "all_default": DEFAULT}
SMOOTH_ENTRIES = ("iondrag", "setup", "qv_update")

FLOOR_KG_M2 = cp.up._VAPOUR_FLOOR


def ramp_call(*heights):
    return dict(kbdim=1, klev=len(heights), jcs=1, jce=1, chemheat=1, gradh=1.0, z_mc=np.array([heights]))


def vapour_call(q, change):
    """one column of layers of 1 kg/m2; ``change``: what the tendency adds in one second, as a share of ``q``"""
    q = np.array([q])
    return dict(kbdim=1, klev=q.size, jcs=1, jce=1, istart=1, iend=q.size, dt_loc=1.0, ddt_qv=q * np.array([change]),
                airmass=np.ones_like(q), qv=q)


# probe column: (width field of its switch, routine, call)
PROBES = {
    "ramp_70km": ("efficiency_ramp_width", "setup", ramp_call(70.01e3)),
    "ramp_80km": ("efficiency_ramp_width", "setup", ramp_call(79.99e3)),
    "clip": ("positive_part_rel_width", "qv_update", vapour_call([2.0e-6, 3.0e-6, 1.0e-6], [0.1, -0.995, 0.2])),
    "clip_conserving": ("positive_part_rel_width", "qv_update", vapour_call([2.0e-6, 3.0e-6, 1.0e-6], [1.4925, -0.995, 0.0])),
    "column_floor": ("limiter_rel_width", "qv_update", vapour_call([0.501 * FLOOR_KG_M2, 0.501 * FLOOR_KG_M2], [0.2, 0.1])),
}


def cases(bank):
    """``(case, label, entry, keywords)`` of every call with a gap; the entry of the composed step is None"""
    for name, m in bank.meta.items():
        if m["entry"] in SMOOTH_ENTRIES and name not in cp.fx.NOT_FINITE:
            for label, kw, _ in bank.calls(name):
                if m["entry"] != "iondrag" or kw["solvar_type"] in cp.ACTIVITY:
                    yield name, label, m["entry"], kw
    yield "chain", "", None, next(iter(bank.calls("chain")))[1]
    for site, (_, entry, kw) in PROBES.items():
        yield "probe", site, entry, kw


def results(entry, kw, smooth):
    return cp.run_chain(kw, smooth) if entry is None else cp.run(entry, kw, smooth=smooth)


def column_gap(soft, hard):
    if not (np.isfinite(soft).all() and np.isfinite(hard).all()):
        raise FloatingPointError("a value is not finite")
    levels = tuple(range(1, hard.ndim))
    peak, gap = (np.abs(x).max(axis=levels, initial=0.0) for x in (hard, soft - hard))
    if (gap[peak == 0.0] != 0.0).any():
        raise ValueError("the smooth form changes a column ICON leaves at 0")
    return gap / np.where(peak == 0.0, 1.0, peak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    gaps, top = {f: {} for f in FIELDS}, {}
    near = [np.inf, 0.0]                                                     # the gaps next to FLOOR on either side
    for name, label, entry, kw in cases(cp.Bank(a.bank)):
        hard = results(entry, kw, cp.HARD)
        for f, smooth in FIELDS.items():
            for k, soft in results(entry, kw, smooth).items():
                g = column_gap(soft, hard[k])
                near = [min(near[0], g[g > FLOOR].min(initial=np.inf)), max(near[1], g[g <= FLOOR].max(initial=0.0))]
                gaps[f].setdefault(name, {}).update({f"{label}:{k}:{i}": float(v) for i, v in enumerate(g) if v > FLOOR})
                if g.size and g.max() >= top.get((f, name), (-1.0,))[0]:
                    i = int(np.argmax(g))
                    d = np.abs(soft - hard[k])[i]
                    top[f, name] = (g[i], f"{label} {k} column {i}", d.max(), np.abs(hard[k][i]).max())
    for (f, name), (g, where, d, h) in top.items():
        print(f"RESULT {f} {name}: {len(gaps[f][name])} columns with a gap, largest {g:.3e} ({where}: change {d:.3e}, ICON's largest value {h:.3e})")
    print(f"RESULT smallest gap above the floor {FLOOR:.0e}: {near[0]:.3e}, largest one below: {near[1]:.3e}")
    if near[1] > ROUNDING:
        raise ValueError(f"a gap of {near[1]:.3e} is neither rounding nor above the floor")
    a.out.write_text(json.dumps(gaps, indent=0, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
