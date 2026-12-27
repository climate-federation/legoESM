"""RULE 5 gaps of the smooth default of radiation/icon_upatmo_heating.py (votes C10 to C17 in RULES.md).

For each smooth field alone at its default (the others hard), and for all of them: the port against its own hard form, which is
ICON bitwise (compare_port.py).  x64, XLA's own functions, the fixed flags of tests/atmosphere/conftest.py.  One number per
column: the largest |smooth - hard| over the levels, divided by the column's largest |hard|.  Stored where above FLOOR.

Cases: every banked call of the two solar routines that returns a tendency, except the zero O2 column (ICON: 0/0) and the
option calls (8 columns again and again, about level ranges and column lists); and ``probe``: SYNTHETIC columns, not oracle output,
one inside the band of every switch and outside all others (PROBES), because a bank need not hit a 1 % band.
icon_no_heating and the flux functions have no switch.

    python smooth_gaps.py BANK GAPS_JSON
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("upatmo_rad_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

FLOOR = 1.0e-11      # rounding differences of the continuum's two forms stay below 8e-13, the smallest other gap is 1.2e-10
DEFAULT = {k: cp.iu.IconUpatmoHeatingConfig._field_defaults[k] for k in cp.HARD}
FIELDS = {**{k: {**cp.HARD, k: v} for k, v in DEFAULT.items()}, "all_default": DEFAULT}

# probe column: (routine, width field of its switch, what differs from BASE); ``listed``: the caller names the column
BASE = dict(pressure=0.1, cos_zenith=0.5, column=5.0e14)
PROBES = {
    "efficiency_1Pa": ("srbc", "comparison_rel_width", dict(pressure=1.01)),
    "efficiency_0.01Pa": ("srbc", "comparison_rel_width", dict(pressure=0.0101)),
    "bands_1e18": ("srbc", "comparison_rel_width", dict(column=0.505e18)),
    "mu0_floor": ("srbc", "limiter_rel_width", dict(cos_zenith=1.002e-10, column=1.0e9, listed=1)),
    "sunrise_srbc": ("srbc", "cos_zenith_width", dict(cos_zenith=4.0e-4, column=1.0e12)),
    "sunrise_euv": ("euv", "cos_zenith_width", dict(cos_zenith=4.0e-4, column=1.0e15)),
}


def probe(site):
    """``(entry, keywords of the ICON call, distance and seconds)`` of one probe column of one level"""
    entry, _, change = PROBES[site]
    v = {**BASE, "listed": 0, **change}
    kw = dict(kbdim=1, klev=1, jcs=1, jce=1, has_idx=v["listed"], has_nsun=0, has_start=0, has_end=0, solvar_type=1, solvar_data=2,
              solcyc_type=1, idx=np.array([1]), prmu0=np.array([v["cos_zenith"]]), ppf=np.array([[v["pressure"]]]),
              cp=np.array([[1100.0]]), **{k: np.array([[26.0]]) for k in ("am", "amu")},
              **{k: np.array([[x]]) for k, x in dict(zo2=0.15, zn2=0.6, zo=0.25).items()},
              **{k: np.array([[v["column"]]]) for k in ("tto2", "ttn2", "ttox")})
    return entry, kw, dict(dist_sun=[1.0], seconds=[0.0])


def cases(bank):
    """``(case, label, entry, keywords, distance and seconds)`` of every call with a gap"""
    for name, m in bank.meta.items():
        if m["entry"] in ("srbc", "euv") and name not in cp.fx.NOT_FINITE and not name.endswith("_options"):
            for label, kw, port, _ in bank.calls(name):
                if not cp.invalid_solar(m["entry"], kw):
                    yield name, label, m["entry"], kw, port
    for site in PROBES:
        yield ("probe", site, *probe(site))


def column_gap(soft, hard):
    if not (np.isfinite(soft).all() and np.isfinite(hard).all()):
        raise FloatingPointError("a value is not finite")
    peak = np.abs(hard).max(axis=1)
    gap = np.abs(soft - hard).max(axis=1)
    if (gap[peak == 0.0] != 0.0).any():
        raise ValueError("the smooth form heats a column ICON leaves at 0")
    return gap / np.where(peak == 0.0, 1.0, peak)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    gaps, largest = {f: {} for f in FIELDS}, {}
    near = [np.inf, 0.0]                                                     # the gaps next to FLOOR on either side
    for name, label, entry, kw, port in cases(cp.Bank(a.bank)):
        hard = cp.run(entry, kw, port)
        for f, smooth in FIELDS.items():
            soft = cp.run(entry, kw, port, smooth=smooth)
            g = column_gap(soft, hard)
            near = [min(near[0], g[g > FLOOR].min(initial=np.inf)), max(near[1], g[g <= FLOOR].max(initial=0.0))]
            gaps[f].setdefault(name, {}).update({f"{label}:{i}": float(v) for i, v in enumerate(g) if v > FLOOR})
            d = np.abs(soft - hard)
            i = np.unravel_index(np.argmax(d), d.shape)
            if d[i] > largest.get((f, name), (-1.0,))[0]:
                largest[f, name] = (d[i], label, i, hard[i])
    for (f, name), (d, label, i, h) in largest.items():
        g = gaps[f][name]
        top = max(g, key=g.get, default=None)
        print(f"RESULT {f} {name}: {len(g)} columns with a gap, largest {g.get(top, 0.0):.3e} ({top}); largest change {d * 86400.0:.3e} K/day "
              f"where ICON has {h * 86400.0:.3e} ({label} column {i[0]} level {i[1]})")
    print(f"RESULT smallest gap above the floor {FLOOR:.0e}: {near[0]:.3e}, largest one below: {near[1]:.3e}")
    a.out.write_text(json.dumps(gaps, indent=0, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
