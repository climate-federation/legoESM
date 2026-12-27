"""RULE 5 gaps of the nwp_util_phys port: the smooth default against the hard limit (bitwise ICON on the
same fixtures, compare_port.py), per banked file, output and column (max over levels and tracers).

    python smooth_gaps.py FIXTURE_DIR OUT.json      (XLA flags of tests/atmosphere/conftest.py, x64)

``{file: {arm: {output: {column: gap}}}}``, non-zero gaps only.  Arm "all" = every width at its default;
the band_* files (columns inside the bands) also carry one arm per width field with the others at 0.
Integer level indices have no gap: the inversion files compare the level WEIGHTS (hard = one-hot).
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location("nwp_util_phys_compare_port",
                                               pathlib.Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
nup = cp.nup

DEFAULT = nup.IconNwpUtilPhysConfig()
FIELDS = tuple(nup.ICON_NWP_UTIL_PHYS_HARD_LIMIT)


def arms(name):
    out = {"all": DEFAULT}
    if name.startswith("band_"):
        out.update({f: cp.HARD._replace(**{f: getattr(DEFAULT, f)}) for f in FIELDS})
    return out


def outputs(name, fx, st, cfg):
    kind = name.removeprefix("band_")
    if kind.startswith("inversion"):
        a, out = {k: cp.jnp.asarray(v) for k, v in fx.items()}, {}
        for t in np.atleast_1d(st["jktop"]):
            w = nup.inversion_level_weights(cfg, **a, jktop=int(t), jkbot=int(st["jkbot"]))
            out.update({f"jktop{t}_w_inversion": w[0], f"jktop{t}_w_ent_zone": w[1]})
        return out
    if kind == "humidity":                                 # rel_hum itself has no switch
        a = [cp.jnp.asarray(fx[k]) for k in ("temp", "qv", "exner")]
        return {f"{k}_satpres{i}": nup.rel_hum_ifs(cfg._replace(itype_satpres=i), *a, clip=b)
                for i in ((1,) if "switch" in st else (1, 2)) for k, b in (("rh_ifs", False), ("rh_ifs_clip", True))}
    out = {k: v for k, (v, _) in cp.port_outputs(name, fx, st, cfg).items()}
    if kind.startswith("phytend"):                         # kg/kg and 1/kg must not share one maximum
        tr, m = out.pop("tracer"), int(st["iqm_max"])
        bins = [int(i) - 1 for i in st["iqbin"] if i]
        num = [i for i in range(m, tr.shape[2]) if i not in bins]
        out.update(tracer_mass=tr[..., np.array([*range(m), *bins])], tracer_number=tr[..., np.array(num, dtype=int)])
    return out


def gaps(fixdir):
    table = {}
    for name, (fx, st, _) in cp.files(fixdir).items():
        if name in ("virtual_temp", "swdir"):              # not ported / no switch
            continue
        hard = outputs(name, fx, st, cp.HARD)
        table[name] = {}
        for arm, cfg in arms(name).items():
            table[name][arm] = {}
            for k, v in outputs(name, fx, st, cfg).items():
                d = np.abs(np.asarray(v) - np.asarray(hard[k]))
                d = d.reshape(d.shape[0], -1).max(axis=1, initial=0.0)
                table[name][arm][k] = {str(i): float(d[i]) for i in np.flatnonzero(d != 0.0)}      # NaN is kept
    return table


def main():
    g = gaps(sys.argv[1])
    for name, by_arm in g.items():
        for arm, out in by_arm.items():
            print(name, arm, " ".join(f"{k}: {len(v)} columns, max {max(v.values()):.3e};" for k, v in out.items() if v)
                  or "no gap")
    pathlib.Path(sys.argv[2]).write_text(json.dumps(g, indent=0, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
