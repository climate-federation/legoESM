"""RULE 5 gaps of the TMX port: each width field at its default (others 0) and all
at default, against the hard limit, per banked fixture case and per column
(max over levels of |default - hard|), for the outputs downstream of every
switch (vote V13); plus the cell floor ``MAX(km_min, avg)`` alone on the oracle's
km_ic (``km_floor``, vote V26).

    JAX_ENABLE_X64=1 python smooth_gaps.py FIXTURE_DIR [--write JSON]
"""
import argparse
import importlib.util
import json
import pathlib

import jax
import numpy as np

from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx

_spec = importlib.util.spec_from_file_location("tmx_compare_port", pathlib.Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

OUTPUTS = ("km_ic", "kh_ic", "km_c", "vdiff_qv_new", "vdiff_ta_new")
DEFAULT = tmx.IconTmxConfig()
ARMS = {k: {**tmx.ICON_TMX_HARD_LIMIT, k: getattr(DEFAULT, k)} for k in tmx.TMX_WIDTH_FIELDS}
ARMS["all"] = {k: getattr(DEFAULT, k) for k in tmx.TMX_WIDTH_FIELDS}


def cases(fixdir):
    for f in sorted(p for p in pathlib.Path(fixdir).glob("*.npz") if not p.name.startswith(("probe_", "nan_"))):
        z = np.load(f)
        yield (f.stem, {k[3:]: z[k] for k in z.files if k.startswith("in_")},
               {k[4:]: z[k] for k in z.files if k.startswith("set_")})


def gaps(fixdir):
    out = {}
    for name, fx, st in cases(fixdir):
        hard_cfg = cp.config(st, "hard")
        hard = cp.run_port(fx, hard_cfg)
        out[name] = {}
        for arm, w in ARMS.items():
            sm = cp.run_port(fx, hard_cfg._replace(**w))
            out[name][arm] = {k: [float(x) for x in np.abs(np.asarray(sm[k]) - np.asarray(hard[k])).max(axis=1)]
                              for k in OUTPUTS}
        out[name]["km_floor"] = {"km_c": floor_gap(name, hard_cfg, fixdir)}
    return out


def floor_gap(name, hard_cfg, fixdir):
    """``MAX(km_min, avg)`` alone (vote V26): the cell floor at the default
    ``limiter_rel_width`` on the ORACLE's km_ic, against the oracle's km_c, per column,
    so the Louis MAX (same width field) cannot supply this gap."""
    z = np.load(pathlib.Path(fixdir) / f"{name}.npz")
    cfg = hard_cfg._replace(limiter_rel_width=DEFAULT.limiter_rel_width)
    sm = tmx.eddy_viscosity_to_cell(cfg, jax.numpy.asarray(z["out_km_ic"]))
    return [float(x) for x in np.abs(np.asarray(sm) - z["out_km_c"]).max(axis=1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir")
    ap.add_argument("--write")
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    g = gaps(a.fixdir)
    for case, arms in g.items():
        for arm, outs in arms.items():
            print(case, arm, " ".join(f"{k}={max(v):.3e}" for k, v in outs.items()))
    if a.write:
        write_gaps(a.write, g)


def write_gaps(path, g):
    """Strict JSON: a NaN / inf gap raises instead of being written (codex round 5)."""
    pathlib.Path(path).write_text(json.dumps(g, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
