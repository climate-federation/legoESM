"""RULE 5 gaps of the TMX port: each width field at its default (others 0) and all
at default, against the hard limit, per banked fixture case and per column
(max over levels of |default - hard|), for the outputs downstream of every
switch (vote V13).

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
    for f in sorted(p for p in pathlib.Path(fixdir).glob("*.npz") if not p.name.startswith("probe_")):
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
    return out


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
        pathlib.Path(a.write).write_text(json.dumps(g, indent=1) + "\n")


if __name__ == "__main__":
    main()
