"""RULE 5 gaps of the smoothed ICON 2-moment port (stage S6; the graupel ports' method,
votes V80-V93 in RULES.md).

Per smoothing field and banked whole-call fixture (mcrph_dt30/dt60, mcrph_ice_dt30/dt60): the
port with that field at its default width (others 0) vs all fields 0 (the oracle-bitwise hard
form), x64, under ICON_EXACT_XLA_FLAGS (tests/atmosphere/conftest.py).
Gap per column = max over the 21 compared outputs of
max_k |soft - hard| / max(max |hard| over the whole fixture array, 1e-300).  ``all_default``:
every field at its default.  Only non-zero columns stored.

    python smooth_gaps.py FIXTURE_DIR [--write GAPS_JSON]
"""
import argparse
import functools
import json
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import _icon_2mom as m  # noqa: E402

OUT_KEYS = ["qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
            "ninact", "tk", "prec_r", "prec_i", "prec_s", "prec_g", "prec_h", "qrsflux"]
CASES = ("mcrph_dt30", "mcrph_dt60", "mcrph_ice_dt30", "mcrph_ice_dt60")
FIELDS = tuple(m.ICON_2MOM_HARD_LIMIT)
_JIT = {}


def default_widths():
    return m.icon_2mom_widths(m.Icon2momConfig())


def one_field(field):
    return dict(m.ICON_2MOM_HARD_LIMIT, **{field: default_widths()[field]})


def run(state, dt, widths):
    key = tuple(sorted(widths.items()))
    if key not in _JIT:
        _JIT[key] = jax.jit(functools.partial(m.icon_2mom, widths=dict(widths)))
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    out = _JIT[key]({k: jnp.asarray(v) for k, v in state.items()}, c, dt)
    return {k: np.asarray(out[k]) for k in out}


def column_gap(soft, hard):
    g = None
    for k in OUT_KEYS:
        s, h = soft[k].reshape(soft[k].shape[0], -1), hard[k].reshape(hard[k].shape[0], -1)
        if not np.isfinite(s).all():
            raise FloatingPointError(f"non-finite smooth output in {k}")
        r = np.abs(s - h).max(axis=1) / max(float(np.abs(h).max()), 1e-300)
        g = r if g is None else np.maximum(g, r)
    return g


def cases(fdir):
    for name in CASES:
        z = np.load(Path(fdir) / f"{name}.npz")
        yield name, {k[3:]: z[k] for k in z.files if k.startswith("in_")}, float(z["dt"])


def measure(fdir, fields=FIELDS + ("all_default",)):
    out = {f: {} for f in fields}
    for name, state, dt in cases(fdir):
        hard = run(state, dt, m.ICON_2MOM_HARD_LIMIT)
        for f in fields:
            g = column_gap(run(state, dt, default_widths() if f == "all_default" else one_field(f)), hard)
            out[f][name] = {str(i): float(v) for i, v in enumerate(g) if v != 0.0}
            print(f"RESULT gap {f} {name}: {len(out[f][name])}/{g.size} columns > 0, max {g.max():.3e} "
                  f"(column {int(g.argmax())})", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--write")
    a = ap.parse_args()
    gaps = measure(a.fixture_dir)
    if a.write:
        Path(a.write).write_text(json.dumps(gaps, indent=0, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
