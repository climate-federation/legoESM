"""RULE 5 gaps of the smoothed ICON AES graupel port (the NWP port's method,
graupel_1mom/port/smooth_gaps.py, votes D17/D24).

Per smoothing field and banked graupel_run fixture: the port with that field at
its default width (others 0) vs all fields 0 (the oracle-bitwise hard form),
x64, under ICON_EXACT_XLA_FLAGS (tests/atmosphere/conftest.py).
Gap per column = max over the output arrays of
max_k |soft - hard| / max(max |hard| over the whole fixture array, 1e-300).
``all_default``: every field at its default.  Only non-zero columns stored.

    python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402

OUT_KEYS = ["t", "qv", "qc", "qi", "qr", "qs", "qg", "pflx", "prr_gsp", "pri_gsp", "prs_gsp", "prg_gsp",
            "pre_gsp"]
FIELDS = tuple(ag.ICON_AES_GRAUPEL_HARD_LIMIT)
_JIT = {}


def runner(opts, widths):
    static = dict(iv_start=opts["ivstart"] - 1, iv_end=opts["ivend"], k_start=opts["kstart"] - 1)
    key = (tuple(sorted(static.items())), tuple(sorted(widths.items())))
    if key not in _JIT:
        _JIT[key] = jax.jit(lambda f, c, dt, cia: ag.icon_aes_graupel(f, c, dt=dt, cia=cia, widths=dict(widths),
                                                                       **static))
    return _JIT[key]


def run(arrays, opts, widths):
    f = ag.AesGraupelFields(**{k: jnp.asarray(arrays[k]) for k in ag.AesGraupelFields._fields})
    out = runner(opts, widths)(f, ag.icon_aes_graupel_constants(), opts["dt"], opts["cia"])
    return {k: np.asarray(getattr(out, k)) for k in OUT_KEYS}


def default_widths():
    return ag.icon_aes_graupel_widths(ag.IconAesGraupelConfig())


def one_field(field):
    return dict(ag.ICON_AES_GRAUPEL_HARD_LIMIT, **{field: default_widths()[field]})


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
    meta = json.loads((Path(fdir) / "meta.json").read_text())
    for name, m in meta.items():
        if name.startswith(("satad", "cloud_mig")):
            continue
        z = np.load(Path(fdir) / f"{name}.npz")
        yield name, {k[3:]: z[k] for k in z.files if k.startswith("in_")}, m


def measure(fdir, fields=FIELDS + ("all_default",)):
    out = {f: {} for f in fields}
    for name, arrays, opts in cases(fdir):
        hard = run(arrays, opts, ag.ICON_AES_GRAUPEL_HARD_LIMIT)
        for f in fields:
            wd = default_widths() if f == "all_default" else one_field(f)
            g = column_gap(run(arrays, opts, wd), hard)
            out[f][name] = {str(i): float(v) for i, v in enumerate(g) if v != 0.0}
            print(f"RESULT gap {f} {name}: {len(out[f][name])} columns > 0, max {g.max():.3e}", flush=True)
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
