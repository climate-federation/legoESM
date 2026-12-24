"""RULE 5 gaps of the smoothed ICON graupel port (votes D17, port/RULES.md).

For each smoothing field of ``IconGraupelConfig`` and each banked synthetic
fixture: run the port with that field at its default width and every other
field at 0 (hard), and with all fields at 0 (the oracle-bitwise hard form),
both x64 under ICON_EXACT_XLA_FLAGS (tests/atmosphere/conftest.py).
Gap per fixture column = max over the
OUT/INOUT arrays of max_k |soft - hard| / max(max |hard| over the whole
fixture array, 1e-300) (vote D24).  ``all_default`` (vote D25, recorded, not
asserted per column): every field at its default.

    python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON

Only columns with a non-zero gap are stored ({column: gap}).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_graupel as ig  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_port import OUT_KEYS, config_of  # noqa: E402

FIELDS = tuple(ig.ICON_GRAUPEL_HARD_LIMIT)
_JIT = {}


def static_of(init, opts):
    return dict(iv_start=opts["ivstart"] - 1, iv_end=opts["ivend"], k_start=opts["kstart"] - 1,
                use3dcdnc=bool(opts["use3dcdnc"]), l_cv=bool(opts["l_cv"]),
                ldass_lhn=bool(opts["ldass_lhn"]), ldiag_ttend=bool(opts["ldiag_ttend"]),
                ldiag_qtend=bool(opts["ldiag_qtend"]), ithermo_water=int(opts["ithermo_water"]),
                lvariable_rain_n0=bool(init["lvariable_rain_n0"]))


def runner(static, widths):
    """Cached jitted ``icon_graupel`` for one static configuration."""
    key = (tuple(sorted(static.items())), tuple(sorted(widths.items())))
    if key not in _JIT:
        _JIT[key] = jax.jit(lambda f, c, zdt, qi0, qc0: ig.icon_graupel(
            f, c, zdt=zdt, qi0=qi0, qc0=qc0, widths=dict(widths), **static))
    return _JIT[key]


def run(arrays, init, opts, widths):
    coefs = ig.icon_graupel_coefficients(config_of(init))
    fields = ig.IconGraupelFields(**{k: jnp.asarray(arrays[k]) for k in ig.IconGraupelFields._fields})
    out = runner(static_of(init, opts), widths)(fields, coefs, opts["zdt"], opts["qi0"], opts["qc0"])
    return {k: np.asarray(getattr(out, k)) for k in OUT_KEYS}


def default_widths():
    return ig.icon_graupel_widths(ig.IconGraupelConfig())


def one_field(field):
    """``field`` at its default width, every other field hard."""
    return dict(ig.ICON_GRAUPEL_HARD_LIMIT, **{field: default_widths()[field]})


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
        if "satad" in m or name == "icon_input_graupel_2":
            continue
        z = np.load(Path(fdir) / f"{name}.npz")
        yield name, {k[3:]: z[k] for k in z.files if k.startswith("in_")}, m["init"], m["opts"]


def measure(fdir, fields=FIELDS + ("all_default",)):
    out = {f: {} for f in fields}
    for name, arrays, init, opts in cases(fdir):
        hard = run(arrays, init, opts, ig.ICON_GRAUPEL_HARD_LIMIT)
        for f in fields:
            wd = default_widths() if f == "all_default" else one_field(f)
            g = column_gap(run(arrays, init, opts, wd), hard)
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
