"""RULE 5 gaps of the smoothed ICON turbtran port (votes S1-S8, RULES.md).

    python smooth_gaps.py BANK_DIR [--write GAPS_JSON]

For each width field of ``IconTurbConfig`` (that field at its default, the others 0)
and for all fields at their defaults, the gap to the hard limit (``ICON_TURB_HARD_LIMIT``)
per banked turbtran call, output and column (vote R6): max over the column's elements of
|smooth - hard| over the output's max |hard| on that call.  Both sides run here, in the
same process and
precision, so the gap is the smoothing's alone.  Also the turbtran input mapping
compare_port.py uses.
"""
import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.turbulence import icon_turb_transfer as tt
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it

jax.config.update("jax_enable_x64", True)

TRAN_IN = ("l_pat", "l_hori", "hhl", "fr_land", "rlamh_fac", "gz0", "z0_waves", "sai", "t_g",
           "qv_s", "ps", "u", "v", "t", "qv", "qc", "epr", "tcm", "tch", "tvm", "tvh", "tfm",
           "tfh", "tfv", "tkr", "tkvm", "tkvh", "rcld", "tketens")
FIELDS = it.WIDTH_FIELDS


def turbtran_calls(bank):
    """(manifest entry, banked npz, turbtran keyword arrays) per banked turbtran call."""
    manifest = json.loads((Path(bank) / "calls" / "calls.json").read_text())
    for c in manifest["calls"]:
        if c["routine"] != "turbtran":
            continue
        d = np.load(Path(bank) / "calls" / c["file"])
        a = {k: jnp.asarray(d[f"in_{k}"]) for k in TRAN_IN}
        a["tke"] = jnp.asarray(d["in_tke"])[:, :, None]
        a["l_lake"] = jnp.asarray(d["in_l_lake"] != 0)
        a["l_sice"] = jnp.asarray(d["in_l_sice"] != 0)
        yield c, d, a


def call_fn(cfg, c):
    """turbtran with the call's static options (nprv = ntur = 0: ICON's 1 of 1)."""
    return lambda a: tt.turbtran(cfg, iini=c["iini"], dt_tke=c["dt_tke"], nprv=0, ntur=0,
                                 ltkeinp=bool(c["ltkeinp"]), igz0inp=c["igz0inp"], **a)


def run(widths, c, a):
    cfg = it.IconTurbConfig()._replace(**widths)
    return {k: np.asarray(v) for k, v in jax.jit(call_fn(cfg, c))(a)._asdict().items()}


def default_widths():
    return {k: getattr(it.IconTurbConfig(), k) for k in FIELDS}


def one_field(field):
    return dict(it.ICON_TURB_HARD_LIMIT, **{field: default_widths()[field]})


def column_gaps(soft, hard):
    """{output: per-column gap}."""
    g = {}
    for k in sorted(hard):
        s, h = soft[k].reshape(soft[k].shape[0], -1), hard[k].reshape(hard[k].shape[0], -1)
        if not np.isfinite(s).all():
            raise FloatingPointError(f"non-finite smooth output in {k}")
        g[k] = np.abs(s - h).max(axis=1) / max(float(np.abs(h).max()), 1e-300)
    return g


def measure(bank, fields=FIELDS + ("all_default",)):
    out = {f: {} for f in fields}
    for c, _, a in turbtran_calls(bank):
        hard = run(it.ICON_TURB_HARD_LIMIT, c, a)
        for f in fields:
            w = default_widths() if f == "all_default" else one_field(f)
            out[f][c["file"]] = {k: {str(i): float(v) for i, v in enumerate(g) if v > 0.0}
                                 for k, g in column_gaps(run(w, c, a), hard).items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("--write")
    a = ap.parse_args()
    gaps = measure(a.bank)
    print(json.dumps({f: {k: max((x for o in v.values() for x in o.values()), default=0.0)
                          for k, v in g.items()} for f, g in gaps.items()}, indent=1))
    if a.write:
        Path(a.write).write_text(json.dumps(gaps, indent=0, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
