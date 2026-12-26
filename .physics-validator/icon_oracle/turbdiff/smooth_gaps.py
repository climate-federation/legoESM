"""RULE 5 gaps of the smoothed ICON turbtran and turbdiff ports (votes S1-S8, U1-U5,
RULES.md).

    python smooth_gaps.py BANK_DIR [--routine turbtran|turbdiff] [--write GAPS_JSON]

For each width field of ``IconTurbConfig`` (that field at its default, the others 0)
and for all fields at their defaults, the gap to the hard limit (``ICON_TURB_HARD_LIMIT``)
per banked turbtran call, output and column (vote R6): max over the column's elements of
|smooth - hard| over the output's max |hard| on that call.  Both sides run here, in the
same process and
precision, so the gap is the smoothing's alone.  Also the turbtran and turbdiff input
mappings compare_port.py uses.
"""
import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.turbulence import icon_turb_diffusion as td
from legoesm.atmosphere.physics.turbulence import icon_turb_transfer as tt
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it
from legoesm.atmosphere.physics.turbulence import icon_turb_vertdiff as tv

jax.config.update("jax_enable_x64", True)

TRAN_IN = ("l_pat", "l_hori", "hhl", "fr_land", "rlamh_fac", "gz0", "z0_waves", "sai", "t_g",
           "qv_s", "ps", "u", "v", "t", "qv", "qc", "epr", "tcm", "tch", "tvm", "tvh", "tfm",
           "tfh", "tfv", "tkr", "tkvm", "tkvh", "rcld", "tketens")
FIELDS = it.WIDTH_FIELDS
DIFF_IN = ("l_hori", "hhl", "dp0", "gz0", "l_pat", "t_g", "qv_s", "ps", "u", "v", "t", "qv",
           "qc", "prs", "rhoh", "rhon", "epr", "tvm", "tvh", "tfm", "tfh", "tkvm", "tkvh",
           "rcld", "tketens", "zvari", "trop_mask", "innertrop_mask", "edr", "len_scale")
DIFF_STEP_ONLY = ("tkred_sfc", "tkred_sfc_h", "hdef2", "hdiv", "ut_sso", "vt_sso",
                  "tket_hshr")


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


def turbdiff_calls(bank):
    """(manifest entry, banked npz, turbdiff keyword arrays) per banked turbdiff call;
    the entry carries the manifest's k1500m.  ICON's init call omits the step-only
    inputs (vote Y2)."""
    manifest = json.loads((Path(bank) / "calls" / "calls.json").read_text())
    for c in manifest["calls"]:
        if c["routine"] != "turbdiff":
            continue
        d = np.load(Path(bank) / "calls" / c["file"])
        keys = DIFF_IN + (() if c["linit"] == 1 else DIFF_STEP_ONLY)
        a = {k: jnp.asarray(d[f"in_{k}"]) for k in keys}
        a["tke"] = jnp.asarray(d["in_tke"])[:, :, None]
        yield dict(c, k1500m=manifest["k1500m"]), d, a


def vertdiff_calls(bank):
    """(manifest entry with k1500m, banked npz, vertdiff keyword arrays) per banked
    vertdiff call; ``prs`` is banked but not read on the ported path."""
    manifest = json.loads((Path(bank) / "calls" / "calls.json").read_text())
    for c in manifest["calls"]:
        if c["routine"] != "vertdiff":
            continue
        d = np.load(Path(bank) / "calls" / c["file"])
        a = {k[3:]: jnp.asarray(d[k]) for k in d.files if k.startswith("in_") and k != "in_prs"}
        yield dict(c, k1500m=manifest["k1500m"]), d, a


def vert_fn(cfg, c):
    """vertdiff with the call's static options."""
    return lambda a: tv.vertdiff(cfg, dt_var=c["dt"], k1500m=c["k1500m"],
                                 kstart_cloud=c["kstart_cloud"], **a)


def diff_fn(cfg, c):
    """turbdiff with the call's static options (nprv = ntur = 0: ICON's 1 of 1)."""
    return lambda a: td.turbdiff(cfg, iini=c["linit"], dt_var=c["dt"], k1500m=c["k1500m"],
                                 nprv=0, ntur=0, **a)


def call_fn(cfg, c):
    """turbtran with the call's static options (nprv = ntur = 0: ICON's 1 of 1)."""
    return lambda a: tt.turbtran(cfg, iini=c["iini"], dt_tke=c["dt_tke"], nprv=0, ntur=0,
                                 ltkeinp=bool(c["ltkeinp"]), igz0inp=c["igz0inp"], **a)


def defined(c, out):
    """The outputs (namedtuple) as a dict without None; on turbdiff the non-finite elements
    at indices ICON leaves undefined (the banked inputs' sentinels, passed through;
    run_oracle._undefined_ok) set to 0; finite values there are kept (vote AA4)."""
    out = {k: v for k, v in out._asdict().items() if v is not None}
    if c["routine"] != "turbdiff":
        return out
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_oracle import _undefined_ok
    return {k: jnp.where(_undefined_ok(f"out_{k}", v, c["linit"], set()) & ~jnp.isfinite(v),
                         0.0, v) for k, v in out.items()}


def run(widths, c, a):
    cfg = it.IconTurbConfig()._replace(**widths)
    fn = diff_fn if c["routine"] == "turbdiff" else call_fn
    return {k: np.asarray(v) for k, v in defined(c, jax.jit(fn(cfg, c))(a)).items()}


def default_widths():
    return {k: getattr(it.IconTurbConfig(), k) for k in FIELDS}


def one_field(field):
    return dict(it.ICON_TURB_HARD_LIMIT, **{field: default_widths()[field]})


def column_gaps(soft, hard):
    """{output: per-column gap}."""
    g = {}
    for k in sorted(hard):
        s, h = soft[k].reshape(soft[k].shape[0], -1), hard[k].reshape(hard[k].shape[0], -1)
        if not (np.isfinite(s).all() and np.isfinite(h).all()):
            raise FloatingPointError(f"non-finite output in {k}")
        g[k] = np.abs(s - h).max(axis=1) / max(float(np.abs(h).max()), 1e-300)
    return g


def measure(bank, fields=FIELDS + ("all_default",), routine="turbtran"):
    out = {f: {} for f in fields}
    calls = turbdiff_calls if routine == "turbdiff" else turbtran_calls
    for c, _, a in calls(bank):
        hard = run(it.ICON_TURB_HARD_LIMIT, c, a)
        for f in fields:
            w = default_widths() if f == "all_default" else one_field(f)
            out[f][c["file"]] = {k: {str(i): float(v) for i, v in enumerate(g) if v > 0.0}
                                 for k, g in column_gaps(run(w, c, a), hard).items()}
    if routine == "turbdiff":   # forcing-smoothed calls, all widths at their defaults
        for mode in (1, 2):
            for c, _, a in turbdiff_calls(Path(bank) / "smoothing" / f"mode{mode}"):
                opts = {"frcsmot": 0.2, "imode_frcsmot": mode}
                soft, hard = (run(dict(w, **opts), c, a) for w in (default_widths(), it.ICON_TURB_HARD_LIMIT))
                out["all_default"][f"mode{mode}/{c['file']}"] = {
                    k: {str(i): float(v) for i, v in enumerate(g) if v > 0.0}
                    for k, g in column_gaps(soft, hard).items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("--write")
    ap.add_argument("--routine", choices=("turbtran", "turbdiff"), default="turbtran")
    a = ap.parse_args()
    gaps = measure(a.bank, routine=a.routine)
    print(json.dumps({f: {k: max((x for o in v.values() for x in o.values()), default=0.0)
                          for k, v in g.items()} for f, g in gaps.items()}, indent=1))
    if a.write:
        Path(a.write).write_text(json.dumps(gaps, indent=0, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
