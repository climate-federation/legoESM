"""How far the smooth default of the TKESV port is from ICON's hard form, on the banked inputs (RULES.md, "Switches").

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py [--sites K/N] OUT.json

Default: {arm: {call: {output: {column: gap}}}}.  gap = largest |smooth - hard| over the levels of the column, relative
to the column's largest |hard| (to the call's if the column is all 0, absolute if the call is); gaps up to 1e-12 are
left out.  The arms are each width field alone at its default (the others 0) on ``BASE``, and all of them on every
call.  Both sides are the port, in one process, with XLA's own exp / log / pow.

--sites K/N: every switch site by itself (part K of N): {site: {"gap": the largest one with only this site smooth, "at":
[call, output, column], "derivative": largest change of the directional derivative of the default form when this site is
made hard, relative to the largest derivative of that output and column}}.  A site is one call of a switch helper in
icon_tkesv.py, named by its function and source text.
"""
import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_port as cp  # noqa: E402

tk = cp.tk
BANK = cp.HERE.parent / "banked"
META = json.loads((BANK / "meta.json").read_text())
HARD = tk.ICON_TKESV_HARD_LIMIT
DEFAULT = {k: tk.IconTkesvConfig._field_defaults[k] for k in tk.WIDTH_FIELDS}
BASE = ("init", "init_ri", "init_aligned", "step_01", "step_02", "step_30", "sweep", "edge")
FLOOR = 1.0e-12
# helpers a switch passes through: the site is the line that calls them
ATOMS = {"_max", "_min", "_floored", "_theta_v_variance", "_cleared", "switches"}


def column_gaps(soft, hard):
    """{output: gap per column}"""
    out = {}
    for k, h in hard._asdict().items():
        s, h = np.asarray(getattr(soft, k)), np.asarray(h)
        if not (np.isfinite(s).all() and np.isfinite(h).all()):
            raise FloatingPointError(f"{k}: non-finite value")
        size = np.abs(h).max(axis=1)
        out[k] = np.abs(s - h).max(axis=1) / np.where(size > 0.0, size, np.abs(h).max() or 1.0)
    return out


def measure():
    arms = {k: dict(HARD, **{k: DEFAULT[k]}) for k in DEFAULT}
    table = {arm: {} for arm in (*arms, "all")}
    for name in META:
        a = cp.inputs(BANK, META, name)
        hard = cp.call(META, name, a)
        for arm, widths in {**(arms if name in BASE else {}), "all": DEFAULT}.items():
            gaps = column_gaps(cp.call(META, name, a, widths), hard)
            table[arm][name] = {k: {str(i): float(f"{v:.9g}") for i, v in enumerate(g) if v > FLOOR}
                                for k, g in gaps.items() if (g > FLOOR).any()}
    return table


# ---- one site at a time
def call_site():
    f = sys._getframe(2)
    while f.f_code.co_filename != tk.__file__ or f.f_code.co_name in ATOMS:
        f = f.f_back
    line, end_line, col, end_col = list(f.f_code.co_positions())[f.f_lasti // 2]
    text = Path(tk.__file__).read_text().splitlines()[line - 1:end_line]
    text[-1] = text[-1][:end_col]
    text[0] = text[0][col:]
    return f"{f.f_code.co_name}: {' '.join(' '.join(text).split())}"


class SiteWidths(dict):
    """The widths ``special`` at one site, ``base`` everywhere else; ``seen`` collects every site that asks."""

    def __init__(self, base, special=None, site=None, seen=None):
        super().__init__(base)
        self.special, self.site, self.seen = special, site, seen

    def __getitem__(self, field):
        here = call_site()
        if self.seen is not None:
            self.seen.setdefault(here, field)
        return self.special[field] if here == self.site else super().__getitem__(field)


def with_sites(name, *site_args, tangent=False):
    """the port's result (or its directional derivative) with these SiteWidths"""
    def switches(cfg):
        sw = tk.Switches(DEFAULT)
        sw.w = SiteWidths(*site_args)
        return sw

    a, o = cp.inputs(BANK, META, name), META[name]["opts"]
    if name == "edge":                                           # 12 columns twice: one compilation for all calls
        a = {k: np.tile(v, (2, *[1] * (v.ndim - 1))) for k, v in a.items()}
    if META[name]["kind"] == "init":
        a["tke_sfc"] = a.pop("tke")[:, -1]
    a = {k: jnp.asarray(v) for k, v in a.items()}
    key = (META[name]["kind"], str(site_args[:3]), tangent)
    if key not in with_sites.cache:
        if key[0] == "step":
            def fn(a):
                return tk.turb_tkesv(cp.config(o), kstart_moist=o["kstart_moist"], ltmpcor=bool(o["ltmpcor"]),
                                     dt=o["dt"], **a)
        else:
            def fn(a):
                return tk.init_turb_tkesv(cp.config(o), **a)
        rng = np.random.default_rng(0)

        def derivative(a, u):
            return jax.jvp(fn, (a,), ({k: a[k] * u[k] for k in a},))[1]
        us = {k: jnp.asarray(rng.standard_normal(v.shape)) for k, v in a.items()}
        with_sites.cache[key] = jax.jit((lambda a: derivative(a, us)) if tangent else fn)
    old, tk.switches = tk.switches, switches
    try:
        return with_sites.cache[key](a)
    finally:
        tk.switches = old


with_sites.cache = {}


def sites(part):
    k, n = map(int, part.split("/"))
    seen = {}
    for name in ("init", "step_02"):
        with_sites(name, HARD, None, f"list {name}", seen)
    hard = {name: with_sites(name, HARD) for name in BASE}
    slope = {name: with_sites(name, DEFAULT, tangent=True) for name in BASE}
    table = {}
    for i, site in enumerate(seen):
        if i % n != k % n:
            continue
        best, change = (0.0, None), 0.0
        for name in BASE:
            for out, g in column_gaps(with_sites(name, HARD, DEFAULT, site), hard[name]).items():
                if g.max() > best[0]:
                    best = float(f"{g.max():.9g}"), [name, out, int(g.argmax())]
            t = with_sites(name, DEFAULT, HARD, site, tangent=True)
            for out, x in slope[name]._asdict().items():
                x, y = np.asarray(x), np.asarray(getattr(t, out))
                d, size = np.abs(x - y).max(axis=1), np.abs(x).max(axis=1)
                d = np.where(np.isfinite(d), d, np.inf)[size > 0.0]
                change = max(change, float((d / size[size > 0.0]).max(initial=0.0)))
        table[site] = {"field": seen[site], "gap": best[0], "at": best[1], "derivative": float(f"{change:.3g}")}
        print(f"SITE gap {best[0]:.3e} at {best[1]} derivative {change:.2e} [{seen[site]}] {site}", flush=True)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", metavar="K/N")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    table = sites(a.sites) if a.sites else measure()
    a.out.write_text(json.dumps(table, indent=0, sort_keys=True, allow_nan=False) + "\n")
    if not a.sites:
        for arm, calls in table.items():
            worst = {}
            for name, outs in calls.items():
                for k, cols in outs.items():
                    for i, v in cols.items():
                        if v > worst.get(k, (0.0,))[0]:
                            worst[k] = v, name, i
            print(f"RESULT {arm}: " + ", ".join(f"{k} {v:.2e} ({n} {i})" for k, (v, n, i) in sorted(worst.items())))
    print(f"RESULT table written: {len(table)} rows, {a.out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
