"""How far the smooth default of the TKESV port is from ICON's hard form, on the banked inputs (RULES.md, "Switches").

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py [--sites | --record] OUT.json

Default: {arm: {call: {output: {column: gap}}}}.  gap = largest |smooth - hard| over the levels of the column, relative
to the column's largest |hard| (to the call's if the column is all 0, absolute if the call is); gaps up to 1e-12 are
left out.  The arms are each width field alone at its default (the others 0) on ``BASE``, and all of them on every
call.  Both sides are the port, in one process, with XLA's own exp / log / pow; the hard form is bitwise with ICON on
these inputs (compare_port.py).

--sites: every switch site by itself, {site: {"field", "gap", "at": [column, output]}}: the largest gap, as above, with
only this site smooth, and where.  A site is one call of a switch helper in icon_tkesv.py, named by its function and
source text.  Inputs: the columns of ``BASE`` and those of ``planted``, variations of banked columns that put into
their band the switches the bank does not reach.

--record: both, {"arms": .., "sites": ..}, as stored in tests/atmosphere/icon_tkesv_smooth_gaps.json.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

# not `import compare_port`: other schemes have a file of that name, and one test session imports several
_spec = importlib.util.spec_from_file_location("tkesv_compare_port", Path(__file__).resolve().with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
tk = cp.tk
BANK = cp.HERE.parent / "banked"
META = json.loads((BANK / "meta.json").read_text())
HARD = tk.ICON_TKESV_HARD_LIMIT
DEFAULT = {k: tk.IconTkesvConfig._field_defaults[k] for k in tk.WIDTH_FIELDS}
BASE = {"init": ("init", "init_ri", "init_aligned"), "step": ("step_01", "step_02", "step_30", "sweep", "edge")}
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
        single = arms if name in BASE[META[name]["kind"]] else {}
        for arm, widths in {**single, "all": DEFAULT}.items():
            gaps = column_gaps(cp.call(META, name, a, widths), hard)
            table[arm][name] = {k: {str(i): float(f"{v:.9g}") for i, v in enumerate(g) if v > FLOOR}
                                for k, g in gaps.items() if (g > FLOOR).any()}
    return table


def water_budget():
    """column water after one step minus what the surface flux leaves, for both forms.  Not 0 in ICON either: the
    divergence of the non-gradient flux is not weighted with density, MAX(qv, 0) and MAX(qc, 0) add water, and the
    smooth positive parts take some of a value inside their band."""
    for name in BASE["step"]:
        a = cp.inputs(BANK, META, name)
        mass = a["rho"] * (a["hhl"][:, :-1] - a["hhl"][:, 1:])
        soft, hard = (META[name]["opts"]["dt"] * ((mass * np.asarray(x.qv_tens + x.qc_tens)).sum(axis=1) + a["qvfl_s"])
                      for x in (cp.call(META, name, a, w) for w in (DEFAULT, HARD)))
        i, j = int(np.abs(hard).argmax()), int(np.abs(soft - hard).argmax())
        path = (mass * (a["qv"] + a["qc"])).sum(axis=1)
        print(f"RESULT water {name}: largest residual of the hard form {hard[i]:.2e} kg/m2 of {path[i]:.1f} (column {i}); "
              f"largest difference default - hard {soft[j] - hard[j]:.2e} of {path[j]:.1f} (column {j}, hard {hard[j]:.2e})")


# ---- columns for the site table
def planted(kind):
    """[(label, inputs)] of columns that differ from a banked one only in what is named here"""
    def vary(label, name, cols, n, change):
        """n = 2**m copies of each column; ``change(a, u)`` with u(lo, hi) = n evenly spaced numbers, one per copy, in
        another order at each call"""
        a, order = {k: np.repeat(v[list(cols)], n, axis=0) for k, v in cp.inputs(BANK, META, name).items()}, [1]

        def u(lo, hi):
            i = np.arange(n) * order[0] % n
            order[0] = order[0] * 5 % n                          # odd, so i is a permutation
            return np.tile(lo + (hi - lo) * (i + 0.5) / n, len(cols))[:, None]
        change(a, u)
        return label, a

    def shear(lo, hi):
        def change(a, u):
            f = 10.0 ** u(lo, hi)
            a["u"], a["v"] = a["u"] * f, a["v"] * f
        return change

    def thin_cloud(a, u):
        a["qc"] = a["qc"] * 0.0 + 1.0e-9 * u(0.0, 1.0)

    if kind == "init":
        def jump(a, u):                                          # the 90 K jump of init_ri column 2, times 0.2 .. 1.2
            a["t"] = (300.0 + (a["t"] / a["epr"] - 300.0) * u(0.2, 1.2)) * a["epr"]
        return [vary("shear", "init_ri", range(24), 8, shear(-1.5, 1.5)),
                vary("weak shear", "init_ri", [10], 128, shear(-3.0, 0.0)),
                vary("time scale near 1000 s", "init_ri", [10], 32, shear(-0.62, -0.58)),
                vary("Ri near -100", "init_ri", [0], 64, shear(0.98, 1.02)),
                vary("thin cloud", "init", [1], 32, thin_cloud), vary("jump", "init_ri", [2], 512, jump)]

    def cloud(a, u):
        f = 10.0 ** u(-1.0, 1.0)
        a["qv"], a["qq"], a["qt"] = a["qv"] * (1.0 + u(-0.2, 0.2)), a["qq"] * f, a["qt"] * np.sqrt(f)

    def saturation(a, u):
        qs = tk.saturation(tk.closure(tk.IconTkesvConfig()), jnp.asarray(a["t"]), tk._pressure(jnp.asarray(a["epr"])))[0]
        a["qv"], a["qc"] = np.asarray(qs) * (1.0 + u(-0.01, 0.01)), a["qc"] * 0.0

    def dry(a, u):
        a["qv"], a["qc"] = a["qv"] * 0.0 + 1.0e-9 * u(0.0, 1.0), a["qc"] * 0.0
        a["qq"], a["qt"] = a["qq"] * 0.0 + 1.0e-7, a["qt"] * 0.0

    def reduction(gz0):
        def change(a, u):
            a["tkred_sfc"], a["tkred_sfc_h"] = u(0.4, 1.6)[:, 0], u(0.5, 1.5)[:, 0]
            if gz0:
                a["gz0"], a["l_pat"] = u(*gz0)[:, 0], a["l_pat"] * 0.0 + 50.0
        return change

    def tke_cap(a, u):
        a["tke"][:, :-1], a["tt"], a["qt"] = 10.0 ** u(3.6, 5.2), a["tt"] * 0.0 + 1.0, a["qt"] * 0.0

    def variance_cap(a, u):                                      # one level only: its buoyancy flux cools the layer below
        a["tke"][:, :-1], a["tt"], a["qt"] = 0.1, a["tt"] * 0.0 + 1.0, a["qt"] * 0.0
        a["tt"][:, 1:2] = 10.0 ** u(3.7, 4.2)

    def drag(a, u):                                              # the two parts of the SSO work cancel to within 2 %
        v = np.where(np.abs(a["v"]) < 0.1, 0.1, a["v"])
        a["ut_sso"], a["v"], a["vt_sso"] = 3.0e-5 * a["u"], v, -3.0e-5 * a["u"] ** 2 * (1.0 + u(0.0, 0.02)) / v
    return [vary("shear", "step_02", (0, 1, 3, 6, 20), 64, shear(-1.5, 0.5)),
            vary("cloud", "sweep", [18], 128, cloud), vary("saturation", "sweep", [18], 64, saturation),
            vary("thin cloud", "sweep", [1], 32, thin_cloud), vary("dry", "sweep", [19], 32, dry),
            vary("reduction", "step_02", (1, 6), 128, reduction(None)),
            vary("reduction, smooth land", "step_02", (1, 6), 32, reduction((1.0e-3, 9.0e-3))),
            vary("gz0 near 0.01", "step_02", (1, 6), 16, reduction((9.8e-3, 1.0e-2))),
            vary("TKE cap", "sweep", [8], 128, tke_cap), vary("variance cap", "sweep", [8], 256, variance_cap),
            vary("drag", "step_02", [12], 32, drag)]


def batch(kind):
    """(inputs of all columns together, their labels); the calls of BASE differ in no option"""
    parts = [(name, cp.inputs(BANK, META, name)) for name in BASE[kind]] + planted(kind)
    a = {k: np.concatenate([p[k] for _, p in parts]) for k in parts[0][1]}
    if kind == "init":
        a["tke_sfc"] = a.pop("tke")[:, -1]
    return ({k: jnp.asarray(v) for k, v in a.items()},
            [f"{name} {i}" for name, p in parts for i in range(len(p["t"]))])


def routine(kind, a):
    """the port on a batch, with the widths ``tk.switches`` returns"""
    o = META[BASE[kind][0]]["opts"]
    if kind == "init":
        return tk.init_turb_tkesv(cp.config(o), **a)
    return tk.turb_tkesv(cp.config(o), kstart_moist=o["kstart_moist"], ltmpcor=bool(o["ltmpcor"]), dt=o["dt"], **a)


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
    """Width 0 everywhere except at one site; ``seen`` collects the sites that ask and their fields."""

    def __init__(self, site=None):
        super().__init__(HARD)
        self.site, self.seen = site, {}

    def __getitem__(self, field):
        here = call_site()
        if field not in self.seen.setdefault(here, []):
            self.seen[here].append(field)
        return DEFAULT[field] if here == self.site else 0.0


def run_with(widths, kind, a):
    old = tk.switches

    def switches(cfg):
        sw = tk.Switches(HARD)
        sw.w = widths
        return sw
    tk.switches = switches
    try:
        return routine(kind, a)
    finally:
        tk.switches = old


def operands(kind):
    """{site: [(helper, its arguments after ``sw``)]} of every switch, in one run of the default form on the batch"""
    calls, depth = {}, [0]

    def outermost(name, fn, skip):
        def run(*args):
            if depth[0]:
                return fn(*args)
            calls.setdefault(call_site(), []).append((name, args[skip:]))
            depth[0] += 1
            try:
                return fn(*args)
            finally:
                depth[0] -= 1
        return run

    def switches(cfg):
        sw = tk.Switches(DEFAULT)
        for name in METHODS:
            setattr(sw, name, outermost(name, getattr(sw, name), 0))
        return sw
    old = {k: getattr(tk, k) for k in (*FUNCTIONS, "switches")}
    vars(tk).update({k: outermost(k, old[k], 1) for k in FUNCTIONS}, switches=switches)
    try:
        with jax.disable_jit():
            routine(kind, batch(kind)[0])
    finally:
        vars(tk).update(old)
    return calls


FUNCTIONS = ("_max", "_min", "_floored", "_theta_v_variance", "_cleared", "clip_q")
METHODS = ("gt", "pres", "cgt", "pos", "sqrt_pos")


def apply(widths, name, args):
    """the switch helper ``name`` by itself, as a tuple of float arrays"""
    sw = tk.Switches(widths)
    out = getattr(tk, name)(sw, *args) if name in FUNCTIONS else getattr(sw, name)(*args)
    return tuple(jnp.asarray(x, float) for x in (out if isinstance(out, tuple) else (out,)))


def sites():
    table = {}
    with jax.disable_jit():                                      # one program per operation, reused by all sites
        for kind in BASE:
            a, label = batch(kind)
            none = SiteWidths()
            hard = run_with(none, kind, a)
            for site in none.seen:
                best = table.setdefault(site, {"field": "", "gap": 0.0, "at": None})
                one = SiteWidths(site)
                gaps = column_gaps(run_with(one, kind, a), hard)
                best["field"] = " and ".join(one.seen[site])
                for out, g in gaps.items():
                    if g.max() > max(best["gap"], FLOOR):
                        best.update(gap=float(f"{g.max():.9g}"), at=[label[int(g.argmax())], out])
                print("SITE {gap:.3e} {at} [{field}]".format(**best), site, flush=True)
    return table


def main():
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--sites", action="store_true")
    group.add_argument("--record", action="store_true")
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    arms = {} if a.sites else measure()
    table = {"arms": arms, "sites": sites()} if a.record else sites() if a.sites else arms
    a.out.write_text(json.dumps(table, indent=0, sort_keys=True, allow_nan=False) + "\n")
    if arms:
        for arm, calls in arms.items():
            worst = {}
            for name, outs in calls.items():
                for k, cols in outs.items():
                    for i, v in cols.items():
                        if v > worst.get(k, (0.0,))[0]:
                            worst[k] = v, name, i
            print(f"RESULT {arm}: " + ", ".join(f"{k} {v:.2e} ({n} {i})" for k, (v, n, i) in sorted(worst.items())))
        water_budget()
    print(f"RESULT table written: {len(table)} rows, {a.out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
