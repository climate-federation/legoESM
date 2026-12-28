"""JAX port (atmosphere/physics/microphysics/icon_hailcast.py) vs the banked results and traces of the compiled ICON file.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANKED_DIR [--no-libm] [--cases CASE ...] [--mutants [SITE ...]]

The six growth routines eager and under jit; ``icon_hailcast`` with both thresholds, and its column profiles, start values,
every step of the traced columns and the end values against ``trace/``.  glibc's ``exp``, ``log``, ``log10``, ``pow`` and
``sin`` are swapped in (``--no-libm``: XLA's own).  BITWISE: NaN at the same places, every other value equal bit for bit.
The case ``undefined`` has no reference: it is tested against the votes H4 and H13 in the test file.  Exit 0 only if
everything is bitwise, else 4.

``--mutants``: change ONE operation of the port at a time (MUTANTS) and run the case that can see it.  Exit 4 if every site
was noticed, 5 if one was not; the unchanged port must be bitwise on those cases first.
"""
import argparse
import importlib.util
import inspect
import os
import pathlib
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics import icon_hailcast as hc

HERE = pathlib.Path(__file__).resolve().parent
MISMATCH_EXIT, SURVIVED_EXIT = 4, 5
HARD = hc.IconHailcastConfig(**hc.ICON_HAILCAST_HARD_LIMIT)


def script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OR = script("nwp_hailcast_run_oracle", HERE.parent / "run_oracle.py")          # names of the banked columns, thresholds
DRIVER = tuple(k for k in OR.DRIVER if k != "undefined")
CASES = (*OR.KERNELS, *DRIVER)

# site -> (port function, the operation, its replacement, the case that sees it)
MUTANTS = {
    "best_number_tie": ("terminal_velocity", "sw.lt(gx, _X1)", "(gx <= _X1 * (1.0 + 1.0e-3))", "terminl"),
    "square_not_pow": ("terminal_velocity", "(anu * anu)", "_pow(anu, 2.0000000001)", "terminl"),
    "fall_speed_order": ("terminal_velocity", "anu * re / (d * densa)", "anu * re / d / densa", "terminl"),
    "vapour_order": ("_vapour_density", "e / (_RV * t)", "e / _RV / t", "vaporclose"),
    "vapour_regime": ("vapour_density_difference", "if_(wet, _ALV / _RV, _ALS / _RV)", "(_ALS / _RV)", "vaporclose"),
    "stokes_limit": ("_impact_velocity", "sw.lt(ns, ns_min)", "(ns <= ns_min * (1.0 + 1.0e-12))", "massagr"),
    "reynolds_class": ("_impact_velocity", "sw.cgt(re > re_min, re, re_min)", "(re > 5.0 * re_min)", "massagr"),
    "rime_warm_stone": ("_rime_density", "sw.ge(a, _A_WARM)", "(a >= 1.0e30)", "massagr"),
    "layer_order": ("mass_growth", "from_ice + from_water", "(dgmi + outer + dgmv) / _RHO_MAX", "massagr"),
    "mass_order": ("mass_growth", "gm + dgmi + outer + dgmv", "gm + (dgmi + outer + dgmv)", "massagr"),
    "soaking": ("mass_growth", "sw.min(dgmw, room)", "dgmw", "massagr"),
    "ventilation_limit": ("_ventilation", "sw.lt(re, _RE2)", "sw.lt(re, _RE1)", "massagr"),
    "heat_history": ("heat_budget", "_T_WEIGHTS[2] * (ts2 - _T0)", "_T_WEIGHTS[2] * (ts1 - _T0)", "heatbud"),
    "heat_dry_limit": ("heat_budget", "~(left <= _FW_DRY)", "~(left < _FW_DRY)", "heatbud"),
    "heat_warm_arm": ("heat_budget", "tcc < 0.0", "tcc < 1.0", "heatbud"),
    "shed_order": ("shed_water", "gm - (fw * gm - crit)", "gm - fw * gm + crit", "breakup"),
    "wet_bulb_exit": ("melt_below_cloud", "/ new > _WET_BULB_REL", "/ new > 1.0e30", "melt"),
    "melt_sign": ("melt_below_cloud", "dmdt > 0.0, 0.0, dmdt", "dmdt > 1.0e30, 0.0, dmdt", "melt"),
    "profile_cut": ("_column", "jnp.where(left < 0.0, 0.0, left)", "jnp.where(left < 0.0, a * dz, left)", "regime"),
    "profile_spacing": ("_column", "water / dz, water", "water, water", "levels65"),
    "start_level": ("_start", "(p_start <= p) & (p_start > p_up)", "(p_start <= p) & (p_start > 0.0)", "regime"),
    "falling_top_pair": ("_find_level", "(start > 1)", "(start > 0)", "regime"),
    "updraught_gain": ("_step", "* _UPDRAUGHT_GAIN", "* 1.0", "levels65"),
    "last_step": ("_step", "jnp.where(s.outside, _T_END, s.time + _DT)", "(s.time + _DT)", "regime"),
    "temperature_history": ("_step", "ts2=s.ts)", "ts2=s.ts2)", "levels65"),
    "layer_mean_base": ("_layer_means", ">= base", "> base", "levels65"),
    "lost_through_the_top": ("_landing", "s.p < c.pres[..., :1]", "s.p < 0.0", "regime"),
}


def glibc_hook(name, nargs=1):
    """The glibc hook of the AES graupel comparison (host callback, one scalar call per element)."""
    return script("aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py").glibc_hook(name, nargs)


def use_libm():
    hc._exp, hc._log, hc._log10, hc._sin, hc._pow = (glibc_hook(*a) for a in (("exp",), ("log",), ("log10",), ("sin",), ("pow", 2)))


def growth(name, a, config=HARD):
    """ICON's results of one growth routine from the port, as arrays."""
    a = {k: jnp.asarray(v) for k, v in a.items()}
    if "ITYPE" in a:
        a["ITYPE"] = a["ITYPE"] == 2
    if name == "terminl":
        return dict(VT=hc.terminal_velocity(a["DENSA"], a["DENSE"], a["D"], a["TC"], config))
    if name == "vaporclose":
        return dict(DELRW=hc.vapour_density_difference(a["TS"], a["TC"], a["ITYPE"]))
    if name == "massagr":
        rename = dict(SEKDEL="dt", ITYPE="wet")
        out = hc.mass_growth(**{rename.get(k, k.lower()): v for k, v in a.items()}, config=config)
        return {k.upper(): v for k, v in out._asdict().items()}
    if name == "heatbud":
        rename = dict(SEKDEL="dt", ITYPE="wet", TSm1="ts1", TSm2="ts2")
        ts, fw, wet = hc.heat_budget(**{rename.get(k, k.lower()): v for k, v in a.items() if k != "DENSA"}, config=config)
        return dict(TS=ts, FW=fw, ITYPE=(1 + wet).astype(jnp.int32) if wet.dtype == bool else 1 + wet)
    if name == "breakup":
        return dict(zip(("D", "GM", "FW"), hc.shed_water(a["DENSE"], a["GM"], a["FW"], a["CRIT"], config), strict=True))
    return dict(D=hc.melt_below_cloud(a["D"], a["TLAYER"], a["PLAYER"], a["RLAYER"], a["LDEPTH"], a["VT"], config))


def arguments(a):
    """The arguments of ``icon_hailcast`` from the inputs of a driver case."""
    fx, tracer = OR.FX, jnp.asarray(a["tracer"])
    return dict(qv=tracer[..., fx.QV], qc=tracer[..., fx.QC], qi=tracer[..., fx.QI], qs=tracer[..., fx.QS], topography=jnp.asarray(a["topo"]),
                updraught_time=jnp.asarray(a["wdur"]), **{k: jnp.asarray(a[k]) for k in ("w", "rho", "temp", "pres", "z_ifc", "dhail")})


def flight(a, config=HARD):
    """``icon_hailcast`` with the default threshold, and the column, the first and the last state of its stones."""
    seen, begin, landing = [], hc._start, hc._landing

    def start(*args, **kw):
        seen.append(begin(*args, **kw))
        return seen[-1]

    def end(c, s, config):
        seen.extend((c, s))
        return landing(c, s, config)

    hc._start, hc._landing = start, end
    try:
        d = hc.icon_hailcast(**arguments(a), config=config)
    finally:
        hc._start, hc._landing = begin, landing
    first, c, last = seen
    return d, c, first, last


def traced(a, ref):
    """``{name: (port, bank)}`` of everything the trace build banked; entries ICON never set are left out on both sides."""
    d, c, first, last = flight(a)

    def step(s, _):
        s, more = hc._step(c, s, HARD)
        return s, {**s._asdict(), **more}

    end, st = jax.lax.scan(step, first, None, length=hc._N_STEPS)
    same_end = all(bitwise(np.asarray(x), np.asarray(y)).all() for x, y in zip(end, last, strict=True))
    if not same_end:
        raise SystemExit("the traced loop does not end where icon_hailcast's own loop ends")
    st = {k: np.asarray(v) for k, v in st.items()}
    nstep = st["flying"].sum(0).astype(np.int32)
    active = ref["out_nstep"] > 0
    out = dict(nstep=(nstep, ref["out_nstep"]))
    column = np.concatenate([np.asarray(c.base) + 1.0, np.asarray(c.base_height), np.asarray(c.water), np.asarray(c.ice)], axis=1)
    out["col"] = (column[active[:, 0]], ref["out_col"][active[:, 0]])
    start = dict(ifout=first.outside, lev=first.lev + 1, verh=first.frac, wfzlp=first.p, densafzl=first.densa,
                 **{k: hc._between(x, first.lev, first.frac) for k, x in (("zfzl", c.height), ("rfzl", c.qv), ("vufzl", c.w))})
    for i, k in enumerate(OR.START):
        out[f"start_{k}"] = (np.asarray(start[k]).astype(float)[active], ref["out_start"][..., i][active])
    means = [np.broadcast_to(np.asarray(x), nstep.shape) for x in np.moveaxis(np.asarray(c.means)[:, None, :], -1, 0)]
    values = dict(d=hc._landing(c, last, HARD), fw=last.fw, z=last.z, p=last.p, ldepth=last.z, vt=last.vt, tlayer=means[0], player=means[1], rlayer=means[2])
    for i, k in enumerate(OR.END):
        bank = ref["out_end"][..., i]
        use = active & ~np.isnan(bank) if k.endswith("layer") else active
        out[f"end_{k}"] = (np.asarray(values[k])[use], bank[use])
    cols, bank = ref["out_step_columns"], ref["out_step"]
    st.update(ifout=st["outside"], lev=st["lev"] + 1, itype=1 + st["wet"], sec=st["time"], verh=st["frac"])
    use = np.arange(bank.shape[2]) < ref["out_nstep"][cols][..., None]
    for i, k in enumerate(OR.STEP):
        got = np.moveaxis(st[k].astype(float), 0, -1)[cols][..., :bank.shape[2]]
        out[f"step_{k}"] = (got[use], bank[..., i][use])
    return d, out


def bitwise(got, ref):
    """Per element; NaN payloads are not compared."""
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise SystemExit(f"shape or type: {got.shape} {got.dtype} against {ref.shape} {ref.dtype}")
    if ref.dtype != np.float64:
        return got == ref
    return (got.view(np.uint64) == ref.view(np.uint64)) | (np.isnan(got) & np.isnan(ref))


def port_pairs(banked, name, quick=False):
    """``[(mode, name, port, bank)]`` of one case; ``quick``: one mode, diameters only."""
    with np.load(banked / "fixtures" / f"{name}.npz") as z:
        a = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        ref = {k[4:]: z[k] for k in z.files if k.startswith("out_")}
    if name in OR.KERNELS:
        modes = dict(jit=jax.jit(lambda x: growth(name, x)), **({} if quick else dict(eager=lambda x: growth(name, x))))
        out = []
        for mode, fn in modes.items():
            got = fn(a)
            if got.keys() != ref.keys():
                raise SystemExit(f"{name}: arrays {sorted(got.keys() ^ ref.keys())} are on one side only")
            out += [(mode, k, np.asarray(got[k]), ref[k]) for k in ref]
        return out
    if quick:
        return [("driver", "dhail", np.asarray(hc.icon_hailcast(**arguments(a), config=HARD)), ref["dhail"])]
    two = jax.jit(lambda x: hc.icon_hailcast(**x, config=HARD._replace(wdur_min_s=OR.FX.WDUR_MIN_2)))(arguments(a))
    with np.load(banked / "trace" / f"trace_{name}.npz") as z:
        one, tr = traced(a, dict(z))
    return [("driver", "dhail", np.asarray(one), ref["dhail"]), ("jit", "dhail_wdur_min_2", np.asarray(two), ref["dhail_wdur_min_2"]),
            *(("trace", k, *v) for k, v in tr.items())]


def compare(banked, cases, quick=False, quiet=False):
    """Number of arrays compared, and the names of those that are not bitwise (``case/array mode``)."""
    n, bad = 0, []
    for name in cases:
        start, rows = time.time(), port_pairs(banked, name, quick)
        wrong = []
        for mode, k, got, ref in rows:
            same = bitwise(got, ref)
            if not same.all():
                wrong.append(f"{name}/{k} {mode}")
                if not quiet:
                    i = np.unravel_index(np.argmin(same), same.shape)
                    gap = np.abs(got.astype(float) - ref.astype(float))
                    rel = gap / np.maximum(np.abs(ref.astype(float)), np.finfo(float).tiny)
                    print(f"DIFF {name}/{k} {mode}: {int((~same).sum())} of {same.size}, NaN in one only {int((np.isnan(got) != np.isnan(ref)).sum())}, largest "
                          f"{np.nanmax(gap):.3g}, relative {np.nanmax(rel):.3g}; first at {tuple(map(int, i))}: port {got[i]!r} bank {ref[i]!r}")
        n, bad = n + len(rows), bad + wrong
        if not quiet:
            print(f"{name}: {len(rows) - len(wrong)} of {len(rows)} arrays BITWISE, {sum(r[2].size for r in rows)} values, "
                  f"{sum(int(np.isnan(r[3]).sum()) for r in rows if r[3].dtype.kind == 'f')} NaN [{time.time() - start:.0f} s]", flush=True)
    return n, bad


def run_mutant(banked, site):
    """The arrays that notice the changed operation."""
    fn, old, new, case = MUTANTS[site]
    original = getattr(hc, fn)
    src = inspect.getsource(original)
    if src.count(old) != 1:
        raise SystemExit(f"mutant {site}: {old!r} occurs {src.count(old)} times in {fn}")
    exec(compile("from __future__ import annotations\n" + src.replace(old, new), f"<mutant {site}>", "exec"), vars(hc))
    try:
        return case, [k.split("/")[1].split()[0] for k in compare(banked, (case,), quick=True, quiet=True)[1]]
    finally:
        setattr(hc, fn, original)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banked", type=pathlib.Path)
    ap.add_argument("--no-libm", action="store_true")
    ap.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    ap.add_argument("--mutants", nargs="*", metavar="SITE")
    a = ap.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("run with JAX_ENABLE_X64=1")
    if not a.no_libm:
        use_libm()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} node {platform.node()}")
    if a.mutants is not None:
        hc._N_STEPS = 700                                 # enough for the bank (longest flight 669 steps): half the run time
        sites = a.mutants or list(MUTANTS)
        if compare(a.banked, sorted({MUTANTS[s][3] for s in sites}), quick=True)[1]:
            raise SystemExit("the unchanged port is not bitwise: a mutant would prove nothing")
        survived = []
        for site in sites:
            case, moved = run_mutant(a.banked, site)
            survived += [] if moved else [site]
            print(f"MUTANT {site} on {case}: {'not bitwise: ' + ' '.join(moved) if moved else 'SURVIVED'}", flush=True)
        print(f"RESULT mutants: {len(sites) - len(survived)} of {len(sites)} noticed; survived {survived}")
        raise SystemExit(SURVIVED_EXIT if survived else MISMATCH_EXIT)
    n, bad = compare(a.banked, a.cases)
    print(f"RESULT port-vs-oracle (hard, libm={not a.no_libm}): {len(a.cases)} cases, {n} arrays, {n - len(bad)} BITWISE, {len(bad)} differ")
    raise SystemExit(MISMATCH_EXIT if bad or not n else 0)


if __name__ == "__main__":
    main()
