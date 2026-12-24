"""Compiled ICON oracle harness of the TKESV scheme (compute node, through
scripts/cluster/icon_physics/build_run_tkesv_oracle.sbatch).

  fixtures LIB OUT_DIR [SITES]  run every case of fixtures.py and bank it: OUT_DIR/<case>.npz
                                (in_* as before the call, out_* after it), kernels.npz,
                                consts.json, meta.json.  With SITES (the instrumented build):
                                also trace_<case>.npz and census.txt
  compare A B [--r8] [--traces] bitwise comparison of two runs; --r8: the promotion control
                                (the outputs of R8_MUST_DIFFER must differ, everything else be bitwise
                                equal); --traces: also the same trace files, all bitwise equal
  controls GOOD R8 TMP          planted failures the gates must reject
  guards LIB                    ICON's four consistency checks stop the run
  coverage GCOV_DIR             unreached lines / branches of the reached routines
  sites OBJ                     operand order of every maxsd / minsd and the libm calls, by source line

Verdict lines start with RESULT.  Bitwise = identical bytes.  A turb_tkesv case whose meta
entry has "inputs" stores only the inputs it changes; the rest are in that other file.
"""
import argparse
import ctypes as C
import json
import re
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prepare import DEAD, SPANS  # noqa: E402

_D, _I = C.c_double, C.c_int
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
SENTINEL_BITS = np.uint64(0x7FF8DEADBEEF0001)      # quiet NaN with a payload no computation yields

STEP_IN = ("hhl rdz_half rdz_full ps rho epr gz0 t_g qv_s shfl_s qvfl_s umfl_s vmfl_s lbc_tt lbc_tq lbc_qt lbc_qq "
           "u v t qv qc tke tt qq qt hdef2 hdiv l_hori dp0 trop_mask innertrop_mask l_pat tkred_sfc tkred_sfc_h "
           "ut_sso vt_sso tvm").split()
STEP_FULL = "u_tens v_tens t_tens qv_tens qc_tens".split()                      # full levels, the rest half levels
STEP_OUT = (["tkvm", "tkvh", "rcld"] + STEP_FULL
            + "tke_tens tke_new tt_new qq_new qt_new edr tket_hshr tet_flux vap_flux liq_flux".split())
INIT_IN = "gz0 hhl rdz_half epr u v t qv qc".split()
INIT_OUT = "tke tt qt qq rcld tkvm tkvh".split()
# output -> half levels (0-based, from the top; -1 = surface) turb_tkesv / init_turb_tkesv do not write
UNWRITTEN = {"tkvm": [-1], "tkvh": [-1], "edr": [-1], "tet_flux": [-1], "vap_flux": [-1], "liq_flux": [-1],
             "tket_hshr": [0, -1]}
ABSENT = {("step", 1): {"edr", "tket_hshr", "tet_flux", "vap_flux", "liq_flux"},
          ("step", 2): {"tet_flux", "vap_flux", "liq_flux"},
          ("init", 1): {"rcld", "tkvm", "tkvh"}, ("init", 2): {"rcld", "tkvm"}}
KERNELS = {"thermo": (["temp", "pres"], ["es", "qs", "dqs"]),
           "stabfun": (["c_eps_v", "tke", "length", "s2", "bvf", "pt"], ["tke2", "stab_mom", "stab_sclr", "stab_sclr_ng"]),
           "cloud": (["svar", "rcld", "q_t"], ["cld", "q_l"]),
           "solve": (["hhl", "coef", "field", "source", "lin_term", "rho_fl", "rho_hl", "low_bc", "upp_bc", "tvm"],
                     ["a", "b", "c", "f", "y"]),
           "stab2_5": (["x", "y"], ["p", "q"])}
TRACED = ("step_02", "sweep", "edge")


class Oracle:
    """Every call works on fresh Fortran-ordered COPIES; INTENT(IN) arrays are checked
    unchanged, INTENT(OUT) buffers start as SENTINEL (ForTress protocol)."""

    def __init__(self, libpath):
        self.lib = lib = C.CDLL(str(libpath))
        for n in ("oracle_kinds_ok", "oracle_satpres", "oracle_reg_n"):
            getattr(lib, n).restype = _I
        if lib.oracle_kinds_ok() != 1:
            raise RuntimeError("ICON wp / vp / i4 are not C double / double / int")
        lib.oracle_satpres.argtypes = [_I]
        lib.oracle_tkmin.argtypes = [_P, _P]
        lib.oracle_step.argtypes = [_I] * 7 + [_D] + [_P] * (len(STEP_IN) + len(STEP_OUT))
        lib.oracle_init.argtypes = [_I] * 5 + [_P] * (len(INIT_IN) + len(INIT_OUT))
        lib.oracle_thermo.argtypes = [_I] + [_P] * 5
        lib.oracle_stabfun.argtypes = [_I] * 3 + [_P] * 10
        lib.oracle_cloud.argtypes = [_I] * 3 + [_P] * 5
        lib.oracle_solve.argtypes = [_I] * 5 + [_D] + [_P] * 15
        lib.oracle_stab2_5.argtypes = [_I] + [_P] * 4
        lib.oracle_reg_info.argtypes = [_I, C.c_char_p, _PI]
        lib.oracle_reg_get.argtypes = [_I, _I, _I, _P]
        lib.oracle_census.argtypes = [_I, _PI]

    @staticmethod
    def _call(fn, scalars, names_in, a, outs, inout=()):
        buf = {k: np.array(a[k], dtype=np.float64, order="F", copy=True) for k in names_in}
        before = {k: v.copy(order="F") for k, v in buf.items()}
        for k, shape in outs.items():
            buf["o_" + k] = np.empty(shape, order="F")
            buf["o_" + k].view(np.uint64)[...] = SENTINEL_BITS
        for k in inout:                              # init: tke(ke+1) is read
            buf["o_" + k][...] = a[k]
            before[k] = buf["o_" + k].copy(order="F")
        fn(*scalars, *buf.values())
        for k in names_in:
            if buf[k].tobytes() != before[k].tobytes():
                raise RuntimeError(f"input {k} modified by the oracle")
        return before, {k: buf["o_" + k] for k in outs}

    def config(self, o):
        """run-time module variables, set before every call"""
        if self.lib.oracle_satpres(o["satpres"]) != 0:
            raise RuntimeError("init_satpres_coeffs failed")
        self.lib.oracle_tkmin(np.array(o["tk"], order="F"), np.zeros(4, order="F"))

    def tk_defaults(self):
        was = np.zeros(4, order="F")
        self.lib.oracle_tkmin(np.full(4, -1.0, order="F"), was)
        return was.tolist()

    def step(self, a, o, i1=1, i2=None):
        self.config(o)
        a = {k: np.full_like(a[k], o["over"][k]) if k in o["over"] else a[k] for k in STEP_IN}
        ie, ke = a["t"].shape
        outs = {k: (ie, ke if k in STEP_FULL else ke + 1) for k in STEP_OUT}
        return self._call(self.lib.oracle_step, (ie, ke, i1, i2 or ie, o["kstart_moist"], o["ltmpcor"], o["omit"],
                                                 o["dt"]), STEP_IN, a, outs)

    def init(self, a, o):
        self.config(o)
        ie, ke = a["t"].shape
        return self._call(self.lib.oracle_init, (ie, ke, 1, ie, o["omit"]), INIT_IN, a,
                          {k: (ie, ke + 1) for k in INIT_OUT}, inout=("tke",))

    def registry(self):
        out = {}
        for n in range(1, self.lib.oracle_reg_n() + 1):
            name, dims = C.create_string_buffer(25), np.zeros(3, np.int32, order="F")
            self.lib.oracle_reg_info(n, name, dims)
            x = np.zeros((dims[0], dims[1]), order="F")
            self.lib.oracle_reg_get(n, dims[0], dims[1], x)
            out[name.value.decode()] = (int(dims[2]), x)
        return out

    def kernel(self, name, a, solve=None):
        ins, outs = KERNELS[name]
        shape = a["field" if name == "solve" else ins[0]].shape
        ke = shape[-1]
        scal = {"thermo": (ke,), "stab2_5": (ke,), "stabfun": (shape[0], ke - 1, 2), "cloud": (*shape, 1)}
        if name == "solve":
            _, grid, low, kst = solve
            scal["solve"] = (*shape, kst, grid, low, 60.0)
        return self._call(getattr(self.lib, "oracle_" + name), scal[name], ins, a, {k: shape for k in outs})


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def check_outputs(kind, omit, out):
    """every element finite, except exactly the ones ICON does not write, which keep the sentinel"""
    bad = []
    for k, x in out.items():
        left = x.view(np.uint64) == SENTINEL_BITS
        want = np.zeros(x.shape, bool)
        if k in ABSENT.get((kind, omit), ()):
            want[...] = True
        elif x.ndim == 2:
            for lev in UNWRITTEN.get(k, ()):
                want[:, lev] = True
            if (kind, omit, k) == ("init", 2, "tkvh"):     # :3262 copies level 1 only if both are present
                want[:, 0] = True
        if not np.array_equal(left, want):
            bad.append(f"{k}: {int((left != want).sum())} elements (un)written against the list")
        if not np.isfinite(x[~left]).all():
            i = np.argwhere(~np.isfinite(x) & ~left)
            bad.append(f"{k}: {len(i)} non-finite values, first at column, level {i[0].tolist()}")
    return bad


def cmd_fixtures(lib, out_dir, sites):
    import fixtures as fx
    out_dir.mkdir(parents=True, exist_ok=True)
    o, meta, bad = Oracle(lib), {}, []
    if o.tk_defaults() != list(fx.TK_DEFAULT):
        bad.append(f"minimum diffusivities {o.tk_defaults()} are not fixtures.TK_DEFAULT")

    def bank(name, kind, opts, before, out, inputs=None, src=None):
        keep = {k: v for k, v in before.items() if inputs is None or not same(v, src[k])}
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{k}": v for k, v in keep.items()},
                            **{f"out_{k}": v for k, v in out.items()
                               if k not in ABSENT.get((kind, opts["omit"]), ())})
        meta[name] = {"kind": kind, "opts": opts, **({"inputs": inputs} if inputs else {})}
        bad.extend(f"{name}: {b}" for b in check_outputs(kind, opts["omit"], out))
        if sites and name in TRACED:
            reg = o.registry()
            np.savez_compressed(out_dir / f"trace_{name}.npz", **{f"{k}@{k1}": x for k, (k1, x) in reg.items()})
            nf = [k for k, (_, x) in reg.items() if not np.isfinite(x).all()]
            print(f"RESULT trace {name}: {len(reg)} local arrays, non-finite: {nf or 'none'}")

    # initialisation, then NSTEPS feedback steps (surface fluxes, density and Exner pressure held fixed)
    atm = fx.atmosphere()
    init0 = dict(omit=0, satpres=1, tk=fx.TK_DEFAULT)
    bi, out = o.init(atm, init0)
    bank("init", "init", init0, bi, out)
    for name, over in fx.INIT_VARIANTS.items():
        opts = {**init0, **over}
        b, v = o.init(atm, opts)
        bank(name, "init", opts, b, v, "init", bi)
    b, v = o.init(fx.ri_profiles(atm), init0)
    bank("init_ri", "init", init0, b, v)
    b, v = o.init(fx.aligned(atm, lambda t, p: o.kernel("thermo", {"temp": t, "pres": p})[1]["dqs"]), init0)
    bank("init_aligned", "init", init0, b, v)
    st = {**atm, **{k: out[k] for k in fx.MOMENTS}}
    for n in range(1, fx.NSTEPS + 1):
        before, out = o.step(st, fx.STEP)
        if n in fx.BANK_STEPS:
            bank(f"step_{n:02d}", "step", fx.STEP, before, out)
        elif (b := check_outputs("step", 0, out)):
            bad.append(f"feedback step {n}: {b}")
        for k in ("u", "v", "t", "qv", "qc"):
            st[k] = st[k] + fx.DT * out[k + "_tens"]
        st.update({k: out[k + "_new"] for k in fx.MOMENTS})
    print(f"RESULT feedback: after {fx.NSTEPS} steps max |u_tens| {np.abs(out['u_tens']).max():.2e} m/s2, max |t_tens| "
          f"{np.abs(out['t_tens']).max():.2e} K/s, tke {out['tke_new'].min():.1e} .. {out['tke_new'].max():.1e} m2/s2")

    sw = fx.sweep(atm)
    bs, base_out = o.step(sw, fx.STEP)
    bank("sweep", "step", fx.STEP, bs, base_out)
    for name, over in fx.SWEEP_VARIANTS.items():
        opts = {**fx.STEP, **over}
        b, v = o.step(sw, opts)
        bank(name, "step", opts, b, v, "sweep", bs)
        written = [k for k in STEP_OUT if k not in ABSENT.get(("step", opts["omit"]), ())]
        moved = [k for k in written if not same(v[k], base_out[k])]
        print(f"RESULT variant {name}: {len(moved)} of {len(written)} outputs differ from sweep")
        if bool(moved) == (set(over) == {"omit"}):
            bad.append(f"{name}: outputs {'moved' if moved else 'did not move'}")
    # columns are independent and i_start / i_end are respected
    _, sub = o.step(sw, fx.STEP, 4, fx.NCOL - 3)
    inside = slice(3, fx.NCOL - 3)
    if not all(same(sub[k][inside], base_out[k][inside]) and (np.delete(sub[k], np.r_[inside], 0).view(np.uint64)
                                                             == SENTINEL_BITS).all() for k in STEP_OUT):
        bad.append("sub-range i_start = 4, i_end = ncol - 3 differs from the full call")
    b, v = o.step(fx.edge(atm), fx.STEP)
    bank("edge", "step", fx.STEP, b, v)

    data = {}
    for name, a in fx.kernels().items():
        calls = ([(f"solve_{s[0]}", s) for s in fx.SOLVES] if name == "solve" else
                 [(f"thermo_sat{i}", i) for i in (1, 2)] if name == "thermo" else [(name, None)])
        for tag, s in calls:
            o.lib.oracle_satpres(s if name == "thermo" else 1)
            b, out = o.kernel(name, a, s)
            data.update({f"in_{name}_{k}": x for k, x in b.items()})
            data.update({f"out_{tag}_{k}": x for k, x in out.items()})
            for k, x in out.items():
                left = x.view(np.uint64) == SENTINEL_BITS
                want = np.zeros(x.shape, bool)               # levels above kst, and ke+1, are not written
                if name == "solve":
                    want[:, :s[3]] = True
                elif name == "stabfun":
                    want[:, [0, -1]] = True
                if not np.isfinite(x[~left]).all() or not np.array_equal(left, want):
                    bad.append(f"kernel {tag} {k}: non-finite, or unexpectedly (un)written")
    np.savez_compressed(out_dir / "kernels.npz", **data)
    o.lib.oracle_satpres(1)
    o.lib.oracle_consts()
    const = {k: float(x[0, 0]).hex() for k, (_, x) in o.registry().items()}
    (out_dir / "consts.json").write_text(json.dumps(const, indent=0))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    if sites:
        s = json.loads(sites.read_text())
        cnt = np.zeros((3, len(s)), np.int32, order="F")
        o.lib.oracle_census(len(s), cnt)
        (out_dir / "census.txt").write_text(census(s, cnt))
    size = sum(f.stat().st_size for f in out_dir.iterdir())
    print(f"RESULT fixtures {out_dir.name}: {len(meta)} calls + kernels, {size} bytes; problems: {bad or 'none'}")
    return 1 if bad else 0


def census(sites, cnt):
    """per MAX / MIN / MERGE call of the reached routines: how often each operand was returned"""
    lines = ["# line routine op#nth | first operand (MERGE: mask true) | second | equal | source"]
    for s in sites:
        a, b, t = cnt[:, s["id"] - 1].tolist()
        dead = [n for n, x in (("first", a), ("second", b)) if x == 0]
        note = "" if a + b + t and not dead else " | UNCOVERED: " + ("never called" if a + b + t == 0 else
                                                                    " and ".join(dead) + " never returned")
        lines.append(f"{s['line']} {s['routine']} {s['op']}#{s['nth']} | {a} | {b} | {t} | {s['text'][:120]}{note}")
    return "\n".join(lines) + "\n"


R8_MUST_DIFFER = ("step_01", "step_02", "step_30", "sweep", "sweep_kstart1", "sweep_noltmpcor", "sweep_omit1",
                  "sweep_omit2", "sweep_nostrat", "sweep_global_tk", "sweep_satpres2", "sweep_dt360", "sweep_tkred",
                  "sweep_smooth", "edge")
R8_CONSTS = ("c_tke", "c_m", "b_m")


R8_FEEDBACK = ("step_02.npz", "step_30.npz")         # their inputs come from earlier steps


def cmd_compare(a, b, r8=False, traces=False):
    names = sorted(f.name for f in a.glob("*.npz") if not f.name.startswith("trace_"))
    meta = json.loads((a / "meta.json").read_text())
    if names != sorted([f"{k}.npz" for k in meta] + ["kernels.npz"]) or names != sorted(
            f.name for f in b.glob("*.npz") if not f.name.startswith("trace_")):
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER or do not match meta.json")
        return 1
    n, moved = 0, {}
    if (a / "meta.json").read_text() != (b / "meta.json").read_text():
        moved["meta.json"] = ["text"]
    ca, cb = (json.loads((d / "consts.json").read_text()) for d in (a, b))
    diff = sorted(k for k in set(ca) | set(cb) if ca.get(k) != cb.get(k))
    if diff:
        moved["consts.json"] = diff
    if traces:
        ta, tb = (sorted(f.name for f in d.glob("trace_*.npz")) for d in (a, b))
        if ta != tb or ta != sorted(f"trace_{k}.npz" for k in TRACED):
            moved["trace files"] = ["file set"]
        names += sorted(set(ta) & set(tb))
    for name in names:
        za, zb = np.load(a / name), np.load(b / name)
        if not za.files or za.files != zb.files or any(
                (za[k].shape, za[k].dtype) != (zb[k].shape, zb[k].dtype) for k in za.files):
            moved[name] = ["key set, shape or dtype"]
            continue
        n += len(za.files)
        d = [k for k in za.files if not same(za[k], zb[k])]
        if d:
            moved[name] = d
    for k, v in moved.items():
        print(f"  {k}: {len(v)} differ: {' '.join(v)}")
    if not r8:
        ok = not moved
    else:
        ok = (set(moved) == {f"{k}.npz" for k in R8_MUST_DIFFER} | {"consts.json"}
              and moved["consts.json"] == sorted(R8_CONSTS)
              and all("out_tke_new" in v and (k in R8_FEEDBACK or all(x.startswith("out_") for x in v))
                      for k, v in moved.items() if k != "consts.json"))
        print(f"  expected to differ: {len(R8_MUST_DIFFER)} turb_tkesv files with hdiv /= 0 and {R8_CONSTS}")
    nd = sum(len(v) for k, v in moved.items() if k.endswith(".npz"))
    print(f"RESULT compare{'-r8' if r8 else ''} {a.name} vs {b.name}: {n - nd}/{n} arrays of {len(names)} files equal, "
          + (("BITWISE except exactly the expected files" if r8 else "BITWISE") if ok else "NOT BITWISE"))
    return 0 if ok else 1


def cmd_controls(good, r8, tmp):
    """planted failures: every gate of this file must reject a broken bank"""
    def broken(name, edit):
        d = tmp / name
        shutil.copytree(good, d)
        edit(d)
        return d

    def change(d, name, key, fn):
        z = dict(np.load(d / name))
        z[key] = fn(z[key].copy())
        np.savez_compressed(d / name, **z)

    def ulp(x):
        x[3, 7] = np.nextafter(x[3, 7], np.inf)
        return x

    def negzero(x):
        x.flat[np.flatnonzero(x.view(np.uint64) == 0)[0]] = -0.0
        return x

    z = np.load(good / "sweep.npz")
    out = {k: z["out_" + k].copy() for k in STEP_OUT}
    nan, unset = dict(out, t_tens=out["t_tens"].copy()), dict(out, tke_new=out["tke_new"].copy())
    nan["t_tens"][2, 5] = np.nan
    unset["tke_new"].view(np.uint64)[0, 0] = SENTINEL_BITS
    r8_input = tmp / "r8_input"
    shutil.copytree(r8, r8_input)
    change(r8_input, "sweep.npz", "in_t", ulp)
    checks = {
        "r8 without its allow-list": cmd_compare(good, r8),
        "r8 control on two equal runs": cmd_compare(good, good, r8=True),
        "r8 control with one ULP in an input": cmd_compare(good, r8_input, r8=True),
        "trace files missing": cmd_compare(good, good, traces=True),
        "one ULP in sweep out_t_tens": cmd_compare(
            good, broken("ulp", lambda d: change(d, "sweep.npz", "out_t_tens", ulp))),
        "+0 -> -0 in edge out_qc_tens": cmd_compare(
            good, broken("zero", lambda d: change(d, "edge.npz", "out_qc_tens", negzero))),
        "missing file": cmd_compare(good, broken("file", lambda d: (d / "edge.npz").unlink())),
        "NaN in an output": len(check_outputs("step", 0, nan)),
        "output left unwritten": len(check_outputs("step", 0, unset)),
    }
    clean = cmd_compare(good, good) == 0 and not check_outputs("step", 0, out)
    for k, v in checks.items():
        print(f"RESULT planted failure ({k}): {'rejected' if v else 'NOT REJECTED'}")
    print(f"RESULT unbroken bank: {'accepted' if clean else 'REJECTED'}")
    return 0 if clean and all(checks.values()) else 1


def cmd_guards(lib):
    """turb_tkesv without one group of required optional inputs must call finish (:831-869)"""
    code = ("import sys; sys.path.insert(0, {!r}); import run_oracle as r, fixtures as fx; "
            "r.Oracle({!r}).step(fx.atmosphere() | dict.fromkeys(('tt', 'qq', 'qt'), fx.atmosphere()['tke']), "
            "dict(fx.STEP, omit={})); print('RETURNED')")
    ok = True
    for omit, flag in ((11, "l_tkeshshr"), (12, "l_tkessso"), (13, "l_tkmintro"), (14, "l_tkminstr")):
        p = subprocess.run([sys.executable, "-c", code.format(str(HERE), str(lib), omit)], capture_output=True, text=True)
        hit = p.returncode != 0 and "FINISH" in p.stdout and flag in p.stdout and "RETURNED" not in p.stdout
        ok &= hit
        print(f"RESULT guard {flag}: {'stops the run' if hit else 'NOT TRIGGERED'} (exit {p.returncode}) "
              f"{' '.join(p.stdout.split())[:110]}")
    return 0 if ok else 1


# RULES.md UNCOVERED: 0/1 cloud branch behind sig > small, a constant test, the unused upper 'Neumann' arm
UNREACHED = {1174, 2407, 2408, 2409, *range(5030, 5042)}


def cmd_coverage(gcov_dir):
    f = gcov_dir / "mo_turb_tkesv.f90.gcov"
    if not f.exists():
        print("RESULT coverage: NO GCOV FILE")
        return 1
    never, untaken, nexec, src = {}, {}, {}, None

    def span(n):
        return next((nm for lo, hi, nm in SPANS + DEAD if lo <= n <= hi), None)

    for ln in f.read_text(errors="replace").splitlines():
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            src = (int(m.group(2)), m.group(3).strip())
            nm, count = span(src[0]), m.group(1).strip()
            if nm and count == "#####":
                never.setdefault(nm, []).append(src)
            elif nm and count not in ("-", "====="):
                nexec[nm] = nexec.get(nm, 0) + 1
        elif src and span(src[0]) and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
            untaken.setdefault(span(src[0]), set()).add(src)
    for *_, nm in SPANS:
        nv = never.get(nm, [])
        print(f"RESULT coverage {nm}: {nexec.get(nm, 0)} lines executed, {len(nv)} never executed, "
              f"{len(untaken.get(nm, ()))} lines with a never-taken branch")
        for n, t in nv:
            print(f"  UNCOVERED never-executed :{n}: {t[:110]}")
        for n, t in sorted(untaken.get(nm, set()) - set(nv)):
            print(f"  UNCOVERED never-taken-branch :{n}: {t[:110]}")
    alive = [nm for *_, nm in DEAD if nexec.get(nm) or not never.get(nm)]
    print(f"RESULT coverage of the {len(DEAD)} routines called dead: " + (f"ENTERED {alive}" if alive else
          f"none entered, {sum(len(never[nm]) for *_, nm in DEAD)} executable lines never executed"))
    lost = sorted({n for *_, nm in SPANS for n, _ in never.get(nm, [])} - UNREACHED)
    print(f"RESULT coverage: never-executed lines outside the known unreachable ones: {lost or 'none'}")
    return 0 if all(nexec.get(nm) for *_, nm in SPANS) and not alive and not lost else 1


def cmd_sites(obj):
    """AT&T: 'maxsd src,dst' = (dst > src) ? dst : src;  'minsd src,dst' = (dst < src) ? dst : src."""
    txt = subprocess.run(["objdump", "-dl", "-r", "--no-show-raw-insn", obj.name], cwd=obj.parent, check=True,
                         capture_output=True, text=True).stdout
    print("# gfortran 10.2 -O0 -g object of the oracle build, reached routines only: every maxsd / minsd with the")
    print("# 8 instructions before it, then the external calls, by source line (objdump -l).")
    print("# " + cmd_sites.__doc__)
    line, inside, last, calls, n = 0, False, deque(maxlen=8), {}, 0
    for ln in txt.splitlines():
        m = re.match(r"\S+/mo_turb_tkesv\.f90:(\d+)", ln)
        if m:
            line = int(m.group(1))
            inside = any(lo <= line <= hi for lo, hi, _ in SPANS)
            continue
        m = re.search(r"R_X86_64_PLT32\s+(\w+)", ln)
        if m and inside and not m.group(1).startswith(("_gfortran", "malloc", "free")):
            calls[(line, m.group(1))] = calls.get((line, m.group(1)), 0) + 1
        if inside and re.search(r"\b(maxsd|minsd)\b", ln):
            n += 1
            print(f"== :{line}\n" + "\n".join(last) + f"\n{ln.strip()}")
        if re.match(r"\s+[0-9a-f]+:\t", ln):
            last.append(ln.split("\t", 1)[1].strip())
    for (li, sym), k in sorted(calls.items()):
        print(f"call :{li}: {sym} x{k}")
    print(f"# total {n} maxsd / minsd")
    return 0 if n else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("fixtures")
    s.add_argument("lib", type=Path), s.add_argument("out_dir", type=Path), s.add_argument("sites", type=Path, nargs="?")
    s = sp.add_parser("compare")
    s.add_argument("a", type=Path), s.add_argument("b", type=Path), s.add_argument("--r8", action="store_true")
    s.add_argument("--traces", action="store_true")
    s = sp.add_parser("controls")
    s.add_argument("a", type=Path), s.add_argument("b", type=Path), s.add_argument("tmp", type=Path)
    sp.add_parser("guards").add_argument("lib", type=Path)
    sp.add_parser("coverage").add_argument("gcov_dir", type=Path)
    sp.add_parser("sites").add_argument("obj", type=Path)
    a = ap.parse_args()
    return {"fixtures": lambda: cmd_fixtures(a.lib, a.out_dir, a.sites),
            "compare": lambda: cmd_compare(a.a, a.b, a.r8, a.traces),
            "controls": lambda: cmd_controls(a.a, a.b, a.tmp),
            "guards": lambda: cmd_guards(a.lib), "coverage": lambda: cmd_coverage(a.gcov_dir),
            "sites": lambda: cmd_sites(a.obj)}[a.cmd]()


if __name__ == "__main__":
    sys.exit(main())
