"""ICON stochastic deep convection compiled-oracle harness (compute node, through
scripts/cluster/icon_physics/build_run_stoch_deep_oracle.sbatch).

  fixtures LIB OUT_DIR            run every case of fixtures.py; bank inputs as passed (in_*) and results (out_*)
  replay LIB FIX_DIR OUT_DIR      rerun the deep_* cases of FIX_DIR with the banked uniforms in place of the generator
  planted LIB FIX_DIR             control of the replay: one changed uniform must change the flux of its own cell only
  compare DIR_A DIR_B [--sp] [--only PREFIX]
                                  bitwise comparison of every array; file sets, keys and inputs must agree.  With --sp
                                  the outputs that differ must be exactly those tagged sp in fixtures.py
  coverage GCOV_DIR SCHEME_JSON   never-executed lines and untaken branches per routine

Verdict lines start with RESULT.  Bitwise = identical bytes, shape and dtype."""
import argparse
import ctypes as C
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as fx  # noqa: E402

_D = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_I = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
i_, d_ = C.c_int, C.c_double
ENTRIES = {"init": [d_, i_, _D, _D], "set_params": [d_, d_], "deep": [i_] * 5 + [d_, _D, _I, _I, _D, _D] + [_D] * 5,
           "poisson_array": [i_, i_, _D, _D, _I], "poisson_scalar": [i_, _D, _D, _I],
           "rng_constants": [_I, _D], "rng": [i_] * 6 + [_I, _D, _D, _D]}
DEEP_IN = ("mfb", "ktype", "lseed", "cell_area")
DEEP_OUT = ("pclnum", "pclmf", "mfp", "clnum")


def f64(x):
    return np.array(x, dtype=np.float64, order="F", copy=True)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


class Oracle:
    def __init__(self, libpath, replay=False):
        self.lib = C.CDLL(str(libpath))
        for name, types in ENTRIES.items():
            if replay and name.startswith("rng"):
                continue
            fn = getattr(self.lib, "oracle_" + name)
            fn.restype, fn.argtypes = None, types
        self.par = np.zeros(2)
        klev = 60
        self.lib.oracle_init(4.0e4, klev, f64(1.0e5 * (np.arange(klev) + 0.5) / klev), self.par)

    def deep(self, kw, u=None, lx3d=1):
        """One call of deep_stoch_sde: outputs (state after the call) and, with lx3d, the nine diagnostics (n, 9)."""
        n = len(kw["mfb"])
        inp = {k: np.asfortranarray(kw[k]).copy() for k in DEEP_IN}
        u = np.full((n, 1), np.nan, order="F") if u is None else f64(u)
        before = {k: v.copy() for k, v in inp.items()} | {"u": u.copy(order="F")}
        out = dict(pclnum=f64(kw["pclnum"]), pclmf=f64(kw["pclmf"]), mfp=np.full(n, fx.SENT), clnum=np.full(n, fx.SENT))
        x3d = np.full((n, 9, 3), fx.SENT, order="F")
        self.lib.oracle_deep(n, kw["kidia"], kw["kfdia"], lx3d, u.shape[1], kw["ptsphy"], inp["mfb"], inp["ktype"],
                             inp["lseed"], inp["cell_area"], u, *(out[k] for k in DEEP_OUT), x3d)
        if not all(same(v, before[k]) for k, v in (inp | {"u": u}).items()) or not (x3d[..., :2] == fx.SENT).all():
            raise AssertionError("an INTENT(IN) argument or the unused part of extra_3d changed")
        if not lx3d and not (x3d == fx.SENT).all():
            raise AssertionError("diagnostics written although luse3d is .FALSE.")
        undefined = kw["ktype"] != 1                 # INTENT(OUT) and never set there or outside the range: filler
        undefined[:kw["kidia"] - 1] = undefined[kw["kfdia"]:] = True
        for k in ("mfp", "clnum"):
            out[k][undefined] = fx.SENT
        return out | ({"x3d": x3d[..., 2].copy()} if lx3d else {})

    def rng(self, kw):
        s0, s1, u = (np.full(m, fx.SENT, order="F") for m in (5120, 5120, (kw["n1"], kw["n2"])))
        self.lib.oracle_rng(*(kw[k] for k in ("mode", "defaults", "iseed", "nmaxstreams", "n1", "n2")), kw["mask"], s0, s1, u)
        w = max(kw["n1"], 0 if kw["defaults"] else kw["nmaxstreams"])      # the states beyond stay at the preset
        if not (s0[w:] == fx.SENT).all() or not (s1[w:] == fx.SENT).all():
            raise AssertionError("generator state written beyond nmaxstreams")
        if not (u[5120 if kw["defaults"] else kw["nmaxstreams"]:] == fx.SENT).all():
            raise AssertionError("uniforms written beyond nmaxstreams")        # so the preset there is the filler of the bank
        return dict(state0=s0[:w], state1=s1[:w], u=u)

    def stream(self, seeds, nu):
        """Uniforms 1..nu of each seed, as the first uniform_distribution call after initialize gives them."""
        return np.stack([self.rng(dict(mode=1, defaults=0, iseed=int(s), nmaxstreams=nu, n1=nu, n2=1,
                                       mask=np.ones(1, np.int32)))["u"][:, 0] for s in seeds])

    def poisson(self, mu, u):
        """u (nu, n) for n means mu, through the array version."""
        ival = np.full(u.shape, -999, np.int32, order="F")
        self.lib.oracle_poisson_array(len(mu), u.shape[0], f64(mu), f64(u), ival)
        return ival


def used(kw, x3d):
    """Largest index of the uniforms the call reads: the 100 of the Poisson draws, then one per born and dying cloud."""
    births, deaths = x3d[kw["kidia"] - 1:kw["kfdia"], 2:4].T
    return int(100 + max(0.0, births.max(), (births + deaths).max()))


def reach(kw, out):
    s = slice(kw["kidia"] - 1, kw["kfdia"])
    kt, x, mf0, area = kw["ktype"][s], out["x3d"][s], kw["pclmf"][s], kw["cell_area"][s]
    deep, rdxy = kt == 1, 1.0 / area
    eps = fx.EPS_SP * rdxy
    n0, n1 = kw["pclnum"][s], out["pclnum"][s]
    c = {"deep": deep, "first guess": deep & (n0 < eps) & (mf0 == 0.0), "births": deep & (x[:, 2] > 0), "deaths": x[:, 3] > 0,
         "negative count after the cap": (x[:, 2] < 0) | (x[:, 3] < 0), "mean >= 300": np.maximum(x[:, 0], x[:, 8]) >= 300.0,
         "number > 0 and <= eps": (n1 > 0) & (n1 <= eps), "number at eps": n1 == eps, "flux removed": (mf0 > 0) & (out["pclmf"][s] == 0),
         "clnum set to 0": deep & (n1 * area > 0) & (out["clnum"][s] == 0), "not deep": ~deep}
    return ", ".join(f"{k} {int(v.sum())}" for k, v in c.items())


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o, meta = Oracle(lib), {}
    n, c = np.zeros(3, np.int32), np.zeros(2)
    o.lib.oracle_rng_constants(n, c)
    if n[0] != 5120:
        raise AssertionError(f"NMaxStreams0 is {n[0]}, the buffers of this harness hold 5120")
    const = dict(deep_mean_mf=o.par[0], deep_mean_tau=o.par[1], nmaxstreams0=int(n[0]), a0=int(n[1]), a=int(n[2]), m=c[0], scale=c[1])
    print("RESULT constants set by ICON:", {k: float(v) for k, v in const.items()})

    def bank(case, inp, out, sp=(), **info):
        bad = [k for k, v in out.items() if not np.isfinite(v).all()]
        if bad:
            raise AssertionError(f"{case}: non-finite {bad}")
        np.savez_compressed(out_dir / f"{case}.npz", **{f"in_{k}": v for k, v in inp.items()}, **{f"out_{k}": v for k, v in out.items()})
        meta[case] = dict(sp=list(sp), **info)

    def deep_case(name, kw, params, sp=()):
        out = o.deep(kw)
        s, kt = slice(kw["kidia"] - 1, kw["kfdia"]), kw["ktype"]
        plain = o.deep(kw, lx3d=0)
        skip = np.ones(len(kt), bool)
        skip[s] = False
        ok = all(same(plain[k], out[k]) for k in DEEP_OUT)
        ok &= all(same(out[k][skip], np.asarray(kw[k])[skip]) for k in ("pclnum", "pclmf")) and bool((out["x3d"][skip] == fx.SENT).all())
        # RULES.md G4: with deaths < 0 after the cap ICON reads births + 100 uniforms but has generated fewer; the rest is left
        # from the column before.  Such a column is only allowed behind one with the same seed that generated enough.
        births, total = out["x3d"][s, 2], out["x3d"][s, 2] + out["x3d"][s, 3]
        for j in np.flatnonzero(births > np.maximum(total, 0)):
            if j == 0 or kw["lseed"][s][j - 1] != kw["lseed"][s][j] or total[j - 1] < births[j]:
                raise AssertionError(f"{name}: column {j} reads uniforms ICON did not generate")
        u = o.stream(kw["lseed"], used(kw, out["x3d"]))
        bank("deep_" + name, {**kw, "u": u}, out, sp, params=list(map(float, params)))
        print(f"RESULT deep_{name}: {len(kt)} columns, uniforms to index {u.shape[1]}; same without extra_3d, state outside the range kept: {ok}")
        print(f"  reach deep_{name}: {reach(kw, out)}")
        return ok

    good = True
    cases = {**fx.DEEP, "cap": lambda: fx.cap(o.stream, o.poisson)}
    for name, make in cases.items():
        params = fx.OTHER_PARAMS if name == "other_params" else o.par
        o.lib.oracle_set_params(*params)
        good &= deep_case(name, make(), params, fx.SP.get(name, ()))
        o.lib.oracle_set_params(*o.par)

    x = o.deep(fx.cap(o.stream, o.poisson))["x3d"][:, 2:4].astype(int).tolist()
    want = [[n - int(np.ceil(e * (n + 50))) for n in c] for c in fx.CAP for e in [max(sum(c) + 100, 5120) / 5120 - 1]]
    print(f"RESULT cap: drawn counts {fx.CAP} leave {x}: {'AS THE FORMULA OF :213-219' if x == want else 'NOT AS EXPECTED'}")
    good &= x == want
    kw = [fx.ensemble(*np.array([fx.PRIMER, fx.FEW_DEATHS]).T, [other, 12]) for other in (12, 11, 13)]
    flux = [float(o.deep(k)["pclmf"][1]) for k in kw]
    ok = len(set(flux)) == 3
    print(f"RESULT stale uniforms: the same cell (births, deaths {fx.FEW_DEATHS}) behind cells with seeds 12 (its own), 11, 13: {flux}: "
          f"{'DEPENDS ON THE CELL BEFORE (ICON defect; banked behind its own seed only)' if ok else 'NOT AS EXPECTED'}")
    good &= ok

    seq, state = [], {}
    for kw in fx.evolve_forcing():
        seq.append({**kw, **state})
        res = o.deep(seq[-1])
        state = {k: res[k] for k in ("pclnum", "pclmf")}
        seq[-1]["res"] = res
    flat = {k: np.concatenate([s[k] for s in seq]) for k in (*DEEP_IN, "pclnum", "pclmf")}
    flat.update(kidia=1, kfdia=len(flat["mfb"]), ptsphy=fx.DT)
    once = o.deep(flat)
    ok = all(same(once[k], np.concatenate([s["res"][k] for s in seq])) for k in once)
    print(f"RESULT evolve: {len(seq)} steps one after another vs all columns in one call: {'BITWISE' if ok else 'DIFFERENT'}")
    good &= ok and deep_case("evolve", flat, o.par)

    for name, kw in fx.rng_cases().items():
        bank("rng_" + name, kw, o.rng(kw))
    full = o.stream([20261224, -7, 3], 5120)
    ok = all(same(o.stream([20261224, -7, 3], m), full[:, :m]) for m in (1, 100, 137, 5119))
    u = np.concatenate([np.load(f)["out_u"].ravel() for f in sorted(out_dir.glob("rng_1d_full*.npz"))])
    print(f"RESULT stream: element k does not depend on nmaxstreams (1, 100, 137, 5119, 5120): {ok}; all u in [0, 1): "
          f"{bool((u >= 0).all() and (u < 1).all())}")
    good &= ok and bool((u >= 0).all() and (u < 1).all())

    g = fx.poisson_grid()
    bank("poisson_grid", g, dict(count=o.poisson(**g)))
    mu = np.array(fx.TIE_MEANS)
    q = np.array([1e-4, 0.1, 0.5, 0.9, 0.9999])[:, None] * np.ones(mu.size)
    k = np.maximum(o.poisson(mu, q), o.poisson(mu, 0.0 * q) + 1)
    lo, hi = np.zeros(q.shape, np.int64), np.full(q.shape, 1.0 - 2.0 ** -53).view(np.int64)      # bisection over the doubles
    while (hi - lo > 1).any():
        mid = lo + (hi - lo) // 2
        up = o.poisson(mu, mid.view(np.float64)) >= k
        lo, hi = np.where(up, lo, mid), np.where(up, mid, hi)
    u = np.concatenate([lo.view(np.float64), hi.view(np.float64), (hi + 1).view(np.float64)])
    cnt = o.poisson(mu, u)
    ok = bool((cnt[:5] < k).all() and (cnt[5:] >= np.tile(k, (2, 1))).all())
    print(f"RESULT poisson ties: {k.size} smallest uniforms that give count k, both neighbours banked, a lower count just below: {ok}")
    good &= ok
    bank("poisson_ties", dict(mu=mu, u=u), dict(count=cnt))
    s = fx.poisson_sweep()
    ival = np.full(s["mu"].size, -999, np.int32)
    o.lib.oracle_poisson_scalar(ival.size, s["mu"], s["u"], ival)
    ok = same(ival, np.array([o.poisson(s["mu"][j:j + 1], s["u"][j:j + 1, None])[0, 0] for j in range(ival.size)], np.int32))
    z = (ival - s["mu"]) / np.sqrt(s["mu"])
    big = s["mu"] > 5.0
    print(f"RESULT poisson sweep: scalar and array version agree: {ok}; for {int(big.sum())} means above 5 the normalised draws have"
          f" mean {z[big].mean():+.3f}, standard deviation {z[big].std():.3f}")
    good &= ok
    bank("poisson_sweep", s, dict(count=ival))
    (out_dir / "meta.json").write_text(json.dumps(dict(constants={k: float(v) for k, v in const.items()}, cases=meta), indent=1) + "\n")
    print(f"RESULT fixtures {out_dir.name}: {len(meta)} cases, all checks {'PASSED' if good else 'NOT PASSED'}")
    return 0 if good else 1


def cmd_replay(lib, fix_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o, n = Oracle(lib, replay=True), 0
    meta = json.loads((fix_dir / "meta.json").read_text())
    for name in (c for c in meta["cases"] if c.startswith("deep_")):
        z = dict(np.load(fix_dir / f"{name}.npz"))
        kw = {k[3:]: v if v.ndim else v.item() for k, v in z.items() if k.startswith("in_")}
        o.lib.oracle_set_params(*meta["cases"][name]["params"])
        out = o.deep(kw, u=kw["u"])
        np.savez_compressed(out_dir / f"{name}.npz", **{k: v for k, v in z.items() if k.startswith("in_")}, **{f"out_{k}": v for k, v in out.items()})
        n += 1
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"RESULT replay: {n} deep cases rerun from the banked uniforms")
    return 0


def cmd_planted(lib, fix_dir):
    o, good = Oracle(lib, replay=True), True
    # the first flux draw of a cell: k = 101 for births, k = 101 + births (births < 0 after the cap) for deaths
    for name, pick in (("deep_mixed", lambda b, d: int(np.argmax(b))), ("deep_large", lambda b, d: int(np.flatnonzero((b < 0) & (d > 0))[0]))):
        z = np.load(fix_dir / f"{name}.npz")
        kw = {k[3:]: z[k] if z[k].ndim else z[k].item() for k in z.files if k.startswith("in_")}
        births, deaths = z["out_x3d"][:, 2:4].T
        i = pick(births, deaths)
        first, changed = int(100 + min(births[i], 0)), []
        for k in (first, first - 1):                 # 0-based index of that draw, and the element before it
            u = kw["u"].copy()
            u[i, k] = u[i, k] * 0.5
            changed.append(np.flatnonzero(o.deep(kw, u=u)["pclmf"] != z["out_pclmf"]).tolist())
        ok = changed == [[i], []]
        good &= ok
        print(f"RESULT control {name}: births {births[i]:.0f}, deaths {deaths[i]:.0f} in cell {i}: uniform {first + 1} halved changes the flux of"
              f" cells {changed[0]}, uniform {first} halved of cells {changed[1]}: {'AS EXPECTED' if ok else 'WRONG'}")
    return 0 if good else 1


def cmd_compare(a, b, sp, only):
    na, nb = (sorted(f.name for f in d.glob(f"{only}*.npz")) for d in (a, b))
    text, text_b = ((d / "meta.json").read_text() for d in (a, b))
    meta = json.loads(text)["cases"]
    if not na or na != nb or text != text_b or sorted(c for c in meta if c.startswith(only)) != [f[:-4] for f in na]:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS OR META DIFFER")
        return 1
    n, differ, wrong = 0, set(), []
    for f in na:
        za, zb = np.load(a / f), np.load(b / f)
        if set(za.files) != set(zb.files) or not any(k.startswith("out_") for k in za.files):
            wrong.append(f)
            continue
        for k in za.files:
            x, y = za[k], zb[k]
            if k.startswith("in_") or x.shape != y.shape or x.dtype != y.dtype:
                wrong += [] if same(x, y) else [f"{f}:{k}"]
            elif not same(x, y):
                differ.add(f"{f[:-4]}:{k[4:]}")
                print(f"  {f[:-4]} {k}: NOT bitwise ({int((x != y).sum())} of {x.size} values differ)")
            n += k.startswith("out_")
    head = (f"RESULT compare {a.name} vs {b.name}: {n - len(differ)}/{n} output arrays bitwise equal"
            + (f"; STRUCTURE OR INPUT MISMATCH in {wrong}" if wrong else ""))
    want = {f"{c}:{k}" for c, m in meta.items() for k in m["sp"]} if sp else set()
    ok = differ == want and not wrong
    if sp:
        print(head + (f"; {len(differ)} differ, exactly the declared single-precision set -> SP SET MATCHES" if ok
                      else f" -> SP SET MISMATCH (undeclared {sorted(differ - want)}; declared but equal {sorted(want - differ)})"))
    else:
        print(head + (" -> BITWISE" if ok else " -> NOT BITWISE"))
    return 0 if ok else 1


def cmd_coverage(gcov_dir, scheme):
    rows, bad = json.loads(scheme.read_text())["routines"], 0
    for file in sorted({r["file"] for r in rows}):
        never, untaken, ran, src = {}, {}, set(), None
        for ln in (gcov_dir / (Path(file).name + ".gcov")).read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                src = (int(m.group(2)), m.group(3).strip())
                if m.group(1).strip() in ("#####", "====="):
                    never[src[0]] = src[1]
                elif m.group(1).strip()[0].isdigit():
                    ran.add(src[0])
            elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
                untaken[src[0]] = src[1]
        here = sorted((r for r in rows if r["file"] == file), key=lambda r: r["line"])
        for r, end in zip(here, [x["line"] for x in here[1:]] + [10**9]):
            nv = {k: v for k, v in never.items() if r["line"] <= k < end}
            ut = {k: v for k, v in untaken.items() if r["line"] <= k < end and k not in nv}
            done, na = sum(r["line"] <= k < end for k in ran), r["note"].startswith("not applicable")
            bad += (done > 0) == na or not (done or nv)     # an empty or foreign gcov file must not look like full coverage
            print(f"RESULT coverage {r['name']} ({Path(file).name}:{r['line']}): {done} lines executed, {len(nv)} never executed, "
                  f"{len(ut)} executed lines with an untaken branch{' (not applicable, not called)' if na else ''}")
            for lab, d in () if na else (("never-executed", nv), ("untaken-branch", ut)):
                for k, v in sorted(d.items()):
                    print(f"  UNCOVERED {lab} :{k}: {v[:120]}")
    print(f"RESULT coverage: {'every ported routine ran, no other did' if not bad else f'{bad} ROUTINES WRONG OR WITHOUT DATA'}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for cmd, names in (("fixtures", "lib out"), ("replay", "lib fix out"), ("planted", "lib fix"), ("compare", "a b"), ("coverage", "gcov scheme")):
        s = sp.add_parser(cmd)
        for n in names.split():
            s.add_argument(n, type=Path)
        if cmd == "compare":
            s.add_argument("--sp", action="store_true")
            s.add_argument("--only", default="")
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, a.out)
    if a.cmd == "replay":
        return cmd_replay(a.lib, a.fix, a.out)
    if a.cmd == "planted":
        return cmd_planted(a.lib, a.fix)
    if a.cmd == "compare":
        return cmd_compare(a.a, a.b, a.sp, a.only)
    return cmd_coverage(a.gcov, a.scheme)


if __name__ == "__main__":
    sys.exit(main())
