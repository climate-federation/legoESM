"""ICON stochastic shallow convection compiled-oracle harness (compute node, through
scripts/cluster/icon_physics/build_run_stoch_shallow_oracle.sbatch).

  fixtures LIB OUT_DIR            run every case of fixtures.py; bank inputs as passed (in_*; in_u: the generator's numbers
                                  that the cells read, for the replay and the port) and results (out_*)
  replay LIB FIX_DIR OUT_DIR      rerun the cases of FIX_DIR with the banked uniforms in place of the generator; the ones
                                  that are stored as never read are handed out as NaN
  planted LIB FIX_DIR             control of the replay: one changed uniform must change the cells that read it, no other
  single LIB FIX_DIR              every cell alone in its own call: same result, except the cells listed as "left_over"
  compare DIR_A DIR_B [--sp] [--only PREFIX]
                                  bitwise comparison of every array; file sets, keys and inputs must agree.  With --sp
                                  the outputs that differ must be exactly those tagged sp in fixtures.py
  coverage GCOV_DIR SCHEME_JSON   never-executed lines and untaken branches per routine

Verdict lines start with RESULT.  Bitwise = identical bytes, shape and dtype."""
import argparse
import ctypes as C
import json
import math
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
ENTRIES = {"init": [d_, i_, _D, _D, _D], "set_params": [_D], "poisson": [i_, _D, _D, _I], "gamma": [i_, _D, _D], "stream": [i_, i_, _D, _I],
           "shallow": [i_] * 8 + [d_, _D, _I] + [_D] * 5 + [_I, _I, _D, _D] + [_D] * 7}
PARAMS = ("k_wei", "kinv", "alpha_mf", "beta_mf", "m0", "C1", "active_fraction", "mavg1")
IN = ("pgeoh", "mbas_con", "mfb", "shfl", "lhfl", "temp_s", "dh", "ktype", "lseed", "cell_area")
OUT = (*fx.STATE, "mfp", "clnum")
NMAX = 5120                                   # NMaxStreams0, checked in Oracle.stream
# columns of x3d (extra_3d(:,1:20,2) of mo_stoch_sde.f90:498-517): Poisson means, counts after the cap, in the order of the draws
MEANS, COUNTS, DRAWS = (1, 19, 0, 18), (6, 7, 4, 5), (1, 50, 100, 150)


def f64(x):
    return np.array(x, dtype=np.float64, order="F", copy=True)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def cell(kw, j):
    """The call kw for cell j alone."""
    return {k: v[j:j + 1] if isinstance(v, np.ndarray) else v for k, v in kw.items()} | {"kidia": 1, "kfdia": 1}


class Oracle:
    def __init__(self, libpath, replay=False):
        self.lib = C.CDLL(str(libpath))
        for name, types in ENTRIES.items():
            if replay and name == "stream":
                continue
            fn = getattr(self.lib, "oracle_" + name)
            fn.restype, fn.argtypes = None, types
        self.par, self.const, klev = np.zeros(8), np.zeros(2), 60
        self.lib.oracle_init(1.0e4, klev, f64(1.0e5 * (np.arange(klev) + 0.5) / klev), self.par, self.const)

    def set_params(self, p):
        self.lib.oracle_set_params(f64(p))

    def run(self, kw, u=None, lx3d=1):
        """One call of shallow_stoch_sde: outputs (state after the call) and, with lx3d, the 20 diagnostics (n, 20)."""
        n = len(kw["mfb"])
        inp = {k: np.asfortranarray(kw[k]).copy(order="F") for k in IN}
        u = np.full((n, 1), np.nan, order="F") if u is None else f64(u)
        before = {k: v.copy(order="F") for k, v in inp.items()} | {"u": u.copy(order="F")}
        out = {k: f64(kw[k]) for k in fx.STATE} | {k: np.full(n, fx.SENT) for k in ("mfp", "clnum")}
        x3d = np.full((n, 20, 3), fx.SENT, order="F")
        self.lib.oracle_shallow(n, kw["klev"], kw["kidia"], kw["kfdia"], lx3d, kw["lspinup"], kw["lgrayzone"], u.shape[1], kw["ptsphy"],
                                *(inp[k] for k in IN), u, *(out[k] for k in OUT), x3d)
        if not all(same(v, before[k]) for k, v in (inp | {"u": u}).items()) or not (x3d[..., ::2] == fx.SENT).all():
            raise AssertionError("an INTENT(IN) argument or the unused part of extra_3d changed")
        if not lx3d and not (x3d == fx.SENT).all():
            raise AssertionError("diagnostics written although luse3d is .FALSE.")
        outside = np.ones(n, bool)
        outside[kw["kidia"] - 1:kw["kfdia"]] = False
        if not all(same(out[k][outside], np.asarray(kw[k])[outside]) for k in fx.STATE) or not (x3d[outside] == fx.SENT).all():
            raise AssertionError("state or diagnostics changed outside the range of cells")
        for k in ("mfp", "clnum"):                     # INTENT(OUT), never set outside the range: undefined, filler
            out[k][outside] = fx.SENT
        return out | ({"x3d": x3d[:, :, 1].copy()} if lx3d else {})

    def stream(self, seeds, nu):
        """Uniforms 1..nu of each seed, as the first uniform_distribution call after initialize gives them."""
        out, nmax = np.empty((len(seeds), nu)), np.zeros(1, np.int32)
        for j, s in enumerate(seeds):
            u = np.full(nu, np.nan)
            self.lib.oracle_stream(int(s), nu, u, nmax)
            out[j] = u
        if nmax[0] != NMAX or nu > NMAX or not ((out >= 0) & (out < 1)).all():
            raise AssertionError(f"generator: NMaxStreams0 {nmax[0]}, {nu} numbers asked, or a number outside [0, 1)")
        return out

    def poisson(self, mu, u):
        ival = np.full(len(mu), -999, np.int32)
        self.lib.oracle_poisson(len(mu), f64(mu), f64(u), ival)
        return ival

    def drawn(self, kw, x3d=None):
        """The four counts of each cell as drawn, before the cap: ICON's Poisson routine at ICON's own means."""
        x3d = self.run(kw)["x3d"] if x3d is None else x3d
        u = self.stream(kw["lseed"], 150)
        x3d = np.where(x3d == fx.SENT, 0.0, x3d)               # cells outside the range
        return np.stack([self.poisson(x3d[:, m], u[:, k - 1]) for m, k in zip(MEANS, DRAWS)], axis=1)


def shallow_cells(kw):
    return (kw["ktype"] == 2) | ((kw["lgrayzone"] == 1) & (kw["ktype"] == 1))


def uniforms(kw, counts):
    """Which uniforms each cell reads and how many ICON generates for it, from the counts after the cap (F1 to F3 of vote A).
    Returns the mask (n, 5120), the largest index read for a cloud, the numbers generated, and the spin-up flag."""
    n, shallow = len(counts), shallow_cells(kw)
    spin = (kw["lspinup"] == 1) & shallow & (kw["pclnum_a"] + kw["pclnum_p"] == 0.0)
    read, last = np.zeros((n, NMAX), bool), np.zeros(n, int)
    read[:, np.array(DRAWS) - 1] = True
    read[spin, 199:201] = True
    for j in range(n):
        k = 200 + int(spin[j])
        for m in counts[j].astype(int):
            if m > 0:
                if k < 0 or k + m > NMAX:
                    raise AssertionError(f"cell {j} reads uniforms {k + 1} to {k + m}: outside 1 to {NMAX}")
                read[j, k:k + m] = True
                last[j] = max(last[j], k + m)
            k += m
    return read, last, np.maximum(200 + spin + counts.sum(axis=1).astype(int), 200), spin


def left_over(kw, last, generated, spin):
    """Cells that read numbers ICON has not generated for them (RULES.md G3, G4).  Each must stand directly behind a cell
    with the same seed that generated enough numbers; anything else is refused."""
    s = np.flatnonzero(spin | (last > generated))
    for j in s:
        need = max(201 if spin[j] else 0, last[j] if last[j] > generated[j] else 0)
        if j < kw["kidia"] or j >= kw["kfdia"] or kw["lseed"][j - 1] != kw["lseed"][j] or generated[j - 1] < need:
            raise AssertionError(f"cell {j} reads numbers ICON did not generate for it and that are not its own stream")
    return s


def capped(drawn, spin, shallow):
    """The cap of :405-412 and :529-534 recomputed in Python (control of the counts, not the source of any banked value)."""
    idx = 200 + spin
    total = idx + drawn.sum(axis=1)
    e = np.where(total > NMAX, total / NMAX - 1.0, 0.0)
    offset = idx * np.where(shallow, 0.25, 0.5)
    out = drawn - np.ceil(e[:, None] * (drawn + offset[:, None]))
    out[~shallow, 0] = out[~shallow, 2] = 0
    return out


def reach(kw, out, drawn, spin, left):
    s, sh, x = slice(kw["kidia"] - 1, kw["kfdia"]), shallow_cells(kw), out["x3d"]
    n = x[:, list(COUNTS)]
    eps = fx.EPS_SP * (1.0 / kw["cell_area"])
    m2 = x[:, 15] * math.gamma(2.25)
    c = {"shallow branch": sh, "births a": n[:, 0] > 0, "deaths a": n[:, 1] > 0, "births p": n[:, 2] > 0, "deaths p": n[:, 3] > 0,
         "deaths in the other branch": ~sh & (n[:, 1] + n[:, 3] > 0), "capped": drawn.sum(axis=1) + 200 + spin > NMAX, "a count < 0": (n < 0).any(axis=1),
         "mean >= 300": (x[:, list(MEANS)] >= 300.0).any(axis=1), "spin-up": spin, "left-over numbers": np.isin(np.arange(len(sh)), left),
         "flux downward": sh & ((kw["shfl"] >= 0) | (kw["lhfl"] >= 0)), "mavg2 at 10000": sh & (np.abs(m2 / 1.0e4 - 1.0) < 1e-12),
         "active number at eps": out["pclnum_a"] == eps, "clnum set to 0": (out["pclnum_a"] + out["pclnum_p"] > 0) & (out["clnum"] == 0),
         "flux removed a": (kw["pclmf_a"] > 0) & (out["pclmf_a"] == 0), "flux removed p": (kw["pclmf_p"] > 0) & (out["pclmf_p"] == 0),
         "limited death mean": (kw["pclnum_a"] > eps) & (x[:, 19] >= 0.999999 * kw["pclnum_a"] * kw["cell_area"])}
    return ", ".join(f"{k} {int(v[s].sum())}" for k, v in c.items())


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o, meta = Oracle(lib), {}
    default = o.par.copy()
    print("RESULT parameters set by ICON:", dict(zip(PARAMS, default.tolist())), "alv, cpd", o.const.tolist())

    def bank(case, inp, out, **info):
        bad = [k for k, v in out.items() if not np.isfinite(v).all()]
        if bad:
            raise AssertionError(f"{case}: non-finite {bad}")
        np.savez_compressed(out_dir / f"{case}.npz", **{f"in_{k}": v for k, v in inp.items()}, **{f"out_{k}": v for k, v in out.items()})
        meta[case] = info

    def shallow_case(name, kw, params):
        out = o.run(kw)
        ok = all(same(v, out[k]) for k, v in o.run(kw, lx3d=0).items())
        inside = slice(kw["kidia"] - 1, kw["kfdia"])
        counts = np.zeros((len(kw["mfb"]), 4))
        counts[inside] = out["x3d"][inside][:, COUNTS]
        read, last, generated, spin = uniforms(kw, counts)
        left = left_over(kw, last, generated, spin)
        drawn = o.drawn(kw, out["x3d"])
        ok &= same(capped(drawn, spin, shallow_cells(kw))[inside], counts[inside])
        for j in left:                                     # the cell before holds the numbers this one reads
            read[j - 1] |= read[j]
        nu = int(max(last.max(), generated.max(), 201 if spin.any() else 200))
        u = np.where(read[:, :nu], o.stream(kw["lseed"], nu), fx.SENT)
        bank("shallow_" + name, {**kw, "u": u}, out, sp=list(fx.SP.get(name, ())), params=list(map(float, params)), left_over=left.tolist())
        print(f"RESULT shallow_{name}: {len(kw['mfb'])} cells, {int(read.sum())} uniforms kept, largest index {nu}; same without extra_3d, counts after "
              f"the cap as recomputed: {ok}")
        print(f"  reach shallow_{name}: {reach(kw, out, drawn, spin, left)}")
        return ok, out

    good = True
    for name, make in {**fx.CASES, "cap": lambda: fx.cap(o)}.items():
        params = fx.OTHER_PARAMS if name == "other_params" else default
        o.set_params(params)
        ok, out = shallow_case(name, make(), params)
        good &= ok
        o.set_params(default)
        if name == "large":                                # Weibull: mean flux of the born clouds against the scale ICON gives them
            x = out["x3d"]
            b = x[:, 6] > 0
            r = (x[b, 12] * fx.large()["cell_area"][b]).sum() / (x[b, 6] * x[b, 15] * math.gamma(2.25)).sum()
            print(f"RESULT cloud flux: {int(x[b, 6].sum())} born active clouds of shallow_large have {r:.4f} of the mean mavg2 of their distribution")
        if name == "cap":
            c = out["x3d"][:, COUNTS].astype(int)
            print(f"RESULT cap: drawn totals {[t + 200 for _, t in fx.CAP]} leave {(c.sum(axis=1) + 200).tolist()}, counts {c.tolist()}")

    # a spin-up behind cells with other seeds: which number decides the passive count?
    kw = fx.spinup()
    pair = [{k: v[:2].copy() if isinstance(v, np.ndarray) else v for k, v in kw.items()} | {"kfdia": 2} for _ in range(3)]
    for q, other in zip(pair, (12, 11, 13)):
        q["mfb"][1], q["cell_area"][1] = 0.1, 4.0e8
        q["lseed"][:] = other, 12
    num = [(o.run(q)["pclnum_p"][1] * 4.0e8).round(6).item() for q in pair]
    ok = len(set(num)) == 3
    print(f"RESULT spin-up defect: passive clouds of the same cell (seed 12) behind cells with seeds 12, 11, 13: {num}: "
          f"{'DEPENDS ON THE CELL BEFORE (ICON defect; banked behind its own seed only)' if ok else 'NOT AS EXPECTED'}")
    good &= ok

    # the guard must refuse a cell before with another seed, and one that generated too few numbers
    few = fx.few_deaths()
    refused = []
    for what in ("other seed", "too few numbers", "as banked"):
        q = {k: v[:2].copy() if isinstance(v, np.ndarray) else v for k, v in few.items()} | {"kfdia": 2}
        if what == "other seed":
            q["lseed"][0] += 1
        if what == "too few numbers":
            q["mfb"][0] = 0.0
        x = o.run(q)["x3d"]
        try:
            left_over(q, *uniforms(q, x[:, COUNTS])[1:])
            refused.append(False)
        except AssertionError:
            refused.append(True)
    ok = refused == [True, True, False]
    print(f"RESULT control guard: refuses the cell before with another seed, with too few numbers, and accepts the banked pair: {'AS EXPECTED' if ok else refused}")
    good &= ok

    seq, state = [], {}
    for kw in fx.evolve_forcing():
        seq.append({**kw, **state})
        seq[-1]["res"] = res = o.run(seq[-1])
        state = {k: res[k] for k in fx.STATE}
    flat = {k: np.concatenate([s[k] for s in seq]) if isinstance(v, np.ndarray) else v for k, v in seq[0].items() if k != "res"}
    flat["kfdia"] = len(flat["mfb"])
    once = o.run(flat)
    ok = all(same(once[k], np.concatenate([s["res"][k] for s in seq])) for k in once)
    print(f"RESULT evolve: {len(seq)} steps one after another vs all cells in one call: {'BITWISE' if ok else 'DIFFERENT'}")
    good &= ok and shallow_case("evolve", flat, default)[0]

    x = fx.gamma_args([default, fx.OTHER_PARAMS])
    g = np.empty(x.size)
    o.lib.oracle_gamma(x.size, x, g)
    py = np.array([math.gamma(v) for v in x])
    print(f"RESULT gamma: {x.size} arguments banked; Python's math.gamma differs at {int((py != g).sum())}")
    bank("gamma", dict(x=x), dict(gamma=g), sp=[])
    const = dict(zip((*PARAMS, "alv", "cpd"), [*default.tolist(), *o.const.tolist()]))
    (out_dir / "meta.json").write_text(json.dumps(dict(constants=const, cases=meta), indent=1) + "\n")
    print(f"RESULT fixtures {out_dir.name}: {len(meta)} cases, all checks {'PASSED' if good else 'NOT PASSED'}")
    return 0 if good else 1


def load(fix_dir, name):
    z = dict(np.load(fix_dir / f"{name}.npz"))
    return z, {k[3:]: v if v.ndim else v.item() for k, v in z.items() if k.startswith("in_")}


def shallow_cases(fix_dir):
    meta = json.loads((fix_dir / "meta.json").read_text())
    return meta, {c: m for c, m in meta["cases"].items() if c.startswith("shallow_")}


def cmd_replay(lib, fix_dir, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib, replay=True)
    meta, cases = shallow_cases(fix_dir)
    for name, m in cases.items():
        z, kw = load(fix_dir, name)
        o.set_params(m["params"])
        out = o.run(kw, u=np.where(kw["u"] == fx.SENT, np.nan, kw["u"]))
        np.savez_compressed(out_dir / f"{name}.npz", **{k: v for k, v in z.items() if k.startswith("in_")}, **{f"out_{k}": v for k, v in out.items()})
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"RESULT replay: {len(cases)} cases rerun from the banked uniforms, NaN in place of those marked as never read")
    return 0


def cmd_planted(lib, fix_dir):
    o, good = Oracle(lib, replay=True), True

    def changed(name, i, k):
        """Cells whose results change when uniform k (1-based) of cell i is halved, or, if it is one marked as never read,
        when it is 0.25 or 0.75 in place of NaN."""
        z, kw = load(fix_dir, name)
        old, cells = kw["u"][i, k - 1], set()
        for new in (0.25, 0.75) if old == fx.SENT else (0.5 * old,):
            u = np.where(kw["u"] == fx.SENT, np.nan, kw["u"])
            u[i, k - 1] = new
            out = o.run(kw, u=u)
            cells |= {int(j) for q in OUT for j in np.flatnonzero(out[q] != z["out_" + q])}
        return sorted(cells)

    def report(name, i, wants, note=""):
        got = {k: changed(name, i, k) for k in wants}
        ok = got == wants
        print(f"RESULT control {name} cell {i}{note}: uniform changed -> cells that change: {got}: {'AS EXPECTED' if ok else f'WRONG, expected {wants}'}")
        return ok

    z, _ = load(fix_dir, "shallow_large")
    n = z["out_x3d"][:, COUNTS].astype(int)
    i = int(np.flatnonzero((n > 0).all(axis=1) & (z["in_ktype"] == 2))[0])
    first = 201 + np.concatenate([[0], np.cumsum(n[i])])
    good &= report("shallow_large", i, {**{k: [i] for k in (1, 50, 100, 150)}, **{int(k): [i] for k in first[:4]}, int(first[4] - 1): [i]},
                   f" (counts {n[i].tolist()})")
    i = int(np.flatnonzero((n[:, 0] < 0) & (n[:, 1] > 0))[0])                    # deaths then start before u(201)
    good &= report("shallow_large", i, {int(200 + n[i, 0]): [], int(201 + n[i, 0]): [i]}, f" (counts {n[i].tolist()})")
    # spin-up: ICON takes the passive count from u(201) of the cell BEFORE, the cell's own u(201) is never used
    z, _ = load(fix_dir, "shallow_spinup")
    i = len(z["in_ktype"]) - 1
    good &= report("shallow_spinup", i, {200: [i], 201: []}, " (spin-up)") and report("shallow_spinup", i - 1, {201: [i - 1, i]}, " (the cell before it)")
    return 0 if good else 1


def cmd_single(lib, fix_dir):
    o, good, n = Oracle(lib), True, 0
    for name, m in shallow_cases(fix_dir)[1].items():
        z, kw = load(fix_dir, name)
        o.set_params(m["params"])
        differ = [j for j in range(kw["kidia"] - 1, kw["kfdia"])
                  if not all(same(v, z["out_" + k][j:j + 1]) for k, v in o.run(cell({k: v for k, v in kw.items() if k != "u"}, j)).items())]
        good &= differ == m["left_over"]
        n += kw["kfdia"] - kw["kidia"] + 1
        if differ or m["left_over"]:
            print(f"RESULT single {name}: cells that differ when called alone {differ}; listed as reading left-over numbers {m['left_over']}")
    print(f"RESULT single: {n} cells called alone: {'BITWISE except exactly the listed cells' if good else 'NOT AS LISTED'}")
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
    commands = {"fixtures": (cmd_fixtures, "lib out"), "replay": (cmd_replay, "lib fix out"), "planted": (cmd_planted, "lib fix"),
                "single": (cmd_single, "lib fix"), "compare": (cmd_compare, "a b"), "coverage": (cmd_coverage, "gcov scheme")}
    for cmd, (_, names) in commands.items():
        s = sp.add_parser(cmd)
        for n in names.split():
            s.add_argument(n, type=Path)
        if cmd == "compare":
            s.add_argument("--sp", action="store_true")
            s.add_argument("--only", default="")
    a = vars(ap.parse_args())
    return commands[a.pop("cmd")][0](*a.values())


if __name__ == "__main__":
    sys.exit(main())
