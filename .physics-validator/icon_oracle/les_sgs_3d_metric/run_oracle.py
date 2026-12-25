"""Run the compiled ICON 3-D LES turbulence oracle, compare two runs, read the coverage.

    python run_oracle.py fixtures <liboracle.so> <outdir> [--inputs <dir>] [--unpinned]
    python run_oracle.py compare <dirA> <dirB> [--undefined]
    python run_oracle.py probe <liboracle.so> kh_ie|tke_bounds
    python run_oracle.py coverage <gcov file> <scheme json>
    python run_oracle.py budget <fixture dir>

``fixtures`` writes grid.npz, metrics_<set>.npz and one file per case: ``in_*`` inputs, ``set_*`` settings, ``out_*``
ICON's arrays after each routine of the driver's sequence.  Every case also runs ICON's own driver once from the same
inputs; its results must equal the step-by-step ones bit for bit.  ``--inputs`` reads the inputs of an earlier run (the
bank) instead of making them, so a rerun does not depend on this machine's numpy.
"""
import argparse
import ctypes
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fixtures as fx  # noqa: E402

I, D = ctypes.c_int, ctypes.c_double
C, E, V, K, H = "c", "e", "v", fx.NLEV, fx.NLEV + 1
GEOMETRY = dict(area=("cell_area", C, 1), c_lin_e=("c_lin_e", E, 2), e_bln_c_s=("e_bln_c_s", C, 3),
                geofac_div=("geofac_div", C, 3), cells_aw_verts=("c_intp", V, 6), edge_vert_length=("edge_vert_length", E, 2),
                **{k: (k, E, 1) for k in ("tangent_orientation", "inv_primal_edge_length", "inv_dual_edge_length",
                                          "inv_vert_vert_length")})
WINDS = dict(w_vert=(V, H), w_ie=(E, H), u_vert=(V, K), v_vert=(V, K), u_iv=(V, H), v_iv=(V, H),
             D_11_ie=(E, H), D_12_ie=(E, H), D_13_ie=(E, H), div_c=(C, K), km_c=(C, K), km_iv=(V, H), km_ie=(E, H))
# (step of les_step, {banked name: (array of les_io, entity, columns)}); seen<i> = i-th array given to sync_patch_array
BEGIN = (0, dict(theta=("theta", C, K), theta_v=("theta_v", C, K), rho_ic=("rho_ic", C, H)))
SMAG = [(1, dict(bruvais=("bruvais", C, H))),
        (2, {**{k: (k, *s) for k, s in WINDS.items()}, "vn_ie": ("vn_ie", E, H), "vt_ie": ("vt_ie", E, H),
             "mech_prod": ("mech_prod", C, H), "kh_ic": ("kh_ic", C, H), "km_ic": ("km_ic", C, H)})]
TKE = [(3, dict(diff_tke=("diff_tke", C, H))),
       (4, {**{k: (k, *s) for k, s in WINDS.items()}, "kh_ie": ("kh_ie", E, H), "tke_new": ("tke_new", C, H),
            "tke_tracer_new": ("tke_tracer", C, K + 1), "kh_ic": ("kh_ic", C, H), "km_ic": ("km_ic", C, H)})]
WIND_DIFFUSION = [(5, dict(vn_new=("seen1", E, K), ddt_u=("ddt_u", C, K), ddt_v=("ddt_v", C, K))),
                  (6, dict(hor_tend_w=("seen1", E, K), ddt_w=("ddt_w", C, H), w_new=("w", C, H)))]
THETA = (7, dict(theta_ic=("seen1", C, H), ddt_temp=("ddt_temp", C, K)))
MOIST = [(8, dict(ddt_qv=("ddt_qv", C, K))), (9, dict(ddt_qc=("ddt_qc", C, K)))]
DRY = [(10, dict(ddt_qv=("ddt_qv", C, K), ddt_qc=("ddt_qc", C, K)))]
DRIVER = dict(ddt_u=(C, K), ddt_v=(C, K), ddt_w=(C, H), w=(C, H), ddt_temp=(C, K), ddt_qv=(C, K), ddt_qc=(C, K),
              km_ic=(C, H), kh_ic=(C, H), profiles=(H, 5))     # what ICON's driver leaves in its arguments, both closures


# cases with edge_winds: arrays that must differ from the same case without; ICON's driver cannot give them
EDGE_WINDS = ["ddt_u", "ddt_v", "ddt_w", "hor_tend_w", "profiles", "vn_new", "w_new"]
LOCAL_LEVELS = dict(diff_tke=slice(1, -1), hor_tend_w=slice(1, None))


class Oracle:
    def __init__(self, path, grid):
        self.lib, self.g = ctypes.CDLL(str(path)), grid
        self.lib.les_nseen.restype = ctypes.c_int
        self.n = {C: len(grid["c2e"]), E: len(grid["e2c"]), V: len(grid["v2c"])}

    def _index(self, name, transpose=False):
        """1-based; ICON repeats a valid neighbour (zero coefficient) where the repository pads pentagons with -1."""
        a = np.array(self.g[name])
        ok = a >= 0
        a = np.where(ok, a, a[np.arange(len(a)), ok.sum(axis=1) - 1][:, None]) + 1
        return np.asfortranarray(a.T if transpose else a, dtype=np.int32)

    def setup(self, st, unpinned=False, tke_levels=fx.NLEV + 1, alloc_kh_ie=1):
        g = self.g

        def pair(stem):
            return np.asfortranarray(np.stack([g[f"{stem}_x"], g[f"{stem}_y"]], axis=-1), dtype=np.float64)

        def rbf(k):
            return np.asfortranarray(np.stack([g[f"rbf_vec_coeff_{k}1"].T, g[f"rbf_vec_coeff_{k}2"].T], axis=1), dtype=np.float64)
        args = [self._index(k) for k in ("c2e", "e2c", "e2c2v", "v2c")]
        args += [self._index(k, True) for k in ("c2e2c2e", "e2c2e", "v2e")]
        args += [pair("primal_normal_vert"), pair("dual_normal_vert"), pair("primal_normal_cell"),
                 rbf("c"), np.asfortranarray(g["rbf_vec_coeff_e"].T, dtype=np.float64), rbf("v")]
        self.lib.les_setup(*(I(n) for n in (self.n[C], self.n[E], self.n[V], fx.NLEV, tke_levels, alloc_kh_ie)),
                           *(a.ctypes.data_as(ctypes.c_void_p) for a in args))
        self.lib.les_config_set(I(st["inwp_turb"]), I(st["vert_scheme_type"]), I(st["dry"]), I(st["sampling"]),
                                I(0 if unpinned else 1), D(st["turb_prandtl"]), D(1.0 / st["turb_prandtl"]),  # mo_les_nml.f90:184
                                D(st["km_min"]), D(st["dt"]))
        for name, (key, ent, nk) in GEOMETRY.items():
            self.put(name, g[key], ent, nk)

    def put(self, name, a, ent, nk):
        b = np.array(np.reshape(a, (self.n.get(ent, ent), nk)), dtype=np.float64, order="F")
        self.lib.les_io(name.encode(), b.ctypes.data_as(ctypes.c_void_p), I(b.shape[0]), I(nk), I(1))

    def get(self, name, ent, nk):
        b = np.zeros((self.n.get(ent, ent), nk), order="F")
        self.lib.les_io(name.encode(), b.ctypes.data_as(ctypes.c_void_p), I(b.shape[0]), I(nk), I(0))
        return np.ascontiguousarray(b)

    def step(self, k):
        self.lib.les_step(I(k))


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def load(o, metric, st, unpinned, state=None, **kw):
    o.setup(st, unpinned, **kw)
    for name, shape in {**fx.METRIC_IN, **fx.METRIC_OUT}.items():
        if name in metric:
            o.put(name, metric[name], *shape)
    for name, shape in {**fx.STATE, **fx.STATE_TKE, "mixing_length_sq": (C, H)}.items():
        if state and name in state:
            o.put(name, state[name], *shape)


def edge_winds(o, metric, state, st):
    """``vn_ie``, ``vt_ie`` as ICON's smagorinsky_model leaves them in the module arrays, from the same winds"""
    load(o, metric, {**st, "inwp_turb": fx.SMAG}, False, state)
    for step in (0, 1, 2):
        o.step(step)
    winds = {k: o.get(k, E, H) for k in ("vn_ie", "vt_ie")}
    o.step(11)
    return winds


def run_case(o, metric, state, st, unpinned):
    tke = st["inwp_turb"] == fx.IPROG
    winds = edge_winds(o, metric, state, st) if st.get("edge_winds") else {}
    load(o, metric, st, unpinned, state)
    out = {}
    for step, gets in [BEGIN] + (TKE if tke else SMAG) + WIND_DIFFUSION + [THETA] + (DRY if st["dry"] else MOIST):
        o.step(step)
        if step == 0 and unpinned:
            o.step(14)                                    # NaN in the work arrays not set so far
        if step == 4:
            for name, a in winds.items():
                o.put(name, a, E, H)
            out.update(winds)
        for name, spec in gets.items():
            out[name] = o.get(*spec)
    for name, levels in LOCAL_LEVELS.items():             # arrays local to ICON: only the levels it sets
        if name in out:
            out[name] = out[name][:, levels]
    out["profiles"] = o.get("profiles", H, 5)             # accumulated when sampling, otherwise untouched
    o.step(11)
    if unpinned:
        return out, [], 0
    load(o, metric, st, unpinned, state)                  # ICON's own driver from the same inputs
    o.step(12)
    names = dict(DRIVER, **(dict(tke_new=(C, H), tke_tracer=(C, K + 1)) if tke else dict(mech_prod=(C, H), bruvais=(C, H))))
    if winds:
        names = {k: v for k, v in names.items() if k not in EDGE_WINDS and k != "w"}
    differ = []
    for name, spec in names.items():
        if not same(o.get(name, *spec), {"w": out["w_new"], "tke_tracer": out.get("tke_tracer_new")}.get(name, out.get(name))):
            differ.append(name)
    return out, differ, len(names)


def reach(state, st, out, metric, area):
    """Points on each side of every switch on the state (MAX/MIN are branchless at -O0, gcov cannot see them), and
    points within 1 % of it.  Returns {switch side: count}; every count must be positive over the cases together."""
    n, lo, smag = {}, st["km_min"], st["inwp_turb"] == fx.SMAG
    if smag:
        kh, half = out["kh_ic"][:, 1:-1], 0.5 * out["mech_prod"][:, 1:-1]
        x = half - out["bruvais"][:, 1:-1] / st["turb_prandtl"]
        n |= {"shear term zero": kh == 0, "shear term positive": kh > 0, "shear term within 1 %": np.abs(x) < 0.01 * half}
    else:
        e, new = state["tke_now"][:, 1:-1], out["tke_new"][:, 1:-1]
        reset = new == 0.1 * e                            # TKE 0 is reset to 0
        n |= {"TKE reset from positive": reset & (e > 0), "TKE reset from 0": reset & (e == 0), "TKE not reset": ~reset}
        w, dz = metric["wgtfac_c"][:, 1:-1], metric["ddqz_z_half"]
        thv, q, q1 = out["theta_v"], metric["wgtfacq_c"], metric["wgtfacq1_c"]
        ic = np.concatenate([(q1 * thv[:, :3]).sum(1)[:, None], w * thv[:, 1:] + (1.0 - w) * thv[:, :-1],
                             (q * thv[:, :-4:-1]).sum(1)[:, None]], axis=1)
        d = ic[:, :-2] - ic[:, 2:]
        grid = (dz[:, 1:-1] * area) ** 0.333333
        n2 = fx.G * d / (dz[:, 1:-1] + dz[:, 2:]) / ic[:, 1:-1]
        stable = np.where(d > 0, 0.76 * np.sqrt(e / np.where(d > 0, n2, 1.0)) + 1e-5, grid)
        cap, both = 1.8 * dz[:, -2], np.minimum(grid, stable)[:, -1]
        n |= {"stable": d > 0, "neutral": d == 0, "unstable": d < 0, "stability length smaller": stable < grid,
              "stable, grid length smaller": (d > 0) & (stable > grid),
              "stable, lengths within 1 %": (d > 0) & (np.abs(stable / grid - 1.0) < 0.01),
              "lowest level 1.8 dz smallest": cap < both, "lowest level 1.8 dz below grid length only": (cap < grid[:, -1]) & (cap >= both),
              "lowest level 1.8 dz above grid length": cap >= grid[:, -1]}
    for name in ("km_c", "km_iv", "km_ie", "km_ic") + (() if smag else ("kh_ie",)):
        a, key = out[name], f"{'Smagorinsky' if smag else 'Deardorff'} {name}"
        n |= {f"{key} at the floor": a == lo, f"{key} above": a > lo, f"{key} within 1 % above": (a > lo) & (a < 1.01 * lo)}
    return {k: int(v.sum()) for k, v in n.items()}


def cmd_fixtures(lib, outdir, inputs, unpinned):
    outdir.mkdir(parents=True, exist_ok=True)
    g = dict(np.load(inputs / "grid.npz")) if inputs else fx.grid()
    np.savez_compressed(outdir / "grid.npz", **g)
    o, metric, zagl, bad, n_out, total, runs = Oracle(lib, g), {}, {}, 0, 0, {}, {}
    for name in ("terrain", "flat"):
        if inputs:
            z = np.load(inputs / f"metrics_{name}.npz")
            m = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        else:
            m, zagl[name] = fx.metrics(g, name)
        load(o, m, fx.DEFAULT, unpinned)
        o.step(13)
        made = {k: o.get(k, *s) for k, s in fx.METRIC_OUT.items()}
        metric[name] = {**m, **made}
        np.savez_compressed(outdir / f"metrics_{name}.npz", **{f"in_{k}": v for k, v in m.items()},
                            **{f"out_{k}": v for k, v in made.items()})
        print(f"RESULT metrics {name}: largest slope {max(np.abs(m['ddxn_z_half_e']).max(), np.abs(m['ddxt_z_half_e']).max()):.3f},"
              f" {len(made)} arrays made by init_vertical_grid_for_les")
    for name, (mset, seed, opts, over) in fx.CASES.items():
        if inputs:
            z = np.load(inputs / f"{name}.npz")
            st = {k[4:]: z[k].item() for k in z.files if k.startswith("set_")}
            state = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        else:
            st = {**fx.DEFAULT, **over}
            state = fx.state(g, zagl[mset], seed, st["inwp_turb"] == fx.IPROG, **opts)
            if opts.get("band"):                          # inputs next to the switches, found with the oracle itself
                state = fx.band(state, st, metric[mset], g, seed, lambda s, t: run_case(o, metric[mset], s, t, False)[0])
        out, differ, n = run_case(o, metric[mset], state, st, unpinned)
        finite = all(np.isfinite(v).all() for v in out.values())
        n_out += len(out)
        ok = not differ and (finite or unpinned)
        bad += not ok
        np.savez_compressed(outdir / f"{name}.npz", **{f"in_{k}": np.asarray(v) for k, v in state.items()},
                            **{f"set_{k}": v for k, v in st.items()}, **{f"out_{k}": v for k, v in out.items()})
        print(f"RESULT {name}: {len(out)} arrays, finite {finite}; ICON's driver vs step by step ({n} arrays): "
              + ("BITWISE" if not differ else f"DIFFERENT {differ}"))
        top = {k: float(np.abs(out[k]).max()) for k in ("vt_ie", "km_ic", "tke_new", "ddt_u", "ddt_w", "ddt_temp") if k in out}
        print(f"  range {name}: largest " + ", ".join(f"{k} {v:.3g}" for k, v in top.items()))
        if not unpinned:
            hits = reach(state, st, out, {**metric[mset], **state}, g["cell_area"][:, None])
            print(f"  reach {name}: " + ", ".join(f"{k} {v}" for k, v in hits.items()))
            total = {k: total.get(k, 0) + hits.get(k, 0) for k in {**total, **hits}}
            runs[name] = out
    if not unpinned:
        empty = [k for k, v in total.items() if v == 0]
        print(f"RESULT reach: {len(total)} sides of switches, counts over all cases from {min(total.values())} to {max(total.values())}"
              + (f"; NEVER REACHED {empty}" if empty else " -> ALL REACHED"))
        a, b = runs["tke_explicit"], runs["tke_explicit_below"]
        # [:, :K]: column K+1 of the TKE tracer is the input that differs, the test is whether it reaches the levels above
        below = sorted(k for k in a if not (same(a[k][:, :K], b[k][:, :K]) if k == "tke_tracer_new" else same(a[k], b[k])))
        print(f"RESULT level below the TKE array: changes {below}")
        bad += bool(empty) + (len(total) != 42) + (below != ["diff_tke", "tke_new", "tke_tracer_new"])
        for scheme, changed in (("implicit", [k for k in EDGE_WINDS if k != "profiles"]), ("explicit", EDGE_WINDS)):
            a, b = runs[f"tke_{scheme}"], runs[f"tke_{scheme}_winds"]
            winds = sorted(k for k in a if not same(a[k], b[k]))
            print(f"RESULT edge winds of the Deardorff path, {scheme}: change {winds}")
            bad += winds != changed
    size = sum(f.stat().st_size for f in outdir.glob("*.npz"))
    print(f"RESULT fixtures {outdir}: {len(fx.CASES)} cases, {n_out} output arrays, {size} bytes -> {'OK' if not bad else 'FAILED'}")
    return 1 if bad else 0


def cmd_compare(a, b, undefined):
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not na or na != nb:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER")
        return 1
    n, differ, wrong = 0, [], []
    for f in na:
        za, zb = np.load(a / f), np.load(b / f)
        if set(za.files) != set(zb.files):
            wrong.append(f)
            continue
        for k in za.files:
            n += k.startswith("out_")
            if same(za[k], zb[k]):
                continue
            if not k.startswith("out_") or za[k].shape != zb[k].shape:
                wrong.append(f"{f}:{k}")
                continue
            d = (za[k] != zb[k]) | (np.isnan(za[k]) != np.isnan(zb[k]))
            differ.append((f[:-4], k[4:], sorted({int(x) for x in np.nonzero(d)[1] + (2 if k[4:] in LOCAL_LEVELS else 1)})))
    for case, k, levels in differ:
        print(f"  {case} {k}: differs at levels {levels}")
    head = f"RESULT compare {a.name} vs {b.name}: {n - len(differ)}/{n} output arrays bitwise equal" + (
        f"; INPUT OR STRUCTURE MISMATCH {wrong}" if wrong else "")
    if undefined:      # unset memory may show only on the Deardorff path, and there it must show
        smag = [d for d in differ if d[0].startswith(("smag", "metrics", "grid"))]
        ok = not wrong and not smag and bool(differ)
        print(head + (f"; {len(differ)} arrays of the Deardorff cases depend on unset memory, none of the Smagorinsky cases"
                      " -> AS DECLARED" if ok else f" -> UNEXPECTED (Smagorinsky arrays {smag})"))
        return 0 if ok else 1
    ok = not differ and not wrong
    print(head + (" -> BITWISE" if ok else " -> NOT BITWISE"))
    return 0 if ok else 1


def cmd_budget(d):
    """Water budget of each case: change of sum(area rho dz q) by ddt_qv, ddt_qc minus the surface source."""
    g = np.load(d / "grid.npz")
    for name, (mset, *_) in fx.CASES.items():
        z, m = np.load(d / f"{name}.npz"), np.load(d / f"metrics_{mset}.npz")
        if z["set_dry"]:
            continue
        mass = g["cell_area"][:, None] * z["in_rho"] / m["in_inv_ddqz_z_full"]
        source = (g["cell_area"][:, None] * z["in_lhfl_s"] / 2.5008e6).sum()     # alv of mo_physical_constants
        line = []
        for q, src in (("qv", source), ("qc", 0.0)):
            t = mass * z[f"out_ddt_{q}"]
            line.append(f"{q} {(t.sum() - src) / np.abs(t).sum():+.1e} ({(t.sum() - src) / g['cell_area'].sum() * 86400.0:+.1e} kg/m2/day)")
        print(f"RESULT budget {name} ({mset}): change minus surface source, over the sum of |change|: " + ", ".join(line))
    return 0


def cmd_probe(lib, inputs, what):
    """Runs into a defect of ICON's Deardorff path; the caller expects this process to die."""
    o = Oracle(lib, dict(np.load(inputs / "grid.npz")))
    m, z = np.load(inputs / "metrics_terrain.npz"), np.load(inputs / "tke_explicit.npz")
    st = {k[4:]: z[k].item() for k in z.files if k.startswith("set_")}
    state = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    levels = fx.NLEV if what == "tke_bounds" else fx.NLEV + 1
    load(o, {k.split("_", 1)[1]: m[k] for k in m.files}, st, False, {k: v for k, v in state.items() if k != "tke_tracer"},
         tke_levels=levels, alloc_kh_ie=int(what != "kh_ie"))
    o.put("tke_tracer", state["tke_tracer"][:, :levels], C, levels)
    print(f"probe {what}: calling ICON's driver", flush=True)
    o.step(12)
    print(f"probe {what}: ICON's driver returned", flush=True)
    return 0


def cmd_coverage(gcov, scheme):
    rows = sorted(json.loads(scheme.read_text())["routines"], key=lambda r: r["line"])
    never, untaken, ran, src = {}, {}, set(), None
    for ln in gcov.read_text().splitlines():
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            src = (int(m.group(2)), m.group(3).strip())
            if m.group(1).strip() == "#####":
                never[src[0]] = src[1]
            elif m.group(1).strip()[0].isdigit():
                ran.add(src[0])
        elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
            untaken[src[0]] = src[1]
    for r, end in zip(rows, [x["line"] for x in rows[1:]] + [10**9]):
        nv = {k: v for k, v in never.items() if r["line"] <= k < end}
        ut = {k: v for k, v in untaken.items() if r["line"] <= k < end and k not in nv}
        done = sum(r["line"] <= k < end for k in ran)
        if done < 20:
            print(f"RESULT coverage {r['name']}: only {done} executed lines found -> NO COVERAGE DATA")
            return 1
        print(f"RESULT coverage {r['name']} (:{r['line']}): {done} lines executed, {len(nv)} never executed,"
              f" {len(ut)} executed lines with an untaken branch")
        for lab, d in (("never-executed", nv), ("untaken-branch", ut)):
            for k, v in sorted(d.items()):
                print(f"  UNCOVERED {lab} :{k}: {v[:120]}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for cmd, names in (("fixtures", "lib out"), ("compare", "a b"), ("probe", "lib inputs"), ("coverage", "gcov scheme"),
                       ("budget", "dir")):
        s = sp.add_parser(cmd)
        for n in names.split():
            s.add_argument(n, type=Path)
        if cmd == "fixtures":
            s.add_argument("--inputs", type=Path)
            s.add_argument("--unpinned", action="store_true")
        if cmd == "compare":
            s.add_argument("--undefined", action="store_true")
        if cmd == "probe":
            s.add_argument("what", choices=("kh_ie", "tke_bounds"))
    a = ap.parse_args()
    if a.cmd == "fixtures":
        return cmd_fixtures(a.lib, a.out, a.inputs, a.unpinned)
    if a.cmd == "compare":
        return cmd_compare(a.a, a.b, a.undefined)
    if a.cmd == "probe":
        return cmd_probe(a.lib, a.inputs, a.what)
    if a.cmd == "budget":
        return cmd_budget(a.dir)
    return cmd_coverage(a.gcov, a.scheme)


if __name__ == "__main__":
    sys.exit(main())
