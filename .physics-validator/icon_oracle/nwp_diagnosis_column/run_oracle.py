"""ICON 2026.10 NWP diagnosis: compiled-oracle harness (compute node, via
scripts/cluster/icon_physics/build_run_nwp_diagnosis_oracle.sbatch; RULES.md in this directory).

  fixtures LIB OUT_DIR   run every case; bank inputs before and outputs after each call (OUT_DIR/<name>.npz, meta.json)
  compare DIR_A DIR_B    bitwise comparison of every array and of meta.json (exit 0 equal, 4 different, other = crash)
  selftest LIB DIR       compare must report one planted flipped bit; two components swapped in the binding must show (exit 0 = both)
  census DIR MINMAX      how often each arm of every MIN / MAX / IF on a real field is taken on the banked inputs (numpy re-evaluation of
                         the switch ARGUMENTS: a census of the fixtures, not an oracle; gcov cannot see MIN / MAX at -O0);
                         every line of ICON with a compiled MIN / MAX (listing MINMAX) must have a site
  coverage GCOV... MAP   lines and branches of ICON the fixtures never reach, each with its reason (exit 1 if one has none)
  minmax OBJDUMP... MAP  operand order of every maxsd / minsd
  hashes DIR             content hash of each file for the manifest

Entries (oracle_wrapper.f90): six whole ICON routines, plus calc_moist_integrals with the maximum-random overlap switched on.  Array names in the
bank are ICON's component names (extract.py FIELDS); [column, level], level 0 = model top, no block axis.  Pure outputs are prefilled with NaN.
Verdict lines start with RESULT.  Bitwise = identical bytes."""
import contextlib
import ctypes as C
import hashlib
import importlib.util
import io
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _load(stem):
    """Sibling script under a name no other scheme uses (several schemes have an extract.py and a fixtures.py)."""
    spec = importlib.util.spec_from_file_location(f"nwp_diagnosis_column_{stem}", HERE / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EX, FX = _load("extract"), _load("fixtures")
CONSTANTS = ("tmelt", "grav", "cpd", "rd", "vtmpc1", "dtdz_standardatm", "rdv", "o_m_rdv", "pi", "c1es", "c3les", "c4les",
             "c3les_ifs", "c4les_ifs")
NAMES = {}                       # component name -> (Fortran path, kind, pattern); names are unique over the objects
for _path, (_kind, _pat) in EX.patterns().items():
    if _path.split("%")[1] in NAMES:
        raise SystemExit(f"component name used twice: {_path}")
    NAMES[_path.split("%")[1]] = (_path, _kind, _pat)
NAMES.update(vct_a=("vct_a", "real", "k"), tracer_vi=("tracer_vi", "real", "cbt"))
N_SITES = 91                     # census sites; any other count fails the job (an empty census cannot pass)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes()


class Oracle:
    def __init__(self, lib):
        L = self.lib = C.CDLL(str(lib))
        PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
        I, S, D = C.c_int, C.c_char_p, C.c_double
        L.oracle_constants.argtypes = [PD]
        L.oracle_reset.argtypes = [I, I, I, PD]
        L.oracle_bind.argtypes = [I, S, C.c_void_p, C.POINTER(I)]
        L.oracle_set.argtypes = [I, S, I, D]
        L.oracle_run.argtypes = [I, S, I, I, I, D, D, I, I]
        for f in (L.oracle_constants, L.oracle_reset, L.oracle_bind, L.oracle_set, L.oracle_run):
            f.restype = None

    def constants(self):
        c = np.full(len(CONSTANTS), np.nan)
        self.lib.oracle_constants(c)
        return dict(zip(CONSTANTS, c.tolist()))

    def set(self, name, x, i=1):
        self.lib.oracle_set(len(name), name.encode(), i, float(x))

    def bind(self, name, arr):
        path, _, pat = NAMES[name]
        dims = iter(arr.shape)
        shp = [1 if ch == "b" else next(dims) for ch in pat]
        if next(dims, None) is not None:
            raise SystemExit(f"{name}: array of rank {arr.ndim} for pattern {pat}")
        self.lib.oracle_bind(len(path), path.encode(), arr.ctypes.data_as(C.c_void_p), (C.c_int * 4)(*(shp + [1] * (4 - len(shp)))))

    def call(self, case, swap=None):
        """Returns (every array before, every array after).  swap = {name: other name} plants a binding error (selftest)."""
        own = {}
        for k, v in case["arrays"].items():
            own[k] = np.array(v, dtype=np.float64 if NAMES[k][1] == "real" else np.int32, order="F", copy=True)
        for k, shape in case["outs"].items():
            if k in own:
                raise SystemExit(f"{k}: both input and pure output")
            own[k] = np.full(shape, np.nan, order="F")
        lev = next((own[k].shape[1] - (k in ("z_ifc", "pres_ifc")) for k in ("z_mc", "pres", "u", "clc") if k in own), 1)
        before = {k: v.copy() for k, v in own.items()}
        lat = np.array(case["lat"], np.float64, order="F")
        self.lib.oracle_reset(len(lat), lev, case["nshift"], lat)
        for k, v in own.items():
            self.bind((swap or {}).get(k, k), v)
        cfg = {**FX.CONFIG, **case["cfg"]}
        if sorted(cfg) != sorted(FX.CONFIG):
            raise SystemExit(f"unknown configuration names {sorted(set(cfg) - set(FX.CONFIG))}")
        for k, v in cfg.items():
            self.set(k, v)
        if "tracer_vi" in own:
            for i, k in enumerate(FX.SLEV):
                self.set("iadv_slev", k, i + 1)
            self.set("tracer_off", 1, len(FX.SLEV) + 1)
        r = case["run"]
        self.lib.oracle_run(len(case["entry"]), case["entry"].encode(), r["kstart_moist"], r["ih_clch"], r["ih_clcm"], r["p_sim_time"], r["dt"],
                            r["turb"], r["rad"])
        return before, own


# --------------------------------------------------------------------------- run + bank
def writable(case):
    """Components the routine may write for these switches; everything else must come back unchanged."""
    return set(case["outs"]) | set(case.get("writes", ()))


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o = Oracle(lib)
    c = o.constants()
    meta, problems, written = {"constants": c, "icon": "7de853356c97db40d9f57105c58e72c3bf822cb0"}, [], {}
    if not np.isfinite(list(c.values())).all():
        problems.append("a constant is not finite")
    settable = set(re.findall(r'CASE \("(\w+)"\)', (HERE / "oracle_wrapper.f90").read_text().split("SUBROUTINE oracle_set")[1]))
    if settable != set(FX.CONFIG) | {"iadv_slev", "tracer_off"}:     # every variable is set before every call: nothing is left over
        problems.append(f"oracle_set and fixtures.CONFIG differ: {sorted(settable ^ set(FX.CONFIG))}")

    def go(name, case, nan=()):
        """Run, check, bank.  nan: pure outputs ICON's routine must leave untouched (handed to stubs of other units, or no integral)."""
        before, after = o.call(case)
        w = writable(case)
        for k in after:
            if k not in w and not same(before[k], after[k]):
                problems.append(f"{name}: input {k} was modified")
            bad = ~np.isfinite(after[k]) if after[k].dtype.kind == "f" else np.zeros(1, bool)
            if k == "tracer_vi":
                if not np.isnan(after[k][:, -1]).all():
                    problems.append(f"{name}: integral of a tracer without one was written")
                bad = bad[:, :-1]
            if k in nan or k in FX.SCRATCH:
                if not np.isnan(after[k]).all():
                    problems.append(f"{name}: {k} should not be written")
            elif bad.any():
                problems.append(f"{name}: {k} has {int(bad.sum())} non-finite cells")
        arrays = {f"in_{k}": before[k] for k in case["arrays"]}
        arrays["in_lat"] = np.asarray(case["lat"], float)
        arrays.update({f"out_{k}": v for k, v in after.items() if k in w and k in before and k not in FX.SCRATCH})
        # an input without an out_ array came back unchanged (checked above): the port must leave it alone
        np.savez_compressed(out_dir / f"{name}.npz", **arrays)
        meta[name] = dict(entry=case["entry"], config={**FX.CONFIG, **case["cfg"]}, nshift_total=case["nshift"], **case["run"])
        if "tracer_vi" in after:
            meta[name]["iadv_slev"] = list(FX.SLEV)
        if "switch" in case:
            meta[name]["switch"] = case["switch"]                # one label per column
        written[name] = sorted(k for k in w & set(after) if not same(before[k], after[k]))
        return after

    # ---- calc_moist_integrals (and its maximum-random variant on the same inputs)
    cases = {"moist_base": FX.moist(c, FX.columns(c, 1), deep=False),
             "moist_latdep": FX.moist(c, FX.columns(c, 2), decorr_pole=1200.0, decorr_equator=2900.0),
             "moist_nocalib": FX.moist(c, FX.columns(c, 3), lcalib_clcov=0),
             "moist_nocloud": FX.moist(c, FX.columns(c, 4), lenabled_ccov=0), "moist_edges": FX.moist_edges()}
    s = FX.columns(c, 5)                                         # a nest: three parent levels above, lower calibration factor
    parent = np.concatenate([[39000.0, 36000.0, 33000.0], s["vct_a"]])
    e = cases["moist_edges"]                                     # every nominal height below 3000 m: the profile loop never leaves early
    cases["moist_edges_lowtop"] = {**e, "arrays": {**e["arrays"], "vct_a": 0.25 * e["arrays"]["vct_a"]}}
    cases["moist_nest"] = FX.moist(c, {**s, "vct_a": parent}, nshift=3, max_calibfac_clcl=2.0)
    for name, case in cases.items():
        go(name, case)
        if name in ("moist_base", "moist_edges"):
            go(name.replace("moist", "overlap1"), {**case, "entry": "moist_integrals_overlap1"})

    # ---- calcmod
    go("calcmod_base", FX.calcmod(FX.columns(c, 6)))
    go("calcmod_edges", FX.calcmod_edges())

    # ---- nwp_diag_for_output
    s = FX.columns(c, 7)
    for t in (1, 2, 3):
        go(f"output_hzerocl{t}", FX.output({**s, "rng": np.random.default_rng(70)}, itype_hzerocl=t, out_hpbl=int(t != 2)))
        go(f"output_edges_hzerocl{t}", FX.output(FX.output_edges(c), itype_hzerocl=t, out_hpbl=1))
    a = go("output_edges_satpres2", FX.output(FX.output_edges(c), out_hpbl=1, itype_satpres_coeffs=2))
    if same(a["htop_dc"], np.load(out_dir / "output_edges_hzerocl1.npz")["out_htop_dc"]):
        problems.append("output_edges_satpres2: the second set of saturation coefficients changes nothing")
    go("output_noconv", FX.output(FX.columns(c, 8), lenabled_conv=0))

    # ---- calc_filtered_gusts: start, three regular steps, interval completed on the last one, then the step after a reset
    a = FX.gust_edges()
    n = len(a["u_10m"])
    st = go("gusts_0_start", FX.gusts(a, {}, 0.0, 120.0), nan=("dyn_gust",))
    st = {**{k: st[k] for k in FX.GUST_STATE[:3]}, "dyn_gust": np.zeros(n)}
    rng = np.random.default_rng(9)
    for i, (t, cfg) in enumerate((("120", {}), ("240", {}), ("480", dict(ff10m_interval=540.0, tune_gustlim_fac=0.4)),
                                  ("600", dict(ff10m_interval=660.0, prev_v10mavg_reset=480.0, inwp_sso=0)))):
        if i == 3:                                               # ICON's reset clears the three averages (mo_nwp_phy_state.f90:3937-3966)
            st = {k: v if k == "dyn_gust" else np.zeros(n) for k, v in st.items()}
        b = {**a, **{k: a[k] * rng.uniform(0.7, 1.3, n) for k in ("u_10m", "v_10m", "tcm")}}
        new = go(f"gusts_{i + 1}_t{t}", FX.gusts(b, st, float(t), 120.0, **cfg))
        st = {k: new[k] for k in FX.GUST_STATE}
    zero = {k: np.zeros(n) for k in FX.GUST_STATE}               # weight 1: the average is the instantaneous value, 30 and 15 m/s exact
    go("gusts_edges_nolimit", FX.gusts(a, zero, 600.0, 600.0))
    go("gusts_edges_limit", FX.gusts(a, zero, 600.0, 600.0, tune_gustlim_fac=0.25))
    go("gusts_edges_nosso", FX.gusts(a, zero, 600.0, 600.0, tune_gustlim_fac=0.25, inwp_sso=0))

    # ---- calc_gs_tke: start (fields cleared), regular steps, interval completed, step after a reset
    w0 = FX.tke_winds(20)
    st = {k: np.full(w0["tke"].shape if k in ("sgs_tke", "avg_edr") else w0["u"].shape + (3,) * (k[:3] == "pop"), 7.0) for k in FX.TKE_STATE}
    for i, (t, cfg) in enumerate(((0.0, {}), (60.0, {}), (120.0, {}), (180.0, dict(gstke_interval=200.0)),
                                  (240.0, dict(gstke_interval=200.0, prev_gstkeavg_reset=180.0)))):
        if i == 4:                                               # ICON's reset clears all five fields (mo_nwp_phy_state.f90:6426-6482)
            st = {k: np.zeros_like(v) for k, v in st.items()}
        new = go(f"gstke_{i}_t{int(t)}", FX.gs_tke(FX.tke_winds(20 + i), st, t, 60.0, **cfg))
        st = {k: new[k] for k in FX.TKE_STATE}
        if i == 0 and not all(same(v, np.zeros_like(v)) for v in st.values()):       # ICON's init() fills with +0; here a stub does
            problems.append("gstke_0_t0: the starting step must leave +0 in every cell")

    # ---- nwp_statistics
    a = FX.stat_inputs(c, 30)
    every = dict(out_tot_pr_max=1, out_kef_hail_max_s=1, out_ke_hail_s=1, out_freez_rain_prec=1, lcalc_extra_avg=1, islope_rad=3)
    go("stat_start", FX.statistics(a, p_sim_time=0.0))
    go("stat_start_all", FX.statistics(a, p_sim_time=1.0e-6, out_tot_pr_max=1, out_kef_hail_max_s=1, inwp_convection=0))
    go("stat_avg", FX.statistics(a))
    go("stat_acc", FX.statistics(a, lflux_avg=0))
    go("stat_avg_all", FX.statistics(a, **every))
    go("stat_acc_all", FX.statistics(a, lflux_avg=0, **every))
    go("stat_avg_turb_only", FX.statistics(a, rad=0))
    go("stat_acc_turb_only", FX.statistics(a, rad=0, lflux_avg=0))
    go("stat_avg_rad_only", FX.statistics(a, turb=0))
    go("stat_acc_rad_only", FX.statistics(a, turb=0, lflux_avg=0))
    go("stat_first_step", FX.statistics(a, p_sim_time=300.0))     # weight dt / t = 1

    # ---- the combined run in ICON's order: nwp_statistics with its three sub-calls on, then nwp_diag_for_output on the same state
    s = FX.columns(c, 40)
    n, L = s["clc"].shape
    m = FX.moist(c, s)
    g = {k: np.resize(v, (n,) + v.shape[1:]) for k, v in FX.gust_edges().items() if k not in ("rng", "u", "v")}
    g["ktop_envel"] = np.resize([L, L - 1, L - 6, 3], n).astype(np.int32)
    tk = {k: v for k, v in FX.tke_winds(41, n, L).items() if k not in ("u", "v")}
    st = FX.stat_inputs(c, 42, n)
    case = FX.statistics(st, itune_gust_diag=4, ldiagnose_tke=1, is_les_phy=1, ff10m_interval=600.0, gstke_interval=3600.0, tune_gustlim_fac=0.25,
                         prev_v10mavg_reset=6600.0, prev_gstkeavg_reset=3600.0, **every)
    case["arrays"].update({**m["arrays"], **g, **tk, "u": s["u"], "v": s["v"], "u_10m_a": g["u_10m"] * 0.9, "v_10m_a": g["v_10m"] * 1.1,
                           "tcm_a": g["tcm"] * 1.2, "pop_mean": np.stack([s["u"], s["v"], tk["w"][:, :L]], axis=2) * 0.8,
                           "pop_var": np.full((n, L, 3), 30.0), "gs_tke": np.zeros((n, L)), "sgs_tke": tk["tke"] * 0.9, "avg_edr": tk["edr"] * 1.1})
    case["outs"].update(m["outs"])
    case.update(lat=m["lat"], run=m["run"], writes=[*case["writes"], *FX.GUST_STATE, *FX.TKE_STATE])
    after = go("chain_1_statistics", case)
    o2 = FX.output(s, moist_case={**m, "cfg": {}}, out_hpbl=1, itype_hzerocl=1, lenabled_ccov=1)
    o2["arrays"].update({k: after[k] for k in o2["arrays"] if k in after})
    go("chain_2_output", o2)
    for k in m["outs"]:                                          # same routine, same input: the second call must repeat the first
        if not same(np.load(out_dir / "chain_1_statistics.npz")[f"out_{k}"], np.load(out_dir / "chain_2_output.npz")[f"out_{k}"]):
            problems.append(f"chain: {k} differs between the two calls of calc_moist_integrals")

    # ---- columns inside the smoothing bands of the port's default form (stage C); not part of the census
    go("band_moist", FX.band_moist())
    go("band_calcmod", FX.band_calcmod())
    s = FX.band_output(c)
    for t in (1, 2, 3):
        go(f"band_output_hzerocl{t}", {**FX.output({**s, "rng": np.random.default_rng(79)}, itype_hzerocl=t, out_hpbl=1), "switch": s["switch"]})
    go("band_gusts", FX.band_gusts(o.call(FX.band_gusts())[1]["dyn_gust"]))
    go("band_statistics", FX.band_statistics(c, **every))

    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    for name, w in written.items():
        print(f"  {name}: changed {len(w)}: {' '.join(w)}")
    size = sum(f.stat().st_size for f in out_dir.glob("*"))
    print(f"RESULT fixtures {out_dir.name}: {len(written)} calls banked, {size / 1e6:.2f} MB; problems: {problems or 'none'}")
    return 1 if problems else 0


def cmd_compare(a, b, quiet=False):
    bad, n = [], 0
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    if not na or na != nb:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS DIFFER or empty: NOT bitwise")
        return 4
    n += 1
    if (a / "meta.json").read_bytes() != (b / "meta.json").read_bytes():
        bad.append("meta.json (constants, switches)")
    for name in na:
        za, zb = np.load(a / name), np.load(b / name)
        if sorted(za.files) != sorted(zb.files):
            n += 1
            bad.append(f"{name}: array names differ")
            continue
        for k in sorted(za.files):
            n += 1
            if not same(za[k], zb[k]):
                bad.append(f"{name} {k}")
    if not quiet:
        for x in bad:
            print(f"  {x}: NOT bitwise")
    print(f"RESULT compare {a.name} vs {b.name}: {n - len(bad)}/{n} items (arrays of {len(na)} files + meta.json) "
          f"{'NOT bitwise' if bad else 'BITWISE equal'}")
    return 4 if bad else 0


def cmd_selftest(lib, d):
    """The comparison command must report exactly one planted flipped bit, and a swapped field binding must change what depends on it."""
    ok = []
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "planted"
        shutil.copytree(d, bad)
        z = dict(np.load(bad / "stat_avg.npz"))
        z["out_asodird_s"].view(np.uint64)[0] ^= 1
        np.savez_compressed(bad / "stat_avg.npz", **z)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            status = cmd_compare(d, bad)
        lines = text.getvalue().splitlines()
        ok.append(status == 4 and lines[:-1] == ["  stat_avg.npz out_asodird_s: NOT bitwise"] and lines[-1].endswith("NOT bitwise"))
    print(f"  one flipped bit in stat_avg out_asodird_s: compare returns {status} and names {lines[:-1]}")
    o = Oracle(lib)
    c = o.constants()
    s = FX.columns(c, 7)
    case = FX.output({**s, "rng": np.random.default_rng(70)}, itype_hzerocl=1, out_hpbl=1)
    ref = np.load(d / "output_hzerocl1.npz")
    for swap, want in ((None, set()), ({"temp": "tempv", "tempv": "temp"}, {"htop_dc", "hzerocl"}),
                       ({"mbas_con": "mtop_con", "mtop_con": "mbas_con"}, {"hbas_con", "htop_con"})):
        _, after = o.call(case, swap)
        diff = sorted(k[4:] for k in ref.files if k.startswith("out_") and not same(ref[k], after[k[4:]]))
        ok.append(want <= set(diff) if want else diff == [])
        print(f"  binding swapped {swap}: outputs that change {diff}")
    print(f"RESULT selftest: {sum(ok)}/{len(ok)} planted errors behave as expected")
    return 0 if all(ok) else 1


# --------------------------------------------------------------------------- census (not an oracle)
def _arms(x, y=0.0):
    """Counts of (x < y, x == y, x > y)."""
    return [int(np.sum(x < y)), int(np.sum(x == y)), int(np.sum(x > y))]


def _replay_maxran(g, m, add):
    """The CASE (1) recursion :1203-1297 of the variant build."""
    c, top = g("clc"), 1.0 - FX.EPS
    n, L = c.shape
    ks, hi, mid = m["kstart_moist"] - 1, m["ih_clch"], m["ih_clcm"]

    def go(clear, ks, ke, line):
        for k in range(ks, ke):
            add(f"overlap1 :{line} MAX(clc(k), clc(k-1)) [layer smaller, tie, layer larger]", _arms(c[:, k], c[:, k - 1]))
            add(f"overlap1 :{line} MIN(clc(k-1), 1 - eps) [below, tie, above]", _arms(c[:, k - 1], top), need=(0, 2))
            clear = clear * (1.0 - np.maximum(c[:, k], c[:, k - 1])) / (1.0 - np.minimum(c[:, k - 1], top))
        return clear
    clear = go(1.0 - c[:, ks], ks + 1, hi, 1218)
    out = lambda x, line: add(f"overlap1 :{line} MAX(0, 1 - clear - eps) [< 0, tie, > 0]", _arms(1.0 - x - FX.EPS), need=(0, 2))
    out(clear, 1227)
    out(go(clear, hi, L, 1239), 1249)
    out(go(1.0 - c[:, hi], hi + 1, mid, 1262), 1272)
    out(go(1.0 - c[:, mid], mid + 1, L, 1286), 1295)


def _replay_overlap(g, m, add):
    """The recursion of calc_moist_integrals :1297-1390 in numpy, only to count which arm each cell takes."""
    cfg, ks, c = m["config"], m["kstart_moist"] - 1, g("clc")
    n, L = c.shape
    eps, vct, ns = FX.EPS, g("vct_a"), m["nshift_total"]
    z0 = cfg["decorr_pole"] + (cfg["decorr_equator"] - cfg["decorr_pole"]) * np.cos(g("lat")) ** 2
    zf = 0.5 * (vct[ns:ns + L] + vct[ns + 1:ns + L + 1])
    prof = np.where((zf < 3000.0) & bool(cfg["lcalib_clcov"]), (800.0 + 0.4 * zf) * 0.0005, 1.0)
    if cfg["lcalib_clcov"]:
        k = L - 1                                                # ICON walks up from the ground and leaves at the first height that fails
        while k >= 0 and zf[k] < 3000.0:
            k -= 1
        add("moist :1147 nominal height < 3000 m on the way up [yes, no: leave the loop]", [L - 1 - k, int(k >= 0)])
    tot, lay = c[:, ks].copy(), np.zeros((3, n))
    lay[0] = c[:, ks]
    for k in range(ks + 1, L):
        ck = c[:, k]
        add("moist :1326 MAX(clc, clct) [layer smaller, tie, layer larger]", _arms(ck, tot))
        add("moist :1330 MAX(eps_clc, clc) [below, tie, above]", _arms(ck, eps))
        e, r = FX.exp(-(g("z_mc")[:, k - 1] - g("z_mc")[:, k]) / (z0 * prof[k])), c[:, k - 1] / np.maximum(eps, ck)
        add("moist :1330 MIN(exp, ratio) [exp smaller, tie, ratio smaller]", _arms(e, r))
        al = np.minimum(e, r)
        comb = lambda x: al * np.maximum(ck, x) + (1.0 - al) * (ck + x - ck * x)
        tot = comb(tot)
        kind = np.where(k + 1 <= g("k400") - 1, 0, np.where(k + 1 <= g("k800") - 1, 1, 2))
        add("moist :1336 class of the level [high, middle, low]", [int(np.sum(kind == i)) for i in range(3)])
        for i, cls in enumerate(("high", "middle", "low")):
            on = kind == i
            add(f"moist :{(1337, 1343, 1349)[i]} MAX(clc, {cls} cover) [layer smaller, tie, layer larger]", _arms(ck[on], lay[i][on]))
            lay[i] = np.where(on, comb(lay[i]), lay[i])
    if not cfg["lcalib_clcov"]:
        return
    land = g("fr_land") + g("fr_lake") > 0.0
    add("moist :1364 fr_land + fr_lake > 0 [no, yes]", [int(np.sum(~land)), int(np.sum(land))])
    mod = {}
    for cls, x, f, line in (("low", lay[2], cfg["max_calibfac_clcl"], 1366), ("middle", lay[1], 3.0, 1368)):
        fac = np.where(land, f, 1.5)
        add(f"moist :{line} MAX(eps_clc, {cls} cover) [below, tie, above]", _arms(x, eps))
        pw = FX.exp((1.0 + x) / 2.0 * np.array([FX.math.log(v) for v in np.maximum(eps, x)]))
        add(f"moist :{line} MIN(factor x cover, power) of {cls} cover [factor arm, tie, power arm]", _arms(fac * x, pw), need=(0, 2))
        mod[cls] = np.minimum(fac * x, pw)
    ssum = lay[2] + lay[1] + lay[0]
    add("moist :1370 MAX(eps_clc, sum of the three) [below, tie, above]", _arms(ssum, eps))
    fac = (mod["low"] + mod["middle"] + lay[0]) / np.maximum(eps, ssum)
    add("moist :1371 MAX(0.05, clct) [below, tie, above]", _arms(tot, 0.05))
    add("moist :1371 MIN(factor, SQRT(1 / clct)) [factor, tie, root]", _arms(fac, np.sqrt(1.0 / np.maximum(0.05, tot))))


def cmd_census(d, minmax_file):
    meta = json.loads((d / "meta.json").read_text())
    c, S, need = meta.pop("constants"), {}, {}
    meta.pop("icon")
    tm = c["tmelt"]

    def add(site, counts, need=None, why="no designed input hits the exact tie", _need=need):
        """need: indices of the arms that must occur (default all); why: the reason for the ones left out."""
        S[site] = [a + b for a, b in zip(S.get(site, [0] * len(counts)), counts)]
        _need[site] = (need, why)

    call = re.search(r"= nwp_dyn_gust \((.*?)wgt_mtnmask\(jc\)\)", (minmax_file.parent / "extract/diagnosis_icon_x.f90").read_text(), re.S)
    twice = re.sub(r"[\s&]", "", call.group(1)).count("pt_diag%u(jc,nlev,jb),pt_diag%v(jc,nlev,jb),") == 2
    for name, m in meta.items():
        if name.startswith("band_"):                             # placed for the port's smooth form, not to reach an arm
            continue
        z = np.load(d / f"{name}.npz")
        g = lambda k: z[f"in_{k}"]
        cfg, e, t, dt = m["config"], m["entry"], m["p_sim_time"], m["dt"]
        if e == "moist_integrals_overlap1":
            _replay_maxran(g, m, add)
        if e == "moist_integrals" and cfg["lenabled_ccov"]:
            _replay_overlap(g, m, add)
        if e in ("calcmod", "diag_for_output"):
            cl = g("clc")
            n, L = cl.shape
            col = np.arange(n)
            depth = np.zeros(n)
            for k in range(L):
                depth = depth + cl[:, k] * g("dpres_mc")[:, k]
            add("calcmod :2052 MIN(1, depth / 700 hPa) [below, tie, above]", _arms(depth / 7.0e4, 1.0))
            add("calcmod :2077 clc >= 0.5 [below, tie, above]", _arms(cl, 0.5))
            hit = cl >= 0.5
            ib = np.where(hit.any(axis=1), L - np.argmax(hit[:, ::-1], axis=1) + 1, 1)      # iclbas, 1-based
            add("calcmod :2103 iclbas [no base, lowest level, inside]", [int(np.sum(ib == 1)), int(np.sum(ib == L + 1)), int(np.sum((ib > 1) & (ib < L + 1)))])
            ins = (ib > 1) & (ib < L + 1)
            tp, bt = np.clip(ib - 2, 0, L - 1), np.clip(ib - 1, 0, L - 1)
            step = cl[col, tp] - cl[col, bt]
            add("calcmod :2113 MAX(0.001, step) [below, tie, above]", _arms(step[ins], 0.001), need=(0, 2))
            pb = np.where(ib == L + 1, g("pres_ifc")[:, L], np.where(ins, (cl[col, tp] - 0.5) / np.maximum(0.001, step)
                                                                    * (g("pres")[col, bt] - g("pres")[col, tp]) + g("pres")[col, tp], 0.0))
            run = np.zeros(n)
            for k in range(L):
                add("calcmod :2122 MAX(cover so far, clc) [layer smaller, tie, layer larger]", _arms(cl[:, k], run))
                run = np.maximum(run, cl[:, k])
            arc = pb[(pb >= 2.0e4) & (pb < 6.0e4)]
            add("calcmod :2151 MAX(0, COS(angle)) [< 0, tie, > 0]", _arms(np.cos(0.5 * np.pi / -4.0e4 * (arc - 6.0e4))),
                need=(2,), why="the angle lies in (0, pi / 2] and COS of the double pi / 2 is 6e-17 > 0")
            add("calcmod :2147 base pressure - 200 hPa [below, tie, above]", _arms(pb, 2.0e4))
            add("calcmod :2149 base pressure - 600 hPa [below, tie, above]", _arms(pb, 6.0e4))
        if e == "diag_for_output":
            n, L = g("temp").shape
            col = np.arange(n)
            if cfg["lenabled_conv"]:
                loc = g("locum") != 0
                add("output :1591 locum [no, yes]", [int(np.sum(~loc)), int(np.sum(loc))])
                depth = g("z_ifc")[col, g("mtop_con") - 1] - g("z_ifc")[col, g("mbas_con") - 1]
                add("output :1597 convective depth - 100 m [below, tie, above]", _arms(depth[loc], 100.0))
                lab, T, q = np.ones(n, bool), g("temp")[:, -1] + 0.25, g("tracer")[:, -1, 0]
                top = np.full(n, -999.0)
                for k in range(L - 2, (m["ih_clch"] + m["ih_clcm"]) // 2 - 2, -1):
                    T = np.where(lab, T - c["grav"] / c["cpd"] * (g("z_mc")[:, k] - g("z_mc")[:, k + 1]), T)
                    buoy = T * (1.0 + c["vtmpc1"] * q) - g("tempv")[:, k]
                    ifs = "_ifs" * (cfg["itype_satpres_coeffs"] == 2)
                    pv = c["c1es"] * FX.exp(c["c3les" + ifs] * (T - tm) / (T - c["c4les" + ifs]))
                    cond = q - c["rdv"] * pv / (g("pres")[:, k] - c["o_m_rdv"] * pv)
                    add("output :1634 zbuoy in a rising parcel [< 0, == 0, > 0]", _arms(buoy[lab]))
                    add("output :1634 zcond in a buoyant parcel [< 0, == 0, > 0]", _arms(cond[lab & (buoy > 0)]), need=(0, 2))
                    go = lab & (cond < 0.0) & (buoy > 0.0)
                    top, lab = np.where(go, g("z_ifc")[:, k], top), go
                got, hb, zs = top > -999.0, z["out_hbas_con"], g("z_ifc")[:, L]
                add("output :1645 dry-convective top found [no, yes]", [int(np.sum(~got)), int(np.sum(got))])
                add("output :1647 MIN(top, surface + 3000 m) [top, tie, cap]", _arms(top[got], (zs + 3000.0)[got]), need=(0, 2))
                add("output :1648 hbas_con /= -500 where a dry top was found [undefined, defined]", [int(np.sum(got & (hb == -500.0))), int(np.sum(got & (hb != -500.0)))])
                add("output :1650 MIN(dry top, convective base) [dry top, tie, base]", _arms(np.minimum(top, zs + 3000.0)[got & (hb != -500.0)], hb[got & (hb != -500.0)]), need=(0, 2))
                add("output :1653 MIN(0, surface height) without dry convection [below 0, 0, above]", _arms(zs[~got]))
            T = g("temp")[:, m["kstart_moist"] - 1:]
            hits = (T[:, :-1] < tm) & (T[:, 1:] >= tm)
            x = hits.sum(axis=1)
            free = np.cumsum(hits, axis=1) - hits == 0           # pairs ICON still looks at: no crossing above (CYCLE at :1675)
            add("output :1677 freezing crossings in the column [0, 1, > 1]", _arms(x, 1))
            add("output :1677 T(k) - tmelt where T(k-1) < tmelt [< 0, tie, > 0]", _arms(T[:, 1:][free & (T[:, :-1] < tm)], tm))
            add("output :1677 T(k-1) - tmelt where T(k) >= tmelt [< 0, tie, > 0]", _arms(T[:, :-1][free & (T[:, 1:] >= tm)], tm))
            add(f"output :1686 itype_hzerocl = {cfg['itype_hzerocl']}: column without a crossing [no, yes]", [int(np.sum(x > 0)), int(np.sum(x == 0))])
            if cfg["itype_hzerocl"] == 3:
                ext = g("z_mc")[:, -1] + (tm - g("temp")[:, -1]) / c["dtdz_standardatm"]
                add("output :1700 MAX(0, extrapolated height) [< 0, tie, > 0]", _arms(ext[x == 0]), need=(0, 2))
            if cfg["out_hpbl"]:
                w2, th, zm = g("u") ** 2 + g("v") ** 2, g("theta_v"), g("z_mc")
                k0 = m["kstart_moist"] - 1
                add("output :1776 MAX(1e-6, u**2 + v**2) [below, tie, above]", _arms(w2[:, k0:-1], 1e-6), need=(0, 2))
                ri = (c["grav"] / th[:, -1:]) * (th - th[:, -1:]) * (zm - zm[:, -1:]) / np.maximum(1e-6, w2)
                ri[:, -1] = 0.0
                ri = ri[:, k0:]
                add("output :1778 Ri - 0.28 [below, tie, above]", _arms(ri[:, :-1], 0.28))
                cr = ((ri[:, :-1] > 0.28) & (ri[:, 1:] <= 0.28)).sum(axis=1)
                add("output :1779 crossings of 0.28 in the column [0, 1, > 1]", _arms(cr, 1))
                add("output :1783 Ri at the start level <= 0.28 [no, yes]", [int(np.sum(ri[:, 0] > 0.28)), int(np.sum(ri[:, 0] <= 0.28))])
        if e == "filtered_gusts" or (e == "statistics" and cfg["itune_gust_diag"] == 4):
            add("gusts :977 MAX(1e-6, time since the reset) [below, tie, above]", _arms(np.array([t - cfg["prev_v10mavg_reset"]]), 1e-6), need=(0, 2))
        if e == "gs_tke" or (e == "statistics" and cfg["ldiagnose_tke"]):
            add("gs_tke :3151 MAX(1e-6, time since the reset) [below, tie, above]", _arms(np.array([t - cfg["prev_gstkeavg_reset"]]), 1e-6), need=(0, 2))
        if e == "statistics":
            for line in (167, 170):
                add(f"stat :{line} MAX(1e-6, p_sim_time) [below, tie, above]", _arms(np.array([t]), 1e-6))
        if e == "filtered_gusts" and t > 1e-6:
            mask = g("mask_mtnpoints_g")
            add("gusts :1029 mask - 0.25 [< 0, tie, > 0]", _arms(mask, 0.25))
            add("gusts :1029 MIN(1, .) [below, tie, above]", _arms(mask, 1.0))
            add("gusts :1013 inwp_sso [off, on]", [cfg["inwp_sso"] == 0, cfg["inwp_sso"] != 0])
            add("gusts :1017 ktop_envel < nlev [no, yes]", [int(np.sum(g("ktop_envel") >= g("u").shape[1])), int(np.sum(g("ktop_envel") < g("u").shape[1]))])
            full = t - cfg["prev_v10mavg_reset"] + 0.5 * dt >= cfg["ff10m_interval"]
            add("gusts :980 interval completed [no, yes]", [not full, full])
            if full:
                add("gusts :1050 tune_gustlim_fac > 0 [no, yes]", [cfg["tune_gustlim_fac"] <= 0, cfg["tune_gustlim_fac"] > 0])
            ff = np.sqrt(z["out_u_10m_a"] ** 2 + z["out_v_10m_a"] ** 2)
            if full:                                             # inside nwp_dyn_gust, with itune_gust_diag = 4
                u1, v1, tcm, fr = g("u")[:, -1], g("v")[:, -1], z["out_tcm_a"], g("lc_frac_t")[:, 0]
                add("util :88 MAX(0, envelope wind - lowest-level wind) [< 0, tie, > 0]", [0, len(ff) * twice, 0], need=(1,),
                    why="read from the call :1045-1047, not measured: both wind pairs are the lowest-level wind, so the difference is exactly 0")
                add("util :125 MAX(tcm, 5e-4) [below, tie, above]", _arms(tcm, 5e-4))
                ustar = np.sqrt(np.maximum(tcm, 5e-4) * (u1 * u1 + v1 * v1))
                x = 0.2 * (ff - (6.0 + 6.0 * fr))
                add("util :103 MIN(2, 0.2 (ff - offset)) [below, tie, above]", _arms(x, 2.0), need=(0, 2))
                add("util :103 MAX(0, .) [< 0, tie, > 0]", _arms(x), need=(0, 2))
                x = 2.0 - (ff + (cfg["tune_gust_factor"] - fr + np.clip(x, 0.0, 2.0)) * ustar) / cfg["tune_gustsso_lim"]
                add("util :105 MIN(1, 2 - gust / limit) [below, tie, above]", _arms(x, 1.0), need=(0, 2))
                add("util :105 MAX(0, .) [< 0, tie, > 0]", _arms(x), need=(0, 2))
            if full and cfg["tune_gustlim_fac"] > 0:
                add("gusts :1053 MAX(0, 30 - ff) [ff > 30, tie, ff < 30]", _arms(30.0 - ff))
                add("gusts :1053 MIN(1, (30 - ff) / 15) [below, tie, above]", _arms((30.0 - ff) / 15.0, 1.0))
        if e == "gs_tke" and t > 1e-6:
            full = t - cfg["prev_gstkeavg_reset"] + 0.5 * dt >= cfg["gstke_interval"]
            add("gs_tke :3154 interval completed [no, yes]", [not full, full])
        if e == "statistics" and t > 1e-6 and "chain" not in name:
            add("stat :343 MAX(gust10, dyn + con) [old, tie, new]", _arms(g("dyn_gust") + g("con_gust"), g("gust10")))
            if cfg["out_tot_pr_max"]:
                add("stat :369 MAX(tot_pr_max, rate) [old, tie, new]", _arms(z["out_tot_prec_rate"], g("tot_pr_max")))
            if cfg["out_kef_hail_max_s"]:
                add("stat :379 MAX(kef_hail_max_s, flux) [old, tie, new]", _arms(g("kef_hail_s"), g("kef_hail_max_s")))
            if m["turb"]:
                add("stat :471 MAX(tilemax, tmax_2m) [old, tie, new]", _arms(g("t_tilemax_inst_2m"), g("tmax_2m")))
                add("stat :472 MIN(tilemin, tmin_2m) [new, tie, old]", _arms(g("t_tilemin_inst_2m"), g("tmin_2m")))
            if cfg["out_freez_rain_prec"]:
                a2, a3 = tm - 0.5, np.minimum(g("t_s"), g("t_g"))
                add("stat :400 t_2m - (tmelt - 0.5) [below, tie, above]", _arms(g("t_2m"), a2))
                add("stat :401 MIN(t_s, t_g) [t_s, tie, t_g]", _arms(g("t_s"), g("t_g")))
                add("stat :401 MIN(t_s, t_g) - (tmelt - 0.5) [below, tie, above]", _arms(a3, a2))
                rest = (g("t_2m") >= a2) & (a3 >= a2)
                both = (g("t_2m") <= tm) & (g("t_g") <= tm)
                add("stat :401 t_2m <= tmelt and t_g <= tmelt where the first two tests fail [no, yes]", [int(np.sum(rest & ~both)), int(np.sum(rest & both))])
            if m["rad"]:
                for line, sfc, dif in ((634, "swflxsfc_a", "asodifu_s"), (675, "swflxsfc_a_os", "asodifu_s_os"), (680, "swflxsfc_a_tan_os", "asodifu_s_tan_os")):
                    if f"out_{sfc}" in z.files:
                        line = line if cfg["lflux_avg"] else {634: 848, 675: 888, 680: 893}[line]
                        add(f"stat :{line} MAX(0, net - diffuse down + diffuse up) [< 0, 0, > 0]", _arms(z[f"out_{sfc}"] - z["out_asodifd_s"] + z[f"out_{dif}"]))
    lim, free = (np.load(d / f"gusts_edges_{k}.npz")["out_dyn_gust"] for k in ("limit", "nolimit"))      # same inputs, limit on / off
    add("gusts :1054 MIN(gust, limit) [limit, gust]", [int(np.sum(lim < free)), int(np.sum(lim == free))])
    zero = []
    for site, counts in S.items():
        arms, why = need[site]
        want = arms if arms is not None else range(len(counts))
        miss = [i for i in want if counts[i] == 0]
        print(f"  census {site}: {[int(x) for x in counts]}" + ("" if arms is None else f"  (required arms {list(want)}: {why})"))
        zero += [site] if miss else []
    print(f"RESULT census {d.name}: {len(S)} sites (expected {N_SITES}); sites with a required arm never taken: {zero or 'none'}")
    stale = [s for s, (arms, _) in need.items() if arms is not None and any(x for i, x in enumerate(S[s]) if i not in arms)]
    print(f"RESULT census exemptions: {sum(a is not None for a, _ in need.values())} sites; exempted arms that are taken after all: {stale or 'none'}")
    # every compiled MIN / MAX must have its site in the census: same ICON file and line
    compiled = set(re.findall(r"^== \S+ (\S+):(\d+)$", minmax_file.read_text(), re.M))
    counted = {(EX.UTIL if s.startswith("util") else EX.DIAG, x) for s in S for x in re.findall(r":(\d+)", s)}
    skipped = sorted(x for x in compiled - counted if any(x[0] == rel and b <= int(x[1]) <= e for rel, b, e, _ in NOT_RUN))
    missing = sorted(compiled - counted - set(skipped))
    print(f"RESULT census against the compiled code: {len(compiled)} source lines with a MIN / MAX; never run by decision (coverage.txt): "
          f"{skipped or 'none'}; without a census site: {missing or 'none'}")
    return 1 if zero or stale or missing or not compiled or len(S) != N_SITES else 0


# --------------------------------------------------------------------------- coverage, min/max listing, hashes
LAND = "land-surface block or field, not applicable (user decision: atmosphere only)"
OTHER = "call of a routine of another port unit, no arithmetic here (vote Q4)"
WW = "weather code and precipitation type: calls, dates and copies for the next call (vote Q4, inwp_gscp = 0)"
TIMER = "ICON timer switched off in the oracle"
HEADER = "compiler branch on the routine header (assumed-shape dummies), not a source branch"
GUST = "arms of nwp_dyn_gust for itune_gust_diag /= 4: calc_filtered_gusts runs only with 4; all arms are banked by scheme nwp_util_phys"
NOT_RUN = [  # (ICON file, first line, last line, reason): the only code the fixtures may leave out
    (EX.DIAG, 110, 122, HEADER), (EX.DIAG, 160, 160, TIMER), (EX.DIAG, 406, 457, LAND), (EX.DIAG, 522, 530, LAND),
    (EX.DIAG, 698, 698, "ELSEIF (.NOT. lflux_avg) after IF (lflux_avg): the false arm cannot occur"), (EX.DIAG, 740, 749, LAND),
    (EX.DIAG, 922, 922, TIMER), (EX.DIAG, 931, 931, HEADER), (EX.DIAG, 1526, 1526, TIMER), (EX.DIAG, 1564, 1571, WW),
    (EX.DIAG, 1733, 1741, "sea-ice / lake ice temperature filled from soil temperature: surface model, not applicable (vote Q6)"),
    (EX.DIAG, 1793, 1856, WW), (EX.DIAG, 1865, 1877, OTHER), (EX.DIAG, 1890, 1914, OTHER), (EX.DIAG, 1915, 1930, OTHER),
    (EX.DIAG, 1932, 1940, OTHER), (EX.DIAG, 1945, 1945, WW), (EX.DIAG, 1954, 1954, TIMER), (EX.UTIL, 92, 99, GUST),
]
# diagnosis_overlap1_x repeats calc_moist_integrals to run CASE (1); the code around that arm is covered by the main module
VARIANT_ONLY = (1203, 1300)


def cmd_coverage(gcovs, map_file):
    spans = json.loads(Path(map_file).read_text())       # {generated file: [[first generated line, ICON file, first ICON line, count], ...]}
    gaps = 0
    for f in map(Path, gcovs):
        gen = f.name[:-5]
        never, untaken, src, ran = set(), set(), None, 0
        for ln in f.read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                src = (int(m.group(2)), m.group(3).strip())
                tag = m.group(1).strip()
                ran += tag not in ("-", "#####", "=====")
                if tag in ("#####", "====="):
                    never.add(src)
            elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
                untaken.add(src)
        why = {}
        for (n, text), what in [(x, "never executed") for x in sorted(never)] + [(x, "untaken branch") for x in sorted(untaken - never)]:
            hit = _icon_line(spans, gen, n)
            reason = next((r for rel, b, e, r in NOT_RUN if rel == hit[0] and b <= hit[1] <= e), None)
            if gen == "diagnosis_overlap1_x.f90" and not VARIANT_ONLY[0] <= hit[1] <= VARIANT_ONLY[1]:
                reason = "outside CASE (1): covered by the main module"
            if reason is None:
                gaps += 1
                print(f"  UNCOVERED without a reason, {what} {hit[0]}:{hit[1]}: {text[:110]}")
            else:
                why.setdefault((reason, what), []).append(hit[1])
        for (reason, what), lines in why.items():
            print(f"  UNCOVERED {what}, lines {lines}: {reason}")
        print(f"RESULT coverage {gen}: {ran} lines executed, {len(never)} never executed, {len(untaken - never)} with an untaken branch")
        gaps += ran == 0
    print(f"RESULT coverage total: {gaps} gaps without a recorded reason")
    return 1 if gaps else 0


def _icon_line(spans, gen, n):
    """ICON file and line of line n of a generated module."""
    return next(((rel, b + n - g) for g, rel, b, cnt in spans[gen] if g <= n < g + cnt), (gen, n))


def cmd_minmax(paths, map_file):
    spans = json.loads(Path(map_file).read_text())
    print("# gfortran 10.2 -O0: every maxsd / minsd with the 6 lines before it, and the ICON line of the statement it belongs to.")
    print("# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src.")
    n = 0
    for path in paths:
        lines = Path(path).read_text().splitlines()
        func = where = "?"
        for i, ln in enumerate(lines):
            m = re.match(r"[0-9a-f]+ <(.+)>:", ln)
            func = m.group(1) if m else func
            m = re.search(r"/([^/]+):(\d+)( \(discriminator \d+\))?$", ln)
            where = "%s:%d" % _icon_line(spans, m.group(1), int(m.group(2))) if m else where
            if re.search(r"\b(maxsd|minsd)\b", ln):
                n += 1
                print(f"== {func} {where}")
                print("\n".join(x for x in lines[max(0, i - 6):i + 1] if re.match(r"\s+[0-9a-f]+:", x)))
    print(f"# {n} sites")
    return 0 if n else 1


def cmd_hashes(d):
    for f in sorted(d.glob("*.npz")):
        z, h = np.load(f), hashlib.sha256()
        for k in sorted(z.files):
            h.update(k.encode()), h.update(np.ascontiguousarray(z[k]).tobytes())
        print(f"content_sha256 {f.name} {h.hexdigest()} arrays {len(z.files)} bytes {f.stat().st_size}")
    return 0


if __name__ == "__main__":
    mode, *arg = sys.argv[1:]
    p = [Path(x) for x in arg]
    sys.exit({"fixtures": lambda: cmd_fixtures(*p), "compare": lambda: cmd_compare(*p), "selftest": lambda: cmd_selftest(*p),
              "census": lambda: cmd_census(*p),  # directory, MIN / MAX listing
              "coverage": lambda: cmd_coverage(p[:-1], p[-1]), "minmax": lambda: cmd_minmax(p[:-1], p[-1]),
              "hashes": lambda: cmd_hashes(*p)}[mode]())
