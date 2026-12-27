"""ICON upper-atmosphere drag / diffusion / inputs compiled-oracle harness (compute node, through
scripts/cluster/icon_physics/build_run_upatmo_drag_oracle.sbatch).

  fixtures LIB OUT_DIR       run every case of fixtures.py and the composed column; bank inputs as passed (in_*) and results
                             (out_*); check zeros outside the level and column range, error codes, finite values
  sensitivity LIB            every real input, pairs of swapped inputs and the options must change the result
  facts DIR                  the numbers RULES.md quotes from the bank, and closures that do not use the port
  compare DIR_A DIR_B        bitwise comparison of every banked output; file sets, key sets and inputs must agree
  coverage GCOV_DIR EXTRACT_DIR ICON_SRC   never-executed lines and untaken branches of the kernels and of every span

Verdict lines start with RESULT.  Bitwise = identical bytes, shape and dtype (so a NaN must be the same NaN, -0 is not 0)."""
import argparse
import ctypes as C
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import extract as ex  # noqa: E402
import fixtures as fx  # noqa: E402

# Arguments in Fortran order as name:kind[:shape]; i / d = integer / double by value, in = double array ICON must not
# change, io / ioi = double / integer array read back, inout = double array in and out.  Shapes are checked before the call.
CELL = "kbdim,klev"
HALF = "kbdim,klev+1"
GAS = "kbdim,klev,6"


def _f(names, kind="in", shape=CELL):
    return " ".join(f"{a}:{kind}:{shape}" for a in names.split()) + " "


DIMS = "kbdim:i klev:i jcs:i jce:i "
OPT = "has_start:i istart:i has_end:i iend:i "
ENTRIES = {
    "info": "ok:ioi:1 ids:ioi:14 c:io:21 factors:io:6,3 coupling:io:3 invalid:ioi:1",
    "iondrag": DIMS + OPT + "has_err:i solvar_type:i psteplen:d lat:in:kbdim " + _f("pum1 pvm1 pqm1 grav pgeom1 pcp")
               + _f("pvom pvol ptte", "io") + "ierr:ioi:1",
    "vdfmol": DIMS + "ktracer:i " + OPT + "has_err:i psteplen:d ptvm1:in:kbdim,klev ptm1:in:kbdim,klev pqm1:in:kbdim,klev,ktracer "
              + _f("pum1 pvm1 papm1") + _f("paphm1", "in", HALF) + _f("grav amu") + _f("ptte pvom pvol", "io")
              + _f("pqte", "io", "kbdim,klev,ktracer") + "ierr:ioi:1",
    "fric": DIMS + OPT + "has_heatdiff:i heatdiff:i " + _f("ptm1 ptvm1 pum1 pvm1 papm1") + _f("paphm1", "in", HALF)
            + _f("grav amu cp") + _f("ptte_fc", "io"),
    "air": DIMS + "has_kstart:i kstart:i " + _f("tracer", "in", "kbdim,klev,3") + _f("airmass") + _f("mdry cpair", "io"),
    "gas": DIMS + _f("gas_in", "in", GAS) + _f("mdry") + _f("gas vmr col cumcol", "io", GAS),
    "setup": DIMS + "chemheat:i gradh:in:klev " + _f("z_mc") + _f("grav amd sclrlw effrsw", "io"),
    "merge": DIMS + "on_imf:i start_imf:i end_imf:i on_rad:i start_rad:i end_rad:i "
             + _f("vdfmol fric joule srbc nlte euv no chemheat effrsw sclrlw radsw radlw") + _f("total", "io"),
    "exner": DIMS + "use_temp:i use_qx:i icoupling:i istart:i iend:i " + _f("exner temp qv temp_tot qx_tot") + _f("total", "io"),
    "qv_update": DIMS + "istart:i iend:i dt_loc:d " + _f("ddt_qv airmass") + _f("qv", "inout") + "constrained:ioi:1",
}
SPANS_KEEP = ("exner", "qv_update", "merge", "air", "gas", "setup")   # spans: cells outside the loops keep the caller's value
IDS = "norm low high transient o3 o2 o co2 no n2 diag ngas success ncoupling".split()
CONSTS = ("argas avo tmelt rd rv cpd cpv cvd vtmpc1 vtmpc2 rd_o_cpd grav amd dbl_eps cvdifts zeroz onez effrswmin inv_vtmpc1 cvd_o_cpd "
          "eps_update").split()
_PD = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")
_PI = np.ctypeslib.ndpointer(dtype=np.int32, flags="F_CONTIGUOUS")
_CT = {"i": C.c_int, "d": C.c_double, "in": _PD, "io": _PD, "inout": _PD, "ioi": _PI}


class Oracle:
    def __init__(self, libpath):
        self.lib, self.spec = C.CDLL(str(libpath)), {}
        for name, s in ENTRIES.items():
            self.spec[name] = [(a.split(":") + [None])[:3] for a in s.split()]
            fn = getattr(self.lib, "oracle_" + name)
            fn.restype, fn.argtypes = None, [_CT[kind] for _, kind, _ in self.spec[name]]
        i = self.raw_info = self.call("info")
        self.info = {**dict(zip(IDS, map(int, i["ids"]))), **dict(zip(CONSTS, map(float, i["c"])))}
        want = (1, 1, 1, 2, 3, 4, 5, 6, 6, 6, 0)
        if (int(i["ok"][0]), int(i["invalid"][0]), *(self.info[g] for g in fx.GASES), self.info["diag"], self.info["ngas"],
                self.info["success"]) != want:
            raise RuntimeError(f"unexpected kinds or option numbers {self.info}")

    def call(self, name, **kw):
        """Returns the outputs; works on Fortran-ordered copies, outputs start as FILL / NO_ERR."""
        spec = self.spec[name]
        want = {a for a, kind, _ in spec if kind not in ("io", "ioi")}
        if set(kw) != want:
            raise TypeError(f"{name}: arguments {sorted(set(kw) ^ want)} missing or unknown")
        scal = {a: int(kw[a]) for a, kind, _ in spec if kind == "i"}
        args, buf, before = [], {}, {}
        for a, kind, shape in spec:
            if kind in ("i", "d"):
                args.append(int(kw[a]) if kind == "i" else float(kw[a]))
                continue
            dims = tuple(eval(d, {}, scal) for d in shape.split(","))  # noqa: S307 (own spec strings)
            if kind in ("io", "ioi"):
                buf[a] = np.full(dims, fx.FILL, order="F") if kind == "io" else np.full(dims, fx.NO_ERR, dtype=np.int32)
            else:
                buf[a] = np.array(kw[a], dtype=np.float64, order="F", copy=True)
                before[a] = buf[a].copy(order="F")
            if buf[a].shape != dims:
                raise ValueError(f"{name}: {a} has shape {buf[a].shape}, the wrapper declares {dims}")
            args.append(buf[a])
        getattr(self.lib, "oracle_" + name)(*args)
        for a, kind, _ in spec:
            if kind == "in" and buf[a].tobytes() != before[a].tobytes():
                raise AssertionError(f"{name}: INTENT(IN) {a} modified")
        return {a: buf[a] for a, kind, _ in spec if kind in ("io", "ioi", "inout")}


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.asfortranarray(a).tobytes() == np.asfortranarray(b).tobytes()


def loop_mask(entry, kw):
    """Cells ICON's loops write (True), written down from the Fortran text."""
    n, k = kw["kbdim"], kw["klev"]
    col, lev = np.zeros(n, bool), np.ones(k, bool)
    col[kw["jcs"] - 1:kw["jce"]] = True
    if entry in ("exner", "qv_update"):
        lev = (np.arange(1, k + 1) >= kw["istart"]) & (np.arange(1, k + 1) <= kw["iend"])
        if entry == "exner" and not (kw["use_temp"] or kw["use_qx"]):
            lev[:] = False
    elif entry in ("iondrag", "vdfmol", "fric"):
        s, e = fx.level_range(kw)
        lev = (np.arange(1, k + 1) >= s) & (np.arange(1, k + 1) <= e)
        if entry == "iondrag" and kw["solvar_type"] not in (1, 2, 3) or entry != "iondrag" and s >= e:
            lev[:] = False
    return col[:, None] & lev[None, :]


def check_outside(name, entry, kw, out):
    """Kernels return 0 outside their loops, the spans leave the caller's value (-999, or the input for qv)."""
    m = loop_mask(entry, kw)
    for a, x in out.items():
        if x.dtype != np.float64:
            continue
        outside = x[~m]
        want = kw["qv"][~m] if entry == "qv_update" else np.full(outside.shape, fx.FILL if entry in SPANS_KEEP else 0.0)
        if a == "gas":                                    # five given profiles; the N2 slot is overwritten inside the loops only
            want = kw["gas_in"][~m]
            if not same(x[:, :, :5], kw["gas_in"][:, :, :5]):
                raise AssertionError(f"{name}: a given gas profile was changed")
        if not same(outside, want):
            raise AssertionError(f"{name}: {a} is not left alone outside the loops")
        if (x[m] == fx.FILL).any():
            raise AssertionError(f"{name}: {a} not written inside the loops")


def check_cut(o, name, entry, kw, out):
    """A level range is ICON on the cut-out layers alone, a column range ICON on those columns alone."""
    s, e = fx.level_range(kw)
    m = loop_mask(entry, kw)
    if not m.any():
        return 0
    cols, sub = slice(kw["jcs"] - 1, kw["jce"]), {}
    for a, kind, shape in o.spec[entry]:
        if kind == "in":
            x = np.asarray(kw[a])[cols]
            sub[a] = x if shape == "kbdim" else x[:, s - 1:e + (shape == HALF)]
    n = kw["jce"] - kw["jcs"] + 1
    part = o.call(entry, **{**kw, **fx.NO_OPTIONS, **sub, "kbdim": n, "klev": e - s + 1, "jcs": 1, "jce": n})
    for a, x in out.items():
        if x.dtype == np.float64 and not same(x[cols][:, s - 1:e], part[a]):
            raise AssertionError(f"{name}: {a} differs from ICON on the cut-out sub-array")
    return int((s, e, n) != (1, kw["klev"], kw["kbdim"]))          # full calls are compared too, but not counted


def run_chain(o):
    """One composed step with ICON's own hand-over between the routines (mo_nwp_upatmo_interface.f90:411-493, :951-1198, :1811-1851)."""
    c = fx.chain_inputs(o.info)
    n, k = c["t"].shape
    d, dt, no = dict(kbdim=n, klev=k, jcs=1, jce=n), 300.0, fx.NO_OPTIONS
    qv, r = c["tracer"][:, :, 0], {}

    def step(entry, **kw):
        out = o.call(entry, **d, **kw)
        r.update({f"{entry}_{a}": x for a, x in out.items() if x.dtype == np.float64})
        return out
    s = step("setup", chemheat=1, gradh=c["gradh"], z_mc=c["z"])
    a = step("air", has_kstart=1, kstart=k, tracer=c["tracer"], airmass=c["airmass"])
    top = dict(no, has_end=1, iend=24)
    i = step("iondrag", **dict(top, iend=20), has_err=1, solvar_type=o.info["norm"], psteplen=dt, lat=c["lat"], pum1=c["u"], pvm1=c["v"],
             pqm1=qv, grav=s["grav"], pgeom1=c["geopot"], pcp=a["cpair"])
    m = step("vdfmol", ktracer=1, **top, has_err=1, psteplen=dt, ptvm1=c["tv"], ptm1=c["t"], pqm1=qv[:, :, None], pum1=c["u"], pvm1=c["v"],
             papm1=c["pf"], paphm1=c["ph"], grav=s["grav"], amu=s["amd"])
    f = step("fric", **dict(top, iend=18), has_heatdiff=1, heatdiff=0, ptm1=c["t"], ptvm1=c["tv"], pum1=c["u"], pvm1=c["v"], papm1=c["pf"],
             paphm1=c["ph"], grav=s["grav"], amu=s["amd"], cp=a["cpair"])
    t = step("merge", on_imf=1, start_imf=1, end_imf=24, on_rad=1, start_rad=1, end_rad=k, vdfmol=m["ptte"], fric=f["ptte_fc"], joule=i["ptte"],
             effrsw=s["effrsw"], **{x[4:]: v for x, v in c.items() if x.startswith("rad_")})
    qx = np.where(np.arange(k)[None, :] < 24, m["pqte"][:, :, 0], 0.0)                # :1065-1081, a copy
    step("exner", use_temp=1, use_qx=1, icoupling=2, istart=1, iend=k, exner=c["exner"], temp=c["t"], qv=qv, temp_tot=t["total"], qx_tot=qx)
    step("qv_update", istart=1, iend=24, dt_loc=dt, ddt_qv=qx, airmass=c["airmass"], qv=qv)
    if any((x == fx.FILL).any() or not np.isfinite(x).all() for x in r.values()):
        raise AssertionError("chain: unwritten or non-finite values")
    return {**{f"in_{a}": np.ascontiguousarray(x) for a, x in c.items()}, **{f"out_{a}": np.ascontiguousarray(x) for a, x in r.items()}}


def cmd_fixtures(lib, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    o, meta, first, cuts = Oracle(lib), {}, None, 0
    i = o.raw_info
    np.savez_compressed(out_dir / "constants.npz", out_ids=i["ids"], out_c=i["c"], out_factors=np.ascontiguousarray(i["factors"]),
                        out_coupling=i["coupling"])
    meta["constants"] = dict(entry="info", ids=IDS, c=CONSTS, factors=["vmr2mmr", "mmr2vmr", "mass2mol"], gases=fx.GASES,
                             coupling=["isobaric", "isochoric", "entropic"])
    for name, entry, kw, calls in fx.cases(o.info):
        outs = {}
        for label, over in (calls or {None: {}}).items():
            full, tag = {**kw, **over}, f"{name} {label}"
            out = outs[label] = o.call(entry, **full)
            if "ierr" in out:
                pivot = name == "vdfmol_small_pivot" and label[:2] in ("t_", "u_")
                want = fx.expected_error(entry, full, pivot)
                if out["ierr"][0] != want:
                    raise AssertionError(f"{tag}: error code {out['ierr'][0]}, expected {want}")
                if pivot:                                 # what ICON leaves behind: T done or not, the rest zero
                    done = {a: bool((out[a] != 0.0).any()) for a in ("ptte", "pvom", "pvol", "pqte")}
                    if done != dict(ptte=label[0] == "u", pvom=False, pvol=False, pqte=False):
                        raise AssertionError(f"{tag}: unexpected content {done}")
            if not (name == "vdfmol_small_pivot" and label[:2] in ("t_", "u_")):
                check_outside(tag, entry, full, out)
            if name.endswith("_options"):
                cuts += check_cut(o, tag, entry, full, out)
            bad = any(np.isfinite(x).all() == (name in fx.NOT_FINITE) for x in out.values() if x.dtype == np.float64)
            if bad:
                raise AssertionError(f"{tag}: finite / not finite against expectation")
            first = first or (name, entry, full, out)
        bank = {f"out_{a}": np.stack([outs[c][a] for c in outs]) if calls else np.ascontiguousarray(outs[None][a]) for a in next(iter(outs.values()))}
        np.savez_compressed(out_dir / f"{name}.npz", **{f"in_{a}": np.array(v, order="C") for a, v in kw.items()}, **bank)
        meta[name] = dict(entry=entry, calls=None if calls is None else {
            c: {a: np.asarray(v).tolist() for a, v in over.items()} for c, over in calls.items()})
        big = ", ".join(f"{a} {np.abs(x[np.isfinite(x) & (x != fx.FILL)]).max(initial=0.0):.3e}" for a, x in bank.items() if x.dtype == np.float64)
        print(f"RESULT {name}: {len(outs)} calls, largest magnitudes: {big}")
    np.savez_compressed(out_dir / "chain.npz", **run_chain(o))
    meta["chain"] = dict(entry="run_oracle.py run_chain", calls=None)
    print(f"RESULT options: {cuts} calls with a level or column range equal ICON on the cut-out sub-array")
    name, entry, full, ref = first
    again = o.call(entry, **full)
    if not all(same(again[a], ref[a]) for a in ref):
        print(f"RESULT {name}: first call vs repeated as the last call: DIFFERENT")
        return 1
    print(f"RESULT {name}: first call vs repeated as the last call: BITWISE")
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    size = sum(f.stat().st_size for f in out_dir.glob("*"))
    print(f"RESULT fixtures {out_dir}: {len(meta)} files, {sum(len(m.get('calls') or [0]) for m in meta.values())} calls, {size} bytes")
    return 0


# inputs that enter only as a product or a pair ICON treats alike: swapping them cannot be seen
SWAPS = {"iondrag_columns": "pum1,pvm1 grav,pcp pqm1,pcp pgeom1,pcp", "vdfmol_columns": "ptvm1,ptm1 pum1,pvm1 grav,amu",
         "fric_columns": "ptm1,ptvm1 grav,amu grav,cp", "merge": "effrsw,sclrlw radsw,radlw srbc,radsw nlte,radlw",
         "exner": "temp_tot,qx_tot exner,qv temp,exner"}


def cmd_sensitivity(lib):
    """If a result did not notice one of these changes, the fixtures could not catch a port that ignores or swaps it."""
    o, bad, count = Oracle(lib), [], 0
    by_name = {c[0]: c for c in fx.cases(o.info)}

    def test(label, name, over, base=()):
        nonlocal count
        _, entry, kw, _ = by_name[name]
        kw = {**kw, **dict(base)}
        a, b = o.call(entry, **kw), o.call(entry, **{**kw, **over})
        n = {x: int((a[x] != b[x]).sum()) for x in a if a[x].dtype == np.float64}
        count += 1
        if not sum(n.values()):
            bad.append(label)
        print(f"  {label}: changed cells {n}")
    heat = fx.HEAT["heatdiff_on"]
    for name, base in (("iondrag_columns", ()), ("vdfmol_columns", ()), ("fric_columns", heat), ("air_columns", ()), ("gas_columns", ()),
                       ("setup_ramp", ()), ("merge", ()), ("exner", ()), ("qv_update", ())):
        entry, kw = by_name[name][1:3]
        for a, kind, _ in o.spec[entry]:
            if kind in ("in", "inout", "d"):
                test(f"{name}: {a} times 1 + 1e-6", name, {a: np.asarray(kw[a]) * (1.0 + 1.0e-6)}, base)
        for pair in SWAPS.get(name, "").split():
            x, y = pair.split(",")
            test(f"{name}: {x} and {y} swapped", name, {x: kw[y], y: kw[x]}, base)
    g, t = by_name["gas_columns"][2]["gas_in"], by_name["air_columns"][2]["tracer"]
    for i in range(5):
        j = (i + 1) % 5
        test(f"gas_columns: {fx.GASES[i]} and {fx.GASES[j]} swapped", "gas_columns", dict(gas_in=g[:, :, [j if x == i else i if x == j else x for x in range(6)]]))
    test("air_columns: qv and qc swapped", "air_columns", dict(tracer=t[:, :, [1, 0, 2]]))
    test("air_columns: qi dropped", "air_columns", dict(tracer=t * np.array([1.0, 1.0, 0.0])))
    test("air_columns: kstart_moist one level later", "air_columns", dict(has_kstart=1, kstart=21), dict(has_kstart=1, kstart=20))
    n2 = g.copy()
    n2[:, :, 5] = 7.0
    if any(not same(o.call("gas", **{**by_name["gas_columns"][2], "gas_in": x})[a], y)
           for x in (n2,) for a, y in o.call("gas", **by_name["gas_columns"][2]).items()):
        bad.append("the N2 input slot is read")
    print(f"RESULT sensitivity: {count - len(bad)} of {count} changes are visible -> {'ALL SEEN' if not bad else 'NOT SEEN: ' + str(bad)}; "
          "the N2 input slot is not read")
    return 1 if bad else 0


def cmd_facts(bank):
    def z(name):
        return np.load(bank / f"{name}.npz")
    calls = {k: list(v["calls"] or [None]) for k, v in json.loads((bank / "meta.json").read_text()).items() if "calls" in v}
    con = z("constants")
    c = dict(zip(CONSTS, con["out_c"]))
    day, bad = 86400.0, []
    print("  factors per gas (vmr2mmr, mmr2vmr, mass2mol): " + "; ".join(f"{g} " + " ".join(f"{x:.6g}" for x in r) for g, r in zip(fx.GASES, con["out_factors"])))
    print(f"  coupling factors {con['out_coupling'].tolist()}")
    # iondrag: kinetic energy lost = heat gained, with the heat capacity ICON divides by (which holds the humidity factor twice)
    x = z("iondrag_columns")
    dt, u, v = 300.0, x["in_pum1"], x["in_pvm1"]
    du, dv, dT = (x[f"out_{a}"][0] for a in ("pvom", "pvol", "ptte"))
    dke = (u + 0.5 * dt * du) * dt * du + (v + 0.5 * dt * dv) * dt * dv
    heat = dt * dT * (1.0 + c["vtmpc2"] * x["in_pqm1"]) * x["in_pcp"]
    miss = np.abs(dke + heat).max() / np.abs(dke).max()
    print(f"RESULT facts iondrag: |kinetic energy change + heat| <= {miss:.1e} of the largest change")
    if not miss < 1.0e-12:
        bad.append("iondrag energy")
    height = x["in_pgeom1"] / x["in_grav"]
    for lo, hi in ((0, 20), (20, 30), (30, 50), (60, 80), (80, 120), (120, 160), (160, 250), (250, 420)):
        m = (height >= lo * 1e3) & (height < hi * 1e3)
        print(f"  iondrag, {lo} to {hi} km: median |du/dt| {day * np.median(np.abs(du[m])):.3g} m/s/day, median Joule heating {day * np.median(dT[m]):.3g} K/day, "
              f"largest |du/dt| {np.abs(du[m]).max():.2e} m/s2")
    q2 = 1.0 + c["vtmpc2"] * 0.04
    print(f"  F3 at q = 0.04 the second humidity factor lowers the Joule heating by {100 * (1 - 1 / q2):.1f} %, at q = 1e-5 by {100 * (1 - 1 / (1 + c['vtmpc2'] * 1e-5)):.1e} %")
    o = z("iondrag_options")
    j = calls["iondrag_options"].index("levels_start_above_model_top")
    top = int((o["out_pvom"][j][:, 0] != 0.0).sum())
    print(f"  F1 range (1, 0): iondrag changes the top layer in {top} of 8 columns; vdf_mol and fric_heat change nothing: "
          f"{not z('vdfmol_options')['out_ptte'][calls['vdfmol_options'].index('levels_start_above_model_top')].any()}, "
          f"{not z('fric_options')['out_ptte_fc'][calls['fric_options'].index('levels_start_above_model_top')].any()}")
    x55 = z("iondrag_55km")
    nan = [int(np.isnan(x55[f"out_{a}"]).sum()) for a in ("pvom", "pvol", "ptte")]
    print(f"  F2 at pgeom1 = 55 km * grav: {nan} of {x55['out_pvom'].size} values of du/dt, dv/dt, dT/dt are NaN")
    if nan != [x55["out_pvom"].size] * 3:
        bad.append("NaN at 55 km")
    e = z("iondrag_edges")
    h, lat = e["in_pgeom1"] / e["in_grav"], e["in_lat"][:, None]
    m = (h > 6.5e4) & (h < 5.0e5) & (e["in_pvm1"] == 0.0) & (e["in_pum1"] != 0.0) & (np.abs(lat) > 0.1) & (np.abs(lat) < 1.5)
    turn = np.sign(e["out_pvol"][calls["iondrag_edges"].index("norm_1e-3s")] * e["in_pum1"] * lat)[m]
    print(f"  F7 purely zonal wind, 65 to 500 km: the meridional tendency has the sign of the Coriolis tendency (-lat * u) in {int((turn < 0).sum())} of {turn.size} cells")
    # vdf_mol: column sums weighted with the layer thickness it uses are conserved, for u, v, T and both tracers
    x = z("vdfmol_columns")
    w = np.diff(x["in_paphm1"], axis=1) / x["in_grav"]
    for i, lab in enumerate(calls["vdfmol_columns"]):
        worst = 0.0
        for d in (*(x[f"out_{a}"][i] for a in ("ptte", "pvom", "pvol")), *np.moveaxis(x["out_pqte"][i], 2, 0)):
            size = (w * np.abs(d)).sum(1)
            if not (np.isfinite(size) & (size > 0.0)).all():
                raise AssertionError(f"vdf_mol {lab}: a column without a finite, non-zero tendency proves nothing")
            worst = max(worst, float((np.abs((w * d).sum(1)) / size).max()))
        print(f"RESULT facts vdf_mol {lab}: column sum of (layer mass x tendency) <= {worst:.1e} of the sum of absolute values")
        if worst > 1.0e-6:
            bad.append("vdf_mol conservation")
    lev = np.sqrt(x["in_paphm1"][:, 1:] * x["in_paphm1"][:, :-1])
    y = z("fric_columns")
    for lo, hi in ((1e-7, 1e-5), (1e-5, 1e-3), (1e-3, 1e-1), (1e-1, 30.0)):
        m, m2 = (lev >= lo) & (lev < hi), (y["in_papm1"] >= lo) & (y["in_papm1"] < hi)
        on = y["out_ptte_fc"][calls["fric_columns"].index("heatdiff_on")][m2]
        off = y["out_ptte_fc"][0][m2]
        print(f"  {lo:g} to {hi:g} Pa: median |dT/dt| by molecular diffusion {day * np.median(np.abs(x['out_ptte'][0][m])):.3g} K/day, by friction "
              f"{day * np.median(off):.3g}, the heat-diffusion option adds {day * np.median(on - off):.3g}")
    if (y["out_ptte_fc"] < 0.0).any():
        bad.append("negative frictional heating")
    # qv update: change of the column vapour against the clipped change ICON meant to remove
    x = z("qv_update")
    q, m, dt = x["in_qv"], x["in_airmass"], float(x["in_dt_loc"])
    d = np.maximum(dt * x["in_ddt_qv"] * m, -q * m)
    net, total = d.sum(1), (q * m).sum(1)
    got = ((x["out_qv"][0] - q) * m).sum(1)
    ok = total > c["eps_update"]
    rows = "conserving,one layer clipped,not conserving,not conserving and clipped,dry,dry and moistened,below the floor,all removed,edge,edge,random,random".split(",")
    for i, lab in enumerate(rows):
        print(f"  F6 qv_update row {i} ({lab}): column vapour {total[i]:.3e} kg/m2, clipped change {net[i]:+.3e}, change ICON makes {got[i]:+.3e}"
              + (f" = {got[i] / net[i]:.6f} times, {100 * got[i] / total[i]:+.3f} % of the column" if ok[i] and abs(net[i]) > 1e-9 * total[i] else ""))
    r = [got[i] / net[i] for i in (1, 2, 3)]
    if max(abs(v - 2.0) for v in r) > 1.0e-6:
        bad.append("qv_update factor 2")
    print(f"RESULT facts qv_update: the column changes by {min(r):.9f} to {max(r):.9f} times the clipped change (rows 1 to 3); smallest new qv {x['out_qv'][0].min():.3e}")
    flags = dict(zip(calls["qv_update"], x["out_constrained"][:, 0].tolist()))
    print(f"  ICON's flag 'clip took effect' per call: {flags}")
    if (flags["all"], flags["row_7_alone"], flags["row_1_alone"]) != (1, 0, 1):
        bad.append("clip flag")
    mv, dmv = q * m, dt * x["in_ddt_qv"] * m
    print(f"  census qv_update (mv against -dmv, below / at / above): {int((mv < -dmv).sum())} / {int((mv == -dmv).sum())} / {int((mv > -dmv).sum())}; "
          f"columns with total below {c['eps_update']:.2e}: {int((total < c['eps_update']).sum())} of {len(total)}")
    s = z("setup_ramp")["in_z_mc"]
    print(f"  census efficiency ramp: {int((s <= c['zeroz']).sum())} cells at or below 70 km, {int(((s > c['zeroz']) & (s < c['onez'])).sum())} inside, {int((s >= c['onez']).sum())} at or above 80 km")
    g = z("gas_columns")["out_gas"][0][:, :, 5]
    if not (g == 0).any():
        bad.append("no exact zero of N2")
    print(f"  census N2 as the rest: {int((g < 0).sum())} negative, {int((g == 0).sum())} zero, {int((g > 0).sum())} positive cells")
    print(f"RESULT facts: {'CLOSED' if not bad else 'NOT CLOSED ' + str(bad)}")
    return 1 if bad else 0


def cmd_compare(a, b):
    na, nb = sorted(f.name for f in a.glob("*.npz")), sorted(f.name for f in b.glob("*.npz"))
    text, text_b = ((d / "meta.json").read_text() for d in (a, b))
    if not na or na != nb or text != text_b or sorted(json.loads(text)) != [f[:-4] for f in na]:
        print(f"RESULT compare {a.name} vs {b.name}: FILE SETS OR META DIFFER")
        return 1
    n, differ, wrong = 0, 0, []
    for f in na:
        za, zb = np.load(a / f), np.load(b / f)
        keys = [k for k in za.files if k.startswith("out_")]
        if set(za.files) != set(zb.files) or not keys:
            wrong.append(f)
            continue
        wrong += [f"{f}:{k}" for k in za.files if not k.startswith("out_") and not same(za[k], zb[k])]
        for k in keys:
            n += 1
            x, y = za[k], zb[k]
            if not same(x, y):
                differ += 1
                cells = f"{int((x != y).sum())} of {x.size} cells differ" if x.shape == y.shape else "shapes differ"
                print(f"  {f[:-4]} {k}: NOT bitwise ({cells})")
    ok = not differ and not wrong
    print(f"RESULT compare {a.name} vs {b.name}: {n - differ}/{n} output arrays bitwise equal"
          + (f"; STRUCTURE OR INPUT MISMATCH in {wrong}" if wrong else "") + (" -> BITWISE" if ok else " -> NOT BITWISE"))
    return 0 if ok else 1


# Source lines the fixtures cannot reach, with the reason (first line, last line)
UNREACHABLE = {
    "mo_upatmo_phy_vdfmol.f90": [
        (383, 384, "v equation: first pivot, the same number as in the u equation"), (391, 392, "v equation: error return"),
        (403, 404, "v equation: later pivot, the same numbers as in the u equation"), (411, 412, "v equation: error return"),
        (452, 453, "tracers: first pivot, the same number as in the u equation"), (460, 461, "tracers: error return"),
        (472, 473, "tracers: later pivot, the same numbers as in the u equation"), (480, 481, "tracers: error return")],
}


def statement(lines, k):
    """Line numbers (1-based) of the continued Fortran statement that holds line k."""
    def goes_on(i):
        return 1 <= i <= len(lines) and lines[i - 1].split("!")[0].rstrip().endswith("&")
    a = b = k
    while goes_on(a - 1):
        a -= 1
    while goes_on(b):
        b += 1
    return set(range(a, b + 1))


def cmd_coverage(gcov_dir, extract_dir, icon_src):
    listings = [("mo_upatmo_phy_iondrag.f90", icon_src / "upatmo/physics/mo_upatmo_phy_iondrag.f90", 0),
                ("mo_upatmo_phy_vdfmol.f90", icon_src / "upatmo/physics/mo_upatmo_phy_vdfmol.f90", 0),
                ("mo_upatmo_phy_fric.f90", icon_src / "upatmo/physics/mo_upatmo_phy_fric.f90", 0)]
    listings += [(f"{n}.inc", extract_dir / f"{n}.inc", first - 1) for n, (_, first, _) in ex.SPANS.items() if not n.endswith(("_par", "_ids"))]
    missed = 0
    for name, source, offset in listings:
        path = gcov_dir / f"{name}.gcov"
        if not path.exists():
            print(f"RESULT coverage {name}: no listing -> NO COVERAGE DATA")
            return 1
        never, untaken, ran, src = {}, {}, set(), (0, "")
        for ln in path.read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                src = (int(m.group(2)), m.group(3).strip())
                if m.group(1).strip() == "#####":
                    never[src[0]] = src[1]
                elif m.group(1).strip()[0].isdigit():
                    ran.add(src[0])
            elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
                untaken[src[0]] = src[1]
        lines = source.read_text().splitlines()                  # the listing must be the whole file, not a piece of it
        if src != (len(lines), lines[-1].strip()) or not ran:
            print(f"RESULT coverage {name}: the listing ends at line {src[0]} of {len(lines)} -> NO COVERAGE DATA")
            return 1
        for k in [k for k in never if statement(lines, k) & ran]:    # a continued statement that ran: gfortran puts its
            untaken[k] = never.pop(k)                                # own overflow test on the other lines
        known = {k: why for a, b, why in UNREACHABLE.get(name, ()) for k in range(a, b + 1)}
        wrong = sorted(set(known) & ran)
        if wrong:
            print(f"RESULT coverage {name}: lines {wrong} are listed as unreachable but were executed")
            return 1
        open_ = {k: v for k, v in never.items() if k not in known}
        ut = {k: v for k, v in untaken.items() if k not in never}
        missed += len(open_)
        where = "" if not offset else f" ({ex.SPANS[name[:-4]][0].split('/')[-1]}:{ex.SPANS[name[:-4]][1]}-{ex.SPANS[name[:-4]][2]})"
        print(f"RESULT coverage {name}{where}: {len(ran)} lines executed, {len(open_)} never executed, {len(never) - len(open_)} unreachable, "
              f"{len(ut)} executed lines with an untaken branch")
        for lab, d in (("never-executed", open_), ("unreachable", {k: f"{v}   <- {known[k]}" for k, v in never.items() if k in known}), ("untaken-branch", ut)):
            for k, v in sorted(d.items()):
                print(f"  UNCOVERED {lab} :{k + offset}: {v[:150]}")
    return 1 if missed else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    todo = {"fixtures": (cmd_fixtures, "lib out"), "sensitivity": (cmd_sensitivity, "lib"), "facts": (cmd_facts, "bank"),
            "compare": (cmd_compare, "a b"), "coverage": (cmd_coverage, "gcov_dir extract_dir icon_src")}
    for cmd, (_, names) in todo.items():
        s = sp.add_parser(cmd)
        for n in names.split():
            s.add_argument(n, type=Path)
    a = ap.parse_args()
    fn, names = todo[a.cmd]
    return fn(*(getattr(a, n) for n in names.split()))


if __name__ == "__main__":
    sys.exit(main())
