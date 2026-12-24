"""Run the compiled ICON COSMO turbulence oracle over the synthetic fixtures and bank
every call's inputs and outputs (one npz per call) for the port comparison.

Sequence = ICON 2026.10's, glue included:
  init  (mo_nwp_phy_init.f90:1663 turbtran iini=1, then turbdiff iini=1; cold start:
         lturb_init -> igz0inp=0, ltkeinp=F; afterwards tke = 0.5 tvs^2)
  steps (mo_nh_interface_nwp.f90: nwp_turbdiff at :910 before nwp_turbtrans at :1456):
         z_tvs = sqrt(2 tke); zero u/v/t/qv/qc tendencies; turbdiff(iini=0) -> vertdiff;
         tke = 0.5 z_tvs^2 (mo_nwp_turbdiff_interface.f90:824); then turbtran with
         iini = tdc%iinit (-1 on the first step, 0 later; mo_nwp_turbtrans_interface.f90:1303)
         on the lowest-level slices, and tke(ke1) = 0.5 z_tvs(3)^2 (:1179).
Between steps the atmospheric state is whatever ICON's INOUT arrays return; pressure,
density and exner stay fixed (the dynamics' job), so this certifies each routine call for
its banked inputs, not an ICON trajectory.
vertdiff's flux boundary condition (lsfluse = tdc%lsflcnd = T) reads shfl_s/qvfl_s.  In ICON
nwp_surface runs first and over land those are TERRA's fluxes; here they are turbtran's
(TERRA is out of scope), so the vertdiff calls certify vertdiff for given fluxes only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as F  # noqa: E402
from oracle import SENTINEL_BITS, Oracle  # noqa: E402

NSTEPS = 5


def lowest(a, ke, names2, names3):
    """ICON's lowest-level slices for turbtran: 2 full levels, 3 half levels."""
    out = {}
    for k in names2:
        out[k] = a[k][:, ke - 2:ke]
    for k in names3:
        out[k] = a[k][:, ke - 2:ke + 1]
    return out


def run(lib, outdir):
    ora = Oracle(lib)
    fx = F.build()
    ke = F.KE
    n = fx["t"].shape[0]
    ref = F.vct_a()
    k1500, kmoist = F.k1500m(ref), F.kstart_moist(ref)
    cfg = ora.setup(ke, k1500)
    z1 = lambda: np.zeros(n)  # noqa: E731
    z2 = lambda: np.zeros((n, ke + 1))  # noqa: E731
    st = dict(fx)
    st.update({k: z1() for k in ("tcm", "tch", "tvm", "tvh", "tfm", "tfh", "tfv", "tkr", "t_2m",
                                 "qv_2m", "td_2m", "rh_2m", "u_10m", "v_10m", "shfl_s", "qvfl_s",
                                 "umfl_s", "vmfl_s")})
    st.update({k: z2() for k in ("tke", "tkvm", "tkvh", "tprn", "rcld", "rhon", "tketens",
                                 "tket_hshr", "edr", "len_scale")})
    st["zvari"] = np.zeros((n, ke + 1, ora.ndim + 1))
    for k in ("u_tens", "v_tens", "t_tens", "qv_tens", "qc_tens"):
        st[k] = np.zeros((n, ke))
    outdir.mkdir(parents=True, exist_ok=True)
    calls = []

    def bank(name, inp, out, meta):
        p = outdir / f"{len(calls):02d}_{name}.npz"
        np.savez(p, **{f"in_{k}": v for k, v in inp.items()},
                 **{f"out_{k}": v for k, v in out.items() if isinstance(v, np.ndarray)})
        calls.append({"file": p.name, "routine": name, **meta,
                      **{k: v for k, v in out.items() if not isinstance(v, np.ndarray)}})

    def tran(iini, init):
        """init: tke slice is the prognostic array itself (mo_nwp_phy_init.f90:1663, all three
        levels written back); runtime: z_tvs = sqrt(2 tke) of the slice and only
        tke(ke1) = 0.5 z_tvs(3)^2 comes back (mo_nwp_turbtrans_interface.f90:496,1179)."""
        sl = lowest(st, ke, ("u", "v", "t", "qv", "qc", "epr"), ("hhl", "tke", "tkvm", "tkvh", "rcld"))
        if not init:
            sl["tke"] = np.sqrt(2.0 * sl["tke"])
        inp = {**st, **sl, "tketens": st["tketens"][:, ke:ke + 1]}
        if init:
            inp["z0_waves"] = st["gz0"]  # mo_nwp_phy_init.f90:1681
        meta = {"iini": iini, "ltkeinp": 0, "igz0inp": 0, "dt_tke": F.DT}
        out = ora.turbtran(inp, 1, n, iini, False, 0, F.DT)
        bank("turbtran", {k: inp[k] for k in _TRAN_KEYS}, out, meta)
        for k in ("tkvm", "tkvh", "rcld"):
            st[k][:, ke - 2:ke + 1] = out[k]
        if init:
            st["tke"][:, ke - 2:ke + 1] = out["tke"]
        else:
            st["tke"][:, ke] = 0.5 * out["tke"][:, 2] ** 2
        for k in out:
            if k not in ("tke", "tkvm", "tkvh", "rcld"):
                st[k] = out[k]
        return out

    # ---- init (cold start)
    tran(1, True)
    inp = dict(st)
    meta = {"linit": 1, "ltkeinp": 0, "lrunsso": 1, "lruncnv": 1, "dt": F.DT}
    out = ora.turbdiff(inp, 1, n, 1, False, True, True, F.DT)
    bank("turbdiff", {k: inp[k] for k in _DIFF_KEYS}, out, meta)
    st.update({k: v for k, v in out.items() if isinstance(v, np.ndarray)})
    st["tke"] = 0.5 * st["tke"] ** 2

    for step in range(NSTEPS):
        st["tke"] = np.sqrt(2.0 * st["tke"])
        for k in ("u_tens", "v_tens", "t_tens", "qv_tens", "qc_tens"):
            st[k] = np.zeros((n, ke))
        inp = dict(st)
        out = ora.turbdiff(inp, 1, n, 0, False, True, True, F.DT)
        bank("turbdiff", {k: inp[k] for k in _DIFF_KEYS},
             out, {"linit": 0, "ltkeinp": 0, "lrunsso": 1, "lruncnv": 1, "dt": F.DT, "step": step})
        st.update({k: v for k, v in out.items() if isinstance(v, np.ndarray)})
        inp = dict(st)
        meta = {"kstart_cloud": kmoist, "ldoexpcor": out["ldoexpcor"],
                "ldocirflx": out["ldocirflx"], "dt": F.DT, "step": step}
        out = ora.vertdiff(inp, 1, n, kmoist, out["ldoexpcor"], out["ldocirflx"], F.DT)
        bank("vertdiff", {k: inp[k] for k in _VERT_KEYS}, out, meta)
        st.update(out)
        st["tke"] = 0.5 * st["tke"] ** 2
        tran(-1 if step == 0 else 0, False)
    (outdir / "calls.json").write_text(json.dumps(
        {"k1500m": k1500, "kstart_moist": kmoist, "cfg": cfg, "calls": calls}, indent=1))
    return calls, check_bank(outdir)


from oracle import DIFF, TRAN, VERT  # noqa: E402

_TRAN_KEYS = [k for k, _ in TRAN]
_DIFF_KEYS = [k for k, _ in DIFF]
_VERT_KEYS = [k for k, _ in VERT]
_SPECS = {"turbtran": TRAN, "turbdiff": DIFF, "vertdiff": VERT}


EXIT_MISMATCH, EXIT_NONFINITE = 10, 11
SEQUENCE = ["turbtran", "turbdiff"] + ["turbdiff", "vertdiff", "turbtran"] * NSTEPS


def _undefined_ok(key, x, linit, outs):
    """elements ICON leaves undefined (measured, jobs 11785023/11785082): level 1 (top half
    level) of rhon, component 0 of zvari at level 1, tket_hshr outside levels 2:ke, and all of
    tket_hshr in the
    init call, which does not pass it; banked inputs of the routine's INTENT(OUT) args
    (outs) are overwritten with sentinels before the call and never read"""
    ok = np.zeros(x.shape, bool)
    io, base = key.split("_", 1)
    if io == "in" and base in outs:
        ok[...] = True
    elif base == "rhon":
        ok[:, 0] = True
    elif base == "zvari":
        ok[:, 0, 0] = True
    elif base == "edr":  # written at k_st..k_sf = 2..ke1 (measured, T5b re-bank)
        ok[:, 0] = True
    elif base == "tket_hshr":
        ok[:, 0] = ok[:, -1] = True
        ok[...] |= bool(linit)
    return ok


def _finite(npz, linit, outs):
    """every value finite, except sentinels where _undefined_ok"""
    for k in npz.files:
        x = npz[k]
        if np.issubdtype(x.dtype, np.floating):
            bad = ~np.isfinite(x) & ~((x.view(np.uint64) == SENTINEL_BITS) & _undefined_ok(k, x, linit, outs))
            if bad.any():
                return False
    return True


def check_bank(d):
    """bank complete (the ICON call sequence, each file with its routine's full key set,
    float64/int32 arrays with one leading column axis and in/out shapes equal) and finite;
    any error reading it counts as incomplete"""
    try:
        calls = json.loads((d / "calls.json").read_text())["calls"]
        if [c["routine"] for c in calls] != SEQUENCE:
            return False
        if sorted(c["file"] for c in calls) != sorted(p.name for p in d.glob("*.npz")):
            return False
        for i, c in enumerate(calls):
            npz = np.load(d / c["file"])
            spec = _SPECS[c["routine"]]
            keys = {f"in_{k}" for k, _ in spec} | {f"out_{k}" for k, kind in spec if kind in ("io", "out")}
            if set(npz.files) != keys:
                return False
            for k, kind in spec:
                x = npz[f"in_{k}"]
                if x.dtype != (np.int32 if kind == "ii" else np.float64) or x.shape[0] != F.NCOL:
                    return False
                if f"out_{k}" in keys and npz[f"out_{k}"].shape != x.shape:
                    return False
            if not _finite(npz, int(i == 1), {k for k, kind in spec if kind == "out"}):
                return False
    except Exception:  # noqa: BLE001 - a bank that cannot be read is incomplete
        return False
    return True


def compare(a, b, superset=False):
    """raw-byte comparison of two banks: same files, same keys, same dtype/shape/bytes,
    same calls.json; an empty reference bank is a failure.  ``superset``: b may add keys
    and cfg entries (a re-bank with more outputs, vote T5b); every key and calls.json
    entry of a must still be in b, byte-identical."""
    fa = sorted(p.name for p in a.glob("*.npz"))
    fb = sorted(p.name for p in b.glob("*.npz"))
    if not fa:
        return ["empty reference bank"]
    bad = [f"file set {sorted(set(fa) ^ set(fb))}"] if fa != fb else []
    if superset:
        ja, jb = (json.loads((d / "calls.json").read_text()) for d in (a, b))
        jb["cfg"]["turb"] = {k: v for k, v in jb["cfg"]["turb"].items() if k in ja["cfg"]["turb"]}
        if ja != jb:
            bad.append("calls.json")
    elif (a / "calls.json").read_bytes() != (b / "calls.json").read_bytes():
        bad.append("calls.json")
    for f in sorted(set(fa) & set(fb)):
        x, y = np.load(a / f), np.load(b / f)
        if not (set(x.files) <= set(y.files) if superset else sorted(x.files) == sorted(y.files)):
            bad.append(f"{f}: key set")
        for k in sorted(set(x.files) & set(y.files)):
            u, v = x[k], y[k]
            if u.dtype != v.dtype or u.shape != v.shape or u.tobytes() != v.tobytes():
                bad.append(f"{f}:{k}")
    return bad


def bank_pure(lib, path):
    """inputs from the voted fixtures: every full-level t and pressure, and each level's t
    with the next level's as the zbnd_val pair, weighted by the two layer thicknesses"""
    fx = F.build()
    dz = fx["hhl"][:, :-1] - fx["hhl"][:, 1:]
    up, lo = (lambda x: x[:, :-1].ravel()), (lambda x: x[:, 1:].ravel())  # noqa: E731
    inp = {"val1": up(fx["t"]), "val2": lo(fx["t"]), "dep1": up(dz), "dep2": lo(dz),
           "pres": fx["prs"].ravel(), "temp": fx["t"].ravel()}
    ora = Oracle(lib)
    ora.setup(F.KE, F.k1500m(F.vct_a()))  # init_satpres_coeffs (RULES.md H1)
    out = ora.pure(**inp)
    if not all(np.isfinite(v).all() for v in out.values()) or not (out["zpsat_w"] > 0.0).all():
        raise RuntimeError("non-finite helper output, or zpsat_w <= 0 (saturation coefficients not initialised)")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{f"in_{k}": v for k, v in inp.items()}, **{f"out_{k}": v for k, v in out.items()})


def main():
    """Exit status: 0 ok; EXIT_MISMATCH banks differ; EXIT_NONFINITE a bank is incomplete or
    holds a non-finite value outside UNDEFINED_OK sentinels; anything else is a crash."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", help="omit to only compare an existing --out against --compare")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--compare")
    ap.add_argument("--superset", action="store_true", help="see compare()")
    a = ap.parse_args()
    out = Path(a.out)
    if a.lib:
        bank_pure(a.lib, out / "pure.npz")
        calls, finite = run(a.lib, out / "calls")
        print(f"[{a.tag}] {len(calls)} calls banked, complete and finite: {finite}")
        if not finite:
            sys.exit(EXIT_NONFINITE)
    if a.compare:
        ref, cand = Path(a.compare) / "calls", out / "calls"
        if not ((a.superset or check_bank(ref)) and check_bank(cand)):
            print(f"[{a.tag}] bank incomplete or non-finite")
            sys.exit(EXIT_NONFINITE)
        bad = compare(ref, cand, a.superset)
        rp, cp = Path(a.compare) / "pure.npz", out / "pure.npz"
        want = {f"{io}_{k}" for io, ks in (("in", ("val1", "val2", "dep1", "dep2", "pres", "temp")),
                                            ("out", ("zbnd_val", "zexner", "zpsat_w"))) for k in ks}
        if not rp.exists() or not cp.exists() or set(np.load(rp).files) != want or set(np.load(cp).files) != want or any(
                (np.load(rp)[k].dtype, np.load(rp)[k].shape, np.load(rp)[k].tobytes())
                != (np.load(cp)[k].dtype, np.load(cp)[k].shape, np.load(cp)[k].tobytes()) for k in want):
            bad.append("pure.npz")
        print(f"[{a.tag}] vs {a.compare}: " + ("BITWISE_EQUAL" if not bad else f"DIFFER {bad[:10]}"))
        sys.exit(EXIT_MISMATCH if bad else 0)


if __name__ == "__main__":
    main()
