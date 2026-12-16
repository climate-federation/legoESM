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
density and exner stay fixed (the dynamics' job).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fixtures as F  # noqa: E402
from oracle import Oracle  # noqa: E402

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
                                 "tket_hshr")})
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
    finite = all(np.isfinite(np.load(outdir / c["file"])[k]).all()
                 for c in calls for k in np.load(outdir / c["file"]).files)
    (outdir / "calls.json").write_text(json.dumps(
        {"k1500m": k1500, "kstart_moist": kmoist, "cfg": cfg, "calls": calls}, indent=1))
    return calls, finite


from oracle import DIFF, TRAN, VERT  # noqa: E402

_TRAN_KEYS = [k for k, _ in TRAN]
_DIFF_KEYS = [k for k, _ in DIFF]
_VERT_KEYS = [k for k, _ in VERT]


def compare(a, b):
    bad = []
    for f in sorted(a.glob("*.npz")):
        x, y = np.load(f), np.load(b / f.name)
        for k in x.files:
            if not np.array_equal(x[k], y[k], equal_nan=True):
                bad.append(f"{f.name}:{k}")
    return bad


def main():
    """Exit status: 0 banked (and, with --compare, bitwise equal); 1 mismatch."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", help="omit to only compare an existing --out against --compare")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--compare")
    a = ap.parse_args()
    out = Path(a.out)
    if a.lib:
        calls, finite = run(a.lib, out / "calls")
        print(f"[{a.tag}] {len(calls)} calls banked, all finite: {finite}")
    if a.compare:
        bad = compare(Path(a.compare) / "calls", out / "calls")
        print(f"[{a.tag}] vs {a.compare}: " + ("BITWISE_EQUAL" if not bad else f"DIFFER {bad[:10]}"))
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
