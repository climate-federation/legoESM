"""Compiled ICON 2-moment (Seifert-Beheng) oracle: ctypes binding, fixtures, banking.

    python run_oracle.py fixtures LIB OUTDIR [--iicephase 1|0]
    python run_oracle.py compare DIR_A DIR_B          # bitwise, every OUT array of every npz

Every oracle call works on fresh Fortran-ordered COPIES: INTENT(IN) arrays are banked
before the call, OUT/INOUT after (ForTress protocol, CLAUDE.md RULE 6).  One process =
one two_moment_mcrph_init (module state is initialised once, as in ICON).
Fixtures: synthetic warm (T above freezing everywhere), ice-free columns (stage 1 scope,
votes V4/V6 in port/RULES.md).  Every verdict line starts with RESULT.
"""
import argparse
import ctypes as C
import sys
from pathlib import Path

import numpy as np

from legoesm import constants
from legoesm.thermo import saturation_mixing_ratio

COEF_NAMES = ["rain_alfa", "rain_beta", "rain_gama", "rain_cmu0", "rain_cmu1", "rain_cmu2",
              "rain_cmu3", "rain_cmu4", "rain_cmu5", "rain_gfak", "cloud_k_au", "cloud_k_sc",
              "ccn_ncn0", "ccn_lsigs", "ccn_r2", "ccn_etas", "ccn_wcb_min", "ccn_z0", "ccn_z1e",
              "rain_a_f", "rain_b_f", "rain_nu", "rain_mu", "rain_x_min", "rain_x_max",
              "cloud_x_min"]
INOUT_2D = ["qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
            "ninact", "tk"]
PREC = ["prec_r", "prec_i", "prec_s", "prec_g", "prec_h"]
PROC_NAMES = {1: "autoconversionSB", 2: "accretionSB", 3: "rain_selfcollectionSB",
              4: "rain_evaporation", 5: "ccn_activation_sk_4d", 6: "set_default_n",
              7: "sedi_vel_rain"}
PROC_IN = ["rho", "rhocorr", "rhocld", "pres", "tk", "w", "hhl"]
PROC_INOUT = ["qv", "qc", "qnc", "qr", "qnr", "vn", "vq"]
RHO0, RHO_VEL, RHO_VEL_C = 1.225, 0.4, 0.2     # mo_2mom_mcrph_driver.f90:96-98
R_D_ICON = 287.04                              # ICON rd (fixture density only)
G_FIX = 9.80665                                # fixture hydrostatic profile only  # const-ok: fixture

_D, _I = C.c_double, C.c_int
_P = np.ctypeslib.ndpointer(dtype=np.float64, flags="F_CONTIGUOUS")


class Oracle:
    def __init__(self, lib, iicephase=1):
        self.lib = C.CDLL(str(lib))
        self.lib.oracle_init.restype, self.lib.oracle_init.argtypes = _I, [_I]
        self.lib.oracle_coefficients.argtypes = [_P]
        self.lib.oracle_sk_table.argtypes = [_P] * 6
        self.lib.oracle_mcrph.argtypes = [_I, _I, _D] + [_P] * (5 + 15 + 5 + 1)
        self.lib.oracle_proc.argtypes = [_I, _I, _I, _D] + [_P] * 14
        if self.lib.oracle_init(int(iicephase)) != 0:
            raise RuntimeError("oracle_init failed")

    def coefficients(self):
        c = np.zeros(len(COEF_NAMES), order="F")
        self.lib.oracle_coefficients(c)
        return dict(zip(COEF_NAMES, c))

    def sk_table(self):
        out = dict(ltable=np.zeros((3, 5, 129, 11), order="F"), x1=np.zeros(3), x2=np.zeros(5),
                   x3=np.zeros(129), x4=np.zeros(11), odx=np.zeros(4))
        self.lib.oracle_sk_table(*[out[k] for k in ("ltable", "x1", "x2", "x3", "x4", "odx")])
        return out

    def mcrph(self, a, dt):
        a = {k: np.array(v, dtype=np.float64, order="F", copy=True) for k, v in a.items()}
        ncol, nlev = a["tk"].shape
        for k in PREC:
            a[k] = np.zeros(ncol, order="F")
        a["qrsflux"] = np.zeros((ncol, nlev), order="F")
        self.lib.oracle_mcrph(ncol, nlev, dt, *[a[k] for k in ["dz", "hhl", "rho", "pres", "w"]],
                              *[a[k] for k in INOUT_2D], *[a[k] for k in PREC], a["qrsflux"])
        return a

    def proc(self, pid, a, dt):
        a = {k: np.array(v, dtype=np.float64, order="F", copy=True) for k, v in a.items()}
        ncol, nlev = a["tk"].shape
        self.lib.oracle_proc(pid, ncol, nlev, dt, *[a[k] for k in PROC_IN],
                             *[a[k] for k in PROC_INOUT])
        return a


def _column(nlev, ztop, t_sfc, lapse, p_sfc=100000.0):
    """Half-level heights (top->bottom, ICON order), full-level T, p for a warm column."""
    hhl = np.linspace(ztop, 0.0, nlev + 1)
    zf = 0.5 * (hhl[:-1] + hhl[1:])
    tk = t_sfc - lapse * zf
    pres = p_sfc * np.exp(-G_FIX * zf / (R_D_ICON * 0.5 * (tk + t_sfc)))
    return hhl, tk, pres


def fixture_cases(nlev=30):
    """Synthetic warm ice-free columns (vote V6 + GLM's two extra columns 7, 8; column 10 from
    GLM review round 2: autoconversion tau cap, activation N_c clamp in an inactive cell, ninact;
    column 11 from codex review round 1: activation edge branches; column 12 from codex round 2:
    negative rain clipped at entry)."""
    rng = np.random.default_rng(20261216)
    cols = []
    for c in range(13):
        ztop = 5000.0 if c == 9 else 3500.0
        t_sfc, lapse = (310.0, 0.006) if c == 9 else (300.0, 0.0065)
        hhl, tk, pres = _column(nlev, ztop, t_sfc, lapse)
        qsat = np.asarray(saturation_mixing_ratio(tk, pres))   # fixture humidity only
        d = dict(hhl=hhl, tk=tk, pres=pres, qv=0.7 * qsat, w=np.zeros(nlev + 1))
        for k in ["qc", "qnc", "qr", "qnr"]:
            d[k] = np.zeros(nlev)
        lev = np.arange(nlev)
        if c == 1:   # rain shaft over a subsaturated lower half: evaporation
            d["qr"] = np.where(lev < 12, 5e-4 * (1 + rng.random(nlev)), 0.0)
            d["qnr"] = np.where(lev < 12, 2e3 * (1 + rng.random(nlev)), 0.0)
            d["qv"] = np.where(lev < 12, 1.01 * qsat, 0.55 * qsat)
        elif c == 2:  # cloud, no rain, w>0 in cloud: activation + autoconversion
            cl = (lev > 8) & (lev < 20)
            d["qc"] = np.where(cl, 4e-4 + 6e-4 * rng.random(nlev), 0.0)
            d["qnc"] = np.where(cl, 5e7 * (1 + rng.random(nlev)), 0.0)
            d["qv"] = np.where(cl, qsat, d["qv"])
            d["w"][9:21] = 1.5
        elif c == 3:  # cloud + rain overlap, w <= 0: accretion
            cl = (lev > 5) & (lev < 22)
            d["qc"] = np.where(cl, 3e-4 * (1 + rng.random(nlev)), 0.0)
            d["qnc"] = np.where(cl, 1e8 * (1 + rng.random(nlev)), 0.0)
            d["qr"] = np.where(lev > 3, 2e-4 * (1 + rng.random(nlev)), 0.0)
            d["qnr"] = np.where(lev > 3, 1e3 * (1 + rng.random(nlev)), 0.0)
            d["qv"] = np.where(cl, qsat, d["qv"])
            d["w"][:] = -0.5
        elif c == 4:  # large drops (D > 0.3 mm): breakup
            d["qr"] = np.where(lev > 2, 2e-3 * (1 + rng.random(nlev)), 0.0)
            d["qnr"] = np.where(lev > 2, 30.0 * (1 + rng.random(nlev)), 0.0)
        elif c == 5:  # water in the top level (ICON's implicit loop starts at kts+1)
            d["qc"][:3] = 2e-4
            d["qnc"][:3] = 1e8
            d["qr"][:3] = 3e-4
            d["qnr"][:3] = 2e3
            d["w"][:4] = 1.0
        elif c == 6:  # amounts near the 1e-9 / 1e-12 thresholds
            d["qc"] = np.where(lev % 3 == 0, 1e-9, np.where(lev % 3 == 1, 1.0000001e-9, 9.9e-13))
            d["qnc"] = np.full(nlev, 1e5)
            d["qr"] = np.where(lev % 2 == 0, 1e-12, 1.01e-9)
            d["qnr"] = np.full(nlev, 1.0)
        elif c == 7:  # q > 0 with n = 0: set_default_n branch
            d["qc"] = np.where(lev > 10, 2e-4, 0.0)
            d["qr"] = np.where(lev > 10, 1e-4, 0.0)
            d["qv"] = np.where(lev > 10, qsat, d["qv"])
        elif c == 8:  # tiny cloud with strong updraft: activation-only droplet number
            d["qc"] = np.where((lev > 10) & (lev < 20), 1e-15, 0.0)
            d["qv"] = np.where((lev > 10) & (lev < 20), 1.001 * qsat, d["qv"])
            d["w"][:] = 3.0
        elif c == 9:  # deep cloud, qc increasing with height, w>0 (in-cloud nucleation; z > z0)
            d["qc"] = np.where(lev < 25, 1e-4 + 2e-5 * (25 - lev), 0.0)
            d["qnc"] = np.where(lev < 25, 2e7, 0.0)
            d["qr"] = np.where(lev > 15, 1e-4, 0.0)
            d["qnr"] = np.where(lev > 15, 500.0, 0.0)
            d["qv"] = np.where(lev < 25, qsat, d["qv"])
            d["w"][1:26] = 0.8 + 0.1 * rng.random(25)
        elif c == 10:  # rain-dominated cloud (tau > 0.9), N_c above Ncn0, w < 0 (no activation)
            cl = (lev > 8) & (lev < 24)
            d["qc"] = np.where(cl, 1e-6, 0.0)
            d["qnc"] = np.where(cl, 5e8, 0.0)
            d["qr"] = np.where(cl, 5e-4, 0.0)
            d["qnr"] = np.where(cl, 2e3, 0.0)
            d["qv"] = np.where(cl, qsat, d["qv"])
            d["w"][:] = -0.2
        elif c == 11:  # activation edge branches (codex review): sub-floor updraft, updraft above
            # the table, vapour-limited nucleation, bottom-level exemption (qc grows downward)
            d["qnc"] = np.where(lev > 1, 1e6, 0.0)
            d["qc"] = np.where((lev > 1) & (lev < 25), 2e-4 + 1e-6 * (24 - lev), 0.0)  # qc/rho grows upward
            d["qc"][25:] = 1e-4 * (lev[25:] - 24)
            d["w"][3:10] = 0.05
            d["w"][10:18] = 7.0
            d["w"][18:25] = 1.0
            d["w"][26:] = 1.0
            d["qv"] = np.where((lev >= 17) & (lev < 24), 1e-9, qsat)
        elif c == 12:  # negative rain (entry clip) at the top level and at an active level
            d["qr"] = np.where(lev > 5, 3e-4, 0.0)
            d["qnr"] = np.where(lev > 5, 1e3, 0.0)
            d["qr"][0] = -1e-7
            d["qr"][14] = -2e-7
        cols.append(d)
    # qsat comes back float32 (no x64 here): keep those values, store float64
    a = {k: np.stack([c[k] for c in cols]).astype(np.float64) for k in cols[0]}
    tv = a["tk"] * (1.0 + (constants.R_v / R_D_ICON - 1.0) * a["qv"])
    a["rho"] = a["pres"] / (R_D_ICON * tv)
    a["dz"] = a["hhl"][:, :-1] - a["hhl"][:, 1:]
    for k in ["qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh", "ninact"]:
        a[k] = np.zeros_like(a["tk"])
    a["ninact"][10] = 1e4            # activated-IN number relaxed where qi == 0
    return a


def proc_inputs(a):
    """Density-unit inputs of the process routines (prepare_twomoment conversion)."""
    rho = a["rho"]
    hlp = np.log(np.maximum(rho, 1e-6) / RHO0)
    p = dict(rho=rho, rhocorr=np.exp(-RHO_VEL * hlp), rhocld=np.exp(-RHO_VEL_C * hlp),
             pres=a["pres"], tk=a["tk"], w=a["w"], hhl=a["hhl"])
    for k in ["qv", "qc", "qnc", "qr", "qnr"]:
        p[k] = rho * a[k]
    # set_default_n / meanmass need n > 0 where q > 0 for the other processes
    p["vn"] = np.zeros_like(rho)
    p["vq"] = np.zeros_like(rho)
    return p


def cmd_fixtures(args):
    o = Oracle(args.lib, args.iicephase)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.cold:   # positive control for the iicephase switch: seeded ice below freezing
        base = fixture_cases()
        base["tk"] = base["tk"] - 40.0
        base["qi"][:, 10:20] = 1e-5
        base["qni"][:, 10:20] = 1e5
        res = o.mcrph(base, 30.0)
        np.savez(out / "mcrph_cold.npz", dt=30.0, **{f"in_{k}": v for k, v in base.items()},
                 **{f"out_{k}": res[k] for k in INOUT_2D + PREC + ["qrsflux"]})
        print(f"RESULT cold control banked in {out} (iicephase={args.iicephase})")
        return
    np.savez(out / "coefficients.npz", **{k: np.float64(v) for k, v in o.coefficients().items()})
    np.savez(out / "sk_table.npz", **o.sk_table())
    base = fixture_cases()
    n = 0
    for dt in (30.0, 60.0):
        res = o.mcrph(base, dt)
        np.savez(out / f"mcrph_dt{int(dt)}.npz", dt=dt,
                 **{f"in_{k}": v for k, v in base.items()},
                 **{f"out_{k}": res[k] for k in INOUT_2D + PREC + ["qrsflux"]})
        n += 1
    pin = proc_inputs(base)
    for pid, name in PROC_NAMES.items():
        r = o.proc(pid, pin, 30.0)
        np.savez(out / f"proc_{pid}_{name}.npz", dt=30.0, **{f"in_{k}": v for k, v in pin.items()},
                 **{f"out_{k}": r[k] for k in PROC_INOUT})
        n += 1
    print(f"RESULT fixtures banked: {n} npz in {out} (iicephase={args.iicephase})")


def cmd_compare(args):
    A, B = Path(args.a), Path(args.b)
    tot = bad = 0
    na, nb = sorted(p.name for p in A.glob("*.npz")), sorted(p.name for p in B.glob("*.npz"))
    if not na or na != nb:
        print(f"RESULT compare {A.name} vs {B.name}: FILE SETS DIFFER or empty ({len(na)} vs {len(nb)})")
        return 4
    for name in na:
        fa = A / name
        za, zb = np.load(fa), np.load(B / name)
        if not za.files or sorted(za.files) != sorted(zb.files):
            print(f"  differs: {name} key sets")
            bad += 1
            continue
        for k in za.files:      # inputs and dt too: both sides must have run the same state
            tot += 1
            x, y = np.asarray(za[k]), np.asarray(zb[k])
            if x.dtype != np.float64 or y.dtype != np.float64:
                bad += 1
                print(f"  differs: {name}:{k} dtype {x.dtype}/{y.dtype}")
                continue
            if x.shape != y.shape or not np.array_equal(x.view(np.int64), y.view(np.int64)):
                bad += 1
                msg = (f"max|d|={np.max(np.abs(x - y)):.3e} n={int(np.sum(x != y))}"
                       if x.shape == y.shape else "shape")
                print(f"  differs: {fa.name}:{k} {msg}")
    print(f"RESULT compare {A.name} vs {B.name}: {tot - bad}/{tot} arrays bitwise equal")
    return 0 if bad == 0 else 4


def cmd_switch_live(args):
    """Positive control: same inputs, finite outputs, and the switch moves tk or q_v."""
    za, zb = np.load(Path(args.a) / "mcrph_cold.npz"), np.load(Path(args.b) / "mcrph_cold.npz")
    same_in = sorted(za.files) == sorted(zb.files) and all(
        za[k].dtype == np.float64 and np.array_equal(za[k].view(np.int64), zb[k].view(np.int64))
        for k in za.files if k.startswith("in_") or k == "dt")
    finite = all(np.isfinite(z[k]).all() for z in (za, zb) for k in z.files)
    moved = {k: int((za[k] != zb[k]).sum()) for k in ("out_tk", "out_qv")}
    ok = same_in and finite and sum(moved.values()) > 0
    print(f"RESULT switch live: inputs identical {same_in}, finite {finite}, changed {moved} -> {ok}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fixtures")
    f.add_argument("lib")
    f.add_argument("outdir")
    f.add_argument("--iicephase", type=int, default=1)
    f.add_argument("--cold", action="store_true")
    c = sp.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    v = sp.add_parser("switch_live")
    v.add_argument("a")
    v.add_argument("b")
    args = ap.parse_args()
    if args.cmd == "switch_live":
        return cmd_switch_live(args)
    if args.cmd == "fixtures":
        cmd_fixtures(args)
        return 0
    return cmd_compare(args)


if __name__ == "__main__":
    sys.exit(main())
