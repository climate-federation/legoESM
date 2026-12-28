"""Synthetic inputs of the ICON radar reflectivity oracle (design: RULES.md, votes R4, R5).

SETS lists the coefficient sets.  ICON keeps coefficients in SAVE variables from the first call, so every set runs
in its own process (run_oracle.py).  ``cases(name, info)`` yields ``(case, entry, kwargs, sp)`` in call order:
one compiled call each; ``sp`` names the outputs that pass through one of ICON's unsuffixed single-precision
literals, which are the ones the plain ``-fdefault-real-8`` control must change.
``info`` holds what the compiled library reported: ``c`` = rho_w, rho_ice, K_w, K_ice, T_melt and, for the
two-moment sets, ``part`` = nu, mu, x_min, x_max, moment_gamma(p,2) of the six particle types.
Both routines work cell by cell, so the cells are independent random draws, not columns of an atmosphere.
Arrays are (npr, nlev, nblks) as in ICON; index arguments are 1-based and inclusive."""
import numpy as np

SENT = -999.0        # pre-call content of z_radar: cells outside the loop range must keep it
QCRIT = 1.0e-8       # what compute_field_dbz3d_lin passes (mo_opt_nwp_diagnostics.f90:4181) [kg/m3]
NC_MIN = 1.0e7       # n_cloud_min of the routine (:129), used only to place inputs on it
SHAPE = (16, 12, 2)
ONE = ("qc", "qr", "qi", "qs", "qg")
TWO = ("c", "r", "i", "s", "g", "h")
TUNED = ("&cfg_nml cfg%nu_r=2.0 cfg%rain_cmu0=5.0 cfg%rain_cmu1=20.0 cfg%rain_cmu3=0.9e-3 cfg%rain_cmu4=0.5 "
         "cfg%nu_i=1.0 cfg%mu_i=0.5 cfg%nu_s=1.0 cfg%mu_s=0.6 cfg%nu_g=0.5 cfg%mu_g=0.4 cfg%nu_h=2.0 cfg%mu_h=0.5 "
         "cfg%xmax_h=1.0e-3 /")
SETS = {
    "g1m0": dict(kind=1, igscp=1, mu_rain=0.0), "g2m0": dict(kind=1, igscp=2, mu_rain=0.0),
    "g3m0": dict(kind=1, igscp=3, mu_rain=0.0), "g1m5": dict(kind=1, igscp=1, mu_rain=0.5),
    "g2m5": dict(kind=1, igscp=2, mu_rain=0.5),
    "t4": dict(kind=2, gscp=4, nml="&cfg_nml /"), "t4x": dict(kind=2, gscp=4, nml=TUNED),
    "t7": dict(kind=2, gscp=7, nml="&cfg_nml /"),
}


def near(x):
    return [np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)]


def _logu(rng, lo, hi, shape, p_zero=0.0):
    return np.where(rng.random(shape) < p_zero, 0.0, 10.0 ** rng.uniform(lo, hi, shape))


def _call(info, shape, **over):
    n, k, b = shape
    rho_w, rho_ice, k_w, k_ice, t_melt = info["c"]
    a = dict(npr=n, nlev=k, nblks=b, startblk=1, endblk=b, jk_start=1, startidx1=1, endidx2=n, light=0, full=0,
             rho_w=rho_w, rho_ice=rho_ice, k_w=k_w, k_ice=k_ice, t_melt=t_melt, q_crit=QCRIT,
             z=np.full(shape, SENT))
    return {**a, **over}


SUBRANGE = dict(jk_start=3, startidx1=4, endidx2=9)
OTHER = dict(rho_ice=900.0, k_w=0.92, k_ice=0.208, t_melt=272.0, q_crit=1.0e-6)   # rho_w stays: SAVEd in mom_fac


# ---------------------------------------------------------------------------------------------- one-moment
def one_mix():
    rng = np.random.default_rng(20261224)
    a = dict(t=rng.uniform(195.0, 310.0, SHAPE), rho=rng.uniform(0.05, 1.3, SHAPE))
    a.update({q: _logu(rng, -10.0, -2.0, SHAPE, 0.25) for q in ONE})
    return dict(a, ncs=_logu(rng, 6.0, 9.5, (SHAPE[0], SHAPE[2])), nc3=_logu(rng, 6.0, 9.5, SHAPE))


def one_single():
    """Six levels per species, only that species non-zero: a mismatch names its own term."""
    rng = np.random.default_rng(1)
    shape = (16, 6 * len(ONE), 1)
    a = dict(t=rng.uniform(195.0, 310.0, shape), rho=rng.uniform(0.3, 1.3, shape))
    for j, q in enumerate(ONE):
        a[q] = np.zeros(shape)
        a[q][:, 6 * j:6 * j + 6] = _logu(rng, -7.3, -2.0, (16, 6, 1))
    return dict(a, ncs=_logu(rng, 6.5, 9.5, (16, 1)), nc3=_logu(rng, 6.5, 9.5, shape))


Q_EDGE = [-1.0e-5, 0.0, 1.0e-12, *near(QCRIT), 1.0e-6, 1.0e-3, 1.0e-2, 5.0e-2]


def one_edges(t_melt):
    """rho = 1, so the threshold ties are exact.  Rows: species x mass; columns: temperature and droplet number."""
    t = np.array([*near(t_melt - 40.0), *near(t_melt)])
    num = np.array([0.0, *near(NC_MIN), 2.0e8, 1.0e6])
    nq = len(Q_EDGE)
    shape = (t.size, nq * len(ONE), 1)
    a = dict(t=np.broadcast_to(t[:, None, None], shape), rho=np.ones(shape))
    for j, q in enumerate(ONE):
        a[q] = np.zeros(shape)
        a[q][:, nq * j:nq * j + nq, 0] = Q_EDGE
    return dict(a, ncs=num[:, None], nc3=np.broadcast_to(num[:, None, None], shape))


def one_cases(name, info):
    igscp = SETS[name]["igscp"]

    def case(cname, arr, aer=0, has_aer=1, ncs=1, nc3=1, **over):
        kw = _call(info, arr["t"].shape, igscp=igscp, igscpaer=aer, has_aer=has_aer, has_qg=int(igscp == 2),
                   has_ncs=ncs, has_nc3=nc3, **arr)
        return cname, "dbz_1mom", {**kw, **over}, ()
    mix, edges = one_mix(), one_edges(info["c"][4])
    if name in ("g1m0", "g2m0"):          # first, because ICON prints the coefficients only at the first call
        yield case("verbose", mix, light=1, full=1)
    yield case("mix", mix)
    yield case("single", one_single())
    yield case("edges", edges)
    if name in ("g1m0", "g2m0"):
        yield case("subrange", mix, **SUBRANGE)
    if name == "g1m0":
        yield case("other_constants", mix, **OTHER)
        # snow N0 above 100 hlp and below 1e9 needs snow far below ICON's threshold (1e-12 kg/m3 near T_melt)
        yield case("edges_low_threshold", edges, q_crit=1.0e-13)
        yield case("aer2_3d", mix, aer=2)                        # 3-D droplet number
        yield case("aer2_3d_edges", edges, aer=2)
        yield case("aer2_no3d", mix, aer=2, nc3=0)               # constant droplet mass
        yield case("aer1_no2d", mix, aer=1, ncs=0)               # constant droplet mass
        yield case("noaer_2d", mix, has_aer=0)                   # surface droplet number
        yield case("noaer_only3d", mix, has_aer=0, ncs=0)        # constant droplet mass
        yield case("noaer_none", mix, has_aer=0, ncs=0, nc3=0)   # constant droplet mass


def abort_calls(info):
    """The two CALL finish arms: (label, set, kwargs, text ICON must print)."""
    kw = next(one_cases("g1m0", info))[2]
    return [("no_graupel", "g2m0", {**kw, "igscp": 2, "has_qg": 0}, "optional argument q_graupel needed for inwp_gscp = 2"),
            ("igscp_4", "g1m0", {**kw, "igscp": 4}, "inwp_gscp = 4 not implemented for DBZ calculation!")]


# ---------------------------------------------------------------------------------------------- two-moment
def _number(rng, q, x_min, x_max):
    """Number giving mean masses from x_min / 30 to 30 x_max, with a few zero and negative values."""
    x = 10.0 ** rng.uniform(np.log10(x_min) - 1.5, np.log10(x_max) + 1.5, q.shape)
    n = np.abs(q) / x
    u = rng.random(q.shape)
    return np.where(u < 0.05, 0.0, np.where(u < 0.08, -n, n))


def two_mix(part):
    rng = np.random.default_rng(20261225)
    a = dict(t=rng.uniform(195.0, 310.0, SHAPE), rho=rng.uniform(0.05, 1.3, SHAPE))
    for k, s in enumerate(TWO):
        q = _logu(rng, -9.0, -2.0, SHAPE, 0.5 if s == "c" else 0.2)
        a["q" + s] = np.where(rng.random(SHAPE) < 0.05, -q, q)
        a["n" + s] = _number(rng, q, part[2, k], part[3, k])
    a.update(qlg=np.abs(a["qg"]) * rng.uniform(0.0, 2.0, SHAPE), qlh=np.abs(a["qh"]) * rng.uniform(0.0, 2.0, SHAPE))
    return a


def two_single(part):
    rng = np.random.default_rng(2)
    shape = (16, 6 * len(TWO), 1)
    a = dict(t=rng.uniform(195.0, 310.0, shape), rho=rng.uniform(0.3, 1.3, shape))
    a.update({v + s: np.zeros(shape) for s in TWO for v in "qn"}, qlg=np.zeros(shape), qlh=np.zeros(shape))
    for k, s in enumerate(TWO):
        q = _logu(rng, -7.3, -2.0, (16, 6, 1))
        a["q" + s][:, 6 * k:6 * k + 6] = q
        a["n" + s][:, 6 * k:6 * k + 6] = _number(rng, q, part[2, k], part[3, k])
    return a


def two_edges(part, t_melt):
    """rho = 1.  Rows: species x mass, then rain with cloud water around the threshold (ICON tests q_c > q_crit
    there but q >= q_crit elsewhere).  Columns: T around T_melt x number (negative, zero, and mean mass at both
    clamps, between them and outside them)."""
    nq, qc_row = len(Q_EDGE), [0.0, *near(QCRIT), 5.0e-9, 1.0e-3]
    nn = 7
    shape = (3 * nn, nq * len(TWO) + len(qc_row), 1)
    a = dict(t=np.broadcast_to(np.repeat(near(t_melt), nn)[:, None, None], shape), rho=np.ones(shape))
    a.update({v + s: np.zeros(shape) for s in TWO for v in "qn"}, qlg=np.zeros(shape), qlh=np.zeros(shape))

    def numbers(q, k):
        lo, hi = part[2, k], part[3, k]
        ref = q if q > 0.0 else 1.0e-3
        return np.tile([-1.0, 0.0, ref / hi, ref / lo, ref / np.sqrt(lo * hi), ref / (10.0 * hi), 10.0 * ref / lo], 3)
    for k, s in enumerate(TWO):
        for j, q in enumerate(Q_EDGE):
            a["q" + s][:, nq * k + j, 0] = q
            a["n" + s][:, nq * k + j, 0] = numbers(q, k)
    for j, q in enumerate(qc_row):
        row = nq * len(TWO) + j
        a["qc"][:, row, 0], a["nc"][:, row, 0] = q, 1.0e8
        a["qr"][:, row, 0], a["nr"][:, row, 0] = 1.0e-4, numbers(1.0e-4, 1)
    return a


def mue_diameters(cmu3):
    return np.array([*near(cmu3), 0.0, 1.0e-5, *np.linspace(1.0e-4, 6.0e-3, 60)])


def two_cases(name, info):
    part = info["part"]

    def case(cname, arr, mu_dm=0, lg=0, lh=0, **over):
        kw = _call(info, arr["t"].shape, mu_dm=mu_dm, has_lg=lg, has_lh=lh, **arr)
        return cname, "dbz_2mom", {**kw, **over}, ("z",)
    mix = two_mix(part)
    if name == "t4":
        yield case("verbose", mix, light=1, full=1)
    yield case("mix", mix)
    yield case("mix_mudm", mix, mu_dm=1)
    yield case("single", two_single(part), mu_dm=1)
    yield case("edges", two_edges(part, info["c"][4]), mu_dm=1)
    if name == "t4":
        yield case("subrange", mix, **SUBRANGE)
        yield case("other_constants", mix, mu_dm=1, **OTHER)
    if name == "t7":
        yield case("lwf", mix, mu_dm=1, lg=1, lh=1)
        yield case("lwf_only_graupel", mix, lg=1)                # ICON then ignores the liquid of both
        yield case("lwf_only_hail", mix, lh=1)


def cases(name, info):
    return (one_cases if SETS[name]["kind"] == 1 else two_cases)(name, info)


# ------------------------------------------------- reach report of the MIN / MAX clamps (vote R10), not a reference
def _sides(x, lim):
    return f"{int((x < lim).sum())}/{int((x == lim).sum())}/{int((x > lim).sum())}"


def reach(case, entry, kw, info):
    """Cells below / at / above every clamp, among the cells ICON computes there.  Plain numpy, printed only."""
    n = kw["npr"]
    if (kw["startidx1"], kw["endidx2"], kw["jk_start"]) != (1, n, 1):
        return []
    rho, t, qx = kw["rho"], np.asarray(kw["t"]), kw["q_crit"]
    out = [f"T vs T_melt {_sides(t, kw['t_melt'])}"]
    if entry == "dbz_1mom":
        on = kw["qc"] * rho >= qx
        aer2 = kw["has_aer"] and kw["igscpaer"] == 2
        if (kw["has_nc3"] if aer2 else kw["has_ncs"]):         # otherwise ICON uses a constant droplet mass
            num = kw["nc3"] if aer2 else np.broadcast_to(kw["ncs"][:, None, :], t.shape)
            out.append(f"droplet number vs 1e7 {_sides(num[on], NC_MIN)}")
        on = kw["qi"] * rho >= qx
        out.append(f"Cooper number vs 250e3 {_sides(5.0 * np.exp(0.304 * (kw['t_melt'] - t[on])), 250.0e3)}")
        r = kw["qs"] * rho
        on = r >= qx
        r, tc = r[on], t[on] - kw["t_melt"]
        out += [f"snow T-T_melt vs 0 {_sides(tc, 0.0)}", f"vs -40 {_sides(tc, -40.0)}"]
        tc, nn, a, b = np.clip(tc, -40.0, 0.0), 3.0, info["mma"], info["mmb"]
        pol = [c[0] + c[1] * tc + c[2] * nn + c[3] * tc * nn + c[4] * tc**2 + c[5] * nn**2 + c[6] * tc**2 * nn
               + c[7] * tc * nn**2 + c[8] * tc**3 + c[9] * nn**3 for c in (a, b)]
        m2 = r / info["p"][2]
        h = 13.5 * 5.65e5 * np.exp(-0.107 * tc)
        n0 = 13.5 * m2 * (m2 / (10.0 ** pol[0] * m2 ** pol[1])) ** 3
        for lab, lim, f in (("0.5 hlp", 0.5 * h, np.maximum), ("100 hlp", 100.0 * h, np.minimum),
                            ("1e9", 1.0e9, np.minimum), ("8e5", 8.0e5, np.maximum)):
            out.append(f"snow N0 vs {lab} {_sides(n0, lim)}")
            n0 = f(n0, lim)
        return out
    part = info["part"]
    for k, s in enumerate(TWO):
        extra = kw["ql" + s] if kw["has_lg"] and kw["has_lh"] and s in "gh" else 0.0
        out.append(f"{s}: MAX(.,0) mass {_sides(kw['q' + s] + extra, 0.0)} number {_sides(kw['n' + s], 0.0)}")
        q = np.maximum(kw["q" + s] + extra, 0.0) * rho
        x = q / (np.maximum(kw["n" + s], 0.0) * rho + 1.0e-20)
        on = q >= qx
        out.append(f"{s}: mean mass vs x_min {_sides(x[on], part[2, k])} vs x_max {_sides(x[on], part[3, k])}")
        if s == "c":
            qc = q
        if s == "r" and kw["mu_dm"]:
            out_c = on & (qc <= qx)
            d = info["geo"][0] * np.clip(x[out_c], part[2, 1], part[3, 1]) ** info["geo"][1]
            out.append(f"rain outside cloud, D vs cmu3 {_sides(d, info['cmu'][3])}")
    return out
