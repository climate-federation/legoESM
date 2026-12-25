"""Fixture inputs for the compiled ICON mean-sea-level-pressure oracle (numpy only).

Six cases (RULES.md "Fixture design", votes Q3, Q4, Q17, Q18, Q19, C7).  Every case is a dict of
per-column arrays, level index 0 = model top:

    z_ifc (ncol, nlev+1)  half-level heights [m], last = surface
    z_mc  (ncol, nlev)    full-level heights [m]
    temp, tempv, pres (ncol, nlev); pres_sfc (ncol); label (ncol) text

plus the settings zpbl1, zpbl2, z_target, extrapol_dist.  The two ``icon_*`` cases leave the
index/weight coefficients to ICON's own prepare_extrap / prepare_extrap_ifspp; the other four
carry hand-set coefficients (kextrap, wfac_extrap, zextrap, kpbl1, wfacpbl1, kpbl2, wfacpbl2;
level indices 1-based as in ICON).

``make(name, grav, dtdz)`` takes ICON's own grav and dtdz_standardatm from the compiled
library (oracle_constants).  The only arithmetic of the routines repeated here is the operand
of a comparison whose exact tie a column is built to hit (+ - * / in ICON's order, never
exp/log); each such replica is asserted, and says nothing about which arm ICON took.

Three further cases (LEVEL_CASES, vote L6) hold heights only: ``levels_columns`` and ``levels_two`` for
prepare_extrap / prepare_extrap_ifspp (z_ifc is NaN except the surface, the only entry they read), and
``scan_start`` with one direct call of start_idx_diff_threshold per row.
"""
import numpy as np

T_LOW, T_HIGH = 255.0, 290.5          # mo_nh_diagnose_pmsl.f90:29-30
ZLAPSE = 6.5e-3                       # :90
THRESH = 1.0e-4                       # :242, :375
SAI_LOW, SAI_HIGH, SAI_CAP = 255.65, 290.65, 298.15     # :442-446
VG_MIN, VG_MAX = -8.0e-3, -5.0e-3     # :410-411
NPROMA = 16                           # block length of the oracle runs (vote Q3)
ICON_SETTINGS = dict(zpbl1=500.0, zpbl2=1000.0, z_target=0.0, extrapol_dist=-500.0)
ALT_SETTINGS = dict(zpbl1=300.0, zpbl2=800.0, z_target=100.0, extrapol_dist=-300.0)
CASES = ("icon_default", "icon_alt", "thresholds", "free_random", "nan_probe", "smooth_bands")
LEVEL_CASES = ("levels_columns", "levels_two", "scan_start")
# default RULE 5 widths of the JAX port (vote C1), used only to place the smooth_bands columns
BAND_K, BAND_REL = 0.1, 0.01


def up(x):
    return float(np.nextafter(x, np.inf))


def dn(x):
    return float(np.nextafter(x, -np.inf))


# ---------------------------------------------------------------- ICON-coefficient cases
def _profiles(seed, nlev, terrain, t0, d1, labels, tie_column=None):
    """Vote Q17 recipe; terrain, t0 (surface air temperature), d1 (lowest layer depth) per column."""
    rng = np.random.default_rng(seed)
    terrain, t0, d1 = (np.asarray(x, dtype=np.float64) for x in (terrain, t0, d1))
    ncol, top = terrain.size, 23000.0
    s = np.arange(nlev, -1, -1.0) / nlev                               # 1 at the top, 0 at the surface
    h_half = d1[:, None] * (s * nlev) + (top - d1[:, None] * nlev) * (s * s * s)
    if tie_column is not None:   # vote Q20: full levels EXACTLY 10, 150, 510 and 1010 m above ground
        u = np.arange(nlev - 4, -1, -1.0) / (nlev - 4)
        h_half[tie_column] = np.concatenate([1280.0 + (top - 1280.0) * (u * u), [740.0, 280.0, 20.0, 0.0]])
        assert terrain[tie_column] == 0.0
    assert np.all(np.diff(h_half, axis=1) < 0.0), "half levels must decrease from top to surface"
    z_ifc = terrain[:, None] + h_half
    z_ifc[:, -1] = terrain                                             # surface height exactly (keeps -0.0)
    z_mc = 0.5 * (z_ifc[:, :-1] + z_ifc[:, 1:])
    h = 0.5 * (h_half[:, :-1] + h_half[:, 1:])
    lapse = rng.uniform(-9.5e-3, -3.0e-3, ncol)[:, None]
    amp = np.where(rng.uniform(size=ncol) < 1.0 / 3.0, 0.0, rng.uniform(-12.0, 4.0, ncol))[:, None]
    depth = rng.uniform(80.0, 400.0, ncol)[:, None]
    t_strat = rng.uniform(205.0, 220.0, ncol)[:, None]
    temp = np.maximum(t_strat, t0[:, None] + lapse * h) + amp * np.exp(-h / depth)
    tempv = temp + rng.uniform(0.0, 3.0, ncol)[:, None] * np.exp(-h / 2500.0)
    pres_sfc = 101325.0 * np.exp(-terrain / 8000.0) * (1.0 + rng.uniform(-0.03, 0.03, ncol))
    pres = pres_sfc[:, None] * np.exp(-h / 8000.0)
    return dict(z_ifc=z_ifc, z_mc=z_mc, temp=temp, tempv=tempv, pres=pres, pres_sfc=pres_sfc,
                label=np.array(labels))


# (terrain [m], surface air temperature [K], lowest layer depth [m]); the lowest full level is
# at about half the depth: 3 m .. 190 m.  Column _TIE gets hand-set lowest levels (vote Q20).
_SPECIALS = [
    (-420.0, 300.0, 20.0), (-50.0, 285.0, 6.0), (0.0, 290.4, 40.0), (1.0e-5, 254.9, 20.0),
    (0.5, 318.0, 380.0), (30.0, 215.0, 20.0), (400.0, 270.0, 300.0), (800.0, 256.0, 60.0),
    (1499.999, 291.0, 20.0), (1500.0, 240.0, 16.0), (1500.001, 285.0, 120.0), (1750.0, 270.0, 20.0),
    (1999.999, 300.0, 8.0), (2000.0, 215.0, 380.0), (2000.001, 291.0, 20.0), (3000.0, 296.0, 20.0),
    (4500.0, 292.0, 100.0), (6000.0, 250.0, 20.0), (250.0, 290.4, 330.0),
]


_TIE = 2


def _icon_case(seed, nlev, ncol, settings, ties=False):
    rng = np.random.default_rng(1000 + seed)
    n = ncol - len(_SPECIALS)
    terrain = [c[0] for c in _SPECIALS] + list(rng.uniform(-420.0, 6000.0, n))
    t0 = [c[1] for c in _SPECIALS] + list(rng.uniform(215.0, 318.0, n))
    d1 = [c[2] for c in _SPECIALS] + list(10.0 ** rng.uniform(np.log10(6.0), np.log10(380.0), n))
    labels = [f"special_{i:02d}" for i in range(len(_SPECIALS))] + [f"random_{i:02d}" for i in range(n)]
    if ties:
        labels[_TIE] += ":height ties"
    return dict(_profiles(seed, nlev, terrain, t0, d1, labels, _TIE if ties else None), **settings)


# ---------------------------------------------------------------- hand-set coefficient cases
_NLEV = 6
_K = dict(kextrap=3, kpbl1=3, kpbl2=1)            # 1-based ICON level indices of the hand-set cases


def _base():
    """One benign column; a designed column overrides the inputs of the routine it targets."""
    return dict(
        z_sfc=300.0, z_n=320.0, p_n=95000.0, p_sfc=95000.0,
        temp=[230.0, 245.0, 262.0, 266.0, 270.0, 272.0],
        tempv=[231.0, 246.0, 263.0, 267.0, 271.0, 273.0],
        kextrap=_K["kextrap"], wfac_extrap=1.0, zextrap=0.0,
        kpbl1=_K["kpbl1"], wfacpbl1=1.0, kpbl2=_K["kpbl2"], wfacpbl2=1.0)


def _assemble(cols, settings):
    ncol = len(cols)
    agl = np.array([9000.0, 5000.0, 2500.0, 1100.0, 400.0])            # unread by the kernels
    out = {k: np.array([c[k] for c in cols], dtype=np.float64)
           for k in ("p_sfc", "wfac_extrap", "zextrap", "wfacpbl1", "wfacpbl2")}
    out["pres_sfc"] = out.pop("p_sfc")
    for k in ("kextrap", "kpbl1", "kpbl2"):
        out[k] = np.array([c[k] for c in cols], dtype=np.int32)
    z_sfc = np.array([c["z_sfc"] for c in cols])
    z_n = np.array([c["z_n"] for c in cols])
    z_fin = np.where(np.isfinite(z_n), z_n, 0.0)[:, None]
    z_mc = np.concatenate([z_fin + agl[None, :], z_n[:, None]], axis=1)
    z_ifc = np.concatenate([z_fin + agl[None, :] + 50.0, z_fin + 50.0, z_sfc[:, None]], axis=1)
    temp = np.array([c["temp"] for c in cols], dtype=np.float64)
    tempv = np.array([c["tempv"] for c in cols], dtype=np.float64)
    pres = np.tile(np.array([30000.0, 50000.0, 70000.0, 85000.0, 92000.0, 0.0]), (ncol, 1))
    pres[:, -1] = [c["p_n"] for c in cols]
    assert temp.shape == tempv.shape == (ncol, _NLEV)
    return dict(out, z_ifc=z_ifc, z_mc=z_mc, temp=temp, tempv=tempv, pres=pres,
                label=np.array([c["label"] for c in cols]), **settings)


def _gme(label, t_n, z_sfc, p_ratio=1.0):
    """GME column: with p_sfc == p(nlev) the routine's ztstar is temp(nlev) exactly (:138)."""
    c = _base()
    c["temp"] = c["temp"][:-1] + [t_n]
    c.update(label=f"gme:{label}", z_sfc=z_sfc, z_n=z_sfc + 20.0, p_sfc=c["p_n"] * p_ratio)
    return c


def _ifs(label, t_k, z_sfc, wfac=1.0, zextrap=0.0, t_k1=None):
    """IFS column: weight 1 and zextrap 0 make the routine's tsfc equal temp(kextrap) exactly (:269-273)."""
    c = _base()
    t = list(c["temp"])
    t[_K["kextrap"] - 1] = t_k
    if t_k1 is not None:
        t[_K["kextrap"]] = t_k1
    c.update(label=f"ifs:{label}", temp=t, z_sfc=z_sfc, z_n=z_sfc + 20.0, wfac_extrap=wfac, zextrap=zextrap)
    return c


def _sai(label, tv1, tv2, tv_n, z_n, w1=1.0, w2=1.0):
    """SAI column: weights 1 make tempv1 = tempv(kpbl1) and tempv2 = tempv(kpbl2) exactly (:396-401)."""
    c = _base()
    tv = list(c["tempv"])
    tv[_K["kpbl1"] - 1], tv[_K["kpbl2"] - 1], tv[-1] = tv1, tv2, tv_n
    c.update(label=f"sai:{label}", tempv=tv, z_n=z_n, z_sfc=z_n - 20.0, wfacpbl1=w1, wfacpbl2=w2)
    return c


def _three(make, label, x, *rest):
    """A tie and its two one-ulp neighbours in the first argument."""
    return [make(f"{label}:below", dn(x), *rest), make(f"{label}:tie", x, *rest),
            make(f"{label}:above", up(x), *rest)]


_ULP = 2.0 ** -44                      # spacing of float64 in [256, 512): temperatures near 290 K


def _grid(x):
    return float(np.ceil(x / _ULP) * _ULP)


def _next(x):
    return x + _ULP


def _search(start, ok, step=up, tries=4096):
    x = start
    for _ in range(tries):
        if ok(x):
            return x
        x = step(x)
    raise SystemExit("fixture tie search failed")


def _tie_z(a):
    """z with a/z == THRESH exactly, and the nearest z on either side where the quotient leaves the tie."""
    z = a / THRESH
    assert a / z == THRESH
    return (_search(dn(z), lambda x: a / x > THRESH, step=dn), z,
            _search(up(z), lambda x: a / x < THRESH, step=up))


def _thresholds(grav, dtdz):
    s = ICON_SETTINGS
    zpbl1, zpbl2, ed = s["zpbl1"], s["zpbl2"], s["extrapol_dist"]
    cols = []

    # ---- GME (:138-163).  Replica of the compared operand ztmsl = ztstar + zlapse*zrg*geop_sfc.
    def tmsl(t, z):
        return t + ZLAPSE * (1.0 / grav) * (z * grav)

    for z in (800.0, -300.0):
        cols += _three(_gme, f"t_low,z={z}", T_LOW, z) + _three(_gme, f"t_high,z={z}", T_HIGH, z)
    for t in (230.0, 270.0, 288.0, 300.0, 305.0):
        cols += [_gme(f"t={t},z={z}", t, z) for z in (800.0, -300.0, 4000.0)]
    for z in (800.0, -300.0):                       # ztmsl == t_high exactly; ztstar below / above t_high
        t = _search(T_HIGH - ZLAPSE * z - 64 * 2.0 ** -44, lambda t: tmsl(t, z) == T_HIGH)
        assert tmsl(dn(t), z) < T_HIGH < tmsl(up(t), z) and (t < T_HIGH) == (z > 0.0)
        cols += _three(_gme, f"tmsl=t_high,z={z}", t, z)
    zs = (0.0, 1.0e-5, 1.0e-4, up(1.0e-4), 1.5e-4, 1.6e-4, 2.0e-4, 1.0)   # |ztmsl-ztstar| = 1e-6 near 1.54e-4 m
    for t in (250.0, 280.0, 300.0):
        cols += [_gme(f"t={t},z={sign * z!r}", t, sign * z) for z in zs for sign in (1.0, -1.0)]
    assert abs(tmsl(280.0, 1.5e-4) - 280.0) < 1.0e-6 < abs(tmsl(280.0, 1.6e-4) - 280.0)
    for ratio in (1.002, 1.02):                     # p_sfc above p(nlev): the usual, inexact ztstar
        cols += [_gme(f"t={t},p_ratio={ratio}", t, 800.0, ratio) for t in (254.9, 255.2, 290.0, 290.6)]

    # ---- IFS (:269-308)
    for z in (800.0, -300.0, 0.0, -0.0, 4000.0):
        cols += _three(_ifs, f"t_low,z={z!r}", T_LOW, z) + _three(_ifs, f"t_high,z={z!r}", T_HIGH, z)
        cols += [_ifs(f"t={t},z={z!r}", t, z) for t in (240.0, 270.0, 289.9, 300.0)]
    zs = (5.0e-5, dn(1.0e-4), 1.0e-4, up(1.0e-4), 2.0e-4, 1.0e-3)        # MAX(1e-4, |z|) and SIGN (:300)
    for t in (250.0, 270.0, 300.0):
        cols += [_ifs(f"t={t},z={sign * z!r}", t, sign * z) for z in zs for sign in (1.0, -1.0)]
    # |vtgrad| == 1e-4 exactly: tsfc = t_high - a, tmsl capped at t_high, vtgrad = (tsfc - t_high)/z
    a = _grid(0.05)
    z_lo, z, z_hi = _tie_z(a)
    assert (T_HIGH - a) - T_HIGH == -a and (T_HIGH - a) - dtdz * z_lo > T_HIGH and T_LOW <= T_HIGH - a
    cols += [_ifs(f"vtgrad=thresh:{nm}", T_HIGH - a, zz) for nm, zz in (("above", z_lo), ("tie", z), ("below", z_hi))]
    for w, zx in ((0.3, 150.0), (-0.4, 10.0), (0.0, 80.0), (1.0, 150.0)):  # general weights, extrapolation
        cols += [_ifs(f"t={t},w={w},zextrap={zx}", t, 800.0, w, zx, t + 3.0) for t in (252.0, 270.0, 289.0)]

    # ---- SAI (:396-489)
    def vg(tv2, tv1=280.0):                            # vtgrad_up before the clamps (:407)
        return (tv2 - tv1) / (zpbl2 - zpbl1)

    assert vg(dn(276.0)) < vg(276.0) == VG_MIN < vg(up(276.0)) and vg(dn(277.5)) < vg(277.5) == VG_MAX < vg(up(277.5))
    for tv2, nm in ((274.0, "-12e-3"), (dn(276.0), "below-8e-3"), (276.0, "tie-8e-3"), (up(276.0), "above-8e-3"),
                    (276.75, "-6.5e-3"), (dn(277.5), "below-5e-3"), (277.5, "tie-5e-3"), (up(277.5), "above-5e-3"),
                    (279.0, "-2e-3"), (280.0, "0"), (283.0, "+6e-3")):
        cols.append(_sai(f"vtgrad_up:{nm}", 280.0, tv2, 281.0, 100.0))
    for z in (-1600.0, dn(-3.0 * zpbl1), -3.0 * zpbl1, up(-3.0 * zpbl1), -1000.0, dn(-zpbl1), -zpbl1, up(-zpbl1),
              -200.0, -0.0, 0.0, 100.0, dn(zpbl1), zpbl1, up(zpbl1), 1000.0, dn(3.0 * zpbl1), 3.0 * zpbl1,
              up(3.0 * zpbl1), 2500.0, 5000.0):        # |zdiff| vs zpbl1, 3 zpbl1; zdiff vs extrapol_dist
        cols.append(_sai(f"z_n={z!r}", 280.0, 276.75, 277.0, z))

    # standard-atmosphere arm at z_n = -extrapol_dist: x = tempv1 + extrapol_dist*vtgrad_up + 0*dtdz
    def x_std(tv1):
        return tv1 + ed * VG_MAX + ((0.0 - (-ed)) - ed) * dtdz

    def capped(tv1):                                   # operand of MIN(298.15, .) (:445-446)
        return 0.5 * (x_std(tv1) + SAI_HIGH)

    # the cap neighbours are two ulp away: one ulp is lost in the averaging before the MIN
    for lim, nm, n in ((SAI_LOW, "255.65", 1), (SAI_HIGH, "290.65", 1), (2.0 * SAI_CAP - SAI_HIGH, "cap298.15", 2)):
        tv1 = _search(lim - ed * VG_MAX - 64 * 2.0 ** -44, lambda t: x_std(t) == lim)
        lo, hi = (dn(tv1), up(tv1)) if n == 1 else (dn(dn(tv1)), up(up(tv1)))
        assert x_std(lo) < lim < x_std(hi)
        if n == 2:
            assert capped(lo) < capped(tv1) == SAI_CAP < capped(hi)
        cols += [_sai(f"limit {nm}:{w}", t, t, t - 2.0, -ed) for w, t in (("below", lo), ("tie", tv1), ("above", hi))]
    cols += [_sai(f"limit tv1={t}", t, t, t - 2.0, -ed) for t in (240.0, 275.0, 296.0, 320.0)]
    # step 1: vtgrad_pbl_in = (tempv1 - tempv(nlev))/zpbl1 around the threshold (tie not representable)
    a_hi = _search(_grid(0.05) - 64 * _ULP, lambda a: a / zpbl1 > THRESH, step=_next)
    a_lo = a_hi - _ULP
    assert a_lo / zpbl1 <= THRESH < a_hi / zpbl1
    for a in (0.0, 0.04, 0.06, a_lo, a_hi):
        for sign in (1.0, -1.0):
            assert a in (0.04, 0.06) or 280.0 - (280.0 - sign * a) == sign * a
            cols.append(_sai(f"vtgrad_pbl_in={sign * a!r}/zpbl1", 280.0, 276.75, 280.0 - sign * a, 100.0))
    # step 2: capped tempv_out_pbl1 = 298.15; vtgrad_up_out = (298.15 - tempv1)/zdiff, |zdiff| > 3 zpbl1
    for d in (0.0, 0.1, -0.1, 0.3, -0.3):
        cols.append(_sai(f"vtgrad_up_out={d!r}/-2000", SAI_CAP - d, SAI_CAP - d, SAI_CAP - d - 2.0, 2000.0))
    d = _grid(0.2)
    z_lo, z, z_hi = _tie_z(d)
    assert z_lo > 3.0 * zpbl1
    for nm, zz in (("above", z_lo), ("tie", z), ("below", z_hi)):
        for sign in (1.0, -1.0):
            tv1 = SAI_CAP - sign * d
            assert SAI_CAP - tv1 == sign * d
            cols.append(_sai(f"vtgrad_up_out=thresh:{nm}:{sign:+.0f}", tv1, tv1, tv1 - 2.0, zz))
    for w1, w2 in ((0.37, 0.81), (0.0, 1.0), (1.0, 0.0), (0.5, 0.5)):   # general weights
        cols += [_sai(f"w1={w1},w2={w2},z_n={z}", 280.0, 276.0, 279.0, z, w1, w2) for z in (100.0, 900.0, 2500.0)]
    return _assemble(cols, s)


def _free_random(seed=7, ncol=200, nlev=12):
    rng = np.random.default_rng(seed)
    z_sfc = rng.uniform(-500.0, 8500.0, ncol)
    tiny = rng.uniform(size=ncol) < 0.1
    z_sfc[tiny] = rng.uniform(-3.0e-4, 3.0e-4, int(tiny.sum()))
    z_n = z_sfc + rng.uniform(1.0, 300.0, ncol)
    z_mc = np.concatenate([z_n[:, None] + np.cumsum(rng.uniform(50.0, 2500.0, (ncol, nlev - 1)), axis=1)[:, ::-1],
                           z_n[:, None]], axis=1)
    z_ifc = np.concatenate([z_mc + 25.0, z_sfc[:, None]], axis=1)
    temp = rng.uniform(190.0, 330.0, (ncol, nlev))
    pres = np.sort(rng.uniform(3.0e4, 1.08e5, (ncol, nlev)), axis=1)
    kidx = lambda: rng.integers(1, nlev, ncol).astype(np.int32)        # noqa: E731  1 .. nlev-1
    return dict(
        z_ifc=z_ifc, z_mc=z_mc, temp=temp, tempv=temp + rng.uniform(0.0, 4.0, (ncol, nlev)), pres=pres,
        pres_sfc=pres[:, -1] * (1.0 + rng.uniform(-0.005, 0.03, ncol)),
        kextrap=kidx(), wfac_extrap=rng.uniform(-0.5, 1.0, ncol), zextrap=rng.uniform(10.0, 150.0, ncol),
        kpbl1=kidx(), wfacpbl1=rng.uniform(0.0, 1.0, ncol), kpbl2=kidx(), wfacpbl2=rng.uniform(0.0, 1.0, ncol),
        label=np.array([f"random_{i:03d}" for i in range(ncol)]), **ICON_SETTINGS)


def _nan_probe():
    """Vote Q18: one NaN input per column, plus two finite twins of the SAI clamp site (:410-411)."""
    nan, cols = float("nan"), []

    def put(label, **over):
        c = _base()
        c.update(label=label, **over)
        cols.append(c)

    def lev(name, index, value):                      # one level of temp / tempv replaced
        v = list(_base()[name])
        v[index] = value
        return v

    k, k1, k2 = _K["kextrap"] - 1, _K["kpbl1"] - 1, _K["kpbl2"] - 1
    put("gme:temp(nlev)=nan,z_sfc=0", temp=lev("temp", -1, nan), z_sfc=0.0, z_n=20.0)
    put("gme:temp(nlev)=nan", temp=lev("temp", -1, nan))
    put("gme+ifs:z_sfc=nan", z_sfc=nan)
    put("gme+ifs:pres_sfc=nan", p_sfc=nan)
    put("gme+sai:pres(nlev)=nan", p_n=nan)
    put("ifs:temp(kextrap)=nan", temp=lev("temp", k, nan))
    put("ifs:temp(kextrap+1)=nan", temp=lev("temp", k + 1, nan))
    put("ifs:wfac_extrap=nan", wfac_extrap=nan)
    put("ifs:zextrap=nan", zextrap=nan)
    put("sai:tempv(kpbl2)=nan", tempv=lev("tempv", k2, nan))
    put("sai:twin vtgrad_up=-8e-3", tempv=lev("tempv", k2, _base()["tempv"][k1] - 10.0))
    put("sai:twin vtgrad_up=-5e-3", tempv=lev("tempv", k2, _base()["tempv"][k1] + 5.0))
    put("sai:wfacpbl2=nan", wfacpbl2=nan)
    put("sai:tempv(kpbl1)=nan", tempv=lev("tempv", k1, nan))
    put("sai:tempv(nlev)=nan", tempv=lev("tempv", -1, nan))
    put("sai:z_mc(nlev)=nan", z_n=nan)
    put("sai:wfacpbl1=nan", wfacpbl1=nan)
    return _assemble(cols, ICON_SETTINGS)


def _smooth_bands(dtdz):
    """Vote C7: columns 0.3 and 0.7 of the way into each smoothing band of the port's default, one
    switch per column where the formulas allow it (the label names it)."""
    s = ICON_SETTINGS
    zpbl1, dz2 = s["zpbl1"], s["zpbl2"] - s["zpbl1"]
    cols = []
    for f in (0.3, 0.7):
        x = f * BAND_K
        g = THRESH * (1.0 + 2.0 * f * BAND_REL)           # |gradient| inside (1e-4, 1e-4 (1 + ~0.02))
        for z in (800.0, -300.0):
            cols += [_gme(f"cold:{f},z={z}", T_LOW - x, z), _ifs(f"cold:{f},z={z}", T_LOW - x, z)]
            cols.append(_gme(f"over:{f},z={z}", T_HIGH + x - ZLAPSE * z, z))
            cols += [_gme(f"warm:{f},z={z}", T_HIGH + x, z), _ifs(f"warm:{f},z={z}", T_HIGH + x, z)]
        cols.append(_ifs(f"over:{f},z=800.0", T_HIGH + x + dtdz * 800.0, 800.0))
        # method 3 jumps here: a surface colder than t_low under terrain so high that sea level is capped
        cols.append(_ifs(f"cold over:{f},z=6500.0", 2.0 * (T_HIGH + x + dtdz * 6500.0) - T_LOW, 6500.0))
        cols.append(_ifs(f"gradient:{f}", T_HIGH - 0.2, 0.2 / g))
        for lim, nm in ((VG_MIN, "clamp -8e-3"), (VG_MAX, "clamp -5e-3")):
            for side in (1.0, -1.0):
                tv2 = 280.0 + dz2 * lim * (1.0 + side * f * BAND_REL)
                cols.append(_sai(f"{nm}:{side * f}", 280.0, tv2, 279.0, 400.0))
        lift = 500.0 * -VG_MAX - 1500.0 * dtdz            # t_far - tempv1 at 2000 m with the -5e-3 clamp
        for nm, t_far in (("cold", SAI_LOW - x), ("warm", SAI_HIGH + x), ("cap", 2.0 * (SAI_CAP + x) - SAI_HIGH)):
            cols.append(_sai(f"{nm}:{f}", t_far - lift, t_far - lift, t_far - lift - 2.0, 2000.0))
        for sign in (1.0, -1.0):
            # 1600 m: no inversion is restored, so step 3 does not repeat the gradient of step 1 (vote D4)
            cols.append(_sai(f"gradient step 1:{sign * f}", 280.0, 276.75, 280.0 - sign * g * zpbl1, 1600.0))
            d = sign * g * 2000.0
            cols.append(_sai(f"gradient step 2:{sign * f}", SAI_CAP - d, SAI_CAP - d, SAI_CAP - d - 2.0, 2000.0))
            # 1000 m: half of the inversion restored, grad_out = dtdz
            cols.append(_sai(f"gradient step 3:{sign * f}", 280.0, 280.0 + dz2 * dtdz,
                             280.0 - zpbl1 * dtdz - 2.0 * zpbl1 * (sign * g - dtdz), 1000.0))
    cols += [_gme("equal temperatures:-5e-7 K", T_HIGH - 5.0e-7, 800.0)]     # |ztmsl - ztstar| < 1e-6
    return _assemble(cols, s)


# ---------------------------------------------------------------- level search, heights only (vote L6)
def _start_height(zs, zagl):
    """zextrap above ground (mo_nh_vert_interp.f90:1216-1223)."""
    if zs <= 1500.0:
        return zagl
    return 150.0 if zs >= 1500.0 + 500.0 else zagl + (150.0 - zagl) * (zs - 1500.0) / 500.0


def _heights(cols, zpbl1, zpbl2):
    """``cols``: (label, surface height, full-level heights from the top)."""
    z_mc = np.array([c[2] for c in cols], dtype=np.float64)
    z_ifc = np.full((z_mc.shape[0], z_mc.shape[1] + 1), np.nan)
    z_ifc[:, -1] = [c[1] for c in cols]
    fx = dict(z_ifc=z_ifc, z_mc=z_mc, label=np.array([c[0] for c in cols]), zpbl1=zpbl1, zpbl2=zpbl2)
    top = z_mc[:, 0]                                  # else ICON's scan starts at level 0, outside the array
    assert not np.any((top - z_mc[:, -1] <= zpbl2) | (top - z_ifc[:, -1] <= 150.0))
    return fx


def _levels_columns(seed=11):
    zpbl1, zpbl2 = ICON_SETTINGS["zpbl1"], ICON_SETTINGS["zpbl2"]
    cols = []
    # a level on each of the four target heights, and one ulp to either side
    for zs in (-420.0, 0.0, dn(1500.0), 1500.0, up(1500.0), 1600.0, 1750.0, 1999.0, dn(2000.0), 2000.0, up(2000.0)):
        zn, ifs, dwd = zs + 5.0, zs + 150.0, zs + _start_height(zs, 10.0)
        for nm, side in (("below", dn), ("tie", float), ("above", up)):
            low = [side(ifs), 0.5 * (ifs + dwd), side(dwd)] if ifs - dwd > 1.0 else [side(ifs), zs + 100.0, zs + 50.0]
            z = [zs + 9000.0, zs + 3000.0, side(zn + zpbl2), side(zn + zpbl1), *low, zn]
            assert np.all(np.diff(z) < 0.0)
            cols.append((f"ties {nm}:zs={zs!r}", zs, z))
    # every pair as the bracket: k levels above all targets, the others below; both zpbl heights in one layer
    for k in range(1, 8):
        for lowest, nm in ((120.0, "150 m"), (8.0, "10 m")):
            above = [300.0 + 1200.0 + 700.0 * i for i in range(k - 1, -1, -1)]
            cols.append((f"pair {k}:{nm}", 300.0, above + list(300.0 + np.linspace(2.0, lowest, 9 - k)[-2::-1])))
    # lowest level at / above the start heights 10 and 150 m: fallback to the lowest pair, weight 0 or negative
    for h in (dn(110.0), 110.0, up(110.0), 140.0, dn(250.0), 250.0, up(250.0), 290.0):
        cols.append((f"lowest level:{h!r}", 100.0, [h + a for a in (9000.0, 4000.0, 1500.0, 900.0, 450.0, 200.0, 90.0, 0.0)]))
    cols += [
        ("not monotone:four brackets", 0.0, [9000.0, 60.0, 5000.0, 70.0, 3000.0, 80.0, 2000.0, 5.0]),
        ("not monotone:bracket above, none below", 0.0, [9000.0, 5000.0, 60.0, 4000.0, 3000.0, 2500.0, 2200.0, 2000.0]),
        ("not monotone:level on the target, next above it", 0.0, [9000.0, 5000.0, 3000.0, 2000.0, 400.0, 150.0, 300.0, 250.0]),
        ("not monotone:upside down", 0.0, [9000.0, 3.0, 50.0, 100.0, 120.0, 130.0, 140.0, 149.0]),
        ("nan:surface height", float("nan"), [9000.0, 4000.0, 1300.0, 700.0, 200.0, 100.0, 40.0, 5.0]),
        ("nan:level 5", 0.0, [9000.0, 4000.0, 1300.0, 300.0, float("nan"), 100.0, 40.0, 5.0]),
        ("nan:level 1", 0.0, [float("nan"), 4000.0, 1300.0, 700.0, 200.0, 100.0, 40.0, 5.0]),
    ]
    rng = np.random.default_rng(seed)
    for i in range(60):
        zs = rng.uniform(1500.0, 2000.0) if i % 3 == 0 else rng.uniform(-500.0, 6000.0)
        zn = zs + 10.0 ** rng.uniform(np.log10(2.0), np.log10(250.0))
        cols.append((f"random_{i:02d}", zs, list(zn + np.cumsum(rng.uniform(20.0, 1500.0, 7))[::-1]) + [zn]))
    return _heights(cols, zpbl1, zpbl2)


def _levels_two(seed=12):
    """Two levels: ICON's loops run once.  Other zpbl heights than the default."""
    rng, cols = np.random.default_rng(seed), []
    for i in range(20):
        zs = rng.uniform(1500.0, 2000.0) if i % 2 == 0 else rng.uniform(-500.0, 6000.0)
        zn = zs + rng.uniform(1.0, 250.0)
        cols.append((f"random_{i:02d}", zs, [zn + rng.uniform(4300.0, 9000.0), zn]))
    return _heights(cols, 37.5, 4200.0)


def _scan_start(seed=13):
    nan, high = float("nan"), [5000.0, 3000.0, 2500.0, 700.0, 300.0, 20.0]      # reaches 1000 m at level 4
    calls = []

    def call(label, threshold=1000.0, nlen=4, reference=1234.5, **levels):
        """Four equal columns; ``c<column>=(level, height above the reference)`` moves one level of one column."""
        z = np.tile(np.array(high), (4, 1)) + 1234.5
        for name, (level, h) in levels.items():
            z[int(name[1]) - 1, level - 1] = h + 1234.5
        ref = np.broadcast_to(np.asarray(reference, dtype=np.float64), 4)
        calls.append((label, z, ref, threshold, nlen))

    call("level 1", c2=(1, 100.0))
    for h, nm in ((dn(2234.5), "below"), (2234.5, "tie"), (up(2234.5), "above")):
        call(f"level 3 {nm}", c3=(3, 0.0))
        calls[-1][1][2, 2] = h
    call("no column moved")
    call("lowest level only", threshold=20.0)
    call("never", threshold=19.0)
    for c in (1, 2, 3, 4):
        call(f"column {c}", **{f"c{c}": (2, 900.0)})
        call(f"column {c}, nlen=2", nlen=2, **{f"c{c}": (2, 900.0)})
    call("one column", nlen=1, c2=(1, 100.0))
    call("not monotone", c1=(2, 900.0), c2=(4, 5000.0))
    call("nan in the deciding column", c1=(2, nan))
    call("nan next to the deciding column", c1=(2, nan), c2=(2, 900.0))
    call("nan after the deciding column", c1=(2, 900.0), c2=(2, nan))
    call("nan below the deciding level", c1=(2, 900.0), c2=(3, nan))
    call("nan level", c1=(4, nan), c2=(4, nan), c3=(4, nan), c4=(4, nan))
    call("nan reference in one column", reference=[nan, 1234.5, 1234.5, 1234.5], c1=(1, 100.0))
    call("nan reference", reference=nan)
    rng = np.random.default_rng(seed)
    for i in range(40):
        ref = rng.uniform(-500.0, 6000.0, 4)
        z = ref[:, None] + np.sort(10.0 ** rng.uniform(1.0, 4.0, (4, 6)), axis=1)[:, ::-1]
        calls.append((f"random_{i:02d}", z, ref, float(10.0 ** rng.uniform(1.0, 4.0)), int(rng.integers(1, 5))))
    label, z, ref, threshold, nlen = zip(*calls)
    return dict(z=np.array(z), z_reference=np.array(ref), threshold=np.array(threshold),
                nlen=np.array(nlen, dtype=np.int32), label=np.array(label))


def make(name, grav, dtdz):
    if name == "icon_default":
        return _icon_case(0, 30, 43, ICON_SETTINGS, ties=True)
    if name == "icon_alt":
        return _icon_case(1, 22, 32, ALT_SETTINGS)
    if name == "thresholds":
        return _thresholds(grav, dtdz)
    if name == "free_random":
        return _free_random()
    if name == "nan_probe":
        return _nan_probe()
    if name == "smooth_bands":
        return _smooth_bands(dtdz)
    if name == "levels_columns":
        return _levels_columns()
    if name == "levels_two":
        return _levels_two()
    if name == "scan_start":
        return _scan_start()
    raise ValueError(f"unknown case {name!r}")
