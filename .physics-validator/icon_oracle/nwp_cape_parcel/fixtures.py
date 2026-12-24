"""Fixture inputs for the compiled ICON CAPE/CIN parcel oracle (numpy only; RULES.md "Fixture design").

A column case is a dict of per-column arrays, level index 0 = model top:

    te, qve, prs, u, v, clc, h (ncol, nlev)   temperature [K], specific humidity, pressure [Pa], wind, cloud cover,
                                              full-level height [m]
    hhl (ncol, nlev+1)                        half-level heights above sea level [m], last = surface
    kstart, te_start, qvp_start (ncol)        free start of the direct ``ascent`` call (kstart 1-based as in ICON)
    label (ncol)

plus the settings itype (saturation coefficients), kmoist, kmoist_mu, vi_kstart (1-based levels), z_limit, wbl,
hhlr (nlev+1) and vi (one row per vert_integral_vec_1d call: zlow, zup, l_agl, l_calc_mean, l_rescale).

``make(name, icon)`` takes ICON's constants and elemental functions from the compiled library (run_oracle.Icon), so
no saturation formula is written here.  The arithmetic of a routine is repeated only where an exact tie is
searched (wet-bulb temperature), with libm's exp/log10 in ICON's order; ICON's own output proves the tie.
"""
import math

import numpy as np

COLUMN_CASES = ("soundings", "alt", "thresholds", "free_random", "nonconverged", "eps_literal", "smooth_bands")
FUNCTION_CASES = ("functions", "function_bands")
# arrays that may be non-finite, per case; any other non-finite output or trace fails the job (vote Q7)
NONFINITE_OK = {"nonconverged": ("si", "sli", "swiss12", "swiss00", "asc_si",
                                 "ml_tp", "ml_buo", "mu_tp", "mu_buo", "free_tp", "free_buo")}
FLAGS = [(agl, mean, res) for agl in (1, 0) for mean in (0, 1) for res in (0, 1)]
EPS_SP = float(np.float32(0.03))      # :3578 REAL(wp), PARAMETER :: eps=0.03 (default-kind literal)


def up(x):
    return float(np.nextafter(x, np.inf))


def dn(x):
    return float(np.nextafter(x, -np.inf))


def vi_calls(*intervals):
    return np.array([(lo, hi) + f for lo, hi in intervals for f in FLAGS], dtype=np.float64)


def first_level(mask):
    """1-based index of the first level from the top where mask holds."""
    return int(np.argmax(mask)) + 1


# ------------------------------------------------------------------------------------------------ sounding recipe
def half_levels(nlev, d1, top):
    s = np.arange(nlev, -1, -1.0)
    return d1 * s + (top - d1 * nlev) * (s / nlev) ** 3


def sounding(icon, agl, zs, psfc, t0, zpbl, cap, lapse, rh0, rh_free, excess=0.0, t_strat=210.0, ramp=200.0, moist=None):
    """One hydrostatic column: well-mixed layer of depth zpbl, inversion of cap [K] over ramp [m], constant lapse
    rate [K/m] up to t_strat; excess [K] on the lowest level; moist = (zlow, zhigh, rh) adds an elevated moist layer."""
    z = 0.5 * (agl[:-1] + agl[1:])
    above = z - zpbl
    te = np.where(above < 0.0, t0 - 9.76e-3 * z,
                  t0 - 9.76e-3 * zpbl + cap * np.clip(above / ramp, 0.0, 1.0) - lapse * above)
    te = np.maximum(te, t_strat)
    te[-1] += excess
    g_rd = icon.c["grav"] / 287.04
    ph = psfc * np.exp(-np.concatenate([np.cumsum((g_rd * -np.diff(agl) / te)[::-1])[::-1], [0.0]]))
    prs = np.sqrt(ph[:-1] * ph[1:])
    qs = icon.qsat(te, prs)
    q0 = rh0 * qs[-1]
    q = np.where(above < 0.0, np.minimum(q0, 1.02 * qs), rh_free * qs)
    if moist is not None:
        q = np.where((z > moist[0]) & (z < moist[1]), moist[2] * qs, q)
    return dict(te=te, qve=q, prs=prs, hhl=zs + agl)


# (label, zs, psfc, t0, zpbl, cap, lapse, rh0, rh_free, options)
SPECIALS = [
    ("tropical", 0.0, 1.01e5, 302.0, 600.0, 0.0, 6.5e-3, 0.78, 0.6, {}),
    ("tropical moist", 0.0, 1.0e5, 302.0, 500.0, 0.0, 6.5e-3, 0.85, 0.8, {}),
    ("loaded gun", 300.0, 9.75e4, 304.0, 1200.0, 5.0, 8.0e-3, 0.48, 0.3, {}),
    ("loaded gun, warm surface", 300.0, 9.75e4, 304.0, 1200.0, 4.0, 8.0e-3, 0.48, 0.3, {"excess": 2.0}),
    ("strong cap, warm surface", 100.0, 1.0e5, 303.0, 1500.0, 6.0, 8.0e-3, 0.52, 0.2, {"excess": 3.0}),
    ("weak cap, hot surface", 100.0, 1.0e5, 302.0, 1000.0, 0.8, 7.0e-3, 0.45, 0.4, {"excess": 5.0}),
    ("lid, no LFC above", 0.0, 1.01e5, 295.0, 800.0, 15.0, 5.0e-3, 0.60, 0.2, {"excess": 1.0}),
    ("fog, saturated start", 50.0, 1.01e5, 285.0, 0.0, 5.0, 6.0e-3, 1.0, 1.0, {}),
    ("supersaturated start", 50.0, 1.01e5, 290.0, 400.0, 0.0, 7.0e-3, 1.01, 0.7, {}),
    ("arctic inversion", 10.0, 1.02e5, 243.0, 0.0, 12.0, 5.5e-3, 0.8, 0.5, {"ramp": 900.0}),
    ("desert", 600.0, 9.4e4, 316.0, 3500.0, 0.0, 6.5e-3, 0.06, 0.2, {}),
    ("dry column qv=0", 0.0, 1.0e5, 290.0, 800.0, 1.0, 6.5e-3, 0.0, 0.0, {}),
    ("elevated moist layer", 200.0, 9.9e4, 288.0, 0.0, 6.0, 7.5e-3, 0.5, 0.3, {"moist": (900.0, 1700.0, 0.98)}),
    ("terrain 1600 m", 1600.0, 8.45e4, 298.0, 900.0, 0.5, 7.0e-3, 0.6, 0.5, {}),
    ("terrain 3200 m", 3200.0, 6.85e4, 290.0, 700.0, 0.0, 7.0e-3, 0.6, 0.5, {}),
    ("terrain 5000 m", 5000.0, 5.45e4, 280.0, 700.0, 0.0, 7.0e-3, 0.7, 0.5, {}),
    ("terrain 6500 m", 6500.0, 4.45e4, 268.0, 500.0, 0.0, 7.0e-3, 0.7, 0.5, {}),
    ("cold neutral", 0.0, 1.0e5, 262.0, 1500.0, 1.0, 7.0e-3, 0.8, 0.6, {}),
]


def _sounding_case(icon, seed, ncol, nlev, itype, p_moist, z_moist, z_limit, wbl, hhlr_scale):
    rng = np.random.default_rng(seed)
    top = 23000.0
    cols, labels = [], []
    for i in range(ncol):
        agl = half_levels(nlev, float(rng.uniform(20.0, 90.0)), top)
        if i < len(SPECIALS):
            label, zs, ps, t0, zpbl, cap, lapse, rh0, rhf, opt = SPECIALS[i]
        else:
            label, zs = f"random_{i:02d}", float(rng.choice([0.0, rng.uniform(0.0, 5000.0)]))
            ps = 101325.0 * math.exp(-zs / 8000.0) * float(rng.uniform(0.97, 1.03))
            t0 = float(rng.uniform(265.0, 312.0)) - 5.0e-3 * zs
            zpbl, cap = float(rng.uniform(100.0, 2200.0)), float(rng.choice([0.0, rng.uniform(0.2, 5.0)]))
            lapse, rh0, rhf = float(rng.uniform(5.5e-3, 8.0e-3)), float(rng.uniform(0.3, 0.9)), float(rng.uniform(0.1, 0.9))
            opt = {"excess": float(rng.choice([0.0, rng.uniform(0.0, 4.0)]))}
        cols.append(sounding(icon, agl, zs, ps, t0, zpbl, cap, lapse, rh0, rhf, **opt))
        labels.append(label)
    fx = {k: np.stack([c[k] for c in cols]) for k in cols[0]}
    _other_fields(fx, rng, labels)
    # ICON: k060 = first level whose reference pressure exceeds 60 hPa (mo_nwp_phy_init.f90:836-841), kstart_moist by height
    ref = half_levels(nlev, 50.0, top)
    zref = 0.5 * (ref[:-1] + ref[1:])
    fx.update(itype=itype, kmoist=first_level(101325.0 * np.exp(-zref / 7000.0) > p_moist),
              kmoist_mu=first_level(zref < z_moist), vi_kstart=1, z_limit=z_limit, wbl=wbl, hhlr=ref * hhlr_scale,
              vi=vi_calls((0.0, 3000.0), (-150.0, 400.0), (1000.0, 1020.0), (18000.0, 30000.0)))
    return fx


def _other_fields(fx, rng, labels, k_lowest=8):
    """Wind, cloud cover, full-level height and the free start of the direct ascent call."""
    ncol, nlev = fx["te"].shape
    fx["u"] = np.cumsum(rng.normal(0.0, 3.0, (ncol, nlev)), axis=1)
    fx["v"] = np.cumsum(rng.normal(0.0, 3.0, (ncol, nlev)), axis=1)
    fx["clc"] = np.where(rng.uniform(size=(ncol, nlev)) < 0.75, 0.0, rng.uniform(0.0, 1.0, (ncol, nlev)))
    fx["clc"][::7] *= 0.4                                                  # columns without a cloud top
    fx["h"] = 0.5 * (fx["hhl"][:, :-1] + fx["hhl"][:, 1:])
    fx["kstart"] = rng.integers(nlev - k_lowest, nlev + 1, ncol).astype(np.int32)
    i = np.arange(ncol)
    fx["te_start"] = fx["te"][i, fx["kstart"] - 1] + rng.uniform(-1.0, 3.0, ncol)
    fx["qvp_start"] = np.maximum(fx["qve"][i, fx["kstart"] - 1], 0.0) * rng.uniform(0.8, 1.35, ncol)
    fx["label"] = np.array(labels)


# ------------------------------------------------------------------------------------------------ exact thresholds
P18 = np.array([5e3, 1e4, 1.5e4, 2e4, 2.5e4, 3e4, 4e4, 5e4, 5.5e4, 6e4, 6.5e4, 7e4, 8e4, 8.5e4, 9e4, 9.5e4, 9.75e4, 1e5])
HH18 = np.array([22800., 18000., 14600., 12800., 11000., 10600., 7800., 6800., 5200., 4600., 4200., 3800., 2200.,
                 1600., 1100., 700., 400., 200., 0.])          # full levels: 3000 m at 700 hPa, 6000 m at 500 hPa


def wetbulb(icon, t, p, q):
    """calsnowlmt :238-257 for one point, libm exp/log10, ICON's order."""
    za, zb, zc, zd, ze, zf, zg, zh, zi, zl, zm, zn, zo = (0.78588481, 7.567, 2066.92605, 33.45, 0.622, 0.378, 0.5, 0.6,
                                                          700.0, 0.1, 6400.0, 11.564, 1742.0)
    zp = p / 100.0
    ep = max(1.0e-10, q) * zp / (ze + zf * max(1.0e-10, q))
    const = math.log10(max(ep, 1.0e-10)) - za
    td = (zd * const - zc) / (const - zb)
    tl, tp, ppp = (t - icon.c["tmelt"]) * 10.0, (td - icon.c["tmelt"]) * 10.0, zp * 10.0
    deltat = tl - tp
    zt = tp + zg * deltat * (zh - tp / zi)
    return zl * (tp + (deltat / (1.0 + zm * math.exp(zn * zt / (zo + zt)) / ppp)))


def wetbulb_tie(icon, wbl, p, q0):
    """(T, qv) whose wet-bulb temperature is EXACTLY wbl: bisect T for a sequence of humidities."""
    for j in range(20000):
        q = q0 * (1.0 + 1.0e-6 * j)
        lo, hi = 260.0, 300.0
        while up(lo) < hi:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if wetbulb(icon, mid, p, q) < wbl else (lo, mid)
        if wetbulb(icon, hi, p, q) == wbl:
            return hi, q
    raise SystemExit("no exact wet-bulb tie found")


def _p18_columns(icon):
    """``cols, labels, add``: ``add(label, ...)`` appends a column on the 18 levels P18 / HH18 with some fields replaced."""
    cols, labels = [], []

    def add(label, prs=P18, hhl=HH18, te=None, qve=None, clc=None, start=None):
        prs, hhl = np.array(prs, dtype=np.float64), np.array(hhl, dtype=np.float64)
        z = 0.5 * (hhl[:-1] + hhl[1:])
        t = np.maximum(300.0 - 7.2e-3 * (z - hhl[-1]), 208.0) if te is None else np.array(te, dtype=np.float64)
        q = 0.75 * icon.qsat(t, prs) if qve is None else np.array(qve, dtype=np.float64)
        assert np.all(np.diff(prs) > 0) and np.all(np.diff(hhl) < 0)
        cols.append(dict(te=t, qve=q, prs=prs, hhl=hhl, clc=np.zeros(18) if clc is None else np.array(clc),
                         kstart=18 if start is None else start[0], te_start=t[-1] if start is None else start[1],
                         qvp_start=q[-1] if start is None else start[2]))
        labels.append(label)
        return cols[-1]

    return cols, labels, add


def _p18_case(cols, labels, seed, wbl):
    """The columns of :func:`_p18_columns` with the same wind everywhere, so that they differ only by what was replaced."""
    rng = np.random.default_rng(seed)
    fx = {k: np.stack([np.asarray(c[k], dtype=np.float64) for c in cols]) for k in cols[0]}
    own = {k: fx[k] for k in ("clc", "te_start", "qvp_start")}
    kstart = fx["kstart"].astype(np.int32)
    _other_fields(fx, rng, labels)
    fx.update(own, kstart=kstart)
    for k in ("u", "v"):
        fx[k][:] = fx[k][0]
    fx.update(itype=1, kmoist=2, kmoist_mu=1, vi_kstart=3, z_limit=3000.0, wbl=wbl, hhlr=HH18.copy(),
              vi=vi_calls((0.0, 3000.0), (200.0, 6800.0), (400.0, 400.0), (-1.0, 0.0)))
    return fx


def _thresholds(icon):
    wbl = 1.3
    cols, labels, add = _p18_columns(icon)
    base = add("base")
    t0, q0 = base["te"], base["qve"]
    # pressure thresholds: every one of these levels exactly at, one ulp above and one ulp below its threshold
    for k, what in ((7, "500 hPa"), (9, "600 hPa"), (10, "650 hPa"), (11, "psfc-300 hPa"), (13, "850 hPa"),
                    (15, "psfc-50 hPa"), (16, "psfc-25 hPa")):
        for tag, f in (("+ulp", up), ("-ulp", dn)):
            p = P18.copy()
            p[k] = f(p[k])
            add(f"p {what} {tag}", prs=p)
    for lo, mid, hi, k in ((5.9e4, 6.0e4, 6.1e4, 9), (6.4e4, 6.5e4, 6.6e4, 10)):       # 600 / 650 hPa between two levels
        for tag, shift in (("tie", None), ("lower nearer", dn), ("upper nearer", up)):
            p = P18.copy()
            p[k - 1], p[k] = lo, hi
            if k == 9:
                p[k + 1] = 6.6e4
            if shift is not None:
                p[k] = shift(hi)
            assert p[k - 1] < mid < p[k]
            add(f"{mid / 100:.0f} hPa between levels, {tag}", prs=p)
    for tag, ps in (("=", 8.5e4), ("+ulp", up(8.5e4)), ("-ulp", dn(8.5e4))):               # lowest level at 850 hPa
        p = np.concatenate([P18[:13] * 0.8, [7.0e4, 7.5e4, 8.0e4, 8.3e4, ps]])
        add(f"p(nlev) 850 hPa {tag}", prs=p)
    # height thresholds: full level exactly 3000 / 6000 m, neighbours, and equidistant pairs
    for k, zz in ((11, 3000.0), (7, 6000.0)):
        for tag, d in (("+", 2.0e-12), ("-", -2.0e-12)):
            h = HH18.copy()
            h[k] += d
            full = 0.5 * (h[k] + h[k + 1])
            assert full != zz and abs(full - zz) < 2e-12
            add(f"z {zz:.0f} m {tag}", hhl=h)
    for half, k in (((3200.0, 3000.0, 2800.0), 10), ((6200.0, 6000.0, 5800.0), 6)):
        for tag, d in (("tie", 0.0), ("+", 2.0e-12), ("-", -2.0e-12)):
            h = HH18.copy()
            h[k:k + 3] = half
            h[k + 1] += d
            add(f"z {half[1]:.0f} m between levels, {tag}", hhl=h)
    # humidity edge cases
    add("qv = 0", qve=np.zeros(18))
    add("qv < 0", qve=np.full(18, -1.0e-6))
    for tag, q in (("1e-16", 1e-16), ("1e-16 +ulp", up(1e-16)), ("1e-10", 1e-10), ("1e-20", 1e-20)):
        add(f"qv = {tag}", qve=np.full(18, q))
    for k in (9, 10):
        for q in (0.0, -1.0e-9):
            qq = q0.copy()
            qq[k] = q
            add(f"qv({k + 1}) = {q}", qve=qq)
    add("dewpoint depression < 0 at 600, 650 hPa", qve=np.where(np.isin(np.arange(18), (9, 10)), 1.2 * icon.qsat(t0, P18), q0))
    # cloud cover exactly 0.5
    for tag, c in (("0.5", 0.5), ("0.5 +ulp", up(0.5)), ("0.5 -ulp", dn(0.5))):
        cc = np.zeros(18)
        cc[4], cc[12] = c, 0.9
        add(f"clc = {tag}", clc=cc)
    add("clc top above kmoist", clc=np.where(np.arange(18) == 0, 1.0, np.where(np.arange(18) == 14, 0.7, 0.1)))
    # start humidity exactly at saturation: p(nlev) = p0, so the parcel temperature is te_start exactly
    qs = float(icon.qsat(np.array([t0[-1]]), np.array([1.0e5]))[0])
    for tag, q in (("=", qs), ("+ulp", up(qs)), ("-ulp", dn(qs))):
        add(f"start qv at saturation {tag}", start=(18, t0[-1], q))
    # stable column (temperature rising with height): CAPE only from the lowest level
    stable = 288.0 + 3.0e-3 * np.minimum(0.5 * (HH18[:-1] + HH18[1:]), 9000.0)
    for d in (0.0, 1.0e-10, 1.0e-6, 1.0e-2, -1.0e-10):
        add(f"stable, start excess {d} K", te=stable, qve=np.full(18, 1.0e-3), start=(18, stable[-1] + d, 1.0e-3))
    # stable up to 3000 m, one moist level there: cal_cape_cin_mu starts on the highest level with z <= z_limit, the COSMO
    # variant on any level with p > p(nlev) - 300 hPa.  Both limits decide whether the moist level is a start level.
    z = 0.5 * (HH18[:-1] + HH18[1:])
    lifted = 288.0 + 3.0e-3 * np.minimum(z, 3000.0) - 7.5e-3 * np.maximum(z - 3000.0, 0.0)
    lifted = np.maximum(lifted, 208.0)
    rh = np.where(np.arange(18) == 11, 0.9, np.where(np.arange(18) < 11, 0.3, 0.05))
    for tag, k, d in (("=", 11, 0.0), ("z +", 11, 2.0e-12), ("z -", 11, -2.0e-12)):
        h = HH18.copy()
        h[k] += d
        add(f"moist level at 3000 m, 700 hPa {tag}", te=lifted, qve=rh * icon.qsat(lifted, P18), hhl=h)
    for tag, f in (("p +ulp", up), ("p -ulp", dn)):
        p = P18.copy()
        p[11] = f(p[11])
        add(f"moist level at 3000 m, 700 hPa {tag}", te=lifted, qve=rh * icon.qsat(lifted, P18), prs=p)
    # theta_e: last increase towards the surface away from the maximum (cal_cape_cin_mu :2937-2943)
    q = q0.copy()
    q[14], q[16], q[17] = 1.25 * q0[14], 0.4 * q0[16], 0.55 * q0[17]
    add("theta_e maximum at 900 hPa, last increase at the surface", qve=q)
    # wet-bulb temperature exactly wbl on the lowest level, colder above.  Only there does the output tell >= from >
    # (a limit instead of -999); higher up both arms give the same height, the interpolation is continuous.
    tt = 250.0 + 1.4 * np.arange(18)
    qq = 0.7 * icon.qsat(tt, P18)
    tt[17], qq[17] = wetbulb_tie(icon, wbl, float(P18[17]), 3.0e-3)
    for tag, t_low in (("=", tt[17]), ("+ulp", up(tt[17])), ("-ulp", dn(tt[17]))):
        add(f"wet bulb wbl {tag}", te=np.append(tt[:17], t_low), qve=qq)

    return _p18_case(cols, labels, 31, wbl)


# ------------------------------------------------------------------------------------------------ smoothing bands
# default widths of the port (IconCapeParcelConfig); the columns sit at these parts of each band
BAND_K, BAND_REL, BAND_Q = 0.1, 0.01, 1.0e-9
PARTS = (0.3, 0.7)


def larger(x, part):
    """The number whose excess over x is ``part`` of the band BAND_REL * (sum of both)."""
    return x * (1.0 + BAND_REL * part) / (1.0 - BAND_REL * part)


def bisect(f, lo, hi):
    """x between lo and hi with f(x) = 0 for a function that increases there."""
    assert f(lo) < 0.0 < f(hi)
    while up(lo) < hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < 0.0 else (lo, mid)
    return hi


def _smooth_bands(icon):
    """Columns inside the smoothing bands of the port's default, two per switch (label ``switch:part of the band``); ICON itself
    is on one side of its threshold in all of them.  Dry columns are given by their potential temperature."""
    wbl, g, kappa = 1.3, icon.c["grav"], icon.c["rd_o_cpd"]
    cols, labels, add = _p18_columns(icon)
    exner, dz = (P18 / 1.0e5) ** kappa, -np.diff(HH18)
    z = 0.5 * (HH18[:-1] + HH18[1:])
    t0 = np.maximum(300.0 - 7.2e-3 * z, 208.0)
    q0 = 0.75 * icon.qsat(t0, P18)
    lev = np.arange(18)

    def dry(label, theta):
        """No humidity; the direct ascent lifts air of 300 K from the lowest level (1000 hPa)."""
        add(label, te=np.asarray(theta) * exner, qve=np.zeros(18), start=(18, 300.0, 0.0))

    def cape_above_lid(theta, k):
        """CAPE of the dry parcel of level k above a lid on level 12 (ICON's numbers), up to kmoist = 2."""
        return float(np.sum(((theta[k] / theta - 1.0) * g * dz)[1:11]))

    for part in PARTS:
        # pressures
        for what, k, p_k in (("500 hPa", 7, 5.0e4 * (1.0 + BAND_REL * part)), ("850 hPa", 13, 8.5e4 * (1.0 - BAND_REL * part)),
                             ("50 hPa layer", 15, 9.5e4 + 5.0e3 * BAND_REL * part),
                             ("25 hPa layer", 16, 9.75e4 + 2.5e3 * BAND_REL * part)):
            p = P18.copy()
            p[k] = p_k
            add(f"{what}:{part}", prs=p)
        for mid, k in ((6.0e4, 9), (6.5e4, 10)):
            p = P18.copy()
            p[k - 1], p[k] = mid - 1.0e3, mid + larger(1.0e3, part)
            if k == 9:
                p[k + 1] = 6.6e4
            add(f"nearest to {mid / 100:.0f} hPa:{part}", prs=p)
        p = P18.copy()                                       # the only level with CAPE enters the 300 hPa layer
        p[11] = 7.0e4 + 3.0e4 * BAND_REL * part
        t = np.maximum(288.0 + 3.0e-3 * np.minimum(z, 3000.0) - 7.5e-3 * np.maximum(z - 3000.0, 0.0), 208.0)
        add(f"300 hPa layer:{part}", te=t, qve=np.where(lev == 11, 0.9, np.where(lev < 11, 0.3, 0.05)) * icon.qsat(t, p), prs=p)

        # comparisons
        q = float(icon.qsat(t0[-1:], P18[-1:])[0]) * (1.0 - BAND_REL * part) / (1.0 + BAND_REL * part)
        add(f"saturation:{part}", qve=np.append(q0[:17], q), start=(18, t0[-1], q))
        cc = np.zeros(18)
        cc[4], cc[12] = larger(0.5, part), 0.9
        add(f"cloud cover:{part}", clc=cc)
        theta = np.where(lev >= 14, 300.0 * 0.99, 300.0 * 0.98)      # CAPE, inversion on level 14 (ICON), CAPE
        twice_cin = larger(float(np.sum(((300.0 / theta - 1.0) * g * dz)[14:])), part)
        theta[13] = 300.0 / (1.0 - 0.5 * twice_cin / (g * dz[13]))
        dry(f"inversion:{part}", theta)
        # the parcel of level 18 has a little more CAPE than that of level 17; the lid is too high to be a start level
        theta = np.where(lev == 11, 303.0, np.where(lev < 11, 296.0 + 0.2 * (10 - lev), 299.5))
        theta[17] = 300.0

        def with_17(x, theta=theta):
            return np.where(lev == 16, 300.0 - x, theta)
        dry(f"larger CAPE:{part}", with_17(bisect(
            lambda x, part=part, col=with_17: cape_above_lid(col(x), 17) - larger(cape_above_lid(col(x), 16), part), 0.0, 0.4)))

        # temperatures
        # level 13 is nearly neutral: the LFC of the buoyant layer above it, or inside a stable layer
        for sign, what, top in ((1.0, "buoyancy > 0", 12), (-1.0, "buoyancy < 0", 10)):
            theta = np.where(lev >= 13, 302.0, np.where(lev < top, 296.0, 303.0))
            theta[12] = 300.0 - sign * BAND_K * part / exner[12]
            theta[17] = 300.0
            dry(f"{what}:{part}", theta)
        # theta_e = theta increases downward weakly on level 18 and strongly on 16
        theta = np.where(lev < 15, 299.0 + 0.8 * (14 - lev), 301.0)
        theta[15], theta[17] = 304.0, 301.0 + BAND_K * part
        dry(f"theta_e increase:{part}", theta)
        for sign, what in ((-1.0, "not quite"), (1.0, "just")):         # level 14 reaches the limit under a warmer nose or not
            t = np.where(lev < 13, 262.0 + 0.8 * lev, np.where(lev < 16, 268.0, 280.0))
            q = 0.7 * icon.qsat(t, P18)
            t[13] = bisect(lambda x, q=q: wetbulb(icon, x, P18[13], q[13]) - (wbl + sign * BAND_K * part), 270.0, 290.0)
            add(f"wet bulb {what} warm:{part}", te=t, qve=q)
        for k, what in ((9, "600"), (10, "650")):                       # temperature minus dew point of the SWISS indices
            td = t0[k] - BAND_K * part
            e = 610.78 * math.exp(17.2693882 * (td - 273.16) / (td - 35.86))
            q = q0.copy()
            q[k] = icon.c["rdv"] * e / (P18[k] - icon.c["o_m_rdv"] * e)
            add(f"dew-point spread {what} hPa:{part}", qve=q)
            q = q0.copy()
            q[k] = BAND_Q * part
            add(f"humidity {what} hPa:{part}", qve=q)

        # humidity floor of the wet-bulb formula: the band is centred on 1e-10.  Air that dry has a wet-bulb temperature far
        # below wbl, so the floor reaches the limit only through the level above it
        t = np.where(lev < 13, 255.0 + 0.8 * lev, 288.0 + 0.5 * (lev - 13))
        add(f"humidity floor:{part}", te=t,
            qve=np.where(lev == 12, 1.0e-10 * (1.0 + BAND_REL * (part - 0.5)), 0.7 * icon.qsat(t, P18)))
    add("calm wind")
    fx = _p18_case(cols, labels, 32, wbl)
    fx["u"][-1], fx["v"][-1] = 0.0, 0.0
    return fx


# ------------------------------------------------------------------------------------------------ wide random columns
def _free_random(icon):
    rng = np.random.default_rng(77)
    ncol, nlev = 200, 16
    zs = np.where(rng.uniform(size=ncol) < 0.4, 0.0, rng.uniform(-300.0, 6000.0, ncol))
    ps = rng.uniform(5.0e4, 1.05e5, ncol)
    frac = np.sort(rng.uniform(0.0, 1.0, (ncol, nlev)), axis=1)
    p_top = rng.uniform(5.0e3, 2.0e4, ncol)[:, None]
    prs = p_top + (ps[:, None] - p_top) * (0.02 + frac) / (0.02 + frac[:, -1:])
    prs = np.sort(prs + np.arange(nlev) * 50.0, axis=1)
    t0 = rng.uniform(230.0, 320.0, ncol)[:, None]
    te = np.maximum(t0 * (prs / prs[:, -1:]) ** rng.uniform(0.05, 0.30, ncol)[:, None], 195.0)
    te += rng.normal(0.0, 1.5, (ncol, nlev))
    qve = rng.uniform(0.0, 1.15, (ncol, nlev)) * icon.qsat(te, prs)
    edge = np.concatenate([prs[:, :1] * 0.9, 0.5 * (prs[:, :-1] + prs[:, 1:]), prs[:, -1:] + 40.0], axis=1)
    hhl = zs[:, None] + 7600.0 * np.log(edge[:, -1:] / edge)
    fx = dict(te=te, qve=qve, prs=prs, hhl=hhl)
    _other_fields(fx, rng, [f"random_{i:03d}" for i in range(ncol)], k_lowest=11)
    fx.update(itype=1, kmoist=1, kmoist_mu=2, vi_kstart=1, z_limit=2500.0, wbl=0.0, hhlr=np.full(nlev + 1, 9000.0),
              vi=vi_calls((0.0, 2000.0), (500.0, 1500.0), (3000.0, 40000.0), (-2000.0, -1000.0)))
    return fx


# ------------------------------------------------------------------------------------------------ Newton edge cases
def _nonconverged(icon):
    """Pressure falls so far between two levels that the first guess has e_sat > p: theta_e(T) = Infinity."""
    tops = ([20.0, 60.0, 5.5e4], [20.0, 300.0, 3.0e4], [5.0, 30.0, 4.0e4], [100.0, 400.0, 6.0e4], [2000.0, 5000.0, 5.2e4],
            [10.0, 40.0, 5.0e4])
    prs = np.array([t + [8.0e4, 9.0e4, 1.0e5] for t in tops])
    ncol, nlev = prs.shape
    te = np.tile(np.array([210.0, 215.0, 262.0, 284.0, 293.0, 300.0]), (ncol, 1)) + np.arange(ncol)[:, None]
    fx = dict(te=te, qve=0.9 * icon.qsat(te, np.maximum(prs, 5.0e3)), prs=prs,
              hhl=7600.0 * np.log(1.0002e5 / np.concatenate([prs[:, :1] * 0.8, np.sqrt(prs[:, :-1] * prs[:, 1:]),
                                                            np.full((ncol, 1), 1.0002e5)], axis=1)))
    rng = np.random.default_rng(5)
    _other_fields(fx, rng, [f"p {t[0]:g}, {t[1]:g}, {t[2]:g} Pa" for t in tops], k_lowest=1)
    fx.update(itype=1, kmoist=1, kmoist_mu=1, vi_kstart=1, z_limit=3000.0, wbl=1.3, hhlr=np.linspace(40000.0, 0.0, nlev + 1),
              vi=vi_calls((0.0, 3000.0)))
    return fx


def _eps_literal(icon):
    """First Newton residual between REAL(4) 0.03 and REAL(8) 0.03, for both signs (vote Q5).

    The parcel starts saturated on the lowest level at p = p0, so theta_e to hold is fthetae(te_start, p0, qvp_start)
    and the first guess is the environment temperature there, which is bisected with ICON's compiled functions."""
    p0, t_start = 1.0e5, 300.0
    p = np.array([p0])
    q_start = 1.0001 * float(icon.qsat(np.array([t_start]), p)[0])
    thp = float(icon.thetae(np.array([t_start]), p, np.array([q_start]))[0])

    def resid(t):
        t = np.array([t])
        return float(icon.thetae(t, p, icon.qsat(t, p))[0]) - thp

    target = 0.5 * (EPS_SP + 0.03)
    te_low = []
    for sign in (-1.0, 1.0):
        lo, hi = t_start - 0.5, t_start + 0.5
        while up(lo) < hi:
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if resid(mid) < sign * target else (lo, mid)
        assert EPS_SP < abs(resid(hi)) < 0.03
        te_low.append(hi)
    ncol = len(te_low)
    prs = np.tile(np.array([4.0e4, 7.0e4, p0]), (ncol, 1))
    te = np.column_stack([np.full(ncol, 250.0), np.full(ncol, 280.0), te_low])
    fx = dict(te=te, qve=np.tile(np.array([1e-4, 2e-3, 5e-3]), (ncol, 1)), prs=prs,
              hhl=np.tile(np.array([9000.0, 5000.0, 1500.0, 0.0]), (ncol, 1)))
    _other_fields(fx, np.random.default_rng(6), ["residual -0.03", "residual +0.03"], k_lowest=1)
    fx.update(kstart=np.full(ncol, 3, dtype=np.int32), te_start=np.full(ncol, t_start), qvp_start=np.full(ncol, q_start),
              itype=1, kmoist=1, kmoist_mu=1, vi_kstart=1, z_limit=3000.0, wbl=1.3,
              # hhlr exactly 8000 m on level 2 does not count (strict <), so the search starts on level 3 = nlev, where no
              # upper neighbour is left: snowlmt = -999 although the lowest level is warmer than wbl
              hhlr=np.array([9000.0, 8000.0, 1500.0, 0.0]),
              vi=vi_calls((0.0, 3000.0)))
    return fx


def functions(name):
    """1-D arguments of the four elemental functions: a random block and the exact thresholds, or points inside the bands of
    the port's default (humidity just above 1e-16, vapour pressure around the pressure)."""
    if name == "function_bands":
        p, part = (x.ravel() for x in np.meshgrid([5.0e3, 1.0e5], PARTS))
        return dict(t=np.full(4, 280.0), e=p * (1.0 + BAND_REL * (part - 0.5)), p=p, q=1.0e-16 + BAND_Q * part)
    rng = np.random.default_rng(11)
    t = np.concatenate([rng.uniform(20.0, 400.0, 200)] + [[c4, c4 + 1e-6, up(c4 + 1e-6), dn(c4 + 1e-6), c4 + 1.0, c4 - 5.0]
                                                          for c4 in (35.86, 32.19)] + [[273.15, 273.16, 300.0, 180.0]])
    n = t.size
    p = rng.uniform(1.0e3, 1.05e5, n)
    e = p * rng.uniform(0.0, 1.2, n) ** 3
    q = 10.0 ** rng.uniform(-7.0, -0.7, n)
    e[:4] = (p[0], up(p[1]), dn(p[2]), 0.0)
    q[:8] = (0.0, 1e-16, up(1e-16), dn(1e-16), -1.0e-4, 1e-30, 0.5, 1e-10)
    return dict(t=t, e=e, p=p, q=q)


def make(name, icon):
    if name == "soundings":
        return _sounding_case(icon, 2026, 48, 40, 1, 60.0e2, 22500.0, 3000.0, 1.3, 1.0)
    if name == "alt":
        return _sounding_case(icon, 7, 24, 30, 2, 120.0e2, 15000.0, 1500.0, 0.5, 0.3)
    return {"thresholds": _thresholds, "free_random": _free_random, "nonconverged": _nonconverged,
            "eps_literal": _eps_literal, "smooth_bands": _smooth_bands}[name](icon)
