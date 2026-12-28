"""Synthetic inputs of the ICON hailcast oracle (design: RULES.md, "Fixtures").

kernels(call)  inputs of the six growth routines, one array per argument; ``call(name, inputs)`` runs ICON's routine, so
               that one routine gets consistent results of the one before it
columns()      cases of hailstone_driver: arrays with the column first, levels counted from the model top"""
import math

import numpy as np

N = 600
T0 = 273.155                   # ICON's melting point in this file [K]
NLEV = 40
PI, GRAV = math.pi, 9.80665


def logu(rng, lo, hi, n):
    return 10.0 ** rng.uniform(math.log10(lo), math.log10(hi), n)


def straddle(f, lo, hi, thr):
    """Neighbouring doubles a, b with f(a) < thr <= f(b), for f increasing from lo to hi."""
    if not f(lo) < thr <= f(hi):
        raise ValueError(f"no crossing of {thr} between {f(lo)} and {f(hi)}")
    while (mid := 0.5 * (lo + hi)) not in (lo, hi):
        lo, hi = (mid, hi) if f(mid) < thr else (lo, mid)
    return lo, hi


# ---- the quantities ICON's thresholds test, in ICON's order of operations (used only to place inputs at a threshold)
def best_number(d, densa, dense, tc):
    gmass = (dense * PI * math.pow(d, 3.0)) / 6.0
    anu = 0.00001718 * (273.155 + 120.0) / (tc + 120.0) * math.pow(tc / 273.155, 1.5)
    return (8.0 * gmass * GRAV * densa) / (PI * (anu * anu))


def anu_cgs(tc):
    return 1.717e-4 * (393.0 / (tc + 120.0)) * math.pow(tc / 273.155, 1.5)


def reynolds(d, vt, densa, tc):
    return d * vt * (densa * 1.0e3 * 1.0e-6) / anu_cgs(tc)


def stokes(xw, d, vt, tc):
    dc = math.pow(0.74 * xw / (PI * 1000.0 * 3.0e8), 0.33333333) * 1.0e6
    return 2.0 * vt * 100.0 * math.pow(dc * 1.0e-4, 2.0) / (9.0 * anu_cgs(tc) * d * 50.0)


def kernels(call):
    rng = np.random.default_rng(20261225)
    out = {}
    # terminal velocity: Best numbers from below 550 to above 3.45e8, and both sides of each threshold
    a = dict(DENSA=rng.uniform(0.2, 1.35, N), DENSE=rng.uniform(100.0, 900.0, N), D=logu(rng, 2e-5, 0.3, N), TC=rng.uniform(200.0, 310.0, N))
    for k, (thr, lo, hi) in enumerate([(550.0, 1e-5, 1e-2), (1800.0, 1e-5, 1e-2), (3.45e8, 1e-3, 1.0)] * 2):
        s = slice(2 * k, 2 * k + 2)
        for v in ("DENSA", "DENSE", "TC"):
            a[v][s] = a[v][2 * k]
        a["D"][s] = straddle(lambda d: best_number(d, float(a["DENSA"][2 * k]), float(a["DENSE"][2 * k]), float(a["TC"][2 * k])), lo, hi, thr)
    out["terminl"] = a
    # vapour density difference: both regimes
    out["vaporclose"] = dict(TS=np.minimum(rng.uniform(225.0, 283.0, N), T0), TC=rng.uniform(200.0, 305.0, N), ITYPE=rng.integers(1, 3, N).astype(np.int32))
    # mass growth.  RE, NS: units as in ICON; the upper classes of RE need fall speeds no stone has
    a = dict(D=logu(rng, 5e-5, 0.25, N), TC=rng.uniform(215.0, 300.0, N), TS=np.minimum(rng.uniform(225.0, 285.0, N), T0), P=rng.uniform(1.5e4, 1.0e5, N),
             DENSE=rng.uniform(100.0, 900.0, N), DENSA=rng.uniform(0.2, 1.3, N), FW=np.where(rng.random(N) < 0.4, 0.0, rng.random(N)), VT=logu(rng, 0.1, 80.0, N),
             XW=np.where(rng.random(N) < 0.2, 0.0, logu(rng, 1e-8, 3e-2, N)), XI=np.where(rng.random(N) < 0.3, 0.0, logu(rng, 1e-8, 1e-2, N)),
             SEKDEL=np.full(N, 5.0), ITYPE=np.where(rng.random(N) < 0.25, 2, 1).astype(np.int32), DELRW=rng.normal(0.0, 2e-3, N))
    a["VT"][300:] = logu(rng, 1.0, 1.0e6, N - 300)
    a["XW"][300:] = np.where(rng.random(N - 300) < 0.1, 0.0, logu(rng, 1e-12, 1e-1, N - 300))
    a["ITYPE"][300:] = 1
    k = 0
    for re in (10.0, 40.0, 100.0, 1000.0):               # both sides of every limit of the Stokes number, in each class of RE
        for ns in (1e-12, 0.1, 0.4, 10.0):
            tc, d = float(a["TC"][k]), 0.02
            vt = re * anu_cgs(tc) / (d * a["DENSA"][k] * 1e-3)
            for v in a:
                a[v][k + 1] = a[v][k]
            a["D"][k:k + 2], a["VT"][k:k + 2], a["ITYPE"][k:k + 2], a["DELRW"][k:k + 2] = d, vt, 1, 1e-3
            a["XW"][k:k + 2] = straddle(lambda x: stokes(x, d, float(vt), tc), 1e-30, 1e3, ns)
            k += 2
    for re in (20.0, 65.0, 200.0, 6000.0, 20000.0):      # both sides of every limit of RE
        tc, d, densa = float(a["TC"][k]), 0.02, float(a["DENSA"][k])
        for v in a:
            a[v][k + 1] = a[v][k]
        a["VT"][k:k + 2] = straddle(lambda v: reynolds(d, v, densa, tc), 1e-3, 1e6, re)
        a["D"][k:k + 2], a["ITYPE"][k:k + 2], a["DELRW"][k:k + 2] = d, 1, 1e-3
        a["XW"][k:k + 2] = 1e-3 if re > 200 else 3e-4
        k += 2
    for v, x in (("TC", T0), ("TC", 233.155), ("TS", T0 - 5.0), ("TS", T0 - 1e-6)):     # temperature limits
        for w in a:
            a[w][k:k + 3] = a[w][k]
        a["ITYPE"][k:k + 3], a["DELRW"][k:k + 3], a["XW"][k:k + 3], a["XI"][k:k + 3] = 1, 1e-3, 2e-3, 1e-3
        a[v][k:k + 3] = np.nextafter(x, 0.0), x, np.nextafter(x, 1e3)
        k += 3
    for i, (itype, xw, xi, delrw) in enumerate([(t, w, i, r) for t in (1, 2) for w in (0.0, 1e-3) for i in (0.0, 5e-4) for r in (-1e-3, 0.0, 1e-3)]):
        a["ITYPE"][k + i], a["XW"][k + i], a["XI"][k + i], a["DELRW"][k + i] = itype, xw, xi, delrw
    k += 24
    a["ITYPE"][k:k + 20], a["XW"][k:k + 20], a["D"][k:k + 20], a["VT"][k:k + 20] = 2, logu(rng, 1e-3, 3e-2, 20), 0.02, 25.0
    a["DENSE"][k:k + 20] = np.linspace(870.0, 900.0, 20)  # soaking up to 900 kg/m3
    k += 20
    # just above NS = 0.1 ICON's fits of the impact velocity are negative: the power of a negative number is NaN (a cold
    # stone), or the fit for a warm stone is used (A < -1.6; only reachable this way)
    for i, (re, fit) in enumerate(((40.0, (0.2927, 0.5085, -0.03453, -0.2184, 0.03595)), (100.0, (0.3272, 0.4907, -0.09452, -0.1906, 0.07105)),
                                   (1000.0, (0.356, 0.4738, -0.1233, -0.1618, 0.0807)))):
        s = slice(k + 4 * i, k + 4 * i + 4)
        tc, d, densa = 255.0, 0.02, 0.6
        vt = re * anu_cgs(tc) / (d * densa * 1e-3)
        xw = straddle(lambda x: stokes(x, d, vt, tc), 1e-30, 1e3, 0.112)[0]
        vimp = sum(c * math.log10(stokes(xw, d, vt, tc)) ** j for j, c in enumerate(fit)) * vt
        dc = math.pow(0.74 * xw / (PI * 1000.0 * 3.0e8), 0.33333333) * 1.0e6
        for v, x in dict(TC=tc, D=d, DENSA=densa, VT=vt, XW=xw, XI=0.0, ITYPE=1, DELRW=1e-3, FW=0.0).items():
            a[v][s] = x
        a["TS"][s] = 250.0, T0 + dc * vimp / 1.65, T0 + dc * vimp / 5.0, T0      # A of any size and sign, -1.65, -5, very large
    out["massagr"] = a
    # heat budget: ICON's own mass growth of the inputs above
    g = call("massagr", a)
    h = {v: a[v].copy() for v in ("TS", "FW", "TC", "DELRW", "DENSA", "SEKDEL", "ITYPE")}
    g["D"] = np.where(np.isfinite(g["D"]), g["D"], a["D"])
    h.update({v: g[v].copy() for v in ("D", "GM1", "GM", "DGM", "DGMW", "DGMI", "DI", "RE", "AE")})
    h.update(TSm1=np.minimum(h["TS"] + rng.normal(0.0, 1.0, N), T0), TSm2=np.minimum(h["TS"] + rng.normal(0.0, 1.0, N), T0))
    m = np.arange(N) % 5 == 0                            # small steps of the wet arm, so that FW is not always clipped
    h["ITYPE"][m], h["FW"][m] = 2, rng.random(m.sum())
    for v in ("DGM", "DGMW", "DGMI"):
        h[v][m] *= 1e-2
    h["AE"][m] *= 1e-2
    w = np.arange(N) % 25 == 1                           # nothing collected: back to dry growth, or stays at the limit
    h["ITYPE"][w], h["FW"][w] = 2, np.resize([0.0, 1e-6, np.nextafter(1e-6, 1.0), 1.0], w.sum())
    for v in ("DGM", "DGMW", "DGMI", "DELRW"):
        h[v][w] = 0.0
    h["TC"][w] = T0
    for v in ("TS", "TSm1", "TSm2", "TC"):               # a dry stone in air at the melting point: stays there, turns wet
        h[v][np.arange(N) % 25 == 2] = T0
    q = np.arange(N) % 25 == 2
    h["ITYPE"][q] = 1
    for v in ("DGM", "DGMW", "DGMI", "DELRW"):
        h[v][q] = 0.0
    h["DGMW"][q] = np.resize([0.0, 1e-9, 1e-7], q.sum())
    out["heatbud"] = h
    # shedding: also water fractions that no stone has (above 1, negative mass), the only way to the two limits
    a = dict(DENSE=rng.uniform(300.0, 900.0, N), GM=logu(rng, 2.0e-4, 1.0, N), FW=rng.random(N), CRIT=np.full(N, 2.0e-4))
    a["FW"][:20], a["GM"][:20] = rng.uniform(1.0, 1.4, 20), rng.uniform(2.5e-4, 4.5e-4, 20)
    a["FW"][20:30], a["GM"][20:30] = -2.0, -logu(rng, 1e-3, 1e-1, 10)
    keep = (1.0 - a["FW"]) * a["GM"] + a["CRIT"]         # mass after shedding
    a["DENSE"][keep < 0] *= -1.0                         # keeps the cube root real
    out["breakup"] = a
    # melting below the cloud
    a = dict(D=logu(rng, 1e-3, 0.25, N), TLAYER=rng.uniform(262.0, 308.0, N), PLAYER=rng.uniform(6.0e4, 1.0e5, N), RLAYER=logu(rng, 5e-4, 2.2e-2, N),
             LDEPTH=rng.uniform(-50.0, 4500.0, N), VT=rng.uniform(3.0, 60.0, N))
    a["D"][:3], a["LDEPTH"][3:6] = 0.0, 0.0
    qs = 0.622 * 611.0 * np.exp(17.27 * (a["TLAYER"] - T0) / (a["TLAYER"] - 35.85)) / a["PLAYER"]
    m = np.arange(N) % 2 == 0                            # near saturation the first guess is good and the iteration goes on
    a["RLAYER"][m] = (qs * rng.uniform(0.5, 1.02, N))[m]
    out["melt"] = a
    return out


# ------------------------------------------------------------------------------------------------ hailstone_driver
WDUR_MIN = 900.0                                          # mo_io_nml.f90:242 [s]
NAN = {"massagr": dict(D=[98, 102, 106, 434, 591], DENSE=[98, 102, 106, 434, 591])}     # the points where ICON gives NaN (RULES.md)
WDUR_MIN_2 = 1500.0                                       # every driver case also runs with this one [s]
QV, QC, QI, QS = 0, 1, 2, 4


def sounding(ncol, tsfc, lapse, wmax, base, top, lwc, iwc, wdur, zs=0.0, rh=0.8, ztop=20000.0, zw=8000.0, nlev=NLEV):
    """Moist column with one updraught; every argument is a scalar or one value per column."""
    p = {k: np.broadcast_to(np.asarray(v, float), (ncol,))[:, None] for k, v in dict(
        tsfc=tsfc, lapse=lapse, wmax=wmax, base=base, top=top, lwc=lwc, iwc=iwc, zs=zs, rh=rh, ztop=ztop, zw=zw).items()}
    z_ifc = p["zs"] + (p["ztop"] - p["zs"]) * np.linspace(1.0, 0.0, nlev + 1) ** 1.4
    z = 0.5 * (z_ifc[:, :-1] + z_ifc[:, 1:]) - p["zs"]     # above ground
    temp = np.maximum(p["tsfc"] - p["lapse"] * z, 200.0)
    dz = z_ifc[:, :-1] - z_ifc[:, 1:]
    psfc = 101325.0 * np.exp(-p["zs"][:, 0] / 8000.0)
    pres = np.empty_like(temp)
    pi = psfc
    for k in range(nlev - 1, -1, -1):
        fac = np.exp(-GRAV * dz[:, k] / (287.04 * temp[:, k]))
        pres[:, k], pi = pi * np.sqrt(fac), pi * fac
    qs = 0.622 * 611.2 * np.exp(17.67 * (temp - T0) / (temp - 29.65)) / pres
    tracer = np.full((ncol, nlev, 6), np.nan)            # rain and graupel are not read
    tracer[..., QV] = np.minimum(p["rh"] * qs, 0.022)
    cloud = (z >= p["base"]) & (z <= p["top"])
    shape = np.where(cloud, np.sin(math.pi * np.clip((z - p["base"]) / (p["top"] - p["base"]), 0, 1)) + 0.05, 0.0)
    cold = np.clip((T0 - temp) / 35.0, 0.0, 1.0)
    tracer[..., QC], tracer[..., QI], tracer[..., QS] = p["lwc"] * shape * (1 - cold), p["iwc"] * shape * cold, 0.5 * p["iwc"] * shape * cold
    zi = z_ifc - p["zs"]
    w = p["wmax"] * np.where(zi < 2 * p["zw"], np.sin(math.pi * np.clip(zi / (2 * p["zw"]), 0, 1)), 0.0)
    return dict(tracer=tracer, rho=pres / (287.04 * temp), w=w, temp=temp, pres=pres, z_ifc=z_ifc, topo=z_ifc[:, -1].copy(),
                wdur=np.broadcast_to(np.asarray(wdur, float), (ncol,)).copy(), dhail=np.zeros((ncol, 5)))


def columns():
    rng = np.random.default_rng(20261226)
    n = 60                                               # storms of every strength
    a = sounding(n, rng.uniform(288.0, 308.0, n), rng.uniform(5.5e-3, 8.0e-3, n), rng.uniform(5.0, 65.0, n), rng.uniform(300.0, 2500.0, n),
                 rng.uniform(8000.0, 14000.0, n), logu(rng, 1e-4, 6e-3, n), logu(rng, 1e-5, 3e-3, n), rng.uniform(901.0, 3500.0, n),
                 zs=np.where(rng.random(n) < 0.5, 0.0, rng.uniform(0.0, 1500.0, n)), rh=rng.uniform(0.6, 1.0, n), zw=rng.uniform(5000.0, 9000.0, n))
    a["temp"] += rng.normal(0.0, 0.15, a["temp"].shape)
    a["tracer"][..., QV] *= rng.uniform(0.97, 1.03, a["temp"].shape)
    a["w"][:, 1:-1] += rng.normal(0.0, 0.5, (n, NLEV - 1))
    a["tracer"][..., QS] *= rng.uniform(0.0, 4.0, a["temp"].shape)
    a["dhail"][40:] = np.where(rng.random((20, 5)) < 0.5, 0.0, rng.uniform(0.0, 60.0, (20, 5)))    # stored maxima
    yield "storm", a

    n = 34                                               # one regime per column; what each is for is listed in RULES.md
    a = sounding(n, 300.0, 6.5e-3, 40.0, 1000.0, 12000.0, 3e-3, 1e-3, 2400.0, rh=0.95)

    def put(i, **kw):
        base = dict(tsfc=300.0, lapse=6.5e-3, wmax=40.0, base=1000.0, top=12000.0, lwc=3e-3, iwc=1e-3, wdur=2400.0, rh=0.95)
        for k, v in sounding(1, **{**base, **kw}).items():
            a[k][i] = v[0]

    a["dhail"][1:6] = 7.0
    a["wdur"][:6] = WDUR_MIN, np.nextafter(WDUR_MIN, 1e4), 0.0, np.nextafter(2000.0, 0.0), 2000.0, np.nextafter(2000.0, 1e4)
    put(6, wmax=120.0, ztop=12000.0, top=11500.0, wdur=3600.0, lwc=1e-4)          # leaves through the model top
    put(7, wmax=90.0, ztop=11000.0, top=11000.0, wdur=3600.0, lwc=5e-4)
    put(8, wmax=90.0, lwc=6e-2, iwc=2e-2, wdur=3600.0, tsfc=308.0, base=300.0)    # diameters above 0.254 m
    put(9, wmax=70.0, lwc=0.12, iwc=5e-2, wdur=3600.0, tsfc=306.0, base=300.0)
    put(10, zs=3000.0, tsfc=290.0, base=300.0)                                    # high terrain
    put(11, zs=1500.0, tsfc=295.0, base=500.0)
    put(12, base=0.0, tsfc=303.0)                                                 # cloud down to the lowest level
    put(13, base=0.0, tsfc=276.0, wmax=15.0)
    put(14, base=0.0, tsfc=268.0, wmax=12.0)
    put(15, lwc=0.0, iwc=0.0)                                                     # no cloud at all
    put(16, lwc=0.0, iwc=0.0, rh=0.3)
    put(17, tsfc=272.0, lapse=6.0e-3, base=200.0, wmax=20.0)                      # cold: no melting level
    put(18, wmax=4.0, tsfc=307.0, lapse=7.5e-3, base=300.0, lwc=1e-4, iwc=0.0)    # weak updraught over a warm cloud: melts away
    put(19, wmax=2.0, tsfc=305.0, base=200.0, lwc=5e-5, iwc=0.0)
    put(20, rh=0.4)                                                               # cloud base drier than the levels above
    a["tracer"][20, :25, QC] = np.where(np.arange(25) % 2 == 0, 4e-3, 1e-5)       # sawtooth: a negative water profile is cut at 0
    put(21, wmax=0.0)
    put(22, wmax=-3.0)
    put(23, tsfc=250.0, base=500.0, wmax=15.0)                                    # the embryo temperature is met going up into a warm nose
    z = 0.5 * (a["z_ifc"][23, :-1] + a["z_ifc"][23, 1:])
    a["temp"][23] = np.where(z < 1500.0, 250.0 + 20.0 * z / 1500.0, np.maximum(270.0 - 6.5e-3 * (z - 1500.0), 200.0))
    for i, t in ((24, 242.155), (25, 235.155)):                                   # a level exactly at the freezing limits of the water profile
        a["temp"][i, np.argmin(np.abs(a["temp"][i] - t))] = t
    a["tracer"][26, :, QC] = 0.0                                                  # ice only
    a["tracer"][27, :, QI] = a["tracer"][27, :, QS] = 0.0                         # water only
    put(28, base=6500.0, top=12000.0, tsfc=300.0)                                 # cloud base above the lower embryo level
    a["topo"][29] = 6000.0                                                        # ground above the start level (inconsistent input): negative heights
    put(30, tsfc=318.0, lapse=5.5e-3, base=50.0, wmax=0.0, lwc=1e-7, iwc=0.0, rh=0.03)      # deep warm cloud, hardly any water to
    put(31, tsfc=318.0, lapse=6.0e-3, base=50.0, wmax=3.0, lwc=1e-7, iwc=0.0, rh=0.03)      # collect: the stone becomes water
    a["tracer"][32, :, QI] = 0.0                                                  # snow without cloud ice
    k = np.argmin(np.abs(a["temp"][33] - 265.155))                                # a level exactly at the embryo's temperature does not count,
    a["temp"][33, k], a["temp"][33, k - 1] = 265.155, 269.0                       # the search goes on and finds the crossing above it
    yield "regime", a

    n = 12                                               # another number of levels, smooth profiles
    yield "levels65", sounding(n, np.linspace(290.0, 306.0, n), 6.8e-3, np.linspace(15.0, 60.0, n), np.linspace(500.0, 1800.0, n), 12500.0, 2.5e-3, 1e-3,
                               np.linspace(1000.0, 3000.0, n), rh=0.85, nlev=65)

    # the embryo's temperature is not met in the column: ICON reads variables it never set (RULES.md, "Undefined reads")
    a = sounding(4, 300.0, 6.5e-3, 40.0, 1000.0, 12000.0, 3e-3, 1e-3, 2400.0, rh=0.95)
    a["temp"][0] = np.minimum(a["temp"][0], 262.0 - 6.5e-3 * (0.5 * (a["z_ifc"][0, :-1] + a["z_ifc"][0, 1:])) * 0.5)     # 265.155 K missing, 260.155 K present
    a["temp"][1] = np.minimum(a["temp"][1], 255.0)                                # both missing
    a["temp"][2, np.argmin(np.abs(a["temp"][2] - 265.155))] = 265.155             # met exactly at a level
    a["temp"][3, np.argmin(np.abs(a["temp"][3] - 260.155))] = 260.155
    yield "undefined", a


# embryos of the case "undefined" (column, embryo from 1): without a start level, and those whose diameter depends on memory
UNSET = [(0, 1), (0, 2), (1, 1), (1, 2), (1, 3), (1, 4), (1, 5), (2, 1), (2, 2), (3, 3), (3, 4), (3, 5)]
MOVES = [(2, 1), (2, 2), (3, 3), (3, 4), (3, 5)]
TRACED = dict(storm=[0, 7, 41], levels65=[4], regime=[8, 12, 18, 23, 30])  # columns whose every time step is banked
