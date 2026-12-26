"""Fixture inputs of the NWP diagnosis oracle (vote Q9).  Seeded synthetic columns and designed edge columns.

Synthetic stress, not climate.  Only + - * /, sqrt, comparisons and the C library's exp / pow (``math``) are used, and
only uniform random draws, so the inputs do not depend on the processor (numpy's own exp / log / pow and float32 loops do).
Arrays [column, level], level 0 = model top; ``vct_a`` nominal half-level heights.

A case is a dict: entry (oracle_run name), arrays (every component the routine reads, or reads and writes), outs (pure
outputs, prefilled with NaN by the driver), cfg (configuration, on top of CONFIG), run (kstart_moist, ih_clch, ih_clcm,
p_sim_time, dt, turb, rad), nshift, lat."""
import math

import numpy as np

CONFIG = {  # every configuration variable the routines read, ICON namelist defaults where ICON has one
    "lcalib_clcov": 1, "max_calibfac_clcl": 4.0, "decorr_pole": 2000.0, "decorr_equator": 2000.0,
    "itune_gust_diag": 1, "tune_gustlim_fac": 0.0, "tune_gust_factor": 8.0, "tune_gustsso_lim": 100.0,
    "ff10m_interval": 600.0, "gstke_interval": 3600.0, "ldiagnose_tke": 0, "lflux_avg": 1, "islope_rad": 0,
    "itype_hzerocl": 1, "itype_satpres_coeffs": 1, "lenabled_ccov": 1, "lenabled_conv": 1, "inwp_convection": 1, "inwp_sso": 1, "is_les_phy": 0,
    "lcalc_extra_avg": 0, "out_freez_rain_prec": 0, "out_hpbl": 0, "out_ke_hail_s": 0, "out_kef_hail_max_s": 0,
    "out_tot_pr_max": 0, "prev_v10mavg_reset": 0.0, "prev_gstkeavg_reset": 0.0}
NLEV, TOP, EXPO, NCOL = 40, 30000.0, 1.8, 24
SLEV = (1, 6, 6)                 # iadv_slev of the three tracers with an integral; a fourth tracer has none
LAND = ((0.0, 0.0), (1.0, 0.0), (0.0, 0.4), (0.3, 0.0))   # (fr_land, fr_lake)
up, down = (lambda x: float(np.nextafter(x, np.inf))), (lambda x: float(np.nextafter(x, -np.inf)))
exp = np.vectorize(math.exp, otypes=[float])
powr = np.vectorize(math.pow, otypes=[float])


def run(kstart=1, ih_clch=1, ih_clcm=1, p_sim_time=7200.0, dt=300.0, turb=1, rad=1):
    return dict(kstart_moist=kstart, ih_clch=ih_clch, ih_clcm=ih_clcm, p_sim_time=p_sim_time, dt=dt, turb=turb, rad=rad)


def nominal(nlev=NLEV, top=TOP):
    return top * powr((nlev - np.arange(nlev + 1.0)) / nlev, EXPO)


def level_classes(vct, nshift=0):
    """ih_clch, ih_clcm by the rule of mo_nonhydrostatic_config.f90:158-173 (heights 7185.44 m and 1948.99 m)."""
    zf = 0.5 * (vct[nshift:-1] + vct[nshift + 1:])
    first = lambda h: int(np.argmax(zf < h)) + 1
    return first(7185.44), max(first(1948.99), first(7185.44) + 1)


def layered_cover(rng, n, L):
    """Up to four cloud layers per column on a clear or thin-haze background, cover in [0, 1]."""
    c = np.where(rng.random((n, 1)) < 0.3, 0.02 * rng.random((n, L)), 0.0)
    for i in range(n):
        for _ in range(int(rng.integers(0, 5))):
            k, d = int(rng.integers(2, L - 1)), int(rng.integers(1, 6))
            c[i, k:k + d] = np.minimum(1.0, rng.uniform(0.05, 1.1) * (1.0 - 0.3 * rng.random(c[i, k:k + d].shape)))
    c[-2:] = rng.random((2, L))
    return c


def columns(c, seed, n=NCOL, L=NLEV):
    """n columns of eight temperature types (see kind below) over terrain between -20 and 3000 m."""
    rng = np.random.default_rng(seed)
    U = lambda a, b, *s: rng.uniform(a, b, s or (n,))
    vct = nominal(L)
    h = np.where(np.arange(n) % 3 == 0, U(-20.0, 0.0), U(0.0, 3000.0))
    z_ifc = h[:, None] + vct[None, :] * ((TOP - h[:, None]) / TOP)
    z_mc, dz = 0.5 * (z_ifc[:, :-1] + z_ifc[:, 1:]), z_ifc[:, :-1] - z_ifc[:, 1:]
    agl = z_mc - h[:, None]
    # kind: 0 mid-latitude, 1 polar (no level above freezing), 2 warm nose over a frozen surface (two freezing levels),
    # 3 shallow and 4 deep dry mixed layer (dry convection, the deep one above the 3000 m cap), 5 moist marine,
    # 6 near freezing at the ground, 7 mid-latitude with noise
    kind = np.arange(n) % 8
    pick = lambda v: np.array(v)[kind]
    t0 = pick([292.0, 248.0, 266.0, 303.0, 310.0, 299.0, 273.4, 285.0]) + U(-3.0, 3.0) * (kind != 6)
    lapse = pick([6.5e-3, 6.0e-3, -8.0e-3, 9.85e-3, 9.85e-3, 6.0e-3, 5.0e-3, 6.5e-3])
    zi = pick([0.0, 0.0, 1300.0, 1500.0, 4500.0, 0.0, 0.0, 0.0])
    lz, zz = lapse[:, None], zi[:, None]
    T = np.where(agl < zz, t0[:, None] - lz * agl, t0[:, None] - lz * zz - 6.4e-3 * (agl - zz) + 2.0 * (zz > 0) * (kind > 2)[:, None])
    T = np.maximum(T + np.where(kind[:, None] == 7, U(-1.5, 1.5, n, L), U(-0.02, 0.02, n, L)), 208.0)
    wet = pick([0.6, 0.5, 0.8, 0.15, 0.1, 0.98, 0.7, 0.6])
    qv = np.maximum(wet[:, None] * 0.0195 * exp(0.065 * (T - 298.0)) * exp(-np.minimum(agl, 20000.0) / 12000.0), 2e-6)
    Tv = T * (1.0 + c["vtmpc1"] * qv)
    p_ifc = np.empty((n, L + 1))
    p_ifc[:, L] = 101325.0 * exp(-h / 8000.0)
    for k in range(L - 1, -1, -1):
        p_ifc[:, k] = p_ifc[:, k + 1] * exp(-c["grav"] * dz[:, k] / (c["rd"] * Tv[:, k]))
    p = 0.5 * (p_ifc[:, :-1] + p_ifc[:, 1:])
    theta_v = Tv * powr(1.0e5 / p, c["rd"] / c["cpd"])
    shear = 1.0 - exp(-agl / 800.0)
    u = U(-15.0, 25.0)[:, None] * shear + U(-1.0, 1.0, n, L)
    v = U(-15.0, 15.0)[:, None] * shear + U(-1.0, 1.0, n, L)
    pr = p / p[:, -1:]
    pick_lev = lambda r: np.maximum((pr < r).sum(axis=1) + 1, 2).astype(np.int32)       # first level with p / p_s >= r
    clc = layered_cover(rng, n, L)
    return dict(vct_a=vct, topography_c=h, z_ifc=z_ifc, z_mc=z_mc, ddqz_z_full=dz, temp=T, tempv=Tv, pres=p, pres_ifc=p_ifc,
                dpres_mc=p_ifc[:, 1:] - p_ifc[:, :-1], rho=p / (c["rd"] * Tv), theta_v=theta_v, qv=qv, u=u, v=v,
                clc=clc, k400=pick_lev(0.4), k800=pick_lev(0.8), rng=rng, kind=kind)


def _tracers(s, rng):
    n, L = s["qv"].shape
    q = np.stack([s["qv"], s["clc"] * 2e-4 * rng.random((n, L)), s["clc"] * 1e-4 * rng.random((n, L)), 1e-6 * rng.random((n, L))], axis=2)
    return q


MOIST_IN = ("vct_a", "z_mc", "ddqz_z_full", "rho", "clc", "k400", "k800")


def moist(c, s, nshift=0, deep=True, **cfg):
    """calc_moist_integrals on the state s."""
    rng, (n, L) = s["rng"], s["clc"].shape
    q = _tracers(s, rng)
    a = {k: s[k] for k in MOIST_IN}
    fr = np.array([LAND[i % 4] for i in range(n)])
    tot = q[:, :, :3] * rng.uniform(0.5, 1.5, (n, L, 3))
    zf = 0.5 * (s["vct_a"][nshift:-1] + s["vct_a"][nshift + 1:])
    fac = 1.0 + zf / 6.371e6
    a.update(tracer=q, tot_cld=tot, fr_land=fr[:, 0], fr_lake=fr[:, 1], deepatmo_vol_mc=fac * fac if deep else np.ones(L))
    outs = dict(clct=(n,), clch=(n,), clcm=(n,), clcl=(n,), tot_cld_vi=(n, 3), tracer_vi=(n, 4))
    if not cfg.get("lenabled_ccov", 1):
        outs = dict(tracer_vi=(n, 4))
    ihh, ihm = level_classes(s["vct_a"], nshift)
    return dict(entry="moist_integrals", arrays=a, outs=outs, cfg=cfg, nshift=nshift, lat=lat(rng, n), run=run(6, ihh, ihm))


def lat(rng, n):
    x = rng.uniform(-math.pi / 2, math.pi / 2, n)
    x[:4] = (0.0, math.pi / 2, -math.pi / 2, math.pi / 4)
    return x


EPS = 1.0e-7                     # eps_clc


def moist_edges():
    """20 levels, 500 m apart (levels 10 and 11 at the same height: z decrement 0), k400 = 6, k800 = 13.  One designed cover profile per
    column, each over sea / land / lake / part land."""
    L, prof = 20, []

    def add(**lev):
        x = np.full(L, float(lev.pop("bg", 0.0)))
        for k, v in lev.items():
            x[int(k[1:]) - 1] = v
        prof.append(x)
    add()                                                        # clear
    add(bg=1.0)                                                  # overcast everywhere
    add(l1=1.0)                                                  # cover only in the start level
    for v in (EPS, down(EPS), up(EPS), 1e-9, 0.02, 0.0625, 0.5, 1.0):
        add(l17=v)                                               # one low layer (calibration: factor arm / power arm)
        add(l9=v)                                                # one middle layer
        add(l4=v)                                                # one high layer
    add(l10=0.4, l11=0.4)                                        # same height, same cover: exp(0) = 1 against ratio 1 (tie)
    add(l10=0.2, l11=0.8)                                        # ratio 0.25 < exp: the ratio arm of alpha
    add(l10=0.8, l11=0.2)                                        # ratio 4 > exp
    add(l5=0.6, l6=0.6, l12=0.6, l13=0.6)                        # layers across the class boundaries k400 - 1, k800 - 1
    add(l3=0.05), add(l3=down(0.05)), add(l3=up(0.05))           # MAX(0.05, clct)
    add(bg=0.3)
    x = np.zeros(L)
    x[::2] = 0.7                                                 # alternating layers: random overlap
    prof.append(x)
    add(l19=0.9, l20=1.0, l8=1.0)
    prof = np.repeat(np.array(prof), 4, axis=0)
    n = len(prof)
    zi = 500.0 * (L - np.arange(L + 1.0))
    zf = 0.5 * (zi[:-1] + zi[1:])
    zf[10] = zf[9]
    one = np.ones((n, 1))
    fr = np.array([LAND[i % 4] for i in range(n)])
    q = np.zeros((n, L, 4))
    q[:, :, 0], q[:, :, 1] = 1e-3, prof * 1e-4
    a = dict(vct_a=zi, z_mc=one * zf, ddqz_z_full=np.full((n, L), 500.0), rho=np.full((n, L), 0.8), clc=prof,
             k400=np.full(n, 6, np.int32), k800=np.full(n, 13, np.int32), tracer=q, tot_cld=q[:, :, :3].copy(),
             fr_land=fr[:, 0], fr_lake=fr[:, 1], deepatmo_vol_mc=np.ones(L))
    return dict(entry="moist_integrals", arrays=a, cfg={}, nshift=0, lat=np.resize([0.0, 0.7, math.pi / 2, -math.pi / 2], n),
                outs=dict(clct=(n,), clch=(n,), clcm=(n,), clcl=(n,), tot_cld_vi=(n, 3), tracer_vi=(n, 4)), run=run(1, 6, 13))


def calcmod(s):
    n = len(s["clc"])
    return dict(entry="calcmod", arrays={k: s[k] for k in ("clc", "pres", "pres_ifc", "dpres_mc")}, cfg={}, nshift=0, lat=np.zeros(n),
                outs=dict(cldepth=(n,), clct_mod=(n,)), run=run())


def calcmod_edges():
    """Base of significant cloud (cover 0.5 and neighbours), interpolation with a cover step below 0.001, base pressure 200 and
    600 hPa and neighbours (lowest level cloudy: the base is the surface pressure), cloud depth 700 hPa and neighbours."""
    L, prof, ps, dp = 6, [], [], []

    def add(x, p_s=1.0e5, d=1.0e4):
        prof.append(np.array(x, float)), ps.append(p_s), dp.append(d)
    add([0.0] * 6)
    for v in (0.5, down(0.5), up(0.5), 1.0):
        add([0, 0, v, 0.1, 0, 0])
        add([0, v, v, 0.4, 0.2, 0])
    add([0, 0, 0.5, down(0.5), 0, 0])                            # step below 0.001: MAX(0.001, .)
    add([0, 0, up(0.5), 0.4995, 0, 0])
    add([0, 0, 0.501, 0.5 - 0.0005, 0, 0])
    add([0, 0.9, 0, 0.8, 0, 0])                                  # two decks: the lower one counts
    add([0.9, 0, 0, 0, 0, 0.3])                                  # high cloud only: base near the model top
    for p in (6.0e4, down(6.0e4), up(6.0e4), 2.0e4, down(2.0e4), up(2.0e4), 4.0e4, 9.0e4, 1.0e4):
        add([0, 0, 0, 0, 0, 0.7], p_s=p)
    for d in (1.4e4, down(1.4e4), up(1.4e4), 3.0e4):             # 5 levels of cover 1: depth 5 d / 7e4
        add([0, 1, 1, 1, 1, 1], d=d)
    n, ps = len(prof), np.array(ps)
    pi = ps[:, None] * (0.1 + 0.9 * np.arange(L + 1.0) / L)
    pi[:, L] = ps
    a = dict(clc=np.array(prof), pres_ifc=pi, pres=0.5 * (pi[:, :-1] + pi[:, 1:]), dpres_mc=np.array(dp)[:, None] * np.ones((n, L)))
    return dict(entry="calcmod", arrays=a, cfg={}, nshift=0, lat=np.zeros(n), outs=dict(cldepth=(n,), clct_mod=(n,)), run=run())


# --------------------------------------------------------------------------- nwp_diag_for_output
OUT_IN = ("vct_a", "z_ifc", "z_mc", "temp", "tempv", "pres", "pres_ifc", "dpres_mc", "theta_v", "u", "v", "topography_c", "clc",
          "ddqz_z_full", "rho")
SCRATCH = ("snowlmt", "cape_ml", "cin_ml")      # handed to the empty stubs of other port units


def output(s, moist_case=None, **cfg):
    """nwp_diag_for_output.  Without moist_case the call of calc_moist_integrals has nothing to do (cloud cover off, no tracer integral)."""
    rng, (n, L) = s["rng"], s["clc"].shape
    a = {k: s[k] for k in OUT_IN}
    a["tracer"] = s["qv"][:, :, None] if moist_case is None else moist_case["arrays"]["tracer"]
    a["deepatmo_vol_mc"] = np.ones(L)                            # calc_moist_integrals forms rho dz before it looks for a tracer
    mbas = rng.integers(L // 2, L + 2, n).astype(np.int32)
    mtop = np.maximum(mbas - rng.integers(0, 12, n), 1).astype(np.int32)
    a.update(locum=np.asarray(rng.random(n) < 0.7, np.int32), mbas_con=mbas, mtop_con=mtop, grad_topo=rng.uniform(-0.05, 0.05, (2, n)))
    a.update(s.get("override", {}))
    outs = {k: (n,) for k in ("cldepth", "clct_mod", "hzerocl", "drag_u_grid", "drag_v_grid") + SCRATCH}
    if cfg.get("lenabled_conv", 1):
        outs.update({k: (n,) for k in ("hbas_con", "htop_con", "pbas_con", "ptop_con", "htop_dc")})
    if cfg.get("out_hpbl", 0):
        outs["hpbl"] = (n,)
    ihh, ihm = s["classes"] if "classes" in s else level_classes(s["vct_a"])
    case = dict(entry="diag_for_output", arrays=a, outs=outs, cfg={"lenabled_ccov": 0, **cfg}, nshift=0, lat=np.zeros(n),
                run=run(s.get("kstart", 6), ihh, ihm))
    if moist_case is not None:
        a.update({k: v for k, v in moist_case["arrays"].items() if k not in a})
        outs.update(moist_case["outs"])
        case.update(cfg={**moist_case["cfg"], **cfg}, lat=moist_case["lat"])
    return case


def output_edges(c):
    """Designed columns on 12 integer-height levels.  Groups: convective depth (100 m and neighbours), freezing level (T = tmelt and
    neighbours, all warm, all cold), dry convection (buoyancy tie, saturation, cap 3000 m, convective base below the
    dry top, surface below and above sea level), bulk Richardson number (0.28 and neighbours, several crossings, subcritical top, calm)."""
    L, tm, gcp = 12, c["tmelt"], c["grav"] / c["cpd"]
    zi = np.array([6000.0, 4500, 3500, 2600, 1900, 1300, 900, 600, 400, 300, 200, 100, 0])
    zf = 0.5 * (zi[:-1] + zi[1:])
    P = []

    def add(T=None, tv=None, qv=0.0, h=0.0, locum=0, bas=9, top=9, th=None, u=5.0, z=None, dztop=None):
        T = np.full(L, 260.0) if T is None else np.asarray(T, float)
        P.append(dict(T=T, tv=T + 1.0 if tv is None else np.asarray(tv, float), qv=qv, h=h, locum=locum, bas=bas, top=top,
                      th=np.full(L, 300.0) if th is None else np.asarray(th, float), u=np.full(L, u) if np.isscalar(u) else np.asarray(u, float),
                      z=zf if z is None else np.asarray(z, float), dztop=dztop))
    # convective base and top: half-level heights 300 and 200 m differ by 100 m
    add(locum=1, bas=11, top=10), add(locum=1, bas=11, top=10, dztop=down(300.0)), add(locum=1, bas=11, top=10, dztop=up(300.0))
    add(locum=1, bas=9, top=9), add(locum=1, bas=12, top=3), add(locum=0, bas=12, top=3), add(locum=1, bas=13, top=2, h=-20.0)
    # freezing level
    warm = lambda k: np.where(np.arange(L) >= k, 280.0, 265.0)
    for v in (tm, down(tm), up(tm)):                             # T(level 7) at tmelt
        x = warm(7)
        x[6] = v
        add(T=x)
    add(T=np.full(L, 280.0)), add(T=np.full(L, 290.0), h=1500.0)                     # no level below freezing
    add(T=np.full(L, 272.0)), add(T=np.full(L, 272.0), h=2500.0), add(T=np.full(L, tm - 1e-3), h=1.0)      # no level above
    add(T=[250, 255, 262, 274, 271, 275, 276, 270, 272, 274, 276, 277])                # three crossings: the uppermost counts
    add(T=[tm, 260, 262, 264, 268, 270, 272, 274, 275, 276, 277, 278])                # warm start level is not a crossing
    add(T=[tm, 274, 275, 276, 277, 278, 279, 280, 281, 282, 283, 284])                # start level exactly at tmelt: T(k-1) < tmelt is false
    # dry convection
    base = 290.0
    par = np.empty(L)
    par[L - 1] = base + 0.25
    for k in range(L - 2, -1, -1):                              # ICON's own parcel temperature, step by step
        par[k] = par[k + 1] - gcp * (zf[k] - zf[k + 1])
    nz = lambda k, d: np.where(np.arange(L) >= k, par - 0.1, par + 1.0) + d
    col_T = lambda: np.where(np.arange(L) == L - 1, base, 280.0)
    for k in (11, 8, 4, 3):                                      # neutral up to level index k, stable above
        add(T=col_T(), tv=nz(k, 0.0)), add(T=col_T(), tv=nz(k, 0.0), h=-20.0)
    tie = nz(7, 0.0)
    tie[7] = par[7]                                              # buoyancy exactly 0 stops the parcel
    add(T=col_T(), tv=tie), add(T=col_T(), tv=nz(5, 0.0), qv=0.012), add(T=col_T(), tv=nz(0, 0.0), qv=0.02)
    def qsat(c3, c4, x, pp):                                     # Tetens curve with ICON's two coefficient sets, to place one input
        e = c["c1es"] * math.exp(c3 * (x - tm) / (x - c4))
        return c["rdv"] * e / (pp - c["o_m_rdv"] * e)
    p7 = 1.0e5 * 0.5 * (math.exp(-zi[7] / 8000.0) + math.exp(-zi[8] / 8000.0))
    q7 = 0.5 * (qsat(c["c3les"], c["c4les"], par[7], p7) + qsat(c["c3les_ifs"], c["c4les_ifs"], par[7], p7))
    add(T=col_T(), tv=nz(4, 0.0), qv=q7)                         # humidity between the two saturation curves at level index 7
    add(T=col_T(), tv=nz(4, 0.0), locum=1, bas=9, top=5)         # convective base 400 m caps the dry top
    add(T=col_T(), tv=nz(9, 0.0), locum=1, bas=5, top=3)         # convective base above the dry top
    add(T=col_T(), tv=nz(11, 9.0)), add(T=col_T(), tv=nz(11, 9.0), h=-20.0), add(T=col_T(), tv=nz(11, 9.0), h=700.0)
    # bulk Richardson number: theta_v(surface) = grav makes the first factor 1; (theta diff) (height diff) / u**2 = 7 / 25 = 0.28
    g = c["grav"]
    z7 = np.array([807.0, 407, 207, 107, 57, 37, 27, 17, 13, 12, 11, 10]) + 0.0
    for uu in (5.0, down(5.0), up(5.0)):
        x = np.full(L, g)
        x[:8] = g + 1.0                                          # height difference 7 m at level 8
        add(th=x, z=z7, u=uu)
    rng = np.random.default_rng(77)
    st = np.array([340.0, 330, 325, 320, 315, 312, 308, 305, 303, 301.5, 300.5, 300])
    add(th=st, u=8.0), add(th=st, u=0.0), add(th=st, u=np.where(np.arange(L) < 9, 30.0, 4.0))
    add(th=[330, 299, 298, 325, 299, 298, 312, 299, 298, 303, 299, 300], u=3.0)       # several crossings: the uppermost counts
    add(th=[299, 299, 298, 325, 299, 298, 312, 299, 298, 303, 299, 300], u=3.0)       # subcritical start level: height 0
    add(th=np.full(L, 300.0), u=6.0), add(th=st, u=60.0), add(th=[330] * 11 + [300], u=1e-4)
    return _soundings(P, zi, rng)


def _soundings(P, zi, rng):
    """The state of :func:`output` from designed columns: temperature, virtual temperature, humidity, terrain, theta_v, wind, heights."""
    n, L = len(P), len(zi) - 1
    get = lambda k: np.array([x[k] for x in P])
    h = get("h")
    z_ifc = zi[None, :] + h[:, None]
    for i, x in enumerate(P):
        if x["dztop"] is not None:
            z_ifc[i, 9] = x["dztop"]
    T, tv = get("T"), get("tv")
    p_ifc = 1.0e5 * exp(-z_ifc / 8000.0)
    s = dict(vct_a=zi, z_ifc=z_ifc, z_mc=get("z") + h[:, None], temp=T, tempv=tv, pres_ifc=p_ifc, pres=0.5 * (p_ifc[:, :-1] + p_ifc[:, 1:]),
             dpres_mc=p_ifc[:, 1:] - p_ifc[:, :-1], ddqz_z_full=z_ifc[:, :-1] - z_ifc[:, 1:], rho=np.ones((n, L)), theta_v=get("th"), u=get("u"), v=np.zeros((n, L)), topography_c=h,
             clc=0.3 * rng.random((n, L)), qv=get("qv")[:, None] * np.ones((n, L)), rng=rng, classes=(2, 4), kstart=1)
    s["override"] = dict(locum=get("locum").astype(np.int32), mbas_con=get("bas").astype(np.int32), mtop_con=get("top").astype(np.int32))
    return s


# --------------------------------------------------------------------------- running averages
GUST_STATE = ("u_10m_a", "v_10m_a", "tcm_a", "dyn_gust")


def gust_edges():
    """One column per arm: mountain mask 0.25 and neighbours, 1 and neighbours, SSO envelope top at and above the lowest level, 10 m
    speed 15, 30 and 0 m/s (sums of squares exact), water fraction 0, 0.4, 1, limit speed below and above the gust."""
    rows = []
    for m in (0.0, down(0.25), 0.25, up(0.25), 0.6, down(1.0), 1.0, 1.4):
        rows.append(dict(mask=m, ktop=8, u=18.0, v=24.0, fr=0.0, lim=40.0))                # 30 m/s
        rows.append(dict(mask=m, ktop=8, u=9.0, v=12.0, fr=1.0, lim=10.0))                 # 15 m/s, limit below the wind
    for kt in (10, 9, 2):                                       # ktop_envel = nlev, nlev - 1, 2
        rows.append(dict(mask=0.8, ktop=kt, u=6.0, v=-8.0, fr=0.4, lim=25.0))
    rows += [dict(mask=0.0, ktop=10, u=0.0, v=0.0, fr=0.0, lim=5.0), dict(mask=1.0, ktop=10, u=60.0, v=30.0, fr=0.0, lim=90.0),
             dict(mask=1.0, ktop=3, u=22.0, v=0.0, fr=0.0, lim=100.0)]
    rows += [dict(mask=1.0, ktop=10, u=w, v=0.0, fr=0.0, lim=400.0) for w in (90.0, 180.0)]    # base gust above 100 and 200 m/s
    g = lambda k: np.array([r[k] for r in rows], float)
    n, L = len(rows), 10
    rng = np.random.default_rng(5)
    u, v = g("u")[:, None] * 1.4 + rng.uniform(-3.0, 3.0, (n, L)), g("v")[:, None] * 1.4 + rng.uniform(-3.0, 3.0, (n, L))
    u[-5], v[-5] = 0.0, 0.0
    return dict(u=u, v=v, u_10m=g("u"), v_10m=g("v"), tcm=np.resize([1e-4, 2e-3, 1e-2, 5e-4], n), ktop_envel=g("ktop").astype(np.int32),
                mask_mtnpoints_g=g("mask"), lc_frac_t=g("fr")[:, None], gust_lim=g("lim"), rng=rng)


def gusts(a, state, p_sim_time, dt, **cfg):
    n = len(a["u_10m"])
    x = {k: v for k, v in a.items() if k != "rng"}
    x.update(state)
    return dict(entry="filtered_gusts", arrays=x, outs={k: (n,) for k in GUST_STATE if k not in state}, nshift=0, lat=np.zeros(n),
                writes=GUST_STATE, cfg={"itune_gust_diag": 4, **cfg}, run=run(p_sim_time=p_sim_time, dt=dt))


TKE_STATE = ("pop_mean", "pop_var", "sgs_tke", "avg_edr", "gs_tke")


def tke_winds(seed, n=12, L=16):
    rng = np.random.default_rng(seed)
    return dict(u=rng.uniform(-20.0, 20.0, (n, L)), v=rng.uniform(-20.0, 20.0, (n, L)), w=rng.uniform(-3.0, 3.0, (n, L + 1)),
                tke=rng.uniform(1e-4, 3.0, (n, L + 1)), edr=rng.uniform(1e-7, 1e-2, (n, L + 1)))


def gs_tke(winds, state, p_sim_time, dt, **cfg):
    n = len(winds["u"])
    return dict(entry="gs_tke", arrays={**winds, **state}, outs={}, writes=TKE_STATE, nshift=0, lat=np.zeros(n), cfg=cfg,
                run=run(p_sim_time=p_sim_time, dt=dt))


# --------------------------------------------------------------------------- nwp_statistics
W = str.split
INST_TURB = dict(alhfl_s="lhfl_s", alhfl_bs="lhfl_bs", ashfl_s="shfl_s", aqhfl_s="qhfl_s", aumfl_s="umfl_s", avmfl_s="vmfl_s")
INST_EXTRA = dict(astr_u_sso="str_u_sso", astr_v_sso="str_v_sso", adrag_u_grid="drag_u_grid", adrag_v_grid="drag_v_grid")
INST_RAD = dict(swflxsfc_a="swflxsfc", swflxclrsfc_a="swflxclr_sfc", asodifd_s="swflx_dn_sfc_diff", asodifu_s="swflx_up_sfc",
                lwflxsfc_a="lwflxsfc", lwflxclrsfc_a="lwflxclr_sfc", athu_s="lwflx_up_sfc", swflxtoa_a="swflxtoa", asod_t="flxdwswtoa",
                aswflx_par_sfc="swflx_par_sfc", lwflxtoa_a=None)      # lwflxtoa_a averages lwflxall(level 1)
INST_SLOPE = dict(swflxsfc_a_os="swflxsfc_os", swflxsfc_a_tan_os="swflxsfc_tan_os", asodifu_s_os="swflx_up_sfc_os",
                  asodifu_s_tan_os="swflx_up_sfc_tan_os", aswflx_par_sfc_tan_os="swflx_par_sfc_tan_os")
DERIVED = W("athd_s asou_t asodird_s asod_s")
DERIVED_SLOPE = W("asodird_s_os asodird_s_tan_os asod_s_os asod_s_tan_os")
PRECIP = W("prec_gsp_rate rain_con_rate_corr snow_con_rate_corr prec_gsp prec_con prec_gsp_d prec_con_d dyn_gust con_gust t_2m")
MAGNITUDE = dict(qhfl_s=(-3e-4, 1e-5), umfl_s=(-0.5, 0.5), vmfl_s=(-0.5, 0.5), str_u_sso=(-0.3, 0.3), str_v_sso=(-0.3, 0.3),
                 drag_u_grid=(-5e3, 5e3), drag_v_grid=(-5e3, 5e3), prec_gsp_rate=(0.0, 3e-3), rain_con_rate_corr=(0.0, 3e-3),
                 snow_con_rate_corr=(0.0, 1e-3), rain_gsp_rate=(0.0, 3e-3), prec_gsp=(0.0, 30.0), prec_con=(0.0, 20.0), prec_gsp_d=(0.0, 30.0),
                 prec_con_d=(0.0, 20.0), dyn_gust=(0.0, 35.0), con_gust=(0.0, 12.0), kef_hail_s=(0.0, 2.0), lwflxsfc=(-150.0, 10.0),
                 lwflxclr_sfc=(-180.0, 0.0), swflxtoa=(0.0, 1000.0), flxdwswtoa=(1000.0, 1360.0), t_2m=(268.0, 278.0), t_s=(268.0, 278.0),
                 t_g=(268.0, 278.0), t_tilemax_inst_2m=(270.0, 281.0), t_tilemin_inst_2m=(262.0, 276.0))


def stat_inputs(c, seed, n=48):
    """All instantaneous fields, and all accumulated ones as if halfway through a forecast.  Columns 0-15 are designed."""
    rng = np.random.default_rng(seed)
    inst = [v for d in (INST_TURB, INST_EXTRA, INST_RAD, INST_SLOPE) for v in d.values() if v]
    a = {k: rng.uniform(*MAGNITUDE.get(k, (0.0, 600.0)), n) for k in inst + PRECIP + W("rain_gsp_rate kef_hail_s t_s t_g t_tilemax_inst_2m "
                                                                                      "t_tilemin_inst_2m")}
    a["lwflxall"] = rng.uniform(-300.0, -100.0, (n, 3))
    for d in (INST_TURB, INST_EXTRA, INST_RAD, INST_SLOPE):
        for avg, k in d.items():
            a[avg] = (a[k] if k else a["lwflxall"][:, 0]) * rng.uniform(0.6, 1.4, n)
    a.update(gust10=rng.uniform(5.0, 40.0, n), tmax_2m=rng.uniform(272.0, 283.0, n), tmin_2m=rng.uniform(260.0, 274.0, n),
             tot_pr_max=rng.uniform(0.0, 6e-3, n), kef_hail_max_s=rng.uniform(0.0, 2.0, n), ke_hail_s=rng.uniform(0.0, 500.0, n),
             freez_rain_prec=rng.uniform(0.0, 3.0, n))
    tm = c["tmelt"]
    t05 = tm - 0.5                                               # ICON's Tm05
    t2, ts, tg = a["t_2m"], a["t_s"], a["t_g"]
    warm = tm + 2.0
    for i, (x, y, z) in enumerate(((t05, warm, warm), (down(t05), warm, warm), (up(t05), warm, warm), (warm, t05, warm), (warm, down(t05), warm),
                                   (warm, warm, t05), (warm, warm, down(t05)), (tm, warm, tm), (up(tm), warm, tm), (tm, warm, up(tm)))):
        t2[i], ts[i], tg[i] = x, y, z
    a["gust10"][10] = a["dyn_gust"][10] + a["con_gust"][10]      # ties of the running extremes
    a["tmax_2m"][10], a["tmin_2m"][10] = a["t_tilemax_inst_2m"][10], a["t_tilemin_inst_2m"][10]
    a["tot_pr_max"][10] = (a["prec_gsp_rate"][10] + a["rain_con_rate_corr"][10]) + a["snow_con_rate_corr"][10]
    a["kef_hail_max_s"][10] = a["kef_hail_s"][10]
    for sfc, dif, upw, i, vals in ((s, "asodifd_s", u, i, v) for s, u in (("swflxsfc_a", "asodifu_s"), ("swflxsfc_a_os", "asodifu_s_os"),
                                                                          ("swflxsfc_a_tan_os", "asodifu_s_tan_os"))
                                   for i, v in ((11, (100.0, 180.0, 30.0)), (12, (0.0, 0.0, 0.0)), (13, (-0.0, 0.0, -0.0)), (14, (64.0, 80.0, 16.0)))):
        for name, val in zip((sfc, dif, upw), vals):              # direct flux negative (clipped), +0, -0, exact 0
            a[name][i] = val
            a[{**INST_RAD, **INST_SLOPE}[name]][i] = val
    a["dyn_gust"][15], a["con_gust"][15], a["gust10"][15] = 0.0, 0.0, 0.0      # calm
    return a


def statistics(a, p_sim_time=7200.0, dt=300.0, turb=1, rad=1, **cfg):
    """The arrays the routine reads for these switches, and the ones it may write (writes)."""
    n = len(a["t_2m"])
    on = lambda k: cfg.get(k, CONFIG[k])
    start = p_sim_time <= 1.0e-6                                 # ICON's own test, :279
    use = set(PRECIP + W("gust10 tmax_2m tmin_2m"))
    outs, writes = {"tot_prec_rate"}, {"gust10"} | (set(W("tmax_2m tmin_2m")) if start or turb else set())
    if on("out_tot_pr_max"):
        writes |= {"tot_pr_max"}
    if on("out_kef_hail_max_s"):
        use, writes = use | {"kef_hail_s"}, writes | {"kef_hail_max_s"}
    if not start:
        outs |= set(W("tot_prec tot_prec_d tot_prec_rate_avg prec_gsp_rate_avg prec_con_rate_avg"))
        if on("out_ke_hail_s"):
            use, writes = use | {"kef_hail_s"}, writes | {"ke_hail_s"}
        if on("out_freez_rain_prec"):
            use, writes = use | {"rain_gsp_rate", "t_s", "t_g"}, writes | {"freez_rain_prec"}
        groups = []
        if turb:
            use |= {"t_tilemax_inst_2m", "t_tilemin_inst_2m"}
            groups += [INST_TURB] + [INST_EXTRA] * bool(on("lcalc_extra_avg"))
        if rad:
            groups += [INST_RAD] + [INST_SLOPE] * bool(on("islope_rad"))
            outs |= set(DERIVED) | (set(DERIVED_SLOPE) if on("islope_rad") else set())
            use |= {"lwflxall"}
        for d in groups:
            writes |= set(d)
            use |= {v for v in d.values() if v}
    return dict(entry="statistics", arrays={k: a[k] for k in sorted(use | writes)}, outs={k: (n,) for k in sorted(outs)}, writes=sorted(writes), nshift=0,
                lat=np.zeros(n), cfg=cfg, run=run(p_sim_time=p_sim_time, dt=dt, turb=turb, rad=rad))


# --------------------------------------------------------------------------- columns inside the smoothing bands of the port (stage C, vote S11)
# Four columns per switch of the port's smooth default, placed inside the band of that switch and outside the bands of the others.
WIDTH_K, WIDTH = 0.1, 0.01                       # the port's default widths
ONE, TWO = (0.2, 0.4, 0.6, 0.8), (-0.35, -0.15, 0.15, 0.35)      # places in a one-sided band (0 .. 1) and in a two-sided one (-1/2 .. 1/2)


def near(b, q):
    """a with a - b = q WIDTH (a + b)."""
    return b * (1.0 + q * WIDTH) / (1.0 - q * WIDTH)


def solve(f, lo, hi):
    """x with f(x) = 0 by bisection, f(lo) > 0 > f(hi): to place an input, never an expected value."""
    for _ in range(60):
        x = 0.5 * (lo + hi)
        lo, hi = (x, hi) if f(x) > 0.0 else (lo, x)
    return x


def band_moist():
    """Cloud cover on 20 levels, 500 m apart: see the labels."""
    L, prof, land, label = 20, [], [], []

    def add(switch, over_land=0, **lev):
        x = np.zeros(L)
        for k, v in lev.items():
            x[int(k[1:]) - 1] = v
        prof.append(x), land.append(over_land), label.append(switch)
    power = lambda x: math.pow(x, 0.5 * (1.0 + x))
    apart = math.exp(-500.0 / 2000.0)                            # overlap of neighbours above 3000 m
    for q in TWO:
        add("layer_floor", l9=0.3e-7, l10=near(EPS, q))          # MAX(1e-7, clc)
        add("sum_floor", l17=near(EPS, q))                       # MAX(1e-7, sum of the three); LOG(MAX(1e-7, cover)) is in its band too
        add("calib_low", 1, l17=solve(lambda x: power(x) - near(4.0 * x, q), 0.03, 0.09))
        add("calib_mid", 1, l9=solve(lambda x: power(x) - near(3.0 * x, q), 0.05, 0.15))
        add("root_floor", 1, l17=near(0.05, q))                  # MAX(0.05, clct)
    for p in ONE:
        add("overlap_min", l9=0.6 * near(apart, -p), l10=0.6)    # ratio of the covers just below the decorrelation
        add("layer_larger", l9=0.6, l10=near(0.6, p))            # MAX(clc, cover above)
        # calibration factor just below SQRT(1 / clct)
        add("total_root", 1, l17=0.5, l9=solve(lambda m: near(1.0 / math.sqrt(0.5 + 0.5 * m), -p) - (power(0.5) + 3.0 * m) / (0.5 + m), 0.04, 0.08))
    n, prof, land = len(prof), np.array(prof), np.array(land, float)
    zi = 500.0 * (L - np.arange(L + 1.0))
    q = np.zeros((n, L, 4))
    q[:, :, 0], q[:, :, 1] = 1e-3, prof * 1e-4
    a = dict(vct_a=zi, z_mc=np.ones((n, 1)) * 0.5 * (zi[:-1] + zi[1:]), ddqz_z_full=np.full((n, L), 500.0), rho=np.full((n, L), 0.8), clc=prof,
             k400=np.full(n, 6, np.int32), k800=np.full(n, 13, np.int32), tracer=q, tot_cld=q[:, :, :3].copy(), fr_land=land, fr_lake=np.zeros(n),
             deepatmo_vol_mc=np.ones(L))
    return dict(entry="moist_integrals", arrays=a, cfg={}, nshift=0, lat=np.zeros(n), switch=label,
                outs=dict(clct=(n,), clch=(n,), clcm=(n,), clcl=(n,), tot_cld_vi=(n, 3), tracer_vi=(n, 4)), run=run(1, 6, 13))


def band_calcmod():
    """Six levels; middle pressures 175, 325, 475, 625, 775, 925 hPa where the surface has 1000 hPa."""
    L, prof, ps, dp, label = 6, [], [], [], []

    def add(switch, x, p_s=1.0e5, d=1.0e3):
        prof.append(np.array(x, float)), ps.append(p_s), dp.append(d), label.append(switch)
    for p in ONE:
        dense = 0.5 - p * WIDTH
        add("cover_alone", [0, 0, dense, 0, 0, 0])               # the only cloud: against no base at all
        add("cover_low_deck", [0, 0.8, 0.2, dense, 0.1, 0])      # against a deck further up
        add("cover_deck_edge", [0, 0.8, dense, 0.1, 0, 0])       # the level right under a deck
        add("cover_pair", [0, 0, 0.502, 0.5 - 0.8 * p * WIDTH, 0, 0])      # cover step smaller than the band
        add("taper", [0, 0, 0, 0, 0, 0.7], p_s=6.0e4 - 4.0e4 * math.acos(p * WIDTH) / (0.5 * math.pi))
        add("column_larger", [0, 0.6, 0, near(0.6, p), 0, 0])
    for q in TWO:
        add("depth_cap", [0, 1, 1, 1, 1, 1], d=1.4e4 * near(1.0, q))
        add("step_floor", [0, 0, 0.5004, 0.5004 - near(0.001, q), 0, 0])   # MAX(0.001, step): seen alone, covered by the band of cover 0.5 otherwise
    n, ps = len(prof), np.array(ps)
    pi = ps[:, None] * (0.1 + 0.9 * np.arange(L + 1.0) / L)
    pi[:, L] = ps
    a = dict(clc=np.array(prof), pres_ifc=pi, pres=0.5 * (pi[:, :-1] + pi[:, 1:]), dpres_mc=np.array(dp)[:, None] * np.ones((n, L)))
    return dict(entry="calcmod", arrays=a, cfg={}, nshift=0, lat=np.zeros(n), switch=label, outs=dict(cldepth=(n,), clct_mod=(n,)), run=run())


def band_output(c):
    """The 12 levels of :func:`output_edges`: dry convection, 0 C level, bulk Richardson number."""
    L, tm, g, P, label = 12, c["tmelt"], c["grav"], [], []
    zi = np.array([6000.0, 4500, 3500, 2600, 1900, 1300, 900, 600, 400, 300, 200, 100, 0])
    zf, lev = 0.5 * (zi[:-1] + zi[1:]), np.arange(L)

    def add(switch, T=None, tv=None, qv=0.0, h=0.0, th=None, u=5.0, z=None):
        T = np.full(L, 260.0) if T is None else np.asarray(T, float)
        label.append(switch)
        P.append(dict(T=T, tv=T + 1.0 if tv is None else tv, qv=qv, h=h, locum=0, bas=9, top=9, th=np.full(L, 300.0) if th is None else th,
                      u=np.full(L, u), z=zf if z is None else z, dztop=None))
    par = np.empty(L)
    par[L - 1] = 290.25
    for k in range(L - 2, -1, -1):
        par[k] = par[k + 1] - g / c["cpd"] * (zf[k] - zf[k + 1])
    col_T = np.where(lev == L - 1, 290.0, 280.0)
    e7 = c["c1es"] * math.exp(c["c3les"] * (par[7] - tm) / (par[7] - c["c4les"]))
    q7 = c["rdv"] * e7 / (1.0e5 * 0.5 * (math.exp(-zi[7] / 8000.0) + math.exp(-zi[8] / 8000.0)) - c["o_m_rdv"] * e7)
    low = np.array([807.0, 407, 207, 107, 57, 37, 27, 17, 13, 12, 11, 10])       # heights for the Richardson number: theta_v(surface) = grav
    warm = np.array([274.0, 275, 276, 277, 278, 279, 280, 281])
    for p in ONE:
        for name, k in (("buoyancy_first", 10), ("buoyancy", 7)):                # buoyant by a part of the band at level index k, stable above
            tv = np.where(lev > k, par - 0.3, par + 1.0)
            tv[k] = par[k] - p * WIDTH_K
            add(name, T=col_T, tv=tv, h=-20.0 if k == 10 else 0.0)               # "no dry convection" is the surface height below sea level
        add("saturation", T=col_T, tv=np.where(lev >= 3, par - 0.3, par + 1.0), qv=q7 * (1.0 - p * WIDTH) / (1.0 + p * WIDTH))
        cool = tm - p * WIDTH_K                                                  # nearly 0 C
        add("zero_nose", T=[250, 255, 260, cool, 268, 271, *warm[1:7]])          # a second, lower crossing
        add("zero_node", T=[250, 255, 260, 265, cool, *warm[1:]])                # the crossing moves on to the next layer
        add("zero_none", T=[250, 252, 254, 256, 258, 260, 262, 264, 266, 268, 270, cool], h=700.0)       # no crossing in ICON
        add("zero_flat", T=[250, 255, 260, 265, tm - 0.03, tm - 0.03 - 0.5 * p * WIDTH_K, 270, *warm[3:]])       # two levels in the band, colder below
        add("zero_thin", T=[250, 255, 260, 265, tm - 0.5 * p * WIDTH_K, tm + 0.02, *warm[2:]])   # crossing thinner than the band
        add("extrapolated", T=np.full(L, tm + 1050.0 * c["dtdz_standardatm"] + p * WIDTH_K), h=1000.0)     # 0 C level p 15 m above sea level
        ri = near(0.28, p)
        th = np.where(lev < 8, g + 1.0, g)
        add("richardson", th=th, z=low, u=math.sqrt(7.0 / ri))                   # Ri = ri 7 m above the lowest level
        x = th.copy()
        x[0] = g + ri * 4.5 * 4.5 / 797.0
        add("richardson_start", th=x, z=low, u=4.5)                              # Ri = ri at the start level
    for q in TWO:
        th = np.where(lev < 7, g + 1.0, g)
        th[7] = g + near(0.28, 0.5) * 1.0e-6 / 7.0
        add("wind_floor", th=th, z=low, u=math.sqrt(near(1.0e-6, q)))            # MAX(1e-6, wind**2), with Ri in the middle of its band
    return {**_soundings(P, zi, np.random.default_rng(78)), "switch": label}


def band_gusts(gust=None):
    """The limit of the filtered gust on mountain points, where the average is the wind of the lowest level.  ``gust``: gust of the same columns without the limit, to place the last switch."""
    fac, rows = 0.25, []
    for p in ONE:
        rows.append(("ramp_zero", 30.0 * (1.0 - p * WIDTH) / (1.0 + p * WIDTH), 40.0))
    for q in TWO:
        rows.append(("ramp_one", 30.0 - 15.0 * near(1.0, q), 25.0))
    for q in TWO:
        lim = 0.0 if gust is None else 22.0 + (near(gust[len(rows)], q) - 22.0) / (fac + 0.5 * 8.0 / 15.0)
        rows.append(("limit_min", 22.0, lim))
    label, ff, lim = zip(*rows)
    n, L, ff = len(rows), 10, np.array(ff)
    a = dict(u=ff[:, None] * np.ones((n, L)), v=np.zeros((n, L)), u_10m=ff, v_10m=np.zeros(n), tcm=np.full(n, 1e-2),
             ktop_envel=np.full(n, L, np.int32), mask_mtnpoints_g=np.ones(n), lc_frac_t=np.zeros((n, 1)), gust_lim=np.array(lim))
    a["u"][:, 1:-1] += 3.0
    return {**gusts(a, {k: np.zeros(n) for k in GUST_STATE}, 600.0, 600.0, tune_gustlim_fac=0.0 if gust is None else fac), "switch": list(label)}


def band_statistics(c, **cfg):
    """Running extremes, freezing rain and direct shortwave; averages equal to the instantaneous fields."""
    tm, rows = c["tmelt"], []
    for p in ONE:
        rows += [("gust10", dict(gust10=15.0 * (1.0 - p * WIDTH) / (1.0 + p * WIDTH))), ("tot_pr_max", dict(tot_pr_max=1e-3 / near(1.0, p))),
                 ("kef_hail_max_s", dict(kef_hail_max_s=1.0 / near(1.0, p))), ("tmax_2m", dict(tmax_2m=280.0 - p * WIDTH_K)),
                 ("tmin_2m", dict(tmin_2m=270.0 + p * WIDTH_K)), ("rain_t_2m", dict(t_2m=tm - 0.5 - p * WIDTH_K)),
                 ("rain_t_g", dict(t_g=tm - 0.5 - p * WIDTH_K)), ("rain_t_s", dict(t_s=tm - 0.5 - p * WIDTH_K)),
                 ("frost_t_2m", dict(t_2m=tm + p * WIDTH_K, t_g=tm - 0.2)), ("frost_t_g", dict(t_g=tm + p * WIDTH_K, t_2m=tm - 0.2))]
        x = 0.99 * p                                             # net = 50 + x, diffuse down 80, diffuse up 30: direct = x, norm 99
        rows += [(f"direct{s}", {f"swflxsfc_a{s}": 50.0 + x}) for s in ("", "_os", "_tan_os")]
    n = len(rows)
    a = stat_inputs(c, 43, n)
    calm = dict(dyn_gust=10.0, con_gust=5.0, gust10=5.0, prec_gsp_rate=5e-4, rain_con_rate_corr=3e-4, snow_con_rate_corr=2e-4, rain_gsp_rate=4e-4,
                tot_pr_max=0.0, kef_hail_s=1.0, kef_hail_max_s=0.0, t_tilemax_inst_2m=280.0, tmax_2m=290.0, t_tilemin_inst_2m=270.0, tmin_2m=250.0,
                t_2m=tm + 2.0, t_g=tm + 2.0, t_s=tm + 2.0, asodifd_s=80.0, asodifu_s=30.0, asodifu_s_os=30.0, asodifu_s_tan_os=30.0,
                swflxsfc_a=100.0, swflxsfc_a_os=100.0, swflxsfc_a_tan_os=100.0)
    for k, v in calm.items():
        a[k] = np.full(n, v)
    for i, (_, change) in enumerate(rows):
        for k, v in change.items():
            a[k][i] = v
    for avg, k in {**INST_RAD, **INST_SLOPE}.items():
        if avg in calm:
            a[k] = a[avg].copy()
    return {**statistics(a, **cfg), "switch": [x for x, _ in rows]}
