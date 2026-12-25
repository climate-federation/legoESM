"""Fixture inputs of the wind, thermodynamic and convection diagnostics oracle (RULES.md "Fixture design").

Every case is one common state (one row per column, level index 0 = model top) on which EVERY routine runs, plus the
settings of the calls.  ``make(name, icon)`` returns a flat dict; ``icon`` (run_oracle.Icon) supplies ICON's constants
and its saturation vapour pressure, no value of theirs is typed here.  Level, column and parent numbers are ICON's own
1-based ones, counted inside the case.
"""
import numpy as np

FULL = ("z_mc", "ddqz_z_full", "rho", "exner", "theta_v", "temp", "pres", "u", "v", "vor", "clc")
TRACER = ("qc", "qi", "qr", "qs", "qg", "qh", "qgl", "qhl")          # tracer positions 2..9; 1 (qv) is never read
TOT = ("tot_qv", "tot_qc", "tot_qi")                                 # grid scale + subgrid
LEVEL_IN = FULL + TRACER + TOT + ("z_ifc", "w")
COLUMN_REAL = ("cosmu0", "swflxsfc", "swflx_up_sfc", "swflx_dn_sfc_diff", "twater", "inc_uh_max", "inc_vorw_ctmax",
               "inc_w_ctmax", "inc_dursun", "inc_dursun_m", "inc_dursun_r", "inc_wdur")
COLUMN_INT = ("k950", "ktype", "mbas_con", "mtop_con", "inc_wup_mask", "neighbor_idx")
PARENT_IN = ("child_idx", "environ_idx", "area_norm")                # (parents, 4), (parents, nmax), (parents, nmax)
INPUTS = LEVEL_IN + COLUMN_REAL + COLUMN_INT + PARENT_IN + ("label",)

# ICON's own settings: mo_nwp_diagnosis.f90:2301-2492, mo_nwp_phy_state.f90:5535-5536, mo_pp_tasks.f90:1387-1423,
# mo_io_nml.f90:270-273; vote Q15
ICON_SETTINGS = dict(
    itype=1, kstart_moist=1, limited_area=0, omega_lev=(3, -2), dt_phy=20.0, zsct=1361.0, dtime=20.0,
    lpi=((2, 0), (4, 1), (7, 1)),                                    # (inwp_gscp, l2moment)
    ceiling=(1, 2), uh_layers=((0.0, 3000.0), (2000.0, 5000.0), (2000.0, 8000.0)),
    dursun=((1.0, 120.0, 0.01), (1.0, 200.0, 60.0)),                 # (tune_dursun_scaling, threshold, width)
    wshear_heights=(1000.0, 3000.0, 6000.0), lapserate=(500.0e2, 850.0e2),
    srh_heights=(1000.0, 3000.0), srh_layers=(6000.0, 250.0, 5750.0, 500.0),   # mean wind, low, up, thickness
    # (itune_vis_diag, lhave_graupel, icpl_rad_reff, icalc_reff)
    vis=((1, 1, 0, 0), (2, 1, 1, 100), (3, 1, 1, 100), (1, 0, 1, 100), (3, 0, 0, 0), (2, 1, 1, 101)))
INT_SET = ("itype", "kstart_moist", "limited_area", "omega_lev", "lpi", "ceiling", "vis")
SETTINGS = tuple(ICON_SETTINGS)

H950 = 540.3130233                    # height of 950 hPa in the standard atmosphere, mo_nwp_phy_init.f90:1353
CASES = ("soundings", "alt", "free_random", "thresholds", "calm_wind", "low_start", "smooth_bands")


def hydrostatic(icon, z_ifc, temp, rh, p_sfc):
    """Pressure and specific humidity from the surface up."""
    c, (ncol, nlev) = icon.c, temp.shape
    pres, qv, p_low = np.zeros((ncol, nlev)), np.zeros((ncol, nlev)), p_sfc.copy()
    for k in range(nlev - 1, -1, -1):
        dz, t = z_ifc[:, k] - z_ifc[:, k + 1], temp[:, k]
        p = p_low * np.exp(-0.5 * c["grav"] * dz / (c["rd"] * t))
        e = np.minimum(rh[:, k] * icon.esat(t), 0.5 * p)
        qv[:, k] = c["rdv"] * e / (p - c["o_m_rdv"] * e)
        p_up = p_low * np.exp(-c["grav"] * dz / (c["rd"] * t * (1.0 + c["vtmpc1"] * qv[:, k])))
        pres[:, k], p_low = np.sqrt(p_up * p_low), p_up
    return pres, qv


def finish(icon, f):
    """Derived fields: thickness, density, Exner pressure, virtual potential temperature, level near 950 hPa."""
    c = icon.c
    f["ddqz_z_full"] = f["z_ifc"][:, :-1] - f["z_ifc"][:, 1:]
    tv = f["temp"] * (1.0 + c["vtmpc1"] * f["tot_qv"])
    f["rho"] = f["pres"] / (c["rd"] * tv)
    f["exner"] = (f["pres"] / 1.0e5) ** (c["rd"] / c["cpd"])
    f["theta_v"] = tv / f["exner"]
    hag = f["z_mc"] - f["z_ifc"][:, -1:]
    nlev = hag.shape[1]
    low = hag < H950
    f["k950"] = np.maximum(np.where(low.any(axis=1), low.argmax(axis=1) + 1, nlev), 2).astype(np.int32)
    return f


def bump(agl, centre, width):
    return np.exp(-((agl - centre) / width) ** 2)


def random_state(icon, seed, ncol, nlev, ztop, wide=False):
    r = np.random.default_rng(seed)

    def U(a, b, *shape):
        return r.uniform(a, b, shape or (ncol, 1))

    def pick(*values):
        return r.choice(values, size=(ncol, 1))

    f = {}
    zs = np.where(U(0, 1) < 0.4, 0.0, U(0.0, 4500.0 if wide else 3500.0))
    s = (np.arange(nlev, -1, -1) / nlev) ** 1.6
    f["z_ifc"] = zs + (ztop - zs) * s
    f["z_mc"] = 0.5 * (f["z_ifc"][:, 1:] + f["z_ifc"][:, :-1])
    agl, agl_ifc = f["z_mc"] - zs, f["z_ifc"] - zs
    # temperature: lapse rate, tropopause, a warm or cold surface layer, an elevated inversion
    zi = U(250.0, 2800.0)
    t = (U(225.0, 315.0) if wide else U(250.0, 306.0)) - 4.0e-3 * zs - U(4.0e-3, 9.8e-3) * agl
    t = t + pick(0.0, 1.0) * U(-7.0, 3.0) * np.exp(-agl / 300.0)
    t = t + pick(0.0, 1.0, 1.0) * U(0.0, 12.0) * 0.5 * (1.0 + np.tanh((agl - zi) / 90.0)) * np.exp(-np.maximum(agl - zi, 0.0) / 4000.0)
    f["temp"] = np.maximum(t, U(195.0, 218.0)) + (1.5 if wide else 0.1) * r.standard_normal((ncol, nlev))
    # relative humidity: dry, intermediate and saturated surface layers (the three branches of the haze fit)
    rh_low = np.where(U(0, 1) < 0.3, U(0.05, 0.40), np.where(U(0, 1) < 0.55, U(0.40, 0.98), U(0.98, 1.12)))
    rh = np.where(agl < U(300.0, 2000.0), rh_low, U(0.02, 1.0)) * (1.0 + 0.02 * r.standard_normal((ncol, nlev)))
    p_sfc = 101325.0 * np.exp(-zs[:, 0] / 8000.0) * r.uniform(0.96, 1.03, ncol)
    f["pres"], qv = hydrostatic(icon, f["z_ifc"], f["temp"], np.clip(rh, 0.005, 1.15), p_sfc)
    f["tot_qv"] = qv
    # wind: a turning profile, from calm to a jet
    speed = U(0.0, 40.0) * np.tanh((agl + 20.0) / np.exp(U(np.log(60.0), np.log(6000.0))))
    angle = U(0.0, 2.0 * np.pi) + U(-2.5, 2.5) * np.minimum(agl / 3000.0, 1.0)
    f["u"] = speed * np.cos(angle) + 0.3 * r.standard_normal((ncol, nlev))
    f["v"] = speed * np.sin(angle) + 0.3 * r.standard_normal((ncol, nlev))
    # vertical wind and vorticity: quiet, weak, thunderstorm, downdraft
    amp = pick(0.0, 0.0, 0.7, 4.0, 12.0, 30.0, -6.0)
    f["w"] = amp * np.maximum(np.sin(np.pi * np.minimum(agl_ifc / U(5000.0, 15000.0), 1.0)), 0.0) \
        + 0.05 * r.standard_normal((ncol, nlev + 1))
    f["w"][:, 0] = f["w"][:, -1] = 0.0
    storm = (amp >= 4.0).astype(float)
    f["vor"] = 1.0e-4 * r.standard_normal((ncol, nlev)) + storm * U(-1.5e-2, 1.5e-2) * bump(agl, U(1000.0, 6000.0), 2500.0)
    # condensate: storm cores, thin layers elsewhere, and a mixture of species next to the ground (visibility)
    ground = np.arange(nlev) >= nlev - 3
    for name, peak, centre in (("qc", 2.0e-3, 3500.0), ("qi", 1.0e-3, 9000.0), ("qr", 3.0e-3, 2500.0), ("qs", 2.0e-3, 7000.0),
                               ("qg", 5.0e-3, 5500.0), ("qh", 3.0e-3, 4500.0), ("qgl", 5.0e-4, 4000.0), ("qhl", 5.0e-4, 3500.0)):
        q = (storm + pick(0.0, 0.0, 0.05)) * U(0.0, peak) * bump(agl, centre, 2500.0) * U(0.6, 1.4, ncol, nlev)
        q = np.where(q < 1.0e-9, 0.0, q)
        near = pick(0.0, 0.0, 0.0, 0.0, 0.0, 1.0) * 10.0 ** U(-8.0, -3.0, ncol, nlev)
        f[name] = np.where(ground, near, q)
        if name in ("qi", "qs", "qg", "qh"):              # slightly negative values, as ICON's comment on the LPI describes
            f[name] = np.where(U(0, 1, ncol, nlev) < 0.05, -U(0.0, 1.0e-7, ncol, nlev), f[name])
    # cloud cover: clear, overcast, random, many thin layers, isolated layers
    kind, x = pick(0, 1, 2, 3, 4), U(0.0, 1.0, ncol, nlev)
    f["clc"] = np.select([kind == 0, kind == 1, kind == 2, kind == 3],
                         [0.0 * x, np.where(x < 0.5, 1.0, x), x, 0.4 * x], np.where(U(0, 1, ncol, nlev) < 0.7, 0.0, x))
    # total condensate = grid scale + part of the precipitating species + a subgrid share
    sub = 1.0e-4 * U(0, 1, ncol, nlev) * (f["clc"] > 0.0) * np.where(ground, pick(0.0, 0.0, 0.0, 1.0), 1.0)
    f["tot_qc"] = np.maximum(f["qc"], 0.0) + pick(0.0, 1.0) * f["qr"] + sub
    f["tot_qi"] = np.maximum(f["qi"], 0.0) + pick(0.0, 1.0) * f["qs"] + pick(0.0, 1.0) * f["qg"] + 0.3 * sub
    # radiation at the surface: night, sun at the horizon, low sun, day
    mu = np.where(U(0, 1) < 0.25, pick(-0.3, 0.0, 5.0e-10, 5.0e-5), np.where(U(0, 1) < 0.35, U(0.002, 0.12), U(0.05, 1.0)))[:, 0]
    down = 1361.0 * np.maximum(mu, 0.0)
    direct, diffuse, albedo = down * r.uniform(0.0, 0.8, ncol), down * r.uniform(0.02, 0.2, ncol), r.uniform(0.05, 0.8, ncol)
    f.update(cosmu0=mu, swflx_dn_sfc_diff=diffuse, swflx_up_sfc=albedo * (direct + diffuse),
             swflxsfc=(1.0 - albedo) * (direct + diffuse), twater=r.uniform(0.1, 60.0, ncol))
    # what the accumulating diagnostics held before the call
    f.update(inc_uh_max=60.0 * r.standard_normal((ncol, 3)), inc_vorw_ctmax=4.0e-3 * r.standard_normal(ncol),
             inc_w_ctmax=r.uniform(-1.0, 10.0, ncol), inc_dursun=r.uniform(0.0, 3600.0, ncol),
             inc_dursun_m=r.choice([0.0, 1.0], ncol) * r.uniform(0.0, 5400.0, ncol), inc_dursun_r=r.uniform(-10.0, 130.0, ncol),
             inc_wdur=r.choice([0.0, 1.0], ncol) * 20.0 * r.integers(1, 60, ncol))
    f["inc_wup_mask"] = r.choice([0, 0, 1], ncol).astype(np.int32)
    f["ktype"] = r.integers(0, 4, ncol).astype(np.int32)
    f["mbas_con"] = r.integers(nlev // 2, nlev, ncol).astype(np.int32)
    f["mtop_con"] = r.integers(2, nlev // 2, ncol).astype(np.int32)
    f["neighbor_idx"] = r.integers(1, ncol + 1, (ncol, 3)).astype(np.int32)
    f.update(parents(r, ncol))
    f["label"] = np.array([f"seed {seed} column {i}" for i in range(ncol)])
    return finish(icon, f)


def parents(r, ncol):
    """Four children per parent cell, 1 to 4 neighbours (the parent itself first); unused entries have area 0 or 1e-7."""
    npar, nmax = ncol // 4, 4
    child = (r.permutation(ncol) + 1).reshape(npar, 4)
    env, area = np.zeros((npar, nmax), dtype=np.int32), np.zeros((npar, nmax))
    for i in range(npar):
        n = int(r.integers(1, min(nmax, npar) + 1))
        others = r.permutation(np.delete(np.arange(npar), i))[:n - 1]
        env[i] = i + 1
        env[i, 1:n] = others + 1
        area[i, :n] = 1.0 / n
        area[i, n:] = r.choice([0.0, 1.0e-7], nmax - n)      # exactly 1e-7 does not count (ICON: > 1e-7)
    return dict(child_idx=child.astype(np.int32), environ_idx=env, area_norm=area)


def base_columns(icon, ncol, nlev=16):
    """``ncol`` copies of a quiet daytime column on 750 m layers over flat ground; heights are exact in binary."""
    z_ifc = 750.0 * np.arange(nlev, -1, -1.0)
    z_mc = 0.5 * (z_ifc[1:] + z_ifc[:-1])
    f = dict(z_ifc=z_ifc, z_mc=z_mc, temp=288.0 - 6.5e-3 * z_mc, u=5.0 + 1.0e-3 * z_mc, v=2.0e-4 * z_mc,
             w=np.zeros(nlev + 1), vor=np.full(nlev, 1.0e-4))
    f = {k: np.repeat(np.asarray(v)[None], ncol, axis=0) for k, v in f.items()}
    f.update({k: np.zeros((ncol, nlev)) for k in TRACER + ("clc", "tot_qc", "tot_qi")})
    f["pres"], f["tot_qv"] = hydrostatic(icon, f["z_ifc"], f["temp"], np.full((ncol, nlev), 0.3), np.full(ncol, 101325.0))
    f.update({k: np.full(ncol, v) for k, v in dict(
        cosmu0=0.5, swflxsfc=360.0, swflx_up_sfc=90.0, swflx_dn_sfc_diff=50.0, twater=20.0, inc_vorw_ctmax=0.0, inc_w_ctmax=0.0,
        inc_dursun=100.0, inc_dursun_m=0.0, inc_dursun_r=30.0, inc_wdur=100.0).items()})
    f["inc_uh_max"] = np.zeros((ncol, 3))
    f.update({k: np.full(ncol, v, dtype=np.int32) for k, v in dict(ktype=0, mbas_con=13, mtop_con=9, inc_wup_mask=0).items()})
    f["neighbor_idx"] = np.repeat(np.arange(1, ncol + 1, dtype=np.int32)[:, None], 3, axis=1)
    return f


def up(x, n=1):
    for _ in range(n):
        x = np.nextafter(x, np.inf)
    return float(x)


def down(x):
    return float(np.nextafter(x, -np.inf))


def humidity_at(icon, target, t, p):
    """Specific humidities whose relative humidity, in ICON's own arithmetic, is exactly ``target`` and the next value above."""
    c = icon.c
    es = float(icon.esat(np.array([t]))[0])

    def rh(q):
        return 100.0 * min(1.0, p * q / (c["rdv"] + c["o_m_rdv"] * q) / es)
    e = 0.01 * target * es
    q = c["rdv"] * e / (p - c["o_m_rdv"] * e)
    for _ in range(200):
        q = down(q)
    while rh(q) < target:
        q = up(q)
    if rh(q) != target:
        raise SystemExit(f"no humidity gives a relative humidity of exactly {target}")
    above = q
    while rh(above) == target:
        above = up(above)
    return q, above


def low_sun(irradiance, zsct, pres, twater):
    """Cosine of the zenith angle at which ICON's clear-sky estimate (:5352-5354) gives ``irradiance``, by bisection."""
    lo, hi = 0.02, 1.0
    for _ in range(80):
        mu = 0.5 * (lo + hi)
        estimate = zsct * 0.94 * np.exp(-0.00146 * pres / 1.0e3 / 0.8 / mu - 0.075 * (twater / mu) ** 0.4)
        lo, hi = (mu, hi) if estimate < irradiance else (lo, mu)
    return mu


LOG_CONTRAST = 3.912   # -log(0.02), only to place columns
STORM = 11            # level index of the single active level in the LPI columns: 3375 m, 266 K, inside -20..0 C


def thresholds(icon):
    c, col = icon.c, []

    def add(label, **change):
        """``name=(level index or None, value)`` or a list of such pairs, applied after the derived fields."""
        col.append((label, {k: v if isinstance(v, list) else [v] for k, v in change.items()}))

    k, base = STORM, base_columns(icon, 1)
    core = dict(qc=(k, 1.0e-3), qg=(k, 2.0e-3), qi=(k, 5.0e-4), qs=(k, 5.0e-4), qh=(k, 1.0e-3), qgl=(k, 1.0e-4), qhl=(k, 1.0e-4))
    wind = dict(w=[(k, 5.0), (k + 1, 5.0)])
    t20 = c["tmelt"] - 20.0
    add("base")
    add("storm level", **core, **wind)
    add("T = tmelt", **core, **wind, temp=(k, c["tmelt"]))
    add("T = tmelt +ulp", **core, **wind, temp=(k, up(c["tmelt"])))
    add("T = tmelt-20", **core, **wind, temp=(k, t20))
    add("T = tmelt-20 -ulp", **core, **wind, temp=(k, down(t20)))
    add("w = 0.5", **core, w=[(k, 0.5), (k + 1, 0.5)])
    add("w = 0.5 -ulp", **core, w=[(k, down(0.5)), (k + 1, down(0.5))])
    add("graupel = lower limit", **{**core, "qg": (k, 0.0002)}, **wind)
    add("graupel = upper limit", **{**core, "qg": (k, 0.001)}, **wind)
    add("no level between -20 and 0 C", temp=[(j, 280.0 if j > 9 else 240.0) for j in range(16)])
    add("clc = 0.5", clc=(8, 0.5))
    add("clc = 0.5 +ulp", clc=(8, up(0.5)))
    add("two layers of 0.4 side by side", clc=[(8, 0.4), (9, 0.4)])
    add("two layers of 0.4 far apart", clc=[(2, 0.4), (12, 0.4)])
    add("overcast ground", clc=(15, 1.0))
    add("w at 10000 m", w=(2, 50.0), z_mc=(2, 10000.0))
    add("w at 10000 m +ulp", w=(2, 50.0), z_mc=(2, up(10000.0)))
    add("top level +ulp", z_mc=(0, up(11625.0)))
    add("w = 10", w=(8, 10.0))
    add("w = 10 -ulp", w=(8, down(10.0)))
    add("shallow convection", ktype=(None, 2))
    add("deep convection", ktype=(None, 1))
    add("net shortwave = 1e-4", swflxsfc=(None, 0.0001))
    add("net shortwave = 1e-4 +ulp", swflxsfc=(None, up(0.0001)))
    add("cosmu0 = 1e-9", cosmu0=(None, 1.0e-9))
    add("cosmu0 = 1e-9 +ulp", cosmu0=(None, up(1.0e-9)))
    for watts in (119.99, 119.998, 120.0, 120.003, 120.01, 171.0, 185.0, 200.0, 222.0, 229.0):
        add(f"direct sun {watts} W/m2", swflxsfc=(None, 0.5 * watts), swflx_up_sfc=(None, 0.0), swflx_dn_sfc_diff=(None, 0.0))
    for watts in (119.998, 120.0, 120.003, 171.0, 185.0, 200.0, 222.0, 229.0):
        mu = low_sun(watts, ICON_SETTINGS["zsct"], float(base["pres"][0, 15]), 20.0)
        add(f"clear-sky sun {watts} W/m2", cosmu0=(None, mu))
    rotation = dict(vor=[(j, 1.0e-2) for j in range(6, 16)], w=[(j, 5.0) for j in range(6, 16)])
    for sign in ("-", "- and one ulp less"):                # incoming maxima set by run_oracle.py from ICON's own result
        add(f"incoming maximum = {sign}", **rotation)
    for rh in (40.0, 98.2):
        at, above = humidity_at(icon, rh, float(base["temp"][0, 15]), float(base["pres"][0, 15]))
        add(f"rh = {rh}", tot_qv=(15, at))
        add(f"rh = {rh} next", tot_qv=(15, above))
    add("ice fog in daylight", tot_qi=[(j, 1.0e-4) for j in (13, 14, 15)], qi=[(j, 1.0e-4) for j in (13, 14, 15)])
    for tt in (271.15, 271.65, 272.15):
        add(f"snow at {tt} K", temp=(15, tt), qs=[(j, 2.0e-4) for j in (13, 14, 15)])
    for shear in (4.0, 5.0, 6.0):
        add(f"fog, shear {shear}", tot_qv=(15, 0.02), u=[(13, 5.0 + shear), (15, 5.0)], v=[(13, 0.0), (15, 0.0)])
    add("fog at night", tot_qv=(15, 0.02), cosmu0=(None, 0.0), tot_qc=[(j, 2.0e-4) for j in (13, 14, 15)])
    add("fog, sun just up", tot_qc=[(j, 2.0e-4) for j in (13, 14, 15)], cosmu0=(None, 0.05))
    add("lowest layers above both pressures", pres=[(j, 3.0e4 + 1.0e3 * j) for j in range(16)])
    add("500 hPa = top level", pres=[(j, 5.0e4 + 2.6e3 * j) for j in range(16)])
    add("500 hPa = top level -ulp", pres=[(0, down(5.0e4))] + [(j, 5.0e4 + 2.6e3 * j) for j in range(1, 16)])
    add("500 hPa above the model top", pres=[(j, 6.0e4 + 2.6e3 * j) for j in range(16)])
    add("pressure levels on 500 and 850 hPa", pres=[(8, 5.0e4), (13, 8.5e4)])
    # one layer whose potential temperature gradient lies between 2 g/cpd in double and in single precision, and one above both
    lim = 2.0 * c["grav"] / c["cpd"]
    lim32 = float(np.float32(lim))
    neutral = dict(exner=[(j, 1.0) for j in range(16)])
    for label, grad in (("between REAL(8) and REAL(4)", 0.5 * (lim + lim32)), ("above REAL(4)", lim32 * (1.0 + 1.0e-6))):
        add(f"gradient {label} limit", **neutral, temp=[(j, 300.0 if j > 12 else 300.0 + 750.0 * grad) for j in range(16)])
    add("gradient decreasing upwards", **neutral, temp=[(j, {15: 300.0, 14: 330.0, 13: 360.0}.get(j, 382.5)) for j in range(16)])
    while len(col) % 4:
        add(f"filler {len(col) % 4}", **core, **wind)
    # two parent cells that are their own only neighbour: a storm, a dry cell whose updraft decides whether half of the
    # four children have one, and two quiet cells
    for w, tag in ((0.5, "0.5"), (down(0.5), "0.5 -ulp")):
        add(f"storm, dry updraft w = {tag} beside it", **core, **wind)
        add(f"dry updraft w = {tag}", w=[(k, w), (k + 1, w)])
        add(f"quiet 1, {tag}")
        add(f"quiet 2, {tag}")
    return assemble(icon, col, base_columns(icon, len(col)), 31)


def assemble(icon, col, f, seed):
    """The columns ``f`` with the changes of ``col``; the last eight are two parent cells that are their own only neighbour."""
    f = finish(icon, f)
    for i, (_, changes) in enumerate(col):
        for name, pairs in changes.items():
            for level, value in pairs:
                f[name][(i,) if level is None else (i, level)] = value
    n = len(col) - 8
    f.update(parents(np.random.default_rng(seed), n))
    more = dict(child_idx=[range(n + 1, n + 5), range(n + 5, n + 9)], environ_idx=[[n // 4 + 1] * 4, [n // 4 + 2] * 4],
                area_norm=[[1.0, 0.0, 0.0, 0.0]] * 2)
    f.update({key: np.concatenate([f[key], np.array([list(row) for row in rows], dtype=f[key].dtype)]) for key, rows in more.items()})
    f["label"] = np.array([label for label, _ in col])
    return f


# ------------------------------------------------------------------ columns inside the smoothing bands of the port
BAND_K, BAND_REL, BAND_Q, BAND_WIND = 0.1, 0.01, 1.0e-9, 0.01         # the port's default widths (vote C1)
PARTS = (0.3, 0.7)


def above(x, part, width=BAND_REL):
    """The number whose distance above ``x`` is ``part`` of the band ``width * (|a| + |b|)``."""
    return x * (1.0 + width * part) / (1.0 - width * part)


def below(x, part):
    return above(x, -part)


def bisect(fn, lo, hi):
    """Root of ``fn``, which has different signs at the ends."""
    up_at_hi = fn(hi) > 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if (fn(mid) > 0.0) == up_at_hi else (mid, hi)
    return 0.5 * (lo + hi)


def haze_fit(r):
    """Visibility [km] of ICON's variants 1 and 2 between 40 and 98.2 % relative humidity (:6165), only to place columns."""
    return (2.74158753e-04 * r**5 - 8.04508715e-02 * r**4 + 9.4148139 * r**3 - 5.78127237e+02 * r**2 + 1.82682914e+04 * r - 1.54588988e+05) / 1000.0


def smooth_bands(icon):
    """Two columns per switch (label ``switch:part of its band``) in which exactly this switch of the port's smooth default is partly
    open; ICON itself is on one side of its limit in all of them."""
    c, col, fine = icon.c, [], []
    base = finish(icon, base_columns(icon, 1))
    t_low, p_low, rho = float(base["temp"][0, 15]), float(base["pres"][0, 15]), base["rho"][0]
    k, low3 = STORM, (13, 14, 15)
    core = dict(qc=(k, 1.0e-3), qg=(k, 2.0e-3), qi=(k, 5.0e-4), qs=(k, 5.0e-4))
    wind = dict(w=[(k, 5.0), (k + 1, 5.0)])
    t20 = c["tmelt"] - 20.0

    def add(label, **change):
        col.append((label, {key: v if isinstance(v, list) else [v] for key, v in change.items()}))

    def moist(rh, level=15):
        e = 0.01 * rh * float(icon.esat(base["temp"][0, level:level + 1])[0])
        return (level, float(c["rdv"] * e / (base["pres"][0, level] - c["o_m_rdv"] * e)))

    def fog(q, name="qi"):
        """Mixing ratio ``q`` on the three lowest levels, grid scale and total."""
        return {name: [(j, q) for j in low3], f"tot_{name}": [(j, q) for j in low3]}

    def ice_of(visibility):
        """Ice fog of this visibility [km]: extinction 327.8 / km per g/m3 on the densest of the three levels."""
        return fog(LOG_CONTRAST / visibility / 327.8 / 1000.0 / float(rho[13:].max()))

    def rare(share):
        """a / b for which a b / (a + b)**2 is ``share``."""
        return 2.0 * share / (1.0 - 2.0 * share + np.sqrt(1.0 - 4.0 * share))

    def overlap(a, b):
        return np.sqrt(a * b) / (a + b)

    night = dict(cosmu0=(None, -0.3), swflxsfc=(None, 0.0), swflx_up_sfc=(None, 0.0), swflx_dn_sfc_diff=(None, 0.0))
    dt = ICON_SETTINGS["dt_phy"]
    for part in PARTS:
        def tag(label, part=part):
            return f"{label}:{part}"

        b = BAND_REL * part
        # lightning potential index
        add(tag("just above 0 C"), **core, **wind, temp=(k, c["tmelt"] + BAND_K * part))
        add(tag("just below -20 C"), **core, **wind, temp=(k, t20 - BAND_K * part))
        add(tag("only layer, just above 0 C"), **core, **wind,
            temp=[(j, 280.0 if j > k else 240.0) for j in range(16) if j != k] + [(k, c["tmelt"] + BAND_K * part)])
        add(tag("updraft of 0.5 m/s"), **core, w=[(k, below(0.5, part)), (k + 1, below(0.5, part))])
        add(tag("graupel above 2e-4"), **{**core, "qg": (k, 2.0e-4 + 8.0e-4 * b)}, **wind)
        add(tag("graupel below 1e-3"), **{**core, "qg": (k, 1.0e-3 - 8.0e-4 * b)}, **wind)
        few = float(rare(BAND_REL * b))                      # sqrt(a b) / (a + b) below 0.01
        add(tag("little cloud ice"), **{**core, "qi": (k, few * 2.0e-3)}, **wind)
        add(tag("little snow"), **{**core, "qs": (k, few * 2.0e-3)}, **wind)
        add(tag("little liquid water"), **{**core, "qc": (k, few * 2.0e-3 * 2.0 * float(overlap(5.0e-4, 2.0e-3)))}, **wind)
        add(tag("graupel and hail cancel"), **{**core, "qg": (k, -1.0e-4)}, **wind, qh=(k, 1.0e-4 + 1.0e-3 * b / (1.0 - b)),
            qgl=(k, 5.0e-4), qhl=(k, 5.0e-4))
        # ceiling
        half = above(0.5, part)
        add(tag("cloud cover"), clc=[(8, half), (4, 0.9)])
        add(tag("accumulated cover"), clc=[(12, 0.4), (2, (half - 0.4) / 0.6)])
        decay = float(np.exp(-750.0 / 2000.0))
        ratio = below(decay, part)
        # in both, the cover seen from the ground lies in the middle of its band above 1/2
        cover = bisect(lambda x, r=ratio: r * x + (1.0 - r) * (x + r * x - x * r * x) - above(0.5, 0.5), 0.1, 0.6)
        add(tag("overlap of two layers"), clc=[(8, cover), (9, ratio * cover)])
        cover = bisect(lambda x, a=above(1.0, part): decay * a * x + (1.0 - decay) * (a * x + x - a * x * x) - above(0.5, 0.5), 0.1, 0.6)
        add(tag("larger of two covers"), clc=[(8, above(cover, part)), (9, cover)])
        # cell tracks
        add(tag("incoming maximum"), vor=[(j, 1.0e-2) for j in range(6, 16)], w=[(j, 5.0) for j in range(6, 16)])
        add(tag("largest w"), w=[(6, 5.0), (9, 5.0 + BAND_WIND * part)])
        add(tag("weak updraft"), vor=[(j, 1.0e-2) for j in range(6, 16)], w=[(j, BAND_WIND * part) for j in range(6, 17)])
        add(tag("updraft of 10 m/s"), w=(8, below(10.0, part)))
        add(tag("longest duration"), inc_wup_mask=(None, 1), neighbor_idx=(None, len(col) + 2))
        add(tag("longest duration, the neighbour"), inc_wdur=(None, above(100.0, part)))
        # sunshine
        add(tag("net shortwave"), swflxsfc=(None, above(0.0001, part)), swflx_up_sfc=(None, 0.0), swflx_dn_sfc_diff=(None, 0.0))
        add(tag("first sunshine"), **night, inc_dursun_m=(None, dt * b))
        add(tag("sunshine ratio 100 %"), **night, inc_dursun_m=(None, 1000.0), inc_dursun=(None, 1000.0 * (1.0 - b)))
        add(tag("sunshine ratio 0 %"), **night, inc_dursun_m=(None, 1000.0), inc_dursun=(None, 1000.0 * b))
        water = BAND_Q * part * p_low / c["grav"]
        add(tag("dry air column"), twater=(None, water), cosmu0=(None, low_sun(200.0, ICON_SETTINGS["zsct"], p_low, water)))
        # lapse rate; a kink in the temperature at the level in question
        p = base["pres"][0]
        add(tag("500 hPa just below a level"), pres=(8, (5.0e4 - b * float(p[9])) / (1.0 - b)), temp=(8, float(base["temp"][0, 8]) + 3.0))
        for label, limit, warmer in (("850 hPa just above the third-lowest level", 8.5e4 / (1.0 - b), 2.0),
                                     ("two pressures close together", 5.0e4 + {0.3: 59.0, 0.7: 92.0}[part], 0.0)):
            add(tag(label), pres=[(j, float(p[j] / p[13] * limit)) for j in range(16)], temp=(13, float(base["temp"][0, 13]) + warmer))
        add(tag("weak wind shear"), u=[(j, {8: 5.0 + BAND_WIND * part, 12: 15.0}.get(j, 5.0)) for j in range(16)],
            v=[(j, 3.0 if j == 13 else 0.0) for j in range(16)])
        # visibility through haze
        add(tag("humidity 40 %"), tot_qv=moist(above(40.0, part)))
        at = {0.3: 0.15, 0.7: 0.4}[part]                    # beyond 99.1 % the lower limit of 1 km hides the fit
        add(f"humidity 98.2 %:{at}", tot_qv=moist(above(98.2, at)))
        add(tag("saturation"), tot_qv=moist(100.0 * (1.0 - b)))
        add(tag("larger of two humidities"), tot_qv=[moist(60.0, 14), moist(above(60.0, part))])
        add(tag("inversion of 5 K"), theta_v=[(13, 295.0), (15, 300.0 + 5.0 * b)])
        add(tag("haze visibility 1 km"), tot_qv=(15, 0.02), theta_v=[(13, 295.0), (15, 295.0 + 10.0 / (1.0 + b))])
        for speed, label in ((4.0 + 2.0 * b, "4"), (6.0 - 2.0 * b, "6")):
            add(tag(f"wind shear of {label} m/s"), tot_qv=(15, 0.02), u=[(13, 5.0 + speed), (15, 5.0)], v=[(13, 0.0), (15, 0.0)])
        add(tag("haze visibility 10 km"), tot_qv=moist(bisect(lambda r, b=b: haze_fit(r) - 10.0 * (1.0 - b), 60.0, 98.0)),
            u=[(13, 10.0), (15, 5.0)], v=[(13, 0.0), (15, 0.0)])
        # visibility through hydrometeors
        add(tag("visibility 90 km"), **ice_of(90.0 * (1.0 - b)), tot_qv=[(14, 0.0), (15, 0.0)])
        for factor, label in ((1.25 * (1.0 + b), "1.25"), (2.25 * (1.0 - b), "2.25")):
            add(tag(f"night factor {label}"), **ice_of(0.05 * factor**4), cosmu0=(None, 0.0))
        add(tag("haze or hydrometeors"), **ice_of(below(haze_fit(90.0), part)), tot_qv=moist(90.0))
        for tt, label in ((271.15 + b, "271.15"), (272.15 - b, "272.15")):
            add(tag(f"snow at {label} K"), temp=(15, tt), qs=[(j, 2.0e-4) for j in low3])
        grid = above(2.0e-4, part)
        for total, falling, label in (("qc", "qr", "cloud water without rain"), ("qi", "qs", "cloud ice without snow"),
                                      ("qi", "qg", "cloud ice without graupel")):
            add(tag(label), **{total: [(j, 2.0e-4) for j in low3], falling: [(j, 1.0e-4) for j in low3],
                               f"tot_{total}": [(j, 1.0e-4 + grid) for j in low3]})
        q15 = above(1.0e-4 * float(rho[13] / rho[15]), part)
        add(tag("larger of two concentrations"), qi=[(13, 1.0e-4), (15, q15)], tot_qi=[(13, 1.0e-4), (15, q15)])
        trace = BAND_Q * part / float(rho[15])
        add(tag("trace of cloud water"), **fog(1.0e-6), tot_qc=(15, trace), qc=(15, trace))
        add(tag("trace of graupel"), **fog(1.0e-6), qg=(15, trace))
        add(tag("trace of rain"), **fog(1.0e-6), qr=(15, trace))
        add(tag("trace of snow"), qr=[(j, 1.0e-4) for j in low3], qs=(15, trace))
        add(tag("trace of cloud ice"), qr=[(j, 1.0e-4) for j in low3], tot_qi=(15, trace), qi=(15, trace))
        # inversion: layers of 200 m; a second, strong inversion between the levels 6 and 7
        limit = float(np.float32(2.0 * c["grav"] / c["cpd"]))
        strong = 10.0 * limit
        for label, steps in (("strength of the inversion", {10: above(limit, part)}),
                             ("strongest layer of the inversion", {10: strong, 9: below(strong, part)})):
            steps = {**steps, 6: 2.0 * strong}
            theta = [300.0 + 200.0 * sum(g for lev, g in steps.items() if lev >= j) for j in range(16)]
            fine.append(len(col))
            add(tag(label), exner=[(j, 1.0) for j in range(16)], temp=list(enumerate(theta)))
    while len(col) % 4:
        add(f"filler {len(col) % 4}", **core, **wind)
    # two storms beside a dry cell whose updraft counts almost fully: half of the four children have one, less 0.3 or 0.7 of the band
    for part, updraft in ((0.3, 0.0642), (0.7, 0.0984)):
        w = below(0.5, updraft)
        add(f"share of cells with an updraft:{part}", **core, **wind)
        add(f"dry updraft beside it, {part}", w=[(k, w), (k + 1, w)])
        add(f"quiet 1, {part}")
        add(f"quiet 2, {part}")
    f = base_columns(icon, len(col))
    f["z_ifc"][fine] = 200.0 * np.arange(16, -1, -1.0)
    f["z_mc"][fine] = 0.5 * (f["z_ifc"][fine, 1:] + f["z_ifc"][fine, :-1])
    return assemble(icon, col, f, 33)


def calm_wind(icon):
    f = finish(icon, base_columns(icon, 4))
    f["u"][:], f["v"][:] = 0.0, 0.0
    f["u"][1] = 8.0
    f["v"][2] = 1.0e-3 * f["z_mc"][2]
    f["u"][3] = np.where(f["z_mc"][3] > 6000.0, 20.0, 0.0)        # shear only above every layer the routine reads
    f.update(parents(np.random.default_rng(32), 4))
    f["label"] = np.array(["no wind", "uniform wind", "shear along v", "wind only above 6000 m"])
    return f


def kstart(ztop, nlev, z):
    """First level whose centre lies below ``z`` over flat ground, 1-based (ICON's kstart_moist)."""
    h = ztop * (np.arange(nlev, -1, -1) / nlev) ** 1.6
    return int(np.argmax(0.5 * (h[1:] + h[:-1]) < z)) + 1


def make(name, icon):
    s = dict(ICON_SETTINGS)
    if name == "soundings":
        f = random_state(icon, 41, 40, 40, 30000.0)
        s["kstart_moist"] = kstart(30000.0, 40, 22500.0)          # htop_moist_proc of ICON
    elif name == "alt":
        f = random_state(icon, 42, 24, 30, 24000.0)
        s.update(itype=2, kstart_moist=kstart(24000.0, 30, 9000.0), limited_area=1, omega_lev=(1, -9), dt_phy=150.0, zsct=1320.5,
                 dtime=22.5, uh_layers=((499.0, 2500.0), (500.0, 2500.0), (0.0, 40000.0)), dursun=((0.9, 120.0, 0.01), (1.1, 200.0, 60.0)),
                 wshear_heights=(5.0, 750.0, 12345.6, 30000.0), lapserate=(700.0e2, 925.0e2),
                 srh_heights=(500.0, 2000.0, 7000.0), srh_layers=(5500.0, 400.0, 5000.0, 300.0))
    elif name == "free_random":
        f = random_state(icon, 43, 96, 12, 16000.0, wide=True)
        s["dt_phy"] = 360.0
    elif name == "thresholds":
        f = thresholds(icon)
        s.update(dtime=22.5, wshear_heights=(1125.0, 3000.0, 11625.0), srh_heights=(750.0, 3000.0))      # 1125 and 11625 m: full levels
    elif name == "low_start":                                         # the first level used cuts through clouds, storms and inversions
        f = random_state(icon, 44, 40, 40, 30000.0)
        s["kstart_moist"] = kstart(30000.0, 40, 2000.0)
    elif name == "calm_wind":
        f = calm_wind(icon)
    elif name == "smooth_bands":
        f = smooth_bands(icon)
    else:
        raise SystemExit(f"unknown case {name!r}")
    missing = set(INPUTS) ^ set(f)
    if missing:
        raise SystemExit(f"case {name}: input names {sorted(missing)}")
    if not ((f["z_mc"] < f["z_ifc"][:, :-1]) & (f["z_mc"] > f["z_ifc"][:, 1:])).all():
        raise SystemExit(f"case {name}: a full level lies outside its layer")
    return {**f, **s}
