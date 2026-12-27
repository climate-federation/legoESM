"""Synthetic inputs of the ICON upper-atmosphere drag / diffusion / inputs oracle (design: RULES.md, votes A5 to A9).

``cases(info)`` yields ``(name, entry, kwargs, calls)``.  ``calls`` is None for one compiled call, or a dict
``{label: overrides}``: then ICON is called once per label with ``{**kwargs, **overrides}`` and the outputs are stacked along
a new first axis.  ``info`` holds what the compiled library reported (constants and option numbers).

Arrays are (column, level), level 0 = model top; index arguments are 1-based and inclusive, as in ICON.
Random inputs are rounded to 7 significant digits: the last bit of numpy's own functions, which depends on the processor,
does not reach the bank; edge values are exact.  The banked inputs are what counts, not this generator."""
import numpy as np

FILL = -999.0                      # pre-call content of every output
NO_ERR = -999                      # pre-call content of the error code
NOT_FINITE = ("iondrag_55km",)     # 0/0 in the Lorentz term: hard form only
A_EARTH = 6.371229e6               # const-ok: synthetic deep-atmosphere columns only
P_100KM = 0.032                    # [Pa] pressure at 100 km of the synthetic columns
GASES = ("o3", "o2", "o", "co2", "no", "n2")       # ICON's order 1..6 (checked against info by run_oracle.py)


def near(x):
    return [np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)]


def r7(a):
    a = np.asarray(a, dtype=np.float64)
    return np.array([float(f"{v:.6e}") for v in a.ravel()]).reshape(a.shape)


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def atmosphere(info, seed, ncol=24, nlev=45, bottom=60.0e3, top=400.0e3):
    """Hydrostatic synthetic columns.  Irregular layers; the first half of the columns has a deep-atmosphere gravity."""
    rng = np.random.default_rng(seed)

    def u(lo, hi, n=1):
        return rng.uniform(lo, hi, (ncol, n))
    w = np.linspace(1.6, 0.5, nlev)[None, :] * u(0.75, 1.25, nlev)              # thick layers at the top
    zh = top - (top - bottom) * np.concatenate([np.zeros((ncol, 1)), np.cumsum(w, 1) / w.sum(1, keepdims=True)], axis=1)
    zh = zh + u(-0.5e3, 0.5e3) * (zh > 0.0)
    z = 0.5 * (zh[:, 1:] + zh[:, :-1])
    deep = (np.arange(ncol) < ncol // 2)[:, None]
    ratio = np.where(deep, A_EARTH / (A_EARTH + z), 1.0)
    grav = info["grav"] * ratio**2
    geopot = info["grav"] * z * ratio                                          # Phi = g0 z / (1 + z / a), ICON's deep form
    t = 215.0 + 73.0 * np.exp(-z / 9.0e3) + u(-15.0, 15.0) - 30.0 * np.exp(-(((z - 90.0e3) / 15.0e3) ** 2)) \
        + u(300.0, 1100.0) * logistic((z - 160.0e3) / 20.0e3) + u(-3.0, 3.0, nlev)
    q = 10.0 ** (-2.0 - 3.5 * (1.0 - np.exp(-z / 12.0e3)) - 1.5 * logistic((z - 100.0e3) / 10.0e3)) * u(0.5, 1.5, nlev)
    am = np.where(np.arange(ncol)[:, None] % 2 == 0, info["amd"], 16.0 + 12.9 * logistic((180.0e3 - z) / 30.0e3))
    dlnp = grav * -np.diff(zh, axis=1) / (info["argas"] * 1.0e3 / am * t)
    lnp = np.concatenate([np.zeros((ncol, 1)), np.cumsum(dlnp, 1)], axis=1)
    ph = P_100KM * np.exp(lnp - np.array([[np.interp(-1.0e5, -zh[i], lnp[i])] for i in range(ncol)]))
    amp, phase, calm = np.minimum(1.0, 0.15 + z / 150.0e3), np.log1p(z / 3.0e4), logistic((1.2e5 - z) / 2.0e4)
    a = dict(lat=np.linspace(-1.5, 1.5, ncol) + rng.uniform(-0.03, 0.03, ncol), z=z, zh=zh, grav=grav, geopot=geopot, t=t,
             tv=t * (1.0 + (0.6077 + u(-0.02, 0.02, nlev)) * q),
             q=q, u=amp * (120.0 * np.sin(phase * u(4.0, 10.0) + u(0.0, 6.0)) + calm * u(-6.0, 6.0, nlev)),
             v=amp * (90.0 * np.cos(phase * u(4.0, 10.0) + u(0.0, 6.0)) + calm * u(-6.0, 6.0, nlev)),
             ph=ph, pf=np.sqrt(ph[:, 1:] * ph[:, :-1]) * u(0.998, 1.002, nlev), am=am,
             cp=(info["cpd"] + (info["cpv"] - info["cpd"]) * q) * u(0.99, 1.01, nlev),
             tracer2=1.0e-3 * logistic((z - 120.0e3) / u(5.0e3, 30.0e3)) * u(0.2, 1.8, nlev))
    return {k: r7(x) for k, x in a.items()}


# Calls that walk through the optional level range and the column range, on 8 columns x 10 levels.  run_oracle.py checks
# each of them: zero outside, and inside equal to ICON called on the cut-out sub-array alone.
LEVELS = {
    "levels_3_7": dict(has_start=1, istart=3, has_end=1, iend=7),
    "levels_from_4": dict(has_start=1, istart=4),
    "levels_to_5": dict(has_end=1, iend=5),
    "levels_two": dict(has_start=1, istart=6, has_end=1, iend=7),
    "levels_one": dict(has_start=1, istart=6, has_end=1, iend=6),
    "levels_clamped": dict(has_start=1, istart=-4, has_end=1, iend=99),
    "levels_above_klev": dict(has_start=1, istart=99, has_end=1, iend=99),
    "levels_start_above_model_top": dict(has_start=1, istart=1, has_end=1, iend=0),     # what ICON passes in that case
    "levels_empty": dict(has_start=1, istart=7, has_end=1, iend=3),
    "columns_3_6": dict(jcs=3, jce=6),
}
NO_OPTIONS = dict(has_start=0, istart=0, has_end=0, iend=0)


def _iondrag(info, a, **over):
    n, k = a["u"].shape
    return {**dict(kbdim=n, klev=k, jcs=1, jce=n, **NO_OPTIONS, has_err=1, solvar_type=info["norm"], psteplen=300.0, lat=a["lat"],
                   pum1=a["u"], pvm1=a["v"], pqm1=a["q"], grav=a["grav"], pgeom1=a["geopot"], pcp=a["cp"]), **over}


def _vdf(a, tracers, **over):
    n, k = a["u"].shape
    return {**dict(kbdim=n, klev=k, jcs=1, jce=n, ktracer=tracers.shape[2], **NO_OPTIONS, has_err=1, psteplen=300.0, ptvm1=a["tv"],
                   ptm1=a["t"], pqm1=tracers, pum1=a["u"], pvm1=a["v"], papm1=a["pf"], paphm1=a["ph"], grav=a["grav"],
                   amu=a["am"]), **over}


def _fric(a, **over):
    n, k = a["u"].shape
    return {**dict(kbdim=n, klev=k, jcs=1, jce=n, **NO_OPTIONS, has_heatdiff=0, heatdiff=0, ptm1=a["t"], ptvm1=a["tv"], pum1=a["u"],
                   pvm1=a["v"], papm1=a["pf"], paphm1=a["ph"], grav=a["grav"], amu=a["am"], cp=a["cp"]), **over}


HEAT = {"heatdiff_absent": {}, "heatdiff_off": dict(has_heatdiff=1, heatdiff=0), "heatdiff_on": dict(has_heatdiff=1, heatdiff=1)}


def both(a):
    return np.stack([a["q"], a["tracer2"]], axis=2)


def cut(a, cols, levs):
    """Columns and levels of an atmosphere."""
    lh = slice(levs.start, levs.stop + 1)
    return {k: x[cols] if x.ndim == 1 else x[cols][:, lh if k in ("ph", "zh") else levs] for k, x in a.items()}


def iondrag_edges(info):
    """One column per latitude; levels run through height x humidity, the wind alternates through its signs and zero."""
    lat = np.array([0.0, -0.0, *near(np.pi / 2), -np.pi / 2, 1.0e-12, -1.0e-8, 0.3, -1.2, 0.5535743588970452])
    h = np.array([0.0, 1.0e3, 2.6e4, 5.0e4, 5.5e4, 5.5e4, 6.0e4, 8.0e4, 1.0e5, *near(1.5e5), 2.0e5, 2.25e5, 2.325e5, 2.4e5, 2.75e5,
                  2.875e5, 3.0e5, 4.0e5, 1.0e6, 2.0e6])
    k = 2 * h.size
    grav = np.where(np.arange(k) % 3 == 0, info["grav"], np.where(np.arange(k) % 3 == 1, 9.3, 8.0))
    geo = grav * np.repeat(h, 2)
    x55 = 55.0e3 * grav
    for j in range(4):                                     # both neighbours of the 0/0, with two values of gravity each
        geo[8 + j] = np.nextafter(x55[8 + j], -np.inf if j < 2 else np.inf)
    wind = np.array([[30.0, -50.0], [-70.0, 0.0], [0.0, 20.0], [0.0, 0.0], [1.0e-3, 400.0], [-0.0, -300.0], [250.0, 250.0]])
    n = lat.size
    uv = np.array([[wind[(i + j) % len(wind)] for j in range(k)] for i in range(n)])
    rng = np.random.default_rng(21)
    a = dict(lat=lat, u=uv[:, :, 0], v=uv[:, :, 1], q=np.tile([0.0, 0.04], (n, h.size)), grav=np.tile(grav, (n, 1)),
             geopot=np.tile(geo, (n, 1)), cp=r7(rng.uniform(950.0, 1500.0, (n, k))))
    return _iondrag(info, a)


def activities(info, **over):
    return {k: dict(solvar_type=info[k], **over) for k in ("norm", "low", "high")}


def iondrag_cases(info):
    a = atmosphere(info, 1, bottom=0.0)
    acts = activities(info)
    yield "iondrag_columns", "iondrag", _iondrag(info, a), {
        **acts, **{k + "_1800s": dict(v, psteplen=1800.0) for k, v in acts.items()}}
    yield "iondrag_edges", "iondrag", iondrag_edges(info), {
        **acts, "norm_1e-3s": dict(psteplen=1.0e-3), "norm_1e5s": dict(psteplen=1.0e5)}
    b = atmosphere(info, 11, 8, 10, bottom=75.0e3)
    bad = {"error_transient": dict(solvar_type=info["transient"]), "error_zero": dict(solvar_type=0),
           "invalid_without_error_code": dict(solvar_type=info["transient"], has_err=0), "no_error_code": dict(has_err=0),
           "levels_empty_with_invalid_activity": dict(LEVELS["levels_empty"], solvar_type=0)}
    yield "iondrag_options", "iondrag", _iondrag(info, b), {"all_absent": {}, **LEVELS, **bad}
    g = np.array([[info["grav"], 9.3, 8.0]] * 3)
    c = dict(lat=np.array([0.5, 0.0, -1.0]), u=np.full((3, 3), 10.0), v=np.full((3, 3), -5.0), q=np.zeros((3, 3)), grav=g,
             geopot=55.0e3 * g, cp=np.full((3, 3), 1004.64))
    yield "iondrag_55km", "iondrag", _iondrag(info, c), acts


def small_pivot(info):
    """Inputs for which a pivot of vdf_mol vanishes in the second of three columns: negative molar mass there, and a time step
    solved for with + - * / sqrt only.  Half-level temperatures are 273.15 K, so the viscosity needs no library function."""
    n, k = 3, 4
    d = np.array([8.0, -8.0, 8.0, -8.0])
    a = dict(t=info["tmelt"] + np.tile(d, (n, 1)), u=np.array([[10.0, 20.0, 5.0, -4.0], [3.0, -8.0, 1.0, 2.0], [7.0, 7.5, 0.0, 9.0]]),
             ph=np.tile([1.0e-3, 2.0e-3, 4.0e-3, 9.0e-3, 2.0e-2], (n, 1)), pf=np.tile([1.4e-3, 3.0e-3, 6.0e-3, 1.4e-2], (n, 1)),
             grav=np.full((n, k), 9.5), am=np.full((n, k), 29.0))
    a.update(tv=np.full((n, k), 300.0), v=a["u"][:, ::-1].copy(), q=1.0e-6 * (a["u"] + 30.0))
    a["am"][1] = -29.0
    g, ph, pf, am = 9.5, a["ph"][1], a["pf"][1], -29.0
    gm = [1.87e-5 * g * (ph[j] * am / (info["argas"] * 1.0e3 * 300.0)) for j in range(1, k)]           # at half levels 2..4
    s = [g / (ph[j + 1] - ph[j]) for j in range(k)]                                                    # zrwp / dt
    x = [gm[j] / (pf[j] - pf[j + 1]) for j in range(k - 1)]
    l1, a2, c2 = s[0] * x[0], -s[1] * x[0], -s[1] * x[1]
    first = 1.0 / l1                                                           # 1 - dt' l1 = 0
    p = l1 - a2 - c2                                                           # 1 - dt' (l1 + l2) - dt'^2 l1 c2 = 0
    later = 2.0 / (p + np.sqrt(p * p + 4.0 * l1 * c2))
    w = {"t": info["cvdifts"] / 0.72, "u": info["cvdifts"]}
    calls = {f"{e}_{lab}": dict(psteplen=float(dt / w[e])) for e in "tu" for lab, dt in (("first", first), ("later", later))}
    calls.update({f"{c}_without_code": dict(v, has_err=0) for c, v in calls.items()})
    calls["columns_1_1"] = dict(calls["t_first"], jce=1)                       # the column with the zero pivot is not asked for
    calls["no_error"] = dict(psteplen=float(first))
    return _vdf(a, a["q"][:, :, None]), calls


def vdf_edges(info):
    """Rows of simple profiles: uniform, one spike, T of 100, 273.15 and 3000 K, dry, moist, still air."""
    n, k = 9, 12
    a = cut(atmosphere(info, 5, n, 45), slice(0, n), slice(3, 3 + k))
    t = np.full((n, k), 250.0)
    t[1], t[2], t[3] = 100.0, info["tmelt"], 3000.0
    t[4, 5] = 900.0
    t[5:] = a["t"][5:]
    q = a["q"].copy()
    q[0], q[1], q[2], q[6, 7] = 0.0, 0.04, 1.0e-6, 0.5
    u, v = a["u"].copy(), a["v"].copy()
    u[0], v[0], u[3], v[4] = 0.0, 0.0, 55.0, -0.0
    u[7, 0], u[8, -1] = 500.0, -500.0
    a.update(t=t, q=q, u=u, v=v, tv=r7(t * (1.0 + 0.6077 * q)))
    a["tracer2"][0] = 0.25
    return a


def vdf_cases(info):
    a = atmosphere(info, 2)
    yield "vdfmol_columns", "vdfmol", _vdf(a, both(a)), {"300s": {}, "60s": dict(psteplen=60.0), "1800s": dict(psteplen=1800.0)}
    b = atmosphere(info, 12, 8, 10, bottom=75.0e3)
    yield "vdfmol_options", "vdfmol", _vdf(b, both(b)), {"all_absent": {}, **LEVELS, "no_error_code": dict(has_err=0)}
    e = vdf_edges(info)
    yield "vdfmol_edges", "vdfmol", _vdf(e, both(e)), {
        "300s": {}, "1e-3s": dict(psteplen=1.0e-3), "1e5s": dict(psteplen=1.0e5)}
    yield "vdfmol_one_tracer", "vdfmol", _vdf(b, b["q"][:, :, None]), None
    yield "vdfmol_no_tracer", "vdfmol", _vdf(b, both(b)[:, :, :0]), None
    for k in (2, 1):
        c = cut(b, slice(0, 8), slice(4, 4 + k))
        yield f"vdfmol_klev{k}", "vdfmol", _vdf(c, both(c)), None
    yield ("vdfmol_small_pivot", "vdfmol", *small_pivot(info))


def fric_cases(info):
    yield "fric_columns", "fric", _fric(atmosphere(info, 3)), HEAT
    b = atmosphere(info, 13, 8, 10, bottom=75.0e3)
    yield "fric_options", "fric", _fric(b, **HEAT["heatdiff_on"]), {
        "all_absent": {}, **LEVELS, **{k + "_no_heatdiff": dict(v, has_heatdiff=0) for k, v in LEVELS.items()}}
    yield "fric_edges", "fric", _fric(vdf_edges(info)), HEAT
    for k in (2, 1):
        yield f"fric_klev{k}", "fric", _fric(cut(b, slice(0, 8), slice(4, 4 + k))), HEAT


def air_cases(info):
    a = atmosphere(info, 4, 8, 45, bottom=0.0)
    rng = np.random.default_rng(41)
    n, k = a["q"].shape
    cloud = r7(10.0 ** rng.uniform(-8.0, -3.0, (n, k, 2)))           # also above kstart_moist, where ICON must ignore it
    cloud[1] = 0.0
    q = a["q"].copy()
    q[2], q[3, ::4], q[4, ::5] = 0.0, 0.04, 0.97
    mass = np.diff(a["ph"], axis=1) / a["grav"]
    kw = dict(kbdim=n, klev=k, jcs=1, jce=n, has_kstart=0, kstart=0, tracer=np.concatenate([q[:, :, None], cloud], axis=2), airmass=mass)
    yield "air_columns", "air", kw, {
        "kstart_absent": {}, **{f"kstart_{s}": dict(has_kstart=1, kstart=s) for s in (-3, 0, 1, 20, 44, 45, 99)},
        "columns_3_6": dict(jcs=3, jce=6)}


def gas_cases(info):
    a = atmosphere(info, 6, bottom=0.0)
    n, k = a["q"].shape
    rng = np.random.default_rng(61)

    def f(lo, hi):
        return rng.uniform(lo, hi, (n, k))
    s, z = logistic, a["z"]
    gas = np.stack([1.0e-5 * np.exp(-(((z - 3.0e4) / 1.5e4) ** 2)) * f(0.8, 1.2) + 1.0e-9, 0.23 * s((1.2e5 - z) / 1.5e4) * f(0.9, 1.1),
                    0.9 * s((z - 1.8e5) / 3.0e4) * f(0.8, 1.0), 6.0e-4 * s((9.0e4 - z) / 6.0e3) * f(0.9, 1.1),
                    1.0e-4 * np.exp(-(((z - 1.1e5) / 2.0e4) ** 2)) * f(0.5, 1.5), f(-1.0, 1.0)], axis=2)     # N2 slot: noise
    mass = np.diff(a["ph"], axis=1) / a["grav"]
    gas, mass = r7(gas), r7(mass * (1.0 - a["q"]))
    gas[1, :, :5] = 0.0                                              # all N2
    gas[2, ::3, 1], gas[2, ::3, 2] = 0.7, 0.6                        # sum above 1: N2 < 0
    gas[3, :, :5], gas[3, :, 1] = 0.0, 1.0                           # exact cancellation against the 1 ICON starts from: N2 = 0
    mass[4, ::2] = 0.0
    kw = dict(kbdim=n, klev=k, jcs=1, jce=n, gas_in=gas, mdry=mass)
    yield "gas_columns", "gas", kw, {"all": {}, "columns_3_6": dict(jcs=3, jce=6)}
    yield "gas_klev1", "gas", dict(kw, klev=1, gas_in=gas[:, 9:10], mdry=mass[:, 9:10]), None
    g = np.zeros((2, 3, 6))                                          # N2 < 0 or > 0 without mass: layer amounts of -0 and +0, also in the first
    g[0, :, 1], g[0, :, 2], g[1, :, 1] = 0.75, 0.5, 0.25
    yield "gas_signed_zero", "gas", dict(kbdim=2, klev=3, jcs=1, jce=2, gas_in=g, mdry=np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])), None


def setup_cases(info):
    z = np.array([*near(info["zeroz"]), *near(info["onez"]), 0.0, 1.0e3, 6.5e4, 7.0001e4, 7.25e4, 7.5e4, 7.9e4, 7.9999e4, 8.1e4, 1.5e5, 4.0e5])
    mid = r7(np.random.default_rng(71).uniform(6.8e4, 8.2e4, (3, z.size)))
    zz = np.concatenate([z[None], z[None, ::-1], mid])
    gradh = A_EARTH / (A_EARTH + z)
    gradh[0] = 1.0
    n, k = zz.shape
    yield "setup_ramp", "setup", dict(kbdim=n, klev=k, jcs=1, jce=n, chemheat=1, gradh=r7(gradh), z_mc=zz), {
        "chemheat_on": {}, "chemheat_off": dict(chemheat=0), "columns_2_3": dict(jcs=2, jce=3)}


TENDENCIES = "vdfmol fric joule srbc nlte euv no chemheat radsw radlw".split()


def merge_cases(info):
    rng = np.random.default_rng(81)
    n, k = 12, 20
    kw = {t: r7(rng.normal(0.0, 1.0, (n, k)) * 10.0 ** rng.uniform(-7.0, -2.0, (n, k))) for t in TENDENCIES}
    kw["fric"][1], kw["vdfmol"][2] = -kw["vdfmol"][1], 0.0            # partial sums that cancel; the last term decides
    kw["nlte"][3] = -kw["srbc"][3]
    kw.update(effrsw=r7(rng.uniform(0.23, 1.0, (n, k))), sclrlw=r7(rng.uniform(0.0, 1.3, (n, k))))
    kw["effrsw"][4], kw["sclrlw"][4] = 1.0, 1.0
    kw.update(kbdim=n, klev=k, jcs=1, jce=n, on_imf=1, start_imf=1, end_imf=k, on_rad=1, start_rad=1, end_rad=k)
    yield "merge", "merge", kw, {
        "both": {}, "imf_only": dict(on_rad=0), "rad_only": dict(on_imf=0), "none": dict(on_imf=0, on_rad=0),
        "ranges": dict(end_imf=8, end_rad=13), "imf_above_top": dict(end_imf=0), "ranges_inside": dict(start_imf=4, end_imf=9, start_rad=7, end_rad=19),
        "columns_3_6": dict(jcs=3, jce=6)}


def exner_cases(info):
    a = atmosphere(info, 9, 12, 20, bottom=0.0)
    rng = np.random.default_rng(91)
    n, k = a["t"].shape
    exner = r7((np.maximum(a["pf"], 1.0e-9) / 1.0e5) ** (287.04 / 1004.64))       # const-ok: synthetic magnitude only
    tend, qtend = (r7(rng.normal(0.0, 1.0, (n, k)) * 10.0 ** rng.uniform(lo, hi, (n, k))) for lo, hi in ((-6.0, -2.0), (-12.0, -7.0)))
    q = a["q"].copy()
    q[0], tend[1], qtend[2] = 0.0, 0.0, 0.0
    kw = dict(kbdim=n, klev=k, jcs=1, jce=n, use_temp=1, use_qx=1, icoupling=2, istart=1, iend=k, exner=exner, temp=a["t"], qv=q,
              temp_tot=tend, qx_tot=qtend)
    yield "exner", "exner", kw, {
        "isochoric": {}, "isobaric": dict(icoupling=1), "entropic": dict(icoupling=3), "temp_only": dict(use_qx=0),
        "temp_only_isobaric": dict(use_qx=0, icoupling=1), "qx_only": dict(use_temp=0), "none": dict(use_temp=0, use_qx=0),
        "levels_1_12": dict(iend=12), "levels_4_9": dict(istart=4, iend=9), "columns_3_6": dict(jcs=3, jce=6)}


def qv_update_cases(info):
    """Column vapour mass and its change.  Row meaning: 0 conserving; 1 conserving, one layer clipped; 2 not conserving, no clip;
    3 not conserving, clipped; 4 dry, zero tendency; 5 dry, vapour added (the floor of the total acts); 6 total vapour below
    the floor; 7 all removed; 8, 9 the clip decision on the edge; 10, 11 random."""
    a = atmosphere(info, 10, 12, 15)
    rng = np.random.default_rng(101)
    n, k = a["q"].shape
    dt = 256.0                                                        # a power of two: dt * (-q / dt) is exactly -q
    mass = r7(np.diff(a["ph"], axis=1) / a["grav"])
    q = a["q"].copy()
    flux = np.zeros((n, k + 1))
    flux[:, 1:-1] = rng.uniform(-0.2, 0.2, (n, k - 1)) * np.minimum(mass * q / dt, np.roll(mass * q / dt, -1, 1))[:, :-1]
    d = r7((flux[:, :-1] - flux[:, 1:]) / mass)
    d[1] = 0.0                                                        # layer 14 loses 1.5 times its vapour to layer 15
    d[1, -2], d[1, -1] = -1.5 * q[1, -2] / dt, 1.5 * q[1, -2] * mass[1, -2] / (mass[1, -1] * dt)
    d[2] = r7(1.0e-1 * q[2] / dt)
    d[3] = r7(rng.uniform(-2.0, 1.0, k) * q[3] / dt)
    q[4], d[4], q[5] = 0.0, 0.0, 0.0
    d[5] = 1.0e-10 / dt
    q[6] = 1.0e-16
    d[7] = -q[7] / dt
    d[8, 3], d[8, 4], d[8, 5] = (-q[8, 3] / dt, np.nextafter(-q[8, 4] / dt, 0.0), np.nextafter(-q[8, 5] / dt, -1.0))
    q[9, 2], d[9, 2] = -1.0e-9, 0.0                                   # a negative input
    kw = dict(kbdim=n, klev=k, jcs=1, jce=n, istart=1, iend=k, dt_loc=dt, ddt_qv=d, airmass=mass, qv=q)
    yield "qv_update", "qv_update", kw, {
        "all": {}, "levels_1_9": dict(iend=9), "levels_3_9": dict(istart=3, iend=9), "dt_10s": dict(dt_loc=10.0), "levels_none": dict(iend=0),
        "row_7_alone": dict(jcs=8, jce=8), "row_1_alone": dict(jcs=2, jce=2), "columns_3_6": dict(jcs=3, jce=6)}
    q = np.array([[-0.0, -0.0, -0.0], [1.0e-6, -0.0, 0.0]])          # the clip decision at equality of zeros shows in the sign of the result
    yield "qv_update_signed_zero", "qv_update", dict(kbdim=2, klev=3, jcs=1, jce=2, istart=1, iend=3, dt_loc=dt, ddt_qv=np.array([[-0.0, 0.0, -0.0]] * 2),
                                                     airmass=np.ones((2, 3)), qv=q), None


def cases(info):
    for f in (iondrag_cases, vdf_cases, fric_cases, air_cases, gas_cases, setup_cases, merge_cases, exner_cases, qv_update_cases):
        yield from f(info)


def chain_inputs(info):
    """State of 8 columns for the composed run (run_oracle.py: chain)."""
    a = atmosphere(info, 31, 8, 30, bottom=50.0e3, top=250.0e3)
    rng = np.random.default_rng(32)
    n, k = a["q"].shape
    rad = {f"rad_{x}": r7(rng.normal(0.0, 1.0, (n, k)) * 1.0e-4) for x in ("srbc", "nlte", "euv", "no", "chemheat", "radsw", "radlw")}
    rad["rad_sclrlw"] = r7(rng.uniform(0.0, 1.3, (n, k)))
    return dict(lat=a["lat"], z=a["z"], geopot=a["geopot"], t=a["t"], tv=a["tv"], u=a["u"], v=a["v"], pf=a["pf"], ph=a["ph"],
                tracer=np.stack([a["q"], 0.0 * a["q"], 0.0 * a["q"]], axis=2), airmass=r7(np.diff(a["ph"], axis=1) / a["grav"]),
                exner=r7((a["pf"] / 1.0e5) ** (287.04 / 1004.64)),                 # const-ok: synthetic magnitude only
                gradh=r7(A_EARTH / (A_EARTH + a["z"][0])), **rad)


def level_range(kw):
    """ICON's own clamping of the optional level range (iondrag:145-157, vdfmol:134-144, fric:64-74), 1-based inclusive."""
    k = kw["klev"]
    s = min(max(1, kw["istart"]), k) if kw["has_start"] else 1
    e = min(max(1, kw["iend"]), k) if kw["has_end"] else k
    return s, e


def expected_error(entry, kw, zero_pivot=False):
    """The error code ICON leaves behind, written down from the Fortran text."""
    if not kw["has_err"]:
        return NO_ERR
    s, e = level_range(kw)
    if entry == "iondrag":
        return int(s <= e and kw["solvar_type"] not in (1, 2, 3))
    return int(zero_pivot)
