"""Synthetic inputs of the ICON hydrometeor, hail and radar diagnostics oracle (design: RULES.md, votes A5, A9-A12).

SETS lists the coefficient sets.  The reflectivity routines keep coefficients in SAVE variables from the first call, so
every set runs in its own process (run_oracle.py).  ``cases(name, info)`` returns the cases of a set; a case has
arrays (first axis = column, second = level counted from the model top) and compiled calls that use them.  ``info``
holds what the compiled library reported: ``part`` = nu, mu, x_min, x_max, a_geo, b_geo, a_vel, b_vel of the six
particle types (two-moment sets only).

A call is a dict: ``label``, ``entry`` (run_oracle.ENTRIES), ``state`` (switches, see STATE), ``arg`` (arguments),
``old`` (output -> array with its value before the call), ``ties`` (output, index, neighbour index: a threshold met
exactly and the next double on the rejecting side, whose results must differ), ``differs`` (label of an earlier call of
the case whose results must differ), ``sp`` (outputs that depend on one of ICON's single-precision literals, which are
the ones the plain -fdefault-real-8 control must change)."""
import math

import numpy as np

NLEV = 24
MASS = ("qv", "qc", "qi", "qr", "qs", "qg", "qh", "qgl", "qhl")      # ICON's tracer numbers 1-9, then
NUMBER = ("qni", "qnr", "qns", "qng", "qnh", "qnc")                 # 10-15 (inwp_gscp = 7, see stubs.f90)
SPECIES = {"cloud": ("qc", "qnc"), "rain": ("qr", "qnr"), "ice": ("qi", "qni"), "snow": ("qs", "qns"),
           "graupel": ("qg", "qng"), "hail": ("qh", "qnh")}         # order of the particle table
TUNED = ("&cfg_nml cfg%nu_r=2.0 cfg%rain_cmu0=5.0 cfg%rain_cmu1=20.0 cfg%rain_cmu3=0.9e-3 cfg%rain_cmu4=0.5 "
         "cfg%nu_i=1.0 cfg%mu_i=0.5 cfg%nu_s=1.0 cfg%mu_s=0.6 cfg%nu_g=0.5 cfg%mu_g=0.4 cfg%nu_h=2.0 cfg%mu_h=0.5 "
         "cfg%xmax_h=1.0e-3 cfg%ageo_h=0.13 cfg%bgeo_h=0.32 cfg%avel_h=35.0 cfg%bvel_h=0.18 /")
SETS = {**{f"g{k}": dict(gscp=k, nml="") for k in (1, 2, 3)},
        **{f"t{k}": dict(gscp=k, nml="&cfg_nml /") for k in (4, 5, 6, 7, 8)}, "t4x": dict(gscp=4, nml=TUNED)}
STATE = dict(kmoist=1, graupel=0, twomom=0, icpl=0, mu_dm=0, has_qi=1, has_qs=1, thresh=[])
# which condensates exist, as ICON sets it (mo_atm_phy_nwp_config.f90:361-373).  ICON's NWP always has cloud ice and snow
# (mo_advection_utils.f90:324-366), but the routines test for them: "warm_only" and "qi_only" are not ICON combinations,
# they only make these two tests visible, each on its own
MIXES = {
    "warm_only": (dict(has_qi=0, has_qs=0), [2, 4]), "ice": ({}, [2, 3, 4, 5]), "graupel": (dict(graupel=1), [2, 3, 4, 5, 6]),
    "twomom": (dict(graupel=1, twomom=1), [2, 3, 4, 5, 6, 7]), "lwf": (dict(graupel=1, twomom=1), [2, 3, 4, 5, 6, 7, 8, 9]),
    "qi_only": (dict(has_qs=0), [2, 3, 4]),
}
ZLOW, ZUP = 1000.0, 2000.0                           # bounds of mo_pp_tasks.f90:1367 [m]
DBZ = [10.0, 18.0, 20.0, 35.5]                       # 18 = ICON's default echotop threshold [dBZ]
DEMAX = dict(tune_fac=1.6, prhthresh=5e-4, kefthresh=1.5e-1, qnhthresh=1.5e-2)   # mo_nwp_tuning_nml.f90:623-626
T10_SP = float(np.float32(263.15))                   # what ICON compares with (literal without _wp) [K]


def call(label, entry, state=None, arg=None, old=None, ties=(), differs="", sp=()):
    return dict(label=label, entry=entry, state={**STATE, **(state or {})}, arg=arg or {}, old=old or {},
                ties=[list(t) for t in ties], differs=differs, sp=list(sp))


def _logu(rng, lo, hi, shape, p_zero=0.0):
    return np.where(rng.random(shape) < p_zero, 0.0, 10.0 ** rng.uniform(lo, hi, shape))


def sounding(rng, ncol, nlev=NLEV):
    """Heights over terrain, temperature, pressure and density of a plausible column; not hydrostatic to round-off."""
    zs = np.where(rng.random(ncol) < 0.4, 0.0, rng.uniform(0.0, 3000.0, ncol))
    eta = np.linspace(1.0, 0.0, nlev + 1) ** 1.6
    z_ifc = zs[:, None] + (20000.0 - zs[:, None]) * eta
    z_mc = 0.5 * (z_ifc[:, :-1] + z_ifc[:, 1:])
    temp = np.maximum(rng.uniform(268.0, 305.0, (ncol, 1)) - 6.5e-3 * z_mc, 205.0) + rng.normal(0.0, 1.0, z_mc.shape)
    return dict(z_ifc=z_ifc, z_mc=z_mc, dz=z_ifc[:, :-1] - z_ifc[:, 1:], temp=temp,
                pres=1.0e5 * np.exp(-z_mc / 7600.0), rho=1.2 * np.exp(-z_mc / 9000.0) * rng.uniform(0.97, 1.03, z_mc.shape))


def tracers(rng, shape, part=None):
    """Masses 1e-10 to 1e-2, 25 % zero, 5 % slightly negative; numbers give mean particle masses from x_min / 30 to
    30 x_max, 5 % zero and 3 % negative.  Without a particle table the numbers stay NaN (no routine may read them)."""
    q = _logu(rng, -10.0, -2.0, (*shape, len(MASS)), 0.25)
    q = np.where(rng.random(q.shape) < 0.05, -_logu(rng, -14.0, -9.0, q.shape), q)
    n = np.full((*shape, len(NUMBER)), np.nan)
    if part is not None:
        for k, (m, num) in enumerate(SPECIES.values()):
            x = 10.0 ** rng.uniform(np.log10(part[2, k]) - 1.5, np.log10(part[3, k]) + 1.5, shape)
            u, v = rng.random(shape), np.abs(q[..., MASS.index(m)]) / x
            n[..., NUMBER.index(num)] = np.where(u < 0.05, 0.0, np.where(u < 0.08, -v, v))
    return np.concatenate([q, n], axis=-1)


# --------------------------------------------------------------------------------- column masses (set g1)
def mass_cases():
    rng = np.random.default_rng(20261224)
    n = 36
    a = {**sounding(rng, n), "tracer": tracers(rng, (n, NLEV))}
    a["tcond_old"], a["tcond10_old"] = _logu(rng, -3.0, 1.5, n, 0.4), _logu(rng, -3.0, 1.5, n, 0.4)
    old = dict(tcond_max="tcond_old", tcond10_max="tcond10_old")
    calls = []
    for mix, (st, ids) in MIXES.items():
        st = {**st, "kmoist": 1 if mix == "warm_only" else 4}
        calls += [call(f"twater_{mix}", "twater", st, dict(list=ids, slev=0)),
                  call(f"tcond_{mix}", "tcond_max", st, dict(want=1, want10=1), old)]
        if mix != "lwf":
            calls.append(call(f"q_sedim_{mix}", "q_sedim", st))
    st, ids = {**MIXES["twomom"][0], "kmoist": 4}, MIXES["twomom"][1]
    calls += [call(f"twater_slev{k}", "twater", st, dict(list=ids, slev=k)) for k in (2, 4, 9)]
    calls += [call("tcond_only", "tcond_max", st, dict(want=1, want10=0), old),
              call("tcond10_only", "tcond_max", st, dict(want=0, want10=1), old),
              call("q_sedim_k1", "q_sedim", {**st, "kmoist": 1})]
    yield "mass", a, calls
    # the -10 degC threshold: exactly ICON's single-precision value and its neighbour; between it and 263.15
    n = 12
    t = np.full((n, 6), 280.0)
    t[:, 2] = [T10_SP, np.nextafter(T10_SP, 300.0), T10_SP + 5.0e-6, 263.15, np.nextafter(263.15, 300.0), 250.0, 263.0, 263.1,
               263.2, 264.0, 270.0, 280.0]
    q = np.full((n, 6, 15), np.nan)
    q[..., :9] = 1.0e-3 * np.arange(1, 10)
    yield "tcond_literal", dict(temp=t, rho=np.ones((n, 6)), dz=np.full((n, 6), 500.0), tracer=q, zero=np.zeros(n)), [
        call("tcond", "tcond_max", st | dict(kmoist=1), dict(want=1, want10=1), dict(tcond_max="zero", tcond10_max="zero"),
             ties=[("tcond10_max", [0], [1])], sp=["tcond10_max"])]


# --------------------------------------------------------------------------------- reflectivity products (set g1)
def echo_calls(ks, thresholds):
    out = []
    for k in ks:
        for name, th in thresholds.items():
            st = dict(kmoist=k, thresh=th)
            out += [call(f"echotop_{name}_k{k}", "echotop", st, old=dict(echotop_p=f"p_old_{name}")),
                    call(f"echotopinm_{name}_k{k}", "echotopinm", st, old=dict(echotop_z=f"z_old_{name}"))]
    return out


def echo_profiles(rng, n):
    """Reflectivity [dBZ] of n columns: 14 designed profiles, the rest single storms with random depth and noise."""
    k = np.arange(NLEV)
    d = np.full((n, NLEV), -np.inf)
    d[1] = 40.0                                      # equal neighbours; above every threshold up to the top level
    d[2] = 5.0                                       # below every threshold
    d[3, -1] = 45.0                                  # only the lowest level
    d[4, 0] = 45.0                                   # only the top level, which ICON never searches
    d[5, :2] = 45.0, 40.0                            # top level stronger than the first searched one
    d[6, :2] = 40.0, 45.0                            # top level weaker, but above every threshold
    d[7, 6:9], d[7, 14:] = 30.0, 50.0                # two layers
    d[8] = np.linspace(50.0, 0.0, NLEV)              # increasing with height
    d[9] = np.linspace(-20.0, 55.0, NLEV)            # decreasing with height
    d[10:14, 3:] = 45.0                              # echo top at the first searched level for kstart_moist = 4 ...
    d[10:14, 2] = 10.5, 42.0, -np.inf, 45.0          # ... with weak, strong, zero and equal echo just above it
    for i in range(14, n):
        d[i] = rng.uniform(5.0, 60.0) - 0.5 * np.maximum(rng.uniform(4, 20) - k, 0.0) ** 1.5 + rng.normal(0.0, 3.0, NLEV)
        d[i, d[i] < -5.0] = -np.inf
    return d


def echo_cases():
    rng = np.random.default_rng(20261225)
    n = 40
    s = sounding(rng, n)
    d = echo_profiles(rng, n)
    miss = rng.random((n, len(DBZ))) < 0.5
    p_old = np.where(miss, -999.0, rng.uniform(1.0e4, 9.5e4, miss.shape))
    z_old = np.where(miss, -999.0, rng.uniform(500.0, 1.6e4, miss.shape))
    a = dict(z=10.0 ** (0.1 * d), z_mc=s["z_mc"], z_ifc=s["z_ifc"], pres=s["pres"], k850=rng.integers(1, NLEV + 1, n),
             p_old_four=p_old, z_old_four=z_old, p_old_one=p_old[:, 1:2], z_old_one=z_old[:, 1:2])
    calls = [call(f"dbzcmax_k{k}", "dbzcmax", dict(kmoist=k)) for k in (1, 4)]
    calls += [call("dbz850", "dbz850"), call("dbzlmx_k4", "dbzlmx", dict(kmoist=4), dict(z_low=ZLOW, z_up=ZUP)),
              call("dbzlmx_wide_k1", "dbzlmx", None, dict(z_low=500.0, z_up=2500.0)),
              call("dbzlmx_top_k4", "dbzlmx", dict(kmoist=4), dict(z_low=5000.0, z_up=3.0e4))]
    yield "echo", a, calls + echo_calls((1, 4), dict(four=DBZ, one=DBZ[1:2]))

    # ties: columns 0-7 an echo exactly at threshold l (and one double below it) at level 4 over a 40 dBZ echo at
    # levels 7 and 8; 8-11 a strong echo exactly at a layer bound and one double outside it; 12, 13 an old value
    # just below and at 0; 14, 15 an echo exactly at 18 and 20 dBZ on the top level, which is only the upper point of
    # the interpolation, over a stronger one
    n, nl = 16, 8
    z = np.ones((n, nl))
    z[:, 6:] = 1.0e4
    for m, th in enumerate(DBZ):
        v = math.pow(10.0, 0.1 * th)                 # libm's pow, as ICON's threshold
        z[2 * m:2 * m + 2, 3] = v, np.nextafter(v, 0.0)
    z_mc = np.tile(np.array([9000.0, 6000.0, 4000.0, 2500.0, 1500.0, 800.0, 400.0, 100.0]), (n, 1))
    z_mc[8:10, 3], z[8:10, 3] = [ZUP, np.nextafter(ZUP, 1e9)], 1.0e5
    z_mc[10:12, 5], z[10:12, 5] = [ZLOW, np.nextafter(ZLOW, 0.0)], 1.0e5
    z[14:, 0], z[14:, 1] = [math.pow(10.0, 0.1 * th) for th in DBZ[1:3]], 1.0e3
    p_old, z_old = np.full((n, len(DBZ)), -999.0), np.full((n, len(DBZ)), -999.0)
    p_old[12:14] = [[-1.0e-300], [0.0]]
    a = dict(z=z, z_mc=z_mc, z_ifc=np.concatenate([z_mc + 50.0, np.zeros((n, 1))], axis=1), pres=1.0e5 * np.exp(-z_mc / 7600.0),
             p_old_four=p_old, z_old_four=z_old)
    at = [([2 * m, m], [2 * m + 1, m]) for m in range(len(DBZ))]
    calls = [call("dbzlmx", "dbzlmx", None, dict(z_low=ZLOW, z_up=ZUP), ties=[("dbzlmx", [8], [9]), ("dbzlmx", [10], [11])]),
             *echo_calls((1,), dict(four=DBZ))]
    calls[1]["ties"] = [["echotop_p", i, j] for i, j in at + [([12, 0], [13, 0])]]
    calls[2]["ties"] = [["echotop_z", i, j] for i, j in at]
    yield "echo_ties", a, calls


def hailstats_cases():
    """The five embryo diameters of hailcast [m or mm: the statistics have no unit of their own]."""
    rng = np.random.default_rng(20261226)
    d = _logu(rng, -1.0, 2.0, (36, 5), 0.3)
    d[0], d[1], d[2], d[3] = 0.0, 7.3, [0.0, 0.0, 25.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0, 5.0]
    d[4:9] = np.where(np.eye(5) > 0, 30.0, d[4:9] * 0.1)     # the largest embryo in every place
    yield "hailstats", dict(dhail=d), [call("stats", "hailstats")]


# --------------------------------------------------------------------------------- two-moment hail (sets t4, t4x, t7)
def hail_cases(name, part):
    rng = np.random.default_rng(20261227)
    n = 36
    a = dict(tracer=tracers(rng, (n, NLEV), part), rho=sounding(rng, n)["rho"], u=rng.normal(0.0, 12.0, (n, NLEV)),
             v=rng.normal(0.0, 12.0, (n, NLEV)), w=rng.normal(0.0, 6.0, (n, NLEV + 1)), hail_rate=_logu(rng, -5.0, -2.0, n, 0.1),
             kef_in=_logu(rng, -2.0, 2.0, n, 0.1))
    a["w"][:3, NLEV - 5] = 0.0, -0.0, 3.0            # the vertical wind ICON reads (level nlev - 4, 1-based)
    a["u"][3, NLEV - 3] = a["v"][3, NLEV - 3] = 0.0  # no horizontal wind (level nlev - 2)
    st = dict(graupel=1, twomom=1, kmoist=4)
    tuned = name == "t4x"                            # its hail has no single-precision parameter left
    calls = [call(f"dmean_{s}", "dmean", st, dict(name=s), sp=[] if tuned and s == "hail" else ["dm"]) for s in SPECIES]
    calls += [call("dmean_hail_k1", "dmean", {**st, "kmoist": 1}, dict(name="hail"), sp=[] if tuned else ["dm"]),
              call("dmhail", "dmhail", st, sp=[] if tuned else ["dmean"]),
              call("kef", "kef", st, dict(lwindeffect=0), sp=[] if tuned else ["kef"]),
              call("kef_wind", "kef", st, dict(lwindeffect=1), sp=[] if tuned else ["kef"]),
              call("demaxhail", "demaxhail", st, DEMAX, sp=[] if tuned else ["demax"]),
              call("demaxhail_low", "demaxhail", st, dict(tune_fac=1.0, prhthresh=0.0, kefthresh=0.0, qnhthresh=0.0),
                   sp=[] if tuned else ["demax"])]
    calls += [call(f"demaxhail_{k}", "demaxhail", st, {**DEMAX, k: v}, differs="demaxhail", sp=[] if tuned else ["demax"])
              for k, v in dict(tune_fac=1.0, prhthresh=0.0, kefthresh=0.0, qnhthresh=0.0).items()]     # one at a time
    yield "hail", a, calls
    if name == "t4":
        # the mean particle mass for every sign of mass (levels) and number (columns); the denominator is n + 1e-20
        num = np.array([-1.0e3, -1.0, -1.5e-20, -5.0e-21, 0.0, 5.0e-21, 1.0e-20, 1.0e-3, 1.0, 1.0e3, 1.0e6, 1.0e8])
        mass = np.array([-1.0e-3, -1.0e-6, -1.0e-20, 0.0, 1.0e-20, 1.0e-9, 1.0e-6, 1.0e-3])
        q = np.full((num.size, mass.size, 15), np.nan)
        for m, k in (("qh", "qnh"), ("qr", "qnr")):
            q[..., MASS.index(m)], q[..., 9 + NUMBER.index(k)] = mass, num[:, None]
        yield "meanmass", dict(tracer=q), [call(s, "dmean", {**st, "kmoist": 1}, dict(name=s), sp=["dm"]) for s in ("hail", "rain")]
        # each of the three thresholds met exactly, and one double below it (rho = 1: the product is exact)
        n, nl = 12, 5
        q = np.full((n, nl, 15), np.nan)
        q[:, -1, MASS.index("qh")], q[:, -1, 9 + NUMBER.index("qnh")] = 1.0e-4, 1.0
        rate, kef = np.full(n, 1.0e-2), np.full(n, 10.0)
        rate[:2] = DEMAX["prhthresh"], np.nextafter(DEMAX["prhthresh"], 0.0)
        kef[2:4] = DEMAX["kefthresh"], np.nextafter(DEMAX["kefthresh"], 0.0)
        q[4:6, -1, 9 + NUMBER.index("qnh")] = DEMAX["qnhthresh"], np.nextafter(DEMAX["qnhthresh"], 0.0)
        rho = np.ones((n, nl))
        rho[6], q[6, -1, 9 + NUMBER.index("qnh")] = 0.5, 2.0e-2      # only the number per kg is above the threshold
        yield "hail_ties", dict(tracer=q, rho=rho, hail_rate=rate, kef_in=kef), [
            call("demaxhail", "demaxhail", st, DEMAX, ties=[("demax", [k], [k + 1]) for k in (0, 2, 4)], sp=["demax"])]


# --------------------------------------------------------------------------------- the reflectivity dispatcher (all sets)
def dbz_cases(gscp, part):
    rng = np.random.default_rng(20261228)
    n = 12
    s = sounding(rng, n)
    a = dict(tracer=tracers(rng, (n, NLEV), part), rho=s["rho"], temp=s["temp"], cloud_num=_logu(rng, 6.0, 9.5, n),
             acdnc=_logu(rng, 6.0, 9.5, (n, NLEV)))
    if gscp <= 3:
        calls = [call(f"icpl{i}", "dbz3d", dict(kmoist=3, icpl=i, graupel=int(gscp == 2))) for i in (0, 1, 2, 3)]
        calls.append(call("icpl1_k1", "dbz3d", dict(kmoist=1, icpl=1, graupel=int(gscp == 2))))
    else:
        calls = [call(lab, "dbz3d", dict(kmoist=k, graupel=1, twomom=1, mu_dm=m), sp=["z"])
                 for lab, k, m in (("mue", 3, 0), ("mue_dm", 3, 1), ("mue_dm_k1", 1, 1))]
    yield "dbz3d", a, calls


def cases(name, info):
    part = info.get("part")
    out = [*mass_cases(), *echo_cases(), *hailstats_cases()] if name == "g1" else []
    if name in ("t4", "t4x", "t7"):
        out += hail_cases(name, part)
    return out + [*dbz_cases(SETS[name]["gscp"], part)]


# (label, set, entry, state, arguments, text ICON must print): the CALL finish arms
_TWO = dict(graupel=1, twomom=1)
ABORT = (
    ("twater_tracer_id", "g1", "twater", {}, dict(list=[2, 16], slev=0), "tracer ID exceeds size of tracer container"),
    ("tcond_no_flag", "g1", "tcond_max", {}, dict(want=0, want10=0), "at least one of the two flags must be set to .TRUE."),
    ("dmean_one_moment", "t4", "dmean", {}, dict(name="hail"), "Calculation of Dmean for hail only possible with 2-moment microphysics"),
    ("dmean_unknown", "t4", "dmean", _TWO, dict(name="sleet"), "Calculation of Dmean for sleet not implemented"),
    ("dmhail_one_moment", "t4", "dmhail", {}, {}, "Calculation of dm_hail_s only possible with 2-moment microphysics"),
    ("demaxhail_one_moment", "t4", "demaxhail", {}, DEMAX, "Calculation of demax_hail_s only possible with 2-moment microphysics"),
    ("kef_one_moment", "t4", "kef", {}, dict(lwindeffect=0), "Calculation of KEF_HAIL_S only possible with 2-moment microphysics"),
    ("dbz3d_scheme", "g0", "dbz3d", {}, {}, "dbz3d-computation not available for this microphysics scheme!"),
)
