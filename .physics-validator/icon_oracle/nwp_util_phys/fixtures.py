"""Seeded synthetic inputs for the compiled ICON nwp_util_phys oracle (RULES.md "Fixture design").

ICON has no standalone driver or reference data for mo_util_phys.f90, so the inputs are
synthetic: random points plus rows placed ON the thresholds of the Fortran (votes V10,
W1-W14).  numpy only.  Arrays are [ncol, nlev] with level index 0 = ICON's jk = 1 (model
top); every index stored in a fixture (tracer indices, level indices, column ranges) is
ICON's 1-based value.  The same dicts feed the compiled oracle (run_oracle.py) and, in
later stages, the JAX port.
"""
import numpy as np

# ICON constants, used ONLY to place inputs on thresholds and to shape plausible profiles
# (mo_granules_phys.f90:15-17, mo_physical_constants.f90:132).  The oracle computes with its
# own compiled constants; this file is numpy-only, so it cannot import legoesm.constants (jax).
GRAV, RD, T3 = 9.80665, 287.04, 273.16
CPD = 1004.64  # const-ok: ICON cpd (mo_granules_phys.f90:17), only locates the float32 threshold fixture
SENTINEL, ISENTINEL = -999.0, -777          # pre-fill of outputs: unwritten elements stay visible (W8)
ZXICONV = 130.0 * ((1.0e-4 * 1.0e-4) * 1.0e-4)   # gscp_data.f90:401 zami*zdice**3, zami 130, zdice 100e-6 (W5)


def _rows(arrays, rows):
    """Overwrite the first len(rows) points of the 1-D input arrays with the special rows."""
    rows = np.asarray(rows, dtype=np.float64)
    assert rows.shape[1] == len(arrays) and rows.shape[0] <= arrays[0].size
    for j, a in enumerate(arrays):
        a[: rows.shape[0]] = rows[:, j]
    return rows.shape[0]


# ---------------------------------------------------------------- gusts (nwp_dyn_gust, calc_ustar)
# (name, itune_gust_diag, tune_gust_factor, tune_gustsso_lim): namelist defaults 1 / 8.0 / 100.0
# (mo_nwp_tuning_nml.f90:560-562); itune 0 and 5 take CASE default (W1); 7.25 guards a literal 8 (W2).
GUST_CASES = [(f"itune{i}_lim{int(lim)}", i, 8.0, lim) for i in (1, 2, 3, 4) for lim in (100.0, 20.0)] + [
    ("itune0_lim100", 0, 8.0, 100.0), ("itune5_lim100", 5, 8.0, 100.0), ("itune3_lim20_fac7p25", 3, 7.25, 20.0)]
GUST_NAMES = ("u_10m", "v_10m", "tcm", "u1", "v1", "u_env", "v_env", "fr_oce", "mtnmask")


def gust_inputs(seed=11, n=4096):
    rng = np.random.default_rng(seed)
    u10, v10 = rng.uniform(-40.0, 40.0, n), rng.uniform(-40.0, 40.0, n)
    u10[: n // 2] *= 0.3                                   # half the points near / below the offsets 0..16
    v10[: n // 2] *= 0.3
    u1, v1 = u10 * rng.uniform(0.9, 1.6, n), v10 * rng.uniform(0.9, 1.6, n)
    uenv, venv = u1 * rng.uniform(0.5, 2.5, n), v1 * rng.uniform(0.5, 2.5, n)   # both signs of uadd_sso
    tcm = rng.uniform(0.0, 0.02, n)
    tcm[::4] = rng.uniform(0.0, 1.0e-3, tcm[::4].size)     # straddles the 5e-4 floor of calc_ustar
    fr_oce = rng.uniform(0.0, 1.0, n)
    fr_oce[::3], fr_oce[1::3] = 0.0, 1.0
    mtn = rng.uniform(0.0, 1.0, n)
    mtn[::5], mtn[1::5] = 0.0, 1.0
    t = 2.0e-3
    rows = [(0.0,) * 9, (-0.0,) * 9]
    # ff10m exactly on the offsets 6, 10, 12, 16 and on offset + 10 (gust_nonlin = 0 and = 2)
    rows += [(s, 0.0, t, 3.0, 4.0, 6.0, 8.0, f, 1.0) for s in (6.0, 10.0, 12.0, 16.0, 20.0, 22.0, 26.0)
             for f in (0.0, 1.0)]
    rows += [(6.0, 8.0, t, 3.0, 4.0, 6.0, 8.0, 0.0, 1.0), (12.0, 16.0, t, 3.0, 4.0, 6.0, 8.0, 0.0, 1.0)]
    # uadd_sso: env speed == level-1 speed (two ways), env weaker (clipped to 0), exactly 6 (itune 2 offset 0), 3, 9
    rows += [(8.0, 0.0, t, 3.0, 4.0, 5.0, 0.0, 0.5, 1.0), (8.0, 0.0, t, 5.0, 0.0, 3.0, 4.0, 0.5, 1.0),
             (8.0, 0.0, t, 3.0, 4.0, 0.0, 3.0, 0.5, 1.0), (8.0, 0.0, t, 4.0, 0.0, 10.0, 0.0, 0.5, 1.0),
             (8.0, 0.0, t, 4.0, 0.0, 7.0, 0.0, 0.5, 1.0), (8.0, 0.0, t, 4.0, 0.0, 13.0, 0.0, 0.5, 1.0)]
    # tcm on the 5e-4 floor: 0, one ulp below, exactly, one ulp above, above
    rows += [(8.0, 6.0, x, 9.0, 7.0, 12.0, 9.0, 0.3, 0.7)
             for x in (0.0, np.nextafter(5.0e-4, 0.0), 5.0e-4, np.nextafter(5.0e-4, 1.0), 1.0e-3)]
    # ends of the mtn_lim ramp: ustar = 0 (u1 = v1 = 0) makes base_gust = ff10m = lim, 1.5 lim, 2 lim (lim 20, 100)
    rows += [(s, 0.0, t, 0.0, 0.0, 15.0, 0.0, 0.4, 1.0) for s in (20.0, 30.0, 40.0, 100.0, 150.0, 200.0)]
    # axis-aligned winds
    rows += [(0.0, 7.0, t, 0.0, 9.0, 0.0, 14.0, 0.2, 0.5), (7.0, 0.0, t, 9.0, 0.0, 14.0, 0.0, 0.2, 0.5),
             (0.0, -7.0, t, 0.0, -9.0, 0.0, -14.0, 0.2, 0.5), (-7.0, 0.0, t, -9.0, 0.0, -14.0, 0.0, 0.2, 0.5)]
    arrays = (u10, v10, tcm, u1, v1, uenv, venv, fr_oce, mtn)
    nspecial = _rows(arrays, rows)
    return dict(zip(GUST_NAMES, arrays)), nspecial


def con_gust_inputs(seed=12, n=4096):
    rng = np.random.default_rng(seed)
    a = [rng.uniform(-40.0, 40.0, n) for _ in range(4)]    # u_850, u_950, v_850, v_950
    rows = [(0.0,) * 4, (-0.0,) * 4,
            (3.0, 5.0, 4.0, 0.0), (5.0, 3.0, 0.0, 4.0),    # equal speeds, different directions
            (3.0, 6.0, 4.0, 8.0), (6.0, 3.0, 8.0, 4.0),    # shear -5 (clipped) and +5
            (0.0, 0.0, 9.0, 4.0), (9.0, 4.0, 0.0, 0.0), (-9.0, 4.0, 0.0, 0.0), (0.0, 0.0, -9.0, -4.0)]
    nspecial = _rows(a, rows)
    return dict(zip(("u_850", "u_950", "v_850", "v_950"), a)), nspecial


# ---------------------------------------------------------------- humidity (rel_hum, rel_hum_ifs, vap_pres)
def humidity_inputs(seed=13, ncol=64, nlev=64):
    rng = np.random.default_rng(seed)
    temp = rng.uniform(180.0, 320.0, (ncol, nlev))
    temp[:, 8:24] = rng.uniform(T3 - 23.0, T3, (ncol, 16))      # IFS mixed-phase interval
    qv = 10.0 ** rng.uniform(-7.0, -1.5, (ncol, nlev))           # up to 0.03; RH from ~0 to far above 100 %
    exner = rng.uniform(0.3, 1.02, (ncol, nlev))
    pres = rng.uniform(1.0e3, 1.05e5, (ncol, nlev))              # for vap_pres only
    ti, tlow = 250.16, T3 - 23.0     # rel_hum_ifs: PARAMETER t_i and the branch limit t3-23._wp differ by one ulp
    spec = [T3, np.nextafter(T3, 0.0), np.nextafter(T3, 1e3), tlow, np.nextafter(tlow, 0.0),
            np.nextafter(tlow, 1e3), ti, np.nextafter(ti, 0.0), T3 - 0.01, T3 - 40.0, 180.0, 320.0]
    for j, x in enumerate(spec):                                 # columns 0 .. 3: the threshold temperatures
        temp[0:4, 30 + j] = x
    exner[1, 30:42] = 1.0                                        # exner == 1 (pres = p0ref)
    qv[2, 30:42] = 0.0
    qv[0, 0], qv[0, 1], exner[0, 1] = 0.0, 0.03, 1.0
    return dict(temp=temp, qv=qv, exner=exner, pres=pres)


def swdir_inputs(seed=14, n=4096):
    rng = np.random.default_rng(seed)
    albedo, swdifd, sobs = rng.uniform(0.0, 0.95, n), rng.uniform(0.0, 500.0, n), rng.uniform(0.0, 1000.0, n)
    rows = [(0.0, z1, z2) for z1 in (0.0, -0.0) for z2 in (0.0, -0.0)]
    rows += [(0.0, 120.0, 400.0), (0.5, 120.0, 400.0), (0.999999, 120.0, 400.0),
             (np.nextafter(1.0, 0.0), 120.0, 400.0), (0.25, 0.0, 400.0), (0.25, 120.0, 0.0), (0.07, 300.0, 100.0)]
    nspecial = _rows((albedo, swdifd, sobs), rows)
    return dict(albedo=albedo, swdifd_s=swdifd, sobs=sobs), nspecial


# ---------------------------------------------------------------- virtual_temp
# The five argument sets of ICON's callers (mo_initicon.f90:1091-1131): 1 = passed, 0 = absent
VT_SETS = {"qv": (0, 0, 0, 0, 0, 0), "qv_qc_qi": (1, 1, 0, 0, 0, 0), "qv_qc_qi_qr_qs": (1, 1, 1, 1, 0, 0),
           "graupel": (1, 1, 1, 1, 1, 0), "twomom": (1, 1, 1, 1, 1, 1)}      # order qc, qi, qr, qs, qg, qh


def virtual_temp_inputs(seed=15, ncol=16, nlev=20, nblks=2, npromz=13):
    rng = np.random.default_rng(seed)
    shp = (ncol, nlev, nblks)
    fx = dict(temp=rng.uniform(190.0, 310.0, shp), qv=10.0 ** rng.uniform(-6.0, -1.7, shp))
    for name, scale in zip(("qc", "qi", "qr", "qs", "qg", "qh"), (5e-4, 2e-4, 3e-4, 2e-4, 1e-4, 5e-5)):
        q = scale * rng.uniform(0.0, 1.0, shp) ** 3
        q[rng.uniform(size=shp) < 0.4] = 0.0
        fx[name] = q
    fx["qv"][0, 0, 0] = 0.0
    return dict(fx, ncol=ncol, nlev=nlev, nblks=nblks, npromz=npromz)


# ---------------------------------------------------------------- set_qnc / set_qni / set_qnr / set_qns
def set_qn_inputs(seed=16, n=4096):
    rng = np.random.default_rng(seed)
    x = 10.0 ** rng.uniform(-30.0, -2.0, n) * np.where(rng.uniform(size=n) < 0.3, -1.0, 1.0)
    spec = [0.0, -0.0, 1.0e-20, np.nextafter(1.0e-20, 0.0), np.nextafter(1.0e-20, 1.0), -1.0e-20, 1.0e-25, 1.0e-3]
    x[: len(spec)] = spec
    return dict(x=x), len(spec)


# ---------------------------------------------------------------- tracer_add_phytend
# init_tracer_settings, mo_advection_utils.f90:362-528.  iqv..iqs = 1..5 always; mass tracers are 1..iqm_max;
# number tracers are iqni..ininact; gscp 8 adds the 132 SBM bins at 8..139.  0 = tracer absent.  ICON allows
# further tracers after these (TKE, CO2, ...: iqt and up): a case appends `extra` (0, 1 or 2) such tracers,
# which the routine must never touch (review rounds 3 and 4).
LAYOUTS = {
    1: dict(ntracer=5, iqm_max=5, nqtendphy=3),
    2: dict(ntracer=6, iqm_max=6, nqtendphy=3),
    3: dict(ntracer=7, iqm_max=5, nqtendphy=3, iqni=6, ininact=7),
    4: dict(ntracer=14, iqm_max=7, nqtendphy=3, iqni=8, iqnr=9, iqns=10, iqnc=13, ininact=14),
    7: dict(ntracer=16, iqm_max=9, nqtendphy=3, iqni=10, iqnr=11, iqns=12, iqnc=15, ininact=16),
    8: dict(ntracer=146, iqm_max=7, nqtendphy=73, iqni=140, iqnr=141, iqns=142, iqnc=145, ininact=146),
}
NBIN = 132
# name -> settings.  Defaults: convection on, no detrainment, accumulation on, kstart_moist 1, pdtime 600 s,
# all columns, one extra tracer, tracer layout of the case's own inwp_gscp.  `layout` differs from `gscp` in a
# nested set-up: ICON takes the layout of the highest inwp_gscp of all domains (mo_advection_utils.f90:384).
# partial: 1 = columns 3..ncol-4 (8 columns: 2..6), 2 = columns 1..ncol-5 (a last, partly filled block).
# Every switch is varied against at least one other (review rounds 1-4).
PHYTEND_CASES = {
    "gscp1": dict(gscp=1),
    "gscp1_detrain": dict(gscp=1, ldetrain=1),
    "gscp2_kstart5_noacc": dict(gscp=2, kstart=5, lacc_avg=0),
    "gscp2_detrain": dict(gscp=2, ldetrain=1),
    "gscp2_twomom_layout_detrain_partial": dict(gscp=2, layout=4, ldetrain=1, partial=1),
    "gscp3": dict(gscp=3, extra=2),
    "gscp3_twomom_layout_detrain_zxiconv2_kstart5_partial": dict(gscp=3, layout=4, ldetrain=1,
                                                                  zxiconv=2.0 * ZXICONV, kstart=5, partial=2),
    "twomom": dict(gscp=4, l2moment=1, extra=0),
    "twomom_lwf_detrain_kstart5": dict(gscp=7, l2moment=1, ldetrain=1, kstart=5, extra=2),
    "twomom_detrain_dt1": dict(gscp=4, l2moment=1, ldetrain=1, pdtime=1.0),
    "twomom_gscp4_lwf_layout_detrain_partial": dict(gscp=4, layout=7, l2moment=1, ldetrain=1, partial=1),
    "sbm_detrain_kstart5_partial": dict(gscp=8, ncol=8, ldetrain=1, kstart=5, partial=1),
    "sbm_l2moment_noconv": dict(gscp=8, ncol=8, conv=0, l2moment=1),
    "noconv_gscp3_kstart5_partial": dict(gscp=3, conv=0, kstart=5, partial=2),
    "noconv_twomom_detrain_art": dict(gscp=4, conv=0, l2moment=1, ldetrain=1, lart=1, lart_conv=1, nconv_tracer=2),
    "art1_kstart5_partial": dict(gscp=1, lart=1, lart_conv=1, nconv_tracer=1, kstart=5, partial=1),
    "art_noconvtr": dict(gscp=1, lart=1, lart_conv=0, nconv_tracer=2),
    "art_lartoff": dict(gscp=1, lart=0, lart_conv=1, nconv_tracer=2),
}
PHYTEND_DEFAULT = dict(conv=1, ldetrain=0, l2moment=0, lacc_avg=1, lart=0, lart_conv=0, nconv_tracer=0, kstart=1,
                       pdtime=600.0, ncol=32, nlev=20, partial=0, zxiconv=ZXICONV, extra=1, layout=0)


def exact_cancel(x, dt):
    """t with fl(dt*t) == x, so that x + dt*(-t) is exactly zero in IEEE double (0 where none is found)."""
    t = x / dt
    for _ in range(8):
        bad = dt * t != x
        if not bad.any():
            return t
        small = np.abs(dt * t) < np.abs(x)
        t = np.where(bad & small, np.nextafter(t, np.copysign(np.inf, x)), np.where(bad, np.nextafter(t, 0.0), t))
    return np.where(dt * t == x, t, 0.0 * x)


def phytend_inputs(name):
    """Inputs of one tracer_add_phytend case.  Columns come in 8 equal groups (ncol/8 each):
    0 nothing to clip; 1 hydrometeors over-consumed low down (vapour absorbs it); 2 vapour itself
    negative, rain large; 3 rain exhausted, snow reduced; 4 rain and snow exhausted; 5 exact
    cancellation rho*q + dt*tend == 0; 6 signed zeros; 7 everything over-consumed with some negative
    vapour coming in, or (pdtime 1) the 1e-20 arguments of set_qnr / set_qns.  Without convection
    there are tiny negative vapour values in every group."""
    st = dict(PHYTEND_DEFAULT, **PHYTEND_CASES[name])
    lay = dict(dict(iqni=0, iqnr=0, iqns=0, iqnc=0, ininact=0), **LAYOUTS[st["layout"] or st["gscp"]])
    ncol, nlev, dt, mmax = st["ncol"], st["nlev"], st["pdtime"], lay["iqm_max"]
    nt = lay["ntracer"] + st["extra"]
    rng = np.random.default_rng(1000 + sorted(PHYTEND_CASES).index(name))
    shp = (ncol, nlev)
    sig = (np.arange(nlev) + 0.5) / nlev                                     # 0 = model top
    rho = (0.05 + 1.2 * sig ** 1.5)[None, :] * rng.uniform(0.95, 1.05, shp)
    ddqz = (2000.0 * (1.0 - sig) ** 2 + 20.0)[None, :] * rng.uniform(0.9, 1.1, shp)
    grp = (np.arange(ncol) * 8) // ncol

    def hyd(scale):
        q = scale * rng.uniform(0.0, 1.0, shp) ** 3
        q[rng.uniform(size=shp) < 0.35] = 0.0
        return q
    tr = np.zeros(shp + (nt,))
    tr[:, :, 0] = (1.0e-6 + 1.5e-2 * sig ** 3)[None, :] * rng.uniform(0.5, 1.2, shp)
    for i, s in zip(range(1, mmax), (5e-4, 2e-4, 3e-4, 2e-4, 1e-4, 1e-4, 5e-5, 5e-5)):
        tr[:, :, i] = hyd(s)
    for i in range(mmax, nt):                                               # bins (gscp 8) and numbers
        if st["gscp"] == 8 and i < mmax + NBIN:
            tr[:, :, i] = hyd(1.0e-6)
        else:
            tr[:, :, i] = 10.0 ** rng.uniform(0.0, 7.0, shp) * (rng.uniform(size=shp) > 0.2)
    # transport noise: tiny negatives (the reason for ICON's extra clipping loops), not in qv
    neg = rng.uniform(size=tr.shape) < 0.08
    neg[:, :, 0] = False
    tr[neg] = -(10.0 ** rng.uniform(-17.0, -12.0, int(neg.sum())))
    if lay["iqni"]:                                                         # clearly negative numbers too
        num = tr[:, :, lay["iqni"] - 1:lay["ininact"]]                      # view
        big = rng.uniform(size=num.shape) < 0.05
        num[big] = -(10.0 ** rng.uniform(-3.0, 2.0, int(big.sum())))
    for i in range(lay["ntracer"], nt):                                     # the extra tracers: never clipped
        big = rng.uniform(size=shp) < 0.1
        tr[big, i] = -(10.0 ** rng.uniform(-3.0, 2.0, int(big.sum())))

    rq = rho[:, :, None] * tr[:, :, :5]                                     # rho*q as the Fortran forms it
    tend = rq / dt * rng.uniform(-0.5, 0.5, shp + (5,))
    grow = (tr[:, :, :5] == 0.0) & (rng.uniform(size=shp + (5,)) < 0.5)     # detrainment into empty cells
    tend[grow] = rng.uniform(0.0, 1.0e-8, int(grow.sum()))
    rain, snow = rng.uniform(0.0, 5.0e-4, ncol), rng.uniform(0.0, 5.0e-4, ncol)
    rain[::5], snow[1::5] = 0.0, 0.0

    for c in np.flatnonzero(grp == 0):                                      # nothing to clip
        tr[c, :, :5] = np.abs(tr[c, :, :5])
        tend[c] = rho[c][:, None] * tr[c, :, :5] / dt * rng.uniform(-0.5, 0.5, (nlev, 5))
    low = sig > 0.5
    for c in np.flatnonzero(grp == 1):                                      # over-consume hydrometeors low down
        for i in range(1, 5):
            f = rng.uniform(1.05, 1.3, nlev)          # small enough that the vapour never runs out
            tend[c, low, i] = np.where(tr[c, low, i] > 0.0, -f[low] * rho[c, low] * tr[c, low, i] / dt,
                                       -rng.uniform(1e-12, 1e-10, int(low.sum())))
    up = slice(2, 5) if st["kstart"] == 1 else slice(5, 8)                  # three upper levels inside the loop
    for c in np.flatnonzero((grp >= 2) & (grp <= 4)):                       # vapour itself over-consumed
        tend[c, up, 0] = -rng.uniform(1.5, 3.0, 3) * rho[c, up] * tr[c, up, 0] / dt
        est = np.sum(ddqz[c, up] / dt * (rho[c, up] * tr[c, up, 0] + dt * tend[c, up, 0]))   # design estimate only
        assert est < 0.0
        if grp[c] == 2:
            rain[c], snow[c] = -est * rng.uniform(20.0, 200.0), -est * rng.uniform(1.0, 50.0)
        elif grp[c] == 3:
            rain[c], snow[c] = -est * rng.uniform(0.05, 0.3), -est * rng.uniform(20.0, 200.0)
        else:
            rain[c], snow[c] = -est * rng.uniform(0.0, 0.1), -est * rng.uniform(0.0, 0.1)
    for c in np.flatnonzero(grp == 5):                                      # exact cancellation
        tr[c, :, :5] = np.abs(tr[c, :, :5])
        x = rho[c][:, None] * tr[c, :, :5]
        sel = rng.uniform(size=x.shape) < 0.6
        tend[c][sel] = -exact_cancel(x, dt)[sel]
    for c in np.flatnonzero(grp == 6):                                      # signed zeros
        qv_keep = tr[c, :, 0].copy()
        tr[c, :, :5] = np.where(np.arange(nlev)[:, None] % 2 == 0, 0.0, -0.0)
        tend[c] = np.where(np.arange(nlev)[:, None] % 4 < 2, 0.0, -0.0)
        tr[c, :, 0] = np.where(np.arange(nlev) % 3 == 0, tr[c, :, 0], qv_keep)   # two levels in three keep vapour
        rain[c], snow[c] = 0.0, -0.0
    for c in np.flatnonzero(grp == 7):
        if dt == 1.0:                                                       # arguments of set_qnr / set_qns
            v = np.array([1.0e-20, np.nextafter(1.0e-20, 0.0), np.nextafter(1.0e-20, 1.0), 1.0e-25, 0.0, -0.0,
                          -1.0e-12, 1.0e-12, -1.0e-20, 1.0e-19, 5.0e-21, 1.0e-6, -1.0e-6, 1.0e-20, 2.0e-20, 0.0,
                          1.0e-30, 1.0e-10, -1.0e-30, 3.0e-20])[:nlev]
            tend[c, :v.size, 3], tend[c, :v.size, 4] = v, v[::-1]
            tend[c, :, 1], tend[c, :, 2] = -np.abs(tend[c, :, 1]) - 1.0e-9, -np.abs(tend[c, :, 2]) - 1.0e-9
        else:
            tend[c] = -rng.uniform(1.5, 4.0, tend[c].shape) * np.abs(rho[c][:, None] * tr[c, :, :5]) / dt - 1e-12
            tend[c, :, 0] = -0.2 * rho[c] * tr[c, :, 0] / dt
            lev = rng.uniform(size=nlev) < 0.25                              # negative vapour coming in
            tr[c, lev, 0] = -(10.0 ** rng.uniform(-17.0, -12.0, int(lev.sum())))
    if not st["conv"]:                       # without convection qv itself only meets the last clip (iq_start = 1)
        negv = rng.uniform(size=shp) < 0.06
        tr[negv, 0] = -(10.0 ** rng.uniform(-17.0, -12.0, int(negv.sum())))

    nconv = 2
    conv = 10.0 ** rng.uniform(-9.0, -6.0, shp + (nconv,)) * (rng.uniform(size=shp + (nconv,)) > 0.2)
    conv_tend = rho[:, :, None] * conv / dt * rng.uniform(-2.0, 1.0, shp + (nconv,))
    acc = {k: rng.uniform(0.0, 50.0, ncol) for k in ("rain_con", "snow_con", "prec_con", "prec_con_d")}
    # the corrected rates are INOUT: distinct incoming values show where ICON leaves them alone (review round 6)
    acc["rain_con_rate_corr"] = rng.uniform(1.0e-3, 2.0e-3, ncol)
    acc["snow_con_rate_corr"] = rng.uniform(2.0e-3, 3.0e-3, ncol)
    iqbin = np.zeros(NBIN, dtype=np.int32)
    if st["gscp"] == 8:
        iqbin[:] = 7 + np.arange(1, NBIN + 1)                               # mo_advection_utils.f90:506-507
    istart, iend = (1, ncol)
    if st["partial"] == 1:                   # asymmetric, so that neither bound follows from the other
        istart, iend = (3, ncol - 4) if ncol >= 16 else (2, ncol - 2)
    elif st["partial"] == 2:                 # a last, partly filled block
        istart, iend = 1, ncol - 5
    settings = dict(inwp_gscp=st["gscp"], inwp_convection=st["conv"], ldetrain_conv_prec=st["ldetrain"],
                    l2moment=st["l2moment"], lcalc_acc_avg=st["lacc_avg"], lart=st["lart"], lart_conv=st["lart_conv"],
                    nconv_tracer=st["nconv_tracer"], kstart_moist=st["kstart"], iqv=1, iqc=2, iqi=3, iqr=4, iqs=5,
                    iqni=lay["iqni"], ininact=lay["ininact"], iqm_max=mmax, iqnc=lay["iqnc"], iqnr=lay["iqnr"],
                    iqns=lay["iqns"], nqtendphy=lay["nqtendphy"], iqbin=iqbin, pdtime=dt, dt_loc=0.25 * dt,
                    zxiconv=st["zxiconv"], i_startidx=istart, i_endidx=iend, kend=nlev, nextra=st["extra"])
    if st["l2moment"]:                       # W3 (GLM): no unset (0) number index may be dereferenced
        assert min(lay["iqni"], lay["iqnr"], lay["iqns"], lay["iqnc"], lay["ininact"]) > 0
    inputs = dict(rho=rho, ddqz_z_full=ddqz, tracer=tr, ddt_tracer_pconv=tend, rain_con_rate=rain,
                  snow_con_rate=snow, conv_tracer=conv, conv_tracer_tend=conv_tend, group=grp.astype(np.int32),
                  **acc)
    return inputs, settings


# ---------------------------------------------------------------- inversion_height_index
INV_NLEV = 30
INV_LIM64 = GRAV / CPD * 2.0                      # mo_util_phys.f90:881, evaluated in double ...
INV_LIM32 = float(np.float32(INV_LIM64))          # ... and stored in the default-REAL lapse_lim (:873)


def _theta_to_te(theta, z):
    exner = np.exp(-z / 8000.0 * (RD / CPD))      # plausible Exner profile (inputs only)
    return theta * exner, exner


def inversion_inputs(seed, ncol=64, ztop_agl=20000.0):
    """Random columns, 8 engineered types by column % 8 (W12)."""
    nlev = INV_NLEV
    rng = np.random.default_rng(seed)
    zsurf = rng.uniform(0.0, 1500.0, ncol)
    zsurf[::7] = 0.0
    eta = np.linspace(1.0, 0.0, nlev) ** 2.2
    zagl = (10.0 + (ztop_agl - 10.0) * eta)[None, :] * rng.uniform(0.97, 1.03, (ncol, 1))
    z = zsurf[:, None] + zagl
    g = rng.uniform(1.0e-3, 6.0e-3, (ncol, nlev - 1))          # layer k: between levels k and k+1 [K/m]
    qc = np.zeros((ncol, nlev))
    lower = zagl[:, 1:]                                         # height of the lower level of each layer
    top = 0.9 * zagl[:, 0]

    def pick(c, lo, hi):
        cand = np.flatnonzero((lower[c] > min(lo, 0.3 * top[c])) & (lower[c] < min(hi, top[c])))
        return int(rng.choice(cand[(cand >= 2) & (cand <= nlev - 4)]))
    for c in range(ncol):
        kind = c % 8
        if kind == 1:
            g[c, pick(c, 150.0, 2500.0)] = rng.uniform(0.03, 0.08)
        elif kind == 2:
            g[c, lower[c] < 100.0] = rng.uniform(0.03, 0.08)
        elif kind == 3:
            n3 = int((lower[c] > 3100.0).sum())
            g[c, lower[c] > 3100.0] = rng.uniform(0.03, 0.08, n3)
        elif kind == 4:
            g[c, pick(c, 150.0, 1000.0)] = rng.uniform(0.03, 0.08)
            g[c, pick(c, 1200.0, 2700.0)] = rng.uniform(0.03, 0.08)
        elif kind == 5:                       # a sub-threshold layer that cloud water below it pushes over
            k = pick(c, 150.0, 900.0)
            g[c, k] = rng.uniform(0.012, 0.018)
            qc[c, k + 1:k + 4] = rng.uniform(5.0e-4, 1.5e-3, qc[c, k + 1:k + 4].size)
        elif kind == 6:
            k = pick(c, 400.0, 2200.0)
            g[c, k - 1:k + 2] = np.roll([0.03, 0.06, 0.04], c // 8)
        elif kind == 7:
            g[c] = rng.uniform(0.0, 0.05, nlev - 1)
    theta = np.empty((ncol, nlev))
    theta[:, -1] = rng.uniform(285.0, 300.0, ncol)
    for k in range(nlev - 2, -1, -1):
        theta[:, k] = theta[:, k + 1] + g[:, k] * (z[:, k] - z[:, k + 1])
    te, exner = _theta_to_te(theta, z)
    return dict(z=z, zsurf=zsurf, qc=qc, te=te, exner=exner)


# exact grid: heights above the base ZS, bottom-up; 128 m spacing from 100 m to 2788 m, levels at 100 and 3000
_EXACT_AGL = [16.0, 48.0, 100.0] + [100.0 + 128.0 * m for m in range(1, 22)] + [3000.0 + 128.0 * m for m in range(6)]
ZS = 512.0


def _exact_column(strong, zsurf):
    """te with dyadic steps: 0.5 K per layer; `strong` = {ICON index of the layer's UPPER level: step in K}."""
    nlev = INV_NLEV
    z = ZS + np.array(_EXACT_AGL[::-1])
    te = np.empty(nlev)
    te[-1] = 288.0
    for k in range(nlev - 2, -1, -1):          # 0-based level k is ICON level k+1
        te[k] = te[k + 1] + strong.get(k + 1, 0.5)
    return z, te, zsurf


def _grad(z, te, c, lev):
    """Gradient of the layer whose upper level is ICON level `lev`, formed as the oracle forms it."""
    return (te[c, lev - 1] - te[c, lev]) / (z[c, lev - 1] - z[c, lev])


def inversion_exact_inputs():
    """exner = 1, qc = 0: theta_l = te exactly and the 128 m layers give exact gradients (W12).
    ICON level 28 is at 100 m, level 6 at 3000 m above the base ZS; the layer (27, 28) is the first candidate."""
    s4 = 4.0                                    # 4 K / 128 m = 0.03125 K/m > 2g/cpd = 0.0195
    hi = max(INV_LIM32, INV_LIM64) * (1.0 + 2.0 ** -20) * 128.0
    lo = min(INV_LIM32, INV_LIM64) * (1.0 - 2.0 ** -20) * 128.0
    cols = [
        ({27: s4}, ZS), ({27: s4}, ZS - 1.0), ({27: s4}, ZS + 1.0),       # 0-2: z(28) == / > / < 100 + zsurf
        ({26: s4, 25: s4}, ZS),                                             # 3: plateau (d2 == d3, then d2 == d1)
        ({26: s4, 25: s4 + 2.0 ** -30}, ZS), ({26: s4 + 2.0 ** -30, 25: s4}, ZS),   # 4, 5: upper / lower larger
        ({5: s4}, ZS), ({5: s4}, ZS - 1.0), ({5: s4}, ZS + 1.0),          # 6-8: z(6) == / > / < 3000 + zsurf
        ({26: hi}, ZS), ({26: lo}, ZS),                                     # 9, 10: just outside the f32/f64 gap
        ({}, ZS), ({20: s4}, ZS), ({20: s4, 12: 8.0}, ZS),                 # 11-13: none; one; two (lowest wins)
        ({28: s4}, ZS), ({29: s4}, ZS),                                     # 14, 15: layers the search never tests
        ({27: s4, 28: 2.0}, ZS - 1.0),          # 16: first candidate, but the layer BELOW it is stronger (2 K / 52 m)
    ]
    out = [_exact_column(s, zs) for s, zs in cols]
    z, te, zsurf = (np.array([o[i] for o in out]) for i in range(3))
    assert _grad(z, te, 9, 26) > max(INV_LIM32, INV_LIM64) and _grad(z, te, 10, 26) < min(INV_LIM32, INV_LIM64)
    assert _grad(z, te, 3, 26) == _grad(z, te, 3, 25) == 0.03125                       # exact tie
    assert _grad(z, te, 4, 26) < _grad(z, te, 4, 25) and _grad(z, te, 5, 26) > _grad(z, te, 5, 25)
    assert z[0, 27] == 100.0 + zsurf[0] and z[6, 5] == 3000.0 + zsurf[6]
    assert _grad(z, te, 16, 28) > _grad(z, te, 16, 27) > max(INV_LIM32, INV_LIM64)
    return dict(z=z, zsurf=zsurf, qc=np.zeros_like(z), te=te, exner=np.ones_like(z))


_MID = 0.5 * (INV_LIM32 + INV_LIM64)
# (ICON index of the strong layer's upper level, zsurf, gradient): four columns at the midpoint of the two
# thresholds and one EXACTLY on the float32 one (the comparison is a strict >; review round 4)
F32EDGE_COLUMNS = ((26, ZS, _MID), (24, ZS, _MID), (20, ZS - 1.0, _MID), (15, ZS + 1.0, _MID), (26, ZS, INV_LIM32))


def inversion_f32edge_inputs():
    """Columns whose only strong gradient lies in (float64 limit, float32 limit] (V7): the unpromoted
    build finds no inversion, the promoted one does."""
    out = [_exact_column({lev: grad * 128.0}, zs) for lev, zs, grad in F32EDGE_COLUMNS]
    z, te, zsurf = (np.array([o[i] for o in out]) for i in range(3))
    lo, hi = sorted((INV_LIM32, INV_LIM64))
    for c, (lev, _, grad) in enumerate(F32EDGE_COLUMNS):
        assert lo < _grad(z, te, c, lev) <= hi, (lev, _grad(z, te, c, lev), lo, hi)
    assert _grad(z, te, 4, 26) == INV_LIM32 == hi          # exactly representable: 128 m layer, float32 value
    return dict(z=z, zsurf=zsurf, qc=np.zeros_like(z), te=te, exner=np.ones_like(z))


# ---------------------------------------------------------------- band fixtures (stage C, vote B7)
# One group of columns per smoothing switch of the JAX port, placed INSIDE the band of its default width, so
# that the smooth default differs from ICON there and nowhere else.  ICON itself has no bands: the oracle
# outputs are its hard form.  The one-sided bands are 0 < x < 0.01*scale (TS = x over the band width), the
# two-sided ones |a - b| < 0.01*(|a| + |b|)/2 (SS = (a - b) over the half width).
TS, SS = (0.1, 0.33, 0.6, 0.9), (-0.8, -0.3, 0.1, 0.6)


def _table(rows, names):
    """rows = [(switch, {input: value})]: the switch labels and one array per input."""
    return dict({k: np.array([r[1][k] for r in rows]) for k in names}), np.array([r[0] for r in rows])


def band_gust_inputs():
    base = dict(u_10m=4.0, v_10m=0.0, tcm=2.0e-3, u1=5.0, v1=0.0, u_env=9.0, v_env=0.0, fr_oce=0.5, mtnmask=1.0)
    rows = [("uadd_sso_max0", dict(base, u_env=5.0 * (1.0 + 0.02 * t))) for t in TS]
    rows += [("offset_max0", dict(base, u1=4.0, u_env=10.0 - 0.12 * t, u_10m=8.0)) for t in TS]     # itune 2 only
    rows += [("gust_nonlin_min2", dict(base, u_10m=20.0 + 0.1 * s)) for s in SS]                     # itune 1
    rows += [("gust_nonlin_max0", dict(base, u_10m=10.0 + 0.2 * t)) for t in TS]                     # itune 1
    still = dict(base, u1=0.0, u_env=15.0)                        # u* = 0: base_gust = ff10m
    rows += [("mtn_lim_min1", dict(still, u_10m=20.0 + 0.2 * s)) for s in SS]                        # lim 20
    rows += [("mtn_lim_max0", dict(still, u_10m=40.0 - 0.8 * t)) for t in TS]                        # lim 20
    rows += [("tcm_floor", dict(base, tcm=5.0e-4 * (1.0 + 0.01 * s))) for s in SS]
    return _table(rows, GUST_NAMES)


def band_con_gust_inputs():
    return _table([("con_gust_max0", dict(u_850=10.0 * (1.0 + 0.02 * t), u_950=10.0, v_850=0.0, v_950=0.0))
                   for t in TS], ("u_850", "u_950", "v_850", "v_950"))


def band_humidity_inputs():
    """t3 +- 0.05 K, and a fine sweep of vapour across RH = 100 % at 290 K (band +-1 %)."""
    rows = [("t3_kink", dict(temp=T3 + 0.05 * s, qv=3.0e-3, exner=0.97)) for s in SS]
    rows += [("rh_cap", dict(temp=290.0, qv=q, exner=0.97)) for q in np.linspace(0.0128, 0.0140, 24)]
    return _table(rows, ("temp", "qv", "exner"))


BAND_PHYTEND_NLEV, BAND_LEV = 6, 3                                  # 0-based level that carries the switch


def band_phytend_inputs():
    """Two-moment layout with detrainment and ART on; every column is quiet (no tendency, nothing near a
    band) except for the one thing its label names."""
    lay = dict(dict(iqni=0, iqnr=0, iqns=0, iqnc=0, ininact=0), **LAYOUTS[4])
    labels = ("clip_qv", "clip_qc", "clip_qr", "vapour_deficit", "rain_max0", "snow_max0", "art_max0", "noise_mass",
              "noise_number", "set_qnr", "set_qns")
    booked = labels[:6]                                             # clips that book the remainder: two-sided band
    names = np.array([lab for lab in labels for _ in TS])
    ts = np.array([t for lab in labels for t in (SS if lab in booked else TS)])
    ncol, nlev, dt, k = names.size, BAND_PHYTEND_NLEV, 600.0, BAND_LEV
    shp = (ncol, nlev)
    rho, ddqz = np.full(shp, 0.8), np.full(shp, 250.0)
    tr, tend = np.zeros(shp + (lay["ntracer"],)), np.zeros(shp + (5,))
    tr[:, :, :7] = (8.0e-3, 2.0e-4, 1.0e-4, 1.5e-4, 1.2e-4, 5.0e-5, 4.0e-5)
    tr[:, :, 7:] = 1.0e4
    rain, snow = np.full(ncol, 2.0e-4), np.full(ncol, 1.0e-4)
    conv, conv_tend = np.full(shp + (1,), 1.0e-7), np.zeros(shp + (1,))
    for c, (lab, t) in enumerate(zip(names, ts)):
        # x = eps * mass; band half width 0.005*sqrt(2) masses (booked, two-sided) or 0.02 masses (one-sided)
        eps = (0.007 if lab in booked else 0.02) * t
        part = -(1.0 - eps)
        if lab.startswith("clip_"):
            i = dict(clip_qv=0, clip_qc=1, clip_qr=3)[lab]
            tend[c, k, i] = part * rho[c, k] * tr[c, k, i] / dt
        elif lab == "vapour_deficit":                  # over-consumed cloud water almost exhausts the vapour
            tr[c, k, 1] = 0.0
            tend[c, k, 1] = part * rho[c, k] * tr[c, k, 0] / dt
        elif lab in ("rain_max0", "snow_max0"):        # a deficit the vapour cannot pay at all
            tr[c, k, :2] = 0.0
            tend[c, k, 1] = -1.0e-6
            rate = 1.0e-6 * dt * (ddqz[c, k] / dt)
            rain[c] = rate * (1.0 + eps) if lab == "rain_max0" else 0.5 * rate
            if lab == "snow_max0":
                snow[c] = 0.5 * rate * (1.0 + eps)
        elif lab == "art_max0":
            conv_tend[c, k, 0] = part * rho[c, k] * conv[c, k, 0] / dt
        elif lab == "noise_mass":
            tr[c, k, 6] = 1.0e-9 * t                   # hail: only the last clip touches it
        elif lab == "noise_number":
            tr[c, k, 11] = 1.0e-9 * t                  # hail number
        else:
            tend[c, k, 3 if lab == "set_qnr" else 4] = 1.0e-9 * t / dt
    fx = dict(rho=rho, ddqz_z_full=ddqz, tracer=tr, ddt_tracer_pconv=tend, rain_con_rate=rain, snow_con_rate=snow,
              conv_tracer=conv, conv_tracer_tend=conv_tend, rain_con_rate_corr=np.full(ncol, 1.5e-3),
              snow_con_rate_corr=np.full(ncol, 2.5e-3), rain_con=np.full(ncol, 3.0), snow_con=np.full(ncol, 2.0),
              prec_con=np.full(ncol, 5.5), prec_con_d=np.full(ncol, 7.0))
    st = dict(inwp_gscp=4, inwp_convection=1, ldetrain_conv_prec=1, l2moment=1, lcalc_acc_avg=1, lart=1, lart_conv=1,
              nconv_tracer=1, kstart_moist=1, iqv=1, iqc=2, iqi=3, iqr=4, iqs=5, iqni=lay["iqni"],
              ininact=lay["ininact"], iqm_max=lay["iqm_max"], iqnc=lay["iqnc"], iqnr=lay["iqnr"], iqns=lay["iqns"],
              nqtendphy=lay["nqtendphy"], iqbin=np.zeros(NBIN, dtype=np.int32), pdtime=dt, dt_loc=0.25 * dt,
              zxiconv=ZXICONV, i_startidx=1, i_endidx=ncol, kend=nlev, nextra=0, switch=names)
    return fx, st


def band_inversion_inputs():
    """Columns of the exact grid: one strong layer whose test sits inside a band of 1 %."""
    s4 = 4.0
    rows = [("lapse_limit", {26: INV_LIM32 * (1.0 + 0.02 * t) * 128.0}, ZS) for t in TS]
    rows += [("above_zmin", {27: s4}, ZS - 2.0 * t) for t in TS]             # z(28) - zsurf = 100 + 2 t
    rows += [("above_zmax", {5: s4}, ZS - 60.0 * t) for t in TS]             # z(6) - zsurf = 3000 + 60 t
    rows += [("peak_above", {26: s4 * (1.0 + 0.02 * t), 25: s4}, ZS) for t in TS]
    rows += [("peak_below", {26: s4, 25: s4 * (1.0 + 0.02 * t)}, ZS) for t in TS]
    out = [_exact_column(strong, zs) for _, strong, zs in rows]
    z, te, zsurf = (np.array([o[i] for o in out]) for i in range(3))
    return (dict(z=z, zsurf=zsurf, qc=np.zeros_like(z), te=te, exner=np.ones_like(z)),
            np.array([r[0] for r in rows]))
