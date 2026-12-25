"""Synthetic fixtures of the nwp_radheat_zenith oracle (RULES.md "Fixture design").

Pure numpy.  ``const`` is the dict of ICON constants read back from the compiled library
(run_oracle.constants).  Every number here is a synthetic INPUT; nothing is a reference.

* radheat cases: one call each, KB = 32 columns x KLEV = 24 layers (one klev = 1 case).
* zenith cases: a SEQUENCE of calls run in one fresh process (the routines keep SAVE
  state: day of the last Fourier-series evaluation and the saved solar constant; vote D5).
"""
import numpy as np

KB, KLEV, NZEN = 32, 24, 48
# ICON namelist defaults: izenith 4, islope_rad 0, isolrad 1, cos_zenith_fixed 0.5
# (mo_radiation_nml.f90:271,278,302,303); zenithang 38 (mo_nh_testcases_nml.f90:270).
# tsi_radt, lat_scm, lon_scm, nhori are synthetic.
SETTINGS = dict(izenith=4, islope_rad=0, isolrad=1, tsi_radt=1361.371, cos_zenith_fixed=0.5,
                zenithang=38.0, scm=0, lat_scm=36.605, lon_scm=-97.485, nhori=24)

# --------------------------------------------------------------------------- zenith


def zenith_grid(seed, nhori, n=NZEN):
    """Cell centres [rad] with both poles, the equator and the date line; slopes; horizon [deg]."""
    rng = np.random.default_rng(seed)
    lat = rng.uniform(-np.pi / 2, np.pi / 2, n)
    lon = rng.uniform(-np.pi, np.pi, n)
    lat[:7] = [-np.pi / 2, np.pi / 2, 0.0, np.deg2rad(66.5), -np.deg2rad(66.5), np.deg2rad(23.44), -np.deg2rad(89.9)]
    lon[:7] = [0.0, np.pi, -np.pi, 0.0, 1.0, -2.0, 3.0]
    slope_ang = rng.uniform(0.0, 1.2, n)
    slope_ang[::6] = 0.0
    slope_azi = rng.uniform(-np.pi, np.pi, n)
    horizon = rng.uniform(0.0, 35.0, (n, 1, nhori))
    horizon[::5] = 0.0
    horizon[3::7] = 60.0
    return dict(lat=lat, lon=lon, slope_ang=slope_ang[:, None], slope_azi=slope_azi[:, None], horizon=horizon)


def _c(t, inc_rad=1800.0, inc_heat=360.0, zsct=True, **over):
    return dict(t=float(t), inc_rad=float(inc_rad), inc_heat=float(inc_heat), zsct=bool(zsct), over=over)


def _h(t, zsct=True, **over):          # pre_radiation_nwp: p_inc_rad = dt_fastphy (mo_nh_interface_nwp.f90:1806)
    return _c(t, inc_rad=360.0, zsct=zsct, **over)


# name -> (routine, experiment start date, grid seed, calls).  Per-call settings override SETTINGS.
ZENITH = {
    # pre_radiation_nwp_steps ------------------------------------------------------------
    "steps_static": ("steps", "2021-03-20T00:00:00", 11,
                     [_c(0, zsct=z, izenith=i) for i in (0, 1, 2, 5, 6) for z in (True, False)]
                     + [_c(0, izenith=1, scm=1), _c(0, izenith=6, cos_zenith_fixed=0.866)]),
    "steps_izenith3": ("steps", "2021-03-20T00:00:00", 12,
                       [_c(0, izenith=3), _c(43200, 3600, 3600, izenith=3), _c(21600, zsct=False, izenith=3),
                        _c(900, 900, 360, izenith=3), _c(64800, izenith=3, scm=1)]),
    # first call, same day again (saved zsct), noon, an interval across midnight, the day after
    "steps_izenith4_day": ("steps", "2021-06-20T00:00:00", 13,
                           [_c(0), _c(1800), _c(41400), _c(85500), _c(87300)]),
    # FIRST call across midnight and across the year 2024 (leap, day 366) -> 2025: two recomputations
    "steps_izenith4_newyear": ("steps", "2024-12-31T21:00:00", 14,
                               [_c(9000, 3600, 600), _c(12600, 3600, 600)]),
    "steps_izenith4_isolrad2": ("steps", "2021-09-01T06:00:00", 15,
                                [_c(0, isolrad=2, tsi_radt=1361.2), _c(1800, isolrad=2, tsi_radt=1360.9)]),
    "steps_izenith4_nozsct": ("steps", "2021-06-20T00:00:00", 16, [_c(0, zsct=False), _c(85500, zsct=False)]),
    "steps_izenith4_scm": ("steps", "2021-06-20T00:00:00", 17, [_c(0, scm=1), _c(64800, scm=1)]),
    # NINT(900/360 = 2.5) = 3 (half away from zero); fractional milliseconds in INT(1000 t) (vote D14)
    "steps_izenith4_nint_ms": ("steps", "2021-12-21T11:00:00", 18,
                               [_c(1234.5678, 900, 360), _c(100.0007, 1.0011, 0.3337)]),
    # pre_radiation_nwp ------------------------------------------------------------------
    "heat_static": ("heat", "2021-03-20T00:00:00", 21,
                    [_h(0, izenith=i, islope_rad=s) for s in (0, 1, 2, 3) for i in (0, 1, 2, 6)]
                    + [_h(0, zsct=False, izenith=i) for i in (0, 1, 2, 6)] + [_h(0, izenith=1, scm=1)]),
    "heat_izenith3_5": ("heat", "2021-03-20T00:00:00", 22,
                        [_h(0, izenith=3), _h(30000, izenith=3), _h(30000, zsct=False, izenith=3),
                         _h(30000, izenith=3, islope_rad=3), _h(0, izenith=5), _h(0, zsct=False, izenith=5)]),
    # first call, same day (saved zsct), noon, the call whose midpoint is the next midnight, no zsct
    "heat_izenith4": ("heat", "2021-06-20T00:00:00", 23,
                      [_h(0), _h(360), _h(43200), _h(86220), _h(86580, zsct=False), _h(86940)]),
    "heat_izenith4_slope1": ("heat", "2021-06-20T00:00:00", 24,
                             [_h(t, islope_rad=1) for t in (0, 21600, 43200, 64800)]),
    "heat_izenith4_slope3": ("heat", "2021-06-20T00:00:00", 25,
                             [_h(t, islope_rad=3) for t in (0, 21600, 43200, 64800)]),
    "heat_izenith4_slope3_nhori7": ("heat", "2021-12-21T00:00:00", 26,
                                    [_h(t, islope_rad=3, nhori=7) for t in (10800, 43200, 75600)]),
    # islope_rad = 2 ("option was removed"): neither slope output is written (vote F3)
    "heat_izenith4_slope2": ("heat", "2021-06-20T00:00:00", 27, [_h(43200, islope_rad=2)]),
    "heat_izenith4_isolrad2": ("heat", "2021-09-01T06:00:00", 28,
                               [_h(0, isolrad=2, tsi_radt=1361.2), _h(360, isolrad=2, tsi_radt=1360.9)]),
    "heat_izenith4_scm": ("heat", "2021-06-20T00:00:00", 29, [_h(0, scm=1), _h(64800, scm=1, islope_rad=1)]),
    # first call WITHOUT zsct leaves the saved day untouched, so the second call computes zsct
    "heat_izenith4_nozsct_first": ("heat", "2024-12-31T23:00:00", 30, [_h(0, zsct=False), _h(360), _h(3600)]),
}

# --------------------------------------------------------------------------- radheat

SITE2_ABSENT = ("ptsfc_t", "albedo", "albedo_t", "trsol_clr_sfc", "list_land_count", "list_land_idx",
                "list_seawtr_count", "list_seawtr_idx", "list_seaice_count", "list_seaice_idx",
                "list_lake_count", "list_lake_idx", "gp_count_t", "idx_lst_t", "cosmu0_slp", "shading_mask",
                "use_trsolclr_sfc", "pflxsfcsw_os", "pflxsfcsw_tan_os", "pflxsfcsw_t", "pflxsfclw_t",
                "swflx_up_sfc_os", "swflx_up_sfc_tan_os", "swflx_par_sfc_tan_os", "swflx_clr_sfc")
NET4 = ("pflxsfcsw", "pflxsfclw", "pflxtoasw", "pflxtoalw")
# name -> generator keywords.  "absent": OPTIONAL arguments not passed.  Call site 1 / 2 =
# mo_nh_interface_nwp.f90:1896 (tiles) / :1985 (no surface scheme).
RADHEAT = {
    "rh_tiles": dict(seed=101),                                            # call site 1, defaults
    "rh_tiles_calc_trsolclr": dict(seed=102, use_trsolclr=False),          # :2100 parameterised trsolclr
    "rh_tiles_calc_trsolclr_absent": dict(seed=103, absent=("use_trsolclr_sfc", "swflx_clr_sfc", "swflxall")),
    "rh_tiles_slope1": dict(seed=104, slope=1),
    "rh_tiles_slope3": dict(seed=105, slope=3),
    "rh_onetile_lists": dict(seed=106, ntiles=1),                          # ntiles = 1 with tile fields
    "rh_onetile_lists_slope1": dict(seed=107, ntiles=1, slope=1),
    "rh_minimal": dict(seed=108, ntiles=1, absent=SITE2_ABSENT + ("swflxall",)),   # call site 2
    "rh_minimal_noflux": dict(seed=109, ntiles=1, absent=SITE2_ABSENT + NET4),
    "rh_no_nh_corr_absent": dict(seed=110, ntiles=1, nh_corr=None,
                                 absent=SITE2_ABSENT + ("opt_nh_corr", "pqc", "pqi", "ppres_ifc")),
    "rh_no_nh_corr_false": dict(seed=111, nh_corr=False),
    "rh_thresholds_klev1": dict(seed=112, klev=1, use_trsolclr=False, thresholds=True),
    "rh_subrange": dict(seed=113, jcs=3, jce=KB - 2),                      # vote F1
    "nan_dry_column": dict(seed=114, use_trsolclr=False, dry=True),        # vote D13
}
# Arrays the -fdefault-real-8 control must change (vote D8): everything downstream of the
# single-precision exponent `**0.15` at mo_radiation.f90:2100, i.e. the tile shortwave flux of
# the cases that compute trsolclr with tqv > 0.  Every other array must be bitwise equal.
R8_DIFF = {c: ("out_pflxsfcsw_t",) for c in
           ("rh_tiles_calc_trsolclr", "rh_tiles_calc_trsolclr_absent", "rh_thresholds_klev1")}
UNDEFINED_LW = ("pdtdtradlw", "pflxsfclw", "pflxtoalw")       # without opt_nh_corr: uninitialised zflxlw (vote D7)
FLOOR_COLS = (4, 12, 22, 27)                                   # columns built to hit the 0.1 tile-flux floor


def tile_layout(ntiles, jcs=1, jce=KB):
    """0-based column lists of the synthetic surface: land 0-17, lake 18-20, open water 21-28,
    sea ice 26-31 (26-28 carry both sea tiles); land tile 2 / 3 = every 2nd / 3rd land column."""
    def inr(lo, hi):
        a = np.arange(lo, hi)
        return a[(a >= jcs - 1) & (a <= jce - 1)]
    land = inr(0, 18)
    return dict(land=land, lake=inr(18, 21), seawtr=inr(21, 29), seaice=inr(26, 32),
                tiles=[land, land[land % 2 == 0], land[land % 3 == 0]][:ntiles])


def _exact_qv(target, dpg, side):
    """qv with fl(qv*dpg) == target (side 0), or the neighbouring product above (+1) / below (-1)."""
    q = target / dpg
    for _ in range(16):
        p = q * dpg
        if p == target:
            break
        q = np.nextafter(q, np.inf if p < target else -np.inf)
    else:
        return None
    while side and (q * dpg == target):
        q = np.nextafter(q, side * np.inf)
    return q


def _idx(a, n):                                    # Fortran index list: 1-based, zero padded
    out = np.zeros(n, np.int32)
    out[:a.size] = a + 1
    return out


def radheat_case(const, seed, klev=KLEV, ntiles=3, slope=0, nh_corr=True, use_trsolclr=True, absent=(),
                 dry=False, thresholds=False, jcs=1, jce=KB):
    n, k, g = KB, klev, const["grav"]
    rng = np.random.default_rng(seed)
    nw = 3 if ntiles > 1 else 0                    # mo_lnd_nwp_config.f90:236-241
    nt = ntiles + nw
    eta = np.linspace(0.0, 1.0, k + 1) ** 1.6
    ps, ptop = rng.uniform(5.0e4, 1.04e5, n), rng.uniform(1.0, 300.0, n)
    tqv_t = np.resize([0.2, 0.9, 3.0, 8.0, 12.0, 14.9, 15.1, 20.0, 40.0, 70.0], n) * rng.uniform(0.97, 1.03, n)
    lwp_t = np.resize([0.0, 0.0, 5.0e-4, 0.02, 0.1, 0.5, 1.2], n)
    crafted = {}
    if thresholds:                                 # klev = 1: tqv exactly 15 / 10 / 1 and its neighbours
        assert k == 1
        for c, (target, side) in enumerate((t, s) for t in (15.0, 10.0, 1.0) for s in (0, 1, -1)):
            for _ in range(500):
                q = _exact_qv(target, (ps[c] - ptop[c]) / g, side)
                if q is not None:
                    break
                ps[c] = rng.uniform(5.0e4, 1.04e5)
            else:
                raise SystemExit(f"no exact tqv = {target} found for column {c}")
            crafted[c] = (q, target, side)
    pres = ptop[:, None] + (ps - ptop)[:, None] * eta
    pres[:, -1], pres[:, 0] = ps, ptop
    dpg = (pres[:, 1:] - pres[:, :-1]) / g         # ICON's dpresg (:2058)
    mid = 0.5 * (eta[1:] + eta[:-1])
    w = (0.5 * (pres[:, 1:] + pres[:, :-1]) / ps[:, None]) ** 3
    qv = w * (tqv_t / np.sum(w * dpg, axis=1))[:, None]
    liq, ice = ((mid > 0.6) & (mid < 0.9)), ((mid > 0.25) & (mid < 0.5))
    if k == 1:
        liq, ice = np.array([True]), np.array([True])
    qc = liq * (lwp_t / np.sum(liq * dpg, axis=1))[:, None]
    qi = ice * (0.5 * lwp_t / np.sum(ice * dpg, axis=1))[:, None]
    for c, (q, _, _) in crafted.items():
        qv[c, 0] = q
    if dry:
        qv[:] = 0.0
    cosmu0 = np.resize([0.0, 1.0e-6, 0.01, 0.05, 0.2, 0.5, 0.8, 1.0, 0.0, 0.3, 0.07], n).copy()
    tsfc_tr = rng.permutation(np.resize([0.0, 5.0e-4, 0.01, 0.1, 0.3, 0.5, 0.7, 0.8], n))
    albedo = rng.uniform(0.05, 0.85, n)
    albedo_t = np.clip(albedo[:, None] + rng.uniform(-0.5, 0.5, (n, nt)), 0.02, 0.95)
    for c in FLOOR_COLS:                           # dark tile mean, bright tile, low sun, tr = trclr
        cosmu0[c], tsfc_tr[c], albedo[c], albedo_t[c, :] = 0.05, 0.6, 0.05, 0.95
    ttoa = np.maximum(tsfc_tr, rng.uniform(0.5, 0.95, n))
    ptrmsw = ttoa[:, None] - (ttoa - tsfc_tr)[:, None] * eta ** 2
    ptrmsw[:, -1] = tsfc_tr
    pflxlw = (-(240.0 + rng.uniform(-30.0, 30.0, n))[:, None] + (150.0 + rng.uniform(-40.0, 40.0, n))[:, None]
              * eta ** 1.5 + rng.normal(0.0, 2.0, (n, k + 1)))
    ptsfctrad = rng.uniform(230.0, 320.0, n)
    ptsfc = ptsfctrad + rng.uniform(-6.0, 6.0, n)
    ptsfc[::5] = ptsfctrad[::5]                    # no change of surface temperature
    for c in crafted:                              # the threshold columns need a change: it carries lwfac1 (G3)
        ptsfc[c] = ptsfctrad[c] - 3.5
    dn = tsfc_tr / (1.0 - albedo)                  # downward surface transmissivity
    diff = dn * rng.uniform(0.1, 1.0, n)
    diff[1::9] = dn[1::9] * 1.2 + 0.15             # diffuse > total: third operand of MAX(0.1, a, b) :1996
    trclr = np.minimum(1.0, tsfc_tr * rng.uniform(1.0, 1.6, n))
    for c in FLOOR_COLS:
        trclr[c] = tsfc_tr[c]
    zsct = 1330.0 + 80.0 * rng.uniform()
    fx = dict(
        pmair=dpg * rng.uniform(0.98, 1.02, (n, k)), pqv=qv, pi0=cosmu0 * zsct, pemiss=rng.uniform(0.9, 1.0, n),
        ptsfc=ptsfc, ptsfc_t=ptsfc[:, None] + rng.uniform(-10.0, 10.0, (n, nt)), ptsfctrad=ptsfctrad,
        pqc=qc, pqi=qi, ppres_ifc=pres, albedo=albedo, albedo_t=albedo_t,
        lwflx_up_sfc_rs=rng.uniform(150.0, 480.0, n), trsol_up_toa=rng.uniform(0.05, 0.6, n),
        trsol_up_sfc=dn * albedo, trsol_nir_sfc=dn * rng.uniform(0.4, 0.5, n),
        trsol_vis_sfc=dn * rng.uniform(0.45, 0.55, n), trsol_par_sfc=dn * rng.uniform(0.38, 0.46, n),
        trsol_dn_sfc_diff=diff, trsol_clr_sfc=trclr, cosmu0=cosmu0,
        cosmu0_slp=np.clip(cosmu0 + rng.uniform(-0.3, 0.5, n), 0.0, 1.0),
        shading_mask=(rng.uniform(size=n) > 0.3).astype(float) if slope == 3 else np.ones(n),
        ptrmsw=ptrmsw, pflxlw=pflxlw)
    lay = tile_layout(ntiles, jcs, jce)
    for nm in ("land", "seawtr", "seaice", "lake"):
        fx[f"list_{nm}_count"] = int(lay[nm].size)
        fx[f"list_{nm}_idx"] = _idx(lay[nm], n)
    fx["gp_count_t"] = np.array([t.size for t in lay["tiles"]], np.int32)
    fx["idx_lst_t"] = np.stack([_idx(t, n) for t in lay["tiles"]], axis=1)
    fx["opt_nh_corr"] = nh_corr
    fx["use_trsolclr_sfc"] = bool(use_trsolclr)
    st = dict(jcs=jcs, jce=jce, kbdim=n, klev=k, klevp1=k + 1, ntiles=ntiles, ntiles_wtr=nw, nt=nt,
              islope_rad=slope, pcd=const["cvd"], pcv=const["cvv"],        # mo_nh_interface_nwp.f90:1911-1912
              # mo_lnd_nwp_config.f90:246-252
              isub_water=max(1, nt - 2), isub_lake=max(1, nt - 1), isub_seaice=nt, zsct=zsct)
    for a in absent:
        assert a in fx or a in OUTPUTS, a
        fx.pop(a, None)
    # design diagnostics (numpy, NOT oracle output): ICON's accumulation order of :2057-2063
    tqv, clw, cli = np.zeros(n), np.zeros((n, k + 1)), np.zeros((n, k + 1))
    for jk in range(k - 1, -1, -1):
        tqv = tqv + qv[:, jk] * dpg[:, jk]
        clw[:, jk] = clw[:, jk + 1] + qc[:, jk] * dpg[:, jk]
        cli[:, jk] = cli[:, jk + 1] + qi[:, jk] * dpg[:, jk]
    for c, (_, target, side) in crafted.items():
        assert (tqv[c] == target) if side == 0 else (np.sign(tqv[c] - target) == side), (c, tqv[c], target, side)
    return dict(fx=fx, st=st, absent=tuple(absent), lay=lay, nh=bool(nh_corr), tqv=tqv, path=clw + 0.2 * cli,
                crafted=crafted)


# radheat outputs in ICON's argument order: name -> shape key
OUTPUTS = dict(pdtdtradsw="nk", pdtdtradlw="nk", pflxsfcsw="n", pflxsfcsw_os="n", pflxsfcsw_tan_os="n",
               pflxsfclw="n", pflxsfcsw_t="nt", pflxsfclw_t="nt", pflxtoasw="n", pflxtoalw="n", lwflx_up_sfc="n",
               swflx_up_toa="n", swflx_up_sfc="n", swflx_up_sfc_os="n", swflx_up_sfc_tan_os="n",
               swflx_nir_sfc="n", swflx_vis_sfc="n", swflx_par_sfc="n", swflx_par_sfc_tan_os="n",
               swflx_clr_sfc="n", swflx_dn_sfc_diff="n", swflxall="nk1")
# The fields ICON's call site zeroes before radheat (mo_nh_interface_nwp.f90:1850-1853, :1878-1879);
# every other output is prefilled with NaN so that an unwritten element is visible (vote D6).
ZERO_PREFILL = NET4 + ("pflxsfcsw_t", "pflxsfclw_t")


def radheat_written(case):
    """Expected 'ICON writes this element' mask of every output, from the source's IF structure."""
    st, lay, nh = case["st"], case["lay"], case["nh"]
    n, k, nt = st["kbdim"], st["klev"], st["nt"]
    r = np.zeros(n, bool)
    r[st["jcs"] - 1:st["jce"]] = True
    sl = st["islope_rad"] > 0

    def col(on):
        return r & bool(on)
    w = {o: col(nh) for o in ("lwflx_up_sfc", "swflx_up_toa", "swflx_up_sfc", "swflx_nir_sfc", "swflx_vis_sfc",
                              "swflx_par_sfc", "swflx_clr_sfc", "swflx_dn_sfc_diff")}
    w.update({o: col(nh and sl) for o in ("swflx_up_sfc_os", "swflx_up_sfc_tan_os", "swflx_par_sfc_tan_os")})
    w.update({o: col(sl) for o in ("pflxsfcsw_os", "pflxsfcsw_tan_os")})
    w.update({o: col(True) for o in NET4})
    w.update(pdtdtradsw=np.repeat(r[:, None], k, 1), pdtdtradlw=np.repeat(r[:, None], k, 1),
             swflxall=np.repeat(r[:, None], k + 1, 1))
    t = np.zeros((n, nt), bool)
    if nh and st["ntiles"] > 1:
        for jt, cols in enumerate(lay["tiles"]):
            t[cols, jt] = True
        for nm in ("seaice", "lake", "water"):
            t[lay["seawtr" if nm == "water" else nm], st[f"isub_{nm}"] - 1] = True
    elif nh:
        for nm in ("land", "seaice", "lake", "seawtr"):
            t[lay[nm], 0] = True
    w.update(pflxsfcsw_t=t, pflxsfclw_t=t)
    return w


def zenith_written(kind, s, n=NZEN):
    """Expected written masks of the zenith outputs for the settings ``s`` of one call."""
    ones, zeros = np.ones((n, 1), bool), np.zeros((n, 1), bool)
    if kind == "steps":
        return dict(zsmu0=ones)
    iz4 = s["izenith"] == 4
    return dict(zsmu0=ones,
                cosmu0_slp=ones if s["islope_rad"] == 0 or (iz4 and s["islope_rad"] in (1, 3)) else zeros,
                shading_mask=ones if s["islope_rad"] <= 1 or (iz4 and s["islope_rad"] == 3) else zeros)
