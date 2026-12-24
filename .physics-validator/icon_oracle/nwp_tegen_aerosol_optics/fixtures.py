"""Synthetic inputs for the ICON Tegen / CAMS / Kinne aerosol oracle, and an arm census (numpy only).

``make(name, c, es)`` returns the inputs of one case; ``c`` holds ICON's constants and ``es`` is ICON's
compiled ``sat_pres_water`` (both from the oracle library).  One row per column, level 0 = model top.
Species order (last axis of aer_mo1/aer_mo2/aerosol/aercl): sea salt, organics, black carbon,
sulphate, dust.  No data file: every profile is synthetic (coordinator note).

``mirror(name, fx, c, es, census)`` repeats the arithmetic in numpy.  It is NOT an oracle: it counts
how many values fall on either side of each MIN / MAX / MERGE / IF comparison (gcov cannot see the first
three) and its result must agree with the compiled one to 1e-12 (vote Q10).
"""
import numpy as np

NAN = float("nan")
NK_SIGMA = {60: 1.997630, 21: 1.992281, 137: 1.997630}          # mo_nwp_aerosol.f90:894-899
H850 = 1457.235199                                                # mo_nwp_phy_init.f90:1355
COMBOS = {"000": 101, "111": 102, "100": 103, "010": 104, "001": 105, "110": 106, "101": 107, "011": 108, "satpres2": 109}
CASES = (["tables", "bands_rrtm", "bands_ckd_band", "bands_ckd_gpoint", "bands_lw_only", "bands_sw_only",
          "bands_single", "tune_dust_0", "tune_dust_1", "tune_dust_03", "aod550"]
         + [f"vinterp_{nk}" for nk in NK_SIGMA] + ["vinterp_nan_probe"]
         + [f"tegen_{k}" for k in COMBOS] + ["tegen_edges_000", "tegen_edges_111", "tegen_nan_probe"])


def satpres_type(name):
    """itype_satpres_coeffs (nwp_phy_nml; 1 = DWD, the default, 2 = IFS) of a case."""
    return 2 if name.endswith("satpres2") else 1


# ---------------------------------------------------------------- nwp_aerosol_tegen
# NaN count of zaeq / camsaermr per column of the probes, predicted from the MIN/MAX operand order (RULES.md)
PROBE_NANS = {
    "tegen_nan_probe": {"base": 0, "nan:temp(8)": 0, "nan:temp(k850)": 0, "nan:pres(8)": 5, "nan:pres_ifc(8)": 10,
                        "nan:qv(8)": 0, "nan:latitude": 100, "nan:aer_mo1": 20, "nan:pref_aerdis": 100,
                        "nan:dpres_mc(8)": 1, "k850=nlev-1": 0},
    "vinterp_nan_probe": {"random": 0, "nan:pres(4)": 0, "nan:pres_sfc": 0, "nan:cams_pres(9)": 0,
                          "nan:cams_pres(nk)": 0, "nan:cams(9)": 1}}


def k850(hag):
    """mo_nwp_phy_init.f90:1367-1387, 1-based: the highest level below 1457 m reached from the ground."""
    n, nlev = hag.shape
    k = np.full(n, nlev, dtype=np.int32)
    for i in range(n):
        for j in range(nlev - 1, -1, -1):
            if not hag[i, j] < H850:
                break
            k[i] = j + 1
    return np.maximum(k, 2).astype(np.int32)


def column(nlev, c, es, ps, t0, lapse, tstrat, inv, rh, phase, lat_deg, pref):
    """One set of columns; every argument after ``es`` is an array (ncol,)."""
    x = np.arange(nlev + 1) / nlev
    z = 35000.0 * (1.0 - x) ** 2.2
    zm = 0.5 * (z[1:] + z[:-1])
    pres_ifc = ps[:, None] * np.exp(-z / 7500.0)
    pres = 0.5 * (pres_ifc[:, 1:] + pres_ifc[:, :-1])
    temp = np.maximum(tstrat[:, None], t0[:, None] - lapse[:, None] * zm) + inv[:, None] * np.exp(-zm / 800.0)
    r = rh[:, None] * (1.0 + 0.3 * np.sin(zm / 1500.0 + phase[:, None]))
    e = r * es(temp)
    return dict(temp=temp, pres=pres, pres_ifc=pres_ifc, dpres_mc=np.diff(pres_ifc, axis=1),
                qv=c["rdv"] * e / (pres - c["o_m_rdv"] * e), latitude=np.deg2rad(lat_deg), pref_aerdis=pref,
                k850=k850(np.broadcast_to(zm, pres.shape)))


def switches(combo, fx, rng, tw):
    """i2daero_* and the INOUT fields: prognostic species carry a value in ``aerosol``; the slots ICON
    must overwrite, or must not touch, hold NaN (vote Q9)."""
    dust, seas, anthro = (int(s) for s in ("111" if combo == "satpres2" else combo))
    n = fx["latitude"].shape[0]
    on = np.array([seas, anthro, anthro, anthro, dust]) == 1
    fx.update(i2daero_dust=np.int32(dust), i2daero_seas=np.int32(seas), i2daero_anthro=np.int32(anthro),
              itype_satpres=np.int32(satpres_type(combo)),
              time_weight=np.float64(tw), aercl=np.full((n, 5), NAN),
              aerosol=np.where(on, fx["aer_mo1"] * rng.uniform(0.2, 3.0, (n, 5)), NAN))
    return fx


def tegen_random(combo, c, es):
    rng = np.random.default_rng(COMBOS[combo])
    n, nlev = (64, 40) if combo in ("000", "111") else (16, 20)
    u = lambda a, b: rng.uniform(a, b, n)  # noqa: E731
    ps = u(5.5e4, 1.04e5)
    fx = column(nlev, c, es, ps, u(235.0, 312.0), u(4e-3, 9e-3), u(195.0, 225.0), u(-30.0, 12.0), u(0.02, 1.15),
                u(0.0, 6.0), u(-90.0, 90.0), ps * u(0.85, 1.15))
    scale = np.array([0.05, 0.1, 0.02, 0.1, 0.2])
    fx["aer_mo1"] = scale * rng.lognormal(0.0, 1.0, (n, 5))
    fx["aer_mo2"] = scale * rng.lognormal(0.0, 1.0, (n, 5))
    return switches(combo, fx, rng, rng.uniform(0.2, 0.8))


def stability(fx, c, i):
    """zdtdz + grav/cpd of column i (mo_nwp_aerosol.f90:1070-1072, :1104)."""
    k, m = fx["k850"][i] - 1, fx["temp"].shape[1] - 2
    t, p = fx["temp"][i], fx["pres"][i]
    zdtdz = (t[k] - t[m]) / (-c["rd"] / c["grav"] * (t[k] + t[m]) * (p[k] - p[m]) / (p[k] + p[m]))
    return zdtdz + c["grav"] / c["cpd"]


def tegen_edges(combo, c, es, probe=False):
    """One deliberate property per column on an otherwise fixed mid-latitude column."""
    nlev = 20
    plan = [("base", {})]
    if probe:
        plan += [(f"nan:{k}", {}) for k in ("temp(8)", "temp(k850)", "pres(8)", "pres_ifc(8)", "qv(8)", "latitude",
                                             "aer_mo1", "pref_aerdis", "dpres_mc(8)")] + [("k850=nlev-1", {})]
    else:
        plan += [(f"lat {d!r}", dict(lat=d)) for d in (0.0, -0.0, 1e-9, 25.0, -25.0, 24.9, 50.0, -50.0, 50.1, 90.0,
                                                       -90.0, 80.0, 79.0, -71.0, -72.0)]
        plan += [("aod zero", dict(aod=0.0)), ("aod tiny", dict(aod=1e-4)), ("aod 20x", dict(aod=20.0)),
                 ("qv zero", dict(rh=0.0)), ("qv negative", dict(rh=-1e-3)), ("rh 1.3", dict(rh=1.3)),
                 ("rh 0.30", dict(rh=0.30)), ("isothermal", dict(lapse=0.0)), ("inversion", dict(inv=-40.0)),
                 ("unstable", dict(inv=15.0)), ("k850=2", {}), ("k850=nlev", {}), ("pref=0.95ps", dict(pref=0.95)),
                 ("pref=0.9499ps", dict(pref=0.9499)), ("pref=0.9501ps", dict(pref=0.9501)),
                 ("pres(5)=ptrop", {}), ("pres(5)=0.9ptrop", {}), ("pres(5)=0.95ptrop", {})]
        plan += [(f"stability {s!r}", {}) for s in (-1e-9, 1e-9, 0.015 - 1e-9, 0.015 + 1e-9)]
    n = len(plan)
    get = lambda k, d: np.array([o.get(k, d) for _, o in plan], dtype=np.float64)  # noqa: E731
    ps = np.full(n, 101325.0)
    fx = column(nlev, c, es, ps, np.full(n, 288.0), get("lapse", 6.5e-3), np.full(n, 215.0), get("inv", 0.0),
                get("rh", 0.6), np.zeros(n), get("lat", 45.0), get("pref", 1.0) * ps)
    aod = get("aod", 1.0)[:, None]
    fx["aer_mo1"] = aod * np.array([0.05, 0.1, 0.02, 0.1, 0.2])
    fx["aer_mo2"] = aod * np.array([0.07, 0.05, 0.03, 0.2, 0.1])
    fx = switches(combo, fx, np.random.default_rng(7), {"000": 0.0, "111": 1.0, "001": 0.25}[combo])
    for i, (label, _) in enumerate(plan):
        k = int(fx["k850"][i]) - 1
        ptrop = 1.0e4 + 2.0e4 * np.sin(fx["latitude"][i]) ** 2
        if label.startswith("nan:"):
            key = label[4:]
            name, lev = key.split("(")[0], (k if "k850" in key else 8) if "(" in key else None
            if name == "aer_mo1":                       # sea salt: still a climatology under combination 001
                fx[name][i, 0] = NAN
            elif lev is None:
                fx[name][i] = NAN
            else:
                fx[name][i, lev] = NAN
        elif label.startswith("k850="):
            fx["k850"][i] = {"2": 2, "nlev": nlev, "nlev-1": nlev - 1}[label[5:]]
        elif label.startswith("pres(5)="):
            fx["pres"][i, 5] = {"ptrop": ptrop, "0.9ptrop": 0.9 * ptrop, "0.95ptrop": 0.95 * ptrop}[label[8:]]
        elif label.startswith("stability"):             # move temp(k850) until zdtdz + g/cp hits the target
            target, lo, hi = float(label.split()[1]), 200.0, 400.0
            for _ in range(200):
                fx["temp"][i, k] = mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if stability(fx, c, i) < target else (lo, mid)
    fx["label"] = np.array([label for label, _ in plan])
    return fx


# ---------------------------------------------------------------- vinterp_cams
def vinterp(nk, probe=False):
    rng = np.random.default_rng(200 + nk)
    n, nlev = (6, 12) if probe else (24, 40)
    ps_cams = rng.uniform(5.5e4, 1.04e5, n)
    sfc = 1.0 / (0.5 * NK_SIGMA[nk])
    s = ((np.arange(nk) + 0.5) / (nk - 0.5)) ** 2.5
    top = rng.uniform(5.0, 300.0, n)
    cams_pres = top[:, None] + (ps_cams / sfc - top)[:, None] * s
    pres_sfc = ps_cams * rng.uniform(0.5, 1.2, n)
    x = (np.arange(nlev) + 0.5) / nlev
    ptop = rng.uniform(1.0, 500.0, n)
    pres = ptop[:, None] + (pres_sfc * (1.0 - rng.uniform(1e-4, 4e-3, n)) - ptop)[:, None] * (x / x[-1]) ** 2.0
    cams = 1e-9 * rng.lognormal(0.0, 1.0, (n, nk)) * np.exp(-3.0 * (1.0 - s))
    label = np.array(["random"] * n, dtype="U24")
    rescale = pres_sfc / (cams_pres[:, -1] * sfc)                 # ICON's operands, :907
    if probe:
        label[1:] = ["nan:pres(4)", "nan:pres_sfc", "nan:cams_pres(9)", "nan:cams_pres(nk)", "nan:cams(9)"]
        pres[1, 4], pres_sfc[2], cams_pres[3, 9], cams_pres[4, -1], cams[5, 9] = (NAN,) * 5
    else:
        for i, k in enumerate((0, 0, nk // 2, nk // 2, nk - 1, nk - 1)):    # pres exactly on a rescaled CAMS level
            pres[i, 7] = cams_pres[i, k] * rescale[i]
            label[i] = f"pres(7)=cams level {k}"
        cams[6], label[6] = 0.0, "cams zero"
        cams[7], label[7] = 1e-8, "cams constant"
    return dict(pres=pres, pres_sfc=pres_sfc, cams_pres=cams_pres, cams=cams, label=label,
                prefill=np.float64(0.0 if probe else NAN))


def vinterp_fires(fx):
    """Where one of ICON's three IF conditions holds (mo_nwp_aerosol.f90:910-924; NaN compares false)."""
    nk = fx["cams"].shape[1]
    q = fx["cams_pres"] * (fx["pres_sfc"] / (fx["cams_pres"][:, -1] * (1.0 / (0.5 * NK_SIGMA[nk]))))[:, None]
    p, q = fx["pres"][:, :, None], q[:, None, :]
    return ((p > q[..., :-1]) & (p <= q[..., 1:])).any(axis=-1) | (p[..., 0] > q[..., -1]) | (p[..., 0] <= q[..., 0])


# ---------------------------------------------------------------- band mapping, dust factor, column sum
def mapping(rng, nwn, n):
    """(wavenumber interval, band): non-negative, each band's weights sum to 1; band 0 is one interval."""
    m = np.zeros((nwn, n))
    for j in range(n):
        width = 1 if j == 0 else int(rng.integers(1, 5))
        first = int(rng.integers(0, nwn - width + 1))
        m[first:first + width, j] = rng.uniform(0.1, 1.0, width)
    return m / m.sum(axis=0)


BANDS = {  # l_rrtm, do_lw, do_sw, per_g_lw, per_g_sw, ng_lw, nband_lw, ng_sw, nband_sw
    "bands_rrtm": (1, 1, 1, 0, 0, 140, 16, 112, 14), "bands_ckd_band": (0, 1, 1, 0, 0, 64, 13, 64, 9),
    "bands_ckd_gpoint": (0, 1, 1, 1, 1, 32, 5, 27, 6), "bands_lw_only": (0, 1, 0, 1, 1, 12, 3, 12, 3),
    "bands_sw_only": (0, 0, 1, 0, 0, 12, 3, 12, 4), "bands_single": (0, 1, 1, 1, 0, 1, 8, 8, 1)}


def bands(name):
    keys = ("l_rrtm", "do_lw", "do_sw", "per_g_lw", "per_g_sw", "ng_lw", "nband_lw", "ng_sw", "nband_sw")
    fx = {k: np.int32(v) for k, v in zip(keys, BANDS[name])}
    rng = np.random.default_rng(300 + list(BANDS).index(name))
    for w, nwn in (("lw", 16), ("sw", 14)):
        use = fx[f"do_{w}"] and not fx["l_rrtm"]
        nb = int(fx[f"ng_{w}"] if fx[f"per_g_{w}"] else fx[f"nband_{w}"])
        fx[f"map_{w}"] = mapping(rng, nwn, nb) if use else np.full((nwn, 1), NAN)
        fx[f"n_bands_{w}"] = np.int32(nwn if fx["l_rrtm"] else -1)       # read by the RRTM arm only
    return fx


def tune_dust(dust_abs):
    lat, lon = np.meshgrid([-90.0, -60.0, -5.001, -5.0, -4.999, 0.0, 15.0, 25.0, 34.999, 35.0, 35.001, 90.0],
                           [-180.0, -30.001, -30.0, -29.999, 0.0, 20.0, 45.0, 69.999, 70.0, 70.001, 180.0])
    return dict(lat=np.deg2rad(lat.ravel()), lon=np.deg2rad(lon.ravel()), tune_dust_abs=np.float64(dust_abs))


def aod550():
    rng = np.random.default_rng(400)
    od = 1e-3 * rng.lognormal(0.0, 3.0, (32, 40))
    od[0] = 0.0
    od[1] = np.where(np.arange(40) % 2, 1e3, 4e-13)               # the order of the sum matters
    assert np.add.accumulate(od[1])[-1] != np.add.accumulate(np.sort(od[1]))[-1]
    return dict(od_sw_band10=od)


def make(name, c, es):
    if name == "tables":
        return {}
    if name in BANDS:
        return bands(name)
    if name.startswith("tune_dust"):
        return tune_dust({"0": 0.0, "1": 1.0, "03": 0.3}[name.rsplit("_", 1)[1]])
    if name == "aod550":
        return aod550()
    if name.startswith("vinterp"):
        return vinterp(21, probe=True) if name.endswith("probe") else vinterp(int(name.split("_")[1]))
    if name == "tegen_nan_probe":
        return tegen_edges("001", c, es, probe=True)
    if name.startswith("tegen_edges"):
        return tegen_edges(name[-3:], c, es)
    return tegen_random(name.split("_")[1], c, es)


# ---------------------------------------------------------------- numpy mirror and arm census
SITES = ("tegen pref_aerdis vs 0.95 p_sfc", "tegen latitude vs 0", "tegen 1-merge(slat) vs 0.1",
         "tegen (deglat-25)/25 vs 0", "tegen (deglat-25)/25 vs 1", "tegen strat factor vs 0",
         "tegen strat factor vs 1", "tegen rh vs 1", "tegen humidity polynomial vs 2", "tegen stability vs 0",
         "tegen 100*stability vs 1.5", "tegen organics vs background", "tune_dust lat term vs 1",
         "tune_dust lon term vs 1", "vinterp pres vs rescaled CAMS bottom", "vinterp pres vs rescaled CAMS top")


def missing(census):
    """Sites one side of which no finite fixture value reaches."""
    return [s for s in SITES if min(census.get(s, (0, 0, 0))[::2]) == 0]


def mirror(name, fx, c, es, census):
    def side(site, a, b):
        assert site in SITES, site
        n = census.setdefault(site, [0, 0, 0])
        for i, m in enumerate((np.less(a, b), np.equal(a, b), np.greater(a, b))):
            n[i] += int(np.count_nonzero(m))

    if name.startswith("tune_dust"):
        lat4 = ((c["rad2deg"] * fx["lat"] - 15.0) / 20.0) ** 4
        lon4 = ((c["rad2deg"] * fx["lon"] - 20.0) / 50.0) ** 4
        side("tune_dust lat term vs 1", lat4, 1.0)
        side("tune_dust lon term vs 1", lon4, 1.0)
        jb = np.arange(1, 17)
        maxfac = fx["tune_dust_abs"] * 5.0 * (16 - np.maximum(8, jb)) / 8.0
        return {"tunefac": 1.0 + maxfac * ((1.0 - np.minimum(1.0, lat4)) * (1.0 - np.minimum(1.0, lon4)))[:, None]}
    if name == "aod550":
        return {"aod_550nm": np.add.accumulate(fx["od_sw_band10"], axis=1)[:, -1]}
    if name.startswith("vinterp"):
        nk = fx["cams"].shape[1]
        out = np.empty_like(fx["pres"])
        rescale = fx["pres_sfc"] / (fx["cams_pres"][:, -1] * (1.0 / (0.5 * NK_SIGMA[nk])))
        for i in range(out.shape[0]):
            q, p, r = fx["cams_pres"][i] * rescale[i], fx["pres"][i], rescale[i]
            side("vinterp pres vs rescaled CAMS bottom", p, q[-1])
            side("vinterp pres vs rescaled CAMS top", p, q[0])
            m = fx["cams"][i]
            k = np.clip(np.searchsorted(q, p, side="left"), 1, nk - 1)     # q[k-1] < p <= q[k] inside the CAMS range
            out[i] = (m[k - 1] + (p - q[k - 1]) * (m[k] - m[k - 1]) / (q[k] - q[k - 1])) / r
            out[i] = np.where(p > q[-1], m[-1] / r, np.where(p <= q[0], m[0] / r, out[i]))
        return {"camsaermr": out}

    anthro = int(fx["i2daero_anthro"])
    on = np.array([fx["i2daero_seas"], anthro, anthro, anthro, fx["i2daero_dust"]]) == 1
    lat, ps = fx["latitude"], fx["pres_ifc"][:, -1]
    clim = fx["aer_mo1"] + (fx["aer_mo2"] - fx["aer_mo1"]) * fx["time_weight"]
    aerosol, aercl = np.where(on, fx["aerosol"], clim), np.where(on, clim, fx["aercl"])
    side("tegen pref_aerdis vs 0.95 p_sfc", fx["pref_aerdis"], 0.95 * ps)
    log_eta = np.log(fx["pres_ifc"][:, 1:] / np.maximum(fx["pref_aerdis"], 0.95 * ps)[:, None])
    prof = np.exp(log_eta[..., None] * np.where(np.arange(5) == 4, 8434.0 / 3000.0, 8434.0 / 1000.0))
    cum = prof * aerosol[:, None, :]
    layer = np.diff(cum, axis=1, prepend=0.0)
    slat = np.sin(lat) ** 2
    ptrop = (1.0e4 + 2.0e4 * slat)[:, None]
    side("tegen latitude vs 0", lat, 0.0)
    bg = 1.0 - np.where(lat > 0.0, slat ** 3, slat)
    side("tegen 1-merge(slat) vs 0.1", bg, 0.1)
    stab = np.array([stability(fx, c, i) for i in range(lat.size)])
    side("tegen stability vs 0", stab, 0.0)
    side("tegen 100*stability vs 1.5", 100.0 * np.maximum(0.0, stab), 1.5)
    raw = 10.0 * (ptrop - fx["pres"]) / ptrop
    side("tegen strat factor vs 0", raw, 0.0)
    side("tegen strat factor vs 1", raw, 1.0)
    strat = np.minimum(1.0, np.maximum(0.0, raw))
    fac = 1.0 + (1.0 if anthro == 0 else 0.0) * np.minimum(1.5, 100.0 * np.maximum(0.0, stab))
    hum = 1.0
    if anthro:
        d = (np.abs(lat * c["rad2deg"]) - 25.0) / 25.0
        side("tegen (deglat-25)/25 vs 0", d, 0.0)
        side("tegen (deglat-25)/25 vs 1", d, 1.0)
        fac = 1.0 + (0.5 + 1.5 * np.clip(d, 0.0, 1.0)) * np.minimum(1.5, 100.0 * np.maximum(0.0, stab))
        rh = fx["qv"] * fx["pres"] / ((c["rdv"] + c["o_m_rdv"] * fx["qv"]) * es(fx["temp"]))
        side("tegen rh vs 1", rh, 1.0)
        rh = np.minimum(1.0, rh)
        poly = -9.2 * rh ** 3 + 19.36 * rh ** 2 - 14.97 * rh + 5.0
        side("tegen humidity polynomial vs 2", poly, 2.0)
        hum = 1.0 / np.minimum(2.0, poly)
    pbl = fac[:, None] * hum
    org = pbl * layer[..., 1]
    back = 0.03 / (101325.0 - 19330.0) * np.maximum(0.1, bg)[:, None] * fx["dpres_mc"]
    side("tegen organics vs background", org, back)
    zaeq = np.stack([(1.0 - strat) * np.maximum(org, back), (1.0 - strat) * layer[..., 0], (1.0 - strat) * layer[..., 4],
                     (1.0 - strat) * pbl * layer[..., 2],
                     (1.0 - strat) * pbl * layer[..., 3] + strat * (0.015 / 19330.0) * fx["dpres_mc"]], axis=-1)
    return {"zaeq": zaeq, "aerosol": aerosol, "aercl": aercl}
