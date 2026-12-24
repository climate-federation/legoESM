"""Synthetic fixture inputs for the ICON GEMS/MACC ozone oracle (RULES.md "Fixtures", votes V8-V11).

Plain numpy, deterministic, no random numbers. Every function returns the INPUTS of one
fixture family; run_oracle.py feeds them to the compiled ICON code and banks inputs + outputs.
Levels are ordered top to bottom, level indices handed to ICON are 1-based.
"""
import numpy as np

from legoesm import constants

NLEV, ZTOP = 90, 75000.0            # "columns": ICON-like 90 levels, model top 75 km
NLEV_LOW, ZTOP_LOW = 40, 14000.0    # "low top": model top below the 100 hPa level
H850_STANDARD = 1457.235199         # [m] mo_nwp_phy_init.f90:1355
P_SEA = 101325.0                    # [Pa] reference sea-level pressure of the synthetic columns

# (year, month, day, hour, minute, second); the branch of the month selection in calc_o3_gems
# (mo_o3_util.f90:1236-1270) each one reaches is given with im1 -> im2.
DATES = np.array([
    (2021, 1, 5, 0, 0, 0),        # 0  before mid-January: 12 -> 1
    (2021, 1, 16, 12, 0, 0),      # 1  exactly zytime(1): 12 -> 1 with ztimi = 0
    (2024, 2, 29, 6, 30, 0),      # 2  29 February (idy 28 -> 27): 2 -> 3
    (2021, 2, 10, 3, 15, 0),      # 3  February, 1 -> 2
    (2021, 5, 20, 12, 0, 0),      # 4  5 -> 6: only im1 gets the January-May tropical term
    (2021, 7, 1, 0, 0, 0),        # 5  6 -> 7: no month-dependent term
    (2021, 11, 1, 0, 0, 0),       # 6  10 -> 11: im2 == 11
    (2021, 11, 25, 18, 0, 0),     # 7  11 -> 12: im1 == 11
    (2021, 12, 25, 9, 45, 0),     # 8  after mid-December: 12 -> 1
    (2021, 12, 31, 23, 59, 59),   # 9  last minute of the year: 12 -> 1, ztimi about 0.5
    (2021, 7, 16, 12, 0, 0),      # 10 exactly zytime(7): 6 -> 7 with ztimi = 0
    (2021, 2, 30, 12, 0, 0),      # 11 30 February, 360-day calendar only: idy = 29 is not clamped
], dtype=np.int32)

_UPPER = [(20.0, 1.0), (32.0, 2.8), (47.0, 0.0), (51.0, -2.8), (71.0, -2.0)]
# tropopause kinds: (height above sea level [km], dT/dz [K/km] from there up to the next entry)
KINDS = {
    "standard": [(0.0, -6.5), (11.0, 0.0)],
    "sharp": [(0.0, -6.5), (11.0, 3.0), (14.0, 0.0)],
    "weak": [(0.0, -6.5), (8.0, -4.0), (10.0, -1.5), (14.0, 0.0)],
    "weak2": [(0.0, -6.5), (8.0, -4.0), (10.0, -1.0), (14.0, 0.0)],
    "double": [(0.0, -6.5), (9.0, -1.0), (10.0, -6.0), (12.5, 0.0)],
    "none": [(0.0, -5.5), (17.5, 0.0)],
    "low": [(0.0, -6.5), (8.0, 0.0)],
    "high": [(0.0, -6.5), (14.0, 0.0)],
    "inversion": [(0.0, -6.5), (5.0, 4.0), (5.5, -6.5), (11.5, 0.0)],
    "very_sharp": [(0.0, -6.5), (12.0, 5.0), (13.5, 0.0)],
    "high15": [(0.0, -6.5), (15.0, 0.0)],       # only in the "near top" family
}
COLUMN_KINDS = ("standard", "sharp", "weak", "weak2", "double", "none", "low", "high", "inversion", "very_sharp")
LAT_DEG = [-90.0, -75.0, -60.0, -52.5, -45.0, -40.0, -30.0, -27.5, -25.0, -24.9, -20.0, -10.0, 0.0, 12.0,
           20.0, 24.0, 25.0, 25.1, 26.0, 27.5, 29.9, 30.0, 30.1, 35.0, 45.0, 52.5, 60.0, 75.0, 89.9, 90.0,
           40.0, -50.0, 55.0, 65.0, 70.0, -35.0, 33.0, -65.0, 80.0, -80.0, 28.0, -28.0, 47.0, -47.0, 58.0,
           -58.0, 36.0, -36.0]
PS = [101325.0, 104000.0, 108500.0, 85000.0, 70000.0, 60000.0, 50000.0]


def half_heights(nlev, ztop):
    """Nominal half-level heights above ground [m], top first (also the flat vct_a)."""
    return ztop * (np.arange(nlev, -1, -1) / nlev) ** 2


def temperature(z, t0, kind):
    """Piecewise-linear T(z) [K]; z above sea level [m], t0 the sea-level temperature."""
    zb = np.array([-5.0] + [s[0] for s in KINDS[kind] + _UPPER][1:] + [200.0]) * 1000.0
    rate = np.array([s[1] for s in KINDS[kind] + _UPPER]) / 1000.0
    tb = t0 + np.concatenate(([rate[0] * zb[0]], rate[0] * zb[0] + np.cumsum(rate * np.diff(zb))))
    return np.interp(z, zb, tb)


def k850(hag_full):
    """ICON's rule (mo_nwp_phy_init.f90:1367-1387): lowest index whose level is < 1457 m above ground."""
    nlev = hag_full.size
    k = nlev
    for jk in range(nlev, 0, -1):
        if hag_full[jk - 1] < H850_STANDARD:
            k = jk
        else:
            break
    return max(k, 2)


def columns(lat_deg, psfc, kinds, nlev=NLEV, ztop=ZTOP):
    """Hydrostatic columns: one per (latitude, surface pressure, tropopause kind)."""
    n = len(lat_deg)
    lat = np.deg2rad(np.array(lat_deg))
    hag = half_heights(nlev, ztop)
    hag_full = 0.5 * (hag[:-1] + hag[1:])
    out = {k: np.zeros((n, nlev)) for k in ("pres", "temp", "dpres_mc")}
    out["pres_ifc"] = np.zeros((n, nlev + 1))
    out.update(lat=lat, lon=np.linspace(-np.pi, np.pi, n, endpoint=False), vct_a=hag,
               k850=np.full(n, k850(hag_full), dtype=np.int32), kind=np.array(kinds), psfc=np.array(psfc))
    for c in range(n):
        t0 = 265.0 + 35.0 * np.cos(lat[c]) ** 2
        rate = -KINDS[kinds[c]][0][1] / 1000.0                      # sea-level lapse rate [K/m]
        zs = t0 / rate * (1.0 - (psfc[c] / P_SEA) ** (constants.R_d * rate / constants.g))
        t = temperature(zs + hag_full, t0, kinds[c])
        lnp = np.log(psfc[c]) - np.concatenate(
            (np.cumsum((constants.g * -np.diff(hag) / (constants.R_d * t))[::-1])[::-1], [0.0]))
        ph = np.exp(lnp)
        ph[-1] = psfc[c]
        out["pres_ifc"][c], out["temp"][c] = ph, t
        out["pres"][c] = np.sqrt(ph[:-1] * ph[1:])
        out["dpres_mc"][c] = ph[1:] - ph[:-1]
    return out


def gems_columns():
    n = len(LAT_DEG)
    names = COLUMN_KINDS
    # the last two columns are very high mountains: the level 1457 m above ground (k850) is already
    # above 375 hPa, so k375 keeps its initial value k850 (mo_o3_util.f90:1683)
    fx = columns(LAT_DEG + [28.5, -33.0], [PS[c % len(PS)] for c in range(n)] + [42000.0, 42000.0],
                 [names[c % len(names)] for c in range(n)] + ["standard", "sharp"])
    cases = [(f"d{d:02d}_79_2_1", d, 79, 2, 1, 0) for d in range(11)]       # the 11 Gregorian dates
    cases += [("d00_79_2_0", 0, 79, 2, 0, 0), ("d00_79_2_2", 0, 79, 2, 2, 0),
              ("d05_79_2_0", 5, 79, 2, 0, 0), ("d05_79_2_2", 5, 79, 2, 2, 0),
              ("d05_7_0_0", 5, 7, 0, 0, 0), ("d05_7_1_0", 5, 7, 1, 0, 0), ("d05_7_1_1", 5, 7, 1, 1, 0),
              ("d05_7_2_1", 5, 7, 2, 1, 0),
              ("d00_79_0_1", 0, 79, 0, 1, 0), ("d00_79_1_1", 0, 79, 1, 1, 0), ("d00_79_3_1", 0, 79, 3, 1, 0),
              ("d00_79_4_1", 0, 79, 4, 1, 0), ("d07_79_3_2", 7, 79, 3, 2, 0),
              ("d07_97_2_1", 7, 97, 2, 1, 0), ("d07_97_3_2", 7, 97, 3, 2, 0), ("d07_97_0_0", 7, 97, 0, 0, 0),
              ("d07_9_2_1", 7, 9, 2, 1, 0), ("d00_9_0_0", 0, 9, 0, 0, 0), ("d00_10_2_0", 0, 10, 2, 0, 0),
              ("d05_79_2_1_scm", 5, 79, 2, 1, 1)]
    return dict(fx, cases=cases, lat_scm=47.0, lon_scm=8.0)


def gems_low_top():
    """Model top near 14 km, i.e. below the 100 hPa level: with tropopause coupling ICON aborts
    ('100 hPa level not found!'); the cases listed under "abort" must give a finish count of 1."""
    lat_deg = [10.0, 26.0, 35.0, 50.0, -62.0, 80.0, -20.0, 45.0]
    kinds = ["standard", "standard", "low", "standard", "low", "standard", "low", "weak"]
    fx = columns(lat_deg, [P_SEA, 100000.0, 85000.0, 102000.0, 98000.0, 70000.0, 100000.0, 60000.0], kinds,
                 nlev=NLEV_LOW, ztop=ZTOP_LOW)
    cases = [("d05_79_2_0", 5, 79, 2, 0, 0), ("d05_79_2_1", 5, 79, 2, 1, 0), ("d05_79_2_2", 5, 79, 2, 2, 0)]
    return dict(fx, cases=cases, abort=("d05_79_2_1", "d05_79_2_2"), lat_scm=0.0, lon_scm=0.0)


def gems_near_top():
    """Model top near 14 km above ground over 3 km high ground: the 100 hPa level exists (no abort).
    Columns 0, 2 and 3 are built so that level 2, where the 2 km WMO check stops, is less than
    2 km above the tropopause level: the check runs out of levels (mo_o3_util.f90:1692). Column 4
    has no tropopause and a top below 100 hPa: the tropopause search runs to level 3 without a
    hit (:1685). The last case is a 30 February in mtime's 360-day calendar (7th entry = calendar)."""
    fx = columns([40.0, -55.0, 32.0, 70.0, 50.0, 10.0], [70000.0, 70000.0, 66000.0, 68000.0, P_SEA, P_SEA],
                 ["high15", "high15", "high15", "high", "none", "standard"], nlev=NLEV_LOW, ztop=ZTOP_LOW)
    cases = [("d05_79_2_0", 5, 79, 2, 0, 0), ("d05_79_2_1", 5, 79, 2, 1, 0), ("d05_79_2_2", 5, 79, 2, 2, 0),
             ("d11_79_2_1_cal360", 11, 79, 2, 1, 0, 3)]
    return dict(fx, cases=cases, lat_scm=0.0, lon_scm=0.0)


def gems_bands():
    """One column per switch of the tropopause coupling, tuned so that the switch's argument sits in
    the middle of the port's default smoothing band (width 0.01 relative; the steps rise over
    0 < x < 0.01*scale): the oracle's hard form there is what the recorded gaps are measured from.
    ``band`` names the switch.  Pressures are scaled as a whole (heights and lapse rates do not
    change), or single temperatures / one full-level pressure are set."""
    half, rdg = 0.005, constants.R_d_icon / constants.g_icon
    cols, names = [], []

    def base(kind, ps=P_SEA, ztop=ZTOP):
        fx = columns([50.0], [ps], [kind], ztop=ztop)
        return {k: np.asarray(v)[0].copy() for k, v in fx.items() if k != "vct_a"}

    def dz(c, k):       # layer between full levels k and k+1 as in mo_o3_util.f90:1667
        t, p = c["temp"], c["pres"]
        return rdg * (t[k] + t[k + 1]) * (p[k + 1] - p[k]) / (p[k] + p[k + 1])

    def rate(c, k):
        return (c["temp"][k] - c["temp"][k + 1]) / dz(c, k)

    def tropopause(c):
        for k in range(int(c["k850"]) - 1, 1, -1):
            if 10000.0 < c["pres"][k] < 37500.0 and rate(c, k) < -2.0e-3 < rate(c, k - 1):
                return k
        raise SystemExit("gems_bands: no tropopause")

    def scale(c, f):
        for k in ("pres", "pres_ifc", "dpres_mc", "psfc"):
            c[k] = c[k] * f

    def nearest(c, target, levels):
        return min(levels, key=lambda k: abs(float(target(c["pres"][k]))))

    def set_rate(c, k, value, upper):
        """dT/dz of layer k by moving its upper (else its lower) temperature."""
        for _ in range(60):
            if upper:
                c["temp"][k] = c["temp"][k + 1] + value * dz(c, k)
            else:
                c["temp"][k + 1] = c["temp"][k] - value * dz(c, k)

    def add(name, c, x, scale_x):
        if not 0.4 * 0.01 * scale_x < x < 0.6 * 0.01 * scale_x:
            raise SystemExit(f"gems_bands: {name} is not in its band ({x} of {0.01 * scale_x})")
        if c["pres_ifc"][-1] >= 110000.0:
            raise SystemExit(f"gems_bands: {name}: ICON's ozone is undefined at this surface pressure")
        names.append(name)
        cols.append(c)

    c = base("low", 85000.0)                                        # candidate test pres < 375 hPa
    k = tropopause(c)
    scale(c, 37500.0 * (1.0 - half) / c["pres"][k])
    add("window_375", c, 37500.0 - c["pres"][k], 37500.0)
    c = base("high")                                                # candidate test pres > 100 hPa
    k = tropopause(c)
    scale(c, 10000.0 * (1.0 + half) / c["pres"][k])
    add("window_100", c, c["pres"][k] - 10000.0, 10000.0)
    c = base("sharp")                                               # dtdz(jk) < -2 K/km
    k = tropopause(c)
    set_rate(c, k, -2.0e-3 * (1.0 + half), upper=False)
    add("lapse_below", c, -2.0e-3 - rate(c, k), 2.0e-3)
    c = base("sharp")                                               # dtdz(jk-1) > -2 K/km
    k = tropopause(c)
    set_rate(c, k - 1, -2.0e-3 * (1.0 - half), upper=True)
    add("lapse_above", c, rate(c, k - 1) + 2.0e-3, 2.0e-3)
    c = base("sharp")                                               # mean lapse to level jk-2 < -2 K/km
    k = tropopause(c)
    for _ in range(60):
        depth = dz(c, k - 2) + dz(c, k - 1)
        c["temp"][k - 2] = c["temp"][k] - 2.0e-3 * (1.0 + half) * depth
    add("wmo_lapse", c, -2.0e-3 - (c["temp"][k - 2] - c["temp"][k]) / depth, 2.0e-3)
    c = base("sharp")                                               # depth > 2 km, reached at a cold level
    k = tropopause(c)
    depths = {a: sum(dz(c, j) for j in range(a, k)) for a in range(k - 6, k - 1)}
    a = min(depths, key=lambda j: abs(depths[j] - 2000.0))
    c["temp"][a] = c["temp"][k] - 3.0e-3 * 2000.0 * (1.0 + half)
    r = (2000.0 * (1.0 + half) - sum(dz(c, j) for j in range(a + 1, k))) / (rdg * (c["temp"][a] + c["temp"][a + 1]))
    c["pres"][a] = c["pres"][a + 1] * (1.0 - r) / (1.0 + r)
    if not c["pres_ifc"][a] < c["pres"][a] < c["pres_ifc"][a + 1]:
        raise SystemExit("gems_bands: wmo_depth full level left its layer")
    add("wmo_depth", c, sum(dz(c, j) for j in range(a, k)) - 2000.0, 2000.0)
    # sharpness - 2.5 K/km just above 0, and 200*(sharpness - 2.5 K/km) at 1
    for name, kind, sharp in (("sharpness_start", "weak", 2.5e-3 * (1.0 + half)), ("sharpness_full", "standard", 7.5e-3)):
        c = base(kind)
        k = tropopause(c)
        set_rate(c, k + 1, rate(c, k - 1) + rate(c, k - 2) - rate(c, k) - 2.0 * sharp, upper=False)
        excess = 0.5 * (rate(c, k - 1) + rate(c, k - 2)) - 0.5 * (rate(c, k) + rate(c, k + 1)) - 2.5e-3
        if tropopause(c) != k:
            raise SystemExit(f"gems_bands: {name} moved the tropopause")
        add(name, c, excess if kind == "weak" else 200.0 * excess - 1.0 + half, 2.5e-3 if kind == "weak" else 1.0)
    for name, kind, p0, side in (("level_375", "standard", 37500.0, 1.0), ("level_100", "standard", 10000.0, 1.0),
                                 ("source_225", "low", 22500.0, -1.0)):
        c = base(kind)                                              # a level next to 375, 100, 225 hPa
        k = tropopause(c)
        j = nearest(c, lambda p: p / p0 - 1.0, range(k + 1, NLEV) if p0 > 30000.0 else range(2, k))
        scale(c, p0 * (1.0 + side * half) / c["pres"][j])
        add(name, c, side * (c["pres"][j] - p0), p0)
    c = base("standard")                                            # the tropopause itself next to 225 hPa
    k = tropopause(c)
    scale(c, 22500.0 * (1.0 - half) / c["pres"][k])
    add("source_225_tropopause", c, 22500.0 - c["pres"][k], 22500.0)
    # a level 125 hPa above a level over the tropopause / above the tropopause itself
    for name, up, side in (("source_level", 1, -1.0), ("source_level_tropopause", 0, -1.0), ("shift_depth", 0, 1.0)):
        c = base("low")
        k = tropopause(c) - up
        j = nearest(c, lambda p, k=k, c=c: c["pres"][k] - p - 12500.0, range(2, k))
        scale(c, 12500.0 * (1.0 + side * half) / (c["pres"][k] - c["pres"][j]))
        if not 22500.0 * 1.01 < c["pres"][k] < 37500.0 * 0.99:
            raise SystemExit(f"gems_bands: {name} left the pressure range of the shift")
        add(name, c, side * (c["pres"][k] - c["pres"][j] - 12500.0), 12500.0)
    # variant 2, source below 100 hPa: the 100 hPa weight at its bound 1 (the level above 100 hPa is
    # 0.05 % of the layer away from it)
    c = base("low")
    k = tropopause(c)
    j = nearest(c, lambda p: p / 10000.0 - 1.0, range(2, k))
    scale(c, 10000.0 / (c["pres"][j] + 5e-4 * (c["pres"][j + 1] - c["pres"][j])))
    if not 22500.0 * 1.01 < c["pres"][k] < 37500.0 * 0.99:
        raise SystemExit("gems_bands: weight_100 left the pressure range of the shift")
    add("weight_100", c, (c["pres"][j + 1] - 10000.0) / (c["pres"][j + 1] - c["pres"][j]) - 1.0 + half, 1.0)
    c = base("standard", ztop=17000.0)                              # model top: the second level next to 100 hPa
    scale(c, 10000.0 * (1.0 - half) / c["pres"][1])
    add("top_level_100", c, 10000.0 - c["pres"][1], 10000.0)
    fx = {k: np.stack([c[k] for c in cols]) for k in cols[0]}
    cases = [("d05_79_2_1", 5, 79, 2, 1, 0), ("d05_79_2_2", 5, 79, 2, 2, 0)]
    return dict(fx, vct_a=half_heights(NLEV, ZTOP), band=np.array(names), cases=cases, lat_scm=0.0, lon_scm=0.0)


def gems_table_grid(zrefp):
    """Columns on the climatology's own grid: 64 table latitudes + both poles, interfaces on the
    climatology half levels 0..90 (the 91st, 110000 Pa, is left out: ICON does not assign it).
    The reference heights vct_a given to ICON's tuning set-up lie between 30 and 75 km, above
    every tune_ozone_ztop, so the set-up itself returns fac_ozone = 0 on all levels and the
    family isolates month selection, table preparation and latitude interpolation."""
    zlatint = 180.0 / 64
    lat = np.concatenate(([-0.5 * np.pi],
                          (-90.0 + 0.5 * zlatint + np.arange(64) * zlatint) * (np.pi / 180.0), [0.5 * np.pi]))
    n = lat.size
    ph = np.concatenate(([0.0], 0.5 * (zrefp[:-1] + zrefp[1:])))            # zpresh(0..90)
    fx = dict(lat=lat, lon=np.zeros(n), pres_ifc=np.tile(ph, (n, 1)), pres=np.tile(zrefp[:90], (n, 1)),
              temp=np.full((n, 90), 220.0), dpres_mc=np.tile(np.diff(ph), (n, 1)),
              k850=np.full(n, 90, dtype=np.int32), vct_a=30000.0 + half_heights(90, ZTOP - 30000.0))
    cases = [("d00_79_2", 0, 79, 2, 0, 0), ("d04_79_2", 4, 79, 2, 0, 0), ("d06_79_2", 6, 79, 2, 0, 0),
             ("d07_79_2", 7, 79, 2, 0, 0), ("d10_79_2", 10, 79, 2, 0, 0), ("d07_79_0", 7, 79, 0, 0, 0),
             ("d07_79_1", 7, 79, 1, 0, 0), ("d07_79_3", 7, 79, 3, 0, 0), ("d07_79_4", 7, 79, 4, 0, 0),
             ("d00_79_3", 0, 79, 3, 0, 0), ("d07_97_2", 7, 97, 2, 0, 0), ("d07_97_3", 7, 97, 3, 0, 0),
             ("d00_97_0", 0, 97, 0, 0, 0), ("d00_7_0", 0, 7, 0, 0, 0), ("d02_7_0", 2, 7, 0, 0, 0),
             ("d07_9_0", 7, 9, 0, 0, 0), ("d00_10_0", 0, 10, 0, 0, 0)]
    return dict(fx, cases=cases, lat_scm=0.0, lon_scm=0.0)


def gems_probe():
    """Column 0 is ordinary. Column 1 has its surface above 110000 Pa, the last climatology half
    level: ICON leaves zviozo unassigned there (mo_o3_util.f90:1613-1615). Column 2 has its surface
    exactly at 110000 Pa, which neither branch of the search accepts (:1597-1598, :1613). Positive
    control of the guard build; not a banked fixture (vote V7)."""
    return dict(columns([45.0, 45.0, 45.0], [P_SEA, 112000.0, 110000.0], ["standard"] * 3),
                cases=[("probe", 5, 79, 2, 0, 0)], lat_scm=0.0, lon_scm=0.0)


def tune_setup():
    """mo_atm_phy_nwp_config.f90:588-699 alone: mid-level heights on every multiple of 500 m (all
    tune_ozone_z* thresholds are hit exactly) and latitudes on and next to tune_ozone_lat."""
    vct_a = np.arange(36250.0, 0.0, -500.0)
    edge = [np.deg2rad(d) for d in (30.0, 45.0)]
    lat = np.concatenate((np.deg2rad(np.linspace(-90.0, 90.0, 37)),
                          [s * f(e, d) for e in edge for s in (-1.0, 1.0)
                           for f, d in ((np.nextafter, 0.0), (lambda a, b: a, 0.0), (np.nextafter, 4.0))]))
    cases = [(7, 0), (7, 1), (7, 2), (79, 0), (79, 1), (79, 2), (79, 3), (79, 4), (97, 2), (97, 3),
             (9, 2), (10, 1), (0, 2), (5, 1)]
    return dict(vct_a=vct_a, lat=lat, cases=np.array(cases, dtype=np.int32))


def _climatology(n, pfoz):
    """Ozone-like mass mixing ratio [kg/kg] on (n columns, climatology levels)."""
    x = np.log(pfoz / 1000.0)
    col = 1.0 + 0.2 * np.sin(np.arange(n))[:, None]
    return col * (2.0e-8 + 1.5e-5 * np.exp(-0.5 * (x / 1.3) ** 2))


def pl2ml():
    """o3_pl2ml: the 'columns' pressures against two climatology grids; half levels as in
    mo_bc_ozone.f90:513-517 (0, midpoints, 125000 Pa). The short grid's last half level, 45000 Pa,
    is SYNTHETIC (not ICON's 125000 Pa rule): it lies above every surface but the two 420 hPa
    mountains, which is the only way
    to reach the MIN(jk1-1, nlev_pres) clamp at mo_o3_util.f90:487."""
    fx = gems_columns()
    ppf, pph = fx["pres"].copy(), fx["pres_ifc"]
    n = ppf.shape[0]
    grids = {}
    for name, pfoz, last in (("full40", np.geomspace(1.0, 100000.0, 40), 125000.0),
                             ("short25", np.geomspace(10.0, 40000.0, 25), 45000.0)):
        phoz = np.concatenate(([0.0], 0.5 * (pfoz[:-1] + pfoz[1:]), [last]))
        grids[name] = (pfoz, phoz, _climatology(n, pfoz))
    # model full levels exactly on a climatology level: the first and the last of the short grid,
    # an interior and the last of the full grid
    for c, knot in ((0, grids["short25"][0][0]), (1, grids["full40"][0][20]), (2, grids["full40"][0][-1]),
                    (8, grids["short25"][0][-1])):
        k = int(np.searchsorted(pph[c], knot)) - 1
        if not 0 <= k < ppf.shape[1] or not pph[c, k] < knot < pph[c, k + 1]:
            raise SystemExit(f"pl2ml fixture: no layer of column {c} holds the knot {knot}")
        ppf[c, k] = knot
    cases = [("full40", "full40", 1, n, None), ("short25", "short25", 1, n, None),
             ("full40_initval", "full40", 2, n - 1, 0.0)]
    return dict(ppf=ppf, pph=pph, grids=grids, cases=cases)


def timeint():
    """o3_timeint and ICON's time weights, per mtime calendar (1 proleptic Gregorian, 2 365-day,
    3 360-day). Dates: (year, month, day, hour, minute, second, millisecond)."""
    common = [(2021, 1, 5, 0, 0, 0, 0), (2021, 6, 30, 12, 0, 0, 500), (2021, 12, 20, 6, 0, 0, 0),
              (2021, 2, 10, 0, 0, 0, 0), (2021, 9, 15, 23, 59, 59, 999), (2021, 12, 30, 23, 59, 59, 999)]
    per = {
        1: [(2021, 1, 16, 12, 0, 0, 0), (2021, 1, 16, 12, 0, 0, 1), (2021, 2, 15, 0, 0, 0, 0),
            (2024, 2, 15, 12, 0, 0, 0), (2024, 2, 29, 23, 59, 59, 999), (2021, 12, 31, 23, 59, 59, 999),
            (2021, 4, 16, 0, 0, 0, 0)],
        2: [(2021, 1, 16, 12, 0, 0, 0), (2021, 1, 16, 12, 0, 0, 1), (2024, 2, 15, 0, 0, 0, 0),
            (2024, 2, 28, 23, 59, 59, 999), (2021, 12, 31, 23, 59, 59, 999)],
        3: [(2021, 1, 16, 0, 0, 0, 0), (2021, 1, 16, 0, 0, 0, 1), (2021, 2, 30, 12, 0, 0, 0),
            (2021, 2, 16, 0, 0, 0, 0)],
    }
    pfoz = np.geomspace(1.0, 100000.0, 40)
    month = 1.0 + 0.1 * np.cos(2.0 * np.pi * (np.arange(14) - 0.5) / 12.0) + 0.01 * np.arange(14)
    ext_o3 = _climatology(5, pfoz)[:, :, None] * month
    return dict(ext_o3=ext_o3, dates={c: np.array(common + d, dtype=np.int32) for c, d in per.items()})
