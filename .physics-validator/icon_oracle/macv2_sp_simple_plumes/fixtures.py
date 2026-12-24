"""Fixture inputs of the MACv2-SP oracle (RULES.md "Fixture design", vote D7).

Pure numpy and deterministic.  Parameter tables are dicts of float64 arrays whose numpy shape is
ICON's Fortran shape: per plume ``(9,)``, per feature ``(2, 9)``, ``year_weight (nyears, 9)``,
``ann_cycle (2, 52, 9)``.
"""
import datetime

import numpy as np

NPLUMES, NFEATURES, NTIMES = 9, 2, 52
PER_PLUME = ("plume_lat", "plume_lon", "beta_a", "beta_b", "aod_spmx", "aod_fmbg", "ssa550", "asy550", "angstrom")
PER_FEATURE = ("sig_lat_W", "sig_lat_E", "sig_lon_W", "sig_lon_E", "theta", "ftr_weight")
TABLE_VARS = PER_PLUME + PER_FEATURE + ("year_weight", "ann_cycle")
TABLES = ("real", "synthetic", "clamp", "switch")

NLEV = 16
PAD = (1, 2)                     # unused columns before / after the active block (jcs = 2)
SENTINEL = -777.0                # prefill of every output; a value left at it was not written by ICON
AES_F_INIT = -99999.0            # mo_bc_aeropt_splumes_memory.f90:151 (initial value of aer_sp_f1..f4)
LAMBDAS = np.array([300.0, 550.0, np.nextafter(700.0, 0.0), 700.0, np.nextafter(700.0, 1e9), 3470.0])
BAND_CENTRES_NM = (550.0, 700.0, 300.0, 3470.0)   # designed zero-width bands appended to the host's 14
FILL_LIMIT = 1.0e30              # the netCDF default fill value 9.96921e36 lies above it


def read_table(path):
    """ICON's ``data/MACv2.0-SP_v1.nc`` as the netCDF Fortran interface delivers it: float32 widened
    to float64 (exact), dimension order reversed, data order kept (mo_read_netcdf_broadcast_2.f90:762-824)."""
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        nc.set_auto_mask(False)
        table = {}
        for k in TABLE_VARS:
            raw = np.asarray(nc[k][:])
            big = np.abs(raw) >= FILL_LIMIT          # every such value is the variable's own _FillValue
            assert not big.any() or (raw[big] == getattr(nc[k], "_FillValue", None)).all(), k
            table[k] = raw.astype(np.float64).T.copy()
        nyears = len(nc.dimensions["years"])
    return table, nyears


def valid_years(table):
    """Number of leading years whose year_weight is data; the rest of the file is the netCDF fill value."""
    ok = (np.abs(table["year_weight"]) < FILL_LIMIT).all(axis=1)
    n = int(ok.sum())
    assert ok[:n].all() and not ok[n:].any()
    return n


def synthetic(real):
    """The real table with deterministic factors and offsets, so that index mix-ups show: the per-plume
    scalars differ between plumes (the real file has one angstrom and one asy550 for all plumes), east and
    west widths differ for every feature, the year weights of a plume differ between all years and the annual
    cycle of a feature between all weeks (asserted below).  Plume positions are kept, exponents stay above
    one, ssa550 and asy550 stay inside (0, 1).  Plume 2 gets beta_a = 2 exactly.  The years the real file
    leaves at the fill value get a linear ramp down from the last year with data."""
    t = {k: v.copy() for k, v in real.items()}
    n = valid_years(t)
    k = np.arange(1, t["year_weight"].shape[0] - n + 1, dtype=np.float64)[:, None]
    t["year_weight"][n:] = t["year_weight"][n - 1] * (1.0 - 0.004 * k)
    i = np.arange(NPLUMES, dtype=np.float64)
    f = np.arange(NFEATURES, dtype=np.float64)[:, None]
    t["angstrom"] *= 0.6 + 0.1 * i
    t["asy550"] *= 0.9 + 0.02 * i
    t["ssa550"] *= 0.95 + 0.005 * i
    t["beta_a"] *= 1.0 + 0.03 * i
    t["beta_a"][1] = 2.0
    t["beta_b"] *= 1.0 - 0.02 * i
    t["aod_spmx"] *= 1.0 + 0.07 * i
    t["aod_fmbg"] *= 1.0 + 0.05 * i
    for n, k in enumerate(("sig_lat_W", "sig_lat_E", "sig_lon_W", "sig_lon_E")):
        t[k] *= 1.0 + 0.11 * n + 0.01 * (f + 2.0 * i)
    t["theta"] += 0.05 * (f + 1.0) * (i + 1.0)
    t["ftr_weight"] *= 1.0 + 0.03 * f - 0.01 * i
    y = np.arange(t["year_weight"].shape[0], dtype=np.float64)[:, None]
    t["year_weight"] = t["year_weight"] * (1.0 + 0.02 * i) + 0.001 * (i + 1.0) + 1.0e-5 * y
    w = np.arange(NTIMES, dtype=np.float64)[None, :, None]
    t["ann_cycle"] = t["ann_cycle"] * (1.0 + 0.05 * f[:, :, None]) * (1.0 + 0.001 * w) + 1.0e-4 * w
    for k in ("angstrom", "asy550", "ssa550", "beta_a", "beta_b", "aod_spmx", "aod_fmbg"):
        assert np.unique(t[k]).size == NPLUMES, k
    assert (t["sig_lon_E"] != t["sig_lon_W"]).all() and (t["sig_lat_E"] != t["sig_lat_W"]).all()
    assert all(np.unique(t["year_weight"][:, p]).size == t["year_weight"].shape[0] for p in range(NPLUMES))
    assert all(np.unique(t["ann_cycle"][q, :, p]).size == NTIMES for q in range(NFEATURES) for p in range(NPLUMES))
    assert (t["beta_a"] > 1.0).all() and (t["beta_b"] > 1.0).all() and (t["year_weight"] >= 0.0).all()
    assert (0.0 < t["ssa550"]).all() and (t["ssa550"] < 1.0).all() and (t["asy550"] < 1.0).all()
    return t


def clamp(real):
    """Designed, unphysical table that makes the guards of cloud_num_scaling_factor bind: no
    background plume AOD; plume 1 = one feature of column AOD -0.02, active in 1850 and 1851 only and
    alone there.  At the centre of plume 1 the 1850 column has caod_sp + caod_bg = 0 up to rounding
    (dNovrN of order 1e-15, below the 1e-6 floor); in 1851 the weight 1 - 1.5e-7 leaves
    caod_sp + caod_bg = 3e-9, so dNovrN is about 1e-6: divided by the floor it lies inside (0.1, 3)."""
    t = {k: v.copy() for k, v in real.items()}
    t["aod_fmbg"][:] = 0.0
    t["aod_spmx"][0] = -0.02
    t["ftr_weight"][:, 0] = (1.0, 0.0)
    t["ann_cycle"][:, :, 0] = 1.0
    t["year_weight"][:, 0] = 0.0
    t["year_weight"][:2, :] = 0.0
    t["year_weight"][0, 0] = 1.0
    t["year_weight"][1, 0] = 1.0 - 1.5e-7
    return t


# Table "switch" (stage C, vote S3): inputs INSIDE the smoothing bands of the JAX port, which the other tables miss.
# dNovrN at the centre of plume 1 in the years 1850, 1851, ...: 1, then 1/3, 0.1 and 1e-6 (the upper limit, the lower
# limit and the floor of cloud_num_scaling_factor, NWP :773-774) at these relative distances.
SWITCH_DISTANCES = (-0.015, -0.004, 0.0, 0.004, 0.015)
SWITCH_DNOVRN = (1.0,) + tuple(t * (1.0 + e) for t in (1.0 / 3.0, 0.1, 1.0e-6) for e in SWITCH_DISTANCES)
SWITCH_LOWEST_M = (2.0, 5.0, 20.0, 60.0, 120.0)        # height of the lowest level, columns 2-6
SWITCH_BELOW_TOP_M = (2.0, 6.0, 60.0, 140.0)           # distance of a level below 15 km, columns 7-10
SWITCH_BELOW_ORO_M = (2.0, 5.0, 50.0, 140.0)           # distance of the lowest level below the orography, 11-14


def switch(real):
    """The synthetic table with (a) plume 1 = one feature of column AOD -0.02 w(year), alone in 1850-1865 and
    absent later, no background plume AOD: its centre has caod_sp + caod_bg = 0.02 (1 - w), so w sets dNovrN =
    LOG(20 (1 - w) + 1)/LOG(21) to SWITCH_DNOVRN; (b) beta_b = 1.5 for plume 4, so that its profile has an
    infinite slope at 15 km and a level just below shows."""
    t = synthetic(real)
    n = len(SWITCH_DNOVRN)
    t["aod_fmbg"][:] = 0.0
    t["aod_spmx"][0] = -0.02
    t["ftr_weight"][:, 0] = (1.0, 0.0)
    t["ann_cycle"][:, :, 0] = 1.0
    t["year_weight"][:, 0] = 0.0
    t["year_weight"][:n, 1:] = 0.0
    t["year_weight"][:n, 0] = 1.0 - (21.0 ** np.array(SWITCH_DNOVRN) - 1.0) / 20.0
    t["year_weight"][0, 0] = 0.0
    t["beta_b"][3] = 1.5
    return t


def date(year, month, day, seconds=0):
    """(year, day of year, days in year, seconds elapsed in the day), proleptic Gregorian.
    Day of year 1 = 1 January (ICON: mo_bc_greenhouse_gases.f90:144 subtracts 1 to count from 0)."""
    d = datetime.date(year, month, day)
    return (year, d.timetuple().tm_yday, datetime.date(year, 12, 31).timetuple().tm_yday, seconds)


def year_days(year):
    n = datetime.date(year, 12, 31).timetuple().tm_yday
    return [(year, doy, n, 0) for doy in range(1, n + 1)]


# ICON's data/MACv2.0-SP_v1.nc has year_weight data for 1850-2016 only; 2017-2100 are the netCDF fill
# value, which ICON would use as a number.  Dates of the real table stay inside 1850-2016 (the AES
# variant reads the NEXT year on 31 December); the synthetic table covers the years up to 2100.
FULL_DATE = date(2005, 7, 1, 43200)          # the date of the interface-level and wavelength outputs
KERNEL_DATES = (FULL_DATE, date(1851, 1, 1), date(2012, 12, 24))
NO_PLUME_DATE = date(1850, 7, 1)             # year <= 1850: both interfaces return without a change
EDGE_DATES = (
    FULL_DATE, date(1851, 1, 1), date(2000, 2, 29, 21600),
    date(2012, 12, 24), date(2012, 12, 31, 86399),      # AES: week 52; then week 1 of 2013
    date(2016, 6, 15, 64800), date(2016, 12, 30, 86399),
    date(2005, 4, 1, 21599), date(2005, 4, 1, 21600),   # AES: (91 + 0.25) / 365 = 0.25 exactly -> week 14
    date(1850, 7, 1), date(1850, 1, 1), date(1850, 12, 30, 86399),
)
NWP_ONLY_DATES = (date(2016, 12, 31),)       # AES would read 2017 here
SYNTHETIC_DATES = (date(2024, 12, 31, 86399), date(2100, 6, 15, 64800), date(2100, 12, 30, 86399))
SYNTHETIC_NWP_ONLY_DATES = (date(2100, 12, 31),)   # AES rolls it into 2101 and stops (abort case)
CLOUD_NUM_PAIRS = {  # (local date, reference date)
    "real": ((date(1900, 7, 1), FULL_DATE), (date(1975, 7, 1), FULL_DATE), (date(1850, 7, 1), FULL_DATE),
             (FULL_DATE, FULL_DATE), (FULL_DATE, date(1850, 7, 1)), (date(2005, 1, 15), FULL_DATE)),
    # at the centre of plume 1: upper limit (floor active, masked by the limit); lower limit; floor
    # value inside the limits; floor against an equal numerator (1 without the floor)
    "clamp": ((FULL_DATE, date(1850, 7, 1)), (date(1850, 7, 1), FULL_DATE),
              (date(1851, 7, 1), date(1850, 7, 1)), (date(1850, 7, 1), date(1850, 7, 1))),
}
_SY = [date(1850 + k, 7, 1) for k in range(len(SWITCH_DNOVRN))]
CLOUD_NUM_PAIRS["switch"] = (                                      # (local date, reference date)
    tuple((_SY[0], ref) for ref in _SY[1:6])                       # 3 / (1 + e)
    + tuple((loc, _SY[0]) for loc in _SY[6:11])                    # 0.1 (1 + e)
    + tuple((_SY[14], ref) for ref in _SY[11:16]))                 # 1.004e-6 / max(1e-6, 1e-6 (1 + e))
SWITCH_CLOUD_NUM_FAC = tuple(                                      # at the centre of plume 1, up to rounding
    [min(3.0, 3.0 / (1.0 + e)) for e in SWITCH_DISTANCES] + [max(0.1, 0.1 * (1.0 + e)) for e in SWITCH_DISTANCES]
    + [1.004 / max(1.0, 1.0 + e) for e in SWITCH_DISTANCES])
CLAMP_KERNEL_DATES = (FULL_DATE, date(1850, 7, 1), date(1851, 7, 1))
CLOUD_NUM_PAIRS["synthetic"] = CLOUD_NUM_PAIRS["real"] + ((date(2090, 7, 1), FULL_DATE),)
ABORTS = {  # name: (entry, argument)
    "nwp_time_weight_2101": ("nwp_time_weight", date(2101, 1, 1)),
    "nwp_add_2101": ("nwp_add", date(2101, 1, 1)),
    "nwp_cloud_num_local_1849": ("nwp_cloud_num", date(1849, 7, 1)),
    "aes_add_2100_12_31": ("aes_add", date(2100, 12, 31)),
    "aes_time_weight_1849": ("aes_time_weight", 1849.5),
    # calendar numbers no calendar returns, and a negative year: the remaining range checks
    "nwp_time_weight_day_0": ("nwp_time_weight", (2005, 0, 365, 0)),
    "nwp_time_weight_day_366_of_365": ("nwp_time_weight", (2005, 366, 365, 0)),
    "aes_time_weight_negative": ("aes_time_weight", -0.5),
    # year_fr - FLOOR(year_fr) rounds to exactly 1, so iweek = 53 (vote F6, codex); iyear < 1 holds too, in the same IF
    "aes_time_weight_minus_2_pow_55": ("aes_time_weight", -2.0 ** -55),
}
ABORT_EXPECT = {  # variant: (line on stderr, exit status)
    "nwp": ("FINISH mo_bc_aeropt_splumes:set_time_weight: time index out of bounds", 1),
    "aes": ("STOP Time out of bounds in set_time_weight", 0),
}


def dates(name, variant):
    """Dates of the time-weight fixtures of table `name` for `variant` in ("nwp", "aes")."""
    d = list(EDGE_DATES)
    if name != "switch":
        d += year_days(2005) + year_days(2012)
    if name == "synthetic":
        d += list(SYNTHETIC_DATES)
    if variant == "nwp":
        d += list(NWP_ONLY_DATES) + (list(SYNTHETIC_NWP_ONLY_DATES) if name == "synthetic" else [])
    return d


def year_fraction(d):
    """Same operations, in the same order, as mo_bc_aeropt_splumes_opt.f90:582-585."""
    year, doy, ndays, secs = d
    return float(year) + ((float(doy) + float(secs) / 86400.0) / float(ndays))


def beyond(base, centre):
    """The first longitude past `base` (away from zero) whose offset from `centre` differs from the
    offset of `base`: the next representable longitude can round back onto the threshold."""
    x = base
    while x - centre == base - centre:
        x = np.nextafter(x, np.copysign(np.inf, base))
    return x


def columns(table):
    """Longitude and latitude in degrees for the kernel-level calls."""
    plon, plat = table["plume_lon"], table["plume_lat"]
    rng = np.random.default_rng(20261223)
    lon = list(plon)                                    # 0-8: plume centres, delta_lon = 0 for the own plume
    lat = list(plat)
    up, down = np.inf, -np.inf
    for base, la in ((plon[0] + 260.0, plat[0] + 3.0), (plon[0] - 260.0, plat[0] - 3.0)):   # 9-12: plume 1, 260 deg
        lon += [base, beyond(base, plon[0])]
        lat += [la, la]
    for base, la in ((plon[2] + 180.0, plat[2] + 2.0), (plon[2] - 180.0, plat[2] - 2.0)):   # 13-16: plume 3, 180 deg
        lon += [base, beyond(base, plon[2])]
        lat += [la, la]
    # 17-18: one representable step east and west of plume 4, 4 degrees north, where the east and west widths count
    # (vote Y22); 19-20: poles
    lon += [np.nextafter(plon[3], up), np.nextafter(plon[3], down), 0.0, 180.0]
    lat += [plat[3] + 4.0, plat[3] + 4.0, 90.0, -90.0]
    lon += list(rng.uniform(-180.0, 180.0, 7)) + list(rng.uniform(0.0, 360.0, 8))           # 21-27, 28-35
    lat += list(rng.uniform(-90.0, 90.0, 15))
    lon, lat = np.array(lon), np.array(lat)
    # the realised offsets are the intended ones (vote D7, codex)
    assert lon[9] - plon[0] == 260.0 and lon[10] - plon[0] > 260.0
    assert lon[11] - plon[0] == -260.0 and lon[12] - plon[0] < -260.0
    assert lon[13] - plon[2] == 180.0 and lon[14] - plon[2] > 180.0
    assert lon[15] - plon[2] == -180.0 and lon[16] - plon[2] < -180.0
    assert lon[17] - plon[3] > 0.0 > lon[18] - plon[3]
    assert all(lon[i] - plon[i] == 0.0 for i in range(NPLUMES))
    return lon, lat


def switch_geometry(table):
    """Table "switch", 16 columns.  0: centre of plume 1.  1: on the longitude of plume 4 (offset exactly 0), 4
    degrees north of it.  2-6: lowest level 2 to 120 m above sea level.  7-10: a level just below 15 km.
    11-14: lowest level below the orography argument.  15: lowest level 1 mm above sea level.  Columns 2-15 are
    near plume 4."""
    k = np.arange(16.0)
    lon, lat = table["plume_lon"][3] + 0.5 * (k - 8.0), table["plume_lat"][3] + 0.25 * (k - 8.0)
    lon[0], lat[0] = table["plume_lon"][0], table["plume_lat"][0]
    lon[1], lat[1] = table["plume_lon"][3], table["plume_lat"][3] + 4.0
    zh = np.tile(30000.0 * (np.arange(NLEV + 1) / NLEV) ** 1.5, (16, 1))
    z, dz, oro = 0.5 * (zh[:, 1:] + zh[:, :-1]), zh[:, 1:] - zh[:, :-1], np.zeros(16)
    z[2:7, 0], z[15, 0] = SWITCH_LOWEST_M, 1.0e-3
    z[np.arange(7, 11), np.argmin(np.abs(z[0] - 15000.0))] = 15000.0 - np.array(SWITCH_BELOW_TOP_M)
    oro[11:15] = z[11:15, 0] + np.array(SWITCH_BELOW_ORO_M)
    assert lon[1] - table["plume_lon"][3] == 0.0 and (np.diff(z, axis=1) > 0.0).all()
    return lon, lat, z, dz, oro


def geometry(table, name="real"):
    """Kernel-level inputs (bottom-up levels, degrees) and interface-level inputs (top-down, radians)."""
    if name == "switch":
        return _host_view(*switch_geometry(table))
    lon, lat = columns(table)
    ncol = lon.size
    surface = np.array([0.0, 300.0, 1500.0, 5000.0, -400.0])[np.arange(ncol) % 5]
    eta = (np.arange(NLEV + 1) / NLEV) ** 1.5
    zh = surface[:, None] + (30000.0 - surface[:, None]) * eta[None, :]
    z, dz = 0.5 * (zh[:, 1:] + zh[:, :-1]), zh[:, 1:] - zh[:, :-1]
    oro = surface.copy()
    oro[21] = z[21, 2] + 10.0                      # three lowest levels below the orography argument
    oro[22] = z[22, 0]                             # a level exactly at z = oro
    z[23, np.argmin(np.abs(z[23] - 15000.0))] = 15000.0   # a level exactly at the 15 km clip
    z[24, 0], z[24, 1] = -0.0, 0.0                 # signed zeros
    assert (z[4, 0] < 0.0) and (z[:, -1] > 15000.0).all()
    return _host_view(lon, lat, z, dz, oro)


def _host_view(lon, lat, z, dz, oro):
    lon180 = (lon + 180.0) % 360.0 - 180.0         # ICON cell centres are in [-pi, pi)
    return dict(lon=lon, lat=lat, z=z, dz=dz, oro=oro, lon_rad=np.deg2rad(lon180), lat_rad=np.deg2rad(lat),
                zf=z[:, ::-1].copy(), dz_td=dz[:, ::-1].copy())


def bands(host_limits):
    """wv1, wv2 [cm-1]: the host's SW bands plus zero-width bands at the designed centres."""
    centre = np.array([1.0e7 / nm for nm in BAND_CENTRES_NM])
    return np.concatenate([host_limits[:, 0], centre]), np.concatenate([host_limits[:, 1], centre])


def background(ncol, nlev, nb):
    """Background optics, index 1 = lowest level (the `_vr` arrays of ICON); two all-zero columns."""
    rng = np.random.default_rng(1850)
    aod, ssa, asy = (rng.uniform(lo, hi, (ncol, nlev, nb)) for lo, hi in ((0.0, 0.3), (0.7, 1.0), (0.5, 0.8)))
    for a in (aod, ssa, asy):
        a[:2] = 0.0
    return aod, ssa, asy
