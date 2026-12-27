"""Synthetic fixtures for the compiled ICON Kinne aerosol optics oracle (RULES.md "Fixture design").

Nothing of the scheme is computed here.  A case is a dict that ``run_oracle.py`` feeds to ICON's own
``read_bc_aeropt_kinne`` (through the in-memory file stub) and ``set_bc_aeropt_kinne``:

    calendar       mtime calendar id (1 proleptic Gregorian, 2 365-day, 3 360-day)
    dates          (ndate, 7) year, month, day, hour, minute, second, millisecond
  and, unless the case only tabulates the month weights:
    zf, dz         (ncol, klev) full-level height and thickness in m, ICON order (index 0 = model top)
    nblks          number of blocks the columns are split into (ICON's memory layout)
    nb_sw, nb_lw   number of bands
    run_start, run_stop, read_date   experiment dates and the date the reader is called with
    filename_year  ICON's l_filename_year (yearly fine-mode files)
    from_coupler   -1 opt_from_coupler absent, 0 passed .FALSE., 1 passed .TRUE.
    files          list of in-memory files: name, profile_name, aod/ssa/asy (ncol, nband, 12),
                   profile (ncol, 40, 12), delta_z            (from_coupler < 1)
    coupler        dict of the ten coupled fields (ncol, nband or 40)   (from_coupler == 1)
    jcs, jce       1-based column range the kernel is called with
    prefill        finite value the four output arrays hold before the call

Random numbers come from ``numpy.random.RandomState`` (frozen stream, vote 2 W8).
"""
import numpy as np

NSW, NLW, NLEVC, KLEV = 14, 16, 40, 26          # ICON: files *_sw_b14_*, *_lw_b16_*, lev_clim = 40
GREGORIAN, DAYS365, DAYS360 = 1, 2, 3           # mtime calendar ids (libmtime.f90:44-49)
SW_COA, LW_COA, SW_FIN = "bc_aeropt_kinne_sw_b14_coa", "bc_aeropt_kinne_lw_b16_coa", "bc_aeropt_kinne_sw_b14_fin"
COUPLER_FIELDS = ("aod_f_s", "ssa_f_s", "asy_f_s", "aod_c_s", "ssa_c_s", "asy_c_s", "aod_c_f", "ssa_c_f",
                  "z_km_aer_f_mo", "z_km_aer_c_mo")


def column(z_sfc, dz0, ratio, klev=KLEV):
    """Stretched column: layer thickness dz0 at the ground growing by ``ratio`` per level.  ICON order."""
    dz = dz0 * ratio ** np.arange(klev)
    zh = z_sfc + np.concatenate([[0.0], np.cumsum(dz)])
    return (0.5 * (zh[1:] + zh[:-1]))[::-1], dz[::-1]


def columns(specs):
    zf, dz = zip(*(column(*s) for s in specs))
    return np.array(zf), np.array(dz)


def edge_heights(delta_z):
    """Heights on, just below and just above the edges (n - 1/2) delta_z of the climatology bins
    n = 1, 2, 7, 20, 40, 41 (41 is the first bin outside the table), plus negative and far-out values."""
    z = [-1000.0, -250.0, 0.0, 123.456, 15000.0, 20000.0, 25000.0, 1.0e5]
    for n in (1, 2, 7, 20, 40, 41):
        e = (n - 0.5) * delta_z
        z += [np.nextafter(e, -np.inf), e, np.nextafter(e, np.inf)]
    return np.sort(np.array(z))[::-1]


def profiles(rs, ncol, delta_z, flat=()):
    """Extinction profile on the 40 climatology levels, 12 months: decaying with height, zero above a
    column-dependent level; columns in ``flat`` get a profile without decay or cut (every bin non-zero, so
    that a lookup clamped at the table top or a wrong table height cannot hide behind zeros; vote 4 Y1)."""
    z = (np.arange(NLEVC) + 0.5) * delta_z
    scale = rs.uniform(1500.0, 4000.0, size=(ncol, 1, 1))
    p = np.exp(-z[None, :, None] / scale) * rs.uniform(0.6, 1.4, size=(ncol, NLEVC, 12)) * 1.0e-3
    top = rs.randint(22, NLEVC + 1, size=ncol)
    for c in range(ncol):
        if c in flat:
            p[c] = rs.uniform(0.5e-4, 1.5e-4, size=(NLEVC, 12))
        else:
            p[c, top[c]:] = 0.0
    return p


def kinne_file(rs, name, ncol, nband, delta_z, longwave=False, flat=()):
    lo, hi = ((0.001, 0.1), (0.2, 0.7)) if longwave else ((0.005, 0.4), (0.75, 0.99))
    return dict(name=name + ".nc", profile_name="z_aer_fine_mo" if "_fin" in name else "z_aer_coarse_mo",
                aod=rs.uniform(*lo, size=(ncol, nband, 12)), ssa=rs.uniform(*hi, size=(ncol, nband, 12)),
                asy=rs.uniform(0.55, 0.85, size=(ncol, nband, 12)),
                profile=profiles(rs, ncol, delta_z, flat), delta_z=delta_z)


def files(rs, ncol, nb_sw=NSW, nb_lw=NLW, delta_z=500.0, fine_years=(), flat=()):
    """The three files ICON reads (mo_bc_aeropt_kinne.f90:327-349); yearly fine-mode files if fine_years."""
    fs = [kinne_file(rs, SW_COA, ncol, nb_sw, delta_z, flat=flat),
          kinne_file(rs, LW_COA, ncol, nb_lw, delta_z, longwave=True, flat=flat)]
    fine = [f"{SW_FIN}_{y}" for y in fine_years] or [SW_FIN]
    return fs + [kinne_file(rs, n, ncol, nb_sw, delta_z, flat=flat) for n in fine]


def base(rs, zf, dz, dates, year=2020, flat=(), **over):
    ncol = zf.shape[0]
    case = dict(calendar=GREGORIAN, dates=dates, zf=zf, dz=dz, nblks=1, nb_sw=NSW, nb_lw=NLW,
                run_start=(year, 1, 1, 0, 0, 0, 0), run_stop=(year + 1, 1, 1, 0, 0, 0, 0),
                read_date=(year, 1, 1, 0, 0, 0, 0), filename_year=0, from_coupler=0,
                jcs=1, jce=ncol, prefill=-999.0)
    case.update(over)
    if "files" not in case and "coupler" not in case:
        case["files"] = files(rs, ncol, case["nb_sw"], case["nb_lw"], flat=flat)
    return case


def clim():
    """Climatological files, months 0..13; twelve columns built for the kernel's guards (RULES.md)."""
    rs = np.random.RandomState(20261223)
    zf, dz = columns([(0.0, 20.0, 1.27), (5500.0, 25.0, 1.25), (-400.0, 15.0, 1.29), (120.0, 20.0, 1.27),
                      (850.0, 30.0, 1.24), (30.0, 18.0, 1.28), (300.0, 22.0, 1.26), (1500.0, 20.0, 1.26),
                      (20300.0, 50.0, 1.20), (0.0, 20.0, 1.27), (2200.0, 24.0, 1.25), (10.0, 16.0, 1.28)])
    zf[9] = edge_heights(500.0)                          # column 9: bin edges, own thicknesses
    dz[9] = rs.uniform(10.0, 900.0, size=KLEV)
    fs = files(rs, 12, flat=(9,))
    sw_coa, lw_coa, sw_fin = fs
    lw_coa["profile"][[3, 5]] = 0.0                      # 3, 5: no coarse profile (LW file wins, :339)
    sw_fin["profile"][[4, 5]] = 0.0                      # 4, 5: no fine profile
    sw_coa["aod"][6] = 0.0                               # 6: no aerosol in the shortwave at all
    sw_fin["aod"][6] = 0.0
    lw_coa["profile"][7] *= -1.0                         # 7: negative profile integral (unphysical data)
    sw_coa["aod"][10] = 0.0                              # 10: fine mode only
    sw_fin["aod"][11] = 0.0                              # 11: coarse mode only
    sw_coa["aod"][0, 3] = 0.0                            # column 0, fourth band: tau = 0 inside a column
    sw_fin["aod"][0, 3] = 0.0
    dates = [(2020, 1, 1, 0, 0, 0, 0), (2020, 1, 16, 12, 0, 0, 0), (2020, 1, 16, 12, 0, 0, 1),
             (2020, 2, 20, 18, 30, 0, 0), (2020, 7, 1, 0, 0, 0, 0), (2020, 12, 20, 12, 34, 56, 789),
             (2020, 12, 31, 23, 59, 59, 999)]
    return base(rs, zf, dz, dates, files=fs)


def small_columns(n):
    return columns([(0.0, 20.0, 1.27), (3100.0, 25.0, 1.25), (-350.0, 15.0, 1.29), (640.0, 28.0, 1.24),
                    (1800.0, 21.0, 1.26), (75.0, 17.0, 1.28)][:n])


def transient():
    """Yearly fine-mode files (slots 0 and 13 come from the neighbouring years), delta_z = 400 m,
    opt_from_coupler absent, non-leap year."""
    rs = np.random.RandomState(20261224)
    zf, dz = small_columns(4)
    fs = files(rs, 4, delta_z=400.0, fine_years=(2020, 2021, 2022), flat=(1,))
    dates = [(2021, 1, 5, 3, 0, 0, 0), (2021, 2, 20, 0, 0, 0, 0), (2021, 12, 25, 6, 0, 0, 0)]
    return base(rs, zf, dz, dates, year=2021, files=fs, filename_year=1, from_coupler=-1)


def coupler():
    """Fields delivered by a coupler: month slot 1 only, 500 m spacing hard-wired.  ICON computes the
    month weights and ignores them, so the two dates must give identical results (vote 4 Y3)."""
    rs = np.random.RandomState(20261225)
    zf, dz = small_columns(4)
    sw_coa, lw_coa, sw_fin = files(rs, 4, flat=(2,))
    fields = dict(aod_f_s=sw_fin["aod"], ssa_f_s=sw_fin["ssa"], asy_f_s=sw_fin["asy"], aod_c_s=sw_coa["aod"],
                  ssa_c_s=sw_coa["ssa"], asy_c_s=sw_coa["asy"], aod_c_f=lw_coa["aod"], ssa_c_f=lw_coa["ssa"],
                  z_km_aer_f_mo=sw_fin["profile"], z_km_aer_c_mo=lw_coa["profile"])
    return base(rs, zf, dz, [(2020, 8, 17, 9, 0, 0, 0), (2020, 2, 29, 23, 0, 0, 0)], from_coupler=1,
                coupler={k: np.ascontiguousarray(v[:, :, 7]) for k, v in fields.items()})


def subrange():
    """Kernel called on columns 3..4 of 6; the other columns keep the pre-fill value."""
    rs = np.random.RandomState(20261226)
    zf, dz = small_columns(6)
    return base(rs, zf, dz, [(2020, 5, 5, 5, 5, 5, 5)], flat=(2,), jcs=3, jce=4)


def bands53():
    """Five shortwave and three longwave bands."""
    rs = np.random.RandomState(20261227)
    zf, dz = small_columns(3)
    return base(rs, zf, dz, [(2020, 3, 3, 0, 0, 0, 0), (2020, 10, 28, 21, 0, 0, 0)], flat=(0,), nb_sw=5, nb_lw=3)


def blocks():
    """Two blocks of three columns with different data; the kernel is called for jb = 1 and jb = 2."""
    rs = np.random.RandomState(20261228)
    zf, dz = small_columns(6)
    return base(rs, zf, dz, [(2020, 9, 9, 9, 9, 9, 9)], flat=(1, 4), nblks=2, jce=3)


def short():
    """A run of under three months: ICON allocates and reads only the months it needs."""
    rs = np.random.RandomState(20261229)
    zf, dz = small_columns(3)
    dates = [(2020, 3, 25, 0, 0, 0, 0), (2020, 4, 30, 12, 0, 0, 0), (2020, 6, 5, 0, 0, 0, 0)]
    return base(rs, zf, dz, dates, flat=(0,), run_start=(2020, 3, 20, 0, 0, 0, 0), run_stop=(2020, 6, 10, 0, 0, 0, 0),
                read_date=(2020, 3, 20, 0, 0, 0, 0))


def nan_piz0():
    """Single-scattering albedo 0 in both modes with tau /= 0: ICON divides 0 by 0 (:663-665).
    Column 0: every band; column 1: bands 3 and 10 only.  Hard-limit only."""
    rs = np.random.RandomState(20261230)
    zf, dz = small_columns(2)
    fs = files(rs, 2, flat=(1,))
    for f in (fs[0], fs[2]):
        f["ssa"][0] = 0.0
        f["ssa"][1, [2, 9]] = 0.0
    return base(rs, zf, dz, [(2020, 4, 10, 0, 0, 0, 0)], files=fs)


def ramp_heights(delta_z):
    """Heights in and around the lookup ramps of the port's smooth default (centred on the bin edges
    (n - 1/2) delta_z, 0.01 delta_z wide; vote 8 E2): at both ends, inside, just outside; the table top is
    n = 41.  16249.999999999998 m is one ulp below edge 33: ICON's ``z*rdz_clim + 0.5`` rounds up to 33
    there, ``z/dz_clim + 0.5`` does not (vote 8 E1)."""
    z = [5000.0, 26000.0]
    for n, offsets in ((1, (-1.0, 1.0)), (2, (-2.5, -1.0, 0.5, 2.5)), (7, (-3.0, -2.5, -1.0, 0.5, 2.5, 3.0)),
                       (20, (-2.5, -1.0, 0.5, 2.5)), (33, (1.0,)), (41, (-3.0, -2.5, -1.0, 0.5, 2.5, 3.0))):
        z += [(n - 0.5) * delta_z + d for d in offsets]
    return np.sort(np.array(z + [np.nextafter(32.5 * delta_z, -np.inf)]))[::-1]


def ramps():
    """Inputs inside the ramps of the port's smooth default (vote 8 E2); for ICON an ordinary case.
    Columns: 0 heights of ``ramp_heights``; 1, 2 surface just below the table top (small profile integral);
    3 shortwave optical depths 1e-8..1e-4; 4 single-scattering albedos 1e-7..1e-3."""
    rs = np.random.RandomState(20261231)
    zf, dz = columns([(0.0, 20.0, 1.27), (20100.0, 50.0, 1.20), (20150.0, 50.0, 1.20), (0.0, 20.0, 1.27),
                      (400.0, 22.0, 1.26)])
    zf[0] = ramp_heights(500.0)
    dz[0] = rs.uniform(10.0, 900.0, size=KLEV)
    fs = files(rs, 5, flat=(0, 1, 2))
    decades = np.array([1.0e-8, 1.0e-7, 1.0e-6, 1.0e-5])
    for f in (fs[0], fs[2]):                             # coarse and fine shortwave files
        f["aod"][3] = rs.uniform(1.0, 10.0, size=(NSW, 12)) * decades[rs.randint(0, 4, size=(NSW, 1))]
        f["ssa"][4] = rs.uniform(1.0, 10.0, size=(NSW, 12)) * 10.0 * decades[rs.randint(0, 4, size=(NSW, 1))]
    return base(rs, zf, dz, [(2020, 6, 8, 0, 0, 0, 0)], files=fs)


def month_days(calendar, year, month):
    if calendar == DAYS360:
        return 30
    leap = calendar == GREGORIAN and year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    return (31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)[month - 1]


def weight_dates(calendar, year, months=range(1, 13)):
    """Per month: its first millisecond, the last millisecond before the middle, the middle (the `<=`
    arm of mo_bcs_time_interpolation.f90:64), one millisecond later, and its last millisecond."""
    dates = []
    for month in months:
        n = month_days(calendar, year, month)
        for ms in (0, n * 43200000 - 1, n * 43200000, n * 43200000 + 1, n * 86400000 - 1):
            s, ms = divmod(ms, 1000)
            m, s = divmod(s, 60)
            h, m = divmod(m, 60)
            d, h = divmod(h, 24)
            dates.append((year, month, d + 1, h, m, s, ms))
    return dates


def tiw_gregorian():
    return dict(calendar=GREGORIAN, dates=weight_dates(GREGORIAN, 2020) + weight_dates(GREGORIAN, 2021, [2])
                + weight_dates(GREGORIAN, 1900, [2]) + weight_dates(GREGORIAN, 2000, [2]))


def tiw_365():
    return dict(calendar=DAYS365, dates=weight_dates(DAYS365, 2020))


def tiw_360():
    return dict(calendar=DAYS360, dates=weight_dates(DAYS360, 2020))


CASES = dict(clim=clim, transient=transient, coupler=coupler, subrange=subrange, bands53=bands53, blocks=blocks,
             short=short, nan_piz0=nan_piz0, ramps=ramps, tiw_gregorian=tiw_gregorian, tiw_365=tiw_365,
             tiw_360=tiw_360)
