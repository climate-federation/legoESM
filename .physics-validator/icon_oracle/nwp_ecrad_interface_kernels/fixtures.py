"""Seeded synthetic inputs for the ICON ecRad-interface oracle (RULES.md "Fixture design", votes F1-F5).

ICON has no standalone driver for these routines, so the inputs are synthetic but physical:
[ncol, nlev] arrays, level 0 = model top (ICON's jk = 1), half levels [ncol, nlev + 1].
Everything ICON takes from OUTSIDE the two scheme files is a plain input here: the ecRad
fluxes, the NIR/VIS/PAR band weights (ecRad ``get_sw_weights``; SYNTHETIC values), the Tegen
band tables (ICON's own DATA statements, read back from the compiled oracle, or SYNTHETIC),
the greenhouse-gas file values, the droplet number, the effective radii of ``mo_reff_main``.

``CASES`` is a list of ``(name, kernels, make, settings)``; ``make(defaults)`` returns the
input dict.  The same dict feeds the compiled oracle (run_oracle.py) and, later, the port.
"""
import numpy as np

NCOL, NLEV, NLW, NSW = 12, 16, 16, 14          # vote F2; 16 LW + 14 SW bands = RRTMG (ICON's default gas model)
QCRIT_RAD = 5e-5                               # mo_nwp_ecrad_utilities.f90:357 (only to place the tie)
IQC, IQI, IQR, IQS, IQG = 1, 2, 3, 4, 5        # mo_ecrad.f90:155
KERNELS = ("single_level", "thermodynamics", "clouds", "gas", "store_fluxes", "add_3d", "tegen")
KERNEL_INPUTS = dict(                           # what each oracle entry reads (run_oracle.py k_*); banked per case
    single_level=("lon", "lat", "sfc"),
    thermodynamics=("temp", "pres", "pres_ifc"),
    clouds=("lon", "lat", "q", "clc", "temp", "pres", "acdnc", "land", "reff", "fsd"),
    gas=("ghg", "o3", "qv", "pres", "ext"),
    store_fluxes=("cosmu0", "mask", "nw", "ib", "wgt", "flx", "band", "zsct"),
    add_3d=("clc", "pres", "temp", "cosmu0", "flx"),
    tegen=("zaeq", "scal"))


def grid(rng, n, k):
    ps = rng.uniform(9.6e4, 1.03e5, n)
    ptop = rng.uniform(20.0, 300.0, n)                       # model top far above 100 hPa
    eta = np.linspace(0.0, 1.0, k + 1) ** 2.2
    pres_ifc = ptop[:, None] + (ps - ptop)[:, None] * eta[None, :]
    pres = pres_ifc[:, :-1] + rng.uniform(0.35, 0.65, (n, k)) * np.diff(pres_ifc, axis=1)
    temp = np.maximum(205.0, 288.0 * (pres / ps[:, None]) ** 0.19) + rng.normal(0.0, 1.5, (n, k))
    return dict(pres_ifc=pres_ifc, pres=pres, temp=temp)


def ifc_from_full(pres):
    """Half-level pressures consistent with hand-set full levels (midpoints, top = p/2, surface = p + 2000)."""
    mid = 0.5 * (pres[:, :-1] + pres[:, 1:])
    return np.concatenate([0.5 * pres[:, :1], mid, pres[:, -1:] + 2000.0], axis=1)


def logu(rng, lo, hi, shape, zero=0.0):
    x = 10.0 ** rng.uniform(lo, hi, shape)
    if zero:
        x[rng.uniform(size=shape) < zero] = 0.0
    return x


def surface(rng, n, cosmu0=None, ties=True):
    lon = rng.uniform(-np.pi, np.pi, n)
    lat = rng.uniform(-0.5 * np.pi, 0.5 * np.pi, n)
    if ties:                                                 # vote F5: lon * 108000000 = n + 0.5 exactly, lat = 0
        m = min(n, 4)
        lon[:m] = (np.array([3.0, -3.0, 1.0, -1.0]) * 2.0 ** -9)[:m]   # 632812.5 (even n), -632812.5, 210937.5 (odd n), -210937.5
        lat[:m] = 0.0
    if n >= 8:
        lat[4:8] = [0.5 * np.pi, -0.5 * np.pi, 0.0, np.pi / 3.0]   # poles, equator, 60 N
        lon[4] = np.pi
    if cosmu0 is None:
        cosmu0 = rng.uniform(-0.3, 1.0, n)
    sfc = np.stack([cosmu0, rng.uniform(240.0, 310.0, n), rng.uniform(0.05, 0.8, n), rng.uniform(0.05, 0.8, n),
                    rng.uniform(0.05, 0.8, n), rng.uniform(0.05, 0.8, n), rng.uniform(0.9, 1.0, n)], axis=1)
    return dict(lon=lon, lat=lat, sfc=sfc, cosmu0=np.array(cosmu0, dtype=float))


def clouds(rng, n, k):
    clc = rng.uniform(0.0, 1.0, (n, k))
    clc[rng.uniform(size=(n, k)) < 0.35] = 0.0
    clc[rng.uniform(size=(n, k)) < 0.08] = 1.0
    q = np.stack([logu(rng, -6.7, -2.7, (n, k), 0.3), logu(rng, -9.0, -3.0, (n, k), 0.3),      # qc, qi
                  logu(rng, -6.0, -3.0, (n, k), 0.3), logu(rng, -6.0, -3.0, (n, k), 0.3),      # qr, qs
                  logu(rng, -6.0, -3.0, (n, k), 0.3)], axis=-1)                               # qg
    fr_land = rng.choice([0.0, 1.0, 0.37], n)
    land = np.stack([fr_land, fr_land * rng.choice([0.0, 1.0, 0.5], n)], axis=1)                # fr_land, fr_glac
    reff = np.stack([logu(rng, -6.3, -4.2, (n, k)), logu(rng, -5.7, -3.7, (n, k)),             # liquid, frozen
                     logu(rng, -4.5, -2.5, (n, k)), logu(rng, -4.5, -2.5, (n, k)),             # rain, snow
                     logu(rng, -4.5, -2.5, (n, k))], axis=-1)                                  # graupel
    return dict(clc=clc, q=q, acdnc=rng.uniform(2.0e7, 3.0e8, (n, k)), land=land, reff=reff,
                fsd=rng.uniform(0.3, 1.5, (n, k)))


def gas(rng, n, k):
    return dict(qv=logu(rng, -6.0, -2.0, (n, k)), o3=logu(rng, -8.0, -5.0, (n, k)),
                ext=logu(rng, -9.0, -3.0, (n, k, 8)),
                # ghg_co2mmr, ghg_ch4mmr, ghg_n2ommr, ghg_cfcmmr(1:2): file values in ICON, arbitrary here
                ghg=np.array([6.0e-4, 1.0e-6, 4.9e-7, 1.0e-9, 2.0e-9]))


def band_weights(sentinel):
    """SYNTHETIC stand-in for ecRad get_sw_weights: 1-based band indices and weights of NIR, VIS, PAR.
    Entries beyond nweight hold band 1 / the sentinel so a read past nweight would show in the outputs."""
    nw = np.array([10, 4, 3], np.int32)
    ib = np.ones((100, 3), np.int32)
    wgt = np.full((100, 3), sentinel)
    ib[:10, 0], wgt[:10, 0] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 14], [1.0] * 8 + [0.4219, 0.8125]
    ib[:4, 1], wgt[:4, 1] = [9, 10, 11, 12], [0.5781, 1.0, 1.0, 0.6832]
    ib[:3, 2], wgt[:3, 2] = [9, 10, 11], [0.5781, 1.0, 0.3516]
    return dict(nw=nw, ib=ib, wgt=wgt)


def fluxes(rng, n, k, cosmu0, dark_nonzero=False):
    """Stand-in for ecRad's output with solar_irradiance = 1 (mo_nwp_ecrad_interface.f90:240)."""
    s = np.linspace(0.0, 1.0, k + 1)[None, :] ** 2
    mu = np.where(cosmu0 > 0.0, cosmu0, 0.3 if dark_nonzero else 0.0)[:, None]
    a = rng.uniform(0.15, 0.75, (n, 1))
    sw_dn = mu * (1.0 - a * s)
    sw_up = sw_dn * rng.uniform(0.05, 0.5, (n, 1)) * (0.6 + 0.4 * s)
    sw_dn_clear = mu * (1.0 - 0.5 * a * s)
    sw_up_clear = 0.8 * sw_up
    direct = rng.uniform(0.0, 1.0, (n, 1))
    sw_dn_direct = sw_dn * direct * (1.0 - 0.3 * s)
    lw_dn = 80.0 + 300.0 * s + rng.uniform(0.0, 20.0, (n, k + 1))
    lw_up = lw_dn + 30.0 + rng.uniform(0.0, 40.0, (n, k + 1))
    lw_dn_clear = lw_dn - rng.uniform(0.0, 30.0, (n, k + 1))
    lw_up_clear = lw_up + rng.uniform(0.0, 5.0, (n, k + 1))
    flx = np.stack([sw_dn, sw_up, lw_dn, lw_up, sw_dn_clear, sw_up_clear, lw_dn_clear, lw_up_clear, sw_dn_direct],
                   axis=-1)
    frac = rng.dirichlet(np.ones(NSW), n)                    # (n, nb)
    total = (frac * sw_dn[:, -1:]).T                         # (nb, n)
    band = np.stack([total, total * rng.uniform(0.0, 1.0, (NSW, n))], axis=-1)
    return dict(flx=flx, band=band, zsct=1361.371 * 1.0167, mask=(cosmu0 > 0.0).astype(np.int32))  # mask: :361-369


def tegen_synthetic_tables(rng):
    return np.stack([rng.uniform(0.01, 0.5, (NLW + NSW, 5)), rng.uniform(0.05, 1.5, (NLW + NSW, 5)),
                     rng.uniform(0.3, 0.9, (NLW + NSW, 5))], axis=-1)


def make(seed, n=NCOL, k=NLEV, defaults=None, design=None, synthetic_tables=False, cosmu0=None):
    rng = np.random.default_rng(seed)
    fx = dict(ncol=n, nlev=k)
    fx.update(grid(rng, n, k))
    fx.update(surface(rng, n, cosmu0))
    fx.update(clouds(rng, n, k))
    fx.update(gas(rng, n, k))
    fx.update(band_weights(defaults["sentinel"]))
    fx.update(fluxes(rng, n, k, fx["cosmu0"], dark_nonzero=(design == "thresholds")))
    fx["zaeq"] = logu(rng, -4.0, -1.0, (n, k, 5))
    fx["scal"] = tegen_synthetic_tables(rng) if synthetic_tables else defaults["tegen_tables"]
    if design:
        DESIGNS[design](fx, rng, defaults)
    return fx


def design_reff_ties(fx, rng, d):
    """Effective radii exactly at and one ulp beside each clamp (2/32 um liquid, 5/99 um frozen), q exactly
    at qcrit_rad, cloud cover one ulp above 1 (only the ecrad_check_input clamp MIN(fraction, 1) sees it)."""
    r = fx["reff"]
    r[0, :8, 0] = [2e-6, np.nextafter(2e-6, 0), np.nextafter(2e-6, 1), 32e-6, np.nextafter(32e-6, 0),
                   np.nextafter(32e-6, 1), 1e-7, 1e-3]
    r[0, 8:, 1] = [5e-6, np.nextafter(5e-6, 0), np.nextafter(5e-6, 1), 99e-6, np.nextafter(99e-6, 0),
                   np.nextafter(99e-6, 1), 1e-7, 1e-3]
    for i in (2, 3, 4):                                       # qr, qs, qg
        fx["q"][1, :3, i] = [QCRIT_RAD, np.nextafter(QCRIT_RAD, 1), np.nextafter(QCRIT_RAD, 0)]
    fx["clc"][2, :2] = np.nextafter(1.0, 2.0)
    fx["q"][2, :2, 2:] = 0.0                                 # no large hydrometeor there (it would set fraction = 1)
    fx["clc"][1, :3] = 0.0                                    # large hydrometeors in clear air set fraction = 1


def design_thresholds(fx, rng, d):
    """Vote F5: every threshold tie on its own column (all outputs stay finite)."""
    n, k = fx["ncol"], fx["nlev"]
    clc_min = d["clc_min"]
    # cloud fraction threshold (strict >): at, one ulp above, overcast (clear cells are in every random column)
    fx["clc"][0, :] = clc_min
    fx["clc"][1, :] = np.nextafter(clc_min, 1.0)
    fx["clc"][2, :] = 1.0
    fx["q"][0:3, :, 0:2] = np.maximum(fx["q"][0:3, :, 0:2], 1e-6)   # water present on those columns
    # add_3D_diffuse_rad: pres / pres(nlev) > 0.75 (strict), column 4 has the exact tie at 75000 / 100000
    fx["pres"][4, -6:] = [60000.0, 70000.0, 75000.0, 80000.0, 90000.0, 100000.0]
    fx["pres"][4, :-6] = np.linspace(100.0, 50000.0, k - 6)
    fx["clc"][4, -6:] = [0.4, 0.3, 0.9, 0.2, 0.6, 0.5]
    # column 5: clc(jk) = 0 (MAX(epsi, .) floor) and clc(jk - 1) = 0 (alpha = 0) alternating in the low levels
    fx["pres"][5, -6:] = [70000.0, 80000.0, 85000.0, 90000.0, 95000.0, 100000.0]
    fx["pres"][5, :-6] = np.linspace(100.0, 60000.0, k - 6)
    fx["clc"][5, -6:] = [0.5, 0.0, 0.7, 0.0, 0.0, 0.3]
    # column 6: thin layers, clc(jk - 1) / clc(jk) below EXP(-dz / zdecorr)
    fx["pres"][6, -6:] = [80000.0, 85000.0, 90000.0, 94000.0, 97000.0, 100000.0]
    fx["pres"][6, :-6] = np.linspace(100.0, 70000.0, k - 6)
    fx["clc"][6, -6:] = [0.1, 0.2, 0.4, 0.8, 0.9, 0.95]
    fx["pres_ifc"][4:7] = ifc_from_full(fx["pres"][4:7])
    # cosmu0 > 0.05 (strict): column 3 (cosmu0 = 0.05) is a twin of column 4 (one ulp above) in everything
    # add_3D_diffuse_rad reads but cosmu0 and the incoming fractions, so both have the same non-zero correction
    for key in ("pres", "pres_ifc", "temp", "clc"):
        fx[key][3] = fx[key][4]
    fx["clc"][11, -4:] = [0.3, 0.5, 0.2, 0.6]                 # low cloud under an all-diffuse sky (see band below)
    # store_fluxes: surface band fluxes (nb, n, [total, direct])
    band = fx["band"]
    band[8:12, 7, :] = 0.0                                    # column 7: no VIS / PAR flux -> EPSILON floor, fraction 1
    band[:, 8, 1] = band[:, 8, 0]                             # column 8: all direct
    band[:, 9, 1] = 1.5 * band[:, 9, 0]                       # column 9: direct > total (MIN(1, .) saturates)
    band[:, 10, :] *= 1e-20                                   # column 10: total below EPSILON, direct = half of it
    band[:, 10, 1] = 0.5 * band[:, 10, 0]
    band[:, 11, 1] = 0.0                                      # column 11: all diffuse
    fx["flx"][11, :, 8] = 0.0                                 # ... and no direct beam at any level


def design_edge_acdnc(fx, rng, d):
    """Vote F4: droplet number 0 (source comment :503: the division is not checked)."""
    fx["clc"][:] = 0.5
    fx["q"][:, :, 0] = 1e-4
    fx["acdnc"][0, :] = 0.0                                   # lwc > 0: x / 0
    fx["acdnc"][1, :] = 0.0
    fx["q"][1, :, 0] = 0.0                                    # lwc = 0: 0 / 0
    fx["acdnc"][2, :] = 0.0
    fx["clc"][2, :] = 0.0                                     # clear sky: liwcfac = 0, 0 / 0
    fx["acdnc"][3, :] = 1e-310                                # acdnc * 1e-6 subnormal: the ratio overflows to +Inf


def design_edge_tegen(fx, rng, d):
    """Vote F4: zero optical depth (0 / 0 in ssa and g) and a band without scattering (ssa = 0, g = 0 / 0:
    the numerator of g carries the scattering factor too, so x / 0 with x != 0 cannot occur for inputs >= 0)."""
    fx["zaeq"][0] = 0.0                                       # no aerosol at all
    fx["zaeq"][1, :, :4] = 0.0                                # stratospheric background only
    fx["scal"] = fx["scal"].copy()
    fx["scal"][NLW + 2, :, 1] = 0.0                           # SW band 3 scatters nothing


DESIGNS = dict(reff_ties=design_reff_ties, thresholds=design_thresholds, edge_acdnc=design_edge_acdnc,
               edge_tegen=design_edge_tegen)

COSMU0_TIES = [-0.2, 0.0, 1e-12, 0.05, np.nextafter(0.05, 1.0), 0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 0.8]
_GAS = ("h2o", "co2", "ch4", "n2o", "o3", "o2", "cfc11", "cfc12")     # order of the irad vector


def irad(**kw):
    """Override dict for the irad_* switches, e.g. irad(o3=7)."""
    return {f"irad_{g}": v for g, v in kw.items()}


# name, kernels run, make() arguments, settings that differ from ICON's defaults
CASES = [
    ("default", KERNELS, dict(seed=1), dict(idate=(21, 12, 0))),
    ("reff_coupled", KERNELS[:6], dict(seed=2, design="reff_ties"),
     dict(icpl_reff=1, lcalculate_fsd=1, ecrad_check_input=1, l_3d_rad_fluxes=1, decorr_pole=416.0,
          decorr_equator=2899.0, idate=(1, 0, 0))),
    ("general_reff0", ("clouds",), dict(seed=3),
     dict(use_general_cloud_optics=1, hyd=(IQC, IQI, IQS))),
    ("general_reff2", ("clouds",), dict(seed=4, design="reff_ties"),
     dict(use_general_cloud_optics=1, icpl_reff=2, hyd=(IQC, IQI, IQS, IQR, IQG), iqg_present=1)),
    ("general_reff2_nograupel", ("clouds",), dict(seed=20, n=4),          # graupel pointers stay NULL (iqg = 0)
     dict(use_general_cloud_optics=1, icpl_reff=2, hyd=(IQC, IQI, IQS, IQR))),
    ("scm", ("single_level", "clouds"), dict(seed=5),
     dict(l_scm_mode=1, lon_scm=14.12, lat_scm=52.21, decorr_pole=416.0, decorr_equator=2899.0,
          idate=(31, 23, 59))),
    ("thresholds", ("thermodynamics", "clouds", "store_fluxes", "add_3d"),
     dict(seed=6, design="thresholds", cosmu0=COSMU0_TIES), dict()),
    ("tegen_synthetic", ("tegen",), dict(seed=7, n=4, synthetic_tables=True), dict()),
    ("gas_external", ("gas",), dict(seed=8, n=4), {f"irad_{g}": -1 for g in _GAS}),
    ("gas_zero", ("gas",), dict(seed=9, n=4), {f"irad_{g}": 0 for g in _GAS}),
    ("gas_file", ("gas",), dict(seed=10, n=4), irad(co2=4, ch4=4, n2o=4, o3=10, cfc11=4, cfc12=4)),
    ("gas_const", ("gas",), dict(seed=11, n=4), irad(ch4=2, n2o=2, o3=5)),
    ("gas_o3_7", ("gas",), dict(seed=12, n=4), irad(o3=7)),
    ("gas_o3_9", ("gas",), dict(seed=13, n=4), irad(o3=9)),
    ("gas_o3_79", ("gas",), dict(seed=14, n=4), irad(o3=79)),
    ("gas_o3_97", ("gas",), dict(seed=15, n=4), irad(o3=97)),
    ("gas_o3_scm", ("gas",), dict(seed=16, n=4), irad(o3=11)),
    ("gas_invalid", ("gas",), dict(seed=17, n=4), {f"irad_{g}": 99 for g in _GAS}),
    ("edge_acdnc_zero", ("clouds",), dict(seed=18, n=4, design="edge_acdnc"), dict()),
    ("edge_tegen_zero", ("tegen",), dict(seed=19, n=4, synthetic_tables=True, design="edge_tegen"), dict()),
]
