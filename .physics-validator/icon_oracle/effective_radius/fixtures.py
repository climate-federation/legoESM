"""Fixtures for the ICON effective-radius oracle (vote F6): synthetic columns that put
cells on both sides of every threshold of mo_reff_main (mass and radius clamps, snow
temperature and n0 clamps, Cooper / DeMott caps, mapping thresholds, combine_reff and
set_max_reff tests), exact ties on direct-input thresholds, every init_reff_calc call
of ICON's driver (mo_nwp_reff_interface, icalc_reff 1, 2, 3, 101) and one variant per
remaining option.  Arrays [ncol, nlev], level 0 = model top; ranges are ICON's 1-based
inclusive indices.  Deterministic (numpy default_rng(seed))."""
import numpy as np

from legoesm import constants

NCOL, NLEV = 32, 14
RD_ICON, G_ICON = 287.04, 9.80665


def F32(x):
    """ICON's unsuffixed single-precision literals, as the double they become (vote F1)."""
    return float(np.float32(x))


def _logu(rng, lo, hi, shape, frac):
    """10**U(lo, hi) on a fraction ``frac`` of cells, 0 elsewhere."""
    return np.where(rng.random(shape) < frac, 10.0 ** rng.uniform(lo, hi, shape), 0.0)


def base_arrays(seed=0):
    rng = np.random.default_rng(seed)
    n, L = NCOL, NLEV
    ps = rng.uniform(85000.0, 103000.0, n)
    eta = np.linspace(0.08, 1.0, L + 1)
    ph = ps[:, None] * eta[None, :]
    p = 0.5 * (ph[:, :-1] + ph[:, 1:])
    tsfc = rng.uniform(255.0, 305.0, n)
    t = tsfc[:, None] * (p / ps[:, None]) ** 0.19 + rng.normal(0.0, 1.5, (n, L))
    t = np.maximum(t, 195.0)
    rho = p / (RD_ICON * t)
    dz = (ph[:, 1:] - ph[:, :-1]) / (rho * G_ICON)
    zsfc = rng.uniform(0.0, 2500.0, n)
    z_ifc = zsfc[:, None] + np.concatenate([np.cumsum(dz[:, ::-1], axis=1)[:, ::-1],
                                            np.zeros((n, 1))], axis=1)
    a = dict(rho=rho, t=t, z_ifc=z_ifc)
    a["qc"] = _logu(rng, -7.5, -3.3, (n, L), 0.6)
    a["qc_tot"] = a["qc"] + _logu(rng, -7.5, -4.0, (n, L), 0.5)
    a["qi"] = _logu(rng, -9.0, -3.3, (n, L), 0.6)
    a["qi_tot"] = a["qi"] + _logu(rng, -9.0, -4.0, (n, L), 0.5)
    a["qr"] = _logu(rng, -8.0, -3.0, (n, L), 0.6)
    a["qs"] = _logu(rng, -8.0, -3.0, (n, L), 0.6)
    a["qg"] = _logu(rng, -8.0, -3.0, (n, L), 0.6)
    a["acdnc"] = 10.0 ** rng.uniform(6.5, 9.0, (n, L))
    a["qni"] = _logu(rng, 1.0, 7.0, (n, L), 0.8)
    a["cloud_num2d"] = 10.0 ** rng.uniform(7.5, 9.0, n)
    a["cams5"] = 10.0 ** rng.uniform(-11.0, -7.0, (n, L))
    a["cams6"] = 10.0 ** rng.uniform(-11.0, -7.0, (n, L))
    a["aer_dust"] = 10.0 ** rng.uniform(-3.0, 0.0, n)
    a["clc"] = np.where(rng.random((n, L)) < 0.8, rng.uniform(0.0, 1.0, (n, L)), 0.0)
    a["clc"][:, 0] = 1.0
    a["fr_land"] = rng.uniform(0.0, 1.0, n)
    a["fr_gl"] = a["fr_land"] * rng.uniform(0.0, 0.5, n)
    # exact ties on direct thresholds (mapping_indices qmin = qsub = 1e-6; gscp3 qmin =
    # zcldlim = 1e-8; gscp3 grid / sub-grid split q = 0.5 qtot)
    for k in ("qc", "qi", "qr", "qs", "qg"):
        a[k][3, 4] = 1.0e-6
    a["qc_tot"][3, 4] = 1.0e-6
    a["qi_tot"][3, 4] = 1.0e-6
    a["qi_tot"][4, 5], a["qi"][4, 5] = 1.0e-8, 1.0e-9
    a["qi_tot"][4, 6] = 4.0e-6
    a["qi"][4, 6] = 0.5 * a["qi_tot"][4, 6]
    a["qc_tot"][5, 7], a["qc"][5, 7] = 3.0e-6, 1.0e-6
    # snow temperature clamp: a cell exactly at t0 (the profile reaches both clamp ends)
    a["t"][6, 9] = constants.T_freeze
    return a


def combine_arrays(seed=1):
    rng = np.random.default_rng(seed)
    n, L = NCOL, NLEV
    q1 = _logu(rng, -8.0, -3.5, (n, L), 0.7)
    reff1 = np.where(rng.random((n, L)) < 0.8, 10.0 ** rng.uniform(-6.5, -4.0, (n, L)), 0.0)
    q2 = _logu(rng, -6.0, -3.0, (n, L), 0.7)
    reff2 = np.where(rng.random((n, L)) < 0.8, 10.0 ** rng.uniform(-6.0, -3.0, (n, L)), 0.0)
    clc = rng.uniform(0.0, 1.0, (n, L))
    reff2[0, 1], q2[0, 1] = 1.0e-5, 1.0e-3          # reff_2 > 1e-5 tie
    reff2[0, 2], q2[0, 2] = 1.0e-4, F32(5e-5)       # q2 > qcrit_reff tie (single-precision literal)
    reff1[0, 3], q1[0, 3], reff2[0, 3], q2[0, 3] = 1.0e-6, 1e-5, 1e-4, 1e-3  # reff_1 > 1e-6 tie
    q1[0, 4], reff1[0, 4], q2[0, 4], reff2[0, 4] = 0.0, 2e-6, 1e-4, 1e3     # q/reff = 1e-7, below the 1E-6 test
    reff2[0, 5], q2[0, 5] = 1.0e-4, 5e-5            # double 5e-5 > ICON's single-precision qcrit_reff
    # cells inside the RULE 5 bands of the smooth form (gap and gradient tests), both ranges
    for i, k in ((1, 3), (5, 6)):
        reff2[i, k], q2[i, k], reff1[i, k], q1[i, k] = 1.004e-5, 1e-3, 1e-5, 1e-4      # reff_2 > 1e-5
        reff2[i, k + 1], q2[i, k + 1] = 1e-4, F32(5e-5) + 4e-10                       # q2 > qcrit_reff
        reff1[i, k + 2], q1[i, k + 2], reff2[i, k + 2], q2[i, k + 2] = 1.004e-6, 1e-5, 1e-4, 1e-3  # reff_1 > 1e-6
    return dict(q1=q1, reff1=reff1, q2=q2, reff2=reff2, clc=clc)


def setmax_arrays(seed=2):
    rng = np.random.default_rng(seed)
    n, L = NCOL, NLEV
    q = _logu(rng, -8.0, -3.0, (n, L), 0.8)
    reff = np.where(rng.random((n, L)) < 0.85, 10.0 ** rng.uniform(-6.0, -3.5, (n, L)), 0.0)
    reff[1, 1], reff[1, 2] = 30.0e-6, 99.0e-6        # ties at both driver maxima
    reff[1, 3], reff[5, 4] = 30.1e-6, 99.4e-6        # inside the RULE 5 comparison band
    reff[5, 5], reff[6, 6] = 30.1e-6, 99.4e-6
    return dict(q=q, reff=reff)


FULL = dict(is_=1, ie=NCOL, k_start=1)
PART = dict(is_=3, ie=NCOL - 2, k_start=2)

# (name, igscp for microphysics_1mom_init, q key, qtot key or None, ncn3d key or None,
#  has ncn2d, init options, range)
_D = []


def _v(name, igscp, q, qtot, n3, n2, rng=FULL, **opt):
    _D.append((name, igscp, q, qtot, n3, n2, opt, rng))


# ICON driver, icalc_reff 1 and 2 (mo_nwp_reff_interface.f90 init_reff)
for ic in (1, 2):
    _v(f"d{ic}_qc_acdnc", ic, "qc", "qc_tot", "acdnc", False, hydrometeor=0, grid_scope=0,
       microph_param=100, dsd_type=2, nu=5.0, mu=3.0, reff_param=0, ncn_param=101)
    _v(f"d{ic}_qc_const", ic, "qc", "qc_tot", None, False, hydrometeor=0, grid_scope=0,
       microph_param=100, dsd_type=2, nu=5.0, mu=3.0, reff_param=0, ncn_param=0)
    _v(f"d{ic}_qi", ic, "qi", "qi_tot", None, False, hydrometeor=1, grid_scope=0,
       microph_param=ic, reff_param=1, ncn_param=1)
    _v(f"d{ic}_qr", ic, "qr", None, None, False, hydrometeor=2, grid_scope=0,
       microph_param=ic, reff_param=0, ncn_param=1)
    _v(f"d{ic}_qs", ic, "qs", None, None, False, hydrometeor=3, grid_scope=0,
       microph_param=ic, reff_param=1, ncn_param=1)
_v("d2_qg", 2, "qg", None, None, False, hydrometeor=4, grid_scope=0, microph_param=2,
   reff_param=1, ncn_param=1)
# icalc_reff 101
_v("d101_qc", 2, "qc", "qc_tot", "acdnc", False, hydrometeor=0, grid_scope=0,
   microph_param=101, reff_param=0, ncn_param=101)
_v("d101_qi", 2, "qi", "qi_tot", None, False, hydrometeor=1, grid_scope=0, microph_param=101)
# icalc_reff 3 (gscp3 mapping)
_v("d3_qc", 3, "qc", "qc_tot", "acdnc", False, hydrometeor=0, grid_scope=0,
   microph_param=101, reff_param=0, ncn_param=101, gscp3=True)
_v("d3_qi_grid", 3, "qi", "qi_tot", "qni", False, hydrometeor=1, grid_scope=1,
   microph_param=3, reff_param=11, reff_fac=1.0, ncn_param=4, dsd_type=1, gscp3=True)
_v("d3_qi_sub", 3, "qi", "qi_tot", None, False, hydrometeor=1, grid_scope=2,
   microph_param=3, reff_param=1, reff_fac=1.0, ncn_param=1, gscp3=True)
_v("d3_qr", 3, "qr", None, None, False, hydrometeor=2, grid_scope=0, microph_param=1,
   reff_param=0, ncn_param=1, gscp3=True)
_v("d3_qs", 3, "qs", None, None, False, hydrometeor=3, grid_scope=0, microph_param=1,
   reff_param=1, ncn_param=1, gscp3=True)
# one variant per remaining option
_v("x_qi_spheroid", 2, "qi", "qi_tot", None, False, hydrometeor=1, grid_scope=0,
   microph_param=2, reff_param=0, ncn_param=1)
_v("x_qr_fu", 2, "qr", None, None, False, hydrometeor=2, grid_scope=0, microph_param=2,
   reff_param=1, ncn_param=1)
_v("x_qs_spheroid", 2, "qs", None, None, False, hydrometeor=3, grid_scope=0,
   microph_param=2, reff_param=0, ncn_param=1)
_v("x_qg_spheroid", 2, "qg", None, None, False, hydrometeor=4, grid_scope=0,
   microph_param=2, reff_param=0, ncn_param=1)
_v("x_qr_dsd1", 2, "qr", None, None, False, hydrometeor=2, grid_scope=0, microph_param=2,
   reff_param=0, ncn_param=1, dsd_type=1)
_v("x_qr_dsd2", 2, "qr", None, None, False, hydrometeor=2, grid_scope=0, microph_param=2,
   reff_param=0, ncn_param=1, dsd_type=2, mu=2.0, nu=1.0)
_v("x_qi_dsd2_fu", 2, "qi", "qi_tot", None, False, hydrometeor=1, grid_scope=0,
   microph_param=2, reff_param=1, ncn_param=1, dsd_type=2, mu=1.0, nu=2.0)
_v("x_qc_1mom", 2, "qc", "qc_tot", None, False, hydrometeor=0, grid_scope=0,
   microph_param=2, reff_param=0, ncn_param=1)
_v("x_qc_1mom_ncn2d", 2, "qc", "qc_tot", None, True, hydrometeor=0, grid_scope=0,
   microph_param=2, reff_param=0, ncn_param=1)
_v("x_qc_ncn102", 2, "qc", "qc_tot", None, True, hydrometeor=0, grid_scope=0,
   microph_param=100, ncn_param=102)
_v("x_qc_100_mono", 2, "qc", "qc_tot", None, False, hydrometeor=0, grid_scope=0,
   microph_param=100, ncn_param=0)
_v("x_qc_gs1", 2, "qc", "qc_tot", "acdnc", False, hydrometeor=0, grid_scope=1,
   microph_param=100, dsd_type=2, nu=5.0, mu=3.0, ncn_param=101)
_v("x_qc_gs2", 2, "qc", "qc_tot", "acdnc", False, hydrometeor=0, grid_scope=2,
   microph_param=100, dsd_type=2, nu=5.0, mu=3.0, ncn_param=101)
_v("x_qc_gs1_noqtot", 2, "qc", None, "acdnc", False, hydrometeor=0, grid_scope=1,
   microph_param=100, ncn_param=101)
_v("x_gscp3_gs0_noqtot", 3, "qi", None, "qni", False, hydrometeor=1, grid_scope=0,
   microph_param=3, reff_param=11, ncn_param=4, dsd_type=1, gscp3=True)
_v("x_gscp3_gs0_qtot", 3, "qi", "qi_tot", "qni", False, hydrometeor=1, grid_scope=0,
   microph_param=3, reff_param=11, ncn_param=4, dsd_type=1, gscp3=True)
_v("x_gscp3_spheroid_poly", 3, "qi", "qi_tot", "qni", False, hydrometeor=1, grid_scope=1,
   microph_param=3, reff_param=0, ncn_param=4, dsd_type=2, mu=4.0, nu=1.0, gscp3=True)
_v("x_gscp3_fu_poly", 3, "qi", "qi_tot", "qni", False, hydrometeor=1, grid_scope=1,
   microph_param=3, reff_param=1, ncn_param=4, gscp3=True)
_v("x_gscp3_fac", 3, "qi", "qi_tot", "qni", False, hydrometeor=1, grid_scope=1,
   microph_param=3, reff_param=11, reff_fac=0.8, ncn_param=4, dsd_type=1, gscp3=True)
_v("x_qi_demott_cams", 2, "qi", "qi_tot", None, False, hydrometeor=1, grid_scope=0,
   microph_param=2, reff_param=1, ncn_param=1, icpl_aero_ice=1, irad_aero=7)
_v("x_qi_demott_tegen", 2, "qi", "qi_tot", None, False, hydrometeor=1, grid_scope=0,
   microph_param=2, reff_param=1, ncn_param=1, icpl_aero_ice=1, irad_aero=6)
_v("x_qc_overrides", 2, "qc", "qc_tot", "acdnc", False, hydrometeor=0, grid_scope=0,
   microph_param=100, ncn_param=101, x_min=1.0e-13, x_max=2.0e-11)
_v("x_qc_101_rlimits", 2, "qc", "qc_tot", "acdnc", False, hydrometeor=0, grid_scope=0,
   microph_param=101, reff_param=0, ncn_param=101, r_min=4.0e-6, r_max=12.0e-6)
_v("x_qi_101_rlimits", 2, "qi", "qi_tot", None, False, hydrometeor=1, grid_scope=0,
   microph_param=101, r_min=10.0e-6, r_max=60.0e-6)
_v("x_range_qi", 2, "qi", "qi_tot", None, False, rng=PART, hydrometeor=1, grid_scope=0,
   microph_param=2, reff_param=1, ncn_param=1)
_v("x_range_gscp3", 3, "qi", "qi_tot", "qni", False, rng=PART, hydrometeor=1, grid_scope=1,
   microph_param=3, reff_param=11, ncn_param=4, dsd_type=1, gscp3=True)
# ICON's return_fct = .FALSE. paths (the port raises ValueError; vote E6)
_v("e_ncn4_no3d", 2, "qc", "qc_tot", None, False, hydrometeor=0, grid_scope=0,
   microph_param=100, ncn_param=4)
_v("e_ncn1_rain_100", 2, "qr", None, None, False, hydrometeor=2, grid_scope=0,
   microph_param=100, ncn_param=1)
_v("e_dsd2_nomu", 2, "qr", None, None, False, hydrometeor=2, grid_scope=0, microph_param=2,
   ncn_param=1, dsd_type=2, nu=1.0)
_v("e_gs2_noqtot", 2, "qc", None, "acdnc", False, hydrometeor=0, grid_scope=2,
   microph_param=100, ncn_param=101)
_v("e_101_rain", 2, "qr", None, None, False, hydrometeor=2, grid_scope=0, microph_param=101)
_v("e_ncn101_no3d", 2, "qc", "qc_tot", None, False, hydrometeor=0, grid_scope=0,
   microph_param=100, ncn_param=101)
_v("e_ncn102_no2d", 2, "qc", "qc_tot", None, False, hydrometeor=0, grid_scope=0,
   microph_param=100, ncn_param=102)

REFF_VARIANTS = _D
REFF_INIT_SENTINEL = 0.0   # reff before the call: ICON's driver zeroes it ("Clean values"); unmapped cells stay

COMBINE_VARIANTS = [("c_full", dict(k_start=1, k_end=NLEV, is_=1, ie=NCOL)),
                    ("c_part", dict(k_start=2, k_end=NLEV, is_=3, ie=NCOL - 2))]
SETMAX_VARIANTS = [("m_qc", 30.0e-6, dict(k_start=1, k_end=NLEV, is_=1, ie=NCOL)),
                   ("m_qi", 99.0e-6, dict(k_start=2, k_end=NLEV, is_=3, ie=NCOL - 2))]


def reff_inputs(a, q, qtot, n3, n2):
    """The oracle_reff arrays of one variant (unused optional fields filled finite)."""
    n, L = a["rho"].shape
    return dict(q=a[q], qtot=a[qtot] if qtot else np.full((n, L), -9.0),
                ncn3d=a[n3] if n3 else np.full((n, L), -9.0),
                ncn2d=a["cloud_num2d"] if n2 else np.full(n, -9.0), rho=a["rho"], t=a["t"],
                z_ifc=a["z_ifc"], cams5=a["cams5"], cams6=a["cams6"], aer_dust=a["aer_dust"],
                clc=a["clc"], fr_gl=a["fr_gl"], fr_land=a["fr_land"],
                mask=np.full((n, L), -1.0), ncn=np.full((n, L), -5.0),
                reff=np.full((n, L), REFF_INIT_SENTINEL))
