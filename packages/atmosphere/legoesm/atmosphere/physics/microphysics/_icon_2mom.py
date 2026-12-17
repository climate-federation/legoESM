"""ICON two-moment (Seifert-Beheng) microphysics -- stage 1: the warm chain.

Port of ICON release-2026.10 ``mo_2mom_mcrph_driver.f90::two_moment_mcrph`` as the NWP
``inwp_gscp = 4`` call runs it (``mo_nwp_gscp_interface.f90:568``: ``l_cv = .TRUE.``,
``ithermo_water = 0``, no prognostic CCN / IN / liquid-on-ice, no TKE), with the
default configuration ``cfg_2mom_default`` (``i2mom_solver = 1`` semi-implicit
sedimentation with per-level microphysics; ``cloud_type = 2673``: Segal-Khain CCN
activation ``ccn_activation_sk_4d`` with ``ccn_type = 7``, SB2001 warm rain).

STAGE 1 SCOPE (votes V4/V5 in ``.physics-validator/icon_oracle/sb2m/port/RULES.md``):
everything the default configuration executes on WARM (T > tmelt at every level),
ICE-FREE columns -- the ``iicephase = 1`` ice block is a no-op there (oracle control:
``iicephase = 1`` vs ``0`` bitwise on the fixtures).  :func:`icon_2mom_warm` refuses
any other column (``equinox.error_if``).  The ice / snow / graupel / hail processes and
the wiring into ``seifert_beheng.py`` wait on a user decision: ICON's state carries
hail (q_h, N_h), graupel number and activated-IN number (``ninact``), which the repo's
``HydrometeorState`` does not.

Units are ICON-native (vote V8): specific contents [kg/kg] and specific numbers [1/kg]
in and out, densities inside (``prepare_twomoment`` / ``post_twomoment``).  Arrays are
``(ncol, nlev)`` with level 0 at the TOP (ICON order); ``hhl`` and ``w`` are on half
levels ``(ncol, nlev + 1)``.

Hard form (stage 1): matches the compiled ICON bitwise in x64 under the oracle recipe
(glibc ``exp`` / ``log`` / ``pow`` / ``tanh`` hooks, XLA ISA capped at SSE4_2, algsimp off;
``port/RULES.md``).  The RULE 5 smoothing of the traced-state switches is the next stage;
until then the contract says ``differentiable: False``.

References: Seifert & Beheng (2001, Atmos. Res.; 2006, Meteorol. Atmos. Phys.);
Seifert (2008, J. Atmos. Sci.); Segal & Khain (2006, JGR).
"""

from __future__ import annotations

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
import legoesm.atmosphere.physics.microphysics._icon_2mom_tables as _t2  # sibling S2 tables

__physics_contract__ = {
    "summary": (
        "ICON 2-moment Seifert-Beheng microphysics, stage 1 warm chain (NWP inwp_gscp=4 "
        "default config on warm ice-free columns): Segal-Khain CCN activation, default "
        "numbers, SB2001 autoconversion/accretion/rain self-collection+breakup, Seifert "
        "(2008) rain evaporation, size limits, semi-implicit rain sedimentation with "
        "per-level microphysics, latent heating at constant volume."
    ),
    "inputs": {
        "tk": "K", "qv": "kg/kg", "qc": "kg/kg", "qnc": "1/kg", "qr": "kg/kg",
        "qnr": "1/kg", "ninact": "1/kg", "rho": "kg/m^3", "pres": "Pa", "dz": "m",
        "hhl": "m", "w": "m/s", "dt": "s",
    },
    "outputs": {
        "tk": "K", "qv": "kg/kg", "qc": "kg/kg", "qnc": "1/kg", "qr": "kg/kg",
        "qnr": "1/kg", "ninact": "1/kg", "prec_r": "kg/m^2/s", "rain_flux_now": "kg/m^2/s",
    },
    "sign_convention": (
        "level 0 = model top, z up; prec_r >= 0 is the rain mass flux out of the lowest "
        "level. dT = -L_s/c_vd dq_v + (L_v - L_s)/c_vd dq_liq (ICON lconstant_lh, l_cv). "
        "Column water sum(rho dz (q_v + q_c + q_r)), taken after the entry clip of negative q_r "
        "(which, as in ICON, adds water), changes by -0.5 dt (rain_flux_now + prec_r)."
    ),
    "conserves": ["moisture"],
    "differentiable": False,
    "reference": "ICON release-2026.10 mo_2mom_mcrph_*.f90 (Seifert & Beheng 2006)",
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_icon_2mom.py -- warm columns against the "
        "compiled ICON oracle (banked fixtures), bitwise in x64."
    ),
}


def _f32(x: float) -> float:
    """A Fortran default-REAL literal as an ICON build (no -fdefault-real-8) stores it."""
    return float(np.float32(x))


# --- ICON constants (mo_granules_phys.f90 / mo_physical_constants.f90 / iconmath).
# rv, cpd, tmelt are identical to legoesm.constants; rd, alv, als differ. ---
_ICON_PI = 3.14159265358979323846264338327950288
_ICON_RD = 287.04
_ICON_CPD = constants.c_pd
_ICON_ALV = 2.5008e6
_ICON_ALS = 2.8345e6
_ICON_CON_M = 1.50e-5             # nu_l, kinematic viscosity of air
_ICON_CON0_H = 2.40e-2            # K_t, heat conductivity of air
_ICON_RHOH2O = 1000.0
_ICON_C1ES, _ICON_C3LES, _ICON_C4LES = 610.78, 17.269, 35.86
_RV = constants.R_v
_TMELT = constants.T_freeze
_ICON_RCVD = 1.0 / (_ICON_CPD - _ICON_RD)

# --- particle types (mo_2mom_mcrph_main.f90: cloud_nue1mue1, rainSBB; default-REAL
# literals rounded to float32 as an ICON build stores them, rule R-LIT) ---
_CLOUD = dict(nu=_f32(1.0), mu=_f32(1.0), x_max=2.60e-10, x_min=4.20e-15, a_geo=1.24e-1,
              b_geo=_f32(0.333333))
_RAIN = dict(nu=_f32(1.0), mu=_f32(0.333333), x_max=6.50e-5, x_min=2.60e-10, a_geo=1.24e-1,
             b_geo=_f32(0.333333), a_ven=_f32(0.78), b_ven=_f32(0.308), vsedi_min=_f32(0.1))
_RAIN_ALFA, _RAIN_BETA, _RAIN_GAMA = _f32(9.292), _f32(9.623), 6.222e2   # rainSBBcoeffs
_RAIN_GFAK = 1.0                  # mu_Dm_rain_typ = 1
_N_SC, _N_F = 0.710, 0.333        # mo_2mom_mcrph_setup.f90:58-59
_KC_AUTOCON = 9.44e9              # setup_cloud_autoconversion_sb (Long kernel)

# --- process PARAMETERs (mo_2mom_mcrph_processes.f90) ---
_Q_CRIT = 1.0e-9
_AU_K1, _AU_K2, _AU_EPS, _AU_TAU_MAX = 6.00e2, 0.68, 1.00e-25, 0.9      # autoconversionSB
_AC_KR, _AC_K1 = 5.78, 5.00e-4                                         # accretionSB
_SC_DBR, _SC_KRR, _SC_KBR, _SC_DMIN, _SC_BRMAX = 1.10e-3, 4.33, 1.00e3, 0.30e-3, 1.05
_EV_DBR = 1.1e-3                                          # rain_evaporation
_EV_DV_A, _EV_DV_B = 8.7602e-5, 1.81                      # diffusivity(T, p)
_EV_GFAK = (0.1357940435e1, 0.3033273220e0, -0.1299313363e-1, 0.4002257774e-3,
            0.4856703981e-5)                              # Chebyshev Gamma(mu+5/2)/Gamma(mu+2)
_EV_MUE6 = (4.0e3, 6.0, 1.0e3, 30.0, 0.2)                 # Eq. (20)/(23) of Seifert (2008)
_DEFN_EPS, _SET_QNC_DMEAN, _SET_QNR_N0, _SET_QNR_MIN = 1e-3, 10e-6, 8000.0e3, 1e-20
_NC_HARD_MAX = 5000e6                                     # clouds_twomoment size limit
# Segal & Khain activation (set_ccn_cloud_type ccn_type 7; cfg ccn_wcb_min)
_CCN = dict(ncn0=250.0e6, lsigs=0.4, r2=0.03, etas=0.8, wcb_min=0.1, z0=4000.0, z1e=2000.0)
_NUC_EPS = 1e-20
# --- driver PARAMETERs (mo_2mom_mcrph_driver.f90 / mo_2mom_prepare.f90) ---
_RHO0, _RHO_VEL, _RHO_VEL_C, _RHO_MIN = 1.225, 0.4, 0.2, 1e-6
_PREP_Q_ZERO = _f32(1.0e-12)     # prepare_twomoment: default-REAL literal 1.0e-12
_POST_QC_ZERO = 1.0e-12          # driver: 1.0e-12_wp
_TAU_INACT = 600.0

# --- stage S3 (ice processes): ICON constants (mo_granules_phys / mo_physical_constants) ---
_ICON_GRAV = 9.80665              # mo_granules_phys grav (legoesm.constants.g differs)
_ICON_AVO, _ICON_AK = 6.02214179e23, 1.3806504e-23        # Avogadro, Boltzmann
_ICON_RHOICE, _ICON_DV0 = 916.7, 2.22e-5
_ICON_ALF = _ICON_ALS - _ICON_ALV                         # PARAMETER alf = als - alv
_ICON_C3IES, _ICON_C4IES = 21.875, 7.66                   # init_satpres_coeffs(1)
_E_3 = 6.10780000e2                                       # processes e_3
# --- mo_2mom_mcrph_processes.f90 PARAMETERs / module variables read by S3 ---
_T_NUC, _T_NUC_MIN = 268.15, 180.0                        # T_nuc; Phillips lower bound
_NI_HET_MAX, _NI_HOM_MAX = 100.0e3, 5000.0e3              # REAL(wp) module variables
_NA_DUST, _NA_SOOT, _NA_ORGA = 160.e4, 30.e6, 0.e0        # set on every call for nuc_typ 6
_PH_TTMAX, _PH_SSMAX, _PH_TTSTEP, _PH_SSSTEP = 30, 60, 2, 1
_PH_T0, _PH_SS100 = _t2._f32("274."), _t2._f32("100.")   # default-REAL literals (S1)
_PH_IMM_COL = 99                                          # afrac_*(tt, 99): water saturation
# KHL06 homogeneous nucleation (ice_nucleation_homhet PARAMETERs)
_KHL_R0, _KHL_ALPHA_D, _KHL_MW, _KHL_MA = 0.25e-6, 0.5, 18.01528e-3, 28.96e-3
_KHL_MA_W = _KHL_MW / _ICON_AVO                           # ma_w = M_w / N_avo
_KHL_SVOL = _KHL_MA_W / _ICON_RHOICE                      # svol = ma_w / rho_ice
_KHL_VTH_NUM = 8.0 * _ICON_AK                             # 8.0_wp*k_b, leading constant subtree of vth (S20)
_KHL_SCR_A, _KHL_SCR_B = _t2._f32("2.349"), 1.0 / 259.00  # scr = 2.349 - T*(1/259)
_KHL_T_HOM = 235.0
_KHL_CTAU = (0.004, 2.0, 304.4)                           # ctau = T(0.004 T - 2) + 304.4
_KHL_KAPPA_9 = 9.0
# cloud_freeze (Jeffrey and Austin 1997 / Cotton and Field 2001)
_FRZ_TC_HOM, _FRZ_TC_INST = -30.0, -50.0
_FRZ_POLY = (-243.4, 14.75, 0.307, 0.00287, 0.0000102)
_FRZ_JFAC = 1.0e6 / _ICON_RHOH2O                          # 1.0e6_wp/rho_w (folded)
# melting / evaporation
_MELT_FH_SNOW = _t2._f32("1.05")                          # snow_melting: default-REAL 1.05
_MELT_FH_GH = 1.05                                        # graupel/hail: 1.05_wp
_MELT_SNOW_INST = 10.0
_DEP_EPS, _DEP_N_FAC = 1.0e-20, 0.5                       # vapor_dep_relaxation
_ICE_SPECIES = ("ice", "snow", "graupel", "hail")
_PHILLIPS_DUST, _PHILLIPS_SOOT, _PHILLIPS_ORGA = (_t2.PHILLIPS[f"afrac_{a}"]
                                                  for a in ("dust", "soot", "orga"))  # REAL(sp)

# get_otab ltable(r2, lsigs, ncn = 2..9, wcb = 2..5) [1e6 m^-3], source order:
# for r2 in 1..3, for wcb in 2..5, for lsigs in 1..5: 8 values (ncn = 50e6 .. 6400e6).
_SK_OTAB = (
    42.2, 70.2, 112.2, 173.1, 263.7, 397.5, 397.5, 397.5,
    35.5, 60.1, 100.0, 163.9, 264.5, 418.4, 418.4, 418.4,
    32.6, 56.3, 96.7, 163.9, 272.0, 438.5, 438.5, 438.5,
    30.9, 54.4, 94.6, 162.4, 271.9, 433.5, 433.5, 433.5,
    29.4, 51.9, 89.9, 150.6, 236.5, 364.4, 364.4, 364.4,
    45.3, 91.5, 158.7, 264.4, 423.1, 672.5, 397.5, 397.5,
    38.5, 77.1, 133.0, 224.9, 376.5, 615.7, 418.4, 418.4,
    35.0, 70.0, 122.5, 212.0, 362.1, 605.3, 438.5, 438.5,
    32.4, 65.8, 116.4, 204.0, 350.6, 584.4, 433.5, 433.5,
    31.2, 62.3, 110.1, 191.3, 320.6, 501.3, 364.4, 364.4,
    50.3, 100.5, 201.1, 373.1, 664.7, 1132.8, 1876.8, 2973.7,
    44.1, 88.1, 176.2, 314.0, 546.9, 941.4, 1579.2, 2542.2,
    39.7, 79.5, 158.9, 283.4, 498.9, 865.9, 1462.6, 2355.8,
    37.0, 74.0, 148.0, 264.6, 468.3, 813.3, 1371.3, 2137.2,
    34.7, 69.4, 138.8, 246.9, 432.9, 737.8, 1176.7, 1733.0,
    51.5, 103.1, 206.1, 412.2, 788.1, 1453.1, 2585.1, 4382.5,
    46.6, 93.2, 186.3, 372.6, 657.2, 1202.8, 2098.0, 3556.9,
    70.0, 70.0, 168.8, 337.6, 606.7, 1078.5, 1889.0, 3206.9,
    42.2, 84.4, 166.4, 312.7, 562.2, 1000.3, 1741.1, 2910.1,
    36.5, 72.9, 145.8, 291.6, 521.0, 961.1, 1551.1, 2444.6,
    50.0, 95.8, 176.2, 321.6, 562.3, 835.5, 835.5, 835.5,
    44.7, 81.4, 144.5, 251.5, 422.7, 677.8, 677.8, 677.8,
    40.2, 72.8, 129.3, 225.9, 379.9, 606.5, 606.5, 606.5,
    37.2, 67.1, 119.5, 206.7, 340.5, 549.4, 549.4, 549.4,
    33.6, 59.0, 99.4, 150.3, 251.8, 466.0, 466.0, 466.0,
    50.7, 101.4, 197.6, 357.2, 686.6, 1186.4, 1892.2, 1892.2,
    46.6, 93.3, 172.2, 312.1, 550.7, 931.6, 1476.6, 1476.6,
    42.2, 84.4, 154.0, 276.3, 485.6, 811.2, 1271.7, 1271.7,
    39.0, 77.9, 141.2, 251.8, 436.7, 708.7, 1117.7, 1117.7,
    35.0, 70.1, 123.9, 210.2, 329.9, 511.9, 933.4, 933.4,
    51.5, 103.0, 205.9, 406.3, 796.4, 1524.0, 2781.4, 4609.3,
    49.6, 99.1, 198.2, 375.5, 698.3, 1264.1, 2202.8, 3503.6,
    45.8, 91.6, 183.2, 339.5, 618.9, 1105.2, 1881.8, 2930.9,
    42.3, 84.7, 169.3, 310.3, 559.5, 981.7, 1611.6, 2455.6,
    38.2, 76.4, 152.8, 237.3, 473.3, 773.1, 1167.9, 1935.0,
    51.9, 103.8, 207.6, 415.1, 819.6, 1616.4, 3148.2, 5787.9,
    50.7, 101.5, 203.0, 405.9, 777.0, 1463.8, 2682.6, 4683.0,
    47.4, 94.9, 189.7, 379.4, 708.7, 1301.3, 2334.3, 3951.8,
    44.0, 88.1, 176.2, 352.3, 647.8, 1173.0, 2049.7, 3315.6,
    39.7, 79.4, 158.8, 317.6, 569.5, 988.5, 1615.6, 2430.3,
    50.6, 100.3, 196.5, 374.7, 677.3, 1138.9, 1138.9, 1138.9,
    48.4, 91.9, 170.6, 306.9, 529.2, 862.4, 862.4, 862.4,
    44.4, 82.5, 150.3, 266.4, 448.0, 740.7, 740.7, 740.7,
    40.9, 75.0, 134.7, 231.9, 382.1, 657.6, 657.6, 657.6,
    34.7, 59.3, 93.5, 156.8, 301.9, 603.8, 603.8, 603.8,
    50.9, 101.7, 201.8, 398.8, 773.7, 1420.8, 2411.8, 2411.8,
    49.4, 98.9, 189.7, 356.2, 649.5, 1117.9, 1805.2, 1805.2,
    45.6, 91.8, 171.5, 314.9, 559.0, 932.8, 1501.6, 1501.6,
    42.4, 84.7, 155.8, 280.5, 481.9, 779.0, 1321.9, 1321.9,
    36.1, 72.1, 124.4, 198.4, 319.1, 603.8, 1207.6, 1207.6,
    51.4, 102.8, 205.7, 406.9, 807.6, 1597.5, 3072.2, 5393.9,
    50.8, 101.8, 203.6, 396.0, 760.4, 1422.1, 2517.4, 4062.8,
    48.2, 96.4, 193.8, 367.3, 684.0, 1238.3, 2087.3, 3287.1,
    45.2, 90.4, 180.8, 335.7, 611.2, 1066.3, 1713.4, 2780.3,   # satcurve-ok: Segal-Khain table entry
    38.9, 77.8, 155.5, 273.7, 455.2, 702.2, 1230.7, 2453.7,
    53.1, 106.2, 212.3, 414.6, 818.3, 1622.2, 3216.8, 6243.9,
    51.6, 103.2, 206.3, 412.5, 805.3, 1557.4, 2940.4, 5210.1,
    49.6, 99.2, 198.4, 396.7, 755.5, 1414.5, 2565.3, 4288.1,
    46.5, 93.0, 186.0, 371.9, 692.9, 1262.0, 2188.3, 3461.2,
    39.9, 79.9, 159.7, 319.4, 561.7, 953.9, 1493.9, 2464.7,
)
_SK_OX = ((0.02, 0.03, 0.04), (0.1, 0.2, 0.3, 0.4, 0.5),
          (0.0, 50.e6, 100.e6, 200.e6, 400.e6, 800.e6, 1600.e6, 3200.e6, 6400.e6),
          (0.0, 0.5, 1.0, 2.5, 5.0))
_SK_N = (3, 5, 129, 11)          # equidistant table size (ccn_activation_sk_4d)


def _segal_khain_table():
    """``get_otab`` + ``equi_table`` (mo_2mom_mcrph_util.f90:1531-1834), host-side float64
    in Fortran operation order.  Returns (ltable (3,5,129,11), (x1..x4), (odx1..odx4))."""
    ox = [np.array(g) for g in _SK_OX]
    ot = np.zeros((3, 5, 9, 5))
    # source order (r2, wcb, lsigs, ncn) -> (r2, lsigs, ncn, wcb)
    # source literals are ``42.2e6_wp`` -- parse "42.2e6", not 42.2 * 1e6 (not exact)
    vals = np.array([float(f"{v!r}e6") for v in _SK_OTAB])
    ot[:, :, 1:, 1:] = vals.reshape(3, 4, 5, 8).transpose(0, 2, 3, 1)
    grids, odx = [], []
    for og, nn in zip(ox, _SK_N):
        dx = (og[-1] - og[0]) / (nn - 1.0)
        odx.append(1.0 / dx)
        grids.append(np.array([og[0] + (i - 1) * dx for i in range(1, nn + 1)]))
    idx = []
    for og, g in zip(ox, grids):
        iv = []
        for x in g:
            j = 0
            for ii in range(len(og) - 1):
                if og[ii] <= x <= og[ii + 1]:
                    j = ii
                    break
            iv.append(j)
        idx.append(iv)
    lt = np.zeros(_SK_N)
    for l in range(_SK_N[3]):
        lu = idx[3][l]
        o4 = 1.0 / (ox[3][lu + 1] - ox[3][lu])
        for k in range(_SK_N[2]):
            ku = idx[2][k]
            o3 = 1.0 / (ox[2][ku + 1] - ox[2][ku])
            for j in range(_SK_N[1]):
                ju = idx[1][j]
                o2 = 1.0 / (ox[1][ju + 1] - ox[1][ju])
                for i in range(_SK_N[0]):
                    iu = idx[0][i]
                    o1 = 1.0 / (ox[0][iu + 1] - ox[0][iu])
                    h1 = ot[iu:iu + 2, ju:ju + 2, ku:ku + 2, lu:lu + 2]
                    h2 = h1[0] + (h1[1] - h1[0]) * o1 * (grids[0][i] - ox[0][iu])
                    h3 = h2[0] + (h2[1] - h2[0]) * o2 * (grids[1][j] - ox[1][ju])
                    h4 = h3[0] + (h3[1] - h3[0]) * o3 * (grids[2][k] - ox[2][ku])
                    lt[i, j, k, l] = h4[0] + (h4[1] - h4[0]) * o4 * (grids[3][l] - ox[3][lu])
    return lt, tuple(grids), tuple(odx)


def _sk_fixed_axes(table):
    """Indices and offsets of the two constant aerosol axes (r2, lsigs): Fortran
    ``MIN(MAX(x, x(1)), x(n))``, ``MIN(FLOOR((loc - x(1))*odx) + 1, n - 1)``, ``loc - x(iu)``."""
    _, grids, odx = table
    ij, dl = [], []
    for val, g, o in ((_CCN["r2"], grids[0], odx[0]), (_CCN["lsigs"], grids[1], odx[1])):
        loc = min(max(val, g[0]), g[-1])
        i = min(int(math.floor((loc - g[0]) * o)), len(g) - 2)
        ij.append(i)
        dl.append(loc - g[i])
    return tuple(ij), tuple(dl)


_SK_TABLE = _segal_khain_table()
_SK_IJ, _SK_DL = _sk_fixed_axes(_SK_TABLE)


def icon_2mom_coefficients() -> dict[str, float]:
    """Run-time coefficients of the default configuration (``two_moment_mcrph_init``),
    host-side float64 in Fortran operation order (the oracle exposes the same names)."""
    nu = _CLOUD["nu"]
    k_au = _KC_AUTOCON / _CLOUD["x_max"] * (1.0 / 20.0) * (nu + 2.0) * (nu + 4.0) / ((nu + 1.0) * (nu + 1.0))  # coeff-ok: SB2001 analytic k_au prefactor 1/20 (setup_cloud_autoconversion)
    return dict(
        rain_alfa=_RAIN_ALFA, rain_beta=_RAIN_BETA, rain_gama=_RAIN_GAMA, rain_gfak=_RAIN_GFAK,
        cloud_k_au=k_au, cloud_k_sc=_KC_AUTOCON * (nu + 2.0) / (nu + 1.0),
        ccn_ncn0=_CCN["ncn0"], ccn_lsigs=_CCN["lsigs"], ccn_r2=_CCN["r2"], ccn_etas=_CCN["etas"],
        ccn_wcb_min=_CCN["wcb_min"], ccn_z0=_CCN["z0"], ccn_z1e=_CCN["z1e"],
        rain_nu=_RAIN["nu"], rain_mu=_RAIN["mu"], rain_x_min=_RAIN["x_min"],
        rain_x_max=_RAIN["x_max"], cloud_x_min=_CLOUD["x_min"],
    )


def _s3_constants() -> dict[str, float]:
    """Stage-S3 (ice process) constants: S2 coefficients (``_icon_2mom_tables``, bitwise vs the
    oracle) and the ICON PARAMETERs; folded PARAMETER expressions host-side float64 in source
    order (rule S4)."""
    co = _t2.COEFFICIENTS
    pi, als, grav, cp = _ICON_PI, _ICON_ALS, _ICON_GRAV, _ICON_CPD
    sp = {}
    for s in _ICE_SPECIES:
        for f in ("x_min", "x_max", "a_geo", "b_geo", "a_vel", "b_vel"):
            sp[f"{s}_{f}"] = co[f"{s}_{f}"]
        for f in ("a_f", "b_f", "c_i"):
            sp[f"{s}_{f}"] = co[f"{s}_coeffs_{f}"]
        sp[f"{s}_af_aven"] = co[f"{s}_coeffs_a_f"] / co[f"{s}_a_ven"]   # run-time division
    return dict(
        **sp, c3ies=_ICON_C3IES, c4ies=_ICON_C4IES, rd=_ICON_RD, four_pi=4.0 * pi,
        als2=als * als, alv=_ICON_ALV, dv0=_ICON_DV0, cloud_c_z=co["cloud_coeffs_c_z"],
        in_fact=co["cfg_in_fact"], melt_g_tune=co["cfg_melt_g_tune_fac"],
        melt_h_tune=co["cfg_melt_h_tune_fac"],
        # ice_nucleation_het_philips (nuc_typ 6)
        t_nuc=_T_NUC, t_nuc_min=_T_NUC_MIN, ni_het_max=_NI_HET_MAX, ni_hom_max=_NI_HOM_MAX,
        na_dust=_NA_DUST, na_soot=_NA_SOOT, na_orga=_NA_ORGA, ph_t0=_PH_T0, ph_ss100=_PH_SS100,
        ph_ttstep=float(_PH_TTSTEP), ph_ssstep=float(_PH_SSSTEP),
        ph_ttcap=float(_PH_TTMAX - 1), ph_sscap=float(_PH_SSMAX - 1),
        # ice_nucleation_homhet (KHL06)
        scr_a=_KHL_SCR_A, scr_b=_KHL_SCR_B, t_hom=_KHL_T_HOM, khl_r0=_KHL_R0,
        ri_den=4.0 / 3.0 * pi * _ICON_RHOICE, vth_num=_KHL_VTH_NUM, vth_den=pi * _KHL_MA_W,
        alpha_d=_KHL_ALPHA_D, k_b=_ICON_AK, a1_num=als * grav, a1_den=cp * _RV, grav=grav, cpd=cp,
        a3_num=als * als * _KHL_MW * _KHL_MA_W, m_a=_KHL_MA, svol=_KHL_SVOL,
        rik_fac=(4.0 * pi) / _KHL_SVOL, cool_fac=grav / cp, ctau_a=_KHL_CTAU[0],
        ctau_b=_KHL_CTAU[1], ctau_c=_KHL_CTAU[2], kappa_9=_KHL_KAPPA_9, pi=pi,
        # cloud_freeze
        frz_tc_hom=_FRZ_TC_HOM, frz_tc_inst=_FRZ_TC_INST, frz_jfac=_FRZ_JFAC,
        frz_p0=_FRZ_POLY[0], frz_p1=_FRZ_POLY[1], frz_p2=_FRZ_POLY[2], frz_p3=_FRZ_POLY[3],
        frz_p4=_FRZ_POLY[4], log_10=math.log(10.0),
        # melting, evaporation of melting ice, deposition
        melt_fac=(2.0 * pi) / _ICON_ALF, e3_t3=_E_3 / _TMELT, fh_snow=_MELT_FH_SNOW,
        fh_gh=_MELT_FH_GH, snow_inst=_MELT_SNOW_INST, con0_h=_ICON_CON0_H,
        ev_ga=_ICON_ALV * _ICON_ALV / (_ICON_CON0_H * _RV * (_TMELT * _TMELT)),
        ev_gb=_RV * _TMELT, dep_eps=_DEP_EPS, dep_n_fac=_DEP_N_FAC,
    )


def icon_2mom_constants() -> dict[str, float]:
    """Every scheme constant the kernel reads.  Passed as a (traced) jit argument in the
    bitwise test: XLA folds ``x / literal`` to ``x * (1/literal)`` (graupel rule R6)."""
    co = icon_2mom_coefficients()
    _, grids, odx = _SK_TABLE
    return dict(**_s3_constants(),
        q_crit=_Q_CRIT, au_k1=_AU_K1, au_k2=_AU_K2, au_eps=_AU_EPS, au_tau_max=_AU_TAU_MAX,
        k_au=co["cloud_k_au"], k_sc=co["cloud_k_sc"], x_s_i=1.0 / _CLOUD["x_max"],
        ac_kr=_AC_KR, ac_k1=_AC_K1,
        sc_dbr=_SC_DBR, sc_krr=_SC_KRR, sc_kbr=_SC_KBR, sc_dmin=_SC_DMIN, sc_brmax=_SC_BRMAX,
        rv=_RV, c1es=_ICON_C1ES, c3les=_ICON_C3LES, c4les=_ICON_C4LES, tmelt=_TMELT,
        dv_a=_EV_DV_A, dv_b=_EV_DV_B, two_pi=2.0 * _ICON_PI, alv2=_ICON_ALV * _ICON_ALV,
        kt_rv=_ICON_CON0_H * _RV, nu_l=_ICON_CON_M, pi6_rhow=(_ICON_PI / 6.0) * _ICON_RHOH2O,
        third=1.0 / 3.0, mue=(_RAIN["nu"] + 1.0) / _RAIN["b_geo"] - 1.0,
        rain_a_ven=_RAIN["a_ven"], rain_b_ven_nsc=_RAIN["b_ven"] * _N_SC ** _N_F,
        g0=_EV_GFAK[0], g1=_EV_GFAK[1], g2=_EV_GFAK[2], g3=_EV_GFAK[3], g4=_EV_GFAK[4],
        alfa=_RAIN_ALFA, beta=_RAIN_BETA, gama=_RAIN_GAMA, rain_gfak=_RAIN_GFAK,
        ev_dbr=_EV_DBR, m6a=_EV_MUE6[0], m6b=_EV_MUE6[1], m6c=_EV_MUE6[2], m6d=_EV_MUE6[3],
        m6e=_EV_MUE6[4], sedi_third=_f32(-1.0 / 3.0), vsedi_min=_RAIN["vsedi_min"],
        c_x_min=_CLOUD["x_min"], c_x_max=_CLOUD["x_max"],
        r_x_min=_RAIN["x_min"], r_x_max=_RAIN["x_max"], r_a_geo=_RAIN["a_geo"],
        r_b_geo=_RAIN["b_geo"], mm_eps=1e-20, defn_eps=_DEFN_EPS,
        qnc_den=_ICON_PI * _ICON_RHOH2O * math.exp(math.log(_SET_QNC_DMEAN) * 3.0),
        qnr_den=_ICON_PI * _ICON_RHOH2O * _SET_QNR_N0 * math.gamma(4.0), qnr_n0=_SET_QNR_N0,
        qnr_min=_SET_QNR_MIN, six=6.0, quarter=0.25, nc_hard_max=_NC_HARD_MAX,
        ccn_ncn0=_CCN["ncn0"], ccn_etas=_CCN["etas"], ccn_wcb_min=_CCN["wcb_min"],
        ccn_z0=_CCN["z0"], ccn_z1e=_CCN["z1e"], nuc_eps=_NUC_EPS,
        sk_o1=odx[0], sk_o2=odx[1], sk_o3=odx[2], sk_o4=odx[3], sk_dr2=_SK_DL[0],
        sk_dls=_SK_DL[1], sk_x3_lo=grids[2][0], sk_x3_hi=grids[2][-1], sk_x4_lo=grids[3][0],
        sk_x4_hi=grids[3][-1],
        rho0=_RHO0, rho_vel=_RHO_VEL, rho_vel_c=_RHO_VEL_C, rho_min=_RHO_MIN,
        prep_q_zero=_PREP_Q_ZERO, post_qc_zero=_POST_QC_ZERO, inv_tau_inact=1.0 / _TAU_INACT,
        convice=_ICON_RCVD * _ICON_ALS, convliq=_ICON_RCVD * (_ICON_ALV - _ICON_ALS),
    )


# --- elementwise primitives (port/RULES.md); the bitwise test swaps in glibc ---
_exp = jnp.exp
_log = jnp.log
_pow = jnp.power
_tanh = jnp.tanh


def _fmax(a, b):
    """gfortran -O0 MAX(a, b): m = a; if (b > m .or. isnan(m)) m = b."""
    return jnp.where((b > a) | jnp.isnan(a), b, a)


def _fmin(a, b):
    """gfortran -O0 MIN(a, b): m = a; if (b < m .or. isnan(m)) m = b."""
    return jnp.where((b < a) | jnp.isnan(a), b, a)


def _meanmass(c, q, n, x_min, x_max):
    """particle_meanmass: MIN(MAX(q/(n+eps), x_min), x_max)."""
    return _fmin(_fmax(q / (n + c["mm_eps"]), x_min), x_max)


def _rain_diameter(c, x):
    """particle_diameter(rain): a_geo * EXP(b_geo*LOG(x))."""
    return c["r_a_geo"] * _exp(c["r_b_geo"] * _log(x))


def _diameter(c, sp, x):
    """particle_diameter: a_geo * EXP(b_geo*LOG(x))."""
    return c[f"{sp}_a_geo"] * _exp(c[f"{sp}_b_geo"] * _log(x))


def _velocity(c, sp, x):
    """particle_velocity: a_vel * EXP(b_vel*LOG(x))."""
    return c[f"{sp}_a_vel"] * _exp(c[f"{sp}_b_vel"] * _log(x))


def _e_ws(c, tk):
    """sat_pres_water (ipsat 1): c1es * EXP(c3les*(T - tmelt)/(T - c4les))."""
    return c["c1es"] * _exp(c["c3les"] * (tk - c["tmelt"]) / (tk - c["c4les"]))


def _e_es(c, tk):
    """sat_pres_ice (ipsat 1): c1es * EXP(c3ies*(T - tmelt)/(T - c4ies))."""
    return c["c1es"] * _exp(c["c3ies"] * (tk - c["tmelt"]) / (tk - c["c4ies"]))


def _diffusivity(c, tk, pres):
    """processes diffusivity: 8.7602e-5 * EXP(1.81*LOG(T)) / p."""
    return c["dv_a"] * _exp(c["dv_b"] * _log(tk)) / pres


def _branch(name, mask):
    """Sub-branch coverage hook: a no-op; ``compare_port.py`` swaps in a recorder for an
    eager coverage run (vote V59).  Never changes a value."""


def _ccn_activation(c, lev, qv, qc, nc):
    """ccn_activation_sk_4d at one level (no prognostic CCN), density units."""
    nc = _fmin(nc, c["ccn_ncn0"])
    grow = lev["is_bottom"] | (qc / lev["rho"] > lev["qc_kp1"] / lev["rho_kp1"])
    act = (qc > c["nuc_eps"]) & grow & (lev["w_lo"] > 0.0)
    wcb = _fmax(jnp.where(act, lev["w_lo"], 0.0), c["ccn_wcb_min"])
    zf = 0.5 * (lev["zh_hi"] + lev["zh_lo"])
    ncn = jnp.where(zf > c["ccn_z0"],
                    c["ccn_ncn0"] * _fmin(_exp((c["ccn_z0"] - zf) / c["ccn_z1e"]), 1.0),
                    c["ccn_ncn0"])
    lt, (_, _, x3, x4), _ = _SK_TABLE
    iu, ju = _SK_IJ
    ncn_loc = _fmin(_fmax(ncn, c["sk_x3_lo"]), c["sk_x3_hi"])
    ku = jnp.minimum(jnp.floor((ncn_loc - c["sk_x3_lo"]) * c["sk_o3"]).astype(jnp.int32),
                     len(x3) - 2)
    wcb_loc = _fmin(_fmax(wcb, c["sk_x4_lo"]), c["sk_x4_hi"])
    lu = jnp.minimum(jnp.floor((wcb_loc - c["sk_x4_lo"]) * c["sk_o4"]).astype(jnp.int32),
                     len(x4) - 2)
    tsub = jnp.asarray(lt[iu:iu + 2, ju:ju + 2])                      # (2, 2, 129, 11)
    off = jnp.arange(2)
    h1 = tsub[:, :, ku[:, None, None] + off[:, None], lu[:, None, None] + off[None, :]]
    h2 = h1[0] + (h1[1] - h1[0]) * c["sk_o1"] * c["sk_dr2"]           # (2, ncol, 2, 2)
    h3 = h2[0] + (h2[1] - h2[0]) * c["sk_o2"] * c["sk_dls"]           # (ncol, 2, 2)
    d3 = (ncn_loc - jnp.asarray(x3)[ku])[:, None]
    h4 = h3[:, 0, :] + (h3[:, 1, :] - h3[:, 0, :]) * c["sk_o3"] * d3  # (ncol, 2)
    nccn = h4[:, 0] + (h4[:, 1] - h4[:, 0]) * c["sk_o4"] * (wcb_loc - jnp.asarray(x4)[lu])
    nccn = _fmin(nccn, c["ccn_ncn0"])
    nuc_n = _fmax(c["ccn_etas"] * nccn - nc, 0.0)
    nuc_q = _fmin(nuc_n * c["c_x_min"], qv)
    nuc_n = nuc_q / c["c_x_min"]
    return (jnp.where(act, qv - nuc_q, qv), jnp.where(act, qc + nuc_q, qc),
            jnp.where(act, nc + nuc_n, nc))


def _set_default_n(c, qc, nc, qr, nr):
    """set_default_n for cloud (no prognostic CCN) and rain, density units."""
    nc = jnp.where((qc > 0.0) & (nc < c["defn_eps"]), qc * c["six"] / c["qnc_den"], nc)
    qnr = jnp.where(qr >= c["qnr_min"],
                    c["qnr_n0"] * _exp(_log(jnp.where(qr >= c["qnr_min"], qr, 1.0) * c["six"]
                                            / c["qnr_den"]) * c["quarter"]), 0.0)   # no log(0) in masked cells
    nr = jnp.where((qr > 0.0) & (nr < c["defn_eps"]), qnr, nr)
    return nc, nr


def _autoconversion_sb(c, dt, rhocld, qc, nc, qr, nr):
    """autoconversionSB (lturb_enhc = .FALSE.: k_turb = 1)."""
    x_c = _meanmass(c, qc, nc, c["c_x_min"], c["c_x_max"])
    au = c["k_au"] * (qc * qc) * (x_c * x_c) * dt * rhocld
    tau = _fmin(_fmax(1.0 - qc / (qc + qr + c["au_eps"]), c["au_eps"]), c["au_tau_max"])
    tk2 = _pow(tau, c["au_k2"])
    om = 1.0 - tk2
    phi = c["au_k1"] * tk2 * (om * (om * om))
    au = au * (1.0 + phi / ((1.0 - tau) * (1.0 - tau)))
    au = _fmax(_fmin(qc, au), 0.0)
    sc = c["k_sc"] * (qc * qc) * dt * rhocld
    on = qc > c["q_crit"]
    return (jnp.where(on, qc - au, qc), jnp.where(on, nc - _fmin(nc, sc), nc),
            jnp.where(on, qr + au, qr), jnp.where(on, nr + au * c["x_s_i"], nr))


def _accretion_sb(c, dt, qc, nc, qr):
    """accretionSB (k_turb = 1)."""
    tau = _fmin(_fmax(1.0 - qc / (qc + qr + c["au_eps"]), c["au_eps"]), 1.0)
    r = tau / (tau + c["ac_k1"])
    r2 = r * r
    ac = _fmin(qc, c["ac_kr"] * qc * qr * (r2 * r2) * dt)
    x_c = _meanmass(c, qc, nc, c["c_x_min"], c["c_x_max"])
    on = (qc > 0.0) & (qr > 0.0)
    return (jnp.where(on, qc - ac, qc), jnp.where(on, nc - _fmin(nc, ac / x_c), nc),
            jnp.where(on, qr + ac, qr))


def _rain_selfcollection_sb(c, dt, rhocorr, qr, nr):
    """rain_selfcollectionSB: SB2001 self-collection + Seifert (2008) breakup."""
    d_r = _rain_diameter(c, _meanmass(c, qr, nr, c["r_x_min"], c["r_x_max"]))
    sc = c["sc_krr"] * nr * qr * rhocorr * dt
    br = jnp.where(d_r > c["sc_dmin"],
                   _fmin(c["sc_kbr"] * (d_r - c["sc_dbr"]) + 1.0, c["sc_brmax"]) * sc, 0.0)
    return jnp.where(qr > 0.0, nr - _fmin(nr, sc - br), nr)


def _rain_evaporation(c, dt, rhocorr, tk, pres, qv, qc, qr, nr):
    """rain_evaporation (Seifert 2008), luse_mu_Dm_rain = .FALSE., rain_gfak = 1."""
    e_d = qv * c["rv"] * tk
    e_sw = _e_ws(c, tk)
    s_sw = e_d / e_sw - 1.0
    d_vtp = _diffusivity(c, tk, pres)
    g_d = c["two_pi"] / (c["alv2"] / (c["kt_rv"] * (tk * tk)) + c["rv"] * tk / (d_vtp * e_sw))
    x_r = _meanmass(c, qr, nr, c["r_x_min"], c["r_x_max"])
    d_m = _rain_diameter(c, x_r)
    mue = c["mue"]
    lam = _exp(c["third"] * _log(c["pi6_rhow"] * (mue + 3.0) * (mue + 2.0) * (mue + 1.0) / x_r))
    gfak = c["g0"] + mue * (c["g1"] + mue * (c["g2"] + mue * (c["g3"] - mue * c["g4"])))
    vm = _fmax(c["alfa"] - c["beta"] * _exp(-(c["gama"] * d_m)), 0.0)
    f_v = c["rain_a_ven"] + c["rain_b_ven_nsc"] * gfak * jnp.sqrt(vm / c["nu_l"] * rhocorr / lam)
    dd = d_m - c["ev_dbr"]
    a1 = c["m6a"] * dd
    a2 = c["m6c"] * dd
    mue6 = jnp.where(d_m <= c["ev_dbr"], c["m6b"] * _tanh(a1 * a1) + 1.0,
                     c["m6d"] * _tanh(a2 * a2) + 1.0)
    gamma_eva = c["rain_gfak"] * (c["ev_dbr"] / d_m) * _exp(-(c["m6e"] * mue6))
    eva_q = g_d * nr * (mue + 1.0) / lam * f_v * s_sw * dt
    eva_n = gamma_eva * eva_q / x_r
    eva_q = _fmin(_fmax(-eva_q, 0.0), qr)
    eva_n = _fmin(_fmax(-eva_n, 0.0), nr)
    on = (s_sw < 0.0) & (qr > 0.0) & (qc < c["q_crit"])
    return (jnp.where(on, qv + eva_q, qv), jnp.where(on, qr - eva_q, qr),
            jnp.where(on, nr - eva_n, nr))


def _sedi_vel_rain(c, qr, nr, rhocorr):
    """Driver meanmass + sedi_vel_rain (luse_mu_Dm_rain = .FALSE.)."""
    d_m = _rain_diameter(c, _meanmass(c, qr, nr, c["r_x_min"], c["r_x_max"]))
    mue = c["mue"]
    d_p = d_m * _exp(c["sedi_third"] * _log((mue + 3.0) * (mue + 2.0) * (mue + 1.0)))
    lg = _log(1.0 + c["gama"] * d_p)
    vn = _fmax(c["alfa"] - c["beta"] * _exp(-((mue + 1.0) * lg)), c["vsedi_min"])
    vq = _fmax(c["alfa"] - c["beta"] * _exp(-((mue + 4.0) * lg)), c["vsedi_min"])
    on = qr > c["q_crit"]
    return jnp.where(on, vn * rhocorr, 0.0), jnp.where(on, vq * rhocorr, 0.0)


def _implicit_core(q, vsed_new, vsed_now, flux_new, flux_now, rdzdt):
    """mo_2mom_mcrph_driver.f90 implicit_core."""
    vsed_new = 0.5 * (vsed_now + vsed_new)
    flux_sum = flux_new + flux_now
    flux_now = _fmax(_fmin(vsed_now * q, flux_sum), 0.0)
    q_sum = q + rdzdt * (flux_sum - flux_now)
    q_impl = 1.0 / (1.0 + vsed_new * rdzdt)
    q_star = q_impl * q_sum
    return q_star, q_sum - q_star, q_impl, vsed_new, flux_now


def _implicit_time(q, q_sum, q_impl, vsed_new, vsed_now):
    """mo_2mom_mcrph_driver.f90 implicit_time: (q, flux_new, vsed_new)."""
    q = _fmax(0.0, q_impl * (q_sum + q))
    return q, q * vsed_new, vsed_now


def _clouds_twomoment_level(c, dt, lev, qv, qc, nc, qr, nr):
    """clouds_twomoment on one level, warm ice-free cells (ice block = no-op)."""
    qv, qc, nc = _ccn_activation(c, lev, qv, qc, nc)
    nc, nr = _set_default_n(c, qc, nc, qr, nr)
    nc = _fmin(_fmax(nc, qc / c["c_x_max"]), qc / c["c_x_min"])
    qc, nc, qr, nr = _autoconversion_sb(c, dt, lev["rhocld"], qc, nc, qr, nr)
    qc, nc, qr = _accretion_sb(c, dt, qc, nc, qr)
    nr = _rain_selfcollection_sb(c, dt, lev["rhocorr"], qr, nr)
    qv, qr, nr = _rain_evaporation(c, dt, lev["rhocorr"], lev["tk"], lev["pres"], qv, qc, qr, nr)
    nc = _fmin(_fmax(_fmin(nc, qc / c["c_x_min"]), qc / c["c_x_max"]), c["nc_hard_max"])
    nr = _fmax(_fmin(nr, qr / c["r_x_min"]), qr / c["r_x_max"])
    return qv, qc, nc, qr, nr


# ---------------------------------------------------------------------------------------------
# Stage S3: ice processes of clouds_twomoment (mo_2mom_mcrph_processes.f90), density units,
# (ncol, nlev) or per-level arrays, Fortran operation order.  Not yet wired into the kernel
# (stage S5, vote V52).  Rules S17-S21 in port/RULES.md.
# ---------------------------------------------------------------------------------------------
def _ice_nucleation_het_philips(c, tk, qv, qc, qi, ni, n_inact):
    """ice_nucleation_het_philips (iphillips 2010, nuc_typ 6, use_prog_in = .FALSE.).
    ``xt, xs, ssr`` are default REAL (float32) locals; every mixed-kind operation promotes to
    float64 exactly where gfortran does (rule S17), the REAL(sp) tables stay float32 (S18)."""
    f32, f64 = jnp.float32, jnp.float64
    k32 = lambda k: jnp.asarray(c[k]).astype(f32)               # noqa: E731  exact (f32 values)
    e_si = _e_es(c, tk)
    ssi = qv * c["rv"] * tk / e_si
    act = ((tk < c["t_nuc"]) & (tk > c["t_nuc_min"]) & (ssi > 1.0)
           & (n_inact < c["ni_het_max"] * c["in_fact"]))
    xt = (k32("ph_t0") - tk.astype(f32)) / k32("ph_ttstep")
    xt = _fmin(xt, k32("ph_ttcap"))
    tt = jnp.where(act, xt, 0.0).astype(jnp.int32)               # INT: truncation; masked index 0
    axt = jnp.trunc(xt)
    a = (axt.astype(f64) + 1.0) - xt.astype(f64)                  # (AINT(xt) + 1.0_wp - xt)
    b = xt - axt                                                  # (xt - AINT(xt)): REAL(4)
    xs = (k32("ph_ss100") * (ssi - 1.0).astype(f32)) / k32("ph_ssstep")
    xs = _fmin(xs, k32("ph_sscap"))
    ss = jnp.maximum(1, jnp.where(act, xs, 0.0).astype(jnp.int32))  # MAX(1, INT(xs)), integer
    ssr = _fmax(jnp.ones_like(xs), jnp.trunc(xs))                 # MAX(1.0, AINT(xs)): REAL(4)
    cc = (ssr.astype(f64) + 1.0) - xs.astype(f64)                 # (ssr + 1.0_wp - xs)
    d = xs - ssr                                                  # (xs - ssr): REAL(4)
    imm = qc > c["nuc_eps"]
    _branch("philips.active", act)
    _branch("philips.immersion", act & imm)
    _branch("philips.deposition", act & ~imm)
    _branch("philips.xt_cap", act & (xt == k32("ph_ttcap")))
    _branch("philips.xs_cap", act & ~imm & (xs == k32("ph_sscap")))
    _branch("philips.xs_below_1", act & ~imm & (xs < 1.0))
    infrac = []
    for tab in (_PHILLIPS_DUST, _PHILLIPS_SOOT, _PHILLIPS_ORGA):
        t_i = jnp.asarray(tab)
        im = a * t_i[tt, _PH_IMM_COL].astype(f64) + (b * t_i[tt + 1, _PH_IMM_COL]).astype(f64)
        de = (a * cc * t_i[tt, ss].astype(f64) + b.astype(f64) * cc * t_i[tt + 1, ss].astype(f64)
              + a * d.astype(f64) * t_i[tt, ss + 1].astype(f64)
              + (b * d * t_i[tt + 1, ss + 1]).astype(f64))
        infrac.append(jnp.where(imm, im, de))
    ndiag = c["na_dust"] * infrac[0] + c["na_soot"] * infrac[1] + c["na_orga"] * infrac[2]
    _branch("philips.ndiag_cap", act & (ndiag > c["ni_het_max"]))
    ndiag = _fmin(ndiag, c["ni_het_max"])
    nuc_n = _fmax(ndiag * c["in_fact"] - n_inact, 0.0)
    nuc_q = _fmin(nuc_n * c["ice_x_min"], qv)
    _branch("philips.vapour_limited", act & (nuc_n * c["ice_x_min"] > qv))
    nuc_n = nuc_q / c["ice_x_min"]
    return (jnp.where(act, qv - nuc_q, qv), jnp.where(act, qi + nuc_q, qi),
            jnp.where(act, ni + nuc_n, ni), jnp.where(act, n_inact + nuc_n, n_inact))


def _ice_nucleation_homhet(c, tk, pres, w, qv, qc, qi, ni, n_inact):
    """ice_nucleation_homhet: Phillips (2010) heterogeneous, then KHL06 homogeneous nucleation
    (nuc_typ 6: use_homnuc).  ``w`` = atmo%w(i,k), the half level above the cell.
    Returns (qv, qi, ni, n_inact)."""
    qv, qi, ni, n_inact = _ice_nucleation_het_philips(c, tk, qv, qc, qi, ni, n_inact)
    e_si = _e_es(c, tk)
    ssi = qv * c["rv"] * tk / e_si
    scr = c["scr_a"] - tk * c["scr_b"]
    cand = (ssi > scr) & (tk < c["t_hom"]) & (ni < c["ni_hom_max"])
    x_i = _meanmass(c, qi, ni, c["ice_x_min"], c["ice_x_max"])
    r_i = _exp(c["third"] * _log(x_i / c["ri_den"]))
    v_th = jnp.sqrt(c["vth_num"] * tk / c["vth_den"])
    flux = c["alpha_d"] * v_th / 4.0
    n_sat = e_si / (c["k_b"] * tk)
    a1 = c["a1_num"] / (c["a1_den"] * (tk * tk)) - c["grav"] / (c["rd"] * tk)
    a2 = 1.0 / n_sat
    a3 = c["a3_num"] / (c["cpd"] * pres * tk * c["m_a"])
    b1 = flux * c["svol"] * n_sat * (ssi - 1.0)
    b2 = flux / _diffusivity(c, tk, pres)
    ri_dot = b1 / (1.0 + b2 * r_i)
    r_ik = c["rik_fac"] * ni * (r_i * r_i) * ri_dot
    w_pre = (a2 + a3 * ssi) / (a1 * ssi) * r_ik
    w_pre = _fmax(w_pre, 0.0)
    event = cand & (w > w_pre)
    cool = c["cool_fac"] * w
    ctau = tk * (c["ctau_a"] * tk - c["ctau_b"]) + c["ctau_c"]
    tau = 1.0 / (ctau * cool)
    delta = b2 * c["khl_r0"]
    phi = a1 * ssi / (a2 + a3 * ssi) * (w - w_pre)
    opd = 1.0 + delta
    kappa = 2.0 * b1 * b2 * tau / (opd * opd)
    sqrtkap = jnp.sqrt(kappa)
    ren = 3.0 * sqrtkap / (2.0 + jnp.sqrt(1.0 + c["kappa_9"] * kappa / c["pi"]))
    r_imfc = c["four_pi"] * b1 / (b2 * b2) / c["svol"]
    r_im = r_imfc / opd * (delta * delta - 1.0 + (1.0 + 0.5 * kappa * (opd * opd)) * ren / sqrtkap)
    ni_hom = phi / r_im
    ri_0 = 1.0 + 0.5 * sqrtkap * ren
    ri_hom = (ri_0 * opd - 1.0) / b2
    mi_hom = c["ri_den"] * ni_hom * (ri_hom * (ri_hom * ri_hom))
    _branch("homhet.candidate", cand)
    _branch("homhet.event", event)
    _branch("homhet.quenched_w_le_wpre", cand & ~event)
    _branch("homhet.wpre_clamped_0", cand & ~(w_pre > 0.0))
    _branch("homhet.mi_hom_floor", event & (mi_hom < c["ice_x_min"]))
    _branch("homhet.ni_hom_cap", event & (ni_hom > c["ni_hom_max"]))
    mi_hom = _fmax(mi_hom, c["ice_x_min"])
    nuc_n = _fmax(_fmin(ni_hom, c["ni_hom_max"]), 0.0)
    nuc_q = _fmin(nuc_n * mi_hom, qv)
    _branch("homhet.vapour_limited", event & (nuc_n * mi_hom > qv))
    return (jnp.where(event, qv - nuc_q, qv), jnp.where(event, qi + nuc_q, qi),
            jnp.where(event, ni + nuc_n, ni), n_inact)


def _cloud_freeze(c, dt, tk, qc, nc, qi, ni):
    """cloud_freeze, homogeneous freezing of cloud droplets (nuc_c_typ /= 0).  The source's
    ``T_c > -30`` arm sits inside ``T_c < -30`` and is unreachable: not emitted (rule S19).
    Returns (qc, nc, qi, ni)."""
    t_c = tk - c["tmelt"]
    on = (tk < c["tmelt"]) & (qc > 0.0) & (t_c < c["frz_tc_hom"])
    inst = t_c < c["frz_tc_inst"]
    x_c = _meanmass(c, qc, nc, c["c_x_min"], c["c_x_max"])
    poly = (c["frz_p0"] - c["frz_p1"] * t_c - c["frz_p2"] * (t_c * t_c)
            - c["frz_p3"] * (t_c * (t_c * t_c)) - c["frz_p4"] * ((t_c * t_c) * (t_c * t_c)))
    j_hom = c["frz_jfac"] * _exp(poly * c["log_10"])
    fr_n = j_hom * qc * dt
    fr_q = j_hom * qc * x_c * dt * c["cloud_c_z"]
    _branch("cloud_freeze.instant", on & inst)
    _branch("cloud_freeze.rate", on & ~inst)
    _branch("cloud_freeze.rate_q_cap", on & ~inst & (fr_q > qc))
    _branch("cloud_freeze.rate_n_cap", on & ~inst & (fr_n > nc))
    fr_q = jnp.where(inst, qc, _fmin(fr_q, qc))
    fr_n = jnp.where(inst, nc, _fmin(fr_n, nc))
    qc1, nc1 = qc - fr_q, nc - fr_n
    _branch("cloud_freeze.n_from_mass", on & (fr_q / c["c_x_max"] > fr_n))
    fr_n = _fmax(fr_n, fr_q / c["c_x_max"])
    return (jnp.where(on, qc1, qc), jnp.where(on, nc1, nc), jnp.where(on, qi + fr_q, qi),
            jnp.where(on, ni + fr_n, ni))


def _ice_number_clamp(c, qi, ni):
    """clouds_twomoment after cloud_freeze (main.f90:569-577)."""
    _branch("ice_clamp.min", ni > qi / c["ice_x_min"])
    ni = _fmin(ni, qi / c["ice_x_min"])
    _branch("ice_clamp.max", ni < qi / c["ice_x_max"])
    return _fmax(ni, qi / c["ice_x_max"])


def _vapor_deposition_generic(c, sp, dt, rhocorr, g_i, s_si, q, n):
    """vapor_deposition_generic: dep_q = 0 where q == 0."""
    x = _meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"])
    d = _diameter(c, sp, x)
    v = _velocity(c, sp, x) * rhocorr
    f_v = c[f"{sp}_a_f"] + c[f"{sp}_b_f"] * jnp.sqrt(d * v)
    _branch(f"vapor_dep.{sp}_fv_floor", (q != 0.0) & (c[f"{sp}_af_aven"] > f_v))
    f_v = _fmax(f_v, c[f"{sp}_af_aven"])
    return jnp.where(q == 0.0, 0.0, g_i * n * c[f"{sp}_c_i"] * d * f_v * s_si * dt)


def _vapor_dep_relaxation(c, dt, tk, pres, rhocorr, qv, qi, ni, qs, ns, qg, ng, qh, nh,
                          dep_rate_ice, dep_rate_snow):
    """vapor_dep_relaxation (Morrison et al. relaxation, reduce_sublimation).  Returns
    (qv, qi, ni, qs, ns, qg, ng, qh, nh, dep_rate_ice, dep_rate_snow)."""
    cold = tk < c["tmelt"]
    e_d = qv * c["rv"] * tk
    e_si = _e_es(c, tk)
    s_si = jnp.where(cold, e_d / e_si - 1.0, 0.0)
    d_vtp = _diffusivity(c, tk, pres)
    g_i = jnp.where(cold, c["four_pi"] / (c["als2"] / (c["kt_rv"] * (tk * tk))
                                           + c["rv"] * tk / (d_vtp * e_si)), 0.0)
    qs4, ns4 = (qi, qs, qg, qh), (ni, ns, ng, nh)
    dep = [_vapor_deposition_generic(c, sp, dt, rhocorr, g_i, s_si, q, n)
           for sp, q, n in zip(_ICE_SPECIES, qs4, ns4)]
    zdt = 1.0 / dt
    qvsidiff = qv - _e_es(c, tk) / (c["rv"] * tk)
    on = cold & (jnp.abs(qvsidiff) > c["dep_eps"])
    tau = [zdt / qvsidiff * dq for dq in dep]
    xi_i = tau[0] + tau[1] + tau[2] + tau[3]
    xfac = jnp.where(xi_i < c["dep_eps"], 0.0,
                     qvsidiff / xi_i * (1.0 - _exp(-(dt * xi_i))))
    dep = [xfac * t for t in tau]
    sub = qvsidiff < 0.0
    _branch("vapor_dep.active", on)
    _branch("vapor_dep.saturated_skip", cold & ~on)
    _branch("vapor_dep.xi_below_eps", on & (xi_i < c["dep_eps"]))
    _branch("vapor_dep.sublimation", on & sub)
    for sp, dq, q in zip(_ICE_SPECIES, dep, qs4):
        _branch(f"vapor_dep.{sp}_limiter", on & sub & (-q > dq))
    dep = [jnp.where(sub, _fmax(dq, -q), dq) for dq, q in zip(dep, qs4)]
    dep_sum = dep[0] + dep[2] + dep[1] + dep[3]                  # ice + graupel + snow + hail
    xs = [_meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"])
          for sp, q, n in zip(_ICE_SPECIES, qs4, ns4)]
    q_new = [q + dq for q, dq in zip(qs4, dep)]
    n_pre = [n + c["dep_n_fac"] * (_fmin(dq, 0.0) / x) for n, dq, x in zip(ns4, dep, xs)]
    for sp, n_p in zip(_ICE_SPECIES, n_pre):
        _branch(f"vapor_dep.{sp}_n_floor", on & (n_p < 0.0))
    n_new = [_fmax(n_p, 0.0) for n_p in n_pre]
    sel = lambda new, old: jnp.where(on, new, old)              # noqa: E731
    return (sel(qv - dep_sum, qv), sel(q_new[0], qi), sel(n_new[0], ni), sel(q_new[1], qs),
            sel(n_new[1], ns), sel(q_new[2], qg), sel(n_new[2], ng), sel(q_new[3], qh),
            sel(n_new[3], nh), sel(dep_rate_ice + dep[0], dep_rate_ice),
            sel(dep_rate_snow + dep[1], dep_rate_snow))


def _ice_melting(c, tk, qi, ni, qc, nc, qr, nr):
    """ice_melting: complete melting above tmelt, into cloud or rain by mean mass.
    Returns (qi, ni, qc, nc, qr, nr)."""
    on = (tk > c["tmelt"]) & (qi > 0.0)
    x_i = _meanmass(c, qi, ni, c["ice_x_min"], c["ice_x_max"])
    to_rain = x_i > c["c_x_max"]
    _branch("ice_melting.to_rain", on & to_rain)
    _branch("ice_melting.to_cloud", on & ~to_rain)
    r, cl = on & to_rain, on & ~to_rain
    return (jnp.where(on, 0.0, qi), jnp.where(on, 0.0, ni), jnp.where(cl, qc + qi, qc),
            jnp.where(cl, nc + ni, nc), jnp.where(r, qr + qi, qr), jnp.where(r, nr + ni, nr))


def _melt_rates(c, sp, dt, tk, qv, rhocorr, q, n, fh):
    """Shared head of snow_melting / graupel_melting / hail_melting_simple: (x, melt_h * fh_q,
    melt_v * fv_q) in source order."""
    e_a = qv * c["rv"] * tk
    x = _meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"])
    d = _diameter(c, sp, x)
    v = _velocity(c, sp, x) * rhocorr
    fv_q = c[f"{sp}_a_f"] + c[f"{sp}_b_f"] * jnp.sqrt(v * d)
    fh_q = fh * fv_q
    melt = c["melt_fac"] * d * n * dt
    melt_h = melt * c["con0_h"] * (tk - c["tmelt"])
    melt_v = melt * c["dv0"] * c["alv"] / c["rv"] * (e_a / tk - c["e3_t3"])
    return x, melt_h * fh_q + melt_v * fv_q


def _snow_melting(c, dt, tk, qv, rhocorr, qs, ns, qr, nr):
    """snow_melting.  Returns (qs, ns, qr, nr)."""
    on = (tk > c["tmelt"]) & (qs > 0.0)
    x_s, melt_q = _melt_rates(c, "snow", dt, tk, qv, rhocorr, qs, ns, c["fh_snow"])
    melt_n = _fmin(_fmax((melt_q - qs) / x_s + ns, 0.0), ns)
    _branch("snow_melting.active", on)
    _branch("snow_melting.q_cap", on & (melt_q > qs))
    _branch("snow_melting.negative", on & (melt_q < 0.0))
    melt_q = _fmin(qs, _fmax(melt_q, 0.0))
    melt_n = _fmin(ns, _fmax(melt_n, 0.0))
    inst = tk - c["tmelt"] > c["snow_inst"]
    _branch("snow_melting.instant", on & inst)
    melt_q = jnp.where(inst, qs, melt_q)
    melt_n = jnp.where(inst, ns, melt_n)
    qs1, ns1 = qs - melt_q, ns - melt_n
    _branch("snow_melting.n_floor", on & (qs1 / c["snow_x_max"] > ns1))
    ns1 = _fmax(ns1, qs1 / c["snow_x_max"])
    return (jnp.where(on, qs1, qs), jnp.where(on, ns1, ns), jnp.where(on, qr + melt_q, qr),
            jnp.where(on, nr + melt_n, nr))


def _melting_simple(c, sp, tune, dt, tk, qv, rhocorr, q, n, qr, nr):
    """graupel_melting / hail_melting_simple (identical up to species and tuning factor).
    Returns (q, n, qr, nr)."""
    on = (tk > c["tmelt"]) & (q > 0.0)
    x, mq = _melt_rates(c, sp, dt, tk, qv, rhocorr, q, n, c["fh_gh"])
    melt_q = c[tune] * mq
    melt_n = _fmin(_fmax((melt_q - q) / x + n, 0.0), n)
    _branch(f"{sp}_melting.active", on)
    _branch(f"{sp}_melting.q_cap", on & (melt_q > q))
    _branch(f"{sp}_melting.negative", on & (melt_q < 0.0))
    melt_q = _fmax(0.0, _fmin(q, melt_q))
    melt_n = _fmax(0.0, _fmin(n, melt_n))
    return (jnp.where(on, q - melt_q, q), jnp.where(on, n - melt_n, n),
            jnp.where(on, qr + melt_q, qr), jnp.where(on, nr + melt_n, nr))


def _graupel_melting(c, dt, tk, qv, rhocorr, qg, ng, qr, nr):
    """graupel_melting.  Returns (qg, ng, qr, nr)."""
    return _melting_simple(c, "graupel", "melt_g_tune", dt, tk, qv, rhocorr, qg, ng, qr, nr)


def _hail_melting_simple(c, dt, tk, qv, rhocorr, qh, nh, qr, nr):
    """hail_melting_simple (inwp_gscp /= 7).  Returns (qh, nh, qr, nr)."""
    return _melting_simple(c, "hail", "melt_h_tune", dt, tk, qv, rhocorr, qh, nh, qr, nr)


def _evaporation(c, sp, dt, tk, qv, rhocorr, q, n):
    """evaporation of melting snow / graupel / hail (reduce_melting).  Returns (qv, q, n)."""
    on = (q > 0.0) & (tk > c["tmelt"])
    e_d = qv * c["rv"] * tk
    e_sw = _e_ws(c, tk)
    s_sw = e_d / e_sw - 1.0
    g_d = c["four_pi"] / (c["ev_ga"] + c["ev_gb"] / (c["dv0"] * e_sw))
    x = _meanmass(c, q, n, c[f"{sp}_x_min"], c[f"{sp}_x_max"])
    d = _diameter(c, sp, x)
    v = _velocity(c, sp, x) * rhocorr
    f_v = c[f"{sp}_a_f"] + c[f"{sp}_b_f"] * jnp.sqrt(v * d)
    eva_q = g_d * n * c[f"{sp}_c_i"] * d * f_v * s_sw * dt
    eva_q = _fmax(-eva_q, 0.0)
    eva_n = _fmin(eva_q / x, n)
    _branch(f"evaporation.{sp}_active", on)
    _branch(f"evaporation.{sp}_evaporating", on & (eva_q > 0.0))
    _branch(f"evaporation.{sp}_n_cap", on & (eva_q / x > n))
    _branch(f"evaporation.{sp}_q_cap", on & (eva_q > q))
    eva_q = _fmin(eva_q, q)
    return (jnp.where(on, qv + eva_q, qv), jnp.where(on, q - eva_q, q),
            jnp.where(on, n - eva_n, n))


_ICE_KEYS = ("qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh")
_UNSUPPORTED_KEYS = ("nccn", "ninpot", "qgl", "qhl")


def icon_2mom_warm(state: dict, c: dict, dt) -> dict:
    """``two_moment_mcrph`` (NWP inwp_gscp=4 default call) on warm, ice-free columns.

    ``state``: ``tk, qv, qc, qnc, qr, qnr, ninact, rho, pres, dz`` (ncol, nlev) and
    ``hhl, w`` (ncol, nlev+1), ICON-native units, level 0 = ICON's ``ks`` (NWP passes
    ``kstart_moist``): pass the column from ``ks`` down.  Level 0 gets the entry/exit clips,
    density conversions and number limits but no per-level microphysics or sedimentation.  ``c`` =
    :func:`icon_2mom_constants`.  Returns the updated ``tk, qv, qc, qnc, qr, qnr,
    ninact``, ``prec_r`` [kg/m^2/s] (ICON's surface rain rate = the NEW bottom flux F_new) and
    ``rain_flux_now`` [kg/m^2/s] (the explicit bottom flux F_now).  Column water closes as
    dW = -0.5 dt (F_now + F_new), not -dt prec_r (ICON's semi-implicit scheme), with W taken
    after the entry clipping of negative q_r (which, as in ICON, adds water).  Fails (``equinox.error_if``) if any level is at
    or below tmelt or any ice species (``qi, qni, qs, qns, qg, qng, qh, qnh`` keys, when
    given) is non-zero: those cells need the ice processes.  Raises ``ValueError`` for
    inputs that are not float64 or not shaped (ncol, nlev) / (ncol, nlev+1), and for a
    ``dt`` that is not a float64 scalar.  Like ICON, it does not check finiteness, positivity
    of rho/pres/dz/dt, or that ``c`` holds the default values (vote V23).
    """
    extra = sorted(set(state) & set(_UNSUPPORTED_KEYS))
    if extra:
        raise ValueError(f"icon_2mom_warm: {extra} change ICON's execution path (prognostic "
                         "CCN / IN / liquid-on-ice) and are not ported")
    s = {k: jnp.asarray(v) for k, v in state.items()}
    dt = jnp.asarray(dt)
    if s["tk"].ndim != 2 or dt.ndim != 0 or dt.dtype != jnp.float64:
        raise ValueError(f"icon_2mom_warm: tk must be (ncol, nlev) and dt a float64 scalar, got "
                         f"{s['tk'].shape} and {dt.dtype} {dt.shape}")
    full, half = s["tk"].shape, (s["tk"].shape[0], s["tk"].shape[1] + 1)
    for k, v in s.items():
        want = half if k in ("hhl", "w") else full
        if v.shape != want or v.dtype != jnp.float64:
            raise ValueError(f"icon_2mom_warm: {k} must be float64 {want}, got {v.dtype} {v.shape}")
    bad = jnp.any(~(s["tk"] > _TMELT))       # fixed ICON tmelt: a caller's c cannot widen the domain
    for k in _ICE_KEYS:
        if k in s:
            # magnitude bits, not a float compare: XLA CPU flushes subnormals (DAZ), so a
            # subnormal ice value would compare equal to 0; both signed zeros still pass
            mag = jax.lax.bitcast_convert_type(s[k], jnp.int64) & jnp.int64(0x7FFFFFFFFFFFFFFF)  # coeff-ok: IEEE-754 float64 non-sign mask
            bad = bad | jnp.any(mag != 0)
    tk = s["tk"]
    rho, dz, hhl, w = s["rho"], s["dz"], s["hhl"], s["w"]
    ncol, nlev = tk.shape
    qr_in = jnp.where(s["qr"] < 0.0, 0.0, s["qr"])          # driver entry clipping
    rho_r = 1.0 / rho
    hlp = _log(_fmax(rho, c["rho_min"]) / c["rho0"])
    rhocorr = _exp(-c["rho_vel"] * hlp)
    rhocld = _exp(-c["rho_vel_c"] * hlp)
    # prepare_twomoment: densities, rain number limits, zero numbers for q <= 1e-12 (f32)
    qnc = rho * s["qnc"]
    qnr = rho * s["qnr"]
    qv = rho * s["qv"]
    qc = rho * s["qc"]
    qr = rho * qr_in
    ninact = rho * s["ninact"]
    qnr = _fmax(_fmin(qnr, qr / c["r_x_min"]), qr / c["r_x_max"])
    qnc = jnp.where(qc <= c["prep_q_zero"], 0.0, qnc)
    qnr = jnp.where(qr <= c["prep_q_zero"], 0.0, qnr)
    # clouds_twomoment_implicit clipping (density arrays)
    qr = jnp.where(qr < 0.0, 0.0, qr)
    qnr = jnp.where(qnr < 0.0, 0.0, qnr)
    rdzdt = 0.5 * (1.0 / dz) * dt
    # per-level inputs for 0-based k = 1 .. nlev-1 (ICON kts+1 .. kte; level 0 untouched)
    ks = jnp.arange(1, nlev)
    kp1 = jnp.minimum(ks + 1, nlev - 1)
    T = lambda a: a.T   # noqa: E731  (levels leading for lax.scan)
    lev_in = dict(
        tk=T(tk[:, 1:]), pres=T(s["pres"][:, 1:]), rho=T(rho[:, 1:]), rho_r=T(rho_r[:, 1:]),
        rhocorr=T(rhocorr[:, 1:]), rhocld=T(rhocld[:, 1:]), rdzdt=T(rdzdt[:, 1:]),
        qc_kp1=T(qc[:, kp1]), rho_kp1=T(rho[:, kp1]), w_lo=T(w[:, 2:nlev + 1]),
        zh_hi=T(hhl[:, 1:nlev]), zh_lo=T(hhl[:, 2:nlev + 1]),
        is_bottom=jnp.broadcast_to((ks == nlev - 1)[:, None], (nlev - 1, ncol)),
        qv=T(qv[:, 1:]), qc=T(qc[:, 1:]), qnc=T(qnc[:, 1:]), qr=T(qr[:, 1:]), qnr=T(qnr[:, 1:]),
    )
    z = jnp.zeros(ncol, tk.dtype)
    vmin = z + c["vsedi_min"]
    carry0 = dict(q_fnew=z, q_fnow=z, q_vnew=vmin, n_fnew=z, n_fnow=z, n_vnew=vmin)

    def step(cr, lev):
        vn_now, vq_now = _sedi_vel_rain(c, lev["qr"], lev["qnr"], lev["rhocorr"])
        qr_s, qr_sum, qr_impl, q_vnew, q_fnow = _implicit_core(
            lev["qr"], cr["q_vnew"], vq_now, cr["q_fnew"], cr["q_fnow"], lev["rdzdt"])
        nr_s, nr_sum, nr_impl, n_vnew, n_fnow = _implicit_core(
            lev["qnr"], cr["n_vnew"], vn_now, cr["n_fnew"], cr["n_fnow"], lev["rdzdt"])
        qv_old, ql_old = lev["qv"], lev["qc"] + qr_s
        qv1, qc1, nc1, qr1, nr1 = _clouds_twomoment_level(c, dt, lev, lev["qv"], lev["qc"],
                                                          lev["qnc"], qr_s, nr_s)
        tk1 = (lev["tk"] - c["convice"] * lev["rho_r"] * (qv1 - qv_old)
               + c["convliq"] * lev["rho_r"] * (qr1 + qc1 - ql_old))
        qr2, q_fnew, q_vnew = _implicit_time(qr1, qr_sum, qr_impl, q_vnew, vq_now)
        nr2, n_fnew, n_vnew = _implicit_time(nr1, nr_sum, nr_impl, n_vnew, vn_now)
        return (dict(q_fnew=q_fnew, q_fnow=q_fnow, q_vnew=q_vnew, n_fnew=n_fnew,
                     n_fnow=n_fnow, n_vnew=n_vnew),
                dict(tk=tk1, qv=qv1, qc=qc1, qnc=nc1, qr=qr2, qnr=nr2))

    carry, lv = jax.lax.scan(step, carry0, lev_in)

    def cat(top, k):
        return jnp.concatenate([top[:, :1], lv[k].T], axis=1)

    # post_twomoment (multiply by 1/rho) and the driver's final clips / relaxations
    out = dict(tk=cat(tk, "tk"), qv=rho_r * cat(qv, "qv"), qc=rho_r * cat(qc, "qc"),
               qnc=rho_r * cat(qnc, "qnc"), qr=rho_r * cat(qr, "qr"),
               qnr=rho_r * cat(qnr, "qnr"), ninact=rho_r * ninact)
    out["qr"] = jnp.where(out["qr"] < 0.0, 0.0, out["qr"])
    out["qnr"] = jnp.where(out["qnr"] < 0.0, 0.0, out["qnr"])
    out["ninact"] = out["ninact"] - out["ninact"] * c["inv_tau_inact"] * dt   # qi == 0
    out["qnc"] = jnp.where(out["qc"] < c["post_qc_zero"], 0.0, out["qnc"])
    out["prec_r"] = carry["q_fnew"]
    # ICON reports only the new bottom flux; the column loses 0.5*dt*(F_now + F_new)
    out["rain_flux_now"] = carry["q_fnow"]
    # every returned field carries the domain check (equinox drops checks on unused values)
    return {k: eqx.error_if(v, bad, "icon_2mom_warm: a level at or below tmelt or an ice species "
                            "is present; only the stage-1 warm chain is ported") for k, v in out.items()}
