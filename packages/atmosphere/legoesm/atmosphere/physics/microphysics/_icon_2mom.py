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


def icon_2mom_constants() -> dict[str, float]:
    """Every scheme constant the kernel reads.  Passed as a (traced) jit argument in the
    bitwise test: XLA folds ``x / literal`` to ``x * (1/literal)`` (graupel rule R6)."""
    co = icon_2mom_coefficients()
    _, grids, odx = _SK_TABLE
    return dict(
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
    e_sw = c["c1es"] * _exp(c["c3les"] * (tk - c["tmelt"]) / (tk - c["c4les"]))
    s_sw = e_d / e_sw - 1.0
    d_vtp = c["dv_a"] * _exp(c["dv_b"] * _log(tk)) / pres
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
    or below tmelt, any input is non-finite, rho/pres/dz/dt is not positive, or any ice species (``qi, qni, qs, qns, qg, qng, qh, qnh`` keys, when
    given) is non-zero: those cells need the stage-2 ice processes.  Raises ``ValueError`` for
    inputs that are not float64 or not shaped (ncol, nlev) / (ncol, nlev+1), and for a
    ``dt`` that is not a float64 scalar.  ``c`` must equal ``icon_2mom_constants()`` (ICON's
    default configuration; checked at run time, values may be traced).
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
    for k, v in s.items():
        bad = bad | jnp.any(~jnp.isfinite(v))
    for k in ("rho", "pres", "dz"):
        bad = bad | jnp.any(~(s[k] > 0.0))
    for k in _ICE_KEYS:
        if k in s:
            # magnitude bits, not a float compare: XLA CPU flushes subnormals (DAZ), so a
            # subnormal ice value would compare equal to 0; both signed zeros still pass
            mag = jax.lax.bitcast_convert_type(s[k], jnp.int64) & jnp.int64(0x7FFFFFFFFFFFFFFF)  # coeff-ok: IEEE-754 float64 non-sign mask
            bad = bad | jnp.any(mag != 0)
    bad = bad | ~(dt > 0.0) | ~jnp.isfinite(dt)
    # stage 1 = ICON's default configuration only: constants must equal it exactly (traced check,
    # so a NaN or a value selecting an unported branch, e.g. rain_gfak = 0, fails)
    ref = icon_2mom_constants()
    if set(c) != set(ref):
        raise ValueError(f"icon_2mom_warm: constants keys differ from icon_2mom_constants(): "
                         f"{sorted(set(c) ^ set(ref))}")
    for k, v in ref.items():
        ck, rk = jnp.asarray(c[k]), jnp.asarray(v)
        if ck.shape != () or ck.dtype != rk.dtype:      # a float32-rounded threshold compares equal
            raise ValueError(f"icon_2mom_warm: constant {k} must be a {rk.dtype} scalar, "
                             f"got {ck.dtype} {ck.shape}")
        bad = bad | (ck != rk)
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
    return {k: eqx.error_if(v, bad, "icon_2mom_warm: a level at or below tmelt, a non-finite or "
                            "non-positive rho/pres/dz/dt, non-default constants, or an ice species is present; only the "
                            "stage-1 warm chain is ported") for k, v in out.items()}
