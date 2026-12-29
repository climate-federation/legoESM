"""ICON NWP aerosol -> cloud-droplet-number coupling (mo_cpl_aerosol_microphys).

ORACLE.  ICON release-2026.10-public (7de853356c)
``src/atm_phy_schemes/mo_cpl_aerosol_microphys.f90``, compiled with gfortran 10.2 ``-O0
-ffp-contract=off`` (``.physics-validator/icon_oracle/nwp_aerosol_cloud_number_coupling/``).
One function per ICON routine, named ``icon_<routine>`` (vote B2):

* :func:`icon_nccn_lookupcreate_segalkhain_4d`, :func:`icon_nccn_lookupcreate_segalkhain_2d`,
  :func:`icon_lookupcreate_segalkhain`: the Segal & Khain (2006) table of activated number
  (mode radius x log10 width x aerosol number x updraft, 3 x 5 x 8 x 11) and the 2-D cut
  ICON uses with its fixed radius and width;
* :func:`icon_interpol_nccn_segalkhain_4d`, :func:`icon_interpol_nccn_segalkhain_2d`: the
  lookup, log-linear in aerosol number, linear in the other axes;
* :func:`icon_ncn_from_tau_aerosol_speccnconst`: aerosol number from the four Tegen 550 nm
  optical depths with an assumed height profile;
* :func:`icon_specccn_segalkhain_simple`, :func:`icon_specccn_segalkhain_cams`: activated
  number from that profile (fixed 0.25 m/s updraft) or from 11 CAMS mixing ratios;
* :func:`icon_calc_cdnc_from_cloud_num`: the 3-D droplet number from the 2-D ``cloud_num``
  with the stratocumulus (inversion strength) factor;
* :func:`icon_init_cloud_num_cdnc`, :func:`icon_update_cloud_num`,
  :func:`icon_calc_cloud_num_cdnc`: ICON's dispatch on ``icpl_aero_gscp`` /
  ``icpl_aero_conv``.

Not here: ``ice_nucleation_cooper`` / ``_demott`` and
``ncn_from_tau_aerosol_speccnconst_dust`` of the same Fortran file are the ``icon_<routine>``
functions of ``icon_effective_radius.py``; ``specccn_segalkhain`` (with its two contained functions) and
``ncn_from_tau_aerosol`` have no caller in ICON; ``aerosol_prepare_inas_dust`` is ICON-ART
only.  The land / lake floor ``MAX(175e6, cloud_num)`` and the month interpolation of the
optical depths are in ICON's callers, not in this file.

Nothing calls this module: standalone kernels.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5).  ``widths=None`` uses the three widths of
:class:`IconAerosolCloudNumberConfig` (votes C2, C3); ``widths=``
:data:`ICON_AEROSOL_CLOUD_NUMBER_HARD_LIMIT` (all 0) is ICON's form, bitwise on the banked
fixtures with the oracle comparison's exp / log hooks and XLA flags:

* ``limiter_rel_width``: ``MIN(nccn, ncn)`` of the lookup, ``MAX(cloud_num, 10e6)``,
  ``MAX(w, 0.05)``, ``MAX(qnc, 10e6*rho)``, ``MAXVAL`` over the column (the C1 maximum folded
  over the levels), ``MAX(1, MIN(8, ..))`` of the pressure factor, ``MIN(cloud_num, 50e6)``;
* ``positive_part_rel_width``: ``MAX(LOG(ncn), 0)`` and ``MAX(w, 0)`` of the lookup (band = width
  times the table spacing: ln 2 and 0.5 m/s; the LOG is taken of 1 where ``ncn <= 1``, where the
  value and the slope of the smooth form are 0);
* ``comparison_rel_width``: the reset ``nccn < 2e-8``, ``pres(kc_inv)/pres_sfc > 0.925`` and
  ``eis > tune_sc_eis`` (one-sided: 0 up to the threshold, 1 from about 2 % above it).

Exact at every width, because they do not switch with the state or cannot reach the output:
the tables and the cell index / ``r2`` / ``lsigs`` clamps of the continuous interpolation (its
derivative jumps at table nodes, votes C4, C5); ``MAX(ncn_j, 1e-18)`` (any number below 2e-8
activates to 0, vote C9); the two floors after the first one of the CAMS routine (they bind only
by rounding, vote C10); ``pres >= pres(kc_inv)`` (the index test ``k >= kc_inv``, vote C13); the
grid-height tests of the Tegen profile (vote C15); the option dispatch.

KNOWN DIFFERENCES (smooth default vs ICON), as |smooth - ICON| / max |ICON| of the output array,
per fixture column in ``tests/atmosphere/icon_aerosol_cloud_number_smooth_gaps.json`` (measured by
``port/smooth_gaps.py``; the fixtures named ``_bands``, ``_tiny``, ``_floor`` sit inside the bands on
purpose):

1. Inversion gate (``comparison_rel_width``): ICON jumps by ``2 eis / tune_sc_eis`` when ``eis``
   passes ``tune_sc_eis`` or the pressure ratio passes 0.925; the smooth factor rises over the 2 %
   above each threshold.  Up to 0.54 in the columns placed there, 0.10 in the other fixtures with
   ``tune_sc_eis`` = 7; 0 in the fixture with ICON's default ``tune_sc_eis`` = 1000 K.  The reset
   ``nccn < 2e-8`` is worth at most 3.2e-8.
2. Limiters (``limiter_rel_width``): 0.25 % at an exact tie of two operands.  This includes the
   part of the table whose value IS the aerosol number (low number, strong updraft): the smooth
   number is 0.25 % below ICON's there, and equal to it where the lookup exceeds ``ncn`` by over 1.01 %.  At most
   0.48 % in the fixtures not placed in a band; 0.76 % for the column maximum of 12 levels that all sit
   on the floor (1.0 % in the limit of many equal levels: ``cloud_num`` 10.1e6 for ICON's 10e6).
3. ``MAX(LOG(ncn), 0)`` and ``MAX(w, 0)``: at most 0.16 %, for ``ncn`` within 0.7 % above 1 m^-3 and
   updrafts below 5 mm/s (the CAMS and Tegen paths never pass such an updraft).

The smooth forms keep ICON's bounds: activated number <= aerosol number, ``cloud_num`` and ``qnc``
not below 10e6, no negative number.  The smoothed ``MIN(8, ..)`` has no visible gap: it enters as
EXP(1 - 64), below the rounding of the background number.

Bitwise translation (RULES.md in the oracle directory): Fortran evaluation order is kept;
MAX / MIN use the operand order gfortran 10.2 emitted per call site
(``banked/minmax_sites.txt``); EXP / LOG go through the ``_exp`` / ``_log`` hooks that the
oracle comparison swaps for glibc's, also in the table creation; ``**2`` is ``x*x``; the
constants of the kernels come from :func:`icon_aerosol_cloud_number_constants` and the tables
from :func:`icon_lookupcreate_segalkhain`, both to be passed TRACED (jit arguments) so XLA
cannot fold a division by a literal; only the exact values 0, 0.5, 1 and 2 are written
inline.  ICON builds
without ``-fdefault-real-8``, so its unsuffixed literals are single precision: ``pi`` and
``ln 2`` of the Tegen profile and the CAMS species constants are rounded to float32 and
widened; ``LOG10(1.9)`` etc. are the correctly rounded float32 logarithm (folded at compile
time by gfortran).

Conventions (vote B4): arrays ``[ncol, nlev]``, level 0 = model top (ICON ``k = 1``); ``hhl``
and ``w`` are ``[ncol, nlev + 1]`` (interfaces, last = surface); CAMS mixing ratios
``[ncol, nlev, 11]``; ``iv_start`` / ``k_start`` 0-based, ``iv_end`` / ``k_end`` exclusive
(default: whole array); ``kc_inv`` is a 0-based level index (ICON's value minus 1).  Output
buffers are arguments holding the pre-call values, as in the Fortran signatures; a function
returns them with exactly the cells ICON writes replaced (vote B3).  For ICON's INTENT(OUT)
arguments the other cells are undefined in Fortran; keeping the caller's values there is
what gfortran 10.2 -O0 did in the oracle, not an ICON result.  Never-read ICON arguments
(``qc``, ``hhl`` of the CAMS routine, ``kend`` of the dispatchers, ``lacc``) are not in the
signatures.  Inputs outside ICON's own domain are not handled: negative or NaN aerosol,
``rho = 0`` in the CAMS routine, a surface at 12000 m or above; ``kc_inv`` outside the column raises
where its value is known, i.e. not under jit (vote D3).  As in ICON ``cloud_num`` is a number per m^3
on the Tegen path and per kg on the CAMS path.

References: ICON 2026.10 source above; Segal & Khain (2006, JGR 111, D15204); Tegen et al.
(1997, JGR 102, 23895); Bozzo et al. (2020, GMD 13, 1007), Table A1.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

# _TEGEN_PI / _TEGEN_LN2: the unsuffixed literals pi and ln 2 (:1360, :1399), single precision in ICON
from legoesm.atmosphere.physics.microphysics.icon_effective_radius import (
    LN2_F32 as _TEGEN_LN2, PI_F32 as _TEGEN_PI, cube_folded)
from legoesm.atmosphere.physics.microphysics.icon_graupel import (
    IconGraupelConfig, icon_graupel_coefficients)
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches, and_, as_weight, fmax_gf10, fmin_gf10, if_)
from legoesm.core.smooth import positive_part_rel, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON NWP aerosol to cloud-droplet-number coupling (release-2026.10 "
        "mo_cpl_aerosol_microphys): Segal-Khain table and lookup, aerosol number from Tegen "
        "optical depths or CAMS mixing ratios, activated number, 2-D cloud_num and the 3-D "
        "droplet number profile with the stratocumulus factor. Smooth switches by default, "
        "ICON's own at the hard limit."
    ),
    "inputs": {
        "aer_ss/aer_so4/aer_org/aer_dust": "1 (550 nm optical depth)", "hhl": "m",
        "ncn (CAMS)": "kg/kg", "w": "m/s", "rho": "kg/m^3", "pres/pres_sfc": "Pa",
        "eis/tune_sc_eis": "K", "kc_inv": "level index", "cloud_num": "1/m^3 (1/kg from CAMS)",
    },
    "outputs": {"ncn": "1/m^3", "cloud_num": "1/m^3 (1/kg from CAMS)",
                "cdnc/acdnc/qnc": "1/m^3 (1/kg from CAMS)"},
    "sign_convention": "Level 0 = model top; w positive upward. Diagnostic: no prognostic state is changed.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c mo_cpl_aerosol_microphys.f90; Segal & Khain (2006)",
    "idealized_test": (
        "tests/atmosphere/test_icon_aerosol_cloud_number_oracle.py: bitwise vs the compiled "
        "oracle (gfortran 10.2 -O0, ICON's literal kinds) on the banked fixtures at the hard limit "
        "(glibc exp/log hooks, XLA ISA SSE4_2, algsimp off), mutant controls; "
        "tests/atmosphere/test_icon_aerosol_cloud_number_smooth.py: RULE 5 stored gaps, check_grads."
    ),
}

__param_spec__ = {
    "IconAerosolCloudNumberConfig": {
        "scheme_key": "atm.microphysics.IconAerosolCloudNumberConfig",
        "params": {},
        "excluded": {
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (as the other ICON ports)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
        },
    },
}


def _f32(lit) -> float:
    """A Fortran default-REAL (unsuffixed) literal as ICON's build reads it: float32, widened."""
    return float(np.float32(lit))


# --- Segal & Khain table axes (nccn_lookupcreate_segalkhain_4D, :233-238) ---
_SK_R2 = (0.02, 0.03, 0.04)                       # mode radius [um]
_SK_LSIGS = (0.1, 0.2, 0.3, 0.4, 0.5)             # log10 of the geometric width
_SK_NCN = (5.000E+07, 1.000E+08, 2.000E+08, 4.000E+08, 8.000E+08, 1.600E+09, 3.200E+09, 6.400E+09)  # [1/m^3]
_SK_WCB = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)   # updraft [m/s]
_SK_FILE_SHAPE = (3, 11, 5, 8)                    # row order of the block below: r2, w, lsigs; 8 N_CN per row
_SK_FILE_TO_TABLE = (0, 2, 3, 1)                  # -> ltable(r2, lsigs, N_CN, w)
# --- Segal & Khain table values [1/m^3] (:254-648), ICON's spelling and order ---
_SK_LTABLE = (
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    4.2200E+07, 7.0200E+07, 1.1220E+08, 1.7310E+08, 2.6370E+08, 3.9750E+08, 5.9919E+08, 9.0322E+08,
    3.5500E+07, 6.0100E+07, 1.0000E+08, 1.6390E+08, 2.6450E+08, 4.1840E+08, 6.6185E+08, 1.0469E+09,
    3.2600E+07, 5.6300E+07, 9.6700E+07, 1.6390E+08, 2.7200E+08, 4.3850E+08, 7.0692E+08, 1.1396E+09,
    3.0900E+07, 5.4400E+07, 9.4600E+07, 1.6240E+08, 2.7190E+08, 4.3350E+08, 6.9114E+08, 1.1019E+09,
    2.9400E+07, 5.1900E+07, 8.9900E+07, 1.5060E+08, 2.3650E+08, 3.6440E+08, 5.6147E+08, 8.6511E+08,
    5.0000E+07, 9.1500E+07, 1.5870E+08, 2.6440E+08, 4.2310E+08, 6.7250E+08, 1.0182E+09, 1.5416E+09,
    4.4695E+07, 7.7100E+07, 1.3300E+08, 2.2490E+08, 3.7650E+08, 6.1570E+08, 9.7560E+08, 1.5459E+09,
    4.0000E+07, 7.0000E+07, 1.2250E+08, 2.1200E+08, 3.6210E+08, 6.0530E+08, 9.6480E+08, 1.5378E+09,
    3.7196E+07, 6.5800E+07, 1.1640E+08, 2.0400E+08, 3.5060E+08, 5.8440E+08, 9.1430E+08, 1.4304E+09,
    3.5252E+07, 6.2300E+07, 1.1010E+08, 1.9130E+08, 3.2060E+08, 5.0130E+08, 7.6040E+08, 1.1534E+09,
    5.0000E+07, 9.4333E+07, 1.7247E+08, 3.0063E+08, 5.0363E+08, 8.2593E+08, 1.3044E+09, 2.0190E+09,
    4.6463E+07, 8.4358E+07, 1.4740E+08, 2.5460E+08, 4.3330E+08, 7.2427E+08, 1.1768E+09, 1.8780E+09,
    4.3318E+07, 7.6365E+07, 1.3463E+08, 2.3580E+08, 4.0770E+08, 6.9217E+08, 1.1307E+09, 1.8105E+09,
    4.0232E+07, 7.1461E+07, 1.2693E+08, 2.2420E+08, 3.8983E+08, 6.6070E+08, 1.0666E+09, 1.6660E+09,
    3.8124E+07, 6.7543E+07, 1.1967E+08, 2.0983E+08, 3.5803E+08, 5.8013E+08, 8.9917E+08, 1.3466E+09,
    5.0000E+07, 9.7167E+07, 1.8623E+08, 3.3687E+08, 5.8417E+08, 9.7937E+08, 1.5906E+09, 2.4963E+09,
    4.8232E+07, 9.1616E+07, 1.6180E+08, 2.8430E+08, 4.9010E+08, 8.3283E+08, 1.3780E+09, 2.2101E+09,
    4.6636E+07, 8.2729E+07, 1.4677E+08, 2.5960E+08, 4.5330E+08, 7.7903E+08, 1.2967E+09, 2.0831E+09,
    4.3267E+07, 7.7121E+07, 1.3747E+08, 2.4440E+08, 4.2907E+08, 7.3700E+08, 1.2190E+09, 1.9016E+09,
    4.0995E+07, 7.2786E+07, 1.2923E+08, 2.2837E+08, 3.9547E+08, 6.5897E+08, 1.0379E+09, 1.5398E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.7310E+08, 6.6470E+08, 1.1328E+09, 1.8768E+09, 2.9737E+09,
    5.0000E+07, 9.8874E+07, 1.7620E+08, 3.1400E+08, 5.4690E+08, 9.4140E+08, 1.5792E+09, 2.5422E+09,
    4.9954E+07, 8.9094E+07, 1.5890E+08, 2.8340E+08, 4.9890E+08, 8.6590E+08, 1.4626E+09, 2.3558E+09,
    4.6303E+07, 8.2782E+07, 1.4800E+08, 2.6460E+08, 4.6830E+08, 8.1330E+08, 1.3713E+09, 2.1372E+09,
    4.3866E+07, 7.8029E+07, 1.3880E+08, 2.4690E+08, 4.3290E+08, 7.3780E+08, 1.1767E+09, 1.7330E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.7848E+08, 6.8938E+08, 1.1969E+09, 2.0185E+09, 3.2555E+09,
    5.0000E+07, 9.9099E+07, 1.8096E+08, 3.2572E+08, 5.6896E+08, 9.9368E+08, 1.6830E+09, 2.7451E+09,
    4.9963E+07, 9.1275E+07, 1.6469E+08, 2.9424E+08, 5.2046E+08, 9.0842E+08, 1.5479E+09, 2.5260E+09,
    4.7042E+07, 8.5573E+07, 1.5319E+08, 2.7422E+08, 4.8708E+08, 8.5070E+08, 1.4453E+09, 2.2918E+09,
    4.5093E+07, 8.0693E+07, 1.4368E+08, 2.5584E+08, 4.5052E+08, 7.8246E+08, 1.2516E+09, 1.8753E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.8386E+08, 7.1406E+08, 1.2609E+09, 2.1601E+09, 3.5372E+09,
    5.0000E+07, 9.9324E+07, 1.8572E+08, 3.3744E+08, 5.9102E+08, 1.0460E+09, 1.7867E+09, 2.9481E+09,
    4.9973E+07, 9.3456E+07, 1.7048E+08, 3.0508E+08, 5.4202E+08, 9.5094E+08, 1.6332E+09, 2.6962E+09,
    4.7782E+07, 8.8365E+07, 1.5837E+08, 2.8384E+08, 5.0586E+08, 8.8810E+08, 1.5192E+09, 2.4464E+09,
    4.6319E+07, 8.3356E+07, 1.4856E+08, 2.6478E+08, 4.6814E+08, 8.2712E+08, 1.3265E+09, 2.0176E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.8924E+08, 7.3874E+08, 1.3250E+09, 2.3018E+09, 3.8190E+09,
    5.0000E+07, 9.9550E+07, 1.9048E+08, 3.4916E+08, 6.1308E+08, 1.0982E+09, 1.8905E+09, 3.1510E+09,
    4.9982E+07, 9.5638E+07, 1.7628E+08, 3.1592E+08, 5.6358E+08, 9.9346E+08, 1.7184E+09, 2.8665E+09,
    4.8521E+07, 9.1156E+07, 1.6356E+08, 2.9346E+08, 5.2464E+08, 9.2550E+08, 1.5932E+09, 2.6009E+09,
    4.7546E+07, 8.6019E+07, 1.5344E+08, 2.7372E+08, 4.8576E+08, 8.7178E+08, 1.4013E+09, 2.1600E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9462E+08, 7.6342E+08, 1.3890E+09, 2.4434E+09, 4.1007E+09,
    5.0000E+07, 9.9775E+07, 1.9524E+08, 3.6088E+08, 6.3514E+08, 1.1505E+09, 1.9942E+09, 3.3540E+09,
    4.9991E+07, 9.7819E+07, 1.8207E+08, 3.2676E+08, 5.8514E+08, 1.0360E+09, 1.8037E+09, 3.0367E+09,
    4.9261E+07, 9.3948E+07, 1.6874E+08, 3.0308E+08, 5.4342E+08, 9.6290E+08, 1.6671E+09, 2.7555E+09,
    4.8773E+07, 8.8682E+07, 1.5833E+08, 2.8266E+08, 5.0338E+08, 9.1644E+08, 1.4762E+09, 2.3023E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 7.8810E+08, 1.4531E+09, 2.5851E+09, 4.3825E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.7260E+08, 6.5720E+08, 1.2028E+09, 2.0980E+09, 3.5569E+09,
    5.0000E+07, 1.0000E+08, 1.8786E+08, 3.3760E+08, 6.0670E+08, 1.0785E+09, 1.8890E+09, 3.2069E+09,
    5.0000E+07, 9.6739E+07, 1.7393E+08, 3.1270E+08, 5.6220E+08, 1.0003E+09, 1.7411E+09, 2.9101E+09,
    5.0000E+07, 9.1345E+07, 1.6321E+08, 2.9160E+08, 5.2100E+08, 9.6110E+08, 1.5511E+09, 2.4446E+09,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    5.0000E+07, 9.5800E+07, 1.7620E+08, 3.2160E+08, 5.6230E+08, 8.3550E+08, 1.2414E+09, 1.8446E+09,
    4.4700E+07, 8.1400E+07, 1.4450E+08, 2.5150E+08, 4.2270E+08, 6.7780E+08, 1.0869E+09, 1.7428E+09,
    4.0200E+07, 7.2800E+07, 1.2930E+08, 2.2590E+08, 3.7990E+08, 6.0650E+08, 9.6826E+08, 1.5458E+09,
    3.7200E+07, 6.7100E+07, 1.1950E+08, 2.0670E+08, 3.4050E+08, 5.4940E+08, 8.8646E+08, 1.4303E+09,
    3.3600E+07, 5.9000E+07, 9.9400E+07, 1.5030E+08, 2.5180E+08, 4.6600E+08, 8.6241E+08, 1.5960E+09,
    5.0000E+07, 1.0000E+08, 1.9760E+08, 3.5720E+08, 6.8660E+08, 1.1864E+09, 1.8922E+09, 3.0179E+09,
    5.0000E+07, 9.3300E+07, 1.7220E+08, 3.1210E+08, 5.5070E+08, 9.3160E+08, 1.4766E+09, 2.3404E+09,
    4.6256E+07, 8.4400E+07, 1.5400E+08, 2.7630E+08, 4.8560E+08, 8.1120E+08, 1.2717E+09, 1.9936E+09,
    4.2977E+07, 7.7900E+07, 1.4120E+08, 2.5180E+08, 4.3670E+08, 7.0870E+08, 1.1177E+09, 1.7627E+09,
    3.9661E+07, 7.0100E+07, 1.2390E+08, 2.1020E+08, 3.2990E+08, 5.1190E+08, 9.3340E+08, 1.7020E+09,
    5.0000E+07, 1.0000E+08, 1.9840E+08, 3.7147E+08, 7.2320E+08, 1.2989E+09, 2.1886E+09, 3.5484E+09,
    5.0000E+07, 9.5533E+07, 1.8087E+08, 3.3323E+08, 5.9990E+08, 1.0424E+09, 1.7187E+09, 2.7282E+09,
    4.7504E+07, 8.9219E+07, 1.6373E+08, 2.9737E+08, 5.3003E+08, 9.0920E+08, 1.4751E+09, 2.3060E+09,
    4.5318E+07, 8.2723E+07, 1.5057E+08, 2.7130E+08, 4.7763E+08, 7.9970E+08, 1.2823E+09, 1.9937E+09,
    4.3107E+07, 7.9530E+07, 1.3353E+08, 2.1923E+08, 3.7770E+08, 5.9897E+08, 1.0116E+09, 1.7796E+09,
    5.0000E+07, 1.0000E+08, 1.9920E+08, 3.8573E+08, 7.5980E+08, 1.4115E+09, 2.4850E+09, 4.0788E+09,
    5.0000E+07, 9.7767E+07, 1.8953E+08, 3.5437E+08, 6.4910E+08, 1.1533E+09, 1.9607E+09, 3.1159E+09,
    4.8752E+07, 9.4039E+07, 1.7347E+08, 3.1843E+08, 5.7447E+08, 1.0072E+09, 1.6784E+09, 2.6185E+09,
    4.7659E+07, 8.7547E+07, 1.5993E+08, 2.9080E+08, 5.1857E+08, 8.9070E+08, 1.4470E+09, 2.2246E+09,
    4.6554E+07, 8.8960E+07, 1.4317E+08, 2.2827E+08, 4.2550E+08, 6.8603E+08, 1.0897E+09, 1.8573E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 7.9640E+08, 1.5240E+09, 2.7814E+09, 4.6093E+09,
    5.0000E+07, 1.0000E+08, 1.9820E+08, 3.7550E+08, 6.9830E+08, 1.2641E+09, 2.2028E+09, 3.5036E+09,
    5.0000E+07, 9.8858E+07, 1.8320E+08, 3.3950E+08, 6.1890E+08, 1.1052E+09, 1.8818E+09, 2.9309E+09,
    5.0000E+07, 9.2370E+07, 1.6930E+08, 3.1030E+08, 5.5950E+08, 9.8170E+08, 1.6116E+09, 2.4556E+09,
    5.0000E+07, 9.8390E+07, 1.5280E+08, 2.3730E+08, 4.7330E+08, 7.7310E+08, 1.1679E+09, 1.9350E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 7.9712E+08, 1.5392E+09, 2.8548E+09, 4.8450E+09,
    5.0000E+07, 1.0000E+08, 1.9856E+08, 3.8040E+08, 7.1404E+08, 1.3040E+09, 2.2988E+09, 3.7395E+09,
    5.0000E+07, 9.9086E+07, 1.8656E+08, 3.4748E+08, 6.3686E+08, 1.1444E+09, 1.9723E+09, 3.1351E+09,
    5.0000E+07, 9.3896E+07, 1.7376E+08, 3.1870E+08, 5.7716E+08, 1.0200E+09, 1.6992E+09, 2.6276E+09,
    5.0000E+07, 9.8467E+07, 1.5766E+08, 2.5336E+08, 4.9254E+08, 8.1618E+08, 1.2574E+09, 2.0341E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 7.9784E+08, 1.5544E+09, 2.9281E+09, 5.0807E+09,
    5.0000E+07, 1.0000E+08, 1.9892E+08, 3.8530E+08, 7.2978E+08, 1.3440E+09, 2.3947E+09, 3.9754E+09,
    5.0000E+07, 9.9315E+07, 1.8992E+08, 3.5546E+08, 6.5482E+08, 1.1836E+09, 2.0628E+09, 3.3393E+09,
    5.0000E+07, 9.5422E+07, 1.7822E+08, 3.2710E+08, 5.9482E+08, 1.0582E+09, 1.7868E+09, 2.7996E+09,
    5.0000E+07, 9.8544E+07, 1.6253E+08, 2.6942E+08, 5.1178E+08, 8.5926E+08, 1.3470E+09, 2.1331E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 7.9856E+08, 1.5696E+09, 3.0015E+09, 5.3165E+09,
    5.0000E+07, 1.0000E+08, 1.9928E+08, 3.9020E+08, 7.4552E+08, 1.3839E+09, 2.4907E+09, 4.2112E+09,
    5.0000E+07, 9.9543E+07, 1.9328E+08, 3.6344E+08, 6.7278E+08, 1.2229E+09, 2.1533E+09, 3.5434E+09,
    5.0000E+07, 9.6948E+07, 1.8268E+08, 3.3550E+08, 6.1248E+08, 1.0965E+09, 1.8745E+09, 2.9716E+09,
    5.0000E+07, 9.8622E+07, 1.6739E+08, 2.8548E+08, 5.3102E+08, 9.0234E+08, 1.4365E+09, 2.2322E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 7.9928E+08, 1.5848E+09, 3.0748E+09, 5.5522E+09,
    5.0000E+07, 1.0000E+08, 1.9964E+08, 3.9510E+08, 7.6126E+08, 1.4239E+09, 2.5866E+09, 4.4471E+09,
    5.0000E+07, 9.9772E+07, 1.9664E+08, 3.7142E+08, 6.9074E+08, 1.2621E+09, 2.2438E+09, 3.7476E+09,
    5.0000E+07, 9.8474E+07, 1.8714E+08, 3.4390E+08, 6.3014E+08, 1.1347E+09, 1.9621E+09, 3.1436E+09,
    5.0000E+07, 9.8699E+07, 1.7226E+08, 3.0154E+08, 5.5026E+08, 9.4542E+08, 1.5261E+09, 2.3312E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 8.0000E+08, 1.6000E+09, 3.1482E+09, 5.7879E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 7.7700E+08, 1.4638E+09, 2.6826E+09, 4.6830E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.7940E+08, 7.0870E+08, 1.3013E+09, 2.3343E+09, 3.9518E+09,
    5.0000E+07, 1.0000E+08, 1.9160E+08, 3.5230E+08, 6.4780E+08, 1.1730E+09, 2.0497E+09, 3.3156E+09,
    5.0000E+07, 9.8777E+07, 1.7712E+08, 3.1760E+08, 5.6950E+08, 9.8850E+08, 1.6156E+09, 2.4303E+09,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00, 0.0000E+00,
    5.0000E+07, 1.0000E+08, 1.9650E+08, 3.7470E+08, 6.7730E+08, 1.1389E+09, 1.9151E+09, 3.2203E+09,
    4.8400E+07, 9.1900E+07, 1.7060E+08, 3.0690E+08, 5.2920E+08, 8.6240E+08, 1.4054E+09, 2.2903E+09,
    4.4400E+07, 8.2500E+07, 1.5030E+08, 2.6640E+08, 4.4800E+08, 7.4070E+08, 1.2246E+09, 2.0247E+09,
    4.0900E+07, 7.5000E+07, 1.3470E+08, 2.3190E+08, 3.8210E+08, 6.5760E+08, 1.1317E+09, 1.9477E+09,
    3.4700E+07, 5.9300E+07, 9.3500E+07, 1.5680E+08, 3.0190E+08, 6.0380E+08, 1.2076E+09, 2.4152E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9880E+08, 7.7370E+08, 1.4208E+09, 2.4118E+09, 4.0940E+09,
    5.0000E+07, 9.8900E+07, 1.8970E+08, 3.5620E+08, 6.4950E+08, 1.1179E+09, 1.8052E+09, 2.9151E+09,
    4.9138E+07, 9.1800E+07, 1.7150E+08, 3.1490E+08, 5.5900E+08, 9.3280E+08, 1.5016E+09, 2.4172E+09,
    4.6047E+07, 8.4700E+07, 1.5580E+08, 2.8050E+08, 4.8190E+08, 7.7900E+08, 1.3219E+09, 2.2432E+09,
    4.1788E+07, 7.2100E+07, 1.2440E+08, 1.9840E+08, 3.1910E+08, 6.0380E+08, 1.2076E+09, 2.4152E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9920E+08, 7.8247E+08, 1.4797E+09, 2.6319E+09, 4.5273E+09,
    5.0000E+07, 9.9267E+07, 1.9313E+08, 3.6947E+08, 6.8647E+08, 1.2193E+09, 2.0426E+09, 3.2976E+09,
    4.9426E+07, 9.4533E+07, 1.7893E+08, 3.3237E+08, 6.0067E+08, 1.0346E+09, 1.6968E+09, 2.7072E+09,
    4.7365E+07, 8.8925E+07, 1.6413E+08, 2.9890E+08, 5.2500E+08, 8.7477E+08, 1.4524E+09, 2.4222E+09,
    4.4525E+07, 7.7515E+07, 1.3477E+08, 2.2350E+08, 3.6447E+08, 6.3660E+08, 1.2153E+09, 2.4280E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9960E+08, 7.9123E+08, 1.5386E+09, 2.8521E+09, 4.9606E+09,
    5.0000E+07, 9.9633E+07, 1.9657E+08, 3.8273E+08, 7.2343E+08, 1.3207E+09, 2.2800E+09, 3.6802E+09,
    4.9713E+07, 9.7267E+07, 1.8637E+08, 3.4983E+08, 6.4233E+08, 1.1365E+09, 1.8921E+09, 2.9971E+09,
    4.8682E+07, 9.3150E+07, 1.7247E+08, 3.1730E+08, 5.6810E+08, 9.7053E+08, 1.5829E+09, 2.6013E+09,
    4.7263E+07, 8.2931E+07, 1.4513E+08, 2.4860E+08, 4.0983E+08, 6.6940E+08, 1.2230E+09, 2.4409E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 8.0000E+08, 1.5975E+09, 3.0722E+09, 5.3939E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9600E+08, 7.6040E+08, 1.4221E+09, 2.5174E+09, 4.0628E+09,
    5.0000E+07, 1.0000E+08, 1.9380E+08, 3.6730E+08, 6.8400E+08, 1.2383E+09, 2.0873E+09, 3.2871E+09,
    5.0000E+07, 9.7375E+07, 1.8080E+08, 3.3570E+08, 6.1120E+08, 1.0663E+09, 1.7134E+09, 2.7803E+09,
    5.0000E+07, 8.8346E+07, 1.5550E+08, 2.7370E+08, 4.5520E+08, 7.0220E+08, 1.2307E+09, 2.4537E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 8.0000E+08, 1.5980E+09, 3.0978E+09, 5.5639E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9680E+08, 7.6832E+08, 1.4492E+09, 2.6020E+09, 4.2923E+09,
    5.0000E+07, 1.0000E+08, 1.9504E+08, 3.7318E+08, 6.9830E+08, 1.2735E+09, 2.1829E+09, 3.4873E+09,
    5.0000E+07, 9.7900E+07, 1.8456E+08, 3.4294E+08, 6.2754E+08, 1.1054E+09, 1.8084E+09, 2.9165E+09,
    5.0000E+07, 9.0677E+07, 1.6072E+08, 2.8284E+08, 4.7650E+08, 7.5254E+08, 1.2833E+09, 2.4559E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 8.0000E+08, 1.5985E+09, 3.1233E+09, 5.7339E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9760E+08, 7.7624E+08, 1.4762E+09, 2.6866E+09, 4.5217E+09,
    5.0000E+07, 1.0000E+08, 1.9628E+08, 3.7906E+08, 7.1260E+08, 1.3088E+09, 2.2785E+09, 3.6875E+09,
    5.0000E+07, 9.8425E+07, 1.8832E+08, 3.5018E+08, 6.4388E+08, 1.1446E+09, 1.9034E+09, 3.0527E+09,
    5.0000E+07, 9.3007E+07, 1.6595E+08, 2.9198E+08, 4.9780E+08, 8.0288E+08, 1.3360E+09, 2.4581E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 8.0000E+08, 1.5990E+09, 3.1489E+09, 5.9039E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9840E+08, 7.8416E+08, 1.5033E+09, 2.7712E+09, 4.7512E+09,
    5.0000E+07, 1.0000E+08, 1.9752E+08, 3.8494E+08, 7.2690E+08, 1.3440E+09, 2.3741E+09, 3.8877E+09,
    5.0000E+07, 9.8950E+07, 1.9209E+08, 3.5742E+08, 6.6022E+08, 1.1837E+09, 1.9983E+09, 3.1888E+09,
    5.0000E+07, 9.5338E+07, 1.7117E+08, 3.0112E+08, 5.1910E+08, 8.5322E+08, 1.3886E+09, 2.4603E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 8.0000E+08, 1.5995E+09, 3.1744E+09, 6.0739E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9920E+08, 7.9208E+08, 1.5303E+09, 2.8558E+09, 4.9806E+09,
    5.0000E+07, 1.0000E+08, 1.9876E+08, 3.9082E+08, 7.4120E+08, 1.3793E+09, 2.4697E+09, 4.0879E+09,
    5.0000E+07, 9.9475E+07, 1.9585E+08, 3.6466E+08, 6.7656E+08, 1.2229E+09, 2.0933E+09, 3.3250E+09,
    5.0000E+07, 9.7669E+07, 1.7640E+08, 3.1026E+08, 5.4040E+08, 9.0356E+08, 1.4413E+09, 2.4625E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 8.0000E+08, 1.6000E+09, 3.2000E+09, 6.2439E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 4.0000E+08, 8.0000E+08, 1.5574E+09, 2.9404E+09, 5.2101E+09,
    5.0000E+07, 1.0000E+08, 2.0000E+08, 3.9670E+08, 7.5550E+08, 1.4145E+09, 2.5653E+09, 4.2881E+09,
    5.0000E+07, 1.0000E+08, 1.9961E+08, 3.7190E+08, 6.9290E+08, 1.2620E+09, 2.1883E+09, 3.4612E+09,
    5.0000E+07, 1.0000E+08, 1.8162E+08, 3.1940E+08, 5.6170E+08, 9.5390E+08, 1.4939E+09, 2.4647E+09,
)
# --- lookup (interpol_nccn_segalkhain_4D / _2D) and the fixed 2-D cut (:73-75) ---
_SK_EPS = 1.0e-8                                  # floor of the table values before LOG
_SK_RESET_FACTOR = 2.0                            # IF (nccn < 2*eps) nccn = 0
_SK_R2_FIX, _SK_LSIGS_FIX = 0.03, 0.3
# --- specccn_segalkhain_simple (:1206-1207) and _cams (:1090-1093) ---
_SIMPLE_WCB = 0.25                                # assumed cloud-base updraft [m/s]
_CLOUD_NUM_MIN = 10.0e6
_CAMS_WCB_MIN = 0.05
_CAMS_QNC_MIN = 10.0e6
_CAMS_NCN_MIN = 1.0e-18
# CAMS species (:1097-1148; Bozzo et al. 2020, Table A1): soluble fraction, mean particle mass
# [kg], mode radius [um], geometric width.  Unsuffixed literals: single precision in ICON.
_CAMS_SULFRAC = ("1.0", "1.0", "1.0", "0.1", "0.1", "0.1", "0.59", "0.1", "1.0", "0.1", "1.0")
_CAMS_AERMPM = ("8.46885913E-17", "2.99782274E-14", "2.47884339E-12", "5.25552182E-17", "3.92434438E-15",
                "8.59195030E-14", "1.07269582E-17", "1.07269582E-17", "3.35E-18", "3.35E-18", "2.87254232E-18")
_CAMS_R2 = ("0.1992", "0.1992", "0.1992", "0.29", "0.29", "0.29", "0.0212", "0.471", "0.0118", "0.0118",
            "0.0355")
_CAMS_SIGMA = ("1.9", "1.9", "1.9", "2.0", "2.0", "2.0", "2.24", "2.51", "2.0", "2.0", "2.0")
# lsigs = LOG10(1.9) ...: single-precision argument, folded by gfortran at compile time = the
# correctly rounded float32 logarithm (numpy's float32 log10 is 1 ulp off for 2.24 with AVX-512; the double
# log10 rounded to float32 is exact for these four values, checked with 60 decimal digits)
_CAMS_LSIGS = tuple(_f32(math.log10(_f32(v))) for v in _CAMS_SIGMA)
# --- ncn_from_tau_aerosol_speccnconst (:1360-1401; Tegen et al. 1997, Table 1) ---
_TEGEN_THREE, _TEGEN_FOUR, _TEGEN_HALF = 3.0, 4.0, 0.5
_TEGEN_BETA_EXT = dict(dust=1.5e3, org=8.0e3, so4=8.0e3, ss=0.2e3)          # [m^2/kg]
_TEGEN_RHO = dict(dust=3000.0, org=2000.0, so4=2000.0, ss=3000.0)           # [kg/m^3]
_TEGEN_R = dict(dust=1000e-9, org=80e-9, so4=80e-9, ss=500e-9)              # mean mass radius [m]
_TEGEN_SOLUBLE_DUST, _TEGEN_SOLUBLE_ORG = 0.1, 0.9
_TEGEN_ZTRANS, _TEGEN_Z1OE, _TEGEN_ZMAX, _TEGEN_Z12 = 3000.0, 2000.0, 12000.0, 6000.0   # [m]
_TEGEN_RHO_MSL = 1.225                                                      # [kg/m^3]
# --- calc_cdnc_from_cloud_num (:1711-1727) ---
_CDNC_SIGMA_INV = 0.925                           # inversion below this pressure ratio is ignored
_CDNC_WFAC_COEF, _CDNC_WFAC_MAX = 0.8, 8.0
_CDNC_NCN_BG = 50.0e6                             # background number [1/m^3]
# --- option values ICON's namelist documents (mo_nwp_phy_nml.f90:299-316) ---
_ICPL_AERO_GSCP, _ICPL_AERO_CONV = (0, 1, 2, 3), (0, 1)
_N_CAMS = 11                                      # n_camsaermr


_exp = jnp.exp   # hooks: the oracle comparison swaps in glibc exp / log
_log = jnp.log


class IconAerosolCloudNumberConfig(NamedTuple):
    """RULE 5 widths (vote C2; 0 = ICON's hard form, :data:`ICON_AEROSOL_CLOUD_NUMBER_HARD_LIMIT`)."""
    limiter_rel_width: float = 0.01         # MAX / MIN limiters: C1 band width*(|a|+|b|)/2 each side
    positive_part_rel_width: float = 0.01   # MAX(LOG(ncn), 0), MAX(w, 0) of the lookup: width * table spacing
    comparison_rel_width: float = 0.01      # nccn < 2e-8, p_inv/p_sfc > 0.925, eis > tune: width*(|a|+|b|)


ICON_AEROSOL_CLOUD_NUMBER_HARD_LIMIT = dict.fromkeys(IconAerosolCloudNumberConfig._fields, 0.0)


def icon_aerosol_cloud_number_widths(
        config: IconAerosolCloudNumberConfig = IconAerosolCloudNumberConfig()) -> dict[str, float]:
    """The widths of ``config`` (static ``widths=`` argument of the kernels), validated."""
    out = config._asdict()
    for k, v in out.items():
        validate_smoothing_width(f"IconAerosolCloudNumberConfig.{k}", v)
    return out


class _Switches(Switches):
    """:class:`Switches` with gfortran 10.2's MAX / MIN (this port's oracle) at width 0."""

    def min(self, a, b):
        return fmin_gf10(a, b) if self.w["limiter_rel_width"] == 0 else super().min(a, b)

    def max(self, a, b):
        return fmax_gf10(a, b) if self.w["limiter_rel_width"] == 0 else super().max(a, b)


def _sw(widths) -> _Switches:
    """``widths`` None = the smooth defaults (vote C3)."""
    return _Switches(icon_aerosol_cloud_number_widths() if widths is None else widths)


class IconLookup4D(NamedTuple):
    """ICON ``lookupt_4D`` (``n1..n4`` are the array shapes)."""
    x1: jnp.ndarray
    x2: jnp.ndarray
    x3: jnp.ndarray
    x4: jnp.ndarray
    dx1: jnp.ndarray
    dx2: jnp.ndarray
    dx3: jnp.ndarray
    dx4: jnp.ndarray
    odx1: jnp.ndarray
    odx2: jnp.ndarray
    odx3: jnp.ndarray
    odx4: jnp.ndarray
    ltable: jnp.ndarray


class IconLookup2D(NamedTuple):
    """ICON ``lookupt_2D``."""
    x1: jnp.ndarray
    x2: jnp.ndarray
    dx1: jnp.ndarray
    dx2: jnp.ndarray
    odx1: jnp.ndarray
    odx2: jnp.ndarray
    ltable: jnp.ndarray


def icon_aerosol_cloud_number_constants() -> dict:
    """The constants of the kernels (all but the table data and the exact 0, 0.5, 1, 2), as
    Python floats in ICON's folding order; pass it TRACED (a jit argument) so XLA cannot fold
    a division by a literal (vote B15)."""
    z1oe_rho = _TEGEN_Z12 / _TEGEN_LN2
    c = dict(
        sk_eps=_SK_EPS, sk_reset=_SK_RESET_FACTOR * _SK_EPS,
        simple_wcb=_SIMPLE_WCB, cloud_num_min=_CLOUD_NUM_MIN,
        cams_wcb_min=_CAMS_WCB_MIN, cams_qnc_min=_CAMS_QNC_MIN, cams_ncn_min=_CAMS_NCN_MIN,
        cams_sulfrac=[_f32(v) for v in _CAMS_SULFRAC], cams_aermpm=[_f32(v) for v in _CAMS_AERMPM],
        cams_r2=[_f32(v) for v in _CAMS_R2], cams_lsigs=list(_CAMS_LSIGS),
        tegen_c=_TEGEN_THREE / (_TEGEN_FOUR * _TEGEN_PI),
        tegen_sol_dust=_TEGEN_SOLUBLE_DUST, tegen_sol_org=_TEGEN_SOLUBLE_ORG,
        tegen_ztrans=_TEGEN_ZTRANS, tegen_zmax=_TEGEN_ZMAX, tegen_z1oe=_TEGEN_Z1OE,
        tegen_z1oe_rho=z1oe_rho,
        tegen_z1oe_eff=(_TEGEN_Z1OE * z1oe_rho) / (_TEGEN_Z1OE + z1oe_rho),
        tegen_rho_msl=_TEGEN_RHO_MSL,
        cdnc_sigma_inv=_CDNC_SIGMA_INV, cdnc_wfac_coef=_CDNC_WFAC_COEF, cdnc_wfac_max=_CDNC_WFAC_MAX,
        cdnc_ncn_bg=_CDNC_NCN_BG,
        # get_cloud_number (gscp_data.f90:86): the ICON graupel port's value (vote B10)
        cloud_num_const=icon_graupel_coefficients(IconGraupelConfig())["cloud_num"],
    )
    for k in _TEGEN_R:
        c[f"tegen_den_{k}"] = _TEGEN_BETA_EXT[k] * _TEGEN_RHO[k] * cube_folded(_TEGEN_R[k])
    return c


def icon_nccn_lookupcreate_segalkhain_4d() -> IconLookup4D:
    """``nccn_lookupcreate_segalkhain_4D``: axes, spacings and table (``x3 = LOG(N_CN)`` is a
    run-time LOG in ICON)."""
    x = (jnp.asarray(_SK_R2), jnp.asarray(_SK_LSIGS), _log(jnp.asarray(_SK_NCN)), jnp.asarray(_SK_WCB))
    dx = tuple(a[1] - a[0] for a in x)
    odx = tuple(1.0 / d for d in dx)
    ltable = np.array(_SK_LTABLE).reshape(_SK_FILE_SHAPE).transpose(_SK_FILE_TO_TABLE)
    return IconLookup4D(*x, *dx, *odx, jnp.asarray(ltable))


def _floor_index(x):
    """Fortran ``FLOOR(x)`` to a default integer."""
    return jnp.floor(x).astype(jnp.int32)


def _corner(ndim, axis, batch_ndim):
    """Offsets 0 / 1 along corner axis ``axis`` of ``ndim``, broadcast against the batch."""
    return jnp.arange(2).reshape((1,) * axis + (2,) + (1,) * (ndim - 1 - axis + batch_ndim))


def _ln_ncn(sw, ncn, spacing):
    """``MAX(LOG(ncn), 0)``; smooth: positive part over ``width`` table spacings, the LOG taken
    of 1 where ``ncn <= 1`` (value 0 there, finite derivative at ``ncn = 0``; vote C6)."""
    x = _log(sw.safe(ncn, ncn > 1.0))
    return sw.pos(fmax_gf10(x, 0.0), x, spacing)


def _above_table_start(sw, wcb, x0, spacing):
    """``MAX(wcb, x4(1))``; smooth: positive part of ``wcb - x4(1)`` (vote C6)."""
    w = sw.w["positive_part_rel_width"]
    return fmax_gf10(wcb, x0) if w == 0 else x0 + positive_part_rel(wcb - x0, spacing, w)


def _capped_or_zero(c, sw, nccn, ncn):
    """``nccn = MIN(nccn, ncn); IF (nccn < 2*eps) nccn = 0`` (votes C7, C8)."""
    nccn = sw.min(nccn, ncn)
    return if_(sw.cgt(~(nccn < c["sk_reset"]), nccn, c["sk_reset"]), nccn, 0.0)


def icon_interpol_nccn_segalkhain_4d(c, tab: IconLookup4D, r2, lsigs, ncn, wcb, *, widths=None):
    """``interpol_nccn_segalkhain_4D`` (elementwise over broadcast ``r2, lsigs, ncn, wcb``):
    activated number [1/m^3] for mode radius ``r2`` [um], ``lsigs`` = log10 of the width,
    aerosol number ``ncn`` [1/m^3] and updraft ``wcb`` [m/s].  The cell indices and the range
    clamps of ``r2`` / ``lsigs`` stay hard (continuous interpolation; vote C5)."""
    sw = _sw(widths)
    r2, lsigs, ncn, wcb = jnp.broadcast_arrays(*(jnp.asarray(v) for v in (r2, lsigs, ncn, wcb)))
    n1, n2, n3, n4 = tab.ltable.shape
    r2_loc = fmin_gf10(fmax_gf10(r2, tab.x1[0]), tab.x1[n1 - 1])
    iu = jnp.minimum(_floor_index((r2_loc - tab.x1[0]) * tab.odx1) + 1, n1 - 1) - 1
    lsigs_loc = fmin_gf10(fmax_gf10(lsigs, tab.x2[0]), tab.x2[n2 - 1])
    ju = jnp.minimum(_floor_index((lsigs_loc - tab.x2[0]) * tab.odx2) + 1, n2 - 1) - 1
    lncn_loc = _ln_ncn(sw, ncn, tab.dx3)
    ku = jnp.maximum(jnp.minimum(_floor_index((lncn_loc - tab.x3[0]) * tab.odx3) + 1, n3 - 1), 1) - 1
    wcb_loc = _above_table_start(sw, wcb, tab.x4[0], tab.dx4)
    lu = jnp.minimum(_floor_index((wcb_loc - tab.x4[0]) * tab.odx4) + 1, n4 - 1) - 1
    nb = ncn.ndim
    hilf1 = fmax_gf10(c["sk_eps"], tab.ltable[iu + _corner(4, 0, nb), ju + _corner(4, 1, nb),
                                             ku + _corner(4, 2, nb), lu + _corner(4, 3, nb)])
    hilf2 = _exp(_log(hilf1[:, :, 0]) + _log(hilf1[:, :, 1] / hilf1[:, :, 0]) * tab.odx3
                 * (lncn_loc - tab.x3[ku]))
    hilf3 = hilf2[0] + (hilf2[1] - hilf2[0]) * tab.odx1 * (r2_loc - tab.x1[iu])
    hilf4 = hilf3[0] + (hilf3[1] - hilf3[0]) * tab.odx2 * (lsigs_loc - tab.x2[ju])
    nccn = hilf4[0] + (hilf4[1] - hilf4[0]) * tab.odx4 * (wcb_loc - tab.x4[lu])
    return _capped_or_zero(c, sw, nccn, ncn)


def icon_interpol_nccn_segalkhain_2d(c, tab: IconLookup2D, ncn, wcb, *, widths=None):
    """``interpol_nccn_segalkhain_2D`` (elementwise over broadcast ``ncn, wcb``)."""
    sw = _sw(widths)
    ncn, wcb = jnp.broadcast_arrays(jnp.asarray(ncn), jnp.asarray(wcb))
    n1, n2 = tab.ltable.shape
    lncn_loc = _ln_ncn(sw, ncn, tab.dx1)
    ku = jnp.maximum(jnp.minimum(_floor_index((lncn_loc - tab.x1[0]) * tab.odx1) + 1, n1 - 1), 1) - 1
    wcb_loc = _above_table_start(sw, wcb, tab.x2[0], tab.dx2)
    lu = jnp.minimum(_floor_index((wcb_loc - tab.x2[0]) * tab.odx2) + 1, n2 - 1) - 1
    nb = ncn.ndim
    hilf1 = fmax_gf10(c["sk_eps"], tab.ltable[ku + _corner(2, 0, nb), lu + _corner(2, 1, nb)])
    hilf2 = _exp(_log(hilf1[0]) + _log(hilf1[1] / hilf1[0]) * tab.odx1 * (lncn_loc - tab.x1[ku]))
    nccn = hilf2[0] + (hilf2[1] - hilf2[0]) * tab.odx2 * (wcb_loc - tab.x2[lu])
    return _capped_or_zero(c, sw, nccn, ncn)


def icon_nccn_lookupcreate_segalkhain_2d(c, tab4: IconLookup4D, lsigs, r2) -> IconLookup2D:
    """``nccn_lookupcreate_segalkhain_2D``: the (N_CN, w) table at one ``(lsigs, r2)``.  Constant
    data, not state: always ICON's hard lookup (vote C4)."""
    ltable = icon_interpol_nccn_segalkhain_4d(c, tab4, r2, lsigs, _exp(tab4.x3)[:, None], tab4.x4[None, :],
                                              widths=ICON_AEROSOL_CLOUD_NUMBER_HARD_LIMIT)
    return IconLookup2D(tab4.x3, tab4.x4, tab4.dx3, tab4.dx4, tab4.odx3, tab4.odx4, ltable)


def icon_lookupcreate_segalkhain(c) -> tuple[IconLookup4D, IconLookup2D]:
    """``lookupcreate_segalkhain``: ICON's two module tables (``r2_lsigs_are_fixed`` is a
    PARAMETER ``.TRUE.``)."""
    tab4 = icon_nccn_lookupcreate_segalkhain_4d()
    return tab4, icon_nccn_lookupcreate_segalkhain_2d(c, tab4, _SK_LSIGS_FIX, _SK_R2_FIX)


def icon_ncn_from_tau_aerosol_speccnconst(c, hhl, aer_ss, aer_so4, aer_org, aer_dust, ncn, *,
                                          iv_start: int = 0, iv_end: int | None = None,
                                          k_start: int = 0, k_end: int | None = None):
    """``ncn_from_tau_aerosol_speccnconst``: aerosol number [1/m^3] at layer mid-heights from
    the Tegen optical depths; ``ncn`` is the pre-call buffer ``[ncol, nlev]``.  Linear in the
    optical depths; its MAX and IF compare grid heights only and are exact (vote C15)."""
    hsfc = hhl[:, -1]
    nscale = c["tegen_c"] * (aer_dust / c["tegen_den_dust"] * c["tegen_sol_dust"]
                             + aer_org / c["tegen_den_org"] * c["tegen_sol_org"]
                             + aer_so4 / c["tegen_den_so4"]
                             + aer_ss / c["tegen_den_ss"])
    z0 = fmax_gf10(c["tegen_ztrans"], hsfc)
    rho_air_0 = c["tegen_rho_msl"] * _exp(-z0 / c["tegen_z1oe_rho"])
    nscale = nscale / (rho_air_0 * (c["tegen_z1oe_rho"] * (_exp((z0 - hsfc) / c["tegen_z1oe_rho"]) - 1.0)
                                    + c["tegen_z1oe_eff"]
                                    * (1.0 - _exp((z0 - c["tegen_zmax"]) / c["tegen_z1oe_eff"]))))
    sl = (slice(iv_start, iv_end), slice(k_start, k_end))
    z = (_TEGEN_HALF * (hhl[:, :-1] + hhl[:, 1:]))[sl]
    z0, nscale = z0[sl[0], None], nscale[sl[0], None]
    val = jnp.where(z <= z0, nscale * c["tegen_rho_msl"] * _exp(-z / c["tegen_z1oe_rho"]),
                    nscale * _exp((z0 - z) / c["tegen_z1oe"] - z / c["tegen_z1oe_rho"]) * c["tegen_rho_msl"])
    return jnp.asarray(ncn).at[sl].set(val)


def icon_specccn_segalkhain_simple(c, tab2: IconLookup2D, ncn, cloud_num, *,
                                   iv_start: int = 0, iv_end: int | None = None, widths=None):
    """``specccn_segalkhain_simple``: activated number from the 2-D table at the fixed
    0.25 m/s updraft, floored; ``cloud_num`` is the pre-call buffer ``[ncol]``."""
    sl = slice(iv_start, iv_end)
    sw = _sw(widths)
    val = icon_interpol_nccn_segalkhain_2d(c, tab2, ncn[sl], c["simple_wcb"], widths=widths)
    return jnp.asarray(cloud_num).at[sl].set(sw.max(c["cloud_num_min"], val))


def _column_max(sw, q):
    """``MAXVAL(q(i,:))``; smooth: the C1 maximum folded over the levels from the top (vote C11),
    never below the maximum and at most ``(2 + w)/(2 - w)`` times it (1.01005 at w = 0.01)."""
    if sw.w["limiter_rel_width"] == 0:
        return jnp.max(q, axis=1)
    return jax.lax.scan(lambda m, q_k: (sw.max(m, q_k), None), q[:, 0], jnp.moveaxis(q[:, 1:], 1, 0))[0]


def icon_specccn_segalkhain_cams(c, tab4: IconLookup4D, ncn, w, rho, cloud_num, *,
                                 iv_start: int = 0, iv_end: int | None = None, k_end: int | None = None,
                                 widths=None):
    """``specccn_segalkhain_cams``: droplet number ``qnc`` [1/kg] (every cell is written:
    the floor outside the column / level range) and its column maximum ``cloud_num``
    (pre-call buffer ``[ncol]``) from the 11 CAMS mixing ratios ``ncn`` [kg/kg].  ``w`` is the
    interface array; ICON reads the UPPER interface of each layer."""
    sw = _sw(widths)
    nlev = rho.shape[1]
    sl = (slice(iv_start, iv_end), slice(0, k_end))
    rho_s = rho[sl]
    wcb = sw.max(c["cams_wcb_min"], w[:, :nlev][sl])
    acc = jnp.zeros_like(rho_s)
    for j in range(_N_CAMS):
        ncn_j = ncn[:, :, j][sl] * c["cams_sulfrac"][j] * rho_s / c["cams_aermpm"][j]
        ncn_j = fmax_gf10(c["cams_ncn_min"], ncn_j)     # hard: any ncn_j < 2e-8 activates to 0 (vote C9)
        acc = acc + icon_interpol_nccn_segalkhain_4d(c, tab4, c["cams_r2"][j], c["cams_lsigs"][j], ncn_j, wcb,
                                                     widths=widths)
    qnc = jnp.zeros_like(rho).at[sl].set(acc)
    qnc = sw.max(qnc, c["cams_qnc_min"] * rho)
    # the next two floors bind only by rounding after the first one: hard (vote C10)
    qnc = fmax_gf10(c["cams_qnc_min"], qnc / rho)
    col = fmax_gf10(_column_max(sw, qnc), c["cloud_num_min"])
    return qnc, jnp.asarray(cloud_num).at[sl[0]].set(col[sl[0]])


def _check_level_index(kc_inv, nlev):
    """``kc_inv`` must be a level of the column; checked only where the value is known (vote D3)."""
    if not isinstance(kc_inv, jax.core.Tracer):
        k = np.asarray(kc_inv)
        if ((k < 0) | (k >= nlev)).any():
            raise ValueError(f"ICON aerosol / cloud-number coupling: kc_inv outside 0..{nlev - 1} (0-based level)")


def icon_calc_cdnc_from_cloud_num(c, pres_sfc, pres, acdnc, cloud_num, kc_inv, eis, tune_sc_eis, *,
                                  iv_start: int = 0, iv_end: int | None = None, widths=None):
    """``calc_cdnc_from_cloud_num``: the droplet number profile from ``cloud_num``; below an
    inversion (level ``kc_inv``, 0-based) with ``eis > tune_sc_eis`` it is scaled by
    ``2 eis / tune_sc_eis``.  ``acdnc`` is the pre-call buffer ``[ncol, nlev]``.

    ICON picks ``pinv = MERGE(p(kc_inv), pres_sfc, gate)`` and scales where ``pres >= pinv``; here
    the gate (a 0/1 value, smooth: a weight) blends the two comparisons, the same thing at
    width 0 (vote C12).  The comparisons stay exact (vote C13).  PRECONDITION of the derivative: the
    full-level pressures increase strictly downward and stay below ``pres_sfc``, as in every ICON
    column; then they are the index test ``k >= kc_inv`` and "never", whatever the state.  A level AT
    ``pres_sfc`` is scaled even with the gate closed, in ICON and here."""
    sw = _sw(widths)
    sl = slice(iv_start, iv_end)
    pres_sfc, pres, cloud_num, kc_inv, eis = (v[sl] for v in (pres_sfc, pres, cloud_num, kc_inv, eis))
    nlev = pres.shape[1]
    _check_level_index(kc_inv, nlev)
    p_inv = jnp.take_along_axis(pres, kc_inv[:, None], axis=1)[:, 0]
    ratio = p_inv / pres_sfc
    gate = and_(kc_inv < nlev - 1, sw.cgt(ratio > c["cdnc_sigma_inv"], ratio, c["cdnc_sigma_inv"]),
                sw.cgt(eis > tune_sc_eis, eis, tune_sc_eis))
    below = if_(gate[:, None], as_weight(pres >= p_inv[:, None], pres.dtype),
                as_weight(pres >= pres_sfc[:, None], pres.dtype))
    wfac = sw.max(1.0, sw.min(c["cdnc_wfac_max"], c["cdnc_wfac_coef"] * pres_sfc[:, None] / pres))
    wfac = wfac * wfac
    cn = cloud_num[:, None]
    ncn_bg = sw.min(c["cdnc_ncn_bg"], cn)
    wfac_stratus = if_(below, 2.0 * eis[:, None] / tune_sc_eis, 1.0)
    return jnp.asarray(acdnc).at[sl].set(ncn_bg + (cn - ncn_bg) * wfac_stratus * _exp(1.0 - wfac))


def _check_option(name, value, allowed):
    if value not in allowed:
        raise ValueError(f"ICON aerosol / cloud-number coupling: {name} {value!r} not in {allowed}")


def icon_update_cloud_num(c, tab2: IconLookup2D, hhl, aer_ss, aer_so4, aer_org, aer_dust, cloud_num, *,
                          iv_start: int = 0, iv_end: int | None = None, widths=None):
    """``update_cloud_num``: ``cloud_num`` from the Tegen optical depths (aerosol number of
    the lowest layer, then the simple activation)."""
    nlev = hhl.shape[1] - 1
    ncn = icon_ncn_from_tau_aerosol_speccnconst(c, hhl, aer_ss, aer_so4, aer_org, aer_dust,
                                                jnp.zeros_like(hhl[:, 1:]), iv_start=iv_start,
                                                iv_end=iv_end, k_start=nlev - 1)
    return icon_specccn_segalkhain_simple(c, tab2, ncn[:, nlev - 1], cloud_num, iv_start=iv_start,
                                          iv_end=iv_end, widths=widths)


def icon_init_cloud_num_cdnc(c, tables, icpl_aero_gscp: int, icpl_aero_conv: int, w, rho, hhl, cdnc,
                             cloud_num, *, ncn=None, aer_ss=None, aer_so4=None, aer_org=None,
                             aer_dust=None, iv_start: int = 0, iv_end: int | None = None, widths=None):
    """``init_cloud_num_cdnc``: ``(cdnc, cloud_num)`` at model start.  ``tables`` =
    :func:`icon_lookupcreate_segalkhain`.  Static dispatch as in ICON: the Tegen arm writes
    ``cloud_num`` only, the CAMS arm both, the constant arm ``cloud_num`` in every column;
    ``icpl_aero_gscp = 3`` writes nothing.  Values outside ICON's documented options raise
    (vote B9)."""
    _check_option("icpl_aero_gscp", icpl_aero_gscp, _ICPL_AERO_GSCP)
    _check_option("icpl_aero_conv", icpl_aero_conv, _ICPL_AERO_CONV)
    tab4, tab2 = tables
    if icpl_aero_gscp == 1 or (icpl_aero_gscp == 0 and icpl_aero_conv == 1):
        cloud_num = icon_update_cloud_num(c, tab2, hhl, aer_ss, aer_so4, aer_org, aer_dust, cloud_num,
                                          iv_start=iv_start, iv_end=iv_end, widths=widths)
    elif icpl_aero_gscp == 2:
        cdnc, cloud_num = icon_specccn_segalkhain_cams(c, tab4, ncn, w, rho, cloud_num,
                                                       iv_start=iv_start, iv_end=iv_end, widths=widths)
    elif icpl_aero_gscp == 0 and icpl_aero_conv == 0:
        cloud_num = jnp.full_like(cloud_num, c["cloud_num_const"])
    return cdnc, cloud_num


def icon_calc_cloud_num_cdnc(c, tables, icpl_aero_gscp: int, pres_sfc, pres, w, rho, kc_inv, eis,
                             tune_sc_eis, cdnc, cloud_num, *, ncn=None, iv_start: int = 0,
                             iv_end: int | None = None, widths=None):
    """``calc_cloud_num_cdnc``: ``(cdnc, cloud_num)`` during the run; ``icpl_aero_gscp`` 1 =
    profile from ``cloud_num``, 2 = CAMS activation, 0 and 3 write nothing."""
    _check_option("icpl_aero_gscp", icpl_aero_gscp, _ICPL_AERO_GSCP)
    if icpl_aero_gscp == 1:
        cdnc = icon_calc_cdnc_from_cloud_num(c, pres_sfc, pres, cdnc, cloud_num, kc_inv, eis, tune_sc_eis,
                                             iv_start=iv_start, iv_end=iv_end, widths=widths)
    elif icpl_aero_gscp == 2:
        cdnc, cloud_num = icon_specccn_segalkhain_cams(c, tables[0], ncn, w, rho, cloud_num,
                                                       iv_start=iv_start, iv_end=iv_end, widths=widths)
    return cdnc, cloud_num
