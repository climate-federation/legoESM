"""ICON NWP one-moment graupel microphysics -- hard-form ForTress port.

Oracle: ICON ``release-2026.10-public`` (commit 7de853356c)
``src/physics_granules/microphys_1mom/gscp_graupel.f90`` (``graupel``, as
called through ``microphysics_1mom_schemes.f90::graupel_run``), its
coefficients ``gscp_data.f90::gscp_set_coefficients`` (``igscp = 2`` only),
the saturation-pressure coefficients ``mo_granules_phys.f90::
init_satpres_coeffs`` and the latent heats of ``mo_thdyn_functions.f90``.
Compiled oracle, fixtures and the translation-rule table:
``.physics-validator/icon_oracle/graupel_1mom/`` (``port/RULES.md``).

With ``widths=ICON_GRAUPEL_HARD_LIMIT`` this is the HARD form: every IF of the
Fortran is a ``jnp.where`` on the same condition, every MIN/MAX keeps gfortran
8's operand order and NaN rule, every expression keeps the Fortran evaluation
order.  It is jit-able, ``vmap``-ped over columns and ``lax.scan``-ned over
levels (top to bottom, the order the Fortran k-loop runs; sedimentation couples
level k to k-1 through the carried fluxes and fall speeds, and reads the
not-yet-updated k+1 input).

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5; votes D11-D29 in ``port/RULES.md``):
``icon_graupel_widths(IconGraupelConfig())``.  Every switch on traced state goes
through one of five width fields; width 0 emits the literal hard expression.

* ``presence_width`` (1e-9): ``q > floor`` tests (floors zqmin = 1e-15,
  qc_sb_min, qv_nuc_min, qs_dep_min, qc0, 0) incl. the flux / fall-speed
  zeroing -- one-sided C1 step, exactly 0 at ``q <= floor``, exactly 1 from
  ``floor + width``, the same absolute band in the tested quantity's units (as
  ICON reuses zqmin for contents and fluxes): kg/kg for mixing ratios, kg/m^3
  for the partial densities q*rho, kg/m^2/s for the sedimentation fluxes.
  Renamed from ``presence_width_kg_kg`` (vote V39: the old suffix named one unit
  of three).  User decision 2026-12-15, form /
  value / name vote V28: the former band ``0.01 max(floor, zqmin)`` (1e-17 at
  zqmin) gave gradients ~1.5e17 inside it and 0 below, a training cliff;
* ``temperature_width_K`` (0.1 K): T > zthn, T <= t0 (cold/warm), T >= t0
  (shedding), T < ztrfrz, T < zthet, T <= t_hetnuc, the melting threshold, and
  the [-40, 0] C clamp of the snow N0 (C1 min/max of band 0.1 K);
* ``limiter_rel_width`` (0.01): every MIN/MAX between two quantities (C1,
  exact outside ``|a - b| < width (|a| + |b|) / 2``);
* ``positive_part_rel_width`` (0.01): ``MAX(0, x)`` clips, band ``width`` times
  the sum of the magnitudes of the terms of ``x`` (never above ``max(x, 0)``);
* ``comparison_rel_width`` (0.01): ``qv > qsat_ice``, ``qv + qc <= qsat_w``
  (ramp on the subsaturated side), the cloud-top test, ``qr > 0.1 qc``, sign
  tests of deposition rates (scale = prefactor x (|qv| + |qsat_ice|)), the
  rate-sum tests and ICON's "first level holding the species" fall-speed carry
  (``carry == 0``, scale = local fall speed).

AND = product, OR = 1 - (1-a)(1-b), IF = blend exact at weight 0 and 1.
Differentiable mode (any width > 0) also: log/division arguments replaced by
1 where the weight multiplying them is exactly 0 (and for zero droplet number /
nuclei, forward-identical); the warm-cloud and cold-ice rate limiters and the
two sublimation floors apply everywhere (the oracle gates them by IFs whose
limited rates are 0 outside the gate: same hard form; a fractional gate leaked
unlimited autoconversion, measured qr = 614 kg/kg); homogeneous freezing joins
the cloud-water limiter (hard form: zcorr = 1 where the oracle freezes); the
snow-deposition cap is ``MIN(ssdep, MAX(cap, 0))`` unconditionally (equal to
ICON's IF form, never above the cap; vote V11); the rain-N0 multiplier
``MIN(1, MAX(f, x))`` is evaluated as the identical ``MAX(f, MIN(1, x))``
with 1 where f >= 1 (config-only branch, hard; votes V13, V13r), written as
``1 - MIN(1 - f, 1 - MIN(1, x))`` so the smooth form never exceeds 1 and stays
C1 (votes V23, V29); the
``MAX(0, .)`` clips of the updated mixing ratios return ``x`` itself where their
band is empty (``x == 0`` exactly: value 0, derivative 1; vote V14), and the
second ``MAX(0, .)`` of qr, qs, qi, qg passes ``q == 0`` through likewise, and
the sedimentation limiter ``MIN(zpk, zza)`` of rain, snow and ice keeps its
first operand at the ``0 == 0`` tie (gfortran's rule; vote V19).  These are
active with the width field whose smoothing causes the defect
(comparison, limiter, positive part; vote V18), so the other fields' one-field
gap measurements keep their graph.  Weights follow the Fortran IF nesting: the
snow/graupel deposition of the cold, melting and evaporating branches
(vote V21) and riming vs shedding inside the warm-cloud gate (vote V22); hard
gates combined with smooth weights take the weights' dtype (float32 state under
x64; vote V20).  The ``ddt_tend_q*`` MAX stays hard (updated q >= 0, so the
second operand never loses); with positive-part smoothing its operands are
swapped so the ``q_in == q_out == 0`` tie takes the state branch's derivative
(forward identical up to the sign of zero; vote V24).

KNOWN DIFFERENCE (smooth default vs ICON; ICON = width 0, bitwise, see below).
Gap per fixture column = max over the 20 OUT/INOUT arrays of max_k |soft - hard|
over the fixture-wide max |hard| of that array, 13 synthetic fixtures, x64,
stored per column in ``tests/.../icon_graupel_smooth_gaps.json`` (measured job
11733356, commit 7b10b72d46; re-measured job 11742339, commit 1b13f6b379, after
votes V21/V22: 14 entries changed, all column 228 of each fixture (plus dt180
column 141 at rel 3e-5 of its value), temperature and all-default sets, e.g. base column 228
6.5e-5 -> 3.7e-6; re-measured job 11744553, commit 76d85fba03, after the
absolute presence band (V28) and the C1 rain-N0 multiplier (V29): presence set
3772 of 3844 entries changed (non-zero columns 943 -> 3844), all-default 1208
of 3896 (pooled median 2.8e-4 -> 3.3e-4, maxima unchanged), limiter 7 entries
of var_rain_n0 (e.g. column 248 1.66e-5 -> 3.36e-5), every other set 0):

* all fields at default (the production setting): every column differs; max
  0.58 (base), 0.58-0.64 over the fixtures (0.64 dt180), median of the pooled
  column gaps 3.3e-4.  Temperature smoothing alone gives the same 0.5804 on
  base, from the cold/warm switch at t0 (site bisection): inside 0.1 K above
  273.15 K ice and warm processes both act and one cell's qc tendency changes
  by 58 % of the array maximum;
* one field at default, the others hard (base / worst fixture): presence
  0.11 / 0.38 (dt180; base median 3.4e-7: cells whose species lie inside the
  1e-9 kg/kg band count as partly absent), temperature 0.58 / 0.60, limiter 0.45 / 0.68, positive part
  1.3e-2 / 2.4e-2, comparison 3.8e-4 / 2.3e-2.  The limiter's 0.45: at a
  homogeneous-freezing tie (all rain freezes, zsrsum = zsrmax) the smooth MAX
  leaves 0.25 % of the rain liquid, which then flips the still-hard
  first-fall-speed switch one level down (probe, base column 152).
* invariants the smoothing breaks inside the bands: rates near a limiter tie
  consume slightly less than all of the available mass (0.25 % at an exact
  tie); the smooth ``MAX(0, x)`` shaves residuals below ``width x scale``
  (water lost, as the oracle's clip creates water); ``>=`` gates are false at
  exact equality.  Gradients through presence ramps
  scale like 1.5/1e-9 inside them (base fixture, all-default: max |dL/dq| 2e6-3e7
  per kg/kg per species vs up to 1.2e11 with the former band, L = sum of the
  per-array-normalised outputs; job 11744450 vs 11744448).
* zero droplet number: guarded only where autoconversion is gated off (where it
  is on, the oracle's inf is kept): with qnc = 0 in 30 base columns the oracle
  itself returns non-finite t in 76 cells, the hard port the same NaN mask, the
  default additionally non-finite qc/qr there (job 11739002); not valid ICON
  input.  Zero/negative nuclei: the oracle's ice mass (zmimax or zmi0) with zero
  gradient.  Tiny positive nuclei (zninc <= 1e-160, x64) give a non-finite
  derivative with respect to zninc only (state gradients finite; job 11739002,
  vote V16: recorded, physical zninc ~ 1e2-1e6 m-3).  No fixture holds these
  (UNCOVERED).
  Likewise the ``qc/(qc + qr)`` of the autoconversion and the cloud-water
  limiter's quotient are evaluated only where their rates can be non-zero
  (forward identical): without that, ``qc + qr < 1e-154`` (the real ICON input
  holds 11 such cells) gave non-finite gradients in 483 cells (job 11737005).
* the ``MAX(0, x)`` clips of the updated mixing ratios and the sedimentation
  limiter's ``0 == 0`` tie: at a species-free level the derivative of the
  output with respect to the input is the right-hand one, not 0 (votes V14,
  V19; before them, on the real ICON input, e.g. 4248 of 4248 zero-graupel
  cells had d qg_out / d qg_in = 0, job 11739002; after, none of the zero cells
  of any species, job 11741028).
* the cloud-water limiter's ``zcorr = 1`` where homogeneous freezing acts holds
  in the hard form; with limiter smoothing that tie gives ``1/(1 + width/4)``;
  the ``qv + qc <= qsat_w`` gate (rain evaporation, and the rain freezing it
  gates) is false at exact water saturation (vote V12: kept, ramp on the
  subsaturated side; 0 exact-equality cells, 2-5 fractional cells per fixture).

Bitwise status (x64; measured on the banked fixtures, see ``port/RULES.md``):

* with glibc ``exp`` injected through the ``_exp`` hook and
  ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``
  the port is compared bitwise with the oracle (test
  ``test_icon_graupel_oracle_bitwise``);
* KNOWN DIFFERENCE on the default path: XLA's CPU ``exp`` is not glibc's (1
  ulp on ~14 % of arguments), XLA contracts ``a*b+c`` into FMA unless the ISA
  is capped, and XLA's algebraic simplifier reassociates nested quotients
  (``A/(B/C) -> (A*C)/B``, e.g. ``zqrk/zdtdh``), so the default path differs
  from the oracle at round-off level (amplified by the scheme's thresholds);
  the measured per-fixture gap is banked in ``port/default_path_gap.json``;
* KNOWN DIFFERENCE on every XLA CPU path: XLA executes with flush-to-zero and
  denormals-are-zero (no flag disables it; ``port/xla_denormal_probe.py``), so
  subnormal inputs and intermediates become 0 where the oracle keeps them.
  The 13 synthetic fixtures contain no subnormals and are bitwise; the real
  ICON input (``icon_input_graupel_2``) differs only in cells holding
  subnormal mixing ratios (absolute differences below 1e-300 in the state,
  see ``port/RULES.md`` R16).

Conventions of the port (votes in ``port/RULES.md``):

* arrays are ``[ncol, nlev]`` with level 0 = model top (ICON's ``k = 1``);
  ``iv_start``/``k_start`` are 0-based, ``iv_end`` exclusive (Python slices);
  an empty column range is a no-op (ICON ``ivstart > ivend``); an empty level
  range zeroes the active columns' ``pr*_gsp`` only (ICON ``kstart > ke``,
  compiled oracle job 11739002);
* the call mirrors ``graupel_run``: every INOUT/OUT array is an input and the
  updated set is returned; cells outside the computed range (and the
  ``ddt_tend_*`` arrays when not diagnosed) come back unchanged;
* ``idbg`` (log messages only) is not ported;
* coefficients are host-side Python floats (:func:`icon_graupel_coefficients`)
  passed to the kernel as a traced pytree; non-exact constants must stay
  traced, because XLA rewrites ``x / literal`` into ``x * (1/literal)``.

References: Doms et al. (2011), COSMO documentation part II; Seifert and
Beheng (2001); Field et al. (2005); Forbes and Ahlgrimm (2014).
"""
from __future__ import annotations

import ctypes
import ctypes.util
import math
from operator import truediv
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.smooth import smooth_max_c1, smooth_min_c1, validate_smoothing_width
from legoesm.atmosphere.physics.microphysics.icon_switches import (  # noqa: F401  (moved here, names kept)
    SWITCH_WIDTH_FIELDS, Switches as _Switches, and_ as _and, as_weight as _wt, fmax as _fmax,
    fmin as _fmin, if_ as _w, is_bool as _is_bool, nonzero as _on, not_ as _not, or_ as _or,
    switch_widths, weight_dtype as _fdt, min_tie_first as _min_tie_first, clip_q as _clip_q, qsat_rho)
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState, MicrophysicsOutput

__physics_contract__ = {
    "summary": (
        "ICON NWP one-moment graupel scheme (gscp_graupel, release-2026.10): "
        "nucleation, autoconversion/accretion (SB2001), riming, aggregation, "
        "deposition/sublimation, melting, freezing, rain evaporation and "
        "implicit sedimentation of rain, snow, graupel and cloud ice."
    ),
    "inputs": {
        "dz": "m", "t": "K", "p": "Pa", "rho": "kg/m^3",
        "qv/qc/qi/qr/qs/qg": "kg/kg (specific)", "qnc/qnc3d": "1/kg",
        "zninc": "1/m^3", "zdt": "s",
    },
    "outputs": {
        "t": "K", "qv/qc/qi/qr/qs/qg": "kg/kg (updated state)",
        "prr_gsp/prs_gsp/pri_gsp/prg_gsp": "kg/m^2/s (surface, + down)",
        "qrsflux": "kg/m^2/s", "ddt_tend_t": "K/s", "ddt_tend_q*": "1/s",
    },
    "sign_convention": (
        "Level 0 = model top, last level = surface. Latent heating "
        "dT = dt/c * (Lv*(dqc+dqr) + Ls*(dqi+dqs+dqg)) with c = cv or cp "
        "(l_cv): condensation/deposition warm. Precipitation fluxes positive "
        "downward. The final MAX(0, .) clips on every species are the "
        "oracle's and are not compensated, so water is not exactly conserved."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c gscp_graupel.f90, "
        "gscp_data.f90; Doms et al. (2011) COSMO docs part II"
    ),
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_icon_graupel.py -- bitwise vs "
        "the compiled oracle (gfortran -O0) on the 13 banked synthetic fixture "
        "variants at the hard limit with glibc exp injected and the XLA ISA "
        "capped at SSE4_2; test_icon_graupel_smooth.py -- RULE 5 gaps, "
        "check_grads, end-to-end FD gradient, eager/jit parity."
    ),
}

__param_spec__ = {
    "IconGraupelConfig": {
        "scheme_key": "atm.micro.IconGraupelConfig",
        "excluded": {
            "tune_zceff_min": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_v0snow": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_zcsg": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_zvz0i": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_mu_rain": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_icesedi_exp": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "tune_rain_n0_factor": "hard-form oracle port (ICON tuning namelist); tiers/bounds pending the differentiable stage (vote 2026-12-14 D5)",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22); units of the tested quantity: kg/kg (mixing ratios), kg/m^3 (q*rho), kg/m^2/s (fluxes)",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "qi0": "ICON driver namelist input (mo_nwp_phy_nml); tiers/bounds pending, as the tune_* fields (vote V42 Q4)",
            "qc0": "ICON driver namelist input (mo_nwp_phy_nml); tiers/bounds pending, as the tune_* fields (vote V42 Q4)",
            "gsam_satadj_excess_sharpness": "numerics: smooth-switch sharpness (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
            "gsam_satadj_qc_floor_sharpness": "numerics: smooth-switch sharpness (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
            "gsam_satadj_p_min_width_pa": "numerics: smooth-switch width (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
        },
        "params": {},
    },
}

# --- ICON physical constants (mo_granules_phys.f90, mo_physical_constants.f90,
# mo_thdyn_functions.f90).  rv, cpd and tmelt are identical to legoesm.constants;
# rd, alv and als differ from legoesm's values, so ICON's are kept here. ---
_RV = constants.R_v                 # ICON rv
_CPD = constants.c_pd               # ICON cpd
_TMELT = constants.T_freeze         # ICON tmelt
_ICON_RD = 287.04                   # ICON rd
_ICON_ALV = 2.5008e6                # ICON alv
_ICON_ALS = 2.8345e6                # ICON als
_ICON_RCPL = 3.1733                 # rcpl = cp_d/cp_l - 1 (clw = (rcpl+1)*cpd)
_ICON_CP_V = 1850.0                 # mo_thdyn_functions cp_v
_ICON_CI = 2108.0                   # mo_thdyn_functions ci
_ICON_PI = 3.14159265358979323846264338327950288   # iconmath mo_math_constants pi
_C1ES = 610.78                      # satcurve-ok: ICON init_satpres_coeffs c1es (oracle)
# (c3les, c3ies, c4les, c4ies) per itype_satpres (1 = DWD/COSMO, 2 = IFS)
_SATPRES = {1: (17.269, 21.875, 35.86, 7.66), 2: (17.502, 22.587, 32.19, -0.7)}

# --- gscp_data.f90 PARAMETERs used by graupel / gscp_set_coefficients ---
_ZKCAU, _ZKCAC, _ZCNUE, _ZXSTAR = 9.44e9, 5.25, 2.0, 2.6e-10
_ZKPHI1, _ZKPHI2, _ZKPHI3 = 600.0, 0.68, 5.0e-5
_ZHW, _ZECS, _ZAMS_GR, _ZBMS, _ZV1S, _ZAMI = 2.270603, 0.9, 0.069, 2.0, 0.5, 130.0
_ZN0S0, _ZN0S2 = 8.0e5, -0.107
_ZN0S1 = 13.5 * 5.65e5              # folded PARAMETER zn0s1
_ZCICRI, _ZCRCRI = 1.72, 1.24e-3
_ZCRFRZ1, _ZCRFRZ2 = 9.95e-5, 0.66
_ZRHO0, _ZRHOW, _ZDV, _ZLHEAT, _ZETA = 1.225, 1.0e3, 2.22e-5, 2.40e-2, 1.75e-5
_ZCIAU = 1.0e-3
_ZTHET, _ZTHN, _ZTRFRZ, _ZTMIX = 248.15, 236.15, 271.15, 250.15
_ZNIMAX_THOM, _ZMI0, _ZMIMAX, _ZMSMIN, _ZBVI = 250.0e3, 1.0e-12, 1.0e-9, 3.0e-9, 0.16
_V_SEDI_RAIN_MIN, _V_SEDI_SNOW_MIN, _V_SEDI_GRAUPEL_MIN = 0.7, 0.1, 0.4
_ZQMIN, _ZEPS = 1.0e-15, 1.0e-15
_DIST_CLDTOP_REF, _REDUCE_DEP_REF = 500.0, 0.1
_ZCEFF_FAC, _TMIN_ICEAUTOCONV = 3.5e-3, 188.15
_X7O8, _X13O8, _X27O16, _X1O2, _X3O4, _X7O4 = 7.0 / 8.0, 13.0 / 8.0, 27.0 / 16.0, 0.5, 0.75, 7.0 / 4.0
_MMA = (5.065339, -0.062659, -3.032362, 0.029469, -0.000285,
        0.312550, 0.000204, 0.003199, 0.000000, -0.015952)
_MMB = (0.476221, -0.015896, 0.165977, 0.007468, -0.000141,
        0.060366, 0.000079, 0.000594, 0.000000, -0.003577)
# --- gscp_set_coefficients literals ---
_GSC_ZCONST_DEN, _GSC_CCSDEP, _GSC_CCDVTP, _GSC_CCDVTP_EXP, _GSC_P0 = 20.0, 0.26, 2.22e-5, -1.94, 101325.0
_GSC_ZN0R, _GSC_ZN0R_EXP, _GSC_ZN0R_BASE, _GSC_VT_R = 8.0e6, 3.2, 0.01, 130.0
_GSC_BEV_MU, _GSC_BEV_DEN, _GSC_GAMMA_VZ_OFF, _GSC_V0SNOW_GR = 5.5, 8.0, 4.5, 20.0
# gscp_data.f90:86,132,217,360-365: getter coefficients and cloudice snow speed.
_GSC_V0SNOW_CI = 25.0
_ICON_DICE_CONV = 100.0e-6
_ICON_DICE_DRIFT = 200.0e-6
_GSC_CCSDEP_GAM_OFF = 5.0           # ccsdep: GAMMA((zv1s+5)/2)
_GSC_LOG_BASE = 10.0                # graupel zlog_10 = LOG(10.0)
# --- gscp_graupel.f90 local PARAMETERs and literals ---
_ZCRIM_G, _ZRIMEXP_G, _ZCAGG_G, _ZASMEL = 4.43, 0.94878, 2.46, 2.95e3
_ZEXPSEDG, _ZVZ0G, _ZTCRIT = 0.217, 12.24, 3339.5
_COOPER_A, _COOPER_B = 5.0, 0.304             # fxna_cooper (Cooper 1986)
# --- ICON NWP driver (mo_nwp_gscp_interface.f90) inputs of graupel_run ---
_ICON_CLOUD_NUM = 200.0e6   # gscp_data.f90:86 cloud_num, the qnc of icpl_aero_gscp = 0 (vote V42 Q5)
_ZCSDEP0, _ZCIDEP0, _ZCSLAM0 = 3.367e-2, 1.3e-5, 1.0e10
_N0S_TC_MAX, _N0S_TC_MIN, _N0S_NNR, _N0S_FAC = 0.0, -40.0, 3.0, 13.50
_N0S_LO_FAC, _N0S_HI_FAC, _N0S_MAX, _N0S_MIN = 0.5, 1.0e2, 1.0e9, 1.0e6
_DVTP_EXP, _QV_NUC_MIN, _QC_SB_MIN, _TAU_MAX, _TAU_MIN = 1.94, 8.0e-6, 1.0e-6, 0.9, 1.0e-30
_QR_FRZ_FAC, _T_HETNUC, _CSLAM_MAX, _STICK_EXP, _DEP_EXP = 0.1, 267.15, 1.0e15, 0.09, 0.33
_SDAU_FAC, _SDAU_EXP, _QS_DEP_MIN, _SNOW_LN_EXP, _GRAUPEL_LN_EXP = 1.5, 0.66, 1.0e-7, 0.8, 0.6
_SGDEP_A, _SGDEP_B, _SGDEP_C, _SGDEP_D = 0.398561, 0.00152398, 2554.99, 2.6531e-7
_SSMELT_A, _SSMELT_B, _SGMELT_A, _SGMELT_B = 79.6863, 0.612654e-3, 12.31698, 7.39441e-05
_SSDEPW_A, _SSDEPW_B, _SGDEPW_A, _SGDEPW_B = 31282.3, 0.241897, 0.153907, 7.86703e-07
_SSDEPE_A, _SSDEPE_B, _SGDEPE_A, _SGDEPE_B = 0.28003, 0.146293e-6, 0.0418521, 4.7524e-8
_EVAP_A, _EVAP_B, _EVAP_C, _N0FAC_Q = 0.61, 0.0163, 1.111e-4, 3.0e2

# glibc libm: gfortran calls it for the runtime EXP/LOG/GAMMA/** of
# gscp_set_coefficients; its compile-time (MPFR) folds coincide with glibc for
# the arguments used (measured, port/RULES.md R12).
_LIBM = ctypes.CDLL(ctypes.util.find_library("m"))
for _f in ("exp", "log", "pow", "tgamma"):
    getattr(_LIBM, _f).restype = ctypes.c_double
    getattr(_LIBM, _f).argtypes = [ctypes.c_double] * (2 if _f == "pow" else 1)


class IconGraupelConfig(NamedTuple):
    """ICON tuning-namelist inputs of ``microphysics_1mom_init`` (igscp = 2).
    Defaults = ICON 2026.10 namelist defaults (mo_nwp_tuning_nml.f90,
    mo_nwp_phy_nml.f90)."""
    tune_zceff_min: float = 0.01       # minimum ice sticking efficiency [1]
    tune_v0snow: float = -1.0          # snow fall-speed factor; <= 0 -> graupel default
    tune_zcsg: float = 0.5             # cloud-graupel riming efficiency [1]
    tune_zvz0i: float = 1.25           # cloud-ice fall-speed factor [m/s]
    tune_mu_rain: float = 0.0          # rain DSD shape parameter [1]
    tune_icesedi_exp: float = 0.30     # density-correction exponent, ice sedimentation [1]
    tune_rain_n0_factor: float = 1.0   # rain N0 factor [1]
    lvariable_rain_n0: bool = False    # qr-dependent rain N0
    itype_satpres: int = 1             # 1 = DWD/COSMO, 2 = IFS Tetens coefficients
    # RULE 5 smoothing widths of the scheme's switches on model state (votes
    # D11-D13 in port/RULES.md; KNOWN DIFFERENCE in the module docstring).
    # 0 = ICON's hard form (ICON_GRAUPEL_HARD_LIMIT, the oracle-match setting).
    presence_width: float = 1.0e-9      # q > floor tests: C1 step over floor .. floor + this [tested quantity: kg/kg, kg/m^3, kg/m^2/s]
    temperature_width_K: float = 0.1       # T thresholds: C1 step over this many K [K]
    limiter_rel_width: float = 0.01        # MIN/MAX limiters: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01  # MAX(0, x) clips: C1 band width*(sum |terms| of x)
    comparison_rel_width: float = 0.01     # a > b / sign tests: C1 step over width*(|a|+|b|)
    # graupel_run arguments ICON's NWP driver passes (mo_nwp_gscp_interface.f90:471-510),
    # used by icon_graupel_microphysics only; defaults = ICON namelist defaults (vote V42 Q3/Q4).
    qi0: float = 0.0                       # cloud-ice threshold of ice autoconversion [kg/kg]
    qc0: float = 0.0                       # cloud-water threshold of autoconversion [kg/kg]
    ithermo_water: int = 0                 # 0 = constant latent heats (mo_nwp_phy_nml)
    # Heat capacity of graupel's latent heating: False = c_pd, as the repo lanes and the
    # repo adjustment apply heating (vote R1 2026-12-15, 3/3); True = c_vd, ICON NWP.
    l_cv: bool = False
    # The repo saturation adjustment run before and after graupel (user 2026-12-15:
    # _warm_rain.saturation_adjustment_gsam; vote V42 Q1/Q2): MorrisonConfig's fields,
    # names and user-approved (2026-10-21) defaults.  Hard limit = inf, inf, 0.
    gsam_satadj_excess_sharpness: float = 1.0e4   # saturation step, on (q_t - q_s)/q_sat [-]
    gsam_satadj_qc_floor_sharpness: float = 1.0e4  # positivity, on T1 - T_l [1/K]
    gsam_satadj_p_min_width_pa: float = 100.0     # on/off, p >= 5000 Pa gate width [Pa]


class IconGraupelFields(NamedTuple):
    """The arrays of ``graupel_run`` ([ncol, nlev], level 0 = top; ``qnc`` and
    the ``pr*_gsp`` are [ncol]).  INTENT(IN): dz, p, rho, qnc3d."""
    dz: jax.Array
    t: jax.Array
    p: jax.Array
    rho: jax.Array
    qv: jax.Array
    qc: jax.Array
    qi: jax.Array
    qr: jax.Array
    qs: jax.Array
    qg: jax.Array
    qnc: jax.Array
    qnc3d: jax.Array
    zninc: jax.Array
    prr_gsp: jax.Array
    prs_gsp: jax.Array
    pri_gsp: jax.Array
    prg_gsp: jax.Array
    qrsflux: jax.Array
    ddt_tend_t: jax.Array
    ddt_tend_qv: jax.Array
    ddt_tend_qc: jax.Array
    ddt_tend_qi: jax.Array
    ddt_tend_qr: jax.Array
    ddt_tend_qs: jax.Array


def icon_graupel_coefficients(config: IconGraupelConfig) -> dict[str, float]:
    """ICON one-moment initialization for igscp=2."""
    return icon_1mom_coefficients(config, igscp=2, include_getters=False)


def icon_1mom_coefficients(config, *, igscp: int, include_getters: bool = True) -> dict[str, float]:
    """``init_satpres_coeffs`` + ``gscp_set_coefficients`` + the
    per-call constants of the NWP one-moment kernels, as Python
    floats in the Fortran operation order (runtime EXP/GAMMA/** via glibc)."""
    if config.itype_satpres not in _SATPRES:
        raise ValueError(f"Unknown itype_satpres {config.itype_satpres!r} for ICON NWP microphysics "
                         "(1 for DWD or 2 for IFS)")
    if igscp not in (1, 2, 3, 9):
        raise ValueError(f"Unknown ICON one-moment coefficient scheme {igscp!r}")
    variable_rain = igscp == 2 and config.lvariable_rain_n0
    exp, log, pw, gam = _LIBM.exp, _LIBM.log, _LIBM.pow, _LIBM.tgamma
    c3les, c3ies, c4les, c4ies = _SATPRES[config.itype_satpres]
    mu = float(config.tune_mu_rain)
    default_snow = _GSC_V0SNOW_GR if igscp == 2 else _GSC_V0SNOW_CI
    v0snow = default_snow if config.tune_v0snow <= 0.0 else float(config.tune_v0snow)
    zams = _ZAMS_GR
    ccsvxp = -(_ZV1S / (_ZBMS + 1.0) + 1.0)
    ccsvel = zams * v0snow * gam(_ZBMS + _ZV1S + 1.0) * pw(zams * gam(_ZBMS + 1.0), ccsvxp)
    ccslxp = 1.0 / (_ZBMS + 1.0)
    zn0r = _GSC_ZN0R * exp(_GSC_ZN0R_EXP * mu) * pw(_GSC_ZN0R_BASE, -mu)
    if not variable_rain:
        zn0r = zn0r * config.tune_rain_n0_factor
    zar = _ICON_PI * _ZRHOW / 6.0 * zn0r * gam(mu + 4.0)
    zcevxp = (mu + 2.0) / (mu + 4.0)
    zbevxp = (2.0 * mu + _GSC_BEV_MU) / (2.0 * mu + _GSC_BEV_DEN) - zcevxp
    zvzxp = 0.5 / (mu + 4.0)
    zcnue1 = _ZCNUE + 1.0
    cvd = _CPD - _ICON_RD
    clw = (_ICON_RCPL + 1.0) * _CPD
    c = dict(
        ccsrim=0.25 * _ICON_PI * _ZECS * v0snow * gam(_ZV1S + 3.0),
        ccsagg=0.25 * _ICON_PI * v0snow * gam(_ZV1S + 3.0),
        ccsdep=_GSC_CCSDEP * gam((_ZV1S + _GSC_CCSDEP_GAM_OFF) / 2.0) * math.sqrt(1.0 / _ZETA),
        ccsvel=ccsvel, ccsvxp=ccsvxp + 1.0, ccslam=zams * gam(_ZBMS + 1.0),
        ccslxp=ccslxp, ccswxp=_ZV1S * ccslxp, ccsaxp=-(_ZV1S + 3.0), ccsdxp=-(_ZV1S + 1.0) / 2.0,
        ccshi1=_ICON_ALS * _ICON_ALS / (_ZLHEAT * _RV),
        ccdvtp=_GSC_CCDVTP * pw(_TMELT, _GSC_CCDVTP_EXP) * _GSC_P0,
        ccidep=4.0 * pw(_ZAMI, -(1.0 / 3.0)),
        zconst=_ZKCAU / (_GSC_ZCONST_DEN * _ZXSTAR) * (_ZCNUE + 2.0) * (_ZCNUE + 4.0) / (zcnue1 * zcnue1),
        zcev0=2.0 * _ICON_PI * _ZDV / _ZHW * zn0r * pw(zar, -zcevxp) * gam(mu + 2.0),
        zbev0=(_GSC_CCSDEP * math.sqrt(_ZRHO0 * _GSC_VT_R / _ZETA) * pw(zar, -zbevxp)
               * gam((2.0 * mu + _GSC_BEV_MU) / 2.0) / gam(mu + 2.0)),
        zcevxp=zcevxp, zbevxp=zbevxp, zvzxp=zvzxp,
        zvz0r0=_GSC_VT_R * gam(mu + _GSC_GAMMA_VZ_OFF) / gam(mu + 4.0) * pw(zar, -zvzxp),
        zn0r=zn0r, zar=zar, zceff_min=float(config.tune_zceff_min), v0snow=v0snow,
        zcsg=float(config.tune_zcsg), zvz0i=float(config.tune_zvz0i),
        icesedi_exp=float(config.tune_icesedi_exp), rain_n0_factor=float(config.tune_rain_n0_factor),
        mu_rain=mu, ageo_snow=zams, lvariable_rain_n0=float(variable_rain),
        c1es=_C1ES, c3les=c3les, c3ies=c3ies, c4les=c4les, c4ies=c4ies,
    )
    ln05 = log(0.5)
    c.update(
        zbsdep=c["ccsdep"] * math.sqrt(v0snow),
        ccswxp_ln1o2=exp(c["ccswxp"] * ln05), zvzxp_ln1o2=exp(zvzxp * ln05),
        zbvi_ln1o2=exp(_ZBVI * ln05), zexpsedg_ln1o2=exp(_ZEXPSEDG * ln05),
        znimax=_ZNIMAX_THOM, znimix=_COOPER_A * exp(_COOPER_B * (_TMELT - _ZTMIX)),
        zpvsw0=_C1ES * exp(c3les * (_TMELT - _TMELT) / (_TMELT - c4les)),
        zlog_10=log(_GSC_LOG_BASE), cvdr=1.0 / cvd, cpdr=1.0 / _CPD,
        cpv_m_cl=_ICON_CP_V - clw, cpv_m_ci=_ICON_CP_V - _ICON_CI,
    )
    c.update(_fixed_constants())
    if include_getters:
        c.update(cloud_num=_ICON_CLOUD_NUM, zami=_ZAMI, zbms=_ZBMS, zams_ci=_ZAMS_GR,
                 zams_gr=_ZAMS_GR, ztmix=_ZTMIX, zcnue=_ZCNUE, isnow_n0temp=2.0,
                 zxiconv=_ZAMI * _powi3(getattr(config, "tune_dice_conv", _ICON_DICE_CONV)),
                 zxidrift=_ZAMI * pw(_ICON_DICE_DRIFT, 3.0))
    if igscp == 3:
        c.update(cp_d=_CPD, r_d=_ICON_RD, zxstar=_ZXSTAR, x1o3=1.0 / 3.0, n0s_lo_fac=1.0)
    if variable_rain:   # the mode as dict STRUCTURE: checkable under jit (vote V10)
        c["rain_n0_variable"] = 1.0
    return c


def _fixed_constants() -> dict[str, float]:
    """Scheme constants the kernel reads (passed traced; see module docstring)."""
    f = dict(
        t0=_TMELT, r_v=_RV, alv=_ICON_ALV, als=_ICON_ALS, zqmin=_ZQMIN, zeps=_ZEPS,
        zrho0=_ZRHO0, x1o2=_X1O2, x7o8=_X7O8, x7o4=_X7O4, x27o16=_X27O16, x13o8=_X13O8,
        x3o4=_X3O4, zams=_ZAMS_GR, zn0s0=_ZN0S0, zn0s1=_ZN0S1, zn0s2=_ZN0S2, zbvi=_ZBVI,
        zvz0g=_ZVZ0G, zexpsedg=_ZEXPSEDG, zcrim_g=_ZCRIM_G, zrimexp_g=_ZRIMEXP_G,
        zcagg_g=_ZCAGG_G, zasmel=_ZASMEL, ztcrit=_ZTCRIT, zthet=_ZTHET, zthn=_ZTHN,
        ztrfrz=_ZTRFRZ, zmi0=_ZMI0, zmimax=_ZMIMAX, zmsmin=_ZMSMIN, zkphi1=_ZKPHI1,
        zkphi2=_ZKPHI2, zkphi3=_ZKPHI3, zkcac=_ZKCAC, zcrfrz1=_ZCRFRZ1, zcrfrz2=_ZCRFRZ2,
        zciau=_ZCIAU, zcicri=_ZCICRI, zcrcri=_ZCRCRI, zceff_fac=_ZCEFF_FAC,
        tmin_iceautoconv=_TMIN_ICEAUTOCONV, dist_cldtop_ref=_DIST_CLDTOP_REF,
        reduce_dep_ref=_REDUCE_DEP_REF, v_sedi_rain_min=_V_SEDI_RAIN_MIN,
        v_sedi_snow_min=_V_SEDI_SNOW_MIN, v_sedi_graupel_min=_V_SEDI_GRAUPEL_MIN,
        cooper_a=_COOPER_A, cooper_b=_COOPER_B, zcsdep0=_ZCSDEP0, zcidep0=_ZCIDEP0,
        zcslam0=_ZCSLAM0, n0s_tc_max=_N0S_TC_MAX, n0s_tc_min=_N0S_TC_MIN, n0s_nnr=_N0S_NNR,
        n0s_fac=_N0S_FAC, n0s_lo_fac=_N0S_LO_FAC, n0s_hi_fac=_N0S_HI_FAC, n0s_max=_N0S_MAX,
        n0s_min=_N0S_MIN, dvtp_exp=_DVTP_EXP, qv_nuc_min=_QV_NUC_MIN, qc_sb_min=_QC_SB_MIN,
        tau_max=_TAU_MAX, tau_min=_TAU_MIN, qr_frz_fac=_QR_FRZ_FAC, t_hetnuc=_T_HETNUC,
        cslam_max=_CSLAM_MAX, stick_exp=_STICK_EXP, dep_exp=_DEP_EXP, sdau_fac=_SDAU_FAC,
        sdau_exp=_SDAU_EXP, qs_dep_min=_QS_DEP_MIN, snow_ln_exp=_SNOW_LN_EXP,
        graupel_ln_exp=_GRAUPEL_LN_EXP, sgdep_a=_SGDEP_A, sgdep_b=_SGDEP_B, sgdep_c=_SGDEP_C,
        sgdep_d=_SGDEP_D, ssmelt_a=_SSMELT_A, ssmelt_b=_SSMELT_B, sgmelt_a=_SGMELT_A,
        sgmelt_b=_SGMELT_B, ssdepw_a=_SSDEPW_A, ssdepw_b=_SSDEPW_B, sgdepw_a=_SGDEPW_A,
        sgdepw_b=_SGDEPW_B, ssdepe_a=_SSDEPE_A, ssdepe_b=_SSDEPE_B, sgdepe_a=_SGDEPE_A,
        sgdepe_b=_SGDEPE_B, evap_a=_EVAP_A, evap_b=_EVAP_B, evap_c=_EVAP_C, n0fac_q=_N0FAC_Q,
    )
    # read by the ICON effective-radius port (get_params_for_reff_coefficients /
    # get_cloud_number; vote E2 in .physics-validator/icon_oracle/effective_radius/port/RULES.md)
    f.update(zami=_ZAMI, zbms=_ZBMS, cloud_num=_ICON_CLOUD_NUM)
    f.update({f"mma{i + 1}": v for i, v in enumerate(_MMA)})
    f.update({f"mmb{i + 1}": v for i, v in enumerate(_MMB)})
    return f


# --- elementwise primitives (port/RULES.md R1-R5) ---
_exp = jnp.exp   # hook: the oracle test swaps in glibc exp (XLA's exp is not glibc's)
_log = jnp.log




def _powi3(x):
    """x**3 at -O0 = libgcc __powidf2(x, 3) = x * (x*x)."""
    return x * (x * x)


def _powi4(x):
    """x**4 at -O0 = libgcc __powidf2(x, 4) = (x*x) * (x*x)."""
    x2 = x * x
    return x2 * x2


def poly_n0s(m, ztc, nnr):
    """gscp_graupel.f90:769-775 Field et al. (2005) moment polynomial, Fortran order."""
    return (m[0] + m[1] * ztc + m[2] * nnr + m[3] * ztc * nnr + m[4] * (ztc * ztc)
            + m[5] * (nnr * nnr) + m[6] * (ztc * ztc) * nnr + m[7] * ztc * (nnr * nnr)
            + m[8] * _powi3(ztc) + m[9] * _powi3(nnr))


# --- RULE 5 switches (port/RULES.md D11-D22) ---
_HARD_FIELDS = SWITCH_WIDTH_FIELDS
ICON_GRAUPEL_HARD_LIMIT = {k: 0.0 for k in _HARD_FIELDS}


def icon_graupel_widths(config: IconGraupelConfig) -> dict[str, float]:
    """The RULE 5 smoothing widths of ``config`` (static kernel argument);
    :data:`ICON_GRAUPEL_HARD_LIMIT` is the oracle's hard form."""
    return switch_widths(config, "IconGraupelConfig")




def _rain_n0_multiplier(sw, factor, x):
    """ICON's MIN(1, MAX(factor, x)) (gscp_graupel.f90:641-648).  Differentiable
    mode: exactly 1 where factor >= 1 (ICON's value for every x; config-only
    branch, hard), else the identical MAX(factor, MIN(1, x)), smooth in x.  The
    smooth MIN of the tied operands gave 0.9975 at factor 1 (vote V13), and
    MAX(MIN(1, factor), MIN(1, x)) still tied at x >= 1 (1.0025, job 11739329;
    vote V13r).  Active with limiter smoothing, the source of the tie (vote V18).
    The smooth MAX of factor just below 1 and MIN(1, x) = 1 rose above 1 (1.00245
    at factor 0.9999; review round 3, C5, job 11742145): ICON's cap MIN(1, .) is
    applied hard to the result (vote V23); that hard cap put a derivative kink inside
    the band (d m/dx jumped by 0.21 between grid points 5e-6 apart at factor 0.999; review
    round 4, codex 1, job 11744453).  Now ``1 - MIN~(1 - f, 1 - MIN~(1, x))``, the same
    value (MIN(1, MAX(f, y)) = 1 - MIN(1 - f, 1 - y) for f, y <= 1) with C1 smooth MINs:
    never above 1, never below f beyond rounding (by 2.8e-17 at factor 0.1, job 11744453;
    codex r4 self-review), exactly 1 above the band (vote V29)."""
    if sw.w["limiter_rel_width"] == 0:
        return sw.min(1.0, sw.max(factor, x))
    return jnp.where(factor >= 1.0, 1.0, 1.0 - sw.min(1.0 - factor, 1.0 - sw.min(1.0, x)))


def snow_dep_cap(sw, ssdep, zsvmax, zsvidep):
    """ICON: IF (ssdep > 0) ssdep = MIN(ssdep, zsvmax - zsvidep) (gscp_graupel.f90:1195-1203).
    Differentiable mode: MIN(ssdep, MAX(cap, 0)), equal to ICON's (ssdep and zsvmax
    share the sign of qv - qsat_ice and zsvidep <= zsvmax, so the cap is >= 0
    where ssdep > 0) and never above the cap; the IF blended with a fractional
    sign weight let the uncapped rate through (vote V11).  Active with comparison
    smoothing, the source of the fractional weight (vote V18)."""
    cap = zsvmax - zsvidep
    if sw.w["comparison_rel_width"] == 0:
        return _w(ssdep > 0.0, sw.min(ssdep, cap), ssdep)
    return sw.min(ssdep, sw.pos(_fmax(cap, 0.0), cap, jnp.abs(zsvmax) + jnp.abs(zsvidep)))


def _cold_warm_dep(l4, t_le_t0, mw, evm, dep_cold, dep_melt, dep_evap):
    """Snow/graupel deposition in ICON's nesting (gscp_graupel.f90:1131-1283):
    IF (qi/qs/qg present) IF (T <= t0) cold ELSE IF (melting) (IF (qv < qsw0) melt
    ELSE 0) ELSE evaporation.  Blending ``cold ? . : (warm*melt ? . : (warm ? . : 0))``
    counted ``warm`` twice, so in the cold/warm band the melting-branch rate got a
    different weight than the melting it belongs to (up to 24.6 % of the available
    snow/graupel in 4-5 base-fixture cells; review round 3, C3, job 11742145; vote V21)."""
    zero = jnp.zeros_like(dep_cold)
    return _w(l4, _w(t_le_t0, dep_cold, _w(mw, _w(evm, dep_melt, zero), dep_evap)), zero)


def icon_latent_heats(c, tg, variable):
    """ICON latent heats used to convert the phase changes to heating."""
    t0 = c["t0"]
    if variable:
        zlhv = c["alv"] + c["cpv_m_cl"] * (tg - t0) - c["r_v"] * tg
        zlhs = c["als"] + c["cpv_m_ci"] * (tg - t0) - c["r_v"] * tg
    else:
        zlhv, zlhs = c["alv"], c["als"]
    return zlhv, zlhs


def icon_snow_sedimentation(exp, sw, c, tg, rhog, qsg, zqsk, llqs, zrho1o2, last, *, divide=truediv):
    """Field et al. snow PSD and its sedimentation flux at the layer entrance."""
    t0, w, zero = c["t0"], _w, jnp.zeros_like(tg)
    wt = sw.w["temperature_width_K"]
    if wt == 0:
        ztc = _fmax(_fmin(tg - t0, c["n0s_tc_max"]), c["n0s_tc_min"])
    else:
        ztc = smooth_max_c1(smooth_min_c1(tg - t0, c["n0s_tc_max"], wt), c["n0s_tc_min"], wt)
    nnr = c["n0s_nnr"]
    alf = exp(poly_n0s([c[f"mma{i}"] for i in range(1, 11)], ztc, nnr) * c["zlog_10"])
    bet = poly_n0s([c[f"mmb{i}"] for i in range(1, 11)], ztc, nnr)
    m2s = sw.safe(qsg * rhog / c["zams"], llqs)
    m3s = alf * exp(bet * _log(m2s))
    hlp = c["zn0s1"] * exp(c["zn0s2"] * ztc)
    zn0s = c["n0s_fac"] * m2s * _powi3(divide(m2s, m3s))
    zn0s = sw.max(zn0s, c["n0s_lo_fac"] * hlp)
    zn0s = sw.min(zn0s, c["n0s_hi_fac"] * hlp)
    zn0s = sw.min(zn0s, c["n0s_max"])
    zn0s = sw.max(zn0s, c["n0s_min"])
    zn0s = w(llqs, zn0s, c["zn0s0"])
    zcrim = w(llqs, c["ccsrim"] * zn0s, zero)
    zcagg = w(llqs, c["ccsagg"] * zn0s, zero)
    zbsdep = w(llqs, c["zbsdep"], zero)
    zvz0s = w(llqs, c["ccsvel"] * exp(c["ccsvxp"] * _log(zn0s)), zero)
    zlnqsk = zvz0s * exp(c["ccswxp"] * _log(sw.safe(zqsk, llqs))) * zrho1o2
    zlnqsk = w(last, sw.max(zlnqsk, c["v_sedi_snow_min"]), zlnqsk)
    zpks = w(llqs, zqsk * zlnqsk, zero)
    return zn0s, zcrim, zcagg, zbsdep, zvz0s, zlnqsk, zpks


def icon_first_fall_speed(sw, pres, cv, local):
    """Initialize the carried fall speed where a species first appears."""
    return _w(_and(pres, sw.le("comparison_rel_width", cv == 0.0, cv, jnp.abs(local))), local, cv)


def icon_rain_sedimentation(exp, sw, c, zqrk, llqr, zrho1o2, last, carried_speed):
    """Rain predictor shared by both ICON cloud-ice kernels."""
    local_speed = c["zvz0r0"] * exp(c["zvzxp"] * jnp.log(sw.safe(zqrk, llqr))) * zrho1o2
    local_speed = _w(last, sw.max(local_speed, c["v_sedi_rain_min"]), local_speed)
    mass_flux = _w(llqr, zqrk * local_speed, jnp.zeros_like(zqrk))
    carried = icon_first_fall_speed(sw, llqr, carried_speed, local_speed * c["zvzxp_ln1o2"])
    return mass_flux, carried


def icon_warm_rain(exp, sw, c, qcg, qrg, qnc, sb):
    """Seifert–Beheng autoconversion and accretion in the selected cloud cells."""
    w, zero = _w, jnp.zeros_like(qcg)
    if not sw.diff:
        ztau = _fmax(_fmin(1.0 - qcg / (qcg + qrg), c["tau_max"]), c["tau_min"])
    else:   # 0/0 at qc = qr = 0 gives tau_max through gfortran's NaN rule: kept explicitly
        qcr = qcg + qrg
        # ztau feeds only scau/scac, which are 0 where sb is exactly 0: no division there
        # (qc + qr < 1e-154 squares to 0 in the quotient's derivative; review C3, vote V1)
        ok = (qcr > 0.0) & _on(sb)
        ztau_c = sw.max(sw.min(1.0 - qcg / jnp.where(ok, qcr, 1.0), c["tau_max"]), c["tau_min"])
        ztau = jnp.where(ok, ztau_c, _fmax(c["tau_max"], c["tau_min"]))
    hlp = exp(c["zkphi2"] * _log(ztau))
    # D28: a zero droplet number only where autoconversion is gated off -> 1 (forward identical)
    qnc = sw.safe(qnc, (qnc > 0.0) | _on(sb))
    au, ac = icon_sb_enhancement(c, ztau, hlp)
    scau = c["zconst"] * qcg * qcg * qcg * qcg / (qnc * qnc) * au
    scac = c["zkcac"] * qcg * qrg * ac
    return w(sb, scau, zero), w(sb, scac, zero)


def icon_sb_enhancement(c, tau, tau_power):
    """Seifert–Beheng rain-fraction enhancement factors for the 1mom kernels."""
    phi = c["zkphi1"] * tau_power * _powi3(1.0 - tau_power)
    cloud_fraction = 1.0 - tau
    return (1.0 + phi / (cloud_fraction * cloud_fraction),
            _powi4(tau / (tau + c["zkphi3"])))


def icon_crystal_mass(sw, c, rhog, qig, znin):
    """Cloud ice mass per crystal within ICON's size limits."""
    if sw.diff:   # D28: znin <= 0 -> the oracle's own value (+-inf/NaN through MIN/MAX), no gradient
        okn = znin > 0.0
        zmi_bad = jax.lax.stop_gradient(_fmax(c["zmi0"], _fmin(rhog * qig / znin, c["zmimax"])))
        zmi = jnp.where(okn, sw.max(c["zmi0"], sw.min(rhog * qig / jnp.where(okn, znin, 1.0), c["zmimax"])),
                        zmi_bad)
    else:
        zmi = _fmax(c["zmi0"], _fmin(rhog * qig / znin, c["zmimax"]))
    return zmi


def icon_rain_evaporation(exp, sw, c, zbev, zcev, lnqrk, tg, qvg, zqvsw, l6):
    """ICON rain evaporation with the wet-bulb saturation cap."""
    t0, zdt = c["t0"], c["zdt"]
    w, zero = _w, jnp.zeros_like(tg)
    zx1 = 1.0 + zbev * exp(c["zbevxp"] * lnqrk)
    temp_c = tg - t0
    maxevap = ((c["evap_a"] - c["evap_b"] * temp_c + c["evap_c"] * (temp_c * temp_c))
               * (zqvsw - qvg) / zdt)
    return w(l6, sw.min(zcev * zx1 * (zqvsw - qvg) * exp(c["zcevxp"] * lnqrk), maxevap), zero)


def icon_fall_speed(exp, sw, c, qsum, rhog, v0, xp, fac):
    """Exit-interface fall speed from the mean hydrometeor mass."""
    zqmin, w, zero = c["zqmin"], _w, jnp.zeros_like(qsum)
    p = sw.pres(~(qsum <= zqmin), qsum, zqmin)
    return w(_not(p), zero, v0 * exp(xp * _log(sw.safe(qsum * 0.5 * rhog, p))) * fac)


def icon_deposition_coefficients(exp, sw, c, tg, ppg, rhog, zqvsi, l27, llqs, zn0s, zqsk):
    """Diffusion and snow PSD coefficients for deposition (section 2.7)."""
    w = _w
    zdvtp = c["ccdvtp"] * exp(c["dvtp_exp"] * _log(tg)) / ppg
    zhi = c["ccshi1"] * zdvtp * rhog * zqvsi / (tg * tg)
    hlp = zdvtp / (1.0 + zhi)
    zcidep = w(l27, c["ccidep"] * hlp, c["zcidep0"])
    cslam = sw.min(exp(c["ccslxp"] * _log(c["ccslam"] * zn0s / sw.safe(zqsk, llqs))), c["cslam_max"])
    zcslam = w(_and(l27, llqs), cslam, c["zcslam0"])
    zcsdep = w(_and(l27, llqs), 4.0 * zn0s * hlp, c["zcsdep0"])
    return zcidep, zcslam, zcsdep


def _level(c, opts, sw, carry, x):
    """One ICON k-iteration (gscp_graupel.f90:676-1455) for one column.

    Every IF/MIN/MAX on traced state goes through ``sw`` (:class:`_Switches`):
    with all widths 0 it emits the hard-form expression unchanged."""
    t0, zqmin, zdt, zdtr = c["t0"], c["zqmin"], c["zdt"], c["zdtr"]
    w = _w
    first, last = x["first"], x["last"]
    qrg, qsg, qgg, qvg, qcg, qig = x["qr"], x["qs"], x["qg"], x["qv"], x["qc"], x["qi"]
    tg, ppg, rhog = x["t"], x["p"], x["rho"]
    zero = jnp.zeros_like(tg)

    # latent heats (:632-639) and rain N0 (:641-648)
    zlhv, zlhs = icon_latent_heats(c, tg, opts["lvariable_lh"])

    if opts["lvariable_rain_n0"]:
        q3 = c["n0fac_q"] * qrg
        log_n0fac = _log(_rain_n0_multiplier(sw, c["rain_n0_factor"], q3 * q3))
        zcev = c["zcev0"] * _exp(log_n0fac * (1.0 - c["zcevxp"]))
        zbev = c["zbev0"] * _exp(-log_n0fac * c["zbevxp"])
        zvz0r = c["zvz0r0"] * _exp(-log_n0fac * c["zvzxp"])
    else:
        zcev, zbev, zvz0r = c["zcev0"], c["zbev0"], c["zvz0r0"]

    # 2.1 (:698-734)
    z1orhog = 1.0 / rhog
    hlp = _log(c["zrho0"] * z1orhog)
    zrho1o2 = _exp(hlp * c["x1o2"])
    zrhofac_qi = _exp(hlp * c["icesedi_exp"])
    zqrk, zqsk, zqgk, zqik = qrg * rhog, qsg * rhog, qgg * rhog, qig * rhog
    llqr = sw.pres(zqrk > zqmin, zqrk, zqmin)
    llqs = sw.pres(zqsk > zqmin, zqsk, zqmin)
    llqg = sw.pres(zqgk > zqmin, zqgk, zqmin)
    llqi = sw.pres(zqik > zqmin, zqik, zqmin)
    zdtdh = 0.5 * zdt / x["dz"]
    zzar = zqrk / zdtdh + carry["zprvr"] + carry["zpkr"]
    zzas = zqsk / zdtdh + carry["zprvs"] + carry["zpks"]
    zzag = zqgk / zdtdh + carry["zprvg"] + carry["zpkg"]
    zzai = zqik / zdtdh + carry["zprvi"] + carry["zpki"]

    # qs_prepare, isnow_n0temp = 2 (:753-802); llqs here is the pre-sedimentation flag
    zn0s, zcrim, zcagg, zbsdep, zvz0s, zlnqsk, zpks = icon_snow_sedimentation(
        _exp, sw, c, tg, rhog, qsg, zqsk, llqs, zrho1o2, last)

    zvzs = icon_first_fall_speed(sw, llqs, carry["zvzs"], zlnqsk * c["ccswxp_ln1o2"])


    # qr_sedi, qg_sedi, qi_sedi (:810-851)
    zlnqrk = zvz0r * _exp(c["zvzxp"] * _log(sw.safe(zqrk, llqr))) * zrho1o2
    zlnqrk = w(last, sw.max(zlnqrk, c["v_sedi_rain_min"]), zlnqrk)
    zpkr = w(llqr, zqrk * zlnqrk, zero)
    zvzr = icon_first_fall_speed(sw, llqr, carry["zvzr"], zlnqrk * c["zvzxp_ln1o2"])
    zlnqgk = c["zvz0g"] * _exp(c["zexpsedg"] * _log(sw.safe(zqgk, llqg))) * zrho1o2
    zlnqgk = w(last, sw.max(zlnqgk, c["v_sedi_graupel_min"]), zlnqgk)
    zpkg = w(llqg, zqgk * zlnqgk, zero)
    zvzg = icon_first_fall_speed(sw, llqg, carry["zvzg"], zlnqgk * c["zexpsedg_ln1o2"])
    zlnqik = c["zvz0i"] * _exp(c["zbvi"] * _log(sw.safe(zqik, llqi))) * zrhofac_qi
    zpki = w(llqi, zqik * zlnqik, zero)
    zvzi = icon_first_fall_speed(sw, llqi, carry["zvzi"], zlnqik * c["zbvi_ln1o2"])
    zvzr = w(last, sw.max(zvzr, c["v_sedi_rain_min"]), zvzr)
    zvzs = w(last, sw.max(zvzs, c["v_sedi_snow_min"]), zvzs)
    zvzg = w(last, sw.max(zvzg, c["v_sedi_graupel_min"]), zvzg)

    # 2.3 (:857-925)
    zpkr = _min_tie_first(sw, zpkr, zzar)
    zpks = _min_tie_first(sw, zpks, zzas)
    zpkg = sw.min(zpkg, sw.pos(_fmax(0.0, zzag), zzag,
                               jnp.abs(zqgk / zdtdh) + jnp.abs(carry["zprvg"]) + jnp.abs(carry["zpkg"])))
    zpki = _min_tie_first(sw, zpki, zzai)
    zzar = zdtdh * (zzar - zpkr)
    zzas = zdtdh * (zzas - zpks)
    zzag = zdtdh * (zzag - zpkg)
    zzai = zdtdh * (zzai - zpki)
    zimr = 1.0 / (1.0 + zvzr * zdtdh)
    zims = 1.0 / (1.0 + zvzs * zdtdh)
    zimg = 1.0 / (1.0 + zvzg * zdtdh)
    zimi = 1.0 / (1.0 + zvzi * zdtdh)
    zqrk, zqsk, zqgk, zqik = zzar * zimr, zzas * zims, zzag * zimg, zzai * zimi
    zqvsi = qsat_rho(_exp, c["c1es"], c["c3ies"], c["c4ies"], t0, c["r_v"], tg, rhog)
    llqr = sw.pres(zqrk > zqmin, zqrk, zqmin)
    llqs = sw.pres(zqsk > zqmin, zqsk, zqmin)
    llqg = sw.pres(zqgk > zqmin, zqgk, zqmin)
    llqc = sw.pres(qcg > zqmin, qcg, zqmin)
    llqi = sw.pres(qig > zqmin, qig, zqmin)
    icg = sw.pres((qig + qcg) > zqmin, qig + qcg, zqmin)
    t_lt_trfrz = sw.gt("temperature_width_K", tg < c["ztrfrz"], c["ztrfrz"] - tg, 1.0)

    # 2.4-2.6 (:931-971)
    lnqrk = _log(sw.safe(zqrk, llqr))
    zsrmax = w(llqr, zzar / rhog * zdtr, zero)
    zeln7o8qrk = w(_and(llqr, icg), _exp(c["x7o8"] * lnqrk), zero)
    zeln7o4qrk = w(_and(llqr, t_lt_trfrz), _exp(c["x7o4"] * lnqrk), zero)
    zeln13o8qrk = w(_and(llqr, llqi), _exp(c["x13o8"] * lnqrk), zero)
    lnqsk = _log(sw.safe(zqsk, llqs))
    zssmax = w(llqs, zzas / rhog * zdtr, zero)
    zeln3o4qsk = w(_and(llqs, icg), _exp(c["x3o4"] * lnqsk), zero)
    zeln8qsk = w(llqs, _exp(c["snow_ln_exp"] * lnqsk), zero)
    lnqgk = _log(sw.safe(zqgk, llqg))
    zsgmax = w(llqg, zzag / rhog * zdtr, zero)
    zelnrimexp_g = w(_and(llqg, icg), _exp(c["zrimexp_g"] * lnqgk), zero)
    zeln6qgk = w(llqg, _exp(c["graupel_ln_exp"] * lnqgk), zero)

    # 2.7 (:977-988)
    l27 = _or(llqi, llqs)
    zcidep, zcslam, zcsdep = icon_deposition_coefficients(
        _exp, sw, c, tg, ppg, rhog, zqvsi, l27, llqs, zn0s, zqsk)

    # 2.8 deposition nucleation (:994-1004)
    l28 = _and(sw.gt("temperature_width_K", tg < c["zthet"], c["zthet"] - tg, 1.0),
               sw.pres(qvg > c["qv_nuc_min"], qvg, c["qv_nuc_min"]),
               _not(sw.pres(~(qig <= 0.0), qig, 0.0)),
               sw.cgt(qvg > zqvsi, qvg, zqvsi))
    snuc_val = c["zmi0"] * z1orhog * sw.min(x["zninc"], c["znimax"]) * zdtr
    snuc = w(l28, snuc_val, zero)

    # Section 3: cloud water (:1011-1124)
    t_gt_thn = sw.tgt(tg > c["zthn"], tg - c["zthn"])
    warm3 = _and(llqc, t_gt_thn)
    sb = _and(warm3, sw.pres(qcg > c["qc_sb_min"], qcg, c["qc_sb_min"]))
    qnc = x["qnc3d"] if opts["use3dcdnc"] else x["qnc"]
    scau, scac = icon_warm_rain(_exp, sw, c, qcg, qrg, qnc, sb)

    srfrz_ic = c["zcrfrz1"] * (_exp(c["zcrfrz2"] * (c["ztrfrz"] - tg)) - 1.0) * zeln7o4qrk
    srfrz = w(_and(warm3, llqr, t_lt_trfrz, sw.cgt(qrg > c["qr_frz_fac"] * qcg, qrg, c["qr_frz_fac"] * qcg)),
              srfrz_ic, zero)
    exp_axp = _exp(c["ccsaxp"] * _log(zcslam))
    srim = w(_and(warm3, llqs), zcrim * qcg * exp_axp, zero)
    srim2 = w(warm3, c["zcrim_g"] * qcg * zelnrimexp_g, zero)
    t_ge_t0 = sw.gt("temperature_width_K", tg >= t0, tg - t0, 1.0)
    # Fortran nesting inside warm3 (srim, srim2 already carry it): IF (T >= t0) shed ELSE
    # sconsg.  Gating on warm3 * (T >= t0) counted warm3 twice and let sconsg and srim run
    # in the shedding regime at fractional warm3 (review round 3, C4, vote V22)
    sshed = w(t_ge_t0, srim + srim2, zero)
    srim, srim2 = w(t_ge_t0, zero, srim), w(t_ge_t0, zero, srim2)
    qc_ge_qc0 = sw.pres(qcg >= c["qc0"], qcg, c["qc0"])
    sconsg = w(_and(warm3, _not(t_ge_t0), qc_ge_qc0), c["zcsg"] * qcg * zeln3o4qsk, zero)
    zscmax = qcg * zdtr
    hom3 = _and(llqc, _not(t_gt_thn))
    scfrz = w(hom3, zscmax, zero)
    zscsum = scau + scac + srim + srim2 + sshed
    if sw.diff:   # D26: homogeneous freezing joins the cloud-water limiter (zcorr = 1 where hard hom3)
        zscsum = zscsum + scfrz
    den = sw.max(zscmax, zscsum)
    if sw.diff:   # limiter applied everywhere (lim3): no water and no sinks -> no correction
        # every rate it limits is 0 where llqc is exactly 0 (warm3 and hom3 contain it): no
        # division there, as for ztau above (review C3, vote V1)
        okd = (den > 0.0) & _on(llqc)
        zcorr = jnp.where(okd, zscmax / jnp.where(okd, den, 1.0), 1.0)
    else:
        zcorr = zscmax / den
    # The oracle limits the rates only IF warm3; every rate it limits is 0
    # outside warm3, so applying the limiter everywhere is the same hard form.
    # With a fractional warm3 weight a partly applied limiter lets unlimited
    # rates through, so the differentiable mode limits unconditionally.
    lim3 = True if sw.diff else warm3
    scau, scac = w(lim3, zcorr * scau, scau), w(lim3, zcorr * scac, scac)
    srim, srim2 = w(lim3, zcorr * srim, srim), w(lim3, zcorr * srim2, srim2)
    sshed = w(lim3, zcorr * sshed, sshed)
    sconsg = w(lim3, sw.min(sconsg, srim + zssmax), sconsg)
    if sw.diff:
        scfrz = zcorr * scfrz
    srfrz = w(hom3, zsrmax, srfrz)
    snuc = w(_and(llqc, sw.tle(tg <= c["t_hetnuc"], tg - c["t_hetnuc"]), _not(llqi)), snuc_val, snuc)
    l_red = _and(llqc, ~first, ~last)
    znin = sw.min(c["cooper_a"] * _exp(c["cooper_b"] * (t0 - tg)), c["znimax"])
    fnuc = sw.min(znin / c["znimix"], 1.0)
    qcgk_1 = carry["qi_up"] + carry["qs_up"] + carry["qg_up"]
    top = _and(sw.cgt(carry["qv_up"] + carry["qc_up"] < carry["zqvsw_up"],
                      carry["zqvsw_up"], carry["qv_up"] + carry["qc_up"]),
               _not(sw.pres(~(qcgk_1 < zqmin), qcgk_1, zqmin)))
    dist = w(top, zero, carry["dist_cldtop"] + x["dz"])
    dist = w(l_red, dist, carry["dist_cldtop"])
    reduce_dep = sw.min(fnuc + (1.0 - fnuc) * (c["reduce_dep_ref"] + dist / c["dist_cldtop_ref"]), 1.0)
    reduce_dep = w(l_red, reduce_dep, 1.0)

    # Section 4 cold case (:1131-1224)
    l4 = _or(_or(llqi, llqs), llqg)
    t_le_t0 = sw.tle(tg <= t0, tg - t0)
    cold = _and(l4, t_le_t0)
    ci = _and(cold, llqi)
    zqvsidiff = qvg - zqvsi
    sat_i = jnp.abs(qvg) + jnp.abs(zqvsi)            # comparison scale of qv vs qsat_ice
    zsvmax = zqvsidiff * zdtr
    znin = sw.min(x["zninc"], c["znimax"])
    zeff = sw.min(_exp(c["stick_exp"] * (tg - t0)), 1.0)
    zeff = sw.max(sw.max(zeff, c["zceff_min"]), c["zceff_fac"] * (tg - c["tmin_iceautoconv"]))
    sagg = w(ci, zeff * qig * zcagg * exp_axp, zero)
    sagg2 = w(ci, zeff * qig * c["zcagg_g"] * zelnrimexp_g, zero)
    siau = w(ci, zeff * c["zciau"] * sw.pos(_fmax(qig - c["qi0"], 0.0), qig - c["qi0"],
                                            jnp.abs(qig) + jnp.abs(c["qi0"])), zero)
    zmi = icon_crystal_mass(sw, c, rhog, qig, znin)

    znid = rhog * qig / zmi
    kdep = zcidep * znid * _exp(c["dep_exp"] * _log(zmi))
    sidep_c = kdep * zqvsidiff
    zsimax = w(ci, zzai * z1orhog * zdtr, zero)
    dep_pos = sw.gt("comparison_rel_width", sidep_c > 0.0, sidep_c, jnp.abs(kdep) * sat_i)
    dep_neg = sw.gt("comparison_rel_width", sidep_c < 0.0, -sidep_c, jnp.abs(kdep) * sat_i)
    zsvidep = w(_and(ci, dep_pos), sw.min(sidep_c * reduce_dep, zsvmax), zero)
    zsvisub = w(_and(ci, _not(dep_pos), dep_neg), -sw.max(sw.max(sidep_c, zsvmax), -zsimax), zero)
    zztau = c["sdau_fac"] * (_exp(c["sdau_exp"] * _log(c["zmsmin"] / zmi)) - 1.0)
    sdau = w(ci, zsvidep / zztau, zero)
    sicri = w(ci, c["zcicri"] * qig * zeln7o8qrk, zero)
    qs_dep = sw.pres(qsg > c["qs_dep_min"], qsg, c["qs_dep_min"])
    srcri = w(_and(ci, qs_dep), c["zcrcri"] * (qig / zmi) * zeln13o8qrk, zero)
    zxfac = 1.0 + zbsdep * _exp(c["ccsdxp"] * _log(zcslam))
    yl = zcslam + c["zeps"]
    kssd = zcsdep * zxfac / (yl * yl)
    ssdep_c = zcsdep * zxfac * zqvsidiff / (yl * yl)
    ssd_scale = jnp.abs(kssd) * sat_i
    ssdep_c = w(sw.gt("comparison_rel_width", ssdep_c > 0.0, ssdep_c, ssd_scale), ssdep_c * reduce_dep, ssdep_c)
    ssdep_c = snow_dep_cap(sw, ssdep_c, zsvmax, zsvidep)
    ssdep_c = w(_not(qs_dep), -sw.pos(-_fmin(ssdep_c, 0.0), -ssdep_c, ssd_scale), ssdep_c)
    sgdep_c = ((c["sgdep_a"] - c["sgdep_b"] * tg + c["sgdep_c"] / ppg + c["sgdep_d"] * ppg)
               * zqvsidiff * zeln6qgk)
    zsisum = siau + sagg + sagg2 + sicri + zsvisub
    den = sw.max(zsimax, zsisum)
    zcorr = w(sw.gt("comparison_rel_width", zsimax > 0.0, zsimax, jnp.abs(zsimax)),
              zsimax / sw.safe(den, den > 0.0), 0.0)
    # as lim3: every rate limited here is 0 outside cold (ci is inside cold),
    # and the sublimation floors below bind only where the rate is negative
    lim4 = True if sw.diff else cold
    sidep = w(lim4, zsvidep - zcorr * zsvisub, zero)
    siau, sagg = w(lim4, zcorr * siau, siau), w(lim4, zcorr * sagg, sagg)
    sagg2, sicri = w(lim4, zcorr * sagg2, sagg2), w(lim4, zcorr * sicri, sicri)
    neg = True if sw.diff else sw.cgt(zqvsidiff < 0.0, zqvsi, qvg)
    ssdep_c = w(neg, sw.max(ssdep_c, -zssmax), ssdep_c)
    sgdep_c = w(neg, sw.max(sgdep_c, -zsgmax), sgdep_c)
    # Section 5 warm case (:1225-1285)
    warm = _and(l4, _not(t_le_t0))
    simelt = w(warm, zzai * z1orhog * zdtr, zero)
    qsw0 = c["zpvsw0"] / (rhog * c["r_v"] * t0)
    zqvsw0diff = qvg - qsw0
    mw = sw.tgt(tg > (t0 - c["ztcrit"] * zqvsw0diff), tg - (t0 - c["ztcrit"] * zqvsw0diff))
    melt = _and(warm, mw)
    zx1 = (tg - t0) + c["zasmel"] * zqvsw0diff
    ssmelt = sw.min((c["ssmelt_a"] / ppg + c["ssmelt_b"]) * zx1 * zeln8qsk, zssmax)
    sgmelt = sw.min((c["sgmelt_a"] / ppg + c["sgmelt_b"]) * zx1 * zeln6qgk, zsgmax)
    ssdep_w = (c["ssdepw_a"] / ppg + c["ssdepw_b"]) * zqvsw0diff * zeln8qsk
    sgdep_w = (c["sgdepw_a"] - ppg * c["sgdepw_b"]) * zqvsw0diff * zeln6qgk
    evm = sw.cgt(zqvsw0diff < 0.0, qsw0, qvg)
    ssdep_m = sw.max(-zssmax, ssdep_w)
    sgdep_m = sw.max(-zsgmax, sgdep_w)
    ssmelt_m = sw.pos(_fmax(ssmelt + ssdep_m, 0.0), ssmelt + ssdep_m, jnp.abs(ssmelt) + jnp.abs(ssdep_m))
    sgmelt_m = sw.pos(_fmax(sgmelt + sgdep_m, 0.0), sgmelt + sgdep_m, jnp.abs(sgmelt) + jnp.abs(sgdep_m))
    zqvsw = qsat_rho(_exp, c["c1es"], c["c3les"], c["c4les"], t0, c["r_v"], tg, rhog)
    zqvsidiff_w = qvg - zqvsw
    ssdep_e = sw.max(-zssmax, (c["ssdepe_a"] - ppg * c["ssdepe_b"]) * zqvsidiff_w * zeln8qsk)
    sgdep_e = sw.max(-zsgmax, (c["sgdepe_a"] - ppg * c["sgdepe_b"]) * zqvsidiff_w * zeln6qgk)
    ssmelt = w(melt, w(evm, ssmelt_m, ssmelt), zero)
    sgmelt = w(melt, w(evm, sgmelt_m, sgmelt), zero)
    sconr = w(_and(melt, _not(evm)), ssdep_w + sgdep_w, zero)
    ssdep = _cold_warm_dep(l4, t_le_t0, mw, evm, ssdep_c, ssdep_m, ssdep_e)
    sgdep = _cold_warm_dep(l4, t_le_t0, mw, evm, sgdep_c, sgdep_m, sgdep_e)

    # Section 6: rain evaporation (:1293-1320)
    # D27: the ramp sits on the subsaturated side (no negative evaporation)
    l6 = _and(llqr, sw.gt("comparison_rel_width", qvg + qcg <= zqvsw, zqvsw - (qvg + qcg),
                          jnp.abs(qvg + qcg) + jnp.abs(zqvsw)))
    sev = icon_rain_evaporation(_exp, sw, c, zbev, zcev, lnqrk, tg, qvg, zqvsw, l6)

    srfrz = w(_and(l6, t_gt_thn, t_lt_trfrz), srfrz_ic, srfrz)
    srfrz = w(_and(l6, _not(t_gt_thn)), zsrmax, srfrz)

    # Section 7 (:1327-1376)
    zsrsum = sev + srfrz + srcri
    den = sw.max(zsrmax, zsrsum)
    zcorr = w(sw.gt("comparison_rel_width", zsrsum > 0.0, zsrsum,
                    jnp.abs(sev) + jnp.abs(srfrz) + jnp.abs(srcri)),
              zsrmax / sw.safe(den, den > 0.0), 1.0)
    sev, srfrz, srcri = zcorr * sev, zcorr * srfrz, zcorr * srcri
    sub = sw.le("comparison_rel_width", ssdep <= 0.0, ssdep,
                jnp.abs(ssmelt) + jnp.abs(sconsg) + jnp.abs(ssdep))
    zsssum = w(sub, ssmelt + sconsg - ssdep, ssmelt + sconsg)
    den = sw.max(zssmax, zsssum)
    zcorr = w(sw.gt("comparison_rel_width", zsssum > 0.0, zsssum,
                    jnp.abs(ssmelt) + jnp.abs(sconsg) + jnp.abs(ssdep)),
              zssmax / sw.safe(den, den > 0.0), 1.0)
    ssmelt, sconsg = zcorr * ssmelt, zcorr * sconsg
    ssdep = w(sub, zcorr * ssdep, ssdep)
    zqvt = sev - sidep - ssdep - sgdep - snuc - sconr
    zqct = simelt - scau - scfrz - scac - sshed - srim - srim2
    zqit = snuc + scfrz - simelt - sicri + sidep - sdau - sagg - sagg2 - siau
    zqrt = scau + sshed + scac + ssmelt + sgmelt - sev - srcri - srfrz + sconr
    zqst = siau + sdau - ssmelt + srim + ssdep + sagg - sconsg
    zqgt = sagg2 - sgmelt + sicri + srcri + sgdep + srfrz + srim2 + sconsg
    ztt = c["z_heat_cap_r"] * (zlhv * (zqct + zqrt) + zlhs * (zqit + zqst + zqgt))

    def clip0(za, zt, zim):
        x_ = (za * z1orhog + zt * zdt) * zim
        return _clip_q(sw, _fmax(0.0, x_), x_, (jnp.abs(za * z1orhog) + jnp.abs(zt * zdt)) * zim)

    qig = clip0(zzai, zqit, zimi)
    qrg = clip0(zzar, zqrt, zimr)
    qsg = clip0(zzas, zqst, zims)
    qgg = clip0(zzag, zqgt, zimg)

    # Section 10 (:1383-1455)
    def flux(q, v):
        f = q * rhog * v
        return w(_not(sw.pres(~(f <= zqmin), f, zqmin)), zero, f)



    zprvr, zprvs = flux(qrg, zvzr), flux(qsg, zvzs)
    zprvg, zprvi = flux(qgg, zvzg), flux(qig, zvzi)
    nzvzr = icon_fall_speed(_exp, sw, c, qrg + x["qr_dn"], rhog, zvz0r, c["zvzxp"], zrho1o2)
    nzvzs = icon_fall_speed(_exp, sw, c, qsg + x["qs_dn"], rhog, zvz0s, c["ccswxp"], zrho1o2)
    nzvzg = icon_fall_speed(_exp, sw, c, qgg + x["qg_dn"], rhog, c["zvz0g"], c["zexpsedg"], zrho1o2)
    nzvzi = icon_fall_speed(_exp, sw, c, qig + x["qi_dn"], rhog, c["zvz0i"], c["zbvi"], zrhofac_qi)
    prr = 0.5 * (qrg * rhog * zvzr + zpkr)
    prs = 0.5 * (rhog * qsg * zvzs + zpks)
    pri = 0.5 * (rhog * qig * zvzi + zpki)
    prg = 0.5 * (qgg * rhog * zvzg + zpkg)
    if opts["ldass_lhn"]:
        qrsflux = 0.5 * (zprvr + zprvs + zprvg + zprvi + zpkr + zpks + zpkg + zpki)
        qrsflux = w(last, prr + prs + prg, qrsflux)
    else:
        qrsflux = x["qrsflux"]
    qv_new = qvg + zqvt * zdt
    qc_new = qcg + zqct * zdt
    # the four species are already >= 0 (clip0): ICON's second MAX(0, .) is the identity there
    def max0(q):   # V14: the clip output is >= 0; at q == 0 pass q through (derivative 1)
        return jnp.where(q == 0.0, q, _fmax(0.0, q)) if sw.w["positive_part_rel_width"] > 0 else _fmax(0.0, q)
    out = dict(qr=max0(qrg), qs=max0(qsg), qi=max0(qig), qg=max0(qgg),
               t=tg + ztt * zdt,
               qv=_clip_q(sw, _fmax(0.0, qv_new), qv_new, jnp.abs(qvg) + jnp.abs(zqvt * zdt)),
               qc=_clip_q(sw, _fmax(0.0, qc_new), qc_new, jnp.abs(qcg) + jnp.abs(zqct * zdt)),
               qrsflux=qrsflux, prr=prr, prs=prs, pri=pri, prg=prg)
    new = dict(zpkr=zpkr, zpks=zpks, zpkg=zpkg, zpki=zpki,
               zprvr=w(last, carry["zprvr"], zprvr), zprvs=w(last, carry["zprvs"], zprvs),
               zprvg=w(last, carry["zprvg"], zprvg), zprvi=w(last, carry["zprvi"], zprvi),
               zvzr=w(last, zvzr, nzvzr), zvzs=w(last, zvzs, nzvzs),
               zvzg=w(last, zvzg, nzvzg), zvzi=w(last, zvzi, nzvzi),
               dist_cldtop=dist, zqvsw_up=zqvsw,
               qv_up=out["qv"], qc_up=out["qc"], qi_up=out["qi"], qs_up=out["qs"], qg_up=out["qg"])
    return new, out


_CARRY = ("zpkr", "zpks", "zpkg", "zpki", "zprvr", "zprvs", "zprvg", "zprvi", "zvzr", "zvzs",
          "zvzg", "zvzi", "dist_cldtop", "zqvsw_up", "qv_up", "qc_up", "qi_up", "qs_up", "qg_up")


def icon_1mom_column(level, carry_names, sedimenting, c, opts, sw, col):
    """Levels k_start..nlev-1 of one column, top to bottom (the Fortran k-loop)."""
    nk = col["t"].shape[0]
    nxt = {f"{q}_dn": jnp.concatenate([col[q][1:], col[q][-1:]]) for q in sedimenting}
    idx = jnp.arange(nk)
    xs = dict(col, **nxt, first=idx == 0, last=idx == nk - 1)
    carry = {k: jnp.zeros((), col["t"].dtype) for k in carry_names}
    _, out = jax.lax.scan(lambda cr, x: level(c, opts, sw, cr, x), carry, xs)
    return out


def _column(c, opts, sw, col):
    return icon_1mom_column(_level, _CARRY, ("qr", "qs", "qg", "qi"), c, opts, sw, col)


def icon_1mom_bounds(fields, widths, iv_start, iv_end, k_start, name):
    """Validate the static ICON one-moment switches and active domain."""
    if set(widths) != set(_HARD_FIELDS):
        raise ValueError(f"{name}: widths must name exactly {_HARD_FIELDS}, got {sorted(widths)}")
    for k, v in widths.items():
        validate_smoothing_width(f"{name} widths[{k!r}]", v)
    sw = _Switches(widths)
    f = fields
    ncol, nlev = f.t.shape
    if not (0 <= iv_start <= ncol and 0 <= iv_end <= ncol and 0 <= k_start <= nlev):
        raise ValueError(f"{name}: bounds iv [{iv_start}, {iv_end}) k [{k_start}, {nlev}) "
                         f"outside the [{ncol}, {nlev}] arrays")
    return sw, ncol, nlev


def icon_1mom_dtype(f, name):
    """Require the uniform REAL(wp) dtype of ICON fields."""
    if not jnp.issubdtype(jnp.asarray(f.t).dtype, jnp.floating):
        raise ValueError(f"{name}: t must have a floating dtype; got {jnp.asarray(f.t).dtype}")
    # ICON is all REAL(wp): a float field of another dtype than t broke the scan carry with a
    # TypeError (review round 4, codex 3, job 11744453; vote V31: refuse, never cast)
    mixed = {k: str(jnp.asarray(v).dtype) for k, v in f._asdict().items()
             if v is not None and jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating)
             and jnp.asarray(v).dtype != jnp.asarray(f.t).dtype}
    if mixed:
        raise ValueError(f"{name}: every float field must have t's dtype {jnp.asarray(f.t).dtype}; got {mixed}")


def icon_1mom_call_coefficients(dtype, coefs, zdt, qi0, qc0, l_cv):
    """Prepare the per-call coefficients in the state dtype."""
    c = {k: jnp.asarray(v, dtype=dtype) for k, v in coefs.items()}
    c.update(zdt=jnp.asarray(zdt, dtype), qi0=jnp.asarray(qi0, dtype),
             qc0=jnp.asarray(qc0, dtype))
    c["zdtr"] = 1.0 / c["zdt"]
    c["z_heat_cap_r"] = c["cvdr"] if l_cv else c["cpdr"]
    return c


def icon_1mom_update(f, out, cs, ks, c, sw, ldass_lhn, ldiag_ttend, ldiag_qtend, species, surface):
    """Write active state and pseudo-tendencies, preserving inactive buffers."""
    upd = {k: getattr(f, k).at[cs, ks].set(out[k]) for k in species}
    upd["qrsflux"] = f.qrsflux.at[cs, ks].set(out["qrsflux"]) if ldass_lhn else f.qrsflux
    for k, g in surface:
        upd[g] = getattr(f, g).at[cs].set(out[k][:, -1])
    return icon_1mom_tendencies(f, upd, cs, ks, c["zdtr"], sw, ldiag_ttend, ldiag_qtend,
                                ("qv", "qc", "qi", "qr", "qs"))


def icon_1mom_tendencies(f, upd, cs, ks, zdtr, sw, ldiag_ttend, ldiag_qtend, moisture):
    """Write the requested ICON pseudo-tendencies to their diagnostic subdomain."""
    if ldiag_ttend:
        upd["ddt_tend_t"] = f.ddt_tend_t.at[cs, ks].set((upd["t"][cs, ks] - f.t[cs, ks]) * zdtr)
    if ldiag_qtend:
        for q in moisture:
            qin = getattr(f, q)[cs, ks]
            lo, dq = -qin * zdtr, (upd[q][cs, ks] - qin) * zdtr
            # dq >= lo always (q_out >= 0, rounding monotone): differentiable mode puts dq
            # first so the q_in == q_out == 0 tie takes the state branch's derivative
            # (gfortran keeps the first operand at ties; review round 3, C7, vote V24)
            tend = _fmax(dq, lo) if sw.w["positive_part_rel_width"] > 0 else _fmax(lo, dq)
            upd[f"ddt_tend_{q}"] = getattr(f, f"ddt_tend_{q}").at[cs, ks].set(tend)
    return f._replace(**upd)


def icon_graupel(fields: IconGraupelFields, coefs: dict, *, zdt, qi0, qc0, iv_start: int,
                 iv_end: int, k_start: int, use3dcdnc: bool, l_cv: bool, ldass_lhn: bool,
                 ldiag_ttend: bool, ldiag_qtend: bool, ithermo_water: int,
                 lvariable_rain_n0: bool, widths: dict) -> IconGraupelFields:
    """One ``graupel_run`` call; returns the fields with every INOUT/OUT array
    updated.  Pass ``coefs`` (from :func:`icon_graupel_coefficients`) and the
    scalars as jit ARGUMENTS, not closure constants (see module docstring);
    ``lvariable_rain_n0`` is the static flag of the config the coefficients
    were built from (a mismatch with ``coefs["lvariable_rain_n0"]`` raises when
    ``coefs`` is concrete; under tracing it cannot be checked).  An empty
    range (``iv_start >= iv_end`` or ``k_start == nlev``) returns ``fields``
    unchanged, as ICON's loops then run zero times, except that an empty k-range
    still zeroes ``pr*_gsp`` of the active columns (ICON's flux reset runs
    before the k-loop).  ``qnc3d`` may be None when ``use3dcdnc`` is False
    (ICON: OPTIONAL, read only in 3-D CDNC mode).  ``widths`` (static): :func:`icon_graupel_widths` of
    the config (RULE 5 smooth default) or :data:`ICON_GRAUPEL_HARD_LIMIT`
    (the oracle's hard form)."""
    f = fields
    sw, ncol, nlev = icon_1mom_bounds(f, widths, iv_start, iv_end, k_start, "icon_graupel")
    if ("rain_n0_variable" in coefs) != bool(lvariable_rain_n0):   # key presence is static under jit
        raise ValueError(f"icon_graupel: lvariable_rain_n0={lvariable_rain_n0} but the coefficients were "
                         f"built with lvariable_rain_n0={'rain_n0_variable' in coefs}")
    if use3dcdnc and f.qnc3d is None:
        raise ValueError("icon_graupel: use3dcdnc=True needs qnc3d (it may be None only in 1-D CDNC mode)")
    icon_1mom_dtype(f, "icon_graupel")
    if iv_start >= iv_end:   # ICON: zero column iterations, nothing written
        return f
    if k_start >= nlev:      # ICON still clears the active columns' surface fluxes (gscp_graupel.f90:556-575)
        cs = slice(iv_start, iv_end)
        return f._replace(**{g: getattr(f, g).at[cs].set(0.0)
                             for g in ("prr_gsp", "prs_gsp", "pri_gsp", "prg_gsp")})
    c = icon_1mom_call_coefficients(f.t.dtype, coefs, zdt, qi0, qc0, l_cv)
    opts = dict(lvariable_lh=ithermo_water != 0, lvariable_rain_n0=bool(lvariable_rain_n0),
                use3dcdnc=bool(use3dcdnc), ldass_lhn=bool(ldass_lhn))
    cs, ks = slice(iv_start, iv_end), slice(k_start, None)
    col = {k: getattr(f, k)[cs, ks] for k in ("t", "p", "rho", "dz", "qv", "qc", "qi", "qr",
                                              "qs", "qg", "zninc", "qrsflux") + (("qnc3d",) if use3dcdnc else ())}
    col["qnc"] = jnp.broadcast_to(f.qnc[cs, None], col["t"].shape)
    out = jax.vmap(lambda cl: _column(c, opts, sw, cl))(col)
    return icon_1mom_update(f, out, cs, ks, c, sw, ldass_lhn, ldiag_ttend, ldiag_qtend,
                            ("t", "qv", "qc", "qi", "qr", "qs", "qg"),
                            (("prr", "prr_gsp"), ("prs", "prs_gsp"), ("pri", "pri_gsp"), ("prg", "prg_gsp")))


def icon_graupel_microphysics(
    T: jax.Array,
    q_v: jax.Array,
    hydrometeors: HydrometeorState,
    p_full: jax.Array,
    p_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dt: float,
    config: IconGraupelConfig = IconGraupelConfig(),
) -> MicrophysicsOutput:
    """The ``microphysics="icon_graupel"`` backend: saturation adjustment ->
    ``graupel_run`` -> saturation adjustment, the order ICON's NWP driver runs
    them (satad #1 ``mo_nh_interface_nwp.f90:672-708``, ``graupel_run``
    ``mo_nwp_gscp_interface.f90:469-510``, satad #2 ``:1010-1041``).

    Both adjustments are the repo's :func:`_warm_rain.saturation_adjustment_gsam`
    (user decision 2026-12-15), with ``config.gsam_satadj_*``; graupel runs with
    :func:`icon_graupel_widths` of ``config``.  ``graupel_run`` gets what the
    driver passes with the namelist defaults: ``qnc`` = ``cloud_num``
    (``icpl_aero_gscp = 0``), ``zninc`` = Cooper on the adjusted temperature
    (``icpl_aero_ice = 0``, :342-411), all columns and levels, ``l_cv``,
    ``qi0``, ``qc0`` and ``ithermo_water`` from ``config``, no LHN flux, no
    tendency diagnostics.  ``hydrometeors.N_*`` and ``p_half`` are not read.

    Precipitation = rain + snow + ice + graupel surface fluxes (ICON's
    ``prec_gsp_rate`` leaves out ice, vote V42 Q8); ``precip_frozen`` = snow +
    ice + graupel.  These are graupel's surface rates, the mean of the old and
    new sedimentation flux (gscp_graupel.f90:1430), so precipitation * dt is
    NOT the column's water loss in one call (ICON's own non-closure; measured
    in ``port/RULES.md``).  ``dz``, ``p_full`` and ``rho`` are cast to
    ``T.dtype`` (graupel refuses mixed dtypes; vote R2).  ``l_cv`` defaults to
    False (c_pd heating, vote R1); ICON NWP runs True.

    KNOWN DIFFERENCE vs ICON's sequence (vote V42 Q11/Q12; measured against the
    compiled ICON satad -> graupel -> satad in ``port/RULES.md``): ICON's satad
    adjusts at constant density with ``cvd`` and ``qsat_rho``, the repo's at
    constant pressure with ``c_pd`` and the repo saturation curve (with a
    ``p < 5000 Pa`` gate ICON does not have); ICON runs turbulence and surface
    between satad #1 and graupel and rediagnoses the pressure after satad #1
    (this call passes ``p_full`` unchanged); ICON's moist physics starts at
    ``kstart_moist`` (``htop_moist_proc`` = 22.5 km), this call at the top.
    The adjustment condenses nothing at or below saturation (one-sided
    smooth forms since 2026-12-16), so a fully dry column stays exactly dry
    (``port/dry_column_probe.py``: 0 water created over 1000 calls; the
    softplus forms used before created 9.0e-4 kg/m^2 on the first call).  The
    adjustment's 5000 Pa gate is a sigmoid (``gsam_satadj_p_min_width_pa``):
    half weight at 5000 Pa, fading out below, so the state can leave there
    supersaturated.
    """
    del p_half
    dz, p_full, rho = (jnp.asarray(x, T.dtype) for x in (dz, p_full, rho))   # vote R2
    sat = dict(excess_sharpness=config.gsam_satadj_excess_sharpness,
               qc_floor_sharpness=config.gsam_satadj_qc_floor_sharpness,
               p_min_width_pa=config.gsam_satadj_p_min_width_pa)
    t1, qv1, qc1 = saturation_adjustment_gsam(T, q_v, hydrometeors.q_c, p_full, **sat)
    ncol = T.shape[0]
    z2, z1 = jnp.zeros_like(T), jnp.zeros((ncol,), T.dtype)
    fields = IconGraupelFields(
        dz=dz, t=t1, p=p_full, rho=rho, qv=qv1, qc=qc1, qi=hydrometeors.q_i,
        qr=hydrometeors.q_r, qs=hydrometeors.q_s, qg=hydrometeors.q_g,
        qnc=jnp.full((ncol,), _ICON_CLOUD_NUM, T.dtype), qnc3d=None,
        zninc=_COOPER_A * jnp.exp(_COOPER_B * (constants.T_freeze - t1)),
        prr_gsp=z1, prs_gsp=z1, pri_gsp=z1, prg_gsp=z1, qrsflux=z2,
        ddt_tend_t=z2, ddt_tend_qv=z2, ddt_tend_qc=z2, ddt_tend_qi=z2,
        ddt_tend_qr=z2, ddt_tend_qs=z2)
    g = icon_graupel(fields, icon_graupel_coefficients(config), zdt=dt, qi0=config.qi0,
                     qc0=config.qc0, iv_start=0, iv_end=ncol, k_start=0, use3dcdnc=False,
                     l_cv=config.l_cv, ldass_lhn=False, ldiag_ttend=False, ldiag_qtend=False,
                     ithermo_water=config.ithermo_water,
                     lvariable_rain_n0=config.lvariable_rain_n0,
                     widths=icon_graupel_widths(config))
    t2, qv2, qc2 = saturation_adjustment_gsam(g.t, g.qv, g.qc, p_full, **sat)
    frozen = g.prs_gsp + g.pri_gsp + g.prg_gsp
    return MicrophysicsOutput(
        dT_dt=(t2 - T) / dt,
        dq_v_dt=(qv2 - q_v) / dt,
        dq_c_dt=(qc2 - hydrometeors.q_c) / dt,
        dq_r_dt=(g.qr - hydrometeors.q_r) / dt,
        dq_i_dt=(g.qi - hydrometeors.q_i) / dt,
        dq_s_dt=(g.qs - hydrometeors.q_s) / dt,
        dq_g_dt=(g.qg - hydrometeors.q_g) / dt,
        dN_c_dt=z2, dN_r_dt=z2, dN_i_dt=z2,
        precipitation=g.prr_gsp + frozen,
        precip_frozen=frozen,
    )
