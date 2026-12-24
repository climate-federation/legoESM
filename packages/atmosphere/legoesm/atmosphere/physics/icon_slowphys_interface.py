"""ICON 2026.10 NWP slow-physics interface arithmetic (convection, SSO, cloud cover).

ORACLE.  ICON release-2026.10-public 7de853356c, the lines ICON's *interface* routines
apply around three schemes that are converted elsewhere in this package:

* ``mo_nwp_conv_interface.f90`` (``nwp_convection``): the inputs of ``cumastrn``
  (:284-347) and the post-processing of its output (:654-814);
* ``mo_nwp_gw_interface.f90`` (``nwp_gwdrag``): the height-dependent limit of the SSO
  wind tendencies (:117-129) and its application (:180-205);
* ``mo_nwp_cldcov_interface.f90`` (``nwp_cldcov``, ``nwp_cldcov_sanity_check``): the
  reset above ``kstart_moist`` (:229-240) and the total-water sanity check (:512-571);
* ``mo_util_phys.f90`` ``nwp_con_gust`` (:140-154), called at conv :787.

Every function is ICON's arithmetic in ICON's evaluation order.  With
``IconSlowphysConfig(**ICON_SLOWPHYS_HARD_LIMIT)`` (all widths 0), in fp64 on the CPU and with
``XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"``, it matches the
compiled oracle bitwise on its 25 banked calls; with the 14 calls of the non-orographic drag
(existing ``wms_drag``) the comparison counts 173 of 173 items
(``.physics-validator/icon_oracle/nwp_slowphys_interface_postproc``, RULES.md there).  Without
these flags XLA fuses and rewrites operations: 146 of 173 items stay bitwise (14 of the other
27 belong to the existing ``wms_drag``) and the rest differ by round-off, in the outputs of
this module by at most 2.7e-16 of the array's largest value and 6e-14 of the cell itself
(Xeon Gold 6226R).  The DEFAULT config is the smooth differentiable form (CLAUDE.md RULE 5).
Standalone kernels: nothing is wired, no scheme selector reads this module.  The
schemes themselves (``cumastrn``, ``sso``, the cloud-cover schemes) are plain inputs.

Arrays are ``[ncol, nlev]`` with level 0 at the model top; ``w`` has ``nlev + 1`` half
levels.  ``kstart_moist`` and the level-index arrays ``mtop_con``, ``k850``, ``k950``
are 1-based, as in ICON (the repository's ICON convection port also counts from 1; it
does not return ``k850``, which ICON sets in mo_nwp_phy_init.f90:1368-1387).
Tracer tendencies of convection (``ddt_q*``) are density-weighted [kg m-3 s-1], as
``cumastrn`` returns them (``ptenrhoq`` ...).  Temperature tendencies leave
:func:`icon_conv_temperature_tendency` at CONSTANT VOLUME (factor cpd/cvd), ICON's
dynamical-core convention.

MIN / MAX follow gfortran 10.2 at -O0, one ``minsd`` / ``maxsd`` per call site
(``icon_switches.fmin_gf10`` / ``fmax_gf10(p, q)``; ``p`` per site from the oracle's
disassembly, ``banked/minmax_sites.txt``); the order shows on signed zeros and NaN.

Not here, already in the repository: the top-layer factor and the 0.05 m/s2 cap of the
non-orographic drag (gw :255-277) are ``top_layer_factor`` and ``tendency_cap_m_s2`` of
``gravity_wave_drag/ifs_wms.py::wms_drag``; the oracle comparison proves that on the
same fixtures.

KNOWN DIFFERENCES
  1. SMOOTH DEFAULT.  Each branch on model state is a smooth function that equals ICON's hard
     form outside a narrow band and has a continuous slope wherever that band has a width; the
     width field that recovers ICON at 0 is named first.
     In brackets the largest recorded gap at the default width, |smooth - ICON| over the
     fixture's largest value of that output, on columns placed inside the band
     (tests/atmosphere/icon_slowphys_interface_smooth_gaps.json has every column):

     * ``detrainment_width`` (1e-12 kg m-3 s-1): the test ``ddt_qi > 0`` of the
       ice-to-liquid re-partition [6.3e-7 of ddt_qi]; no realistic fixture cell is that small.
     * ``temperature_width_K`` (0.1 K): ``MIN(0, T(mtop_con) - 256.15)`` [3.5e-3 of ddt_qi];
       ``MAX(0, T(k950) - 273.15)`` and ``MAX(0, t_2m - 274.65)`` [2.8e-2 of snow, 9.4e-3 of rain].
     * ``limiter_rel_width`` (0.01): ``MIN(1, 0.25 (T - 256.15))`` [2.5e-3 of ddt_qi];
       ``MIN(1, convfac)`` [2.8e-3 of snow]; ``MIN(1, 0.5 z_ddspeed)`` [2.5e-3 of the gust]; the
       running maxima [5.0e-3]; the SSO cap [2.5e-3]; ``qv_tot < 0.1 qv`` [2.5e-3 of qv_tot];
       ``MAX(zcldlim, qc_tot + qi_tot)`` [2.8e-6 of qi_tot].
     * ``positive_part_rel_width`` (0.01): ``MAX(0, wfac)`` [1.4e-3 of ddt_qi]; the gust's
       ``MAX(0, V850 - V950)`` [1.7e-2 of the gust, on a realistic convection column]; the clips
       ``MAX(0, qc_tot + ...)``, ``MAX(0, qi_tot + ...)`` [4.8e-4].
     * ``presence_width`` (1e-9 kg/kg): removal of clouds with ``qc_tot + qi_tot < 1e-8``: between
       0.9e-8 and 1e-8 kg/kg part of the cloud survives, nearly all of it just below 1e-8, where
       ICON sets it to 0 [0.97 of the cover; at most 1e-8 kg/kg of condensate, which in a fixture
       of clouds near 1e-8 kg/kg is 8.1e-3 of qv_tot, 1.4 of qc_tot and 2.0 of qi_tot].

     Not changed by the smoothing (to rounding): the sums ``ddt_qc + ddt_qi`` and rain + snow.
     Kept: ``|tendency| <= ssolim``, ``qv_tot >= 0.1 qv``, and a running maximum that never
     decreases nor passes the true one.
     Broken: the total water of the diagnosed cloud.  Inside the band of the two clips it is
     short by up to 0.3 % of that phase's condensate.  For condensate below about 1.01 zcldlim up
     to 3e-11 kg/kg appear on top of ICON's own surplus: where the floor of the ice share exceeds
     the condensate, a phase that is (nearly) absent is charged a part of the vapour deficit and
     the clip refuses it (ICON: 2.8e-10 kg/kg in fixture cldcov_synth); the smooth floor and the smooth
     vapour limiter each make that part a little larger.  The bound holds in fp64; in fp32 rounding
     alone moves total water by more (1.54e-9 kg/kg is the largest of 400000 random cells with qv
     up to 1e-2; no bound), in ICON's hard form too.
     Slopes: a one-sided band starts with slope 0 and must reach ICON's value at its end, so
     inside it the slope exceeds ICON's, up to about 4/3 times (positive parts) and 27/16 times
     (the ice-tendency gate, the running maxima); for 0 < ddt_qi < 1e-12 and wfac > 16/27 the
     returned ice tendency can fall while the input rises.
     Zero operands: a relative band closes where both operands are exactly 0 (a running maximum
     before any lightning, a phase absent from the cloud).  The value is ICON's; the function
     has a corner there and AD returns a finite convention: the derivative of the stored
     maximum, and for the absent phase that of the clip's argument (``icon_switches.clip_q``).
  2. Not smoothed (votes C3, C10): ``ktype == 1`` and the level indices ``mtop_con``, ``k850``,
     ``k950`` are integers from the convection scheme and carry no gradient, so the gust still
     jumps when the scheme changes type.  Two tests on real values stay exact because they
     separate two equal values: ``temp > 256.15 K``, and ``qv_tot < qv_new`` (the vapour limiter
     acts, vote W10) as long as the scheme's condensate is not negative; a negative one would jump
     to 0 there, as in ICON.
     The wind speeds keep their cone at zero wind (value 0, derivative set to 0 there).
  3. Level indices outside 1..nlev are clipped into range in the gather.  ICON reads
     ``temp(mtop_con)`` only where ice is re-partitioned and the wind levels only where
     ``ktype == 1`` (there an index outside the arrays is undefined behaviour in ICON);
     elsewhere the gathered value is not used.
  4. No padding columns: every column is computed (ICON's ``i_startidx..i_endidx``).
  5. ``icon_sso_tendency_limit`` runs on the host (numpy, ``math.exp`` = the C library's
     ``exp`` that gfortran calls): the nominal heights ``vct_a`` are static geometry
     and cannot be a traced value.
  6. ICON's SBM branch (conv :721-757) subtracts the rain, ice and snow latent terms
     with the sign opposite to the cloud-water term; ported as written.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.clouds.icon_cloud_cover import IconCloudCoverConfig
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches, and_, clip_q, fmax_gf10, fmin_gf10, if_)
from legoesm.core.profile_metrics import safe_sqrt_nan
from legoesm.core.smooth import (
    max_rel, min_rel, positive_part_rel, step_rel, validate_smoothing_width)

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON 2026.10 NWP interface arithmetic around convection (cumastrn inputs, "
        "detrained ice to liquid, rain/snow split, gust), the SSO tendency limit and the "
        "cloud-cover total-water sanity check."
    ),
    "inputs": {
        "w": "m/s (half levels, positive up)", "rho": "kg/m3", "temp": "K", "u": "m/s", "v": "m/s",
        "ddt_qv_adv": "kg/kg/s", "ddt_qv_turb": "kg/kg/s", "ddt_temp_radsw": "K/s",
        "ddt_temp_radlw": "K/s", "ddt_temp_turb": "K/s", "ddt_temp_dyn": "K/s",
        "qv": "kg/kg", "qc": "kg/kg", "qi": "kg/kg", "qhfl_s": "kg/m2/s", "shfl_s": "W/m2",
        "z_dtdt": "K/s", "z_dtdt_sv": "K/s", "ddt_temp_pconv": "K/s",
        "ddt_qv": "kg/m3/s", "ddt_qc": "kg/m3/s", "ddt_qi": "kg/m3/s", "ddt_qr": "kg/m3/s",
        "ddt_qs": "kg/m3/s", "mtop_con": "1-based level", "k850": "1-based level",
        "k950": "1-based level", "ktype": "1 (ICON convection type)", "t_2m": "K",
        "rain_sfc": "kg/m2/s", "snow_sfc": "kg/m2/s", "z_ddspeed": "m/s",
        "lpi_con": "J/kg", "mlpi_con": "J/kg", "lfd_con": "1/km2/day",
        "lpi_con_max": "J/kg", "mlpi_con_max": "J/kg", "lfd_con_max": "1/km2/day",
        "ddt_u_sso": "m/s2", "ddt_v_sso": "m/s2", "vct_a": "m (nominal half-level heights)",
        "clc": "1", "qc_tot": "kg/kg", "qi_tot": "kg/kg",
    },
    "outputs": {
        "z_omega_p": "Pa/s", "z_dtdqv": "kg/kg/s", "z_dtdt": "K/s", "z_plitot": "kg/kg",
        "z_qhfl": "kg/m2/s", "z_shfl": "W/m2", "ddt_temp_pconv": "K/s (constant volume)",
        "ddt_qv": "kg/m3/s", "ddt_qc": "kg/m3/s", "ddt_qi": "kg/m3/s", "ddt_qr": "kg/m3/s",
        "ddt_qs": "kg/m3/s", "rain_con_rate": "kg/m2/s", "snow_con_rate": "kg/m2/s",
        "con_gust": "m/s", "ssolim": "m/s2", "ddt_u_sso": "m/s2", "ddt_v_sso": "m/s2",
        "lpi_con_max": "J/kg", "mlpi_con_max": "J/kg", "lfd_con_max": "1/km2/day",
        "clc": "1", "qv_tot": "kg/kg", "qc_tot": "kg/kg", "qi_tot": "kg/kg",
    },
    "sign_convention": (
        "z up, level 0 at the model top; w positive upward, so z_omega_p = -rho g w is positive "
        "downward; surface fluxes qhfl / shfl positive downward (negative = upward, ICON "
        "turbulence convention); tendencies are d/dt of the named quantity."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c: src/atm_phy_nwp/mo_nwp_conv_interface.f90, "
        "mo_nwp_gw_interface.f90, mo_nwp_cldcov_interface.f90, mo_util_phys.f90 (nwp_con_gust); "
        "Bechtold and Bidlot 2009, ECMWF Newsletter 119 (convective gusts)."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_slowphys_interface_oracle.py: with all widths 0, in fp64 and "
        "under fixed XLA flags, every function bitwise against the compiled ICON oracle on the banked "
        "fixtures (columns on both sides of every switch, on exact ties and inside every smoothing "
        "band); recorded gaps and check_grads per switch at the default."
    ),
}

__param_spec__ = {
    "IconSlowphysConfig": {
        "scheme_key": "atm.icon_slowphys_interface.IconSlowphysConfig",
        "params": {},
        "excluded": {
            "detrainment_width": "RULE 5 smoothing width (numerics), not trainable (vote C2)",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote C7)",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote C3)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote C1)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote C1)",
        },
    },
}

# --- ICON constants (mo_granules_phys.f90:15-22, mo_physical_constants.f90:130), folded as ICON ---
_GRAV = constants.g_icon                    # grav
_CPD = constants.c_pd                       # cpd
_CVD = _CPD - constants.R_d_icon            # cvd = cpd - rd
_ALV = constants.L_v_icon                   # alv
_ALS = constants.L_s_icon                   # als
_ALF = _ALS - _ALV                          # alf = als - alv
_TMELT = constants.T_freeze                 # tmelt

# --- nwp_convection (mo_nwp_conv_interface.f90) ---
_LFOCVD = _ALF / _CVD                       # :188
_LVOCVD = _ALV / _CVD                       # :189
_LSOCVD = _ALS / _CVD                       # :190
_CPDOCVD = _CPD / _CVD                      # :191
_TICEINI = 256.15                           # :192 [K] no ice initiation above
_QHFL_NO_TURB = -(4.79846 * 1.0e-5)         # :290 [kg/m2/s] inwp_turb = 0 (product of two literals)
_SHFL_NO_TURB = -17.0                       # :291 [W/m2]
_T2M_SNOW_OFFSET_K = 1.5                    # :765
_T2M_SNOW = _TMELT + _T2M_SNOW_OFFSET_K     # :765 (tmelt + 1.5), folded by the compiler
_INWP_GSCP_SBM = 8                          # :721
_KTYPE_PENETRATIVE = 1                      # :776

# --- nwp_con_gust (mo_util_phys.f90:151) ---
_CON_GUST_ALPHA = 0.6

# --- nwp_gwdrag, SSO part (mo_nwp_gw_interface.f90) ---
_SSO_LIMIT = 0.05                           # :124-126 [m/s2]
_SSO_LIMIT_TOP_M = 20000.0                  # :123 [m]
_SSO_LIMIT_DECAY_PER_M = 1.0e-4             # :126 [1/m]
_SSO_TOP_LAYER_FACTOR = 0.125               # :186-187

# --- nwp_cldcov_sanity_check (mo_nwp_cldcov_interface.f90, mo_atm_phy_nwp_config.f90:256) ---
_ZCLDLIM = IconCloudCoverConfig().zcldlim   # [kg/kg] one definition in the repository (vote B7)
_QV_TOT_MIN_FRAC = 0.1                      # :553


class IconSlowphysConfig(NamedTuple):
    """RULE 5 smoothing widths (votes C1 to C9); 0 = ICON's hard switch, all of them 0 =
    :data:`ICON_SLOWPHYS_HARD_LIMIT`.  Static (a Python value, not a traced one)."""
    detrainment_width: float = 1.0e-12      # ddt_qi > 0: C1 step over 0 .. this [kg m-3 s-1]
    presence_width: float = 1.0e-9          # cloud removal: C1 step, this far below zcldlim [kg/kg]
    temperature_width_K: float = 0.1        # MAX(0, T - T0) and MIN(0, T - T0): C1 band [K]
    limiter_rel_width: float = 0.01         # MIN/MAX of two quantities: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01   # MAX(0, x): C1 band width*(stated scale)


ICON_SLOWPHYS_HARD_LIMIT = dict.fromkeys(IconSlowphysConfig._fields, 0.0)
_DEFAULT = IconSlowphysConfig()


def _switches(cfg: IconSlowphysConfig) -> Switches:
    for k, v in cfg._asdict().items():
        validate_smoothing_width(f"IconSlowphysConfig.{k}", v)
    return Switches(cfg._asdict())


def _min(sw, p, q):
    """``MIN`` in gfortran 10.2's operand order, or its C1 form (never above the hard one)."""
    w = sw.w["limiter_rel_width"]
    return fmin_gf10(p, q) if w == 0 else min_rel(p, q, w)


def _max(sw, p, q):
    w = sw.w["limiter_rel_width"]
    return fmax_gf10(p, q) if w == 0 else max_rel(p, q, w)


def _pos_kelvin(sw, hard, x):
    """``MAX(0, x)`` of a temperature difference; ``hard`` is ICON's form."""
    w = sw.w["temperature_width_K"]
    return hard if w == 0 else positive_part_rel(x, 1.0, w)


def _running_max(sw, stored, new):
    """``MAX(stored, new)`` applied call after call (vote C8): the C1 form never decreases and
    never passes the true maximum."""
    w = sw.w["limiter_rel_width"]
    if w == 0:
        return fmax_gf10(stored, new)
    return if_(step_rel(new - stored, jnp.abs(new) + jnp.abs(stored), w), new, stored)


class IconConvInputs(NamedTuple):
    """Inputs of ``cumastrn`` under ICON's local names.  ``z_dtdt`` is also ICON's saved copy
    ``z_dtdt_sv`` on the levels ICON writes; ``z_qhfl`` / ``z_shfl`` are the surface slot."""
    z_omega_p: jax.Array    # [Pa/s]
    z_dtdqv: jax.Array      # [kg/kg/s]
    z_dtdt: jax.Array       # [K/s]
    z_plitot: jax.Array     # [kg/kg]
    z_qhfl: jax.Array       # [kg/m2/s], [ncol]
    z_shfl: jax.Array       # [W/m2], [ncol]


class IconConvOutput(NamedTuple):
    ddt_temp_pconv: jax.Array
    ddt_qv: jax.Array
    ddt_qc: jax.Array
    ddt_qi: jax.Array
    ddt_qr: jax.Array
    ddt_qs: jax.Array
    rain_con_rate: jax.Array
    snow_con_rate: jax.Array
    con_gust: jax.Array
    lpi_con_max: jax.Array
    mlpi_con_max: jax.Array
    lfd_con_max: jax.Array


class IconCldcovOutput(NamedTuple):
    clc: jax.Array
    qv_tot: jax.Array
    qc_tot: jax.Array
    qi_tot: jax.Array


def _moist_levels(nlev: int, kstart_moist: int):
    """Levels ``kstart_moist..nlev`` (1-based) as a ``[nlev]`` mask."""
    return jnp.arange(nlev) >= kstart_moist - 1


def _at_level(a, k):
    """``a(jc, k(jc))`` for a 1-based index array; the index is clipped into range."""
    idx = jnp.clip(k - 1, 0, a.shape[1] - 1)
    return jnp.take_along_axis(a, idx[:, None], axis=1)[:, 0]


def icon_conv_interface_inputs(w, rho, ddt_qv_adv, ddt_qv_turb, ddt_temp_radsw, ddt_temp_radlw,
                               ddt_temp_turb, ddt_temp_dyn, qc, qi, qhfl_s, shfl_s, *,
                               kstart_moist: int, inwp_turb: int) -> IconConvInputs:
    """conv :284-347.  ``inwp_turb == 0`` feeds ICON's fixed surface fluxes, every other
    value passes ``qhfl_s`` / ``shfl_s`` through (ICON's ``CASE DEFAULT``).  The four
    profiles are zero above ``kstart_moist``."""
    moist = _moist_levels(rho.shape[1], kstart_moist)
    # vertical velocity in the p-system: z up, w > 0 upward gives omega < 0
    z_omega_p = -0.5 * (w[:, :-1] + w[:, 1:]) * rho * _GRAV
    z_dtdqv = ddt_qv_adv + ddt_qv_turb
    z_dtdt = ddt_temp_radsw + ddt_temp_radlw + ddt_temp_turb + ddt_temp_dyn
    z_plitot = qc + qi
    if inwp_turb == 0:
        z_qhfl = jnp.full_like(qhfl_s, _QHFL_NO_TURB)
        z_shfl = jnp.full_like(shfl_s, _SHFL_NO_TURB)
    else:
        z_qhfl, z_shfl = qhfl_s, shfl_s
    profiles = (jnp.where(moist, x, 0.0) for x in (z_omega_p, z_dtdqv, z_dtdt, z_plitot))
    return IconConvInputs(*profiles, z_qhfl, z_shfl)


def icon_conv_temperature_tendency(z_dtdt, z_dtdt_sv):
    """conv :660-666: convective heating as the change of the accumulated tendency over
    ``cumastrn``, converted from constant pressure to constant volume (x cpd/cvd)."""
    return (z_dtdt - z_dtdt_sv) * _CPDOCVD


def icon_conv_detrained_ice_to_liquid(ddt_temp_pconv, ddt_qc, ddt_qi, temp, rho, mtop_con, *,
                                      cfg: IconSlowphysConfig = _DEFAULT):
    """conv :676-699: where ice is detrained (tendency > 0) at ``temp > 256.15 K``, the
    fraction ``wfac`` becomes liquid; the melting cools by ``alf/cvd`` per unit mass.
    Returns ``(ddt_temp_pconv, ddt_qc, ddt_qi)``; ``ddt_qc + ddt_qi`` is unchanged up to
    rounding.  The test ``temp > 256.15 K`` stays exact in the smooth form too: ``wfac``
    is 0 with zero slope there, so it separates two equal values (vote C3)."""
    sw = _switches(cfg)
    dt_top = _at_level(temp, mtop_con)[:, None] - _TICEINI
    # MIN(0, dt_top) as -MAX(0, -dt_top): the smooth form never exceeds 0
    cold_top = -_pos_kelvin(sw, -fmin_gf10(dt_top, 0.0), -dt_top)
    frac = _min(sw, 0.25 * (temp - _TICEINI), 1.0) + 0.25 * cold_top
    wfac = sw.pos(fmax_gf10(0.0, frac), frac, 1.0)
    gate = and_(sw.gt("detrainment_width", ddt_qi > 0.0, ddt_qi, 1.0), temp > _TICEINI)
    return (if_(gate, ddt_temp_pconv - _LFOCVD * wfac * ddt_qi / rho, ddt_temp_pconv),
            if_(gate, ddt_qc + wfac * ddt_qi, ddt_qc),
            if_(gate, (1.0 - wfac) * ddt_qi, ddt_qi))


def icon_conv_sbm_to_vapour(ddt_temp_pconv, ddt_qv, ddt_qc, ddt_qi, ddt_qr, ddt_qs, rho, *,
                            ldetrain_conv_prec: bool):
    """conv :721-757 (``inwp_gscp == 8``, SBM microphysics): detrained condensate goes to
    vapour with a temperature increment; rain and snow too when ``ldetrain_conv_prec``.
    Signs of the latent terms as in ICON.  Returns
    ``(ddt_temp_pconv, ddt_qv, ddt_qc, ddt_qi, ddt_qr, ddt_qs)``."""
    zero = jnp.zeros_like(ddt_qc)
    if ldetrain_conv_prec:
        ddt_temp = ddt_temp_pconv - (_LVOCVD * ddt_qc - _LVOCVD * ddt_qr - _LSOCVD * ddt_qi
                                     - _LSOCVD * ddt_qs) / rho
        return ddt_temp, ddt_qv + ddt_qc + ddt_qi + ddt_qr + ddt_qs, zero, zero, zero, zero
    ddt_temp = ddt_temp_pconv - (_LVOCVD * ddt_qc - _LSOCVD * ddt_qi) / rho
    return ddt_temp, ddt_qv + ddt_qc + ddt_qi, zero, zero, ddt_qr, ddt_qs


def icon_conv_rain_snow_split(rain_sfc, snow_sfc, temp, k950, t_2m, *,
                              cfg: IconSlowphysConfig = _DEFAULT):
    """conv :761-769: surface convective snow becomes rain by the factor ``convfac`` (no
    snow showers at temperatures where they do not occur).  ``rain_sfc`` / ``snow_sfc``
    are the surface slot of ``cumastrn``'s flux profiles; rain + snow is unchanged up to
    rounding.  Returns ``(rain_con_rate, snow_con_rate)``."""
    sw = _switches(cfg)
    dt_950 = _at_level(temp, k950) - _TMELT
    dt_2m = t_2m - _T2M_SNOW
    convfac = _min(sw, 1.0, _pos_kelvin(sw, fmax_gf10(dt_950, 0.0), dt_950)
                   * _pos_kelvin(sw, fmax_gf10(0.0, dt_2m), dt_2m))
    return rain_sfc + convfac * snow_sfc, (1.0 - convfac) * snow_sfc


def icon_nwp_con_gust(u_850, u_950, v_850, v_950, *, cfg: IconSlowphysConfig = _DEFAULT):
    """``mo_util_phys::nwp_con_gust``: 0.6 x the positive part of the 850 hPa minus
    950 hPa wind speed (Bechtold and Bidlot 2009)."""
    sw = _switches(cfg)
    speed_850 = safe_sqrt_nan(u_850 * u_850 + v_850 * v_850)     # = SQRT; derivative 0 at zero wind
    speed_950 = safe_sqrt_nan(u_950 * u_950 + v_950 * v_950)
    shear = speed_850 - speed_950
    return _CON_GUST_ALPHA * sw.pos(fmax_gf10(0.0, shear), shear, speed_850 + speed_950)


def icon_conv_gust(u, v, k850, k950, ktype, z_ddspeed, *, cfg: IconSlowphysConfig = _DEFAULT):
    """conv :775-791: convective gust where convection is penetrative (``ktype == 1``),
    winds as the mean of level ``k`` and ``k - 1``, scaled by the downdraft speed."""
    def mean(a, k):
        return 0.5 * (_at_level(a, k) + _at_level(a, k - 1))

    gust = (icon_nwp_con_gust(mean(u, k850), mean(u, k950), mean(v, k850), mean(v, k950), cfg=cfg)
            * _min(_switches(cfg), 0.5 * z_ddspeed, 1.0))
    return jnp.where(ktype == _KTYPE_PENETRATIVE, gust, 0.0)


def icon_conv_interface_post(z_dtdt, z_dtdt_sv, ddt_temp_pconv, ddt_qv, ddt_qc, ddt_qi, ddt_qr,
                             ddt_qs, temp, rho, u, v, mtop_con, k850, k950, ktype, t_2m, rain_sfc,
                             snow_sfc, z_ddspeed, lpi_con, mlpi_con, lfd_con, lpi_con_max,
                             mlpi_con_max, lfd_con_max, *, kstart_moist: int, inwp_gscp: int,
                             ldetrain_conv_prec: bool, lcompute_lpi: bool, lcompute_lfd: bool,
                             cfg: IconSlowphysConfig = _DEFAULT) -> IconConvOutput:
    """conv :654-814 in ICON's order.  ``ddt_temp_pconv`` and the five tracer tendencies
    are ICON's INOUT fields: above ``kstart_moist`` they are returned as passed in
    (``ddt_qc`` ... hold ``cumastrn``'s output on entry).  ``inwp_gscp == 8`` selects the
    SBM branch (any other value: none); the running maxima are updated when their flag
    is set."""
    sw = _switches(cfg)
    moist = _moist_levels(temp.shape[1], kstart_moist)
    dtemp = icon_conv_temperature_tendency(z_dtdt, z_dtdt_sv)
    dtemp, dqc, dqi = icon_conv_detrained_ice_to_liquid(dtemp, ddt_qc, ddt_qi, temp, rho, mtop_con,
                                                         cfg=cfg)
    dqv, dqr, dqs = ddt_qv, ddt_qr, ddt_qs
    if inwp_gscp == _INWP_GSCP_SBM:
        dtemp, dqv, dqc, dqi, dqr, dqs = icon_conv_sbm_to_vapour(
            dtemp, dqv, dqc, dqi, dqr, dqs, rho, ldetrain_conv_prec=ldetrain_conv_prec)
    rain, snow = icon_conv_rain_snow_split(rain_sfc, snow_sfc, temp, k950, t_2m, cfg=cfg)
    gust = icon_conv_gust(u, v, k850, k950, ktype, z_ddspeed, cfg=cfg)
    if lcompute_lpi:    # :794-802 MAX(stored, new)
        lpi_con_max = _running_max(sw, lpi_con_max, lpi_con)
        mlpi_con_max = _running_max(sw, mlpi_con_max, mlpi_con)
    if lcompute_lfd:    # :804-812
        lfd_con_max = _running_max(sw, lfd_con_max, lfd_con)
    new = (dtemp, dqv, dqc, dqi, dqr, dqs)
    old = (ddt_temp_pconv, ddt_qv, ddt_qc, ddt_qi, ddt_qr, ddt_qs)
    return IconConvOutput(*(jnp.where(moist, a, b) for a, b in zip(new, old)), rain, snow, gust,
                          lpi_con_max, mlpi_con_max, lfd_con_max)


def icon_sso_tendency_limit(vct_a, nlev: int, nshift_total: int = 0) -> np.ndarray:
    """gw :117-129: limit of the SSO wind tendencies per full level [m/s2], 0.05 up to a
    nominal height of 20 km and decaying with 10 km scale above.  ``vct_a`` are the
    nominal half-level heights [m] of the global grid, ``nshift_total`` the number of
    global levels above a vertically nested domain.  Host function (static geometry)."""
    a = np.asarray(vct_a, dtype=np.float64)
    if a.ndim != 1 or a.size < nshift_total + nlev + 1:
        raise ValueError(f"vct_a needs {nshift_total + nlev + 1} half-level heights, got shape {a.shape}")
    zf = 0.5 * (a[nshift_total:nshift_total + nlev] + a[nshift_total + 1:nshift_total + nlev + 1])
    return np.array([_SSO_LIMIT if z <= _SSO_LIMIT_TOP_M
                     else _SSO_LIMIT * math.exp(-_SSO_LIMIT_DECAY_PER_M * (z - _SSO_LIMIT_TOP_M))
                     for z in zf.tolist()], dtype=np.float64)


def icon_sso_interface_post(ddt_u_sso, ddt_v_sso, ssolim, *, cfg: IconSlowphysConfig = _DEFAULT):
    """gw :180-205: the top-layer tendencies of ``sso`` x 0.125, then every level limited
    to ``|tendency| <= ssolim`` (:func:`icon_sso_tendency_limit`) keeping the sign.
    Returns ``(ddt_u_sso, ddt_v_sso)``."""
    sw = _switches(cfg)

    def post(x):
        x = jnp.asarray(x)
        x = x.at[:, 0].set(_SSO_TOP_LAYER_FACTOR * x[:, 0])
        lim = jnp.asarray(ssolim, x.dtype)
        if sw.w["limiter_rel_width"] == 0:
            return jnp.copysign(fmin_gf10(jnp.abs(x), lim), x)
        return _max(sw, _min(sw, x, lim), -lim)     # derivative 1 at x = 0 (vote C9)

    return post(ddt_u_sso), post(ddt_v_sso)


def icon_cldcov_sanity_check(qv, qc, qi, clc, qc_tot, qi_tot, *,
                             cfg: IconSlowphysConfig = _DEFAULT) -> IconCldcovOutput:
    """``nwp_cldcov_sanity_check`` (cldcov :512-571) on every level passed in: vapour of
    the diagnosed cloud state from total water, ``qv_tot >= 0.1 qv`` restored from the
    diagnosed condensate in proportion to its phases, clouds below ``zcldlim`` removed
    (their water to vapour, cover 0).  ``qv_tot + qc_tot + qi_tot = qv + qc + qi`` up to
    rounding unless a clip at zero acts (its smoothing band included)."""
    sw = _switches(cfg)
    qv_tot = qv + qc + qi - qc_tot - qi_tot
    qv_min = _QV_TOT_MIN_FRAC * qv
    if sw.w["limiter_rel_width"] == 0:
        qv_new = jnp.where(qv_tot < qv_min, qv_min, qv_tot)
    else:
        qv_new = max_rel(qv_tot, qv_min, sw.w["limiter_rel_width"])
    # exact test (vote W10): the shares below are 0 at its edge (condensate >= 0, as the schemes return it)
    limit = qv_tot < qv_new
    zf_ice = qi_tot / _max(sw, qc_tot + qi_tot, _ZCLDLIM)
    dqc = (qv_tot - qv_new) * (1.0 - zf_ice)
    dqi = (qv_tot - qv_new) * zf_ice
    qc_lim = clip_q(sw, fmax_gf10(qc_tot + dqc, 0.0), qc_tot + dqc, jnp.abs(qc_tot) + jnp.abs(dqc))
    qi_lim = clip_q(sw, fmax_gf10(qi_tot + dqi, 0.0), qi_tot + dqi, jnp.abs(qi_tot) + jnp.abs(dqi))
    qc_tot = jnp.where(limit, qc_lim, qc_tot)
    qi_tot = jnp.where(limit, qi_lim, qi_tot)
    q_cld = qc_tot + qi_tot
    remove = sw.gt("presence_width", q_cld < _ZCLDLIM, _ZCLDLIM - q_cld, 1.0)
    return IconCldcovOutput(clc=if_(remove, 0.0, clc),
                            qv_tot=if_(remove, qv_new + qc_tot + qi_tot, qv_new),
                            qc_tot=if_(remove, 0.0, qc_tot),
                            qi_tot=if_(remove, 0.0, qi_tot))


def icon_cldcov_interface_post(qv, qc, qi, clc, qc_tot, qi_tot, *,
                               kstart_moist: int,
                               cfg: IconSlowphysConfig = _DEFAULT) -> IconCldcovOutput:
    """cldcov :229-240 and :434-447: above ``kstart_moist`` the diagnostic cloud is reset
    (``qv_tot = qv``, no condensate, no cover); from ``kstart_moist`` down the sanity
    check runs on the cloud scheme's output ``clc``, ``qc_tot``, ``qi_tot``."""
    moist = _moist_levels(qv.shape[1], kstart_moist)
    out = icon_cldcov_sanity_check(qv, qc, qi, clc, qc_tot, qi_tot, cfg=cfg)
    return IconCldcovOutput(clc=jnp.where(moist, out.clc, 0.0),
                            qv_tot=jnp.where(moist, out.qv_tot, qv),
                            qc_tot=jnp.where(moist, out.qc_tot, 0.0),
                            qi_tot=jnp.where(moist, out.qi_tot, 0.0))
