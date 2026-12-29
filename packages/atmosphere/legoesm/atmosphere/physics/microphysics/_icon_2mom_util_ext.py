"""Additional utilities from ICON release-2026.10 mo_2mom_mcrph_util.f90.

Host gamma functions and the fit compatibility test are setup, not traced.
The remaining functions are per-cell diagnostics and do not update reservoirs.
Tables and libm hooks are shared with the existing two-moment port.

KNOWN DIFFERENCES (smooth defaults vs ICON)
------------------------------------------
Gaps below are maxima over banked cells, normalized by each fixture output's
maximum absolute ICON value. Each named width at zero restores its hard
switch. Per-case evidence uses all widths at their defaults.

* Parabolic gamma lookup uses a narrow blend at ICON's hard resolution change
  (comparison_rel_width, 6.95e-13) and smooths ICON's hard coordinate and
  result floors (positive_part_rel_width, 1.96e-5 lower and 2.63e-5 upper).
  Integer stencil selection retains the source's piecewise slopes.
* Legacy graupel lookup smooths ICON's four coordinate clamps
  (positive_part_rel_width, 6.99e-7). It blends the immediate warm zero
  (temperature_width_K, 9.85e-8) and the immediate dry sentinel
  (presence_width, 0.99917, or 999.162 m in native output units).
* The rational wet-growth fit smooths ICON's cap (limiter_rel_width, 2.25e-6)
  and blends the 1.0 / -999.0 flags with the physical diameter and with
  each other inside the comparison and dry presence bands. Intermediate
  blend values in (-999, 1) are neither diameters nor flags. Callers must
  never threshold D inside those bands at nonzero width. The maximum gap
  is 1.001001 (1000 m), also reached when zeroing only presence_width with
  the comparison width active. Zero comparison_rel_width restores ICON's
  hard flag branches and bypasses the presence band. Also set
  limiter_rel_width to zero for the exact source cap.
* Default-width CPU float64 `jax.grad` measurements for that fit at
  p = 700 hPa, with qw and qi in kg/m^3, give (|dD/dqi|, |dD/dqw|)
  in m per (kg/m^3). In the ratio band at 5 K above freezing, using
  qw = 1e-3 and qi = 1.005e-3, they are (9.637358967e7, 9.685545762e7).
  In the dry presence band at 0.05 K above freezing, using qw = -5e-10
  and qi = 2.5e-10, they are (0, 1.5e12).
* ICON's model path reaches the fit only with luse_dmin_wetgrowth_table
  set to .false. The source declares it as a .TRUE. PARAMETER and the
  separate fit-print diagnostic is disabled, so no default-path caller
  exists. Any future legoESM caller must re-review this entry.
* Sticking blends ICON's hard temperature branches (temperature_width_K,
  maxima for options 3/4/5/6/8/9 are 0.357879, 0.6, 0.00703125, 0.00703125,
  0.159664, 0.00703125). The MIN caps in options 1/2/3/10 round off over
  limiter_rel_width, with maximum normalized gap 0.0025 for each.
"""

from __future__ import annotations

import math

import jax.numpy as jnp
import legoesm.atmosphere.physics.microphysics._icon_2mom as _kernels
import legoesm.atmosphere.physics.microphysics._icon_2mom_tables as _tables
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax, fmin, if_

from legoesm import constants

__physics_contract__ = {
    "summary": "ICON two-moment microphysics utilities: gamma functions, table interpolation, "
               "wet-growth diameter, sticking, transport and latent heat, and hail number.",
    "inputs": {"temperature": "K", "pressure": "Pa", "condensate": "kg/m^3 or kg/kg "
                "(per routine)", "diameter": "m", "particle_bulk_density": "kg/m^3",
               "gamma_argument": "1"},
    "outputs": {"wet_growth_diameter": "m", "sticking_efficiency": "1",
                "viscosity": "kg/(m s)", "diffusivity": "m^2/s", "conductivity": "W/(m K)",
                "latent_heat": "J/kg", "hail_number": "1/m^3 or 1/kg",
                "gamma_value": "1"},
    "sign_convention": "Positive diameters mark wet growth, except the legacy missing-table "
                       "sentinel. The rational fit also returns a negative flag. Positive "
                       "latent heats are magnitudes, and no reservoir is modified.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10, mo_2mom_mcrph_util.f90, commit 7de853356c",
    "idealized_test": "tests/atmosphere/microphysics/unit/test_icon_2mom_util_ext.py",
}

_TMELT = constants.T_freeze
_LEGACY_MISSING = _tables._f32("999.99")
_FIT_LIMIT = _tables._f32("0.9")
_FIT_BAD = -999.0
_FIT_ICE = 1.0

# Unsuffixed coefficients in the reference are default REAL (S1/S12).
_FIT_A = tuple(map(_tables._f32, (
    "-2.33480700e+01", "-4.27065283e+01", "-8.24313122e-01", "-1.13320431e+03",
    "1.69568678e+01", "-1.15100315e+00", "-1.89611461e-01", "-3.42732844e+00",
    "-2.16286180e+01", "1.45545961e+01", "-4.55024573e-01", "-1.40540857e-02",
    "-4.15266452e-01",
)))
_FIT_B = tuple(map(_tables._f32, (
    "4.20962118e+02", "5.41644773e-02", "2.52002794e+00", "-1.20674620e+00",
    "8.50123638e-01", "-6.93148367e-02", "2.50286359e+00", "6.79791825e-02",
    "8.44801073e+00",
)))
_FIT_C = tuple(map(_tables._f32, (
    "-2.24270084e-03", "-6.80963043e-05", "-1.14260514e-07", "-2.43983379e-03",
    "-5.24851050e-05", "4.76633146e-07",
)))
_PA_TO_HPA, _MILLI_TO_M = _tables._f32("1e-2"), _tables._f32("1e-3")
_KG_TO_G, _FIT_P_REF = 1e3, 700.0

_FIT_PARTICLE = {"a_geo": 1.42e-01, "b_geo": 0.314, "a_vel": 86.89371, "b_vel": 0.268325}
_STICK_LIN_RIMED, _STICK_LIN_UNRIMED = 0.09, 0.025
_STICK_COLD, _STICK_COLD_EFF = -40.0, 0.01
_STICK_PK_BASE = 0.02
_STICK_PK = ((-40.0, 0.10), (-30.0, 0.25), (-20.0, 0.40), (-17.0, 1.0),
             (-12.5, 0.4), (-9.0, 0.1), (-6.0, 0.6), (-4.0, 0.1))
_STICK_HYBRID = (
    (-20.0, 0.286666, 0.14), (-17.0, 0.0, 1.0),
    (-12.5, _tables._f32("-0.304"), 1.0), (-10.0, 0.0, 0.24),
    (-6.0, 0.19, 0.24), (-1.0, 0.0, 1.0),
)
_STICK_CONSTANT = 0.1
_STICK_CONNOLLY_SCALE = {5: 1.0, 6: 0.5, 9: 0.75}

_VISC_C, _VISC_T0, _VISC_ETA0 = 120.0, 291.15, 1.827e-5
_VISC_NUM = _VISC_ETA0 * (_VISC_T0 + _VISC_C)
_VISC_EXP = 3.0 / 2.0
_DV_P0, _DV_COEFF, _DV_EXP = 1013.25e2, 0.211e-4, 1.94
_KA_UNIT, _KA_SCALE = 4.1840e2, 1e-5
_KA_BASE, _KA_SLOPE = _tables._f32("5.69"), _tables._f32("0.017")
_RH87_LH_E0 = 2.5008e6  # const-ok: ICON RH87 reference, scheme-specific latent heat in J/kg
_RH87_LH_EXP0, _RH87_LH_EXP_T = 0.167, 3.67e-4
_RH87_MELT_UNIT = 4.1840e3
_RH87_MELT_0, _RH87_MELT_1, _RH87_MELT_2 = 79.7, 0.485, 2.5e-3


def gamma_q(a: float, x: float) -> tuple[float, float]:
    """Regularized upper incomplete gamma and ICON's log-gamma OUT argument."""
    a, x = float(a), float(x)
    if x < 0.0 or a <= 0.0:
        raise ValueError("gamma_q: bad arguments")
    if x < a + 1.0:
        series, gln = _tables._gamma_help_ser(a, x)
        return 1.0 - series, gln
    return _tables._gamma_help_cf(a, x)


def incgfct_upper(a: float, x: float) -> float:
    """Upper incomplete gamma."""
    q, gln = gamma_q(a, x)
    return math.exp(gln) * q


def incgfct(a: float, x1: float, x2: float) -> float:
    """Integral of the incomplete-gamma integrand from x1 to x2."""
    a, x1, x2 = float(a), float(x1), float(x2)
    return _tables._incgfct_lower(a, x2) - _tables._incgfct_lower(a, x1)


def _lower_clamp(x, edge, step, sw):
    delta = x - edge
    clipped = sw.pos(fmax(delta, 0.0), delta, step)
    return jnp.where(delta >= sw.w["positive_part_rel_width"] * step, x, edge + clipped)


def _upper_clamp(x, edge, step, sw):
    weight = sw.gt("positive_part_rel_width", x < edge, edge - x, step)
    return if_(weight, x, edge)


def _parabolic_neighbour(x, axis, values, inv_dx, center):
    left = center - 1
    f12 = (values[center] - values[left]) * inv_dx
    f23 = (values[center + 1] - values[center]) * inv_dx
    f123 = 0.5 * (f23 - f12) * inv_dx
    y = f123 * (x - axis[center]) + f12
    return y * (x - axis[left]) + values[left]


def _parabolic_pair(x, axis, values, inv_dx, last_pair_center):
    index = x * inv_dx
    center = jnp.clip(jnp.floor(index).astype(jnp.int32), 1, axis.size - 2)
    other = jnp.clip(jnp.ceil(index).astype(jnp.int32), 1, last_pair_center)
    first = _parabolic_neighbour(x, axis, values, inv_dx, center)
    second = _parabolic_neighbour(x, axis, values, inv_dx, other)
    return jnp.where(center < last_pair_center, 0.5 * (first + second), first)


def _parabolic_lookup(x, table, sw, upper):
    lo, hi = jnp.asarray(table["x"]), jnp.asarray(table["xhr"])
    g, gh = jnp.asarray(table["igf"]), jnp.asarray(table["igfhr"])
    # Fortran clips the high-resolution argument only at zero. Its
    # upper endpoint is implicit in the resolution branch in the hard form.
    if sw.w["positive_part_rel_width"] == 0:
        xt_hi = fmax(x, 0.0)
        xt_lo = fmax(fmin(x, lo[-1]), 0.0)
    else:
        xt_hi = _upper_clamp(_lower_clamp(x, 0.0, table["dxhr"], sw),
                             hi[-1], table["dxhr"], sw)
        xt_lo = _lower_clamp(_upper_clamp(x, lo[-1], table["dx"], sw),
                             0.0, table["dx"], sw)
    yh = _parabolic_pair(xt_hi, hi, gh, table["odxhr"], hi.size - 2)
    yl = _parabolic_pair(xt_lo, lo, g, table["odx"], lo.size - 3)
    coarse = sw.gt("comparison_rel_width", ~(x <= hi[-1]), x - hi[-1], table["dxhr"])
    y = if_(coarse, yl, yh)
    if upper:
        y = g[-1] - y
    floor_scale = g[-1] - g[-2] if upper else gh[1]
    return sw.pos(fmax(y, 0.0), y, floor_scale)


def incgfct_lower_lookup_parabolic(x, table, sw):
    """Lower incomplete gamma using an existing S2 gamma table."""
    return _parabolic_lookup(x, table, sw, upper=False)


def incgfct_upper_lookup_parabolic(x, table, sw):
    """Upper incomplete gamma using the same lower-incomplete-gamma table."""
    return _parabolic_lookup(x, table, sw, upper=True)


def _legacy_interval(x, axis, sw):
    i = jnp.clip(jnp.searchsorted(axis, x, side="right") - 1, 0, axis.size - 2)
    if sw.w["positive_part_rel_width"] == 0:
        return i, fmin(fmax(x, axis[0]), axis[-1])
    lower = _lower_clamp(x, axis[0], axis[1] - axis[0], sw)
    return i, _upper_clamp(lower, axis[-1], axis[-1] - axis[-2], sw)


def dmin_wetgrowth_graupel(p, t, qw, qi, table, sw):
    """Legacy quadrilinear interpolation on an explicitly supplied metre table.

    The axis and value keys are those of the existing S2 D_min table. The
    legacy ASCII reader is obsolete. This routine does not load a file.
    """
    axes = tuple(jnp.asarray(table[k]) for k in ("x1", "x2", "x3", "x4"))
    values = jnp.asarray(table["ltable"])
    cells = tuple(_legacy_interval(x, axis, sw) for x, axis in zip((p, t, qw, qi), axes))
    # The trailing dimensions hold the two neighbouring points on each axis.
    p0, t0, w0, i0 = (i[..., None, None, None, None] for i, _ in cells)
    near = jnp.arange(2)
    points = values[p0 + near[:, None, None, None], t0 + near[:, None, None],
                    w0 + near[:, None], i0 + near]
    for axis, (i, x), ndim in zip(axes, cells, (3, 2, 1, 0)):
        suffix = (None,) * ndim
        lower = points[(..., 0) + (slice(None),) * ndim]
        upper = points[(..., 1) + (slice(None),) * ndim]
        dx = (axis[i + 1] - axis[i])[(...,) + suffix]
        offset = (x - axis[i])[(...,) + suffix]
        points = lower + (upper - lower) / dx * offset
    missing = jnp.isnan(p) | jnp.isnan(t) | jnp.isnan(qw) | jnp.isnan(qi)
    result = jnp.where(missing, _LEGACY_MISSING, points)
    liquid = sw.pres(~(qw <= axes[2][0]), qw, axes[2][0])
    cold = sw.tgt(~(t >= axes[1][-1]), axes[1][-1] - t)
    warm_result = jnp.where(jnp.isnan(t), _LEGACY_MISSING, 0.0)
    return if_(cold, if_(liquid, result, _LEGACY_MISSING), warm_result)


def dmin_wetgrowth_fun(pres, tk, lwc, iwc, sw):
    """Rational wet-growth fit in metres, including the reference limit flags.

    See KNOWN DIFFERENCES for the blended output, thresholding restriction,
    and prerequisites for a future caller.
    """
    pres, tk, lwc, iwc = map(jnp.asarray, (pres, tk, lwc, iwc))
    a, b, c = _FIT_A, _FIT_B, _FIT_C
    p, t = pres * _PA_TO_HPA, tk - _TMELT
    qw, qi = lwc * _KG_TO_G, iwc * _KG_TO_G
    p1 = (a[0] + a[1]*qw + a[2]*qi + a[3]*t + a[4]*qw*qw + a[5]*qw*qi + a[6]*qi*qi
          + a[7]*qi*t + a[8]*t*t + a[9]*qw*t + a[10]*qw*qw*qw + a[11]*qi*qi*qi
          + a[12]*t*t*t)
    q1 = (1.0 + b[0]*qw + b[1]*qi + b[2]*t + b[3]*qw*qw + b[4]*qw*qi + b[5]*qi*qi
          + b[6]*qi*t + b[7]*t*t + b[8]*qw*t)
    pp = p - _FIT_P_REF
    p2 = 1.0 + c[0]*pp + c[1]*pp*t + c[2]*pp*pp
    q2 = 1.0 + c[3]*pp + c[4]*pp*t + c[5]*pp*pp
    raw = p1/q1 * p2/q2 * _MILLI_TO_M
    if sw.w["comparison_rel_width"] == 0:
        ice_rich = qi / qw > 1.0
    else:
        # Cross-multiply the ratio test and keep a nonzero scale at dry points.
        # Extend its negative-liquid side continuously across the presence band.
        difference = qi - qw
        dry_scale = _KG_TO_G * sw.w["presence_width"]
        scale = jnp.hypot(jnp.hypot(qi, qw), dry_scale)
        positive_side = sw.gt("comparison_rel_width", difference > 0.0, difference, scale)
        negative_side = sw.gt("comparison_rel_width", difference < 0.0, -difference, scale)
        reversed_sign = sw.pres(jnp.signbit(qw), -lwc, 0.0)
        ice_rich = if_(reversed_sign, negative_side, positive_side)
    negative = sw.gt("comparison_rel_width", raw < 0.0, -raw, _FIT_LIMIT)
    capped = (jnp.where(raw > _FIT_LIMIT, _FIT_LIMIT, raw)
              if sw.w["limiter_rel_width"] == 0 else sw.min(raw, _FIT_LIMIT))
    return if_(negative, if_(ice_rich, _FIT_ICE, _FIT_BAD), capped)


def dmin_wetgrowth_fit_check(particle):
    """Whether the particle coefficients match the rational-fit calibration."""
    return all(particle[key] == required for key, required in _FIT_PARTICLE.items())


def _at_least(tc, threshold, upper, lower, sw):
    if sw is None:
        return upper if tc >= threshold else lower
    colder = sw.tgt(~(tc >= threshold), threshold - tc)
    return if_(colder, lower, upper)


def e_stick(ta, istick: int, sw):
    """Sticking efficiency. Use sw=None for host-side float64 table setup."""
    host = sw is None
    tc = (float(ta) if host else jnp.asarray(ta)) - _TMELT
    if istick in (1, 2, 3):
        slope = _STICK_LIN_RIMED if istick == 1 else _STICK_LIN_UNRIMED
        if host:
            if istick == 3 and tc <= _STICK_COLD:
                return _STICK_COLD_EFF
            return _tables._fmin(math.exp(slope * tc), 1.0)
        value = sw.min(_kernels._exp(slope * tc), 1.0)
        if istick == 3:
            value = if_(sw.tgt(tc > _STICK_COLD, tc - _STICK_COLD), value, _STICK_COLD_EFF)
        return value
    if istick == 4:
        value = _STICK_PK_BASE
        for threshold, efficiency in _STICK_PK:
            value = _at_least(tc, threshold, efficiency, value, sw)
        return value
    if istick in _STICK_CONNOLLY_SCALE:
        value = _tables._E5_LO
        for threshold, slope, shift, offset in reversed(_tables._E5):
            branch = -(slope * (tc + shift)) + offset
            value = _at_least(tc, threshold, branch, value, sw)
        value = _at_least(tc, 0.0, _tables._E5_HI, value, sw)
        return _STICK_CONNOLLY_SCALE[istick] * value
    if istick == 7:
        return _STICK_CONSTANT if host else jnp.full_like(tc, _STICK_CONSTANT)
    if istick == 8:
        value = _tables._E5_LO
        threshold, slope, shift, offset = _tables._E5[-1]
        value = _at_least(tc, threshold, -(slope * (tc + shift)) + offset, value, sw)
        for threshold, slope, offset in _STICK_HYBRID:
            branch = slope * (tc - threshold) + offset if slope else offset
            value = _at_least(tc, threshold, branch, value, sw)
        return value
    if istick == 10:
        slope, offset, cap = _tables._E10
        if host:
            return _tables._fmin(10.0 ** (slope * tc - offset), cap)
        return sw.min(_kernels._pow(10.0, slope * tc - offset), cap)
    return 1.0 if host else jnp.ones_like(tc)


def rat2do3(x, y, a, b):
    """Cubic bivariate rational function with ICON's coefficient order."""
    a, b = jnp.asarray(a), jnp.asarray(b)
    p1 = (a[0] + a[1]*x + a[2]*y + a[3]*x*x + a[4]*x*y + a[5]*y*y
          + a[6]*x*x*x + a[7]*x*x*y + a[8]*x*y*y + a[9]*y*y*y)
    p2 = (1.0 + b[0]*x + b[1]*y + b[2]*x*x + b[3]*x*y + b[4]*y*y
          + b[5]*x*x*x + b[6]*x*x*y + b[7]*x*y*y + b[8]*y*y*y)
    return p1 / p2


def dyn_visc_sutherland(ta):
    """Dynamic viscosity of air in kg m⁻¹ s⁻¹."""
    return _VISC_NUM / (ta + _VISC_C) * _kernels._pow(ta / _VISC_T0, _VISC_EXP)


def Dv_Rasmussen(ta, pa):  # noqa: N802 - ICON routine name
    """Water-vapour diffusivity in m² s⁻¹."""
    return _DV_COEFF * (_DV_P0 / pa) * _kernels._pow(ta / _TMELT, _DV_EXP)


def ka_Rasmussen(ta):  # noqa: N802 - ICON routine name
    """Thermal conductivity of air in W m⁻¹ K⁻¹."""
    return _KA_UNIT * (_KA_BASE + _KA_SLOPE * (ta - _TMELT)) * _KA_SCALE


def lh_evap_RH87(t):  # noqa: N802 - ICON routine name
    """Rasmussen et al. latent heat of evaporation in J kg⁻¹."""
    exponent = _RH87_LH_EXP0 + _RH87_LH_EXP_T * t
    return _RH87_LH_E0 * _kernels._pow(_TMELT / t, exponent)


def lh_melt_RH87(t):  # noqa: N802 - ICON routine name
    """Rasmussen et al. latent heat of melting in J kg⁻¹."""
    d = t - _TMELT
    return _RH87_MELT_UNIT * (_RH87_MELT_0 + _RH87_MELT_1 * d - _RH87_MELT_2 * (d*d))


def set_qnh_Dmean(qh, rhobulk_hail, dmean):  # noqa: N802 - ICON routine name
    """Hail number corresponding to mass at the specified mean diameter."""
    volume = _kernels._exp(_kernels._log(dmean) * 3.0)
    return qh * 6.0 / (math.pi * rhobulk_hail * volume)
