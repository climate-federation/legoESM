"""ICON 2026.10 prognostic liquid on graupel and hail (gscp=7).

q is total particle mass density and ql is its liquid component.
KNOWN DIFFERENCES: the corrected path debits rain shedding from the particle,
reports total-mass precipitation, and bounds the transported liquid fraction.
The hard raw arm preserves ICON's two budget defects for oracle comparison.
Both arms pin the missing below-threshold liquid velocity to zero.

The rem-a bank's corrected default and hard forms use the same column
water budget. The corrected default's largest residual is 3.553e-15 kg/m².
The raw whole-call maxima are 0.742829 kg/m² (explicit) and 1.040715 kg/m²
(implicit). Zero widths recover the corrected hard form. The largest
fixture-scaled default-to-corrected-hard gaps are 0.361 for the explicit
and 4.81 for the implicit whole call. The per-column width-site probes
and the gap definition are recorded with the rem-a fixtures.
"""

import jax
import jax.numpy as jnp

from . import _icon_2mom as kernel
from . import _icon_2mom_tables as tables
from ._icon_2mom_sedi_explicit import sedi_icon_box_core, sedi_icon_core
from ._icon_2mom_setup_ext import particle_lwf_idx, particle_normdiameter
from ._icon_2mom_util_ext import (
    Dv_Rasmussen,
    dyn_visc_sutherland,
    ka_Rasmussen,
    lh_evap_RH87,
    lh_melt_RH87,
    rat2do3,
)
from .icon_switches import and_, clip_q, fmax, if_, nonzero, or_

__physics_contract__ = {
    "summary": "Melt and sediment graupel and hail with prognostic liquid water.",
    "inputs": {"q": "kg/m^3", "ql": "kg/m^3", "n": "1/m^3", "dt": "s"},
    "outputs": {"q": "kg/m^3", "ql": "kg/m^3", "prec": "kg/m^2/s"},
    "sign_convention": "Precipitation is positive downward.",
    "conserves": ["moisture"],
    "differentiable": True,
    "reference": "ICON 2026.10 mo_2mom_mcrph_processes.f90:303,3265,3425,5181,5971,6209",
    "idealized_test": "tests/atmosphere/microphysics/unit/test_icon_2mom_lwf.py",
}

LWF_SPECIES = (("graupel", "qg", "qng", "qgl"), ("hail", "qh", "qnh", "qhl"))
LIQUID_KEYS = ("qgl", "qhl")

# ICON hailcoeffs.incf and grplcoeffs.incf DATA literals are default REAL.
# Store the decimal strings so their rounding goes through the shared S2 conversion.
_FITS = {
    "graupel": {
        "melt_a": (
            "4.2772E+00", "2.2148E+01", "8.6786E+00", "-2.4966E+01", "-2.8182E+01",
            "-5.1450E+01", "3.8464E+01", "-2.7428E+01", "2.2840E+01", "4.0707E+01",
        ),
        "melt_b": (
            "-1.5405E+00", "9.7098E-01", "2.4728E+00", "2.1428E+00", "7.8629E+00",
            "-1.7794E+00", "-2.5713E+00", "-1.0217E+01", "4.2177E+00",
        ),
        "vq_a": (
            "6.8292E-01", "7.5229E-01", "-3.7650E-01", "1.4276E+01", "4.6520E+00",
            "-2.6717E-01", "-9.5925E+00", "-5.6632E+00", "-4.8504E+00", "1.9952E-01",
        ),
        "vq_b": (
            "1.4256E-01", "4.5233E-01", "-1.1102E+00", "-1.5456E+00", "-8.5688E-01",
            "3.4349E-01", "8.1734E-01", "8.4269E-01", "2.1759E-02",
        ),
        "vl_a": (
            "5.8743E-01", "-7.2856E-01", "-7.5770E-01", "1.3893E+01", "6.2157E+00",
            "1.1260E+00", "-1.1027E+01", "-2.3570E+00", "-4.7220E+00", "-7.0179E-01",
        ),
        "vl_b": (
            "-1.5241E-01", "6.4795E-01", "-1.0370E+00", "-1.5997E+00", "-6.8314E-01",
            "3.9126E-01", "9.4177E-01", "8.9370E-01", "-1.1687E-01",
        ),
        "vn_a": (
            "7.6429E-01", "-4.1572E+00", "-9.4164E-01", "2.0007E+01", "2.2761E+01",
            "3.2527E+00", "-1.2159E+01", "1.6269E+00", "-1.4752E+01", "-2.1766E+00",
        ),
        "vn_b": (
            "4.8926E-01", "5.2794E+00", "-1.4556E+00", "-8.3127E+00", "-3.4794E+00",
            "3.8954E-01", "4.3071E+00", "3.3446E+00", "7.4096E-02",
        ),
        "convq": (
            "0.02E+00", "2.0E+00", "0.13E+00", "4.0E+00",
        ),
        "convn": (
            "0.02E+00", "2.0E+00", "0.15E+00", "4.0E+00",
        ),
    },
    "hail": {
        "melt_a": (
            "1.0620E+01", "-2.0629E-01", "-4.8588E+01", "1.8820E+00", "-1.9368E-02",
            "7.5566E+01", "2.0972E+01", "-3.6114E+01", "1.5282E+01", "-4.0762E+0",
        ),
        "melt_b": (
            "-2.6706E+00", "-8.8778E-01", "3.9566E+00", "2.0110E+00", "-3.4273E+00",
            "-2.3578E+00", "2.4483E-01", "-1.3032E+00", "7.6793E+00",
        ),
        "vq_a": (
            "1.1329E+00", "2.7935E+00", "1.3873E+00", "-1.1438E+00", "3.7136E+00",
            "-1.1777E+00", "3.9565E+00", "-2.0498E+01", "1.1233E+01", "1.6401E-01",
        ),
        "vq_b": (
            "-2.2570E+00", "1.2930E+00", "2.8244E+00", "-4.2310E+00", "7.4900E-01",
            "-1.2464E+00", "2.3471E+00", "-3.0195E-01", "1.4124E-01",
        ),
        "vl_a": (
            "6.9371E-01", "2.4188E+00", "1.9387E-01", "4.1432E+00", "-2.3057E-01",
            "2.7335E-01", "-3.6226E+00", "-9.1320E+00", "8.1597E+00", "-9.5592E-02",
        ),
        "vl_b": (
            "-1.5815E+00", "2.2592E-01", "1.4657E+00", "-2.2489E+00", "9.5864E-01",
            "-6.7123E-01", "1.5609E+00", "-2.4419E-01", "-5.4719E-02",
        ),
        "vn_a": (
            "6.0040E-01", "1.2539E+00", "8.4043E-01", "5.7262E+00", "1.2051E+01",
            "2.0665E+00", "-3.0044E+00", "-1.2760E+01", "3.1185E+00", "-1.4131E+00",
        ),
        "vn_b": (
            "-1.4447E+00", "2.5241E+00", "1.3536E+00", "-6.2856E+00", "6.1410E-01",
            "-5.9064E-01", "4.0424E+00", "2.8802E-01", "-3.3485E-01",
        ),
        "convq": (
            "0.05E+00", "2.0E+00", "0.18E+00", "4.0E+00",
        ),
        "convn": (
            "0.05E+00", "2.0E+00", "0.20E+00", "4.0E+00",
        ),
    },
}


_HAIL_COEFFICIENTS = tables.lwf_hail_coefficients()
# Per-particle shedding thresholds and shared melt constants, processes:3287,3315–3324,3383,3396.
_MELTING_PARAMETERS = dict(lwf_graupel_d_lim=1e-2, lwf_hail_d_lim=8e-3,
                           lwf_graupel_lwf_lim=0.6, lwf_hail_lwf_lim=0.3,
                           lwf_shed_start=0.3, lwf_all_to_rain=0.85, lwf_shed_d=1e-3)


def lwf_constants():
    """Additional gscp=7 constants and particle data in ICON working precision."""
    result = {f"lwf_{sp}_{name}": tuple(tables._f32(x) for x in values)
              for sp, fits in _FITS.items() for name, values in fits.items()}
    for sp in _FITS:
        # Both Vivek particles share these five default-REAL constructor values.
        for key, value in zip(("cnorm1", "cnorm2", "cnorm3", "cmelt1", "cmelt2"),
                              ("0.5", "4.0", "0.5", "7.246261", "0.666666")):
            result[f"lwf_{sp}_lwf_{key}"] = tables._f32(value)
    result.update(_MELTING_PARAMETERS)
    result.update({f"lwf_{name}": value for name, value in _HAIL_COEFFICIENTS.items()})
    return result


def use_lwf_hail(c):
    """Use the gscp=7 hail geometry and dependent S2 coefficients throughout."""
    return c | {name: c[f"lwf_{name}"] for name in _HAIL_COEFFICIENTS}


def _particle(c, sp):
    keys = ("x_min", "x_max", "vsedi_min", "vsedi_max")
    lwf_keys = ("lwf_cnorm1", "lwf_cnorm2", "lwf_cnorm3", "lwf_cmelt1", "lwf_cmelt2")
    return {k: c[f"{sp}_{k}"] for k in keys} | {k: c[f"lwf_{sp}_{k}"] for k in lwf_keys}


def _lwf_idx(ql, q, sw):
    # The rem-b helper takes two array indices. Its broadcast indices preserve shape.
    return particle_lwf_idx(ql[None, None], q[None, None], 0, 0, sw)


def _rat(c, sp, name, dn, lwf):
    return rat2do3(dn, lwf, c[f"lwf_{sp}_{name}_a"], c[f"lwf_{sp}_{name}_b"])


def liquid_subset(q, ql, sw):
    """Bound the liquid tracer while preserving the total particle reservoir."""
    bound = sw.min(ql, q)
    return clip_q(sw, fmax(0.0, bound), bound, jnp.abs(q) + jnp.abs(ql))


def _velocity(c, sp, q, n, ql, rhocorr, sw, *, explicit):
    p = _particle(c, sp)
    x = kernel._meanmass(c, q, n, p["x_min"], p["x_max"], sw)
    dn = particle_normdiameter(p, kernel._diameter(c, sp, x), sw)
    on = sw.pres(q > c["q_crit"], q, c["q_crit"])
    lwf = _lwf_idx(ql, q, sw) if explicit else ql / (q + c["mm_eps"])
    lwf = jnp.where(nonzero(on), lwf, 0.0)
    speeds = []
    for moment in ("vn", "vq", "vl"):
        speed = _rat(c, sp, moment, dn, lwf)
        speed = sw.min(sw.max(speed, p["vsedi_min"]), p["vsedi_max"])
        speed = speed * rhocorr
        speeds.append(if_(on, -speed if explicit else speed, 0.0))
    return tuple(speeds)


def sedi_vel_lwf(c, sp, q, n, ql, rhocorr, sw):
    """Implicit number, total mass, and liquid fall speeds (positive down)."""
    return _velocity(c, sp, q, n, ql, rhocorr, sw, explicit=False)


def prepare_melting_lwf(c, tk, pres, rho, qv, sw):
    """Thermodynamic factor for the melting rate, in ICON operation order."""
    tm = c["tmelt"]
    es = kernel._e_ws(c, tk)
    ed = qv * c["rv"] * tk
    rh = ed / es
    d_t = tk - tm
    eq = kernel._e_ws(c, tm) / tm
    vapor = rh * es / tk
    d_q = vapor - eq
    dq_pos = sw.pos(jnp.where(d_q < 0.0, 0.0, d_q), d_q, jnp.abs(vapor) + jnp.abs(eq))
    on = or_(sw.tgt(d_t > 0.0, d_t), sw.cgt(dq_pos > 0.0, vapor, eq))
    eta = dyn_visc_sutherland(tk)
    dv = Dv_Rasmussen(tk, pres)
    ka = ka_Rasmussen(tk)
    le = lh_evap_RH87(tk)
    lm = lh_melt_RH87(tk)
    nu = eta / rho
    sc = kernel._pow(nu / dv, c["third"])
    kt = ka / (rho * c["cpd"])
    pr = kernel._pow(nu / kt, c["third"])
    gta = c["two_pi"] / lm * (pr * ka * d_t + sc * le * dv * dq_pos / c["rv"])
    return if_(on, gta, 0.0)


def _conversion(lwf, coeff, sw):
    a, b, c, d = coeff
    # The fitted exponents are positive. Mask the zero before POW for AD
    # with respect to fit coefficients as well as with respect to state.
    arg = jnp.where(lwf > 0.0, lwf, 1.0) if sw.diff else lwf
    frac = a * kernel._pow(arg, b) + c * kernel._pow(arg, d)
    if sw.diff:
        frac = jnp.where(lwf > 0.0, frac, 0.0)
    return sw.pos(fmax(frac, 0.0), frac, jnp.abs(a) + jnp.abs(c))


def particle_melting_lwf(c, sp, dt, q, n, ql, qr, nr, gta, sw, *, raw_icon=False):
    """LWF melt, conversion to rain and shedding. All contents use density units."""
    p = _particle(c, sp)
    qi = q - ql
    max_melt = qi / dt
    on = and_(sw.pres(qi > 0.0, qi, 0.0), sw.pres(gta > 0.0, gta, 0.0))
    x = kernel._meanmass(c, q, n, p["x_min"], p["x_max"], sw)
    diam = kernel._diameter(c, sp, x)
    dn = particle_normdiameter(p, diam, sw)
    lwf = _lwf_idx(ql, q, sw)
    # D_star is dead in the pinned routine; it has no effect on the transfers.
    melt = _rat(c, sp, "melt", dn, lwf)
    proposed = gta * melt * p["lwf_cmelt1"] * kernel._pow(sw.safe(ql + qi, on), p["lwf_cmelt2"])
    qmlt = sw.min(proposed, max_melt)
    qmlt = sw.pos(fmax(qmlt, 0.0), qmlt, jnp.abs(proposed) + jnp.abs(max_melt))
    full = sw.cgt(qmlt == max_melt, proposed, max_melt)
    threshold = c["lwf_all_to_rain"]
    qfrac = if_(sw.cgt(lwf > threshold, lwf, threshold), 1.0,
                _conversion(lwf, c[f"lwf_{sp}_convq"], sw))
    nfrac = _conversion(lwf, c[f"lwf_{sp}_convn"], sw)
    qconv = if_(full, ql / dt + qmlt, qfrac * (qmlt + ql / dt))
    nconv = if_(full, n / dt, nfrac * n / dt)
    dlim = c[f"lwf_{sp}_d_lim"]
    llim = c[f"lwf_{sp}_lwf_lim"]
    sheds = and_(sw.cgt(diam > dlim, diam, dlim), sw.cgt(lwf > llim, lwf, llim))
    excess = lwf - c["lwf_shed_start"]
    shed = sw.pos(fmax(excess, 0.0), excess, jnp.abs(lwf) + c["lwf_shed_start"])
    # The full-melt arm has no shedding. Use the same blend as the conversion.
    qshed = if_(full, 0.0, if_(sheds, shed * qconv, 0.0))
    shed_mass = kernel._pow(c["lwf_shed_d"] / c["r_a_geo"], 1.0 / c["r_b_geo"])

    n_new = n - nconv * dt
    n_new = clip_q(sw, fmax(n_new, 0.0), n_new, jnp.abs(n) + jnp.abs(nconv * dt))
    if raw_icon:
        ql_new = fmax(ql + (qmlt - qconv) * dt, 0.0)
        qi_new = fmax(qi - qmlt * dt, 0.0)
        rain_gain = (qconv + qshed) * dt
    else:
        # Work in amounts to enforce one debit and one credit for each transfer.
        melt_amount = qmlt * dt
        qi_left = qi - melt_amount
        qi_new = clip_q(sw, fmax(qi_left, 0.0), qi_left, jnp.abs(qi) + jnp.abs(melt_amount))
        available = q - qi_new
        converted = sw.min(qconv * dt, available)
        shed_amount = sw.min(qshed * dt, available - converted)
        ql_new = available - converted - shed_amount
        rain_gain = converted + shed_amount
        qshed = shed_amount / dt
    values = (ql_new + qi_new, n_new, ql_new, qr + rain_gain, nr + (nconv + qshed / shed_mass) * dt)
    return tuple(if_(on, new, old) for new, old in zip(values, (q, n, ql, qr, nr)))


def sedi_icon_core_lwf(q, n, ql, vn, vq, vl, adz, dt, sw, *, raw_icon=False):
    q, n, ql, *flux = sedi_icon_core(q, n, vn, vq, adz, dt, sw, ql=ql, vl=vl, raw_icon=raw_icon)
    return q, n, ql if raw_icon else liquid_subset(q, ql, sw), *flux


def sedi_icon_box_core_lwf(q, n, ql, vn, vq, vl, adz, dt, sw, *, raw_icon=False):
    q, n, ql, *flux = sedi_icon_box_core(q, n, vn, vq, adz, dt, sw, ql=ql, vl=vl, raw_icon=raw_icon)
    return q, n, ql if raw_icon else liquid_subset(q, ql, sw), *flux


def sedi_icon_sphere_lwf(c, sp, q, n, ql, rhocorr, adz, dt, sw, *, raw_icon=False, substeps=1):
    """LWF box transport with refreshed velocities and number bounds per step."""
    step_dt = dt / substeps
    cmax = jnp.zeros_like(q[:, 0])

    def advance(_, carry):
        q, n, ql, _, cmax, amount = carry
        vn, vq, vl = _velocity(c, sp, q, n, ql, rhocorr, sw, explicit=True)
        q, n, ql, prec, prec3d, cfl = sedi_icon_box_core_lwf(
            q, n, ql, vn, vq, vl, adz, step_dt, sw, raw_icon=raw_icon)
        n = sw.max(sw.min(n, q / c[f"{sp}_x_min"]), q / c[f"{sp}_x_max"])
        return q, n, ql, prec3d, jnp.maximum(cmax, cfl), amount + prec * step_dt

    q, n, ql, prec3d, cmax, amount = jax.lax.fori_loop(
        0, substeps, advance, (q, n, ql, jnp.zeros_like(q), cmax, cmax))
    return q, n, ql, prec3d[:, -1], prec3d, cmax, amount
