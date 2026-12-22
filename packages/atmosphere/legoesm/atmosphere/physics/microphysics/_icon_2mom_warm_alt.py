"""ICON warm-rain alternatives and Onishi enhancement (release-2026.10).

Inputs are prepared density-unit moments. All transfers share the same smooth
weight for the source and destination. Width zero recovers the source switches.

KNOWN DIFFERENCE: compact smoothing at the default widths produces a peak
banked per-column relative gap of 2.50e-3, including the
Onishi dissipation cap and KK cloud reservoir cap. See the per-site and
per-column values in icon_2mom_rem_a_smooth_gaps.json. The limiter and
presence widths recover the sharp form, and the mass exchange closes.
"""

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.icon_switches import and_, fmax, if_
from legoesm.core.smooth import positive_part_rel

__physics_contract__ = {
    "summary": "ICON Beheng, Khairoutdinov-Kogan, and Seifert warm rain with Onishi enhancement.",
    "inputs": {"qc": "kg/m^3", "qr": "kg/m^3", "nc": "1/m^3", "nr": "1/m^3",
               "dt": "s", "tke": "m^2/s^2", "turb_len": "m", "rhocld": "1"},
    "outputs": {"qc": "kg/m^3", "qr": "kg/m^3", "nc": "1/m^3", "nr": "1/m^3"},
    "sign_convention": "Cloud water lost equals rain water gained at each cell.",
    "conserves": ["moisture"],
    "differentiable": True,
    "reference": "ICON 7de853356c mo_2mom_mcrph_processes.f90:404-747,812-980",
    "idealized_test": "tests/atmosphere/microphysics/unit/test_icon_2mom_rem_a.py",
}

# mo_2mom_mcrph_processes.f90:404-469, 516
_ONISHI_ALPHA = (3.985e-3, 6.210e-3, 1.331)
_ONISHI_RADIUS = (13.81, 9.980, 0.5018)
_ONISHI_SIGMA = (6.325, -0.9238, -0.1528)
_ONISHI_BETA = 2.026e-3
_TKE_MIN = 0.01 ** 2
_DISS_MAX = 3000.0
_DISS_POWER = 1.5
_DISS_LEN_FACTOR = 16.6
_DISS_CGS = 1.0e4
_RE_SCALE = 10000.0
_RE_MIN = 2000.0
_RE_DISS_SCALE = 100.0
_RE_POWER = 1.0 / 6.0
_RE_DECAY = -0.125
_ONISHI_AC_SCALE = 0.8e-3
_ONISHI_AC_POWER = 2.0 / 3.0

# :628-631 (AS), :823-969 (KB, KK). Unkinded literals are binary32 (S1).
_AS_RADIUS = 15e-6
_AS_MASS = (4.0 / 3.0) * constants.PI * constants.rho_water * (_AS_RADIUS ** 3)
_AS_TAU_SCALE = 7.0e-3
_AS_TAU_MAX = 0.99
_AS_MASS_FACTOR = 0.10
_AS_TAU_FACTOR = 26.9
_AS_TAU_POWER = 0.83
_AS_TAU_DECAY = -0.57
_KB_NU = 9.59
_KB_AU = 6e25 * _KB_NU ** (-1.7)
_KB_X_POWER = 3.3
_KB_Q_POWER = 1.4
_KB_Q_SCALE = float(np.float32(1e-3))
_KB_AC = 6.0
_KK_AU = 1350.0
_KK_Q_POWER = 2.47
_KK_N_POWER = -1.79
_KK_CAP_POWER = -1.0 / _KK_N_POWER
_KK_CAP_GUARD = 4.0
_KK_AC = 67.0
_KK_AC_POWER = float(np.float32(1.15))

_exp, _log, _pow = jnp.exp, jnp.log, jnp.power


def warm_alt_constants():
    """Scalar coefficients passed to JIT with the main scheme's constants (R6)."""
    return dict(rem_a_as_mass=_AS_MASS, rem_a_as_tau_scale=_AS_TAU_SCALE,
                rem_a_re_diss_scale=_RE_DISS_SCALE)


def init_onishi(nu):
    """Return (alf, rad, sig, bet) in ICON's initialization order."""
    a1, a2, a3 = _ONISHI_ALPHA
    b1, b2, b3 = _ONISHI_RADIUS
    c1, c2, c3 = _ONISHI_SIGMA
    return ((a1 + a2 * nu) / (1.0 + a3 * nu),
            (b1 + b2 * nu) / (1.0 + b3 * nu),
            (c1 + c2 * nu) / (1.0 + c3 * nu), _ONISHI_BETA + jnp.zeros_like(nu))


def eddy_dissipation_rate(tke, turb_len, sw):
    """Mellor-Yamada dissipation in ICON's cgs units."""
    if sw.diff:
        # The continuous extension at zero has derivative zero. Guard the
        # equivalent log/exp computation at this endpoint.
        positive = tke > 0.0
        tke = sw.safe(tke, positive)
    rate = _exp(_DISS_POWER * _log(2.0 * tke)) / (_DISS_LEN_FACTOR * turb_len) * _DISS_CGS
    if sw.diff:
        rate = jnp.where(positive, rate, 0.0)
    return sw.min(_DISS_MAX, rate)


def kturb_onishi_au(c, tke, diameter, turb_len, coeffs, sw):
    """Onishi enhancement factor for autoconversion."""
    alf, rad, sig, bet = coeffs
    diss = eddy_dissipation_rate(tke, turb_len, sw)
    positive = diss > 0.0
    re = _RE_SCALE * _exp(_RE_POWER * _log(sw.safe(diss, positive) / c["rem_a_re_diss_scale"]))
    if sw.diff:
        re = jnp.where(positive, re, 0.0)
    re = sw.max(re, _RE_MIN)
    z = ((diameter / 2.0) * 1e6 - rad) / sig
    return 1.0 + diss * _exp(_RE_DECAY * _log(re)) * (bet + alf * _exp(-1.0 * (z * z)))


def kturb_onishi_ac(c, tke, rain_mass, turb_len, sw):
    """Onishi enhancement factor for accretion."""
    diss = eddy_dissipation_rate(tke, turb_len, sw)
    return 1.0 + _ONISHI_AC_SCALE * diss * _pow(c["r_x_min"] / rain_mass, _ONISHI_AC_POWER)


def _mean_mass(c, sw, q, n, species):
    return sw.min(sw.max(q / (n + c["mm_eps"]), c[f"{species}_x_min"]), c[f"{species}_x_max"])


def _level_tke(pair, sw):
    return sw.max(0.5 * (pair[0] + pair[1]), _TKE_MIN)


def onishi_autoconversion(c, cloud_mass, tke_pair, turb_len, sw):
    """Apply ICON's half-to-full TKE averaging and cloud diameter conversion."""
    dc = c["cloud_a_geo"] * _exp(c["cloud_b_geo"] * _log(cloud_mass))
    return kturb_onishi_au(c, _level_tke(tke_pair, sw), dc, turb_len, init_onishi(c["cloud_nu"]), sw)


def onishi_accretion(c, qr, nr, tke_pair, turb_len, sw):
    """Apply ICON's half-to-full TKE averaging and bounded rain mean mass."""
    xr = _mean_mass(c, sw, qr, nr, "r")
    return kturb_onishi_ac(c, _level_tke(tke_pair, sw), xr, turb_len, sw)


def autoconversion(c, dt, rhocld, qc, nc, qr, nr, sw, auto_typ, tke_pair=None, turb_len=None):
    """Apply the KB (1), KK (2), or AS (4) autoconversion formula."""
    on = sw.pres(qc > c["q_crit"], qc, c["q_crit"])
    if auto_typ == 1:
        x = _mean_mass(c, sw, qc, nc, "c")
        au = _KB_AU * _pow(x * 1e3, _KB_X_POWER) * _pow(sw.safe(qc, on) * _KB_Q_SCALE, _KB_Q_POWER) * dt * 1e3
    elif auto_typ == 2:
        q = sw.safe(qc, on)
        n = sw.safe(nc, on)
        rate = _KK_AU * _pow(q, _KK_Q_POWER)
        if sw.diff:
            # A rate above four times q is beyond the smooth cap band for
            # any supported limiter width. There the outcome is exactly q.
            # Skip the singular power and its derivative in that region.
            evolving = dt > 0.0
            cap_n = _pow(rate * sw.safe(dt, evolving) / (_KK_CAP_GUARD * q), _KK_CAP_POWER) / 1e6
            capped = evolving & (n <= cap_n)
            n = sw.safe(n, (n > 0.0) & ~capped)
        au = rate * _pow(n * 1e6, _KK_N_POWER) * dt
    else:
        x = _mean_mass(c, sw, qc, nc, "c")
        kau = c["k_au"]
        if tke_pair is not None:
            kau = kau * onishi_autoconversion(c, x, tke_pair, turb_len, sw)
        den = sw.safe(qc + qr + c["au_eps"], on)
        # Near a dry rain reservoir, subtracting two values near one loses
        # the small tau and can also lose its tangent after JIT fusion.
        frac = (qr + c["au_eps"]) / den if sw.diff else 1.0 - qc / den
        tau = sw.min(sw.max(frac, c["au_eps"]), _AS_TAU_MAX)
        scaled_x = x / c["rem_a_as_mass"]
        scaled_tau = tau / c["rem_a_as_tau_scale"]
        x2 = scaled_x * scaled_x
        phi = (_AS_MASS_FACTOR * (x2 * x2)
               + _AS_TAU_FACTOR * _pow(scaled_tau, _AS_TAU_POWER) * _pow(1.0 + scaled_tau, _AS_TAU_DECAY))
        au = kau * (qc * qc) * (x * x) * phi * dt * rhocld
    au = sw.min(qc, au)
    if auto_typ == 2 and sw.diff:
        au = jnp.where(capped, qc, au)
    if auto_typ == 4:
        w = sw.w["presence_width"]
        au = fmax(au, 0.0) if w == 0 else positive_part_rel(au, 1.0, w)
        sc = c["k_sc"] * (qc * qc) * dt * rhocld
        nc1 = nc - sw.min(nc, sc)
    else:
        nc1 = nc - au * c["x_s_i"] * 2.0
    return (if_(on, qc - au, qc), if_(on, nc1, nc),
            if_(on, qr + au, qr), if_(on, nr + au * c["x_s_i"], nr))


def accretion(c, dt, qc, nc, qr, nr, sw, auto_typ, tke_pair=None, turb_len=None):
    """Apply the KB (1), KK (2), or AS (4) accretion formula."""
    floor = 0.0 if auto_typ == 4 else c["q_crit"]
    on = and_(sw.pres(qc > floor, qc, floor), sw.pres(qr > floor, qr, floor))
    if auto_typ == 1:
        ac = _KB_AC * qc * qr * dt
    elif auto_typ == 2:
        ac = _KK_AC * _pow(sw.safe(qc * qr, on), _KK_AC_POWER) * dt * 1e3
    else:
        ac = c["ac_kr"] * qc * qr * dt
        if tke_pair is not None:
            ac = ac * onishi_accretion(c, qr, nr, tke_pair, turb_len, sw)
    ac = sw.min(qc, ac)
    if auto_typ == 4:
        cloud_mass = _mean_mass(c, sw, qc, nc, "c")
        nc = if_(on, nc - sw.min(nc, ac / cloud_mass), nc)
    return if_(on, qc - ac, qc), nc, if_(on, qr + ac, qr)
