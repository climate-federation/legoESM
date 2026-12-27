"""Diagnostic Hande et al. CCN activation and heterogeneous ice nucleation.

Both processes transfer identical vapour and condensate mass densities. The
only IN history carried is the scheme's existing inactive number.

KNOWN DIFFERENCE: the default cloud-presence ramp permits partial activation
and blends immersion with deposition. The peak per-column relative gaps are
0.731 for CCN and 0.626 for heterogeneous ice. The temperature, limiter,
positive-part and comparison widths govern the remaining interpolations.
Width zero recovers ICON's sharp switch in each class. The stored gaps are
in icon_2mom_rem_a_smooth_gaps.json and vapour transfer closes.
"""

import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics.icon_switches import and_, fmax, if_, tetens_vapor_pressure
from legoesm.core.smooth import positive_part_rel

__physics_contract__ = {
    "summary": "Diagnostic ICON Hande et al. CCN activation and heterogeneous ice nucleation.",
    "inputs": {"tk": "K", "pres": "Pa", "w": "m/s", "qv": "kg/m^3", "qc": "kg/m^3",
               "nc": "1/m^3", "qi": "kg/m^3", "ni": "1/m^3", "n_inact": "1/m^3"},
    "outputs": {"qv": "kg/m^3", "qc": "kg/m^3", "nc": "1/m^3", "qi": "kg/m^3",
                "ni": "1/m^3", "n_inact": "1/m^3", "nuc_n": "1/m^3"},
    "sign_convention": "Vapour consumed equals condensate created at each cell.",
    "conserves": ["moisture"],
    "differentiable": True,
    "reference": "ICON 7de853356c mo_2mom_mcrph_processes.f90:1351-1384,1698-1789,4725-4810",
    "idealized_test": "tests/atmosphere/microphysics/unit/test_icon_2mom_rem_a.py",
}

# :4747-4758, rows are a/b/c/d in the pressure fits.
_CCN_A = (183230691.161, 0.10147358938, -0.2922395814, 229189886.226)
_CCN_B = (0.0001984051994, 4.473190485e-5, 0.0001843225275, 0.0001986158191)
_CCN_C = (16.2420263911, 3.22011836758, 13.8499423719, 16.2461600644)
_CCN_D = (287736034.13, 0.6258809883, 0.8907491812, 360848977.55)
_CCN_NUMBER_FLOOR = 1e7
_NUC_EPS = 1e-20

# :1351-1384 and :1715-1718, with the winter exponent widened from REAL(4).
_ICE_COEFFS = (
    (1.5684e5, 0.2466, 1.2293, 1.7836e5, 0.0075, 2.0341),
    (2.9694e4, 0.2813, 1.1778, 2.6543e4, 0.0020, 2.5128),
    (4.9920e4, 0.2622, 1.2044, 7.7167e4, 0.0406, 1.4705),
    (1.0259e5, 0.2073, 1.2873, 1.1663e4, 0.0194, float(np.float32(1.6943))),
    (1.5684e5 * 17.82, 0.2466, 1.2293, 1.7836e5 * 5.87, 0.0075, 2.0341),
)
_DEP_A = 2.7626 * 0.1
_DEP_B = 6.2100
_DEP_C = -1.3107
_DEP_D = 2.6789 * 0.1
_IMM_LOG_ORIGIN, _IMM_TMIN, _IMM_TMAX = 237.15, 237.1501, 261.15
_DEP_LOG_ORIGIN, _DEP_TMIN, _DEP_TMAX = 220.0, 220.001, 253.0

_exp, _log, _atan = jnp.exp, jnp.log, jnp.arctan


def _number_positive(sw, diff, scale):
    return sw.pos(fmax(diff, 0.0), diff, scale)


def ccn_activation_hdcp2(c, pres, w, qv, qc, nc, sw):
    """Hande CCN activation, using w at the upper interface of the cell."""
    vel_on = sw.gt("comparison_rel_width", w > 0.0, w, 1.0)
    on = and_(sw.pres(qc > _NUC_EPS, qc, _NUC_EPS), vel_on)
    a, b, cc, d = (aa * _atan(bb * pres - cc) + dd
                   for aa, bb, cc, dd in zip(_CCN_A, _CCN_B, _CCN_C, _CCN_D))
    n = a * _atan(b * _log(sw.safe(w, on)) + cc) + d
    target = sw.max(n, _CCN_NUMBER_FLOOR)
    n = _number_positive(sw, target - nc, jnp.abs(target) + jnp.abs(nc))
    mass = sw.min(n * c["c_x_min"], qv)
    n = mass / c["c_x_min"]
    return if_(on, qv - mass, qv), if_(on, qc + mass, qc), if_(on, nc + n, nc)


def _temperature_floor(sw, tk, floor):
    # Temperature-based floors use an absolute Kelvin band. This preserves the
    # log's positive minimum offset even inside the smoothing interval.
    width = sw.w["temperature_width_K"]
    if width == 0:
        return fmax(tk, floor)
    return floor + positive_part_rel(tk - floor, 1.0, width)


def ice_nucleation_het_hdcp2(c, tk, qv, qc, qi, ni, n_inact, sw, nuc_typ):
    """Apply diagnostic HDCP2 immersion and deposition for ICON types 1–5."""
    ii, ia, ib, di, da, db = _ICE_COEFFS[nuc_typ - 1]
    e_si = tetens_vapor_pressure(_exp, c["c1es"], c["c3ies"], c["c4ies"], c["tmelt"], tk)
    ssi = qv * c["rv"] * tk / e_si
    limit = c["ni_het_max"] * c["in_fact"]
    on = and_(sw.tgt(tk < c["t_nuc"], c["t_nuc"] - tk),
              sw.tgt(tk > c["t_nuc_min"], tk - c["t_nuc_min"]),
              sw.cgt(ssi > 1.0, ssi, 1.0), sw.cgt(n_inact < limit, limit, n_inact))
    immersion = sw.pres(qc > _NUC_EPS, qc, _NUC_EPS)
    ti = _temperature_floor(sw, tk, _IMM_TMIN)
    td = _temperature_floor(sw, tk, _DEP_TMIN)
    imm_n = ii * _exp(-ia * _exp(ib * _log(ti - _IMM_LOG_ORIGIN)))
    dep_n = di * _exp(-da * _exp(db * _log(td - _DEP_LOG_ORIGIN)))
    dep_n = dep_n * (_DEP_A * _atan(_DEP_B * (ssi - 1.0) + _DEP_C) + _DEP_D)
    ndiag = if_(immersion, if_(sw.tgt(ti < _IMM_TMAX, _IMM_TMAX - ti), imm_n, 0.0),
                if_(sw.tgt(td < _DEP_TMAX, _DEP_TMAX - td), dep_n, 0.0))
    target = ndiag * c["in_fact"]
    n = _number_positive(sw, target - n_inact, jnp.abs(target) + jnp.abs(n_inact))
    mass = sw.min(n * c["ice_x_min"], qv)
    n = mass / c["ice_x_min"]
    return (if_(on, qv - mass, qv), if_(on, qi + mass, qi),
            if_(on, ni + n, ni), if_(on, n_inact + n, n_inact), if_(on, n, 0.0))
