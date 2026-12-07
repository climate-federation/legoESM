"""CAM6 vertical profile of the well-mixed greenhouse gases seen by radiation.

ORACLE.  CESM 2.1/2.2 ``src/physics/cam/ghg_data.F90`` subroutine ``trcmix``
(J. Kiehl): CH4, N2O, CFC-11 and CFC-12 keep their tropospheric mixing ratio
below a latitude-only tropopause pressure and decay above it as
``(p / p_trop) ** scale``, the exponent a piecewise-linear function of
``|latitude|``.  CAM6 with ``trop_mam4`` feeds these four to RRTMG
(``rad_climate`` ``N:CH4``, ``N:N2O``, ``N:CFC11``, ``N:CFC12``); CO2 and O2
stay uniform.  The mass-to-volume factors of ``trcmix`` and ``rrtmg_state``
cancel, so the same factor multiplies the mole fraction.

The pressure branch ``pmid >= ptrop`` is ``min(1, p/p_trop)`` on the traced
pressure, so it is ported smooth (RULE 5, votes D3 author A / GLM B / codex B,
width D4 A/A/A): :func:`legoesm.core.smooth.smooth_min_c1` with band ``width``
in units of ``p/p_trop`` (``RRTMGPConfig.ghg_trcmix_width``, default 0.01),
exact outside ``|p/p_trop - 1| >= width/2``; ``width = 0`` is CAM's hard min.
KNOWN DIFFERENCE at the default: inside the band the factor is below CAM's by
at most ``scale * width/8`` (relative), measured per case in
``test_cam_ghg_profile.py``.  The latitude branch is state-independent and
exact.
"""

from __future__ import annotations

import jax.numpy as jnp

from legoesm.core.smooth import smooth_min_c1

__physics_contract__ = {
    "summary": (
        "CAM6 trcmix: decay of CH4, N2O, CFC-11, CFC-12 above a latitude-only "
        "tropopause, as a factor on the uniform mole fraction."
    ),
    "inputs": {"lat": "rad (column latitude)", "p_full": "Pa (full-level pressure)"},
    "outputs": {"factor": "1 (multiplies the tropospheric mole fraction; in (0, 1])"},
    "sign_convention": "factor = 1 at and below the tropopause, < 1 above it.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "CESM 2.1/2.2 CAM src/physics/cam/ghg_data.F90, subroutine trcmix.",
    "idealized_test": (
        "tests/atmosphere/hydrostatic/unit/test_cam_ghg_profile.py: equals a "
        "line-by-line transcription of trcmix at rel 1e-13 (fp64)."
    ),
}

# --- trcmix (ghg_data.F90) ---
_DEG_PER_RAD = 57.2958       # trcmix's own rounded constant
_LAT_BREAK_DEG = 45.0
_P_TROP_POLE = 250.0e2       # [Pa]
_P_TROP_SPAN = 150.0e2       # [Pa]
# gas: (scale at 0 deg, slope below 45 deg, scale at 45 deg, slope above 45 deg) [1, 1/deg]
_SCALE = {
    "ch4": (0.2353, 0.0, 0.2353, 0.0225489),
    "n2o": (0.3478, 0.00116, 0.4000, 0.013333),
    "cfc11": (0.7273, 0.00606, 1.00, 0.013333),
    "cfc12": (0.4000, 0.00222, 0.50, 0.024444),
}
CAM_TRCMIX_GASES = tuple(_SCALE)


def cam_trcmix_factor(gas: str, lat, p_full, width: float = 0.0):
    """``q(p) / q_troposphere`` of ``gas`` for columns at ``lat`` [rad], shape of
    ``p_full`` (ncol, nlev); ``width`` = RULE 5 band in p/p_trop (0 = CAM)."""
    if gas not in _SCALE:
        raise ValueError(f"cam_trcmix_factor: gas must be one of {CAM_TRCMIX_GASES}, got {gas!r}")
    s0, slope_lo, s45, slope_hi = _SCALE[gas]
    dlat = jnp.abs(_DEG_PER_RAD * lat)
    scale = jnp.where(dlat <= _LAT_BREAK_DEG, s0 + slope_lo * dlat,
                      s45 + slope_hi * (dlat - _LAT_BREAK_DEG))
    p_trop = _P_TROP_POLE - _P_TROP_SPAN * jnp.cos(lat) ** 2.0
    return smooth_min_c1(p_full / p_trop[:, None], 1.0, width) ** scale[:, None]


def apply_cam_trcmix(ghg_vmr: dict, lat, p_full, width: float) -> dict:
    """``ghg_vmr`` with the four trcmix gases turned into (ncol, nlev) profiles; other gases untouched."""
    return {k: (v * cam_trcmix_factor(k, lat, p_full, width) if k in _SCALE else v)
            for k, v in ghg_vmr.items()}
