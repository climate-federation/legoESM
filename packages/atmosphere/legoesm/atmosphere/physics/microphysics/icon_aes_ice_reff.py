"""ICON AES ice effective radius and mean ice-crystal mass (mo_snow_ice_reff) -- hard form.

ORACLE.  ICON release-2026.10-public (7de853356c)
``src/atm_phy_aes/mo_cloud_mig/mo_snow_ice_reff.f90``, compiled with gfortran 10.2
``-O0 -ffp-contract=off``.  Harness, banked fixtures and the rule table:
``.physics-validator/icon_oracle/aes_snow_ice_reff/`` (``RULES.md``).

* :func:`icon_aes_ice_reff_moss` -- ``ice_reff_moss`` (:147), the effective radius of cloud
  ice that ICON's AES radiation passes to the RRTMGP cloud optics
  (``mo_interface_aes_rad.f90:132``): Moss, Francis and Johnson (1996),
  ``r = 83.8 IWC**0.216`` micrometres with ``IWC = 1000 qi rho`` in g/m3, and ``1e-8`` m
  where ``IWC <= 0``.  The routine has no bounds: ICON clamps the radius afterwards to the
  range of its cloud-optics table (``mo_rte_rrtmgp_interface.f90``, not part of this module).
* :func:`icon_aes_ice_x` -- ``ice_x`` (:100), the mean mass of an ice crystal,
  ``qi / (ice_number(T, rho) + eps)`` below ``tmelt`` and 0 at and above it (ICON's output
  diagnostic ``x_ice``).  ``ice_number`` is mo_aes_graupel's Cooper number, reused from
  :mod:`~legoesm.atmosphere.physics.microphysics.icon_aes_graupel` (CLAUDE.md RULE 4).

Not ported (vote D1): ``init_reff_funeedles``, ``snow_reff_funeedles``, ``snow_x``,
``ice_reff_funeedles``, ``reff_funeedles_snow``, ``reff_funeedles_ice`` -- the Fu-needle
radii, which no code of ICON 2026.10 calls; their compiled outputs are banked.

THIS IS ICON'S HARD FORM (stage B of the port).  Every IF is a ``where`` on the same
condition, the Fortran evaluation order is kept, ``**`` goes through the ``_pow`` hook
(gfortran calls glibc ``pow``; the oracle comparison swaps it in), and the unsuffixed
literals ``1.0e-8`` are single precision, as in ICON's build (rule S1).  The constants are
read from the traced ``consts`` pytree, so XLA does not see them as literals it could fold
together (vote B5).  With x64, ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'`` and glibc ``pow`` / ``exp`` the two functions equal the
compiled oracle bitwise on the banked fixtures (``port/compare_port.py``; 7426 points in
five cases), except in the subnormal cells described under KNOWN DIFFERENCE.

NOT YET DIFFERENTIABLE BY DEFAULT (CLAUDE.md RULE 5 is the next stage): the three
traced-state switches -- ``iwc > 0``, ``temp < tmelt`` and the cap ``MIN(nimax, ...)``
inside ``ice_number`` -- are hard.  The radius jumps to ``1e-8`` m at ``iwc = 0``, its
derivative is unbounded as ``iwc -> 0+``, the unselected ``pow`` of ``iwc <= 0`` is not
guarded against a NaN derivative (vote B6), and ``ice_x`` jumps at ``tmelt``.

KNOWN DIFFERENCE (measured on the banked case ``subnormal``, job 11922794, RULES.md):
XLA's CPU backend treats subnormal numbers (below 2.2e-308) as zero.  Where ``qi`` or
``iwc`` is subnormal and ICON's ``iwc`` is not zero (60 banked cells, in 48 of them ``iwc``
itself is subnormal) ICON returns a Moss radius of 1.2e-74 to 4.5e-71 m and this port the
no-ice value ``1e-8`` m; ``ice_x`` is 0 where ICON's is subnormal (37 banked cells).  NOT MEASURED, read off the code: with a NaN
temperature ``ice_number`` returns ``nimax / rho`` (the graupel port's gfortran 8 MIN rule)
where gfortran 10.2 returns NaN; ICON defines no behaviour for non-finite input.

Conventions: elementwise, arrays of any broadcastable shape; every input finite,
``rho > 0``.  ``temp`` [K], ``rho`` [kg/m3], ``qi`` [kg/kg] (mass of ice per mass of air).

Reference: Moss, S. J., Francis, P. N., and Johnson, D. G. (1996), Proc. 12th Int. Conf.
on Clouds and Precipitation, 1255-1258; Cooper (1986) for the ice number.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import (
    ICON_AES_GRAUPEL_HARD_LIMIT,
    ice_number,
    icon_aes_graupel_constants,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches

__physics_contract__ = {
    "summary": (
        "ICON AES (release-2026.10 mo_snow_ice_reff) effective radius of cloud ice after Moss "
        "et al. (1996), r = 83.8 IWC**0.216 um, and mean ice-crystal mass qi / ice_number; "
        "ICON's hard form."
    ),
    "inputs": {"temp": "K", "rho": "kg/m^3", "qi": "kg/kg"},
    "outputs": {"ice_reff_moss": "m", "ice_x": "kg"},
    "sign_convention": "Diagnostic, elementwise: no flux, no tendency, no prognostic state is changed.",
    "conserves": ["none"],
    "differentiable": False,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_snow_ice_reff.f90; Moss, Francis and Johnson "
        "(1996), Proc. 12th Int. Conf. on Clouds and Precipitation, 1255-1258"
    ),
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_icon_aes_ice_reff.py: bitwise vs the compiled "
        "oracle (gfortran 10.2 -O0, ICON's literal kinds) on the banked fixtures (glibc pow/exp "
        "hooks, XLA ISA SSE4_2, algsimp off); no ice -> 1e-8 m; temp >= tmelt -> ice_x = 0."
    ),
}

# --- mo_snow_ice_reff.f90 literals ---
_REFF_EPS = float(np.float32(1.0e-8))  # unsuffixed 1.0e-8 (:106, :164): single precision in ICON (rule S1)
_MOSS_G_PER_KG = 1000.0                # iwc = 1000 qi rho [g/m3] (:160)
_MOSS_A_UM = 83.8                      # Moss et al. (1996) prefactor [um at 1 g/m3] (:162)
_MOSS_B = 0.216                        # Moss et al. (1996) exponent [1] (:162)
_MOSS_UM_TO_M = 1.0e-6                 # [m/um] (:162)

_HARD = Switches(ICON_AES_GRAUPEL_HARD_LIMIT)
_pow = jnp.power   # hook: the oracle comparison swaps in glibc pow


def icon_aes_ice_reff_constants() -> dict[str, float]:
    """mo_aes_graupel's constants (``ice_number`` reads them) and this module's literals as
    Python floats; the kernels take the dict as a traced pytree (vote B5)."""
    return dict(icon_aes_graupel_constants(), reff_eps=_REFF_EPS, moss_g_per_kg=_MOSS_G_PER_KG,
                moss_a_um=_MOSS_A_UM, moss_b=_MOSS_B, moss_um_to_m=_MOSS_UM_TO_M)


def icon_aes_ice_reff_moss(consts, rho, qi):
    """``ice_reff_moss``: effective radius of cloud ice [m].  ICON's argument ``temp`` is
    unused there and dropped here (vote B4)."""
    c = consts
    iwc = c["moss_g_per_kg"] * qi * rho
    return jnp.where(iwc > 0.0, c["moss_a_um"] * _pow(iwc, c["moss_b"]) * c["moss_um_to_m"], c["reff_eps"])


def icon_aes_ice_x(consts, temp, rho, qi):
    """``ice_x``: mean mass of an ice crystal [kg]; ``+0.0`` at and above ``tmelt``."""
    c = consts
    return jnp.where(temp < c["tmelt"], qi / (ice_number(_HARD, c, temp, rho) + c["reff_eps"]), 0.0)
