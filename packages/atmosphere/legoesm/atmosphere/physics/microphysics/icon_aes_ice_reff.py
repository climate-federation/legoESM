"""ICON AES ice effective radius and mean ice-crystal mass (mo_snow_ice_reff).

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

Not ported (vote D1): the Fu-needle radii ``snow_reff_funeedles``, ``snow_x``,
``ice_reff_funeedles``, ``reff_funeedles_snow``, ``reff_funeedles_ice``, which no code of ICON
2026.10 calls, and ``init_reff_funeedles``, which ICON calls once but which only sets the
coefficients those functions read; the compiled outputs of all six are banked.

HARD FORM.  With ``ICON_AES_SNOW_ICE_REFF_HARD_LIMIT`` (all widths 0) every IF is a ``where``
on ICON's condition, the Fortran evaluation order is kept, ``**`` goes through the ``_pow``
hook (gfortran calls glibc ``pow``; the oracle comparison swaps it in), and the unsuffixed
literals ``1.0e-8`` are single precision, as in ICON's build (rule S1).  The constants are
read from the traced ``consts`` pytree, so XLA does not see them as literals it could fold
together (vote B5).  With x64, ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'`` and glibc ``pow`` / ``exp`` the two functions then equal
the compiled oracle bitwise on the banked fixtures (``port/compare_port.py``; 7426 points in
five cases), except in the subnormal cells described below.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5, votes P1-P6), one width per traced-state switch
of :class:`IconAesSnowIceReffConfig`:

* ``presence_width`` (1e-9 kg/m3): ``iwc > 0`` is a one-sided C1 step of ``rho qi`` over
  ``0 .. presence_width``, and the radius the blend from ``1e-8`` m to Moss.  The step falls
  as ``qi**2``, which bounds the derivative of ``qi**0.216`` at zero ice; the ``pow`` of a
  cell without ice is not evaluated on its ``iwc``.
* ``temperature_width_K`` (0.1 K): ``temp < tmelt`` is a one-sided C1 step over the 0.1 K
  below ``tmelt``; at and above ``tmelt`` the mass is 0 as in ICON.
* ``limiter_rel_width`` (0.01): the cap ``MIN(nimax, ...)`` of ``ice_number``.

KNOWN DIFFERENCE, smooth default against ICON's hard form (job 11932187; every fixture point is
stored in ``tests/atmosphere/microphysics/unit/icon_aes_ice_reff_smooth_gaps.json``, measured
against this module's hard form with ``jnp.power`` / ``jnp.exp``, which is ICON to 3 ulp except in
the subnormal cells below):

* radius, only where ``0 < rho qi < 1e-9`` kg/m3: smaller than ICON's by up to 2.67e-6 m (at
  ``rho qi = 2e-10``, where ICON has 2.99e-6 m); as ``rho qi -> 0`` it tends to ICON's no-ice
  value ``1e-8`` m where ICON's own radius tends to 0;
* crystal mass, only within 0.1 K below ``tmelt``: smaller than ICON's, by all of it just below
  ``tmelt``; no change of sign;
* crystal mass within about 0.03 K of the temperature where the ice number reaches its cap
  (237.56 K): larger than ICON's by at most 0.251 %.

Elsewhere the default is ICON's formula.  Both outputs are diagnostics, so no budget changes.
``ICON_AES_SNOW_ICE_REFF_HARD_LIMIT`` recovers ICON.

KNOWN DIFFERENCE, subnormal numbers (both forms; measured on the banked case
``subnormal``, job 11922794, RULES.md):
XLA's CPU backend treats subnormal numbers (below 2.2e-308) as zero.  Where ``qi`` or
``iwc`` is subnormal and ICON's ``iwc`` is not zero (60 banked cells, in 48 of them ``iwc``
itself is subnormal) ICON returns a Moss radius of 1.2e-74 to 4.5e-71 m and this port the
no-ice value ``1e-8`` m; ``ice_x`` is 0 where ICON's is subnormal (37 banked cells).  NOT MEASURED, read off the code: with a NaN
temperature ``ice_number`` returns ``nimax / rho`` (the graupel port's gfortran 8 MIN rule)
where gfortran 10.2 returns NaN; ICON defines no behaviour for non-finite input.

Conventions: elementwise, arrays of any broadcastable shape; every input finite,
``temp >= 0`` [K], ``rho > 0`` [kg/m3], ``qi`` [kg/kg] (mass of ice per mass of air).
Derivatives of the default, sampled for ``temp`` 0 to 400 K and ``|qi| <= 1`` (jobs 11932839,
11933042): finite in float32 and float64 for ``rho`` 1e-16 to 1e6 kg/m3.  In float32 reverse
mode the ``temp`` and ``rho`` derivatives of the quotient in ``ice_x`` underflow to 0 where
``|qi| / ice_number**2`` is below 1.2e-38 (at the cap of the ice number: ``|qi|`` below about
``7e-28 / rho**2``, 7e-20 kg/kg at 1e-4 kg/m3), and those of the radius are wrong where
``rho qi`` is below about 1e-25 kg/m3.  A derivative of ``ice_x`` is not finite, though its
value is, where the exponential of ``ice_number`` overflows (``temp`` = -100 K in float32) or
``nimax / rho**2`` does (``rho`` <= 1e-17 in float32, 1e-160 in float64).

Reference: Moss, S. J., Francis, P. N., and Johnson, D. G. (1996), Proc. 12th Int. Conf.
on Clouds and Precipitation, 1255-1258; Cooper (1986) for the ice number.
"""
from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.microphysics.icon_aes_graupel import (
    ice_number,
    icon_aes_graupel_constants,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, if_
from legoesm.core.smooth import validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON AES (release-2026.10 mo_snow_ice_reff) effective radius of cloud ice after Moss "
        "et al. (1996), r = 83.8 IWC**0.216 um, and mean ice-crystal mass qi / ice_number."
    ),
    "inputs": {"temp": "K", "rho": "kg/m^3", "qi": "kg/kg"},
    "outputs": {"ice_reff_moss": "m", "ice_x": "kg"},
    "sign_convention": "Diagnostic, elementwise: no flux, no tendency, no prognostic state is changed.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_snow_ice_reff.f90; Moss, Francis and Johnson "
        "(1996), Proc. 12th Int. Conf. on Clouds and Precipitation, 1255-1258"
    ),
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_icon_aes_ice_reff.py: bitwise vs the compiled "
        "oracle (gfortran 10.2 -O0, ICON's literal kinds) on the banked fixtures at the hard limit "
        "(glibc pow/exp hooks, XLA ISA SSE4_2, algsimp off); no ice -> 1e-8 m; temp >= tmelt -> "
        "ice_x = 0.  test_icon_aes_ice_reff_smooth.py: RULE 5 stored gaps; check_grads."
    ),
}

__param_spec__ = {
    "IconAesSnowIceReffConfig": {
        "scheme_key": "atm.microphysics.IconAesSnowIceReffConfig",
        "params": {},
        "excluded": {
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote P10)",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote P10)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote P10)",
        },
    },
}

# --- mo_snow_ice_reff.f90 literals ---
_REFF_EPS = float(np.float32(1.0e-8))  # unsuffixed 1.0e-8 (:106, :164): single precision in ICON (rule S1)
_MOSS_G_PER_KG = 1000.0                # iwc = 1000 qi rho [g/m3] (:160)
_MOSS_A_UM = 83.8                      # Moss et al. (1996) prefactor [um at 1 g/m3] (:162)
_MOSS_B = 0.216                        # Moss et al. (1996) exponent [1] (:162)
_MOSS_UM_TO_M = 1.0e-6                 # [m/um] (:162)

_pow = jnp.power   # hook: the oracle comparison swaps in glibc pow


class IconAesSnowIceReffConfig(NamedTuple):
    """RULE 5 widths; 0 = ICON's hard switch (:data:`ICON_AES_SNOW_ICE_REFF_HARD_LIMIT`)."""
    presence_width: float = 1.0e-9      # iwc > 0: C1 step over 0 < rho qi < this [kg/m^3]
    temperature_width_K: float = 0.1    # temp < tmelt: C1 step over this many K below tmelt [K]
    limiter_rel_width: float = 0.01     # MIN(nimax, ...) of ice_number: C1 band width*(|a|+|b|)


ICON_AES_SNOW_ICE_REFF_HARD_LIMIT = dict.fromkeys(IconAesSnowIceReffConfig._fields, 0.0)


def icon_aes_snow_ice_reff_widths(
        config: IconAesSnowIceReffConfig = IconAesSnowIceReffConfig()) -> dict[str, float]:
    """The widths of ``config`` (static), validated."""
    widths = config._asdict()
    for k, v in widths.items():
        validate_smoothing_width(f"IconAesSnowIceReffConfig.{k}", v)
    if widths["limiter_rel_width"] > 1.0:   # above 2 the C1 minimum of two positive numbers can be negative
        raise ValueError(f"IconAesSnowIceReffConfig.limiter_rel_width must be <= 1, got {config.limiter_rel_width!r}")
    return widths


def icon_aes_ice_reff_constants() -> dict[str, float]:
    """mo_aes_graupel's constants (``ice_number`` reads them) and this module's literals as
    Python floats; the kernels take the dict as a traced pytree (vote B5)."""
    return dict(icon_aes_graupel_constants(), reff_eps=_REFF_EPS, moss_g_per_kg=_MOSS_G_PER_KG,
                moss_a_um=_MOSS_A_UM, moss_b=_MOSS_B, moss_um_to_m=_MOSS_UM_TO_M)


def icon_aes_ice_reff_moss(consts, rho, qi, config: IconAesSnowIceReffConfig = IconAesSnowIceReffConfig()):
    """``ice_reff_moss``: effective radius of cloud ice [m].  ICON's argument ``temp`` is
    unused there and dropped here (vote B4)."""
    c, sw = consts, Switches(icon_aes_snow_ice_reff_widths(config))
    iwc = c["moss_g_per_kg"] * qi * rho
    ice = sw.gt("presence_width", iwc > 0.0, iwc, c["moss_g_per_kg"])   # the width in g/m3, as iwc
    r = c["moss_a_um"] * _pow(sw.safe(iwc, ice), c["moss_b"]) * c["moss_um_to_m"]
    return if_(ice, r, c["reff_eps"])


def icon_aes_ice_x(consts, temp, rho, qi, config: IconAesSnowIceReffConfig = IconAesSnowIceReffConfig()):
    """``ice_x``: mean mass of an ice crystal [kg]; ``+0.0`` at and above ``tmelt``."""
    c, sw = consts, Switches(icon_aes_snow_ice_reff_widths(config))
    cold = sw.tgt(temp < c["tmelt"], c["tmelt"] - temp)
    return if_(cold, qi / (ice_number(sw, c, temp, rho) + c["reff_eps"]), 0.0)
