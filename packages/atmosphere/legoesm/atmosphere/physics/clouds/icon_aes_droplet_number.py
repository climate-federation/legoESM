"""ICON AES prescribed cloud droplet number (``mo_aes_phy_diag.f90::droplet_number``).

ORACLE.  ICON release-2026.10 (7de853356c), ``src/atm_phy_aes/mo_aes_phy_diag.f90:134-205``.
The source gives no literature reference.  Per cell of pressure ``p``, with the land numbers
where ``sftlf > 0`` and not ``sftgif > 0`` (a glacier cell takes the SEA numbers):

  N = 1e6 cn2                                                    p >= 800 hPa
  N = 1e6 (cn1 + (cn2 - cn1) exp(1 - min(8, 80000/p)^2))         p <  800 hPa   [m-3]

ICON reads it only in the cloud optics of the AES radiation.  STANDALONE KERNEL: no driver,
scheme or radiation path of this repo calls it.

Hard form.  Both widths 0 (:data:`ICON_AES_DROPLET_NUMBER_HARD_LIMIT`) is ICON's expression in
ICON's evaluation order, bitwise equal to the compiled routine on the banked fixtures with
glibc's ``exp`` (hook ``_exp``) and the XLA flags of the oracle test
(``.physics-validator/icon_oracle/aes_phy_diag_helpers/RULES.md``).  With JAX's own ``exp``,
which is what a caller gets, and default XLA flags, 228 of the 7680 fixture cells differ from
ICON, by at most 7.25e-16 relative (job 11936434).

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5).  Pressure is traced, so both switches on it are
smooth; the land / glacier selection is a static surface mask and stays exact.

* ``comparison_rel_width``: ``IF (p < 80000)`` becomes a C1 blend of the two formulas over
  ``width * (p + 80000)`` below 80000 Pa; at 80000 Pa and more it is ICON's value.
* ``limiter_rel_width``: ``MIN(8, 80000/p)`` is written ``80000 / max(p, 10000)``, the same
  number for ``p > 0``, with a C1 max; value and derivative are finite at ``p = 0``.

KNOWN DIFFERENCES of the default from the hard form (relative, per cell; job 11932081, table
``tests/atmosphere/icon_aes_droplet_number_smooth_gaps.json``):

* ``comparison_rel_width``: up to 0.94 % more droplets over land and 0.79 % over sea with
  ICON's numbers, at 793 hPa (1 Pa sweep); zero outside 78415.8-80000 Pa.  Largest on the
  fixtures 1.06 % (``dn_edges``).
* ``limiter_rel_width``: no bit changes with ICON's numbers, because the capped term is
  4e-28 of ``cn2``.  Where ``cn1 = 0`` that term is the whole output (9.6e-20 m-3 on land in
  ``dn_edges``) and it is about 37.5 % larger at 10000 Pa, the maximum; zero
  outside 9900.49-10100.51 Pa.
* A negative pressure takes the cap here; ICON squares the negative ratio (kept at width 0).
* Non-finite pressure: NaN and +inf give ``cn2``, as in ICON; -inf gives NaN, where ICON gives
  ``1e6 (cn1 + (cn2 - cn1) e)`` (job 11932966).
* Except at -inf, the result still lies between ``cn1`` and ``cn2`` and, when ``cn2 > cn1``, still
  never decreases with pressure (to rounding).
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, fmin_gf10, if_
from legoesm.core.smooth import max_rel, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON AES prescribed cloud droplet number: a land or a sea number at p >= 800 hPa, "
        "decaying aloft as exp(1 - min(8, 80000/p)^2)."
    ),
    "inputs": {
        "p_full": "Pa (full-level pressure, any vertical order)",
        "sftlf": "1 (land fraction, only its sign is used)",
        "sftgif": "1 (glacier fraction, only its sign is used)",
    },
    "outputs": {"acdnc": "1/m^3 (cloud droplet number)"},
    "sign_convention": "A number, not a tendency; non-negative for non-negative cn* and p >= 0.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10 7de853356c src/atm_phy_aes/mo_aes_phy_diag.f90:134-205",
    "idealized_test": (
        "tests/atmosphere/test_icon_aes_droplet_number.py: bitwise vs the compiled routine at "
        "the hard limit; stored smooth gaps and check_grads at the default; cn2 at the surface, "
        "cn1 aloft."
    ),
}

__param_spec__ = {
    "IconAesDropletNumberConfig": {
        "scheme_key": "atm.clouds.IconAesDropletNumberConfig",
        "params": {},
        "excluded": {
            "cn1lnd": "ICON namelist value (aes_cop_nml); training bounds pending, no driver reads this kernel yet",
            "cn2lnd": "ICON namelist value (aes_cop_nml); training bounds pending, no driver reads this kernel yet",
            "cn1sea": "ICON namelist value (aes_cop_nml); training bounds pending, no driver reads this kernel yet",
            "cn2sea": "ICON namelist value (aes_cop_nml); training bounds pending, no driver reads this kernel yet",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
        },
    },
}

# --- profile shape (mo_aes_phy_diag.f90:180, :189) ---
_P_LOW_PA = 80000.0   # at this pressure and above it (lower troposphere) the number is constant
_RATIO_CAP = 8.0      # cap of 80000/p, reached at 100 hPa


class IconAesDropletNumberConfig(NamedTuple):
    """ICON defaults (``mo_aes_cop_config.f90:84-87``) and RULE 5 widths."""
    # --- droplet numbers [1e6 m-3 = cm-3]: 1 = at p <= 100 hPa, 2 = at p >= 800 hPa ---
    cn1lnd: float = 20.0
    cn2lnd: float = 180.0
    cn1sea: float = 20.0
    cn2sea: float = 80.0
    # --- RULE 5 widths (dimensionless; 0 = ICON's hard form) ---
    limiter_rel_width: float = 0.01
    comparison_rel_width: float = 0.01


ICON_AES_DROPLET_NUMBER_HARD_LIMIT = {"limiter_rel_width": 0.0, "comparison_rel_width": 0.0}

_exp = jnp.exp   # hook: the oracle test swaps in glibc's exp (XLA's differs in the last bit)


def _floating(x):
    x = jnp.asarray(x)
    return x.astype(jnp.result_type(x, float))      # integer / boolean -> JAX's default float


def _positive(x):
    """IEEE ``x > 0`` from the bits: XLA CPU flushes subnormals, so its ``5e-324 > 0`` is False."""
    x = _floating(x)
    return (jax.lax.bitcast_convert_type(x, jnp.dtype(f"int{x.dtype.itemsize * 8}")) > 0) & ~jnp.isnan(x)


def icon_aes_droplet_number(p_full, sftlf, sftgif,
                            config: IconAesDropletNumberConfig = IconAesDropletNumberConfig()):
    """Cloud droplet number [m-3], shape ``(ncol, nlev)``, of ``p_full (ncol, nlev)`` [Pa] and
    the land and glacier fractions ``sftlf``, ``sftgif (ncol,)`` (static masks: ICON tests > 0)."""
    widths = {k: getattr(config, k) for k in ICON_AES_DROPLET_NUMBER_HARD_LIMIT}
    for k, w in widths.items():
        validate_smoothing_width(f"IconAesDropletNumberConfig.{k}", w)
    p = _floating(p_full)
    land = (_positive(sftlf) & ~_positive(sftgif))[..., None]
    zn1 = jnp.where(land, config.cn1lnd, config.cn1sea).astype(p.dtype)
    zn2 = jnp.where(land, config.cn2lnd, config.cn2sea).astype(p.dtype)
    if widths["limiter_rel_width"] == 0:
        ratio = fmin_gf10(_P_LOW_PA / p, _RATIO_CAP)
    else:
        ratio = _P_LOW_PA / max_rel(p, _P_LOW_PA / _RATIO_CAP, widths["limiter_rel_width"])
    zprat = jnp.square(ratio)
    aloft = 1.0e6 * (zn1 + (zn2 - zn1) * _exp(1.0 - zprat))
    return if_(Switches(widths).cgt(p < _P_LOW_PA, _P_LOW_PA, p), aloft, zn2 * 1.0e6)
