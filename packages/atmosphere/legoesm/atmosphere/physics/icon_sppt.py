"""ICON's SPPT core: physics tendencies and water perturbed by a given random pattern (stochastically perturbed parametrization tendencies).

ORACLE.  ICON release-2026.10-public (7de853356c), ``src/sppt/``:

* ``mo_sppt_config.f90`` ``configure_sppt`` (:96), lines 158-214: :func:`icon_sppt_taper`, the vertical taper of the pattern;
* ``mo_sppt_core.f90`` ``time_interpol_rn`` (:46), line 130: :func:`icon_sppt_tapered_pattern`;
* ``calc_tend`` (:152): :func:`icon_sppt_fast_tendency`;
* ``pert_tend`` (:193): :func:`icon_sppt_perturb`;
* ``apply_tend`` (:307) with ``negative2zero`` (fortran-support ``mo_fortran_tools.F90`` :2135): :func:`icon_sppt_apply`.

The random pattern is an INPUT: ICON's generator (its source is not in the released tree), the coarse latitude-longitude box and the
interpolations in space and time are not ported.  Standalone functions, nothing is wired.  ICON itself refuses SPPT on global
runs, together with large-scale forcing and with the two-moment microphysics (``mo_sppt_config.f90`` :318-353).

HARD LIMIT.  With ``IconSpptConfig(**ICON_SPPT_HARD_LIMIT)`` the operations and their order are ICON's: bitwise equal to the
compiled routines on the 21 banked cases (``.physics-validator/icon_oracle/nwp_sppt_core/RULES.md``) in float64 when XLA runs with
``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp`` and the C library is glibc.  With XLA's default flags the perturbed
tendencies of temperature and wind, the tracers and the added amounts differ by at most 2.3e-16 of the largest value of the array.

KNOWN DIFFERENCE at the default (CLAUDE.md RULE 5: the smooth form is kept, the gap is recorded).  The clip of the tracers at 0 is the
only branch on model state:

* ``positive_part_rel_width`` 0.01, :func:`icon_sppt_apply`: with q the tracer, dq its change and b = 0.01 (|q| + |dq|), the default
  keeps ``x t (2 - t)``, ``t = x / b``, of what is left, ``x = q + dq``, for 0 < x < b, and is ICON's value elsewhere (a clipped negative
  tracer that nothing perturbs may be -0 instead of +0).  It never keeps less than 0, nor more than ICON but for the last bit; the
  shortfall is at most 4/27 b, 0.3 % of the larger of |q| and |dq|.  INVARIANT BROKEN: ICON's clip only adds water, the default also takes
  the shortfall away inside the band; the returned amount is negative there.
* A cell without a change (above ``start_level``, outside ``active``, a tracer that is not perturbed) is never in the band, because
  x = q and b = 0.01 |q|: the value is ICON's, and the derivative jumps from 0 (q < 0) to 1 (q >= 0) as in ICON's form.  At q = dq = 0
  the derivative is 1, so that a dry cell can gain water (JAX gives 1 there for ICON's expression too).

The recorded gaps are in ``tests/atmosphere/icon_sppt_smooth_gaps.json``.

With ``fast`` the tendency of the fast physics (saturation adjustment, microphysics, turbulence), already in the state, and
``slow`` the one still to be added by the dynamics, per cell:

* temperature and wind: ``(1 + r) slow + fast r``;
* water: only the perturbation, ``(conv / rho + fast) r``, because the unperturbed tendencies are in the tracers already.

ICON as it is:

* :func:`icon_sppt_apply` DOES NOT CONSERVE WATER: a tracer that would become negative is set to 0, which adds water, and ICON does
  not account for it.  The added amount is returned.  The clip acts on every tracer that is given, water or not, on all levels;
* the taper is 0 down to the level that contains 50 hPa and 1 from the level that contains 100 hPa (also if it contains both), in the
  pressure of ICON's reference atmosphere.  For a table of heights in which no level contains 50, 100 or 870 hPa, ICON reads variables it never set;
  here that is a ValueError.

Conventions.  Arrays ``(..., nlev)``, level 0 = model top.  Tendencies are positive for a gain.
"""
from __future__ import annotations

import math
import operator
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, clip_q
from legoesm.core.smooth import validate_smoothing_width

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "Core of ICON's SPPT (release-2026.10): physics tendencies of temperature and wind, and the water tracers, perturbed by a given "
        "random pattern r with ICON's vertical taper; the pattern itself is an input."
    ),
    "inputs": {
        "pattern, r, taper": "1", "height_half": "m", "rho": "kg/m^3", "dt": "s", "tracers": "kg/kg (tracers that are not water: any unit)",
        "slow, fast": "t K/s, u and v m/s^2, water 1/s", "conv": "kg/(m^3 s)", "water": "1/s",
    },
    "outputs": {
        "slow tendencies": "t K/s, u and v m/s^2", "perturbation of the water tendencies": "1/s",
        "tracers, amount added by the clip": "unit of the tracer",
    },
    "sign_convention": (
        "Tendencies positive = gain; r > 0 strengthens a tendency of either sign. Amount added = new - unclipped tracer, positive where the "
        "clip creates water. Level 0 = model top."
    ),
    # neither the perturbation (r differs from level to level and between the parts of the physics) nor the clip conserves water or energy
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c src/sppt/mo_sppt_core.f90 and mo_sppt_config.f90; no paper is cited there.",
    "idealized_test": (
        "tests/atmosphere/test_icon_sppt_oracle.py: bitwise vs the compiled oracle at the hard limit; "
        "tests/atmosphere/test_icon_sppt_smooth.py: RULE 5 stored gaps, check_grads, water budget of the clip."
    ),
}

__param_spec__ = {
    "IconSpptConfig": {
        "scheme_key": "atm.stochastic.IconSpptConfig",
        "params": {},
        "excluded": {
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
        },
    },
}

# --- ICON's reference atmosphere for the taper (mo_sppt_config.f90:119-121) ---
_SCALE_HEIGHT = 10000.0         # [m] h_scal
_DELTA_T = 75.0                 # [K] delta_t, sea level minus stratosphere
_T_SEA_LEVEL = 288.15           # [K] t0sl
# --- reference levels (mo_sppt_config.f90:178-190) ---
_P_ZERO = 50.0e2                # [Pa] no perturbation down to the level that contains it
_P_FULL = 100.0e2               # [Pa] full perturbation from the level that contains it
_P_LOW = 870.0e2                # [Pa] looked up by ICON, without influence on the taper

_WITH_CONVECTION = ("qv", "qc", "qi")           # species with a convective tendency
_CONVECTIVE_PRECIPITATION = ("qr", "qs")        # these have one only with detrain_conv_prec
_WATER = (*_WITH_CONVECTION, *_CONVECTIVE_PRECIPITATION, "qg")     # graupel only from the fast physics


class IconSpptConfig(NamedTuple):
    """Options, with the defaults of ICON's namelists, and the smooth form."""

    detrain_conv_prec: bool = False             # ldetrain_conv_prec (mo_nwp_phy_nml.f90:244): convection detrains rain and snow
    # --- smooth form (CLAUDE.md RULE 5); ICON = ICON_SPPT_HARD_LIMIT ---
    positive_part_rel_width: float = 0.01       # clip of the tracers at 0: C1 over width x (|tracer| + |change|)


ICON_SPPT_HARD_LIMIT = {"positive_part_rel_width": 0.0}         # config._replace(**this): ICON


def icon_sppt_taper(height_half) -> jax.Array:
    """Factor of the pattern on each level, 0 to 1, from the heights [m] of the ``nlev + 1`` interfaces, model top first: ICON's ``vct_a``,
    the one table of the domain, which ends at 0 m, not the heights of a column over terrain.

    Set-up work on the host in double precision: the heights must be numbers, not traced values."""
    height = np.asarray(height_half, dtype=np.float64)
    if height.ndim != 1 or height.size < 2 or not (np.diff(height) < 0.0).all():
        raise ValueError("height_half must be one column of interface heights that decrease from the model top downward")
    t00 = _T_SEA_LEVEL - _DELTA_T
    exponent = constants.g_icon / constants.R_d_icon * _SCALE_HEIGHT / t00
    sigma = np.array([math.exp(-(exponent * math.log((math.exp(z / _SCALE_HEIGHT) * t00 + _DELTA_T) / (t00 + _DELTA_T))))
                      for z in height])                                                         # :164-169
    p_top, p_bottom = constants.p0ref_icon * sigma[:-1], constants.p0ref_icon * sigma[1:]

    def level_with(pressure):                                                                   # :173-192
        found = np.flatnonzero((p_top <= pressure) & (pressure < p_bottom))
        if found.size != 1:
            raise ValueError(f"no level contains {pressure / 100.0:g} hPa of ICON's reference atmosphere (the interfaces reach "
                             f"from {p_top[0] / 100.0:g} to {p_bottom[-1] / 100.0:g} hPa): ICON reads a level index it never set there")
        return int(found[0])

    k_zero, k_full, _ = map(level_with, (_P_ZERO, _P_FULL, _P_LOW))
    taper = np.ones(sigma.size - 1)                                                             # :196-214
    taper[:k_zero + 1] = 0.0
    ramp = slice(k_zero + 1, k_full)
    p_mid = constants.p0ref_icon * 0.5 * (sigma[:-1] + sigma[1:])
    taper[ramp] = (p_mid[ramp] - p_top[k_zero]) / (p_top[k_full] - p_top[k_zero])
    taper[k_full:] = 1.0                        # last: with both pressures in one level ICON gives it 1
    return jnp.asarray(taper)


def icon_sppt_tapered_pattern(pattern, taper):
    """r on all levels from the random number of each column, ``pattern`` (...), which must be a number in every column: there is no mask here."""
    return pattern[..., None] * taper


def icon_sppt_fast_tendency(new, old, dt):
    """Tendency of the fast physics from the states after and before it, which must be numbers in every column: there is no mask here.
    :func:`icon_sppt_step` replaces undefined ones of columns that are not treated before it calls this."""
    return (new - old) / dt


def icon_sppt_perturb(r, rho, slow, fast, conv, *, active=None, config: IconSpptConfig = IconSpptConfig()):
    """ICON ``pert_tend``: ``(slow tendencies with perturbation, perturbation of the water tendencies)``, two dicts.

    ``r`` from :func:`icon_sppt_tapered_pattern`; ``rho`` [kg/m3] > 0 where ``active``.  ``slow`` holds "t" [K/s], "u" and "v" [m/s2]; ``fast`` the
    same and "qv", "qc", "qi", "qr", "qs" [1/s], with graupel also "qg"; ``conv`` the convective tendencies of "qv", "qc", "qi"
    [kg/(m3 s)], with ``config.detrain_conv_prec`` also of "qr" and "qs".  Where the mask ``active`` (...) is false (ICON's lateral
    boundary zone) nothing is perturbed.  ``config`` is static under ``jax.jit``."""
    def where_active(perturbed, else_):
        return perturbed if active is None else jnp.where(active[..., None], perturbed, else_)

    # what is not treated may be undefined; it could reach a derivative only by the factors r and rho
    r, rho = where_active(r, 0.0), where_active(rho, 1.0)
    slow = {k: where_active((1.0 + r) * slow[k] + fast[k] * r, slow[k]) for k in ("t", "u", "v")}       # :228-236
    convective = _WITH_CONVECTION + (_CONVECTIVE_PRECIPITATION if config.detrain_conv_prec else ())
    species = _WATER if "qg" in fast else _WATER[:-1]
    water = {k: (conv[k] / rho + fast[k]) * r if k in convective else fast[k] * r for k in species}     # :243-292
    return slow, {k: where_active(q, 0.0) for k, q in water.items()}


def icon_sppt_apply(tracers, water, dt, *, start_level=1, active=None, config: IconSpptConfig = IconSpptConfig()):
    """ICON ``apply_tend``: ``(new tracers, amount added by the clip at 0)``, two dicts with the keys of ``tracers``.

    ``water`` [1/s] from :func:`icon_sppt_perturb` acts from ``start_level`` (ICON's ``kstart_moist``, a static number from 1)
    downward and, if ``active`` (...) is given, only in the columns where it is true.  The clip acts on every tracer everywhere; it is
    smooth over ``config.positive_part_rel_width`` (static, from 0 to 1), where the amount can be negative."""
    width = config.positive_part_rel_width
    validate_smoothing_width("IconSpptConfig.positive_part_rel_width", width)
    if width > 1.0:                             # the clip would change tracers that nothing perturbs
        raise ValueError(f"IconSpptConfig.positive_part_rel_width must not be above 1, got {width!r}")
    nlev = next(iter(tracers.values())).shape[-1]
    start_level = operator.index(start_level)
    if not 1 <= start_level <= nlev:
        raise ValueError(f"start_level must be from 1 to {nlev}, got {start_level}")
    if wrong := set(water) - (set(tracers) & set(_WATER)):
        raise ValueError(f"perturbations of {sorted(wrong)}, which are not water species among the tracers")
    treated = jnp.arange(nlev) >= start_level - 1
    if active is not None:
        treated = treated & active[..., None]
    water = {k: jnp.where(treated, w, 0.0) for k, w in water.items()}   # what is not treated must not reach a derivative either
    unclipped = {k: jnp.where(treated, water[k] * dt + q, q) if k in water else q for k, q in tracers.items()}  # :358-366
    size = {k: jnp.abs(q) + (jnp.abs(jnp.where(treated, water[k] * dt, 0.0)) if k in water else 0.0) for k, q in tracers.items()}
    switches = Switches({"positive_part_rel_width": width})
    new = {k: clip_q(switches, (jnp.abs(q) + q) * 0.5, q, size[k]) for k, q in unclipped.items()}   # negative2zero: +0 for -0
    return new, {k: new[k] - unclipped[k] for k in new}


def icon_sppt_step(pattern, taper, rho, dt, t_old, t_new, tracers_old, tracers_new, slow, fast_wind, conv, *,
                   start_level=1, active=None, config: IconSpptConfig = IconSpptConfig()):
    """One step in ICON's order (mo_nh_interface_nwp.f90:1479-1523, 2603, 2698): ``(slow tendencies, tracers, amount added by the clip)``.

    ``_old`` and ``_new`` are the states before and after the fast physics; ``fast_wind`` holds the turbulence tendencies "u" and "v";
    the other arguments are those of :func:`icon_sppt_tapered_pattern`, :func:`icon_sppt_perturb` and :func:`icon_sppt_apply`."""
    # what is not treated may be undefined and must not reach the derivative by what the columns share, ``dt`` and ``taper``
    if active is not None:
        pattern = jnp.where(active, pattern, 0.0)

    def tendency(new, old):
        if active is not None:
            new, old = (jnp.where(active[..., None], x, 0.0) for x in (new, old))
        return icon_sppt_fast_tendency(new, old, dt)

    r = icon_sppt_tapered_pattern(pattern, taper)
    fast = {"t": tendency(t_new, t_old), **fast_wind,
            **{k: tendency(tracers_new[k], tracers_old[k]) for k in _WATER if k in tracers_new}}
    slow, perturbation = icon_sppt_perturb(r, rho, slow, fast, conv, active=active, config=config)
    return slow, *icon_sppt_apply(tracers_new, perturbation, dt, start_level=start_level, active=active, config=config)
