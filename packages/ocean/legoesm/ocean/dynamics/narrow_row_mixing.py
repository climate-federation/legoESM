"""Lateral tracer mixing in lat-lon rows too narrow for the explicit step.

Near the pole the cells of a lat-lon grid are so narrow that the explicit zonal part
of the lateral tracer mixing breaks its limit ``nu dt / dx^2 <= 1/2`` (89.5 degrees at
1 degree and 300 s: ``dx`` = 971 m).  With ``use_polar_filter`` the rows poleward of
the filter's cutoff in which that number can exceed 1/8

* take no part in the explicit zonal mixing: the zonal faces are closed for ``K_h`` and
  ``K_bih``, and GM and Redi are off there, cross terms and ``K_33`` included, whole
  triads at a time (:func:`explicit_row_weight`);
* get the configured zonal diffusivity ``K_h + kappa_Redi`` in one backward-Euler solve
  after the step instead (:func:`implicit_row_number`, ``implicit_zonal_mixing``).

Meridional ``K_h`` and ``K_bih`` stay explicit: the rows are as far apart as elsewhere.
Both parts are in flux form with the live layer thickness, so heat and salt are kept.

Which rows: grid, step and the largest diffusivities the configuration can give, never
the model state.

KNOWN DIFFERENCE: in these rows there is no eddy-induced transport and no mixing along
sloping surfaces; a prognostic eddy energy still books the conversion there.  ``K_bih``
acts there as the harmonic diffusivity with the same rate for the shortest wave.
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.ocean.physics.lateral_mixing.config import __param_spec__ as _MIXING_SPEC
from legoesm.ocean.physics.lateral_mixing.eke import __param_spec__ as _EKE_SPEC

# Explicit zonal mixing number a row may have; the limit is 1/2, the rest is left for
# advection and the other explicit terms of the same step.
_EXPLICIT_LIMIT = 0.125
_SPEC = {**_EKE_SPEC, **_MIXING_SPEC}


def _top(cfg, scheme: str, name: str) -> float:
    """A coefficient's value; if it is trained (traced), the upper end of its range."""
    value = getattr(cfg, name)
    if not isinstance(value, jax.core.Tracer):
        return float(value)
    params = _SPEC[scheme]["params"]
    if name not in params:
        raise ValueError(
            f"use_polar_filter sizes its implicit rows from {name}, which has no declared "
            "range: keep it a plain number")
    return float(params[name]["bounds"][1])


def largest_diffusivities(config, grid) -> tuple[float, float]:
    """Upper bounds of the lateral tracer mixing: harmonic [m^2/s], biharmonic [m^4/s].

    Sum of what can act at once: ``K_h``, GM and Redi, each eddy closure with its cap.
    """
    harmonic = _top(config, "HarmonicConfig", "K_h")
    biharmonic = _top(config, "BiharmonicConfig", "K_bih")
    gm = config.gm_redi
    if gm is None:
        return harmonic, biharmonic
    skew = [_top(gm, "GMRediConfig", "kappa_GM")]
    redi = [_top(gm, "GMRediConfig", "kappa_Redi")]
    if gm.visbeck.enabled:
        skew.append(_top(gm.visbeck, "VisbeckConfig", "kappa_max"))
    if gm.treguier.enabled:
        skew.append(_top(gm.treguier, "TreguierConfig", "aei0"))
    if gm.eke is not None:
        skew.append(_top(gm.eke, "EKEConfig", "kappa_gm_max"))
        if gm.eke.geometric is not None:
            skew.append(_top(gm.eke.geometric, "GeometricConfig", "kappa_gm_max"))
            redi.append(_top(gm.eke.geometric, "GeometricConfig", "kappa_n_max"))
        redi += skew                              # Redi may follow the GM coefficient
    if gm.redi_coefficient != "constant":
        redi.append(_top(gm, "GMRediConfig", "redi_aht0"))
    if gm.kappa_redi_diffusive_velocity is not None:       # 1/2 U max(e1, e2)
        redi.append(0.5 * _top(gm, "GMRediConfig", "kappa_redi_diffusive_velocity")
                    * float(grid.radius) * max(float(grid.dlon), float(grid.dlat)))
    along = (max(redi) + _top(gm, "GMRediConfig", "K_iso_steep")) * (
        2.0 if gm.double_redi_diagonal else 1.0)
    if gm.slope_scheme == "centered" and gm.surface_complement:
        along += _top(gm, "GMRediConfig", "kappa_Redi")
    return harmonic + max(skew) + along, biharmonic


def _narrow(config, grid, dt, bounds, xp):
    """(rows that mix implicitly, dx^2 of every row); ``xp`` is numpy or jax.numpy."""
    dx2 = (xp.asarray(grid.cos_lat) * grid.radius * grid.dlon) ** 2
    number = (bounds[0] + 4.0 * bounds[1] / dx2) * dt / dx2
    cutoff = np.deg2rad(config.polar_filter.polar_filter_cutoff_lat_deg)
    return (number > _EXPLICIT_LIMIT) & (xp.abs(xp.asarray(grid.lat)) >= cutoff), dx2


def narrow_rows(config, grid, dt: float) -> np.ndarray:
    """The rows at step ``dt``, outside ``jit``; prints them once."""
    bounds = largest_diffusivities(config, grid)
    rows, _ = _narrow(config, grid, float(dt), bounds, np)
    lat = np.rad2deg(np.asarray(grid.lat, np.float64))
    _print_once(
        f"[polar] zonal tracer mixing implicit in {int(rows.sum())} of {rows.size} rows, "
        f"latitudes {lat[rows].round(2).tolist()} (diffusivity at most {bounds[0]:g} m2/s, "
        f"{bounds[1]:g} m4/s; step {float(dt):g} s)")
    return rows


@lru_cache(maxsize=None)
def _print_once(text: str) -> None:
    print(text, flush=True)


def explicit_row_weight(config, grid, dt, bounds=None) -> jax.Array | None:
    """1 for the rows that mix explicitly, 0 for the narrow ones, shape (n_lat,);
    ``None`` without the polar filter."""
    if not config.polar_filter.use_polar_filter:
        return None
    rows, _ = _narrow(config, grid, dt, bounds or largest_diffusivities(config, grid), jnp)
    return jnp.where(rows, 0.0, 1.0)


def implicit_row_number(config, grid, dt, bounds=None) -> jax.Array:
    """``nu dt / dx^2`` of the implicit solve per row, 0 where the row mixes explicitly."""
    rows, dx2 = _narrow(config, grid, dt, bounds or largest_diffusivities(config, grid), jnp)
    nu = config.K_h + 4.0 * config.K_bih / dx2
    gm = config.gm_redi
    if gm is not None:
        nu = nu + gm.kappa_Redi * (grid.cos_lat if gm.kappa_redi_lat_scaling else 1.0)
    return jnp.where(rows, nu * dt / dx2, 0.0)
