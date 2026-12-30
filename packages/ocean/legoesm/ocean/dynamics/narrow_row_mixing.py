"""Lateral tracer mixing in lat-lon rows too narrow for the explicit step.

Near the pole the cells of a lat-lon grid are so narrow that the explicit zonal part
of the lateral tracer mixing breaks its limit ``nu dt / dx^2 <= 1/2`` (89.5 degrees at
1 degree and 300 s: ``dx`` = 971 m).  With ``use_polar_filter`` the rows in which
that number can exceed 1/8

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
sloping surfaces (a steep-slope floor ``K_iso_steep`` stays, meridionally).  ``K_bih`` acts
there as the harmonic diffusivity with the same rate for the shortest wave.

LIMITS: advection stays explicit with its own limit ``U dt / dx <= 1``; the filter takes the
short waves out of the currents, not a current along the whole row.  At 1 degree and 1800 s
that is 0.54 m/s in the row at 89.5 degrees.  Switching whole triads off keeps heat and salt and the pairs of fluxes, but in the
top and bottom level the triad scheme weights the two halves of a pair differently
(1/2 and 1/4), so beside a narrow row, as beside a step in the sea floor, variance need not
fall for every field.  A trained coefficient counts with the upper end of its range, so a
training run can treat a few more rows as narrow than a plain run with the same value.
"""

from __future__ import annotations

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.ocean.physics.lateral_mixing.config import __param_spec__ as _SPEC

# Explicit zonal mixing number a row may have; the limit is 1/2, the rest is left for
# advection and the other explicit terms of the same step.
_EXPLICIT_LIMIT = 0.125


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


def _refuse_unsupported(config) -> None:
    """Configurations the implicit rows cannot stand in for.  ``ValueError`` names them."""
    gm = config.gm_redi
    bad = {
        "outer_integrator other than 'forward_euler' and 'ab2' (it advances tracers over "
        "another step than the rows are built for)":
            config.outer_integrator not in ("forward_euler", "ab2"),
        "momentum_time_integrator='rk3_ws' (its stages do not filter the currents they build)":
            config.momentum_time_integrator == "rk3_ws",
        "prescribed_flow (a held flow is not filtered, so its Courant number is unlimited)":
            config.prescribed_flow is not None,
    }
    if gm is not None:
        bad.update({
            "gm_redi.eke (the eddy energy would book a conversion the rows do not make)":
                gm.eke is not None,
            "gm_redi.veros_triad_weights (they exceed 1 over uneven layers, so the "
            "coefficients do not bound the mixing)": gm.veros_triad_weights,
            "gm_redi.slope_scheme='nemo_iso_lap' (it averages the coefficient over rows)":
                gm.slope_scheme == "nemo_iso_lap",
            "a Redi coefficient that varies in space (redi_coefficient, "
            "kappa_redi_lat_scaling, kappa_redi_diffusive_velocity)":
                gm.redi_coefficient != "constant" or gm.kappa_redi_lat_scaling
                or gm.kappa_redi_diffusive_velocity is not None,
        })
    named = [k for k, v in bad.items() if v]
    if named:
        raise ValueError("use_polar_filter does not support " + "; nor ".join(named))


def largest_diffusivities(config) -> tuple[float, float]:
    """Upper bounds of the lateral tracer mixing: harmonic [m^2/s], biharmonic [m^4/s].

    Sum of what can act at once: ``K_h``, GM and Redi, each eddy closure with its cap.
    """
    _refuse_unsupported(config)
    harmonic = _top(config, "HarmonicConfig", "K_h")
    biharmonic = _top(config, "BiharmonicConfig", "K_bih")
    gm = config.gm_redi
    if gm is None:
        return harmonic, biharmonic
    skew = [_top(gm, "GMRediConfig", "kappa_GM")]
    if gm.visbeck.enabled:
        skew.append(_top(gm.visbeck, "VisbeckConfig", "kappa_max"))
    if gm.treguier.enabled:
        skew.append(_top(gm.treguier, "TreguierConfig", "aei0"))
    redi, floor = (_top(gm, "GMRediConfig", n) for n in ("kappa_Redi", "K_iso_steep"))
    along = (redi + floor) * (2.0 if gm.double_redi_diagonal else 1.0)
    if gm.slope_scheme == "centered" and gm.surface_complement:
        along += redi
    return harmonic + max(skew) + along, biharmonic


def refuse_polar_filter(config, what: str) -> None:
    """For diagnostics that evaluate the explicit operators on their own."""
    if config.polar_filter.use_polar_filter:
        raise NotImplementedError(
            f"{what} does not know the implicit zonal mixing of the narrow polar rows and would "
            "report explicit mixing there; run it without use_polar_filter.")


def may_be_narrow(grid, xp=np):
    """Rows whose zonal mixing number is more than twice the meridional one: poleward of 45
    degrees for square cells.  In the others the meridional mixing, which stays explicit,
    sets the step.  Known from the grid alone."""
    return 2.0 * (xp.asarray(grid.cos_lat) * grid.dlon) ** 2 < grid.dlat ** 2


def _narrow(grid, dt, bounds, xp):
    """(rows that mix implicitly, dx^2 of every row); ``xp`` is numpy or jax.numpy."""
    dx2 = (xp.asarray(grid.cos_lat) * grid.radius * grid.dlon) ** 2
    number = (bounds[0] + 4.0 * bounds[1] / dx2) * dt / dx2
    return (number > _EXPLICIT_LIMIT) & may_be_narrow(grid, xp), dx2


def narrow_rows(config, grid, dt: float) -> np.ndarray:
    """The rows at step ``dt``, for a plain number ``dt``; prints them once."""
    bounds = largest_diffusivities(config)
    rows, _ = _narrow(grid, float(dt), bounds, np)
    lat = np.rad2deg(np.asarray(grid.lat, np.float64))
    _print_once(
        f"[polar] zonal tracer mixing implicit in {int(rows.sum())} of {rows.size} rows, "
        f"latitudes {lat[rows].round(2).tolist()} (diffusivity at most {bounds[0]:g} m2/s, "
        f"{bounds[1]:g} m4/s; step {float(dt):g} s)")
    return rows


@lru_cache(maxsize=None)
def _print_once(text: str) -> None:
    print(text, flush=True)


def explicit_row_weight(config, grid, dt) -> jax.Array | None:
    """1 for the rows that mix explicitly, 0 for the narrow ones, shape (n_lat,);
    ``None`` without the polar filter.

    A step makes this choice once and hands it to the explicit operators and to the
    implicit solve, so a row has one of them and never both or none.
    """
    if not config.polar_filter.use_polar_filter:
        return None
    rows, _ = _narrow(grid, dt, largest_diffusivities(config), jnp)
    return jnp.where(rows, 0.0, 1.0)


def implicit_row_number(config, grid, dt) -> jax.Array:
    """``nu dt / dx^2`` of the implicit solve for every row."""
    dx2 = (jnp.asarray(grid.cos_lat) * grid.radius * grid.dlon) ** 2
    nu = config.K_h + 4.0 * config.K_bih / dx2
    gm = config.gm_redi
    if gm is not None:
        nu = nu + gm.kappa_Redi
    return nu * dt / dx2
