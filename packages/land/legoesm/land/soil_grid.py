"""Flexible vertical soil grid (Task 8A).

Provides configurable soil layer spacing with geometric (power-of-2)
default and custom override. All operations are JAX-compatible.

References
----------
- CLM5 Technical Note, Section 2.2: Soil Layer Structure
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

# What a positive ``total_depth`` is filled by: "dz_top" = solve the top-layer
# thickness at the given growth factor; "growth_factor" = keep ``dz_top`` and
# solve the growth factor (e.g. a CLM5 2 cm top layer at a site's depth).
VALID_FILL_DEPTH_BY = ("dz_top", "growth_factor")
_GROWTH_FACTOR_MAX = 10.0      # upper end of the growth-factor bracket [-]


__param_spec__ = {
    "SoilGridConfig": {
        "scheme_key": "land.soil_grid",
        "excluded": {
            "dz_top": "grid: top-layer thickness [m]",
            "growth_factor": "grid: layer growth factor",
            "total_depth": "grid: total soil depth [m] (0 = auto)",
        },
        "params": {
        },
    },
}


class SoilGridConfig(NamedTuple):
    """Configuration for the vertical soil grid.

    Default: 8 layers with geometric (power-of-2) spacing, ~6.4 m total.
    """
    n_layers: int = 8
    dz_top: float = 0.025          # thickness of first layer [m]
    growth_factor: float = 2.0     # each layer is growth_factor x previous
    total_depth: float = 0.0       # if >0, fill this depth (see fill_depth_by)
    fill_depth_by: str = "dz_top"  # VALID_FILL_DEPTH_BY: what total_depth solves


class SoilGrid(NamedTuple):
    """Vertical soil grid arrays."""
    dz: jnp.ndarray            # (n_layers,) layer thicknesses [m]
    z_node: jnp.ndarray        # (n_layers,) depth of layer midpoints [m]
    z_interface: jnp.ndarray   # (n_layers+1,) depth of layer interfaces [m]
    dz_interface: jnp.ndarray  # (n_layers-1,) distance between adjacent midpoints [m]
    n_layers: int


def make_soil_grid(config: SoilGridConfig = SoilGridConfig()) -> SoilGrid:
    """Build a SoilGrid from configuration.

    Parameters
    ----------
    config : SoilGridConfig

    Returns
    -------
    SoilGrid
    """
    n = config.n_layers
    if config.fill_depth_by not in VALID_FILL_DEPTH_BY:
        raise ValueError(f"unknown soil-grid fill method SoilGridConfig.fill_depth_by "
                         f"{config.fill_depth_by!r}; one of {VALID_FILL_DEPTH_BY}")
    r = config.growth_factor

    if config.total_depth > 0 and config.fill_depth_by == "growth_factor":
        r = _solve_growth_factor(config.dz_top, n, config.total_depth)
        dz_top = config.dz_top
    elif config.total_depth > 0:
        # Auto-compute dz_top so layers fill the target depth
        # Sum of geometric series: S = dz_top * (r^n - 1) / (r - 1) for r != 1
        r = config.growth_factor
        if abs(r - 1.0) < 1e-10:
            dz_top = config.total_depth / n
        else:
            dz_top = config.total_depth * (r - 1.0) / (r ** n - 1.0)
    else:
        dz_top = config.dz_top

    # Layer thicknesses: dz_top * r^k for k = 0, ..., n-1
    dz = dz_top * r ** jnp.arange(n, dtype=float)

    # Interface depths (cumulative sum with 0 at top)
    z_interface = jnp.concatenate([jnp.zeros(1), jnp.cumsum(dz)])

    # Node depths (midpoints)
    z_node = 0.5 * (z_interface[:-1] + z_interface[1:])

    # Distance between adjacent midpoints
    dz_interface = z_node[1:] - z_node[:-1]

    return SoilGrid(
        dz=dz,
        z_node=z_node,
        z_interface=z_interface,
        dz_interface=dz_interface,
        n_layers=n,
    )


def exponential_root_fraction(z_interface, root_depth):
    """Layer root fractions of the density ``exp(-z / root_depth)``, integrated
    over each layer ``[z_k, z_{k+1}]`` and normalised over the column (#2808).

        w_k = exp(-z_k/r) * (1 - exp(-dz_k/r)) / sum_j(...)

    Exact cell integral, so the weights are invariant under vertical grid
    refinement (sampling the density at layer midpoints without ``dz``
    overweighted the thin top layers ~40x on the stretched 10-layer grid).
    ``z_interface`` is ``(n_layers+1,)``; ``root_depth`` is a scalar or
    ``(ncol,)``; returns ``(n_layers,)`` or ``(ncol, n_layers)``, summing to 1.
    """
    z_interface = jnp.asarray(z_interface)
    rd = jnp.asarray(root_depth)[..., None]
    raw = -jnp.expm1(-jnp.diff(z_interface) / rd) * jnp.exp(-z_interface[..., :-1] / rd)
    return raw / jnp.sum(raw, axis=-1, keepdims=True)


def _solve_growth_factor(dz_top: float, n: int, total_depth: float) -> float:
    """Growth factor r in (1, _GROWTH_FACTOR_MAX] with
    ``dz_top * (r**n - 1) / (r - 1) == total_depth``, by bisection (static
    config, never traced); the sum rises strictly with r."""
    def depth(r):
        return dz_top * sum(r ** k for k in range(n))
    lo, hi = 1.0, _GROWTH_FACTOR_MAX
    if not (dz_top > 0 and n >= 2 and dz_top * n < total_depth <= depth(hi)):
        raise ValueError(
            f"no growth factor in (1, {_GROWTH_FACTOR_MAX:g}] makes {n} layers from "
            f"dz_top={dz_top} m fill total_depth={total_depth} m")
    while hi - lo > 1e-12 * hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if depth(mid) < total_depth else (lo, mid)
    return 0.5 * (lo + hi)


def make_soil_grid_custom(dz_array: tuple | list) -> SoilGrid:
    """Build a SoilGrid from explicit layer thicknesses.

    Parameters
    ----------
    dz_array : sequence of float
        Layer thicknesses from top to bottom [m].

    Returns
    -------
    SoilGrid
    """
    dz = jnp.array(dz_array, dtype=float)
    n = len(dz_array)
    z_interface = jnp.concatenate([jnp.zeros(1), jnp.cumsum(dz)])
    z_node = 0.5 * (z_interface[:-1] + z_interface[1:])
    dz_interface = z_node[1:] - z_node[:-1]
    return SoilGrid(dz=dz, z_node=z_node, z_interface=z_interface,
                    dz_interface=dz_interface, n_layers=n)
