"""Shared pytree arithmetic utilities for time integrators."""

from __future__ import annotations

import jax


def pytree_axpy(x, y, alpha):
    """Compute x + alpha * y for two pytrees with the same structure."""
    return jax.tree.map(lambda xi, yi: xi + alpha * yi, x, y)


def pytree_linear_combination(x, y, a, b):
    """Compute a * x + b * y for two pytrees with the same structure."""
    return jax.tree.map(lambda xi, yi: a * xi + b * yi, x, y)


def pytree_increment(x, y, b):
    """Compute x + b * (y - x) for two pytrees with the same structure.

    Algebraically equal to ``pytree_linear_combination(x, y, 1 - b, b)`` but
    the implied weights sum to one EXACTLY: a convex stage blend written as
    ``a*x + b*y`` with stored ``a + b != 1`` in floating point (e.g. 1/3 + 2/3
    = 1 - 2**-54 in float64) rescales every conserved integral by ``a + b``
    each step, a systematic O(eps)/step mass drift.  In increment form the
    rounding only touches the (small) increment ``y - x``.
    """
    return jax.tree.map(lambda xi, yi: xi + b * (yi - xi), x, y)
