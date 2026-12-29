"""Optimizer steps of the column network in units of its inputs' and outputs' size.

One unit of the network's last layer is 864 K/day of temperature and 86 g/kg per
day of humidity, where a few K and g/kg per day are missing, and its temperature
input is T/300, where 10 K are 0.03.  An optimizer that moves every weight by
about the learning rate then throws the tendencies far beyond what they should be.

``natural_units`` lets the optimizer work on the equivalent network whose inputs
have mean 0 and spread 1 and whose outputs are in units of the stated size, and
translates its steps back.  The network itself, its forecasts and its checkpoints
do not know about it, so a checkpoint can be read with any deck.
"""
from __future__ import annotations

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax


class ColumnUnits(NamedTuple):
    """In the network's own units: ``mean`` and ``std`` of every input of the
    first layer (0 and 1 for the learned embedding), ``out`` = size of every output."""

    mean: np.ndarray
    std: np.ndarray
    out: np.ndarray


def _core(tree):
    return getattr(tree, "core", tree)


def column_units(yml: dict, params) -> ColumnUnits | None:
    """The deck's ``neural_gcm.scales`` for this network, or None without it."""
    from legoesm.atmosphere.physics.neural_physics import column_scales

    scales = (yml.get("neural_gcm") or {}).get("scales")
    if scales is None:
        return None
    net = _core(params)
    mean, std, out = column_scales(scales, net)
    return ColumnUnits(np.r_[mean, np.zeros(net.n_embed)],
                       np.r_[std, np.ones(net.n_embed)], out)


def _change(tree, fn):
    """``tree`` with ``fn(W, b, V, c)`` in the place of the weight and bias of the
    column network's first (W, b) and last (V, c) layer."""
    def where(t):
        first, last = _core(t).layers[0], _core(t).layers[-1]
        return first.weight, first.bias, last.weight, last.bias
    old = where(tree)
    return eqx.tree_at(where, tree, tuple(
        a.astype(b.dtype) for a, b in zip(fn(*old), old)))


def to_model(tree, units: ColumnUnits):
    """Weights (or a step) in natural units -> the network's own."""
    m, s, o = units
    return _change(tree, lambda W, b, V, c: (
        W / s, b - W @ jnp.asarray(m / s, W.dtype), V * o[:, None], c * o))


def to_natural(tree, units: ColumnUnits):
    """The inverse of :func:`to_model`."""
    m, s, o = units
    return _change(tree, lambda W, b, V, c: (
        W * s, b + W @ jnp.asarray(m, W.dtype), V / o[:, None], c / o))


def _gradient(tree, units: ColumnUnits):
    """Gradient for the network's own weights -> for the natural ones (the
    transpose of :func:`to_model`)."""
    m, s, o = units
    return _change(tree, lambda W, b, V, c: (
        (W - b[:, None] * jnp.asarray(m, W.dtype)) / s, b, V * o[:, None], c * o))


def natural_units(optimizer: optax.GradientTransformation,
                  units: ColumnUnits | None) -> optax.GradientTransformation:
    """``optimizer`` working on the weights in natural units (module docstring);
    ``units`` None = ``optimizer`` itself."""
    if units is None:
        return optimizer

    def init(params):
        return optimizer.init(to_natural(params, units))

    def update(grad, state, params=None):
        step, state = optimizer.update(
            _gradient(grad, units), state,
            None if params is None else to_natural(params, units))
        return to_model(step, units), state

    return optax.GradientTransformation(init, update)
