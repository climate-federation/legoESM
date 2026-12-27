"""Smooth humidity clip of the sfno_full emulators (repo RULE 5, three tests).

``clip_humidity(q, width_kg_kg=w)``: ``w = 0`` is the hard ``max(q, 0)``; the
default ``w = 1e-7 kg/kg`` (user 2026-11-09) is a C1 ramp whose shortfall
below ``max(q, 0)`` inside ``0 < q < w`` is the recorded KNOWN DIFFERENCE.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import yaml
from pathlib import Path
from jax.test_util import check_grads

from legoesm.atmosphere.dynamics.neural.sfno_pe import (
    SFNOPrimitiveEquationConfig,
)
from legoesm.grids.neural_conservation import clip_humidity

# WB requires a deck width; the general wrapper keeps main's hard default.
_DECK = Path(__file__).resolve().parents[2] / "config/wb/campaign/spectral_t63_sfno_full.yaml"
W_DEFAULT = yaml.safe_load(_DECK.read_text())["sfno_full"]["clip_q_width_kg_kg"]

# (q [kg/kg], measured gap max(q, 0) - clip(q) at w = 1e-7), per fixture case:
# negative, zero, inside the band (incl. the worst case q = w/3, gap 4w/27)
# and above it.  Measured 2026-11-09 at w = 1e-7.
GAP_CASES = (
    (-1e-3, 0.0),
    (-1e-9, 0.0),
    (0.0, 0.0),
    (1e-9, 9.801000000000002e-10),
    (1e-8, 8.1e-09),
    (1e-7 / 3, 1.4814814814814816e-08),
    (5e-8, 1.25e-08),
    (9.9e-8, 9.899999999992697e-12),
    (1e-7, 0.0),
    (1.5e-7, 0.0),
    (1e-5, 0.0),
    (5e-3, 0.0),
)


def test_default_width_is_1e_minus_7():
    assert W_DEFAULT == 1.0e-7
    assert SFNOPrimitiveEquationConfig._field_defaults["clip_q_width_kg_kg"] == 0.0


def test_width_zero_is_the_hard_clip_bitwise():
    q = jnp.asarray(np.random.default_rng(0).normal(0.0, 3e-3, (7, 5, 4)))
    q = q.at[0, 0, :].set(jnp.asarray([0.0, -0.0, 1e-12, -1e-12]))
    np.testing.assert_array_equal(np.asarray(clip_humidity(q, width_kg_kg=0.0)),
                                  np.asarray(jnp.maximum(q, 0.0)))


def test_default_width_gap_per_case():
    q = jnp.asarray([c[0] for c in GAP_CASES])
    out = np.asarray(clip_humidity(q, width_kg_kg=W_DEFAULT))
    gap = np.maximum(np.asarray(q), 0.0) - out
    np.testing.assert_allclose(gap, [c[1] for c in GAP_CASES],
                               rtol=1e-6, atol=1e-12)
    # The invariant the smoothing keeps: never negative, never above max(q, 0).
    assert (out >= 0.0).all() and (gap >= 0.0).all()


def test_default_width_gradient_through_the_band():
    w = W_DEFAULT

    # Dimensionless form x = q / w, so the finite-difference step sits well
    # inside the band (the cubic is smooth there, so order 2 is valid).
    def f(x):
        return clip_humidity(x * w, width_kg_kg=w) / w

    x = jnp.asarray([0.2, 0.35, 0.5, 0.65, 0.8])
    check_grads(f, (x,), order=2, modes=("fwd", "rev"), eps=1e-4)
    g = jax.grad(lambda q: clip_humidity(q, width_kg_kg=w))(jnp.asarray(0.5 * w))
    assert np.isfinite(float(g)) and abs(float(g) - 1.25) < 1e-12
