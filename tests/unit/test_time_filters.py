"""Shared leapfrog time filters (legoesm.timestepping.time_filters).

1. Each filter reproduces, BITWISE, the expression its consumers used before
   consolidation (literal pre-PR formulas written out here).
2. The three forms are genuinely different (no accidental merge) and the plain
   form equals RAW at alpha = 1, gamma doubled.
3. Consumers bind / call the shared symbols.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.timestepping import time_filters as tf

_needs_x64 = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 case needs JAX_ENABLE_X64=1")


def _bitwise_equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.array_equal(a.view(np.uint8), b.view(np.uint8)))


def _levels(dtype, seed=0, n=64):
    r = np.random.default_rng(seed)
    return tuple(jnp.asarray(r.standard_normal(n), dtype) for _ in range(3))


@pytest.mark.parametrize("dtype", [jnp.float32, pytest.param(jnp.float64, marks=_needs_x64)])
@pytest.mark.parametrize("jit", [False, True])
def test_bitwise_vs_legacy_expressions(dtype, jit):
    xm, xn, xp = _levels(dtype)
    g, a, rob, wil = 0.06, 0.53, 0.05, 0.53

    def legacy_raw(xm, xn, xp):            # semi_implicit.robert_asselin_filter
        d = (g / 2.0) * (xm - 2.0 * xn + xp)
        return xn + a * d, xp - (1.0 - a) * d

    def legacy_speedy(fm, fn, fp):         # speedy_pe.speedy_raw_filter
        fn_f = fn + wil * rob * (fm - 2.0 * fn + fp)
        return fn_f, fp - (1.0 - wil) * rob * (fn_f - 2.0 * fn + fp)

    def legacy_nemo(before, now, after):   # ocean _asselin / ztc_f
        return now + g * (before - 2.0 * now + after)

    cases = [
        (lambda *x: tf.robert_asselin_filter(*x, g, a), legacy_raw),
        (lambda *x: tf.raw_filter_sequential(*x, rob, wil), legacy_speedy),
        (lambda *x: tf.asselin_filter(*x, g), legacy_nemo),
    ]
    for new, old in cases:
        if jit:
            new, old = jax.jit(new), jax.jit(old)
        got, want = new(xm, xn, xp), old(xm, xn, xp)
        got, want = (got, want) if isinstance(got, tuple) else ((got,), (want,))
        assert len(got) == len(want)
        for x, y in zip(got, want):
            assert _bitwise_equal(x, y)


@_needs_x64
def test_forms_differ_and_plain_is_raw_alpha_one():
    xm, xn, xp = _levels(jnp.float64, seed=3)
    sim_n, sim_p = tf.robert_asselin_filter(xm, xn, xp, 0.1, 0.53)
    seq_n, seq_p = tf.raw_filter_sequential(xm, xn, xp, 0.05, 0.53)
    # same level-n update (gamma/2 == rob), different n+1 update
    np.testing.assert_allclose(seq_n, sim_n, rtol=1e-15)
    assert float(jnp.max(jnp.abs(seq_p - sim_p))) > 1e-4
    raw1_n, raw1_p = tf.robert_asselin_filter(xm, xn, xp, 0.2, alpha=1.0)
    assert _bitwise_equal(tf.asselin_filter(xm, xn, xp, 0.1), raw1_n)
    assert _bitwise_equal(raw1_p, xp)


def test_pytree_structure_preserved():
    xm, xn, xp = _levels(jnp.float32)
    tree = lambda x: {"a": x, "b": (x, 2.0 * x)}
    n, p = tf.raw_filter_sequential(tree(xm), tree(xn), tree(xp), 0.05, 0.53)
    assert jax.tree.structure(n) == jax.tree.structure(tree(xn))
    assert jax.tree.structure(p) == jax.tree.structure(tree(xp))
    tup_n, _ = tf.raw_filter_sequential((xm,), (xn,), (xp,), 0.05, 0.53)
    assert isinstance(tup_n, tuple) and _bitwise_equal(tup_n[0], n["a"])


def test_consumers_bind_the_shared_symbols():
    import inspect
    from legoesm.atmosphere.dynamics.gcm import spectral_pe, speedy_pe
    from legoesm.ocean.dynamics import ocean_model_latlon_cgrid as om
    assert spectral_pe.robert_asselin_filter is tf.robert_asselin_filter
    assert speedy_pe.raw_filter_sequential is tf.raw_filter_sequential
    assert om.asselin_filter is tf.asselin_filter
    src = inspect.getsource(om)
    assert src.count("asselin_filter(") == 3
    assert "gamma * (before - 2.0 * now + after)" not in src
    assert "ztc_n + gamma * (ztc_b - 2.0 * ztc_n + ztc_a)" not in src


def test_no_importer_of_the_removed_names():
    """semi_implicit.robert_asselin_filter and speedy_pe.speedy_raw_filter
    were moved here without aliases: no module may still reference them."""
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[2]
    # word match on the SPEEDY name; for the RA name, any `from ...semi_implicit
    # import (...)` block (multiline parens included) or attribute access
    stale = re.compile(r"\bspeedy_raw_filter\b"
                       r"|semi_implicit\s+import\s*\(?[^)]*?\brobert_asselin_filter\b"
                       r"|semi_implicit\.robert_asselin_filter", re.S)
    hits = [str(p.relative_to(root)) for d in ("packages", "src", "scripts", "tests")
            for p in (root / d).rglob("*.py")
            if p.name != "test_time_filters.py" and stale.search(p.read_text(errors="ignore"))]
    assert hits == []
