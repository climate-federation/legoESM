"""Positivity stage, ``vapour_borrow="local"``: holes paid by nearby vapour.

The default (``"column"``) takes the vapour that refills a negative value as
one fraction of every level of the column, so a hole in the troposphere is
partly paid by stratospheric vapour.  ``"local"`` fills vapour holes from the
adjacent levels first (FV3 ``fillz``) and pays condensate holes from the
vapour of the hole's own level first; the column-wide form only takes the
remainder.  float64 throughout.
"""
from __future__ import annotations

import subprocess
import types
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
import legoesm.core.conservation as C  # noqa: E402

WATER = ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g")
FROZEN = ("q_i", "q_s", "q_g")
NLEV = 32
STRAT = slice(0, 10)          # pure-pressure stratospheric levels of the L32 AMIP grid
#: commit the option was branched from (the unchanged code)
BASE_COMMIT = "e6148a3fa4"


def _column(ncol=1):
    """Stratosphere 4 ppmv-like q_v, moist troposphere; a vapour hole at level
    25 and a net-negative cloud-water hole at level 20 (both tropospheric)."""
    k = np.arange(NLEV)
    dp = np.where(k < 13, 300.0 + 150.0 * k, 2500.0 + 100.0 * (k - 13))
    qv = np.where(k < 10, 4.0e-6, 4.0e-6 + 1.5e-2 * ((k - 9) / (NLEV - 10)) ** 2)
    qv[25] = -1.0e-5
    qc = np.full(NLEV, 1.0e-9)
    qc[20] = -1.0e-6
    T = 210.0 + 90.0 * k / (NLEV - 1)
    tr = {"q_v": qv, "q_c": qc, **{n: np.zeros(NLEV) for n in WATER[2:]}}
    tile = lambda a: jnp.asarray(np.tile(a, (ncol, 1)))  # noqa: E731
    return {n: tile(v) for n, v in tr.items()}, tile(T), tile(dp), jnp.ones(ncol)


def _random(seed=0, ncol=12, nlev=16):
    rng = np.random.default_rng(seed)
    dp = jnp.asarray(rng.uniform(1.0e3, 4.0e3, (ncol, nlev)))
    T = jnp.asarray(rng.uniform(220.0, 300.0, (ncol, nlev)))
    qv = rng.uniform(1e-5, 2e-2, (ncol, nlev))
    qv = np.where(rng.uniform(size=qv.shape) < 0.15, -rng.uniform(0, 5e-5, qv.shape), qv)
    tr = {"q_v": jnp.asarray(qv)}
    for n in WATER[1:]:
        x = rng.uniform(0.0, 1e-5, (ncol, nlev)) * (rng.uniform(size=(ncol, nlev)) < 0.3)
        x = x - rng.uniform(0.0, 2e-6, (ncol, nlev)) * (rng.uniform(size=(ncol, nlev)) < 0.4)
        tr[n] = jnp.asarray(x)
    tr["q_c"] = -jnp.abs(tr["q_c"])          # net-negative condensate columns
    return tr, T, dp, jnp.asarray(rng.uniform(0.5, 1.5, ncol))


def _run(mod, tr, T, dp, area, **kw):
    return mod.apply_water_positivity(tr, T, dp, conservative=True,
                                      energy_consistent=False, area=area, **kw)


def _base_module():
    root = Path(C.__file__).resolve().parents[4]
    try:
        src = subprocess.run(
            ["git", "-C", str(root), "show",
             f"{BASE_COMMIT}:packages/core/legoesm/core/conservation.py"],
            check=True, capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip(f"base commit {BASE_COMMIT} not reachable")
    mod = types.ModuleType("conservation_base")
    exec(compile(src, "conservation_base", "exec"), mod.__dict__)
    return mod


# (1) off = the unchanged code, bitwise -----------------------------------
@pytest.mark.parametrize("jit", [False, True])
@pytest.mark.parametrize("seed", [0, 1])
def test_column_default_is_bitwise_the_unchanged_code(jit, seed):
    base = _base_module()
    tr, T, dp, area = _random(seed)
    f_new = lambda *a: _run(C, *a)                               # noqa: E731
    f_col = lambda *a: _run(C, *a, vapour_borrow="column")       # noqa: E731
    f_old = lambda *a: _run(base, *a)                            # noqa: E731
    if jit:
        f_new, f_col, f_old = jax.jit(f_new), jax.jit(f_col), jax.jit(f_old)
    o_old, T_old = f_old(tr, T, dp, area)
    for o, Tn in (f_new(tr, T, dp, area), f_col(tr, T, dp, area)):
        for n in WATER:
            assert np.array_equal(np.asarray(o[n]), np.asarray(o_old[n])), n
        assert np.array_equal(np.asarray(Tn), np.asarray(T_old))


def test_unknown_value_raises():
    tr, T, dp, area = _random()
    with pytest.raises(ValueError, match="vapour_borrow"):
        _run(C, tr, T, dp, area, vapour_borrow="nearest")


# (2) conservation ----------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_local_conserves_column_water_and_frozen_mse(seed):
    tr, T, dp, area = _random(seed)
    out, T1 = _run(C, tr, T, dp, area, vapour_borrow="local")
    col_w = lambda t: np.asarray(sum(jnp.sum(dp * t[n], axis=-1) for n in WATER))  # noqa: E731

    def mse(t, TT):
        fr = sum(t[n] for n in FROZEN)
        return np.asarray(jnp.sum(dp * (constants.c_pd * TT + constants.L_v * t["q_v"]
                                        - constants.L_f * fr), axis=-1))
    w0, w1 = col_w(tr), col_w(out)
    assert np.all(w0 > 0)
    np.testing.assert_allclose(w1, w0, rtol=1e-13, atol=0)
    np.testing.assert_allclose(mse(out, T1), mse(tr, T), rtol=1e-13, atol=0)
    for n in WATER:
        assert float(jnp.min(out[n])) >= 0.0, n
    # condensate comes out as in the column form (only the vapour source moves)
    ref, _ = _run(C, tr, T, dp, area, vapour_borrow="column")
    for n in WATER[1:]:
        np.testing.assert_allclose(np.asarray(out[n]), np.asarray(ref[n]), rtol=0, atol=1e-18)


# (3) a tropospheric hole leaves stratospheric vapour untouched -------------
def test_tropospheric_holes_leave_stratosphere_untouched():
    tr, T, dp, area = _column()
    loc, T_loc = _run(C, tr, T, dp, area, vapour_borrow="local")
    col, T_col = _run(C, tr, T, dp, area, vapour_borrow="column")
    rel = lambda o: float(jnp.max(jnp.abs(o[:, STRAT] / tr["q_v"][:, STRAT] - 1.0)))  # noqa: E731
    # control: the column form DOES drain the stratosphere for these holes
    print("relative stratospheric q_v change: column", rel(col["q_v"]), "local", rel(loc["q_v"]))
    assert rel(col["q_v"]) > 1e-6
    # the local form leaves stratospheric vapour untouched to round-off
    # (fillz's no-op rescale q*dp/dp is the only operation there) and the
    # stratospheric temperature bit-identical
    assert rel(loc["q_v"]) < 1e-15
    assert np.array_equal(np.asarray(T_loc[:, STRAT]), np.asarray(T[:, STRAT]))
    # and the holes are filled
    assert float(jnp.min(loc["q_v"])) >= 0.0 and float(jnp.min(loc["q_c"])) >= 0.0


# (4) gradient through the new path ------------------------------------------
def test_gradient_through_local_path():
    tr, T, dp, area = _column()

    def f(qv):
        o, TT = _run(C, {**tr, "q_v": jnp.asarray(qv)}, T, dp, area, vapour_borrow="local")
        return jnp.concatenate([o["q_v"].ravel(), 1e-3 * TT.ravel()])

    qv = tr["q_v"]
    check_grads(f, (qv,), order=1, modes=("fwd", "rev"), eps=1e-9, atol=1e-6, rtol=1e-6)
    J = jax.jacrev(f)(qv)[:NLEV].reshape(NLEV, NLEV)
    assert bool(jnp.all(jnp.isfinite(J)))
    # level 24 pays the level-25 hole: q24_out = q24 + q25 * dp25 / dp24
    np.testing.assert_allclose(float(J[24, 25]), float(dp[0, 25] / dp[0, 24]), rtol=1e-12)
    # no stratospheric level responds to a tropospheric input (to round-off)
    assert float(jnp.max(jnp.abs(J[STRAT, 12:]))) < 1e-12


# (5) jit vs eager -----------------------------------------------------------
@pytest.mark.parametrize("make", [_column, _random])
def test_jit_matches_eager(make):
    tr, T, dp, area = make()
    f = partial(_run, C, vapour_borrow="local")
    e, Te = f(tr, T, dp, area)
    j, Tj = jax.jit(f)(tr, T, dp, area)
    for n in WATER:
        np.testing.assert_allclose(np.asarray(j[n]), np.asarray(e[n]), rtol=1e-14, atol=1e-20)
    np.testing.assert_allclose(np.asarray(Tj), np.asarray(Te), rtol=1e-14, atol=0)


def test_neighbour_borrow_zero_mass_layer_stays_finite():
    q = jnp.asarray([[1e-3, -2e-4, 5e-4, 0.0, 1e-3]])
    dp = jnp.asarray([[100.0, 0.0, 200.0, 300.0, 400.0]])
    out = C.neighbour_borrow(q, dp)
    assert bool(jnp.all(jnp.isfinite(out)))
    np.testing.assert_allclose(float(jnp.sum(out * dp)), float(jnp.sum(q * dp)), rtol=1e-15)


def test_every_lane_forwarding_the_payment_forwards_the_borrow():
    """Every positivity call site / config builder that forwards the
    condensate-payment switch also forwards the vapour-borrow choice, or that
    lane would silently ignore the flag."""
    root = Path(C.__file__).resolve().parents[4]
    hits = [p for d in ("packages", "scripts") for p in (root / d).rglob("*.py")
            if "condensate_from_vapour=" in p.read_text()
            and "conservation.py" not in p.name]
    assert len(hits) >= 5, hits
    miss = [str(p.relative_to(root)) for p in hits
            if p.read_text().count("condensate_from_vapour=")
            > p.read_text().count("vapour_borrow=")]
    assert not miss, miss


def test_column_default_traces_the_unchanged_program():
    """Stronger than equal outputs: the default traces to the same jaxpr as
    the unchanged code, so XLA compiles the same program inside the step."""
    base = _base_module()
    tr, T, dp, area = _random()
    jx = lambda mod: str(jax.make_jaxpr(lambda *a: _run(mod, *a))(tr, T, dp, area))  # noqa: E731
    assert jx(C) == jx(base)
