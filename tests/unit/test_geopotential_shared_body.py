"""Sigma and hybrid Simmons-Burridge geopotentials share ONE integration body
(``vertical._simmons_burridge_geopotential``); audit item 6."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.grids import vertical as vc


def test_both_coordinates_call_the_shared_body(monkeypatch):
    seen = []
    real = vc._simmons_burridge_geopotential
    monkeypatch.setattr(vc, "_simmons_burridge_geopotential",
                        lambda *a: seen.append(1) or real(*a))
    sc = vc.create_sigma_coordinate(10)
    T = jnp.full((3, 10), 260.0)
    ps = jnp.full((3,), 1.0e5)
    phis = jnp.zeros((3,))
    a = vc.compute_geopotential(T, ps, sc, phis)
    b = vc.compute_geopotential_hybrid(T, ps, vc.sigma_as_hybrid(sc), phis)
    assert seen == [1, 1]
    # isothermal column: Phi increases upward (level 0 = top), surface level > phis
    assert bool(jnp.all(jnp.diff(a) < 0)) and bool(jnp.all(jnp.diff(b) < 0))
    assert float(a[0, -1]) > 0.0


def test_shared_body_matches_closed_form():
    """Isothermal: Phi_{k+1/2} = R_d T ln(p_s/p_{k+1/2}) exactly."""
    nlev = 4
    ln_ratio = jnp.log(jnp.array([2.0, 1.5, 1.25, 1.1], jnp.float32))
    alpha = jnp.full((nlev,), 0.3, jnp.float32)
    T = jnp.full((nlev,), 250.0, jnp.float32)
    phi = vc._simmons_burridge_geopotential(T, jnp.asarray(5.0, jnp.float32), ln_ratio, alpha)
    RT = vc.constants.R_d * 250.0
    below = np.cumsum(np.asarray(RT * ln_ratio)[::-1])[::-1]
    below = np.concatenate([below[1:], [0.0]]) + 5.0
    np.testing.assert_allclose(phi, below + 0.3 * RT, rtol=1e-6)


def _legacy(T, phis, ln_ratio, alpha):
    """The former (identical) body of both public functions, verbatim."""
    R_d = vc.constants.R_d
    dPhi = R_d * T * ln_ratio
    dPhi_reversed = dPhi[..., ::-1]
    cumsum_reversed = jnp.cumsum(dPhi_reversed, axis=-1)
    cumsum = cumsum_reversed[..., ::-1]
    Phi_above = phis[..., None] + cumsum
    Phi_below = jnp.concatenate([Phi_above[..., 1:], phis[..., None]], axis=-1)
    return Phi_below + alpha * R_d * T


@pytest.mark.parametrize("dt", ["float32", "float64"])
@pytest.mark.parametrize("jit", [False, True])
def test_bitwise_equal_to_former_body(dt, jit):
    if dt == "float64" and not jax.config.read("jax_enable_x64"):
        pytest.skip("float64 needs x64")
    r = np.random.default_rng(0)
    sc = vc.create_sigma_coordinate(12, dtype=dt)
    T = jnp.asarray(220 + 80 * r.random((3, 4, 12)), dt)
    ps = jnp.asarray(9.5e4 + 1e4 * r.random((3, 4)), dt)
    phis = jnp.asarray(1e4 * r.random((3, 4)), dt)
    hc = vc.create_hybrid_coordinate(12, jnp.linspace(0, 0.08, 13).astype(dt),
                                     (jnp.linspace(0, 1, 13) ** 2).astype(dt), dtype=dt)
    assert float(jnp.max(hc.A_half)) > 0.0
    f_s = jax.jit(vc.compute_geopotential) if jit else vc.compute_geopotential
    f_h = jax.jit(vc.compute_geopotential_hybrid) if jit else vc.compute_geopotential_hybrid
    def leg_s(T, ps, c, phis):
        return _legacy(T, phis, c.ln_ratio, c.alpha)

    def leg_h(T, ps, c, phis):
        _, lr, al = vc.sb81_halflevel_construction(c, ps)
        return _legacy(T, phis, lr, al)
    if jit:                                   # same compilation mode on both sides
        leg_s, leg_h = jax.jit(leg_s), jax.jit(leg_h)
    for got, want in ((f_s(T, ps, sc, phis), leg_s(T, ps, sc, phis)),
                      (f_h(T, ps, hc, phis), leg_h(T, ps, hc, phis))):
        assert got.dtype == want.dtype
        assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))
