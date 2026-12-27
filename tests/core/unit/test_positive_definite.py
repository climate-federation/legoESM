"""Shared positive-definite flux limiter (ICON vflx_limiter_pd semantics)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.core import positive_definite as pd

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="fp64 conservation test (JAX_ENABLE_X64=1)")


def _column(seed, nC=64, nlev=20, scale=3.0):
    rng = np.random.default_rng(seed)
    m = rng.uniform(0.1, 2.0, (nC, nlev))
    q = rng.uniform(0.0, 1.0, (nC, nlev)) * (rng.random((nC, nlev)) > 0.3)
    F = rng.normal(0.0, scale, (nC, nlev + 1))
    F[:, 0] = F[:, -1] = 0.0                       # no-flux top / bottom
    return jnp.asarray(q * m), jnp.asarray(F), jnp.asarray(m)


def _update(qm, F, dt):
    return qm + dt * (F[..., 1:] - F[..., :-1])


def test_column_limiter_is_positive_and_conservative():
    qm, F, _ = _column(0)
    dt = 0.7
    assert float(_update(qm, F, dt).min()) < -1.0               # unlimited overdraws
    Fl = pd.limit_column_fluxes(qm, F, dt)
    new = _update(qm, Fl, dt)
    assert float(new.min()) >= -1e-15 * float(qm.max())
    np.testing.assert_allclose(np.asarray(new.sum(1)), np.asarray(qm.sum(1)), rtol=1e-14)
    # only outgoing fluxes shrink: |F_l| <= |F| with the same sign
    assert bool(jnp.all(jnp.abs(Fl) <= jnp.abs(F))) and bool(jnp.all(Fl * F >= 0.0))


def test_column_limiter_is_bitwise_identity_without_overdraw():
    qm, F, _ = _column(1, scale=0.01)
    dt = 0.5
    qm = qm + 1.0                                  # every layer holds plenty
    Fl = pd.limit_column_fluxes(qm, F, dt)
    np.testing.assert_array_equal(np.asarray(Fl), np.asarray(F))


def test_column_limiter_matches_icon_vflx_limiter_pd_loop():
    """Line-by-line transcription of mo_advection_vlimit.f90 vflx_limiter_pd
    (interior half levels; zero boundary fluxes), width 0."""
    qm, F, _ = _column(2)
    dt = 0.9
    qm_, F_ = np.asarray(qm), np.asarray(F).copy()
    nC, nlev = qm_.shape
    r_m = np.minimum(1.0, qm_ / (dt * (np.maximum(0.0, F_[:, :-1])
                                       - np.minimum(0.0, F_[:, 1:])) + pd.DBL_EPS))
    for jk in range(1, nlev):
        s = np.where(F_[:, jk] >= 0.0, 1.0, -1.0)       # Fortran SIGN(1, 0) = +1
        F_[:, jk] = F_[:, jk] * 0.5 * ((1 + s) * r_m[:, jk] + (1 - s) * r_m[:, jk - 1])
    np.testing.assert_array_equal(np.asarray(pd.limit_column_fluxes(qm, F, dt)), F_)


def test_face_form_equals_column_form_on_a_column():
    qm, F, _ = _column(3, nC=1, nlev=12)
    dt = 0.8
    nlev = qm.shape[1]
    # face k between layer k-1 (above) and k (below); upward-positive flux goes
    # from layer k (donor_pos) to layer k-1 (donor_neg); ghosts at index nlev
    k = np.arange(nlev + 1)
    donor_pos = jnp.asarray(np.where(k < nlev, k, nlev))
    donor_neg = jnp.asarray(np.where(k > 0, k - 1, nlev))
    Ff = pd.limit_face_fluxes(qm[0], F[0], donor_pos, donor_neg, dt)
    np.testing.assert_allclose(np.asarray(Ff), np.asarray(pd.limit_column_fluxes(qm, F, dt)[0]),
                               rtol=1e-15, atol=0)


def test_face_form_on_an_unstructured_ring_is_positive_and_conservative():
    rng = np.random.default_rng(4)
    n = 50
    qm = jnp.asarray(rng.uniform(0, 1, n) * (rng.random(n) > 0.4))
    F = jnp.asarray(rng.normal(0, 2.0, n))         # face i: cell i -> cell i+1
    a, b = jnp.arange(n), (jnp.arange(n) + 1) % n
    w = jnp.asarray(rng.uniform(0.5, 1.5, n))     # flux -> donor mass units
    dt = 0.6
    Fl = pd.limit_face_fluxes(qm, F, a, b, dt, weight_pos=w, weight_neg=w)
    div = lambda f: (jax.ops.segment_sum(f * w, b, n) - jax.ops.segment_sum(f * w, a, n))  # noqa: E731
    assert float((qm + dt * div(F)).min()) < 0.0
    new = qm + dt * div(Fl)
    assert float(new.min()) >= -1e-15
    np.testing.assert_allclose(float(new.sum()), float(qm.sum()), rtol=1e-14)


def test_working_dtype_result_and_float32_storage_donor_budget():
    """Codex r13: float32 storage masses [0.4453125, 0], downward flux 1 at the
    interior face, dt = 7.  The limited flux comes back in the float64 working
    dtype; with the update done there and q cast to float32 once, the donor
    neither goes negative nor exports more than it held (casting the FLUX back
    to float32 left a -2.24e-8 residual)."""
    qm = jnp.asarray([[0.4453125, 0.0]], jnp.float32)
    F = jnp.asarray([[0.0, -1.0, 0.0]], jnp.float32)
    Fl = pd.limit_column_fluxes(qm, F, 7.0, dtype=jnp.float64)
    assert Fl.dtype == jnp.float64
    new = qm.astype(jnp.float64) + 7.0 * (Fl[:, 1:] - Fl[:, :-1])
    assert float(new[0, 0]) >= 0.0 and float(new.astype(jnp.float32)[0, 0]) >= 0.0
    np.testing.assert_allclose(float(new.sum()), float(qm.sum()), rtol=1e-15)
    assert pd.limit_column_fluxes(qm, F, 7.0).dtype == jnp.float32     # no dtype: inputs'


def test_float16_working_dtype_is_refused():
    qm = jnp.ones((1, 2), jnp.float16)
    F = jnp.zeros((1, 3), jnp.float16)
    with pytest.raises(ValueError, match="dbl_eps"):
        pd.limit_column_fluxes(qm, F, 1.0)
    with pytest.raises(ValueError, match="dbl_eps"):
        pd.limit_column_fluxes(qm.astype(jnp.float32), F.astype(jnp.float32), 1.0,
                               dtype=jnp.float16)


def test_no_smoothing_width_in_the_api():
    """ICON's exact min (user decision after codex r13): no width parameter."""
    qm, F, _ = _column(7)
    for fn, args in ((pd.limit_column_fluxes, (qm, F, 0.5)),
                     (pd.limit_face_fluxes, (qm[0], F[0, :-1], jnp.arange(20),
                                             jnp.arange(20), 0.5))):
        with pytest.raises(TypeError):
            fn(*args, width=1e-3)
    with pytest.raises(TypeError):
        pd.flux_factor(qm, qm, 1e-3)


def test_column_limiter_gradient_away_from_the_kink():
    qm, F, _ = _column(6, nC=2, nlev=6, scale=0.5)
    F = F.at[:, 0].set(0.3).at[:, -1].set(-0.2)    # away from the F = 0 kink
    qm = qm + 0.05
    out = 0.7 * (jnp.maximum(0.0, F[:, :-1]) - jnp.minimum(0.0, F[:, 1:]))
    ratio = np.asarray(qm / (out + pd.DBL_EPS))
    assert np.all(np.abs(ratio - 1.0) > 1e-3) and np.any(ratio < 1.0)   # active and inactive
    check_grads(lambda a, f: pd.limit_column_fluxes(a, f, 0.7), (qm, F),
                order=1, modes=("fwd", "rev"), atol=1e-6, rtol=1e-5, eps=1e-6)


def test_column_limiter_gradient_kink_where_r_reaches_one():
    """RULE 5 KNOWN DIFFERENCE (recorded): exact min(1, .) -- at q m = dt *
    outflow the derivative of the limited flux w.r.t. the tracer mass jumps
    from F / (outflow + eps) (r < 1 side) to 0 (r = 1 side)."""
    F = jnp.asarray([[0.0, 0.8, 0.0]])            # layer 1 exports 0.8 * dt up
    dt = 1.0
    f = lambda a: pd.limit_column_fluxes(jnp.asarray([[1.0, a]]), F, dt)[0, 1]  # noqa: E731
    h = 1e-7
    lo = (f(0.8 - h) - f(0.8 - 2 * h)) / h
    hi = (f(0.8 + 2 * h) - f(0.8 + h)) / h
    np.testing.assert_allclose(float(lo), 0.8 / (0.8 + pd.DBL_EPS), rtol=1e-6)
    assert abs(float(hi)) < 1e-12


def test_face_form_ghost_fluxes_unequal_weights_repeated_donors():
    """Codex r13 LOW: random graph with boundary faces in both directions
    (ghost index n), unequal side weights, several same-sign exports per
    donor: interior tracer mass changes exactly by the net ghost flux, no
    cell goes negative, ghost inflow is not limited."""
    rng = np.random.default_rng(8)
    n, nf = 30, 120
    qm = jnp.asarray(rng.uniform(0, 1, n) * (rng.random(n) > 0.3))
    a = rng.integers(0, n, nf)
    b = rng.integers(0, n, nf)
    b = np.where(b == a, (b + 1) % n, b)
    a[:10] = n                                   # ghost donors (inflow or outflow)
    b[10:20] = n                                 # ghost receivers
    F = jnp.asarray(rng.normal(0, 1.5, nf))
    area = np.append(rng.uniform(0.5, 2.0, n), 1.0)          # ghost area unused
    length = rng.uniform(0.3, 1.5, nf)
    wa, wb = jnp.asarray(length / area[a]), jnp.asarray(length / area[b])  # unequal sides
    area, length = jnp.asarray(area[:n]), jnp.asarray(length)
    a, b = jnp.asarray(a), jnp.asarray(b)
    dt = 0.8
    assert np.bincount(np.asarray(a)[np.asarray(F) > 0], minlength=n + 1)[:n].max() >= 3

    def div(f):        # change of each cell's tracer mass per unit time
        return (jax.ops.segment_sum(f * wb, b, n) - jax.ops.segment_sum(f * wa, a, n))
    assert float((qm + dt * div(F)).min()) < 0.0
    Fl = pd.limit_face_fluxes(qm, F, a, b, dt, weight_pos=wa, weight_neg=wb)
    new = qm + dt * div(Fl)
    assert float(new.min()) >= -1e-15
    # ghost-donated fluxes (positive at ghost-donor faces, negative at
    # ghost-receiver faces) are untouched
    ghost_in = (np.asarray(a) == n) & (np.asarray(F) > 0) | (np.asarray(b) == n) & (np.asarray(F) < 0)
    np.testing.assert_array_equal(np.asarray(Fl)[ghost_in], np.asarray(F)[ghost_in])
    # conservation of the area-weighted total: interior change = net flux
    # through the ghost faces
    gin = jnp.sum(jnp.where(a == n, Fl * length, 0.0)) - jnp.sum(jnp.where(b == n, Fl * length,
                                                                            0.0))
    np.testing.assert_allclose(float(jnp.sum(area * (new - qm))), float(dt * gin),
                               rtol=1e-12, atol=1e-13)


def test_public_flux_factor_refuses_float16():
    """flux_factor is public: it must apply the same float16 guard as the
    limiters (dbl_eps underflows -> 0/0 = NaN in a drained cell)."""
    from legoesm.core.positive_definite import flux_factor
    z = jnp.zeros(3, jnp.float16)
    with pytest.raises(ValueError, match="dbl_eps"):
        flux_factor(z, z)
    np.testing.assert_array_equal(flux_factor(jnp.zeros(3, jnp.float32), jnp.zeros(3, jnp.float32)),
                                  np.zeros(3, np.float32))


def test_explicit_float64_without_x64_raises():
    """dtype=float64 with x64 off must raise, not silently run float32."""
    import subprocess
    import sys
    code = ("import jax; jax.config.update('jax_enable_x64', False)\n"
            "import jax.numpy as jnp\n"
            "from legoesm.core.positive_definite import limit_column_fluxes\n"
            "try:\n"
            "    limit_column_fluxes(jnp.ones(2), jnp.zeros(3), 1.0, dtype=jnp.float64)\n"
            "except ValueError as e:\n"
            "    assert 'silently run in float32' in str(e); print('RAISED')\n"
            "out = limit_column_fluxes(jnp.ones(2), jnp.zeros(3), 1.0, dtype=jnp.float32)\n"
            "assert out.dtype == jnp.float32; print('F32OK')\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**__import__("os").environ, "JAX_ENABLE_X64": "0",
                            "JAX_PLATFORMS": "cpu"})
    assert r.returncode == 0 and "RAISED" in r.stdout and "F32OK" in r.stdout, \
        r.stdout + r.stderr


def test_flux_factor_guards_the_arithmetic_dtype():
    """Mixed float32 mass / float16 outflow runs the denominator in float16
    (dbl_eps -> 0): refused.  Integer inputs promote to floating: accepted."""
    from legoesm.core.positive_definite import flux_factor
    with pytest.raises(ValueError, match="dbl_eps"):
        flux_factor(jnp.zeros(3, jnp.float32), jnp.zeros(3, jnp.float16))
    r = flux_factor(jnp.zeros(3, jnp.int32), jnp.zeros(3, jnp.int32))
    assert jnp.issubdtype(r.dtype, jnp.floating) and bool(jnp.all(jnp.isfinite(r)))
    assert float(flux_factor(0, 0)) == 0.0
    with pytest.raises(ValueError, match="dbl_eps"):       # weak Python outflow
        flux_factor(jnp.zeros(1, jnp.float16), 0)
    r = flux_factor(np.zeros(1, np.float32), np.zeros(1, np.int32))   # NumPy inputs
    assert bool(jnp.all(jnp.isfinite(r))) and float(r[0]) == 0.0
    big = flux_factor(np.array([1e40]), np.array([2e40]))   # host float64 kept
    assert float(big[0]) == 0.5
