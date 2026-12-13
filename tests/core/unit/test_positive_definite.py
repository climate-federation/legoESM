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


@pytest.mark.parametrize("width", [0.0, 1e-3])
def test_column_limiter_is_positive_and_conservative(width):
    qm, F, _ = _column(0)
    dt = 0.7
    assert float(_update(qm, F, dt).min()) < -1.0               # unlimited overdraws
    Fl = pd.limit_column_fluxes(qm, F, dt, width=width)
    new = _update(qm, Fl, dt)
    assert float(new.min()) >= -1e-15 * float(qm.max())
    np.testing.assert_allclose(np.asarray(new.sum(1)), np.asarray(qm.sum(1)), rtol=1e-14)
    # only outgoing fluxes shrink: |F_l| <= |F| with the same sign
    assert bool(jnp.all(jnp.abs(Fl) <= jnp.abs(F))) and bool(jnp.all(Fl * F >= 0.0))


def test_column_limiter_is_bitwise_identity_without_overdraw():
    qm, F, _ = _column(1, scale=0.01)
    dt = 0.5
    qm = qm + 1.0                                  # every layer holds plenty
    Fl = pd.limit_column_fluxes(qm, F, dt, width=1e-3)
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


def test_column_limiter_float64_working_precision_returns_storage_dtype():
    qm, F, _ = _column(5)
    Fl = pd.limit_column_fluxes(qm.astype(jnp.float32), F.astype(jnp.float32), 0.7,
                                dtype=jnp.float64)
    assert Fl.dtype == jnp.float32


def test_column_limiter_gradient_at_the_smooth_default():
    qm, F, _ = _column(6, nC=2, nlev=6, scale=0.5)
    F = F.at[:, 0].set(0.3).at[:, -1].set(-0.2)    # away from the documented F = 0 kink
    check_grads(lambda a, f: pd.limit_column_fluxes(a, f, 0.7, width=1e-3), (qm + 0.05, F),
                order=1, modes=("fwd", "rev"), atol=1e-6, rtol=1e-5)
