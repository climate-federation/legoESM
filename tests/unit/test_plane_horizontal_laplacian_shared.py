"""One periodic 5-point horizontal Laplacian for the plane dycores (audit
item 8): plane CE ``laplacian_vlast`` (via ``plane_operators.laplacian_3d``)
and the pseudo-incompressible biharmonic both call
``plane_operators.horizontal_laplacian``."""

import jax
import jax.numpy as jnp
import pytest
import numpy as np

from legoesm.atmosphere.dynamics.les import plane_operators as po
from legoesm.atmosphere.dynamics.les import pseudo_incompressible_plane as pip


def test_pseudo_incompressible_biharmonic_calls_shared(monkeypatch):
    assert pip.horizontal_laplacian is po.horizontal_laplacian
    seen = []
    real = po.horizontal_laplacian
    monkeypatch.setattr(pip, "horizontal_laplacian", lambda *a, **k: seen.append(k) or real(*a, **k))
    g = pip.make_grid(pip.PseudoIncompressibleConfig(nx=8, ny=4, nz=3, Lx=8., Ly=4., Lz=3.,
                                                      hyperdiff_coeff=1.0))
    pip._hyperdiff(jnp.ones((4, 8, 3)), g)
    assert seen == [dict(x_axis=pip._AX, y_axis=pip._AY)] * 2


def test_plane_laplacian_3d_calls_shared(monkeypatch):
    seen = []
    real = po.horizontal_laplacian
    monkeypatch.setattr(po, "horizontal_laplacian", lambda *a, **k: seen.append(1) or real(*a, **k))

    class G:
        nx, ny, dx, dy = 6, 4, 2.0, 3.0
    po.laplacian_3d(jnp.zeros((2, 4, 6)), G)
    assert seen == [1]


def test_layout_independent_and_exact_on_a_mode():
    """Same values on (y,x,z) and (z,y,x); exact eigenvalue on a Fourier mode."""
    nx, ny, dx, dy = 8, 6, 2.0, 3.0
    x = np.arange(nx) * dx; y = np.arange(ny) * dy
    kx, ky = 2 * np.pi / (nx * dx), 2 * np.pi * 2 / (ny * dy)
    f = np.cos(kx * x)[None, :] * np.cos(ky * y)[:, None]              # (y, x)
    yxz = jnp.asarray(np.repeat(f[..., None], 3, axis=-1))
    a = po.horizontal_laplacian(yxz, dx, dy, x_axis=1, y_axis=0)
    b = po.horizontal_laplacian(jnp.moveaxis(yxz, -1, 0), dx, dy)
    assert np.array_equal(np.asarray(a), np.asarray(jnp.moveaxis(b, 0, -1)))
    lam = (2 * np.cos(kx * dx) - 2) / dx ** 2 + (2 * np.cos(ky * dy) - 2) / dy ** 2
    np.testing.assert_allclose(a, lam * yxz, atol=1e-13)


def _legacy_yx(f, dx, dy, ax, ay):
    """Former pseudo-incompressible ``_hlap`` / plane ``laplacian_3d`` body, verbatim."""
    d2x = (jnp.roll(f, -1, axis=ax) - 2.0 * f + jnp.roll(f, 1, axis=ax)) / dx ** 2
    d2y = (jnp.roll(f, -1, axis=ay) - 2.0 * f + jnp.roll(f, 1, axis=ay)) / dy ** 2
    return d2x + d2y


@pytest.mark.parametrize("dt", ["float32", "float64"])
def test_bitwise_equal_to_former_stencils(dt):
    if dt == "float64" and not jax.config.read("jax_enable_x64"):
        pytest.skip("float64 needs x64")
    r = np.random.default_rng(2)
    f = jnp.asarray(r.standard_normal((6, 8, 5)), dt)

    class G:
        nx, ny, dx, dy = 8, 6, 2.0, 3.0
    zyx = jnp.moveaxis(f, -1, 0)
    for got, want in ((po.laplacian_3d(zyx, G), _legacy_yx(zyx, 2.0, 3.0, -1, -2)),
                      (po.horizontal_laplacian(f, 2.0, 3.0, x_axis=1, y_axis=0),
                       _legacy_yx(f, 2.0, 3.0, 1, 0))):
        assert got.dtype == want.dtype
        assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))
    g = pip.make_grid(pip.PseudoIncompressibleConfig(nx=8, ny=6, nz=5, Lx=16., Ly=18., Lz=5.))
    assert g.dx != g.dy
    got = pip._hlap(f, g)
    want = _legacy_yx(f, g.dx, g.dy, pip._AX, pip._AY)
    assert got.dtype == want.dtype
    assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))
