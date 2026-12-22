"""Cube sea-ice stress divergence and strain against exact fields (#3031).

The old operators differenced along the oblique grid lines as if they were
perpendicular and mixed face bases at panel edges: for the tensor below the
force error grew from 84 % at C12 to 249 % at C96, and solid rotation had
0.29 U/R of false strain.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.cubed_sphere import create_cubed_sphere, create_cubed_sphere_panel
from legoesm.grids.horizontal_kinematics import strain_rates
from legoesm.ice.dynamics import stress_divergence

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")

C = np.array([[1.0, 0.4, -0.3], [0.4, -0.5, 0.7], [-0.3, 0.7, 0.2]])
A = np.array([0.3, -0.8, 0.5])


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _frame(n):
    g = create_cubed_sphere(n)
    lat, lon, a = (np.asarray(v) for v in (g.lat, g.lon, g.angle))
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    e = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    nn = np.cross(r, e)
    c, s = np.cos(a)[..., None], np.sin(a)[..., None]
    return g, r, c * e + s * nn, -s * e + c * nn


def _rms(g, *errs):
    w = np.asarray(g.area)
    return float(np.sqrt(np.sum(w * sum(np.asarray(q) ** 2 for q in errs)) / w.sum()))


def _stress_error(n, dtype=jnp.float64):
    """S = tangent part of the constant tensor C; exactly div S = -3 P C r / R."""
    g, r, x, y = _frame(n)
    q = lambda p, t: jnp.asarray(np.einsum("...i,ij,...j", p, C, t), dtype)  # noqa: E731
    fx, fy = stress_divergence(q(x, x), q(y, y), q(x, y), g)
    want = -3.0 * r @ C / float(g.radius)           # projected on x, y below
    ex, ey = np.sum(want * x, -1), np.sum(want * y, -1)
    return _rms(g, fx - ex, fy - ey) / _rms(g, ex, ey)


def _strain_error(n, dtype=jnp.float64):
    """u = tangent part of the constant A: exactly eps = -(A.r) / R times identity."""
    g, r, x, y = _frame(n)
    e11, e22, e12 = strain_rates(jnp.asarray(x @ A, dtype), jnp.asarray(y @ A, dtype), g)
    want = -(r @ A) / float(g.radius)
    return _rms(g, e11 - want, e22 - want, e12) / _rms(g, want, want)


def _shear_error(n, dtype=jnp.float64):
    """u = (q.r) (A x r): exactly eps = sym(P q, A x r) / R, with shear and
    unequal diagonal terms, so a swapped or sign-flipped component shows."""
    g, r, x, y = _frame(n)
    q = np.array([0.2, 0.9, -0.4])
    w = np.cross(A, r)
    u = (r @ q)[..., None] * w
    got = strain_rates(*(jnp.asarray(np.sum(u * b, -1), dtype) for b in (x, y)), g)
    dot = lambda v, b: np.sum(v * b, -1)  # noqa: E731
    want = [x @ q * dot(w, x), y @ q * dot(w, y),
            0.5 * (x @ q * dot(w, y) + y @ q * dot(w, x))]
    want = [k / float(g.radius) for k in want]
    assert _rms(g, want[2]) > 0.2 * _rms(g, *want)
    return _rms(g, *(p - k for p, k in zip(got, want))) / _rms(g, *want)


@pytest.mark.parametrize("error", [_stress_error, _strain_error, _shear_error])
def test_error_converges(error):
    e = [error(n) for n in (12, 24, 48)]
    # C48 measured: stress 1.12e-3, strain 5.1e-4; limit 1.25 x the larger
    assert e[2] < 1.4e-3, e
    assert e[0] / e[1] > 2.8 and e[1] / e[2] > 2.8, e     # at least order 1.5


@pytest.mark.parametrize("error", [_stress_error, _strain_error, _shear_error])
def test_float32_is_as_accurate(error):
    ref = error(48)
    set_policy(PrecisionPolicy.fp32())
    assert abs(error(48, jnp.float32) - ref) < 1e-2 * ref


def _budget(n):
    """Localised stress patch: net torque / summed force, and the relative
    gap between the work of the force and -sum(area S:eps)."""
    g, r, x, y = _frame(n)
    w = np.asarray(g.area)
    c0 = np.array([0.5, 0.6, 0.62])
    patch = 1e4 * np.exp(-(1 - r @ (c0 / np.linalg.norm(c0))) / 0.1)
    s11, s22, s12 = (np.einsum("...i,ij,...j", p, C, q) * patch
                     for p, q in ((x, x), (y, y), (x, y)))
    fx, fy = (np.asarray(f) for f in stress_divergence(*map(jnp.asarray, (s11, s22, s12)), g))
    force = fx[..., None] * x + fy[..., None] * y
    torque = np.sum(w[..., None] * np.cross(r, force), axis=(0, 1, 2))
    u, v = (np.asarray(b @ A) * np.cos(3 * r[..., 0]) for b in (x, y))
    e11, e22, e12 = (np.asarray(e) for e in strain_rates(jnp.asarray(u), jnp.asarray(v), g))
    work = np.sum(w * (u * fx + v * fy))
    loss = -np.sum(w * (e11 * s11 + e22 * s22 + 2 * e12 * s12))
    return (np.linalg.norm(torque) / np.sum(w * np.linalg.norm(force, axis=-1)),
            abs(work - loss) / abs(loss))


def test_torque_and_work_remainders_shrink():
    """KNOWN LEAK (RULE 0, #3031): not closed to round-off.  C48 measured
    1.52e-4 (torque) and 1.19e-3 (work); limits are 1.25 x those.  The old
    operators gave 7.1e-2 and 1.8e-1 at every resolution."""
    coarse, fine = _budget(24), _budget(48)
    assert fine[0] < 1.9e-4 and fine[1] < 1.5e-3, fine
    assert all(a / b > 2.8 for a, b in zip(coarse, fine)), (coarse, fine)


def test_regional_panel_matches_the_global_face():
    """Away from the walls a one-face panel has the global stencil."""
    g, _, x, y = _frame(8)
    panel = create_cubed_sphere_panel(8)
    fields = [jnp.asarray(b @ A) for b in (x, y)]
    for op, args in ((strain_rates, fields), (stress_divergence, [*fields, fields[0] * fields[1]])):
        whole, part = op(*args, g), op(*(f[:1] for f in args), panel)
        for a, b in zip(whole, part):
            assert np.all(np.isfinite(b))
            np.testing.assert_allclose(b[0, 1:-1, 1:-1], a[0, 1:-1, 1:-1],
                                       rtol=0, atol=1e-12 * float(jnp.max(jnp.abs(a))))


def test_one_cell_panel_is_refused():
    g = create_cubed_sphere_panel(1)
    z = jnp.zeros((1, 1, 1))
    with pytest.raises(ValueError, match="at least 2x2"):
        strain_rates(z, z, g)


def test_solid_rotation_has_no_strain():
    g, r, x, y = _frame(24)
    wind = np.cross(A, r)
    eps = strain_rates(jnp.asarray(np.sum(wind * x, -1)), jnp.asarray(np.sum(wind * y, -1)), g)
    assert _rms(g, *eps) * float(g.radius) < 1e-3


def test_gradient():
    g, _, x, y = _frame(6)

    def f(k):
        s = strain_rates(k * jnp.asarray(x @ A), jnp.asarray(y @ A), g)
        fx, fy = stress_divergence(*s, g)
        return 1e12 * jnp.sum(fx**2 + fy**2) * 1e12

    check_grads(f, (1.3,), order=2, modes=("fwd", "rev"))
