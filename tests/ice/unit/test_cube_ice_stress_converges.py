"""Cube sea-ice stress force and strain rates: exact budgets, exact fields (#3031).

The force is the exact adjoint of the strain rates and solid rotation has no
strain, so for any stress and wind the net torque is zero and the work equals the
loss, to round-off. The centred form before that lost 1.5e-4 of the summed force
as torque and 1.2e-3 of the work at C48.
"""
import functools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.sparse.linalg import cg
from jax.test_util import check_grads

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids import horizontal_kinematics
from legoesm.grids.cubed_sphere import create_cubed_sphere, create_cubed_sphere_panel
from legoesm.ice import dynamics

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")

C = np.array([[1.0, 0.4, -0.3], [0.4, -0.5, 0.7], [-0.3, 0.7, 0.2]])
A = np.array([0.3, -0.8, 0.5])
stencil = jax.jit(horizontal_kinematics.cubed_sphere_ice_stencil)
strain_rates = jax.jit(horizontal_kinematics.strain_rates)
stress_divergence = jax.jit(dynamics.stress_divergence)
GRIDS = {"equiangular": create_cubed_sphere,
         "ed": lambda n: create_cubed_sphere(n, gnomonic="ed"),      # the cube ocean's grid
         "one face": create_cubed_sphere_panel}


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _frame(n, form="equiangular"):
    return _cached_frame(n, form, get_policy())


@functools.cache
def _cached_frame(n, form, _policy):
    g = GRIDS[form](n)
    lat, lon, a = (np.asarray(v) for v in (g.lat, g.lon, g.angle))
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    e = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    nn = np.cross(r, e)
    c, s = np.cos(a)[..., None], np.sin(a)[..., None]
    return g, r, c * e + s * nn, -s * e + c * nn


def _rms(g, *errs):
    w = np.asarray(g.area)
    return float(np.sqrt(np.sum(w * sum(np.asarray(q) ** 2 for q in errs)) / w.sum()))


def _relative(g, got, want):
    """RMS error over the rms of the exact field: everywhere, and by kind of cell."""
    n = g.lat.shape[1]
    i, j = (np.minimum(q, n - 1 - q) for q in np.indices((n, n)))
    kinds = {"all": i >= 0, "inside": (i > 0) & (j > 0),
             "panel edge": (i == 0) ^ (j == 0), "cube corner": (i == 0) & (j == 0)}
    w = np.asarray(g.area)
    bad = w * sum((np.asarray(p) - k) ** 2 for p, k in zip(got, want))
    return {k: float(np.sqrt(bad[:, m].sum() / w[:, m].sum())) / _rms(g, *want)
            for k, m in kinds.items()}


def _stress_error(n, form="equiangular", dtype=jnp.float64):
    """S = tangent part of the constant tensor C; exactly div S = -3 P C r / R."""
    g, r, x, y = _frame(n, form)
    q = lambda p, t: jnp.asarray(np.einsum("...i,ij,...j", p, C, t), dtype)  # noqa: E731
    got = stress_divergence(q(x, x), q(y, y), q(x, y), g)
    want = -3.0 * r @ C / float(g.radius)           # projected on x, y below
    return _relative(g, got, [np.sum(want * b, -1) for b in (x, y)])


def _strain_error(n, form="equiangular", dtype=jnp.float64):
    """u = tangent part of the constant A: exactly eps = -(A.r) / R times identity."""
    g, r, x, y = _frame(n, form)
    got = strain_rates(jnp.asarray(x @ A, dtype), jnp.asarray(y @ A, dtype), g)
    want = -(r @ A) / float(g.radius)
    return _relative(g, got, [want, want, 0 * want])


def _shear_error(n, form="equiangular", dtype=jnp.float64):
    """u = (q.r) (A x r): exactly eps = sym(P q, A x r) / R, with shear and
    unequal diagonal terms, so a swapped or sign-flipped component shows."""
    g, r, x, y = _frame(n, form)
    q = np.array([0.2, 0.9, -0.4])
    w = np.cross(A, r)
    u = (r @ q)[..., None] * w
    got = strain_rates(*(jnp.asarray(np.sum(u * b, -1), dtype) for b in (x, y)), g)
    dot = lambda v, b: np.sum(v * b, -1)  # noqa: E731
    want = [x @ q * dot(w, x), y @ q * dot(w, y),
            0.5 * (x @ q * dot(w, y) + y @ q * dot(w, x))]
    want = [k / float(g.radius) for k in want]
    assert _rms(g, want[2]) > 0.2 * _rms(g, *want)
    return _relative(g, got, want)


ERRORS = [_stress_error, _strain_error, _shear_error]
# C48 rms errors measured on (equiangular, ed); the limits are 1.25 x these.
MEASURED = {
    ("_stress_error", "inside"): (2.85e-04, 6.66e-04),
    ("_stress_error", "panel edge"): (6.78e-03, 5.10e-03),
    ("_stress_error", "cube corner"): (9.21e-03, 4.01e-03),
    ("_strain_error", "inside"): (2.87e-04, 3.56e-04),
    ("_strain_error", "panel edge"): (4.51e-03, 3.79e-03),
    ("_strain_error", "cube corner"): (6.84e-03, 5.85e-03),
    ("_shear_error", "inside"): (4.91e-04, 5.65e-04),
    ("_shear_error", "panel edge"): (4.18e-03, 3.57e-03),
    ("_shear_error", "cube corner"): (8.38e-03, 7.39e-03),
}


@pytest.mark.parametrize("form", ["equiangular", "ed"])
@pytest.mark.parametrize("error", ERRORS)
def test_error_converges(error, form):
    """Second order inside the faces, first order beside panel edges and at cube corners."""
    coarse, fine = error(24, form), error(48, form)
    for kind, ratio in (("inside", 3.4), ("panel edge", 1.7), ("cube corner", 1.7)):
        assert fine[kind] < 1.25 * MEASURED[error.__name__, kind][form == "ed"], fine
        assert coarse[kind] / fine[kind] > ratio, (kind, coarse, fine)


def test_viscous_balance_converges_at_second_order():
    """10 u - R^2 div(2 eps(u)) = 20 u for u = r x grad(xyz). Beside the panel edges
    the force of this stress is off by 1 % at any n; the wind that balances it is not."""
    def error(n):
        g, r, x, y = _frame(n, "ed")
        wind = np.cross(r, r[..., [1, 2, 0]] * r[..., [2, 0, 1]])
        exact = jnp.asarray(np.stack([np.sum(wind * b, -1) for b in (x, y)]))
        half, fixed = jnp.sqrt(g.area), stencil(g)        # q = half u: a symmetric system

        def balance(q):
            eps = strain_rates(*(q / half), g, fixed)
            force = stress_divergence(*(2.0 * e for e in eps), g, fixed)
            return 10.0 * q - half * g.radius**2 * jnp.stack(force)

        q, _ = cg(balance, 20.0 * half * exact, tol=1e-10, maxiter=1000)
        return _relative(g, q / half, exact)["all"]

    coarse, fine = error(12), error(24)
    assert fine < 1.25 * 2.88e-3 and coarse / fine > 3.4, (coarse, fine)     # measured at C24


@pytest.mark.parametrize("error", ERRORS)
def test_float32_is_as_accurate(error):
    ref = error(48)["all"]
    set_policy(PrecisionPolicy.fp32())
    assert abs(error(48, dtype=jnp.float32)["all"] - ref) < 1e-2 * ref


def test_float32_grid_gives_a_float32_stencil(monkeypatch):
    """With 64-bit mode on, and with a weight that is a numpy double, not a Python number."""
    weight = "_PANEL_EDGE_DIFFERENCE_WEIGHT"
    monkeypatch.setattr(horizontal_kinematics, weight,
                        np.float64(getattr(horizontal_kinematics, weight)))
    set_policy(PrecisionPolicy.fp32())
    stencil = horizontal_kinematics.cubed_sphere_ice_stencil(create_cubed_sphere(4))
    assert [q.dtype for q in stencil] == [jnp.float32] * 3


@pytest.mark.parametrize("form", GRIDS)
def test_torque_and_work_close(form):
    """Random stress and wind, random land with neither. Budget of the ice cells:
    torque of the force + torque on the land cells (the no-slip coast) = 0."""
    g, r, x, y = _frame(12, form)
    area, rng = np.asarray(g.area), np.random.default_rng(0)
    ice = rng.random(area.shape) > 0.3
    u, v, s11, s22, s12 = rng.normal(size=(5, *area.shape)) * ice
    fx, fy = (np.asarray(f) for f in stress_divergence(*map(jnp.asarray, (s11, s22, s12)), g))
    force = (area * fx)[..., None] * x + (area * fy)[..., None] * y
    torque, size = np.cross(r, force), np.sum(np.linalg.norm(force, axis=-1))
    on_ice, on_coast = (torque[m].sum(0) for m in (ice, ~ice))
    assert np.linalg.norm(on_ice + on_coast) < 1e-13 * size
    assert np.linalg.norm(on_coast) > 1e-3 * size
    e11, e22, e12 = (np.asarray(e) for e in strain_rates(jnp.asarray(u), jnp.asarray(v), g))
    loss_area = np.asarray(stencil(g)[2])
    work = np.sum(area * (u * fx + v * fy))
    terms = loss_area * (e11 * s11 + e22 * s22 + 2 * e12 * s12)
    assert abs(work + terms.sum()) < 1e-12 * np.abs(terms).sum()
    if form != "one face":        # positive, and the whole sphere up to the kinks at the edges
        assert np.all(loss_area > 0.7 * area) and abs(loss_area.sum() / area.sum() - 1) < 0.01


@pytest.mark.parametrize("form", GRIDS)
def test_solid_rotation_has_no_strain(form):
    g, r, x, y = _frame(12, form)
    for axis in np.eye(3):
        wind = np.cross(axis, r)
        eps = strain_rates(*(jnp.asarray(np.sum(wind * b, -1)) for b in (x, y)), g)
        assert max(float(jnp.max(jnp.abs(e))) for e in eps) * float(g.radius) < 1e-12


@pytest.mark.parametrize("solver", [dynamics.evp_solver, dynamics.mevp_solver])
def test_solver_keeps_the_angular_momentum(solver):
    """Ice of any thickness, no wind, no water drag, no rotation of the Earth:
    the internal stress must not change sum(area m r x u)."""
    g, r, x, y = _frame(8, "ed")
    area, rng = np.asarray(g.area), np.random.default_rng(1)
    h = 1.0 + rng.random(area.shape)
    u, v = 0.1 * rng.normal(size=(2, *area.shape))
    s = 1e4 * rng.normal(size=(3, *area.shape))
    z = jnp.zeros(area.shape)
    out = solver(*map(jnp.asarray, (u, v, *s, h)), z + 1.0, z, z, z, z,
                 g._replace(f=z), 3600.0, 60, C_ai=0.0, C_oi=0.0)

    def momentum(u, v):
        wind = np.asarray(u)[..., None] * x + np.asarray(v)[..., None] * y
        return (area * h)[..., None] * np.cross(r, wind)
    before, after = momentum(u, v), momentum(*out[:2])
    size = np.sum(np.linalg.norm(before, axis=-1))
    assert np.sum(np.linalg.norm(after - before, axis=-1)) > 1e-3 * size       # the stress did act
    assert np.linalg.norm((after - before).sum((0, 1, 2))) < 1e-12 * size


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


def test_split_faces_are_refused(monkeypatch):
    """A rank with part of a face would take its tile corners for cube corners."""
    monkeypatch.setattr(horizontal_kinematics, "get_halo_backend", lambda: "mpi")
    monkeypatch.setattr(horizontal_kinematics, "get_mpi_topology",
                        lambda: types.SimpleNamespace(tiling=(2, 2)))
    with pytest.raises(NotImplementedError, match="whole faces"):
        horizontal_kinematics.cubed_sphere_ice_stencil(_frame(6)[0])


def test_gradient():
    g, _, x, y = _frame(6)

    def f(k):
        s = strain_rates(k * jnp.asarray(x @ A), jnp.asarray(y @ A), g)
        fx, fy = stress_divergence(*s, g)
        return 1e12 * jnp.sum(fx**2 + fy**2) * 1e12

    check_grads(f, (1.3,), order=2, modes=("fwd", "rev"))


@pytest.mark.parametrize("form", ["equiangular", "one face"])
def test_gradient_to_the_grid_is_finite(form):
    """The masked corners (cube corner, panel wall) must not divide by zero."""
    g = _frame(6, form)[0]

    def f(x_cart):
        moved = g._replace(x_cart=x_cart)
        out = (*strain_rates(g.lat, g.lon, moved),
               *stress_divergence(g.lat, g.lon, g.lat, moved))
        return sum(jnp.sum((1e6 * e) ** 2) for e in out)

    slope = jax.grad(f)(g.x_cart)
    assert np.all(np.isfinite(slope)) and np.any(np.asarray(slope) != 0)
