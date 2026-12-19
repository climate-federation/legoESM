"""MPAS CE momentum dissipation is the shared
``primitive_eq_mpas.mpas_momentum_dissipation`` (audit item 7), which also
brings the opt-in CAM-FV div-4 damping (``nu_div4``, default 0 = off) and the
MPAS/CAM top del2 sponge to the MPAS CE."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as cem
from legoesm.atmosphere.dynamics.gcm import primitive_eq_mpas as pem
from legoesm.core.field import Field
from legoesm.core.state import MPASNonHydrostaticState

_X64 = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")
NLEV = 8


@pytest.fixture(scope="module")
def setup():
    from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(2, lloyd_iterations=5)
    hc = create_height_coordinate(NLEV, 12000.0)
    tm = compute_terrain_metric(jnp.zeros(mesh.nCells), hc)
    r = np.random.RandomState(2)
    nC, nE = mesh.nCells, mesh.nEdges
    f = lambda a, n, d: Field(data=jnp.asarray(a), name=n, dims=d, units="")  # noqa: E731
    st = MPASNonHydrostaticState(
        u=f(2.0 * r.randn(nE, NLEV), "u", ("nEdges", "nlev")),
        w=f(np.zeros((nC, NLEV + 1)), "w", ("nCells", "nlev_half")),
        theta_prime=f(0.5 * r.randn(nC, NLEV), "theta_prime", ("nCells", "nlev")),
        rho_prime=f(np.zeros((nC, NLEV)), "rho_prime", ("nCells", "nlev")),
        phis=f(np.zeros(nC), "phis", ("nCells",)),
        tracers=f(np.zeros((nC, NLEV, 0)), "tracers", ("nCells", "nlev", "tracer")))
    return mesh, hc, tm, st


def _u(setup, **kw):
    mesh, hc, tm, st = setup
    m = cem.MPASCompressibleEulerModel(mesh, hc, tm, cem.MPASCompressibleEulerConfig(
        n_acoustic_substeps=2, **kw))
    return np.asarray(m.step(st, 2.0).u.data)


@_X64
def test_ce_calls_shared_dissipation(setup, monkeypatch):
    assert cem.mpas_momentum_dissipation is pem.mpas_momentum_dissipation
    seen = []
    real = pem.mpas_momentum_dissipation
    monkeypatch.setattr(cem, "mpas_momentum_dissipation",
                        lambda *a, **k: seen.append(1) or real(*a, **k))
    _u(setup, nu_del2=1e4)
    assert seen


def _legacy_ce(du, u, mesh, cfg):
    """The former MPAS CE inline viscosity block, verbatim."""
    from legoesm.core.operators_voronoi import vector_laplacian_del2_3d, vector_laplacian_del4_3d
    if cfg.nu_del2 > 0 and cfg.nu_del4 > 0:
        d2 = vector_laplacian_del2_3d(u, mesh)
        du = du + cfg.nu_del2 * d2
        du = du - cfg.nu_del4 * vector_laplacian_del2_3d(d2, mesh)
    elif cfg.nu_del2 > 0:
        du = du + cfg.nu_del2 * vector_laplacian_del2_3d(u, mesh)
    elif cfg.nu_del4 > 0:
        du = du + cfg.nu_del4 * vector_laplacian_del4_3d(u, mesh)
    return du


@pytest.mark.parametrize("dt", ["float32", "float64"])
@pytest.mark.parametrize("kw", [{}, dict(nu_del2=1.234567e4), dict(nu_del4=1.3e14),
                                dict(nu_del2=1.234567e4, nu_del4=1.3e14)])   # not float32-exact
def test_bitwise_equal_to_former_inline_block(setup, dt, kw):
    if dt == "float64" and not jax.config.jax_enable_x64:
        pytest.skip("float64 needs x64")
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp32() if dt == "float32" else PrecisionPolicy.fp64())
    mesh, _, _, st = setup
    mesh = jax.tree.map(
        lambda x: x.astype(dt) if hasattr(x, "dtype")
        and jnp.issubdtype(x.dtype, jnp.floating) else x, mesh)
    u = st.u.data.astype(dt)
    du = (0.1 * st.u.data).astype(dt)
    cfg = cem.MPASCompressibleEulerConfig(**kw)
    got = cem.mpas_momentum_dissipation(du, u, mesh, cfg)
    want = _legacy_ce(du, u, mesh, cfg)
    assert got.dtype == want.dtype == u.dtype           # mesh operators keep u's dtype
    assert np.array_equal(np.asarray(got).view(np.uint8), np.asarray(want).view(np.uint8))


@_X64
def test_div4_tendency_and_top_sponge_multipliers(setup):
    from legoesm.core.operators_voronoi import div_damp_del4_3d, vector_laplacian_del2_3d
    mesh, _, _, st = setup
    u = st.u.data
    z = jnp.zeros_like(u)
    cfg = cem.MPASCompressibleEulerConfig()
    assert cfg.nu_div4 == 0.0 and cfg.sponge_del2_top_layers == 0
    d = cem.mpas_momentum_dissipation(z, u, mesh, cfg._replace(nu_div4=1e15))
    np.testing.assert_array_equal(d, -1e15 * div_damp_del4_3d(u, mesh))     # CAM-FV ldiv4 sign
    lap = vector_laplacian_del2_3d(u, mesh)
    t = cem.mpas_momentum_dissipation(z, u, mesh, cfg._replace(
        nu_del2=1e4, sponge_del2_top_layers=2, sponge_del2_top_factor=8.0))
    mult = np.array([8.0, 8.0 ** 0.5] + [1.0] * (NLEV - 2))   # k=0 is the top
    np.testing.assert_allclose(np.asarray(t), 1e4 * mult[None, :] * np.asarray(lap),
                               rtol=1e-12, atol=0)
    assert np.array_equal(np.asarray(t)[:, 2:], np.asarray(1e4 * lap)[:, 2:])   # exact below
    base = _u(setup, nu_del2=1e4)                    # options reach the CE step
    div4 = _u(setup, nu_del2=1e4, nu_div4=1e15)
    top = _u(setup, nu_del2=1e4, sponge_del2_top_layers=2, sponge_del2_top_factor=8.0)
    assert np.isfinite(div4).all() and np.isfinite(top).all()
    assert not np.array_equal(div4, base) and not np.array_equal(top, base)
