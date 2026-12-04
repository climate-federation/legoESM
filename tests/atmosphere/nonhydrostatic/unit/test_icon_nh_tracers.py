"""ICON tracer transport: tracer mass to round-off, free-stream, positivity
(width 0 = ICON's limiters), PPM above Courant 1, AD at rest.  fp64."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import icon_nh as nh
from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
from legoesm.atmosphere.dynamics.gcm import icon_nh_tracers as tr
from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import ICONVerticalConfig, build_icon_metrics
from legoesm.core import operators_icon as op
from legoesm.grids.icon_grid import create_icon_grid

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="fp64 conservation test (JAX_ENABLE_X64=1)")
NLEV = 30


@pytest.fixture(scope="module")
def dcmip11():
    from tests.atmosphere.hydrostatic.test_cases import dcmip_transport as d
    g = create_icon_grid(3)
    m = build_icon_metrics(g, ICONVerticalConfig(num_levels=NLEV, model_top_height=12000.0,
                                                 lowest_layer_thickness=0.0,
                                                 flat_height=12000.0,
                                                 rayleigh_damping_height=1e5))
    sig = d.create_dcmip_sigma(NLEV)
    z = np.asarray(m.z_mc)
    rho = lambda zz: d._p0 * np.exp(-zz / d._H) / (d._Rd * d._T0)  # noqa: E731
    rho_e = rho(np.asarray(op.cell_to_edge(jnp.asarray(z), g)))
    rho_i = rho(np.asarray(m.z_ifc))

    def fluxes(t, scale=1.0):
        u, v, _ = d.dcmip11_wind_geo(t, g.edge_lon, g.edge_lat, sig)
        vn = scale * (u * g.primal_normal_v1[:, None] + v * g.primal_normal_v2[:, None])
        _, _, sd = d.dcmip11_wind_geo(t, g.cell_lon, g.cell_lat, sig)
        w = -sd * d._Rd * d._T0 / (constants.g * jnp.asarray(sig.sigma_half)[None, :])
        F = scale * jnp.asarray(rho_i) * w
        F = F.at[:, 0].set(0.0).at[:, -1].set(0.0)
        return nh.ICONPrepAdv(vn_traj=vn, mass_flx_me=jnp.asarray(rho_e) * m.ddqz_z_full_e * vn,
                              mass_flx_ic=F)
    q = jnp.stack(list(d.dcmip11_tracers_at_points(g.cell_lon, g.cell_lat, jnp.asarray(z[0])))
                  + [jnp.ones((g.n_cells, NLEV))], axis=2)
    return g, m, fluxes, q, jnp.asarray(rho(z)) * m.ddqz_z_full


def _run(g, m, fluxes, q, mass, cfg, n=8, dt=900.0, scale=1.0):
    pinv = tr.lsq_pseudoinverse(g)
    even = 0.0
    for i in range(n):
        p = fluxes((i + 0.5) * dt, scale)
        mnew = mass - dt * op.divergence(p.mass_flx_me, g) + dt * (p.mass_flx_ic[:, 1:]
                                                                    - p.mass_flx_ic[:, :-1])
        q = tr.advect_tracers(q, p, mass, mnew, dt, even, g, m, pinv, cfg)
        mass, even = mnew, 1.0 - even
    return q, mass


@pytest.mark.parametrize("width", [0.0, 1e-3])
def test_mass_free_stream_positivity(dcmip11, width):
    g, m, fluxes, q0, m0 = dcmip11
    cfg = tr.ICONTracerConfig(upwind_width=width, limiter_width=width)
    q, mass = _run(g, m, fluxes, q0, m0, cfg)
    area = g.cell_area[:, None, None]
    Q0 = jnp.sum(area * m0[:, :, None] * q0, axis=(0, 1))
    Q = jnp.sum(area * mass[:, :, None] * q, axis=(0, 1))
    assert float(jnp.max(jnp.abs(Q / Q0 - 1))) < 1e-13
    assert float(jnp.max(jnp.abs(q[:, :, 4] - 1.0))) < 1e-13         # constant kept
    if width == 0.0:                                                 # ICON's limiters
        assert float(q[:, :, 0].min()) >= -1e-15            # round-off only (q ~ 1)
    assert float(jnp.max(jnp.abs(q[:, :, 0] - q0[:, :, 0]))) > 1e-3  # it moved


def test_ppm_free_stream_above_courant_one(dcmip11):
    """Vertical Courant numbers 1-3 (scaled winds): q = 1 kept, mass closed."""
    g, m, fluxes, _, m0 = dcmip11
    p = fluxes(450.0, 60.0)
    dt = 900.0
    cfl = jnp.max(jnp.abs(dt * p.mass_flx_ic[:, 1:-1]) / m0[:, 1:])
    assert float(cfl) > 1.0
    fl = tr.vertical_tracer_flux(jnp.ones_like(m0), p.mass_flx_ic, m0, dt, m.ddqz_z_full,
                                 tr.ICONTracerConfig())
    np.testing.assert_allclose(fl, p.mass_flx_ic, rtol=1e-12,
                               atol=1e-12 * float(jnp.max(jnp.abs(p.mass_flx_ic))))


def test_gradient_through_transport_at_rest(dcmip11):
    """d(tracer flux)/d(mass flux) = q at zero flow (donor kept active)."""
    g, m, _, _, m0 = dcmip11
    zero = jnp.zeros((g.n_cells, NLEV + 1))

    def f(F):
        return jnp.sum(tr.vertical_tracer_flux(2.0 * jnp.ones_like(m0), F, m0, 900.0,
                                               m.ddqz_z_full, tr.ICONTracerConfig()))
    gr = jax.grad(f)(zero)
    assert bool(jnp.all(jnp.isfinite(gr)))
    np.testing.assert_array_equal(gr[:, 0], 0.0)
    np.testing.assert_array_equal(gr[:, -1], 0.0)
    np.testing.assert_allclose(gr[:, 1:-1], 2.0, rtol=1e-12)


def test_ppm_sweeps_more_than_four_cells():
    """Codex counter-example: masses [10,1,1,1,1,1,10], upward flux 6 per face,
    q = 1 -- icon4py's 4-cell sweep would carry only 5; the column sweep keeps q."""
    m = jnp.asarray([[10.0, 1, 1, 1, 1, 1, 10]])
    F = jnp.asarray([[0.0, 6, 6, 6, 6, 6, 6, 0]])
    dz = jnp.ones_like(m)
    fl = tr.vertical_tracer_flux(jnp.ones_like(m), F, m, 1.0, dz, tr.ICONTracerConfig())
    np.testing.assert_allclose(fl, F, rtol=1e-14)


def test_coupled_dycore_free_stream():
    """Tracers inside the ICON-NH step: q = 1 kept and tracer mass closed."""
    g = create_icon_grid(2)
    m = build_icon_metrics(g, ICONVerticalConfig(num_levels=12, model_top_height=20000.0,
                                                 rayleigh_damping_height=15000.0))
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    st = st._replace(tracers=jnp.ones((g.n_cells, 12, 1)), marchuk_even=jnp.asarray(0.0))
    model = nh.ICONNonhydrostaticModel(g, m)
    Q0 = nh.tracer_mass(st, g, m)
    for _ in range(4):
        st = model.step(st, 900.0)
    assert float(jnp.max(jnp.abs(st.tracers - 1.0))) < 1e-12
    assert float(jnp.abs(nh.tracer_mass(st, g, m) / Q0 - 1.0)[0]) < 1e-13
