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


# --------------------------------------------------------------------------- #
# positivity of the vertical PPM at the smooth default (codex merge review)
# --------------------------------------------------------------------------- #

def _v_update(q, F, m, cfg, dz=None):
    dz = jnp.ones_like(m) if dz is None else dz
    fl = tr.vertical_tracer_flux(q, F, m, 1.0, dz, cfg)
    return (q * m + (fl[:, 1:] - fl[:, :-1])) / (m + (F[:, 1:] - F[:, :-1])), fl


#: RULE 5 fixture columns for the positivity scaling's min(1, .) switch:
#: (q, upward face flux), unit masses / thicknesses
_POS_CASES = {
    "codex": ([1.0, 0.0, 1e-4], [0.0, 0.0, -0.1, 0.0]),
    "smooth": ([1.0, 1.2, 1.5, 1.3, 0.9], [0.0, 0.3, -0.2, 0.4, 0.1, 0.0]),
    "spike": ([0.0, 0.0, 2e-3, 0.0, 5e-4], [0.0, -0.4, 0.3, -0.2, 0.45, 0.0]),
}


def test_ppm_positive_at_the_smooth_default_codex_counterexample():
    """q = [1, 0, 1e-4], unit masses, downward transfer 0.1 out of the empty
    middle layer: the smoothed semi-monotone limiter alone gave -2.34e-6
    there; with the parabola scaling q stays >= 0 (exactly 0 here)."""
    q, F = (jnp.asarray([v]) for v in _POS_CASES["codex"])
    m = jnp.ones_like(q)
    qn, _ = _v_update(q, F, m, tr.ICONTracerConfig())
    assert float(qn.min()) >= 0.0, qn
    bad, _ = _v_update(q, F, m, tr.ICONTracerConfig(vertical_positivity="none"))
    assert float(bad[0, 1]) < -2e-6                # the reviewed defect, planted


def test_ppm_positive_on_random_columns_at_the_default():
    """4000 random non-negative columns (half the cells empty, magnitudes
    1e-6 .. 1), random masses / thicknesses, mixed-sign face fluxes with
    each face moving < 0.45 of either neighbour's mass: q_new >= 0 at the
    default; without the scaling it goes negative."""
    rng = np.random.default_rng(0)
    nC, nl = 4000, 12
    m = rng.uniform(0.3, 3.0, (nC, nl))
    dz = jnp.asarray(rng.uniform(0.5, 2.0, (nC, nl)))
    q = jnp.asarray(rng.uniform(0, 1, (nC, nl)) * (rng.uniform(size=(nC, nl)) < 0.5)
                    * 10.0 ** rng.integers(-6, 1, (nC, nl)))
    F = np.zeros((nC, nl + 1))
    F[:, 1:-1] = rng.uniform(-1, 1, (nC, nl - 1)) * 0.45 * np.minimum(m[:, :-1], m[:, 1:])
    m, F = jnp.asarray(m), jnp.asarray(F)
    qn, _ = _v_update(q, F, m, tr.ICONTracerConfig(), dz)
    assert float(qn.min()) >= 0.0, float(qn.min())
    bad, _ = _v_update(q, F, m, tr.ICONTracerConfig(vertical_positivity="none"), dz)
    assert float(bad.min()) < -1e-6


def test_ppm_positivity_scaling_hard_limit_is_identity_where_icon_is_positive():
    """RULE 5 (1/3), width 0: theta = min(1, .) exactly; on a column whose
    ICON parabolas are non-negative the flux is bitwise ICON's."""
    q, F = (jnp.asarray([v]) for v in _POS_CASES["smooth"])
    m = jnp.ones_like(q)
    a = tr.vertical_tracer_flux(q, F, m, 1.0, m, tr.ICONTracerConfig(limiter_width=0.0))
    b = tr.vertical_tracer_flux(q, F, m, 1.0, m, tr.ICONTracerConfig(
        limiter_width=0.0, vertical_positivity="none"))
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


#: RULE 5 (2/3): recorded max |flux(scaling) - flux(ICON)| per fixture column
#: at the smooth default width (measured 2026-12-02)
_POS_GAPS = {"codex": 2.1049875e-06, "smooth": 0.0, "spike": 0.0}


@pytest.mark.parametrize("case", sorted(_POS_CASES))
def test_ppm_positivity_scaling_recorded_gap_at_the_default(case):
    q, F = (jnp.asarray([v]) for v in _POS_CASES[case])
    m = jnp.ones_like(q)
    a = tr.vertical_tracer_flux(q, F, m, 1.0, m, tr.ICONTracerConfig())
    b = tr.vertical_tracer_flux(q, F, m, 1.0, m,
                                tr.ICONTracerConfig(vertical_positivity="none"))
    gap = float(jnp.max(jnp.abs(a - b)))
    np.testing.assert_allclose(gap, _POS_GAPS[case], rtol=1e-6, atol=1e-12)


def test_ppm_positivity_scaling_gradient_at_the_default():
    """RULE 5 (3/3): finite, non-zero derivative through the scaling switch."""
    from jax.test_util import check_grads
    q, F = (jnp.asarray([v]) for v in _POS_CASES["codex"])
    m = jnp.ones_like(q)

    def f(qq):
        return tr.vertical_tracer_flux(qq, F, m, 1.0, m, tr.ICONTracerConfig())[:, 2]
    g = jax.jacrev(f)(q)
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.max(jnp.abs(g))) > 0.0
    check_grads(f, (q + 1e-5,), order=1, modes=("rev",), eps=1e-7)


# --------------------------------------------------------------------------- #
# Marchuk intermediate air mass (strict path)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("transfer", [2.0, 1.0])
@pytest.mark.parametrize("even", [0.0, 1.0])
def test_nonpositive_marchuk_intermediate_mass_fails_the_step(dcmip11, transfer, even):
    """Codex counterexample: masses [1, 1, 1] in one column, a downward
    transfer of 2 (or exactly 1: zero denominator) from layer 0 to layer 1
    against an opposite horizontal increment (endpoint masses unchanged):
    the intermediate mass of either order is <= 0 -> the step fails loudly
    instead of dividing by it.  An admissible step (transfer 0.5) passes."""
    g, m, _, q, m0 = dcmip11
    ok_mass = m0[0, 0]
    F = jnp.zeros((g.n_cells, NLEV + 1)).at[0, 1].set(-transfer * ok_mass / 900.0)
    prep = nh.ICONPrepAdv(vn_traj=jnp.zeros((g.n_edges, NLEV)),
                          mass_flx_me=jnp.zeros((g.n_edges, NLEV)), mass_flx_ic=F)
    pinv = tr.lsq_pseudoinverse(g)
    m_now = m0.at[0, 1].set(ok_mass)
    with pytest.raises(Exception, match="inadmissible step"):
        out = tr.advect_tracers(q, prep, m_now, m_now, 900.0, even, g, m, pinv,
                                tr.ICONTracerConfig())
        jax.block_until_ready(out)
    prep_ok = prep._replace(mass_flx_ic=0.5 * F / transfer)
    out = tr.advect_tracers(q, prep_ok, m_now, m_now, 900.0, even, g, m, pinv,
                            tr.ICONTracerConfig())
    assert bool(jnp.all(jnp.isfinite(out)))


@pytest.mark.parametrize("even", [0.0, 1.0])
def test_horizontal_outflow_beyond_the_cell_air_mass_fails_the_step(dcmip11, even):
    """Codex r1: positive Marchuk masses do not keep the horizontal free
    stream when a cell's air outflow exceeds its air mass (the limiter caps
    the tracer outflow at the cell's tracer content: q = 1 is lost).  A cell
    whose edges all export, in total, twice its air mass fails the step;
    with half its mass it passes and q = 1 is kept."""
    g, m, _, _, m0 = dcmip11
    c = 0
    e = np.asarray(g.c2e[c])
    gd = np.asarray(g.geofac_div[c])                # edge length * orientation / area
    pinv = tr.lsq_pseudoinverse(g)
    q1 = jnp.ones((g.n_cells, NLEV, 1))

    def run(frac):
        # outward air flux on each edge of cell c: sum = frac * m0[c] / dt
        f = np.zeros((g.n_edges, NLEV))
        for j in range(3):
            f[e[j]] = frac * np.asarray(m0[c]) / (900.0 * 3 * abs(gd[j])) * np.sign(gd[j])
        mfl = jnp.asarray(f)
        prep = nh.ICONPrepAdv(vn_traj=jnp.zeros((g.n_edges, NLEV)), mass_flx_me=mfl,
                              mass_flx_ic=jnp.zeros((g.n_cells, NLEV + 1)))
        mnew = m0 - 900.0 * op.divergence(mfl, g)
        return tr.advect_tracers(q1, prep, m0, mnew, 900.0, even, g, m, pinv,
                                 tr.ICONTracerConfig()), mnew
    for ok in (0.5, 0.999):            # 0.999: just outside the smooth band
        out, mnew = run(ok)
        assert float(mnew.min()) > 0.0
        np.testing.assert_allclose(np.asarray(out), 1.0, rtol=1e-12)
    # 0.99975: inside the limiter's band (codex r2: q -> 1.125 there), 2.0
    for bad in (0.99975, 2.0):
        with pytest.raises(Exception, match="inadmissible step"):
            jax.block_until_ready(run(bad)[0])


@pytest.mark.parametrize("even", [0.0, 1.0])
def test_zero_final_air_mass_fails_the_step(dcmip11, even):
    """Codex r2: masses [1, 1, 1], zero horizontal flux, a downward transfer
    of exactly the top layer's mass: horizontal-first intermediate masses are
    positive, the FINAL top mass is 0 -> the step fails, not 0/0."""
    g, m, _, q, m0 = dcmip11
    mass = m0.at[0, 1].set(m0[0, 0])
    F = jnp.zeros((g.n_cells, NLEV + 1)).at[0, 1].set(-m0[0, 0] / 900.0)
    prep = nh.ICONPrepAdv(vn_traj=jnp.zeros((g.n_edges, NLEV)),
                          mass_flx_me=jnp.zeros((g.n_edges, NLEV)), mass_flx_ic=F)
    mnew = mass + 900.0 * (F[:, 1:] - F[:, :-1])
    assert float(mnew[0, 0]) == 0.0
    with pytest.raises(Exception, match="inadmissible step"):
        jax.block_until_ready(tr.advect_tracers(q, prep, mass, mnew, 900.0, even, g, m,
                                                tr.lsq_pseudoinverse(g),
                                                tr.ICONTracerConfig()))


@pytest.mark.parametrize("keep", ["rho", "vn", "prep"])
def test_inadmissible_transport_fails_the_whole_step(dcmip11, monkeypatch, keep):
    """Codex 2026-12-13: the transport guard must not be dead code for a
    jitted caller that keeps only the dynamics.  With the admissibility check
    forced true, a jitted step returning ONLY rho / vn / the advection fluxes
    still fails; with it false the same step is finite (rest state)."""
    import functools
    g, m, _, q, _ = dcmip11
    s0 = ic.isothermal_rest(g, m)
    s0 = s0._replace(tracers=q, marchuk_even=jnp.asarray(0.0))
    step = functools.partial(nh.icon_nh_step, grid=g, metrics=m, cfg=nh.ICONNHConfig(),
                             tracer_cfg=tr.ICONTracerConfig(),
                             lsq_pinv=tr.lsq_pseudoinverse(g))
    pick = {"rho": lambda o: o[0].rho, "vn": lambda o: o[0].vn,
            "prep": lambda o: o[1].mass_flx_ic}[keep]
    ok = jax.jit(lambda s: pick(step(s, 300.0)))(s0)
    assert bool(jnp.all(jnp.isfinite(ok)))
    monkeypatch.setattr(tr, "inadmissible_transport_step",
                        lambda *a, **k: jnp.asarray(True))
    with pytest.raises(Exception, match="inadmissible step"):
        jax.block_until_ready(jax.jit(lambda s: pick(step(s, 300.0)))(s0))


def test_inadmissible_transport_poisons_the_gradient_of_any_kept_output(dcmip11, monkeypatch):
    """Codex r2: jit(grad) of a DENSITY-only loss with respect to the input
    TRACERS (rho does not depend on them) is NaN on a rejected step, finite
    (and exactly zero) on an admissible one."""
    import functools
    g, m, _, q, _ = dcmip11
    s0 = ic.isothermal_rest(g, m)._replace(tracers=q, marchuk_even=jnp.asarray(0.0))
    step = functools.partial(nh.icon_nh_step, grid=g, metrics=m, cfg=nh.ICONNHConfig(),
                             tracer_cfg=tr.ICONTracerConfig(),
                             lsq_pinv=tr.lsq_pseudoinverse(g))

    def loss(qq):
        return jnp.sum(step(s0._replace(tracers=qq), 300.0)[0].rho)
    gq = jax.jit(jax.grad(loss))(q)
    assert bool(jnp.all(gq == 0.0))
    monkeypatch.setattr(tr, "inadmissible_transport_step",
                        lambda *a, **k: jnp.asarray(True))
    gq = jax.jit(jax.grad(loss))(q)
    assert bool(jnp.all(jnp.isnan(gq)))


def test_ppm_flux_derivative_along_q_is_the_flux():
    """Codex r2: the PPM flux (smoothed limiters relative to the column's
    scale) is homogeneous of degree 1 in q, so its derivative along q is the
    flux itself; a stop_gradient on the scale broke this inside the band
    (q = [1, 2.5e-4, 5e-4], downward transfer 0.4 through the lower face)."""
    q = jnp.asarray([[1.0, 2.5e-4, 5e-4]])
    F = jnp.asarray([[0.0, 0.0, -0.4, 0.0]])
    m = jnp.ones_like(q)
    f = lambda qq: tr.vertical_tracer_flux(qq, F, m, 1.0, m, tr.ICONTracerConfig())  # noqa: E731
    val, tan = jax.jvp(f, (q,), (q,))
    np.testing.assert_allclose(np.asarray(tan), np.asarray(val), rtol=1e-9, atol=1e-15)
    h = 1e-6
    fd = (f(q * (1 + h)) - f(q * (1 - h))) / (2 * h)
    np.testing.assert_allclose(np.asarray(tan), np.asarray(fd), rtol=1e-6, atol=1e-13)


def test_standalone_transport_rejected_step_poisons_every_input_gradient(dcmip11, monkeypatch):
    """Codex r3: through the standalone advect_tracers, jit(grad) w.r.t. the
    float ``even`` and ``dt`` (which reach the output only through
    comparisons / the guard) is NaN on a rejected step; on an admissible one
    the poison's tangent stays finite even for float32-overflowing anchor
    tangents (masked before the reduction)."""
    g, m, fluxes, q, m0 = dcmip11
    prep = fluxes(0.0, scale=0.01)
    pinv = tr.lsq_pseudoinverse(g)

    def loss(even, dt):
        return jnp.sum(tr.advect_tracers(q, prep, m0, m0, dt, even, g, m, pinv,
                                         tr.ICONTracerConfig()))
    ge, gd = jax.jit(jax.grad(loss, argnums=(0, 1)))(0.0, 300.0)
    assert np.isfinite(float(ge)) and np.isfinite(float(gd))
    monkeypatch.setattr(tr, "inadmissible_transport_step",
                        lambda *a, **k: jnp.asarray(True))
    with pytest.raises(Exception, match="inadmissible step"):
        jax.block_until_ready(jax.jit(loss)(0.0, 300.0))
    try:            # the gradient program either raises or is all-NaN
        ge, gd = jax.jit(jax.grad(loss, argnums=(0, 1)))(0.0, 300.0)
        assert np.isnan(float(ge)) and np.isnan(float(gd))
    except Exception as e:                                       # noqa: BLE001
        assert "inadmissible step" in str(e)
    # admissible: huge finite anchor tangents do not overflow into NaN
    x = jnp.ones(3, jnp.float32)
    _, tan = jax.jvp(lambda a: tr._poison(x, jnp.asarray(False), [a]),
                     (jnp.ones(2, jnp.float32),), (jnp.full(2, 2e38, jnp.float32),))
    assert bool(jnp.all(tan == 0.0))


def test_ppm_gradient_is_finite_for_a_dilute_float32_column():
    """Codex r4: the homogeneity fixture scaled to 1e-20 in float32 -- the
    derivative of the scale divisions (stable quotient rule) stays finite
    and equals the flux along q."""
    q = jnp.asarray([[1.0, 2.5e-4, 5e-4]], jnp.float32) * jnp.float32(1e-20)
    F = jnp.asarray([[0.0, 0.0, -0.4, 0.0]], jnp.float32)
    m = jnp.ones((1, 3), jnp.float32)
    f = lambda qq: tr.vertical_tracer_flux(qq, F, m, jnp.float32(1.0), m,  # noqa: E731
                                           tr.ICONTracerConfig())
    val, tan = jax.jvp(f, (q,), (q,))
    assert bool(jnp.all(jnp.isfinite(tan))), tan
    np.testing.assert_allclose(np.asarray(tan), np.asarray(val), rtol=1e-4, atol=1e-30)
    g = jax.grad(lambda qq: jnp.sum(f(qq) * 1e20))(q)
    assert bool(jnp.all(jnp.isfinite(g))), g


def test_strict_predicate_rejects_bad_step_lengths_and_masses(dcmip11):
    """Codex r4: dt <= 0 / non-finite and non-finite air masses are rejected
    by the shared predicate itself; a valid step is not."""
    g, m, fluxes, _, m0 = dcmip11
    prep = fluxes(0.0, scale=0.01)
    cfg = tr.ICONTracerConfig()
    pred = lambda dt, mn: bool(tr.inadmissible_transport_step(  # noqa: E731
        prep, m0, mn, dt, 0.0, g, cfg))
    assert not pred(300.0, m0)
    for dt in (0.0, -300.0, float("nan"), float("inf")):
        assert pred(dt, m0), dt
    assert pred(300.0, m0.at[0, 0].set(jnp.nan))
    assert pred(300.0, m0.at[0, 0].set(jnp.inf))


def test_limiter_width_above_one_is_refused():
    with pytest.raises(ValueError, match="limiter_width"):
        tr.validate_tracer_config(tr.ICONTracerConfig(limiter_width=4.0))


def test_ppm_positivity_bound_is_continuous_through_zero_curvature():
    """Codex r5: q = [0, b, 1], dz = [1, 1, 19997], downward 0.5 through the
    lower face; the bound on the parabola minimum switched which face the
    smooth min counted twice when the curvature crossed zero (flux jump
    1.33e-6 near b = 1.105133e-4).  Now no step of a fine b-scan exceeds
    twice the median step (measured 7.5e-12 vs 7.1e-12)."""
    m = jnp.ones((1, 3))
    dz = jnp.asarray([[1.0, 1.0, 19997.0]])
    F = jnp.asarray([[0.0, 0.0, -0.5, 0.0]])
    f = jax.jit(jax.vmap(lambda b: tr.vertical_tracer_flux(
        jnp.asarray([[0.0, 1.0, 0.0]]) * b + jnp.asarray([[0.0, 0.0, 1.0]]), F, m, 1.0, dz,
        tr.ICONTracerConfig())[0, 2]))
    bs = jnp.linspace(1.105133e-4 * (1 - 1e-3), 1.105133e-4 * (1 + 1e-3), 20001)
    d = np.abs(np.diff(np.asarray(f(bs))))
    assert d.max() <= 2.0 * np.median(d), (d.max(), np.median(d))


def test_ppm_courant_fraction_gradient_finite_for_a_dilute_float32_donor():
    """Codex r5: reverse mode w.r.t. the air mass through the fractional
    Courant divisions stays finite for a float32 donor mass of 1e-20."""
    q = jnp.ones((1, 3), jnp.float32)
    F = jnp.asarray([[0.0, 0.0, -0.5e-20, 0.0]], jnp.float32)
    dz = jnp.ones((1, 3), jnp.float32)

    def loss(m):
        return jnp.sum(tr.vertical_tracer_flux(q, F, m, jnp.float32(1.0), dz,
                                               tr.ICONTracerConfig())) * 1e20
    gm = jax.grad(loss)(jnp.full((1, 3), 1e-20, jnp.float32))
    assert bool(jnp.all(jnp.isfinite(gm))), gm


def test_strict_predicate_rejects_an_overflowing_intermediate_mass(dcmip11):
    """Codex r5: finite endpoints whose Marchuk intermediate mass overflows
    (+inf in one cell; the flux form puts -inf in another) are rejected; the
    predicate also requires the selected intermediate mass to be finite."""
    g, m, fluxes, _, m0 = dcmip11
    prep = fluxes(0.0, scale=0.01)
    big = jnp.finfo(m0.dtype).max
    F = prep.mass_flx_ic.at[0, 1].set(-big).at[0, 2].set(big)
    prep = prep._replace(mass_flx_ic=F)
    m_v, _ = tr.intermediate_airmass(F, m0, m0, 300.0)
    assert not bool(jnp.all(jnp.isfinite(m_v)))
    assert bool(tr.inadmissible_transport_step(prep, m0, m0, 300.0, 1.0, g,
                                               tr.ICONTracerConfig()))


def test_ppm_count_and_fraction_carried_apart_float32():
    """Codex r6: masses [1, 1-e, 1] (e = 2^-24), unit tracer and timestep,
    upward face fluxes [0, 1, 2e, 0] in float32: packing the swept-cell count
    and the fraction into one float rounded the count up and doubled the
    constant tracer; carried apart, the free stream holds."""
    e = np.float32(2.0 ** -24)
    m = jnp.asarray([[1.0, 1.0 - e, 1.0]], jnp.float32)
    F = jnp.asarray([[0.0, 1.0, 2.0 * e, 0.0]], jnp.float32)
    q = jnp.ones((1, 3), jnp.float32)
    qn, _ = _v_update(q, F, m, tr.ICONTracerConfig(), jnp.ones((1, 3), jnp.float32))
    np.testing.assert_allclose(np.asarray(qn), 1.0, rtol=1e-5)


def test_ppm_free_stream_of_a_nearly_drained_layer_float32():
    """Codex r7: float32 masses [1, 67/64, 1], unit tracer and timestep, face
    fluxes [0, 63/128, -(71/128 - 2^-23), 0]: the middle layer keeps 2^-23 of
    air; rebuilding the swept mass as mass * cfrac rounded its tracer to 0
    (free stream lost).  The anchored flux keeps q = 1."""
    m = jnp.asarray([[1.0, 67 / 64, 1.0]], jnp.float32)
    F = jnp.asarray([[0.0, 63 / 128, -(71 / 128 - 2.0 ** -23), 0.0]], jnp.float32)
    q = jnp.ones((1, 3), jnp.float32)
    fl = tr.vertical_tracer_flux(q, F, m, jnp.float32(1.0), jnp.ones((1, 3), jnp.float32),
                                 tr.ICONTracerConfig())
    mn = m + (F[:, 1:] - F[:, :-1])
    assert float(mn[0, 1]) == 2.0 ** -23
    qn = (q * m + (fl[:, 1:] - fl[:, :-1])) / mn
    np.testing.assert_allclose(np.asarray(qn), 1.0, rtol=1e-6)


def test_ppm_tracer_flux_is_anchored_to_the_air_flux_float32():
    """Codex r8: float32 unit tracer, masses [1, 1.25+e, 0.5625+e/2, 0.625+e, 3]
    (e = 2^-23), upward fluxes [0, 2.5, 1.25, 1.25, 1.25, 0]: summing the swept
    donor masses apart from the remainder rounded the second layer's q to -1.
    Anchored to the air flux, the constant tracer is kept exactly."""
    e = 2.0 ** -23
    m = jnp.asarray([[1, 1.25 + e, 0.5625 + e / 2, 0.625 + e, 3]], jnp.float32)
    F = jnp.asarray([[0, 2.5, 1.25, 1.25, 1.25, 0]], jnp.float32)
    q = jnp.ones((1, 5), jnp.float32)
    fl = tr.vertical_tracer_flux(q, F, m, jnp.float32(1.0), jnp.ones((1, 5), jnp.float32),
                                 tr.ICONTracerConfig())
    mn = m + (F[:, 1:] - F[:, :-1])
    assert float(mn.min()) > 0.0
    np.testing.assert_allclose(np.asarray((q * m + (fl[:, 1:] - fl[:, :-1])) / mn), 1.0,
                               rtol=1e-6)


@pytest.mark.parametrize("case", ["nonuniform_drained", "dt_round_trip"])
def test_ppm_tracer_flux_anchor_float32_r9(case):
    """Codex r9: (a) q = [0, 1, 0], masses [1, 1-e, 5], upward [0, 4, 3+4e, 0]
    (e = 2^-24): a rounded swept remainder sent the drained middle layer's q
    to -1/3 (exact: 0); (b) uniform q, masses [1, 3/4+3e, 1], fluxes
    [0, 1/16, -(3/16+e/2), 0], dt = 3: the dt F / dt round trip emptied the
    middle layer's tracer (exact: 1).  Anchored on the fractional donor,
    with the baseline q_int F taken directly, both are exact."""
    e = 2.0 ** -24
    q, m, F, dt, want = {
        "nonuniform_drained": ([0, 1, 0], [1, 1 - e, 5], [0, 4, 3 + 4 * e, 0], 1.0, 0.0),
        "dt_round_trip": ([1, 1, 1], [1, 0.75 + 3 * e, 1], [0, 1 / 16, -(3 / 16 + e / 2), 0],
                          3.0, 1.0)}[case]
    q, m, F = (jnp.asarray([x], jnp.float32) for x in (q, m, F))
    fl = tr.vertical_tracer_flux(q, F, m, jnp.float32(dt), jnp.ones_like(m),
                                 tr.ICONTracerConfig())
    mn = m + dt * (F[:, 1:] - F[:, :-1])
    assert 0.0 < float(mn[0, 1]) < 1e-6
    qn = (q * m + dt * (fl[:, 1:] - fl[:, :-1])) / mn
    np.testing.assert_allclose(float(qn[0, 1]), want, atol=1e-6)


#: codex r6-r10 float32 counterexamples of the vertical PPM flux: (q, air
#: mass, upward face mass flux, dt, expected q_new or None = q kept).  Each
#: leaves a layer with ~1 ulp of air; in float32 arithmetic they gave q_new =
#: 2, 0, -1, -1/3, 0, -8, -3, -1, -0.5.
_E23, _E24 = 2.0 ** -23, 2.0 ** -24
_FP32_CASES = {
    "r6_count_packing": ([1, 1, 1], [1, 1 - _E24, 1], [0, 1, 2 * _E24, 0], 1.0, None),
    "r7_remainder": ([1, 1, 1], [1, 67 / 64, 1], [0, 63 / 128, -(71 / 128 - _E23), 0], 1.0,
                     None),
    "r8_split_sums": ([1] * 5, [1, 1.25 + _E23, 0.5625 + _E23 / 2, 0.625 + _E23, 3],
                      [0, 2.5, 1.25, 1.25, 1.25, 0], 1.0, None),
    "r9_drained_donor": ([0, 1, 0], [1, 1 - _E24, 5], [0, 4, 3 + 4 * _E24, 0], 1.0, 0.0),
    "r9_dt_round_trip": ([1, 1, 1], [1, 0.75 + 3 * _E24, 1],
                         [0, 1 / 16, -(3 / 16 + _E24 / 2), 0], 3.0, None),
    "r10_sweep_up": ([0, 0, 1], [1.25, 1 / 16 + 2.0 ** -27, 2.5], [0, 0.9375, 0.875, 0], 1.0,
                     None),
    "r10_sweep_down": ([1, 0, 0], [2.25, 3 / 8 + 2.0 ** -25, 2.5], [0, -0.5, -0.625, 0], 3.0,
                       None),
    "r10_integer_dt": ([0, 1, 0], [2.25, 3 / 16 + 2.0 ** -26, 1.5], [0, -7 / 16, -0.5, 0], 3.0,
                       0.0),
    "r10_constant": ([3 / 8] * 3, [1, 15 / 4 + 12 * _E23, 1],
                     [0, 1 / 16 + _E23, -11 / 16 - _E23, 0], 5.0, None),
}


@pytest.fixture(scope="module")
def fp32_columns():
    g = create_icon_grid(1)
    return g, tr.lsq_pseudoinverse(g)


@pytest.mark.parametrize("even", [0.0, 1.0])
@pytest.mark.parametrize("case", sorted(_FP32_CASES))
def test_fp32_storage_transport_keeps_drained_layers_r6_to_r10(fp32_columns, case, even):
    """ICON runs tracer transport in double (wp) even in mixed-precision
    builds: with float32 tracer storage the transport works in
    TRANSPORT_DTYPE and casts q back once.  Every codex r6-r10 float32 counterexample, through
    the real step (no horizontal flux), keeps q >= 0, a constant tracer
    exact, and matches the column computed in float64 throughout."""
    from types import SimpleNamespace
    g, pinv = fp32_columns
    q, m, F, dt, want = _FP32_CASES[case]
    nC, nE, nlev = g.n_cells, g.n_edges, len(q)
    f32 = jnp.float32
    col = lambda x: jnp.tile(jnp.asarray([x], f32), (nC, 1))  # noqa: E731
    q32, m32, F32 = col(q), col(m), col(F)
    # the air masses close continuity with the stored fluxes exactly (built in
    # float64 from the float32 values): a float32-rounded final air mass of a
    # drained layer is the dycore's continuity error, not the transport's
    # (r9_dt_round_trip: 3 (dF) rounds, q = 1 -> 1.5; recorded in docs)
    f64 = lambda x: x.astype(jnp.float64)  # noqa: E731
    m64 = f64(m32)
    mn64 = m64 + dt * (f64(F32)[:, 1:] - f64(F32)[:, :-1])
    assert float(mn64.min()) > 0.0 and float(mn64.min()) < 1e-6        # a drained layer
    zero_e = jnp.zeros((nE, nlev), f32)
    prep = nh.ICONPrepAdv(vn_traj=zero_e, mass_flx_me=zero_e, mass_flx_ic=F32)
    met = SimpleNamespace(ddqz_z_full=jnp.ones((nC, nlev), f32))
    step = lambda *a: tr.advect_tracers(  # noqa: E731
        a[0][:, :, None], jax.tree.map(lambda x: x.astype(a[0].dtype), prep), *a[1:3],
        a[0].dtype.type(dt), even, g, met, pinv, tr.ICONTracerConfig())[:, :, 0]
    qn = step(q32, m64, mn64)
    assert qn.dtype == f32
    assert bool(jnp.all(jnp.isfinite(qn))) and float(qn.min()) >= 0.0, qn[0]
    ref = step(f64(q32), m64, mn64)                   # float64 storage, same values
    np.testing.assert_array_equal(np.asarray(qn), np.asarray(ref.astype(f32)))
    if want is None and len(set(q)) == 1:
        np.testing.assert_allclose(np.asarray(qn), q[0], rtol=2e-7)
    if want is not None:
        np.testing.assert_allclose(np.asarray(qn[:, 1]), want, atol=1e-6)


def test_transport_refuses_to_run_without_x64(fp32_columns):
    """The float64 working precision needs JAX x64; without it the transport
    refuses instead of silently running in float32."""
    g, pinv = fp32_columns
    z = jnp.zeros((1, 1, 1))
    with jax.enable_x64(False), pytest.raises(ValueError, match="x64"):
        tr.advect_tracers(z, None, None, None, 1.0, 0.0, g, None, pinv, tr.ICONTracerConfig())


@pytest.mark.parametrize("even", [0.0, 1.0])
def test_drained_layer_below_the_refusal_threshold_fails_the_step(fp32_columns, even):
    """Codex r11 (fp64): q = [0, f32(0.191), 0], masses [1, 1.0000965595245361, 5],
    upward fluxes [0, 1, 0.016188746318221092, 0], dt = 1.016553282737732 leave
    the middle layer 2^-52 of air; the PPM flux (icon4py's formula) cancels to
    q = -0.125 there.  Below DRAINED_LAYER_RTOL of the column mean the step is
    refused (error + poisoned output and gradient), not computed."""
    from types import SimpleNamespace
    g, pinv = fp32_columns
    nC, nE = g.n_cells, g.n_edges
    col = lambda x: jnp.tile(jnp.asarray([x], jnp.float64), (nC, 1))  # noqa: E731
    q = col([0.0, float(np.float32(0.191)), 0.0])
    m, F = col([1.0, 1.0000965595245361, 5.0]), col([0.0, 1.0, 0.016188746318221092, 0.0])
    dt = 1.016553282737732
    mn = m + dt * (F[:, 1:] - F[:, :-1])
    assert float(mn[0, 1]) == 2.0 ** -52
    zero_e = jnp.zeros((nE, 3))
    prep = nh.ICONPrepAdv(vn_traj=zero_e, mass_flx_me=zero_e, mass_flx_ic=F)
    met = SimpleNamespace(ddqz_z_full=jnp.ones((nC, 3)))
    cfg = tr.ICONTracerConfig()
    assert bool(tr.inadmissible_transport_step(prep, m, mn, dt, even, g, cfg))
    # just above the threshold the same column is admissible
    lift = tr.DRAINED_LAYER_RTOL * float(jnp.mean(m[0])) * 2.0
    m_ok = m.at[:, 1].add(lift)
    assert not bool(tr.inadmissible_transport_step(prep, m_ok, m_ok + dt * (
        F[:, 1:] - F[:, :-1]), dt, even, g, cfg))
    step = lambda qq: tr.advect_tracers(qq, prep, m, mn, dt, even, g, met, pinv, cfg)  # noqa: E731
    with pytest.raises(Exception, match="inadmissible step"):
        jax.block_until_ready(step(q[:, :, None]))
    try:            # the gradient program either raises or is all-NaN
        gq = jax.jit(jax.grad(lambda qq: jnp.sum(step(qq))))(q[:, :, None])
        assert bool(jnp.all(jnp.isnan(gq)))
    except Exception as e:                                       # noqa: BLE001
        assert "inadmissible step" in str(e)


@pytest.mark.parametrize("field", ["vn_traj", "mass_flx_me", "mass_flx_ic"])
def test_strict_predicate_rejects_nonfinite_transport_fluxes(dcmip11, field):
    """Codex r11: a NaN horizontal mass flux made the outflow comparison false
    and left the guard off; non-finite trajectory winds and mass fluxes are
    now rejected by the shared predicate."""
    g, m, fluxes, _, m0 = dcmip11
    prep = fluxes(0.0, scale=0.01)
    cfg = tr.ICONTracerConfig()
    assert not bool(tr.inadmissible_transport_step(prep, m0, m0, 300.0, 0.0, g, cfg))
    bad = prep._replace(**{field: getattr(prep, field).at[3, 2].set(jnp.nan)})
    assert bool(tr.inadmissible_transport_step(bad, m0, m0, 300.0, 0.0, g, cfg))


def _flat_prep(g, F):
    zero_e = jnp.zeros((g.n_edges, F.shape[1] - 1), F.dtype)
    return nh.ICONPrepAdv(vn_traj=zero_e, mass_flx_me=zero_e, mass_flx_ic=F)


def test_drained_selected_intermediate_alone_fails_only_its_order(fp32_columns):
    """Codex r12 MEDIUM: start-of-step and final air masses healthy, the
    vertical-first intermediate of one layer 1e-14 of the column mean (below
    DRAINED_LAYER_RTOL), the horizontal-first one healthy: only the
    vertical-first order is refused, by the intermediate-mass floor alone."""
    g, _ = fp32_columns
    t = 1e-14
    a = (1.0 - t) / 3.0
    F1 = -(1.0 - t)
    F = jnp.tile(jnp.asarray([[0.0, F1, F1 + a, F1 + 2 * a, 0.0]]), (g.n_cells, 1))
    m = jnp.ones((g.n_cells, 4))
    cfg = tr.ICONTracerConfig()
    m_v, m_h = tr.intermediate_airmass(F, m, m, 1.0)
    assert 0.0 < float(m_v[0, 0]) < tr.DRAINED_LAYER_RTOL and float(m_h.min()) > 0.5
    assert bool(tr.inadmissible_transport_step(_flat_prep(g, F), m, m, 1.0, 1.0, g, cfg))
    assert not bool(tr.inadmissible_transport_step(_flat_prep(g, F), m, m, 1.0, 0.0, g, cfg))


def test_drained_start_of_step_layer_fails_the_step(fp32_columns):
    """Inkling advisory (vote r13 A/A/A): a start-of-step layer below the floor
    (a divisor of the PPM Courant fractions) is refused even when the selected
    intermediate and final air masses are healthy."""
    g, _ = fp32_columns
    t = 1e-16
    F = jnp.tile(jnp.asarray([[0.0, -0.5, 0.5, 0.0]]), (g.n_cells, 1))
    m = jnp.tile(jnp.asarray([[1.0, t, 1.0]]), (g.n_cells, 1))
    m_v, _ = tr.intermediate_airmass(F, m, m, 1.0)
    assert float(m_v.min()) > 0.4
    assert bool(tr.inadmissible_transport_step(_flat_prep(g, F), m, m_v, 1.0, 1.0, g,
                                               tr.ICONTracerConfig()))


#: float64 replays of codex r11 / r12 (the r12 one above the refusal floor)
_FP64_CASES = {
    "r11": ([0.0, float(np.float32(0.191)), 0.0], [1, 1.0000965595245361, 5],
            [0, 1, 0.016188746318221092, 0], 1.016553282737732),
    "r12": ([0.0, float(np.float32(0.191)), 0.0], [1, 1.0000965595245361, 5],
            [0, 1, 0.01618874632549705, 0], 1.016553282737732),
}


@pytest.mark.parametrize("width", [0.0, 1e-3])
@pytest.mark.parametrize("case", sorted(_FP32_CASES) + sorted(_FP64_CASES))
def test_positive_definite_limiter_keeps_q_nonnegative_r6_to_r12(case, width):
    """ICON's vflx_limiter_pd (itype_vlimit = 3; shared core limiter) on the
    PPM flux: every r6-r12 counterexample keeps q >= 0 in float64 (r11 /
    r12: -0.125 / -3.75e-6 without it); tracer mass conserved."""
    if case in _FP64_CASES:
        q, m, F, dt = _FP64_CASES[case]
    else:
        q, m, F, dt, _ = _FP32_CASES[case]
        q, m, F = ([float(np.float32(x)) for x in v] for v in (q, m, F))
    q, m, F = (jnp.asarray([x], jnp.float64) for x in (q, m, F))
    mn = m + dt * (F[:, 1:] - F[:, :-1])
    cfg = tr.ICONTracerConfig(positive_definite_limiter=True, limiter_width=width,
                              upwind_width=width)
    qn = tr.vertical_step(q, F, m, mn, dt, jnp.ones_like(m), cfg)
    assert float(qn.min()) >= 0.0, qn
    np.testing.assert_allclose(float(jnp.sum(qn * mn)), float(jnp.sum(q * m)), rtol=1e-14)


@pytest.mark.parametrize("even", [0.0, 1.0])
@pytest.mark.parametrize("case", sorted(_FP32_CASES))
def test_positive_definite_limiter_fp32_storage_both_orders(fp32_columns, case, even):
    """Same, through the real step with float32 tracer storage, both orders."""
    from types import SimpleNamespace
    g, pinv = fp32_columns
    q, m, F, dt, _ = _FP32_CASES[case]
    nC, nlev = g.n_cells, len(q)
    col = lambda x, d: jnp.tile(jnp.asarray([x], d), (nC, 1))  # noqa: E731
    q32, F32 = col(q, jnp.float32), col(F, jnp.float32)
    m64 = col(m, jnp.float32).astype(jnp.float64)
    mn64 = m64 + dt * (F32.astype(jnp.float64)[:, 1:] - F32.astype(jnp.float64)[:, :-1])
    met = SimpleNamespace(ddqz_z_full=jnp.ones((nC, nlev), jnp.float32))
    qn = tr.advect_tracers(q32[:, :, None], _flat_prep(g, F32), m64, mn64, jnp.float32(dt),
                           even, g, met, pinv,
                           tr.ICONTracerConfig(positive_definite_limiter=True))[:, :, 0]
    assert qn.dtype == jnp.float32 and float(qn.min()) >= 0.0, qn[0]


#: measured 2026-12-13 (float64; ICON's exact min)
_R8_PD_MIN = 0.6428571769169399


def test_positive_definite_limiter_recorded_free_stream_loss_above_courant_one():
    """KNOWN DIFFERENCE (shared with ICON's vflx_limiter_pd): the limiter
    compares a layer's outflow with its content only, so in a multi-cell sweep
    (|Courant| > 1) it throttles a uniform tracer (r8: q = 1 -> recorded
    minimum below).  Off by default (ICON itype_vlimit = 1; vote r13 A/A/A)."""
    q, m, F, dt, _ = _FP32_CASES["r8_split_sums"]
    q, m, F = (jnp.asarray([x], jnp.float64) for x in (q, m, F))
    mn = m + dt * (F[:, 1:] - F[:, :-1])
    qn = tr.vertical_step(q, F, m, mn, dt, jnp.ones_like(m),
                          tr.ICONTracerConfig(positive_definite_limiter=True))
    np.testing.assert_allclose(float(qn.min()), _R8_PD_MIN, rtol=1e-6, atol=1e-12)
    off = tr.vertical_step(q, F, m, mn, dt, jnp.ones_like(m), tr.ICONTracerConfig())
    np.testing.assert_allclose(np.asarray(off), 1.0, rtol=1e-12)


def test_icon_vertical_transport_calls_the_shared_limiter(monkeypatch):
    from legoesm.core import positive_definite as pd
    calls = []
    real = pd.limit_column_fluxes
    monkeypatch.setattr(pd, "limit_column_fluxes",
                        lambda *a, **k: calls.append(1) or real(*a, **k))
    q = jnp.asarray([[0.0, 1.0, 0.0]])
    m, F = jnp.ones((1, 3)), jnp.asarray([[0.0, 0.5, -0.4, 0.0]])
    mn = m + (F[:, 1:] - F[:, :-1])
    tr.vertical_step(q, F, m, mn, 1.0, m, tr.ICONTracerConfig())
    assert not calls                                            # off by default
    tr.vertical_step(q, F, m, mn, 1.0, m, tr.ICONTracerConfig(positive_definite_limiter=True))
    assert calls


@pytest.mark.parametrize("even", [0.0, 1.0])
def test_positive_definite_limiter_r12_through_the_full_step_fp64(fp32_columns, even):
    """The r12 column (7.4e-12 of air left, above the refusal floor) through
    the real step in both Marchuk orders, float64 storage, limiter on:
    q >= 0 (-3.75e-6 without it); r11 (2^-52 of air) is refused by design."""
    from types import SimpleNamespace
    g, pinv = fp32_columns
    q, m, F, dt = _FP64_CASES["r12"]
    nC = g.n_cells
    col = lambda x: jnp.tile(jnp.asarray([x], jnp.float64), (nC, 1))  # noqa: E731
    q, m, F = col(q), col(m), col(F)
    mn = m + dt * (F[:, 1:] - F[:, :-1])
    met = SimpleNamespace(ddqz_z_full=jnp.ones((nC, 3)))
    step = lambda pdl: tr.advect_tracers(  # noqa: E731
        q[:, :, None], _flat_prep(g, F), m, mn, dt, even, g, met, pinv,
        tr.ICONTracerConfig(positive_definite_limiter=pdl))[:, :, 0]
    assert float(step(False).min()) < -1e-6
    assert float(step(True).min()) >= 0.0


@pytest.mark.parametrize("even", [0.0, 1.0])
def test_positive_definite_limiter_leaves_a_non_overdrawing_drained_layer_exact(
        fp32_columns, even):
    """Codex r13 HIGH: unit q and air, fluxes [0, 0.5, -0.5 + 2^-38, 0] (both
    face Courant numbers < 0.5, the middle layer keeps 3.6e-12 of air): a
    smoothed min(1, .) shrank r below 1 and left q = 3.4e7 there; ICON's
    exact min leaves r = 1 and q = 1."""
    from types import SimpleNamespace
    g, pinv = fp32_columns
    nC = g.n_cells
    F = jnp.tile(jnp.asarray([[0.0, 0.5, -0.5 + 2.0 ** -38, 0.0]]), (nC, 1))
    m = jnp.ones((nC, 3))
    mn = m + (F[:, 1:] - F[:, :-1])
    met = SimpleNamespace(ddqz_z_full=jnp.ones((nC, 3)))
    qn = tr.advect_tracers(jnp.ones((nC, 3, 1)), _flat_prep(g, F), m, mn, 1.0, even, g, met,
                           pinv, tr.ICONTracerConfig(positive_definite_limiter=True))
    np.testing.assert_allclose(np.asarray(qn), 1.0, rtol=1e-12)
