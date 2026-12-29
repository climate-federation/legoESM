"""Conservation, autodiff and refusal controls for the opt-in prototype."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe
from legoesm.core.field import Field
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.grids.gaussian import sh_synthesis_3d, hyperdiff_coeff_for_efold
from scripts.bench import bench_dycores_era5_3h as bench


@pytest.fixture(autouse=True)
def precision():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(previous)


def setup():
    grid, coord = create_gaussian_grid(5), bench.levels(jnp.float64)
    q = jnp.full((grid.n_lat, grid.n_lon, coord.n_levels), .001)
    state = pe.isothermal_rest_state_spectral(grid, coord, perturbation_amplitude=.1,
                                               tracers={bench.TRACER: Field(q, name=bench.TRACER)})
    config = pe.SpectralPEConfig(hyperdiff_coeff=0., energy_fixer=True,
                                fix_mass=True, anchor_mass_to_initial=True,
                                sponge_del2_nu_top_m2s=154666.66666666666)
    return pe.SpectralPrimitiveEquationModel(grid, coord, config), state


def test_full_step_closes_budgets_and_preserves_uniform_tracer_and_terrain():
    model, state = setup()
    area = np.asarray(model.grid.grid_area).ravel()
    def totals(s): return bench.budgets(bench.cell_fields('spectral_h', s, model.grid, model.sigma_coord), area)
    before = totals(state)
    after_state = model.step_hybrid_implicit(state, 300.)
    after = totals(after_state)
    for key in before:
        assert abs(after[key]/before[key]-1.) < 2.e-14
    np.testing.assert_array_equal(after_state.phis_hat.data, state.phis_hat.data)
    np.testing.assert_allclose(after_state.tracers[bench.TRACER].data, .001, atol=2.e-17, rtol=0.)
    # The unprojected physical RHS is not assumed to close the selected
    # energy functional. Deliberately altering pressure/tracer/T must be
    # repaired, so a no-op projection cannot pass this control.
    bad = after_state._replace(T_hat=after_state.T_hat.replace(data=after_state.T_hat.data*1.001),
        lnps_hat=after_state.lnps_hat.replace(data=after_state.lnps_hat.data*1.00001),
        tracers={bench.TRACER: after_state.tracers[bench.TRACER].replace(
            data=after_state.tracers[bench.TRACER].data*1.01)})
    assert abs(totals(bad)['energy']/before['energy']-1.) > 1.e-4
    repaired = totals(model._hybrid_project(state, bad))
    for key in before: assert abs(repaired[key]/before[key]-1.) < 2.e-14


def test_grad_and_dt_refresh():
    model, state = setup()
    model.step_hybrid_implicit(state, 300.).T_hat.data.block_until_ready()
    warm_jit = jax.jit(lambda s: model.step_hybrid_implicit(s, 300.))(state)
    assert np.isfinite(warm_jit.T_hat.data).all()
    def loss(amplitude):
        perturbed = state._replace(T_hat=state.T_hat.replace(data=state.T_hat.data.at[1, 0].add(amplitude)))
        return jnp.real(model.step_hybrid_implicit(perturbed, 300.).T_hat.data[1, 0])
    derivative = jax.grad(loss)(jnp.asarray(.01))
    assert np.isfinite(derivative) and abs(float(derivative)) > .1
    changed = model.step_hybrid_implicit(state, 150.)
    fresh, _ = setup()
    expected = fresh.step_hybrid_implicit(state, 150.)
    for a,b in zip(jax.tree.leaves(changed), jax.tree.leaves(expected)):
        np.testing.assert_allclose(a, b, atol=1.e-14, rtol=1.e-13)


def test_refuses_unaccounted_energy_and_positive_mass_destruction():
    model, state = setup()
    model.config = model.config._replace(energy_fixer=False)
    with pytest.raises(ValueError, match='energy_fixer=True'):
        model.step_hybrid_implicit(state, 300.)
    model.config = model.config._replace(energy_fixer=True)
    lost = state._replace(tracers={bench.TRACER: state.tracers[bench.TRACER].replace(
        data=jnp.zeros_like(state.tracers[bench.TRACER].data))})
    assert not np.isfinite(model._hybrid_project(state, lost).tracers[bench.TRACER].data).all()


def test_mixed_precision_refusal_and_initial_anchor():
    model, state = setup()
    mixed = state._replace(tracers={bench.TRACER: state.tracers[bench.TRACER].replace(
        data=state.tracers[bench.TRACER].data.astype(jnp.float32))})
    with pytest.raises(ValueError, match='fp64 state'):
        model.step_hybrid_implicit(mixed, 300.)
    model.step_hybrid_implicit(state, 300.).T_hat.data.block_until_ready()
    target = float(model.compute_mass(state))
    changed = state._replace(lnps_hat=state.lnps_hat.replace(
        data=state.lnps_hat.data.at[0].add(.001)))
    assert abs(float(model.compute_mass(changed))/target-1.) > 1.e-4
    result = model.step_hybrid_implicit(changed, 300.)
    assert abs(float(model.compute_mass(result))/target-1.) < 2.e-14


def test_cold_outer_trace_refuses_without_leaking_cache():
    model, state = setup()
    with pytest.raises(ValueError, match='initialize.*eagerly'):
        jax.jit(lambda s: model.step_hybrid_implicit(s, 300.))(state)
    assert not hasattr(model, '_hybrid_gravity_operator')


def test_passive_diffusion_uses_the_same_resolved_eigenvalue():
    model, _ = setup()
    grid, coord = model.grid, model.sigma_coord
    model.config = model.config._replace(
        hyperdiff_coeff=hyperdiff_coeff_for_efold(grid, 1800.))
    coeff = (((grid.ls == grid.n_max) & (grid.ms == 1))[:, None]
             * jnp.ones((grid.n_sh, coord.n_levels), dtype=jnp.complex128)*.0001)
    anomaly = sh_synthesis_3d(grid, coeff)
    state = pe.isothermal_rest_state_spectral(grid, coord, perturbation_amplitude=0.,
        tracers={bench.TRACER: Field(.001+anomaly, name=bench.TRACER)})
    actual = jax.jit(model.hybrid_implicit_tendency)(state).tracers[bench.TRACER].data
    assert float(jnp.max(jnp.abs(actual))) > 1.e-8
    np.testing.assert_allclose(actual, -anomaly/1800., atol=2.e-18, rtol=2.e-11)


def test_reference_cancellation_also_holds_for_projected_ode():
    model, _ = setup()
    grid, coord = model.grid, model.sigma_coord
    # Rotation belongs to the explicit residual, not the gravity-wave block.
    grid = create_gaussian_grid(5, omega=0.)
    model = pe.SpectralPrimitiveEquationModel(grid, coord, model.config)
    reference = pe.isothermal_rest_state_spectral(grid, coord, perturbation_amplitude=0.)
    model.step_hybrid_implicit(reference, 300.).T_hat.data.block_until_ready()
    mode = (grid.ls > 0)*(1.+.2j*(grid.ms != 0))
    tangent = jax.tree.map(jnp.zeros_like, reference)
    tangent = tangent._replace(
        div_hat=tangent.div_hat.replace(data=mode[:, None]*jnp.ones((grid.n_sh, coord.n_levels))*1.e-6),
        T_hat=tangent.T_hat.replace(data=mode[:, None]*jnp.ones((grid.n_sh, coord.n_levels))),
        lnps_hat=tangent.lnps_hat.replace(data=mode*1.e-3))
    _, actual = jax.jvp(model.hybrid_implicit_tendency, (reference,), (tangent,))
    predicted = model._hybrid_gravity_operator.apply(tangent)
    for name in ['div_hat', 'T_hat', 'lnps_hat', 'vor_hat']:
        a, b = [getattr(s, name).data for s in (actual, predicted)]
        scale = max(float(jnp.max(jnp.abs(a))), 1.e-10)
        assert float(jnp.max(jnp.abs(a-b)))/scale < 5.e-9


def test_nonlinear_tracer_tendency_stays_in_spectral_range():
    model, state = setup()
    grid, coord = model.grid, model.sigma_coord
    model.config = model.config._replace(sponge_del2_nu_top_m2s=0.)
    qhat = (((grid.ls == 5) & (grid.ms == 1))[:, None]
            * jnp.linspace(.5, 1.5, coord.n_levels)[None, :]*.0001)
    q = .001+sh_synthesis_3d(grid, qhat)
    vor = (((grid.ls == 4) & (grid.ms == 1))[:, None]
           * jnp.ones((grid.n_sh, coord.n_levels), dtype=jnp.complex128)*1.e-5)
    div = (((grid.ls == 4) & (grid.ms == 2))[:, None]
           * jnp.linspace(-1., 1., coord.n_levels)[None, :]*3.e-6).astype(jnp.complex128)
    state = state._replace(vor_hat=state.vor_hat.replace(data=vor),
        div_hat=state.div_hat.replace(data=div),
        tracers={bench.TRACER: state.tracers[bench.TRACER].replace(data=q)})
    from legoesm.grids.gaussian import sh_analysis_3d
    assert float(jnp.linalg.norm(q-sh_synthesis_3d(grid, sh_analysis_3d(grid, q))))/float(jnp.linalg.norm(q)) < 5.e-13
    raw = pe.spectral_pe_tendencies(state, grid, coord, model.config).tracers[bench.TRACER].data
    raw_tail = float(jnp.linalg.norm(raw-sh_synthesis_3d(grid, sh_analysis_3d(grid, raw))))/float(jnp.linalg.norm(raw))
    assert float(jnp.min(q)) > 0.
    assert raw_tail > .01, 'the nonlinear unresolved-forcing control must be material'
    dq = jax.jit(model.hybrid_implicit_tendency)(state).tracers[bench.TRACER].data
    projected = sh_synthesis_3d(grid, sh_analysis_3d(grid, dq))
    norm = float(jnp.linalg.norm(dq))
    tail = float(jnp.linalg.norm(dq-projected))/norm
    print('nonlinear tracer unresolved fraction', tail, flush=True)
    assert norm > 1.e-10
    assert tail < 5.e-12


def test_step_prepares_unresolved_passive_tracer_without_losing_mass():
    model, _ = setup()
    grid, coord = model.grid, model.sigma_coord
    q = .001+.0001*jnp.cos(7*grid.lon2d)*jnp.cos(grid.lat2d)**7
    q = jnp.broadcast_to(q[..., None], (grid.n_lat, grid.n_lon, coord.n_levels))
    state = pe.isothermal_rest_state_spectral(grid, coord, perturbation_amplitude=0.,
        tracers={bench.TRACER: Field(q, name=bench.TRACER)})
    after = model.step_hybrid_implicit(state, 300.)
    # m=7 is outside T5; the accepted tracer representation must remove it.
    q_after = after.tracers[bench.TRACER].data
    print('unresolved tracer remaining range', float(jnp.max(q_after)-jnp.min(q_after)), flush=True)
    np.testing.assert_allclose(q_after, .001, atol=2.e-15, rtol=0.)
    area = np.asarray(grid.grid_area).ravel()
    def totals(s): return bench.budgets(bench.cell_fields('spectral_h', s, grid, coord), area)
    assert abs(totals(after)['vapour_mass']/totals(state)['vapour_mass']-1.) < 2.e-14


def test_flat_unforced_axial_angular_momentum_closes():
    """Strict regression: currently RED; this blocks production acceptance."""
    from legoesm.diagnostics.angular_momentum import aam_column_from_layer_mass
    model, state = setup()
    model.config = model.config._replace(sponge_tau=0., sponge_del2_nu_top_m2s=0.)
    grid, coord = model.grid, model.sigma_coord
    low = ((grid.ls == 2)&(grid.ms == 1)).astype(jnp.complex128)
    zonal = ((grid.ls == 1)&(grid.ms == 0)).astype(jnp.complex128)
    state = pe.isothermal_rest_state_spectral(grid, coord, perturbation_amplitude=0.,
        tracers=state.tracers)
    state = state._replace(T_hat=state.T_hat.replace(data=state.T_hat.data+low[:, None]),
        lnps_hat=state.lnps_hat.replace(data=state.lnps_hat.data+.001*low),
        div_hat=state.div_hat.replace(data=state.div_hat.data+low[:, None]*1.e-6),
        vor_hat=state.vor_hat.replace(data=state.vor_hat.data+zonal[:, None]*1.e-5))
    def aam(s):
        f = pe.spectral_pe_to_grid(s, grid, coord)
        return float(jnp.sum(aam_column_from_layer_mass(f['u'],
            coord.layer_thickness_dp(f['p_s']), grid.grid_lat, grid.grid_area, grid.radius)))
    before = aam(state)
    after = aam(model.step_hybrid_implicit(state, 300.))
    assert abs(after/before-1.) < 5.e-13


@pytest.mark.parametrize('change', [dict(semi_implicit=True), dict(implicit_hyperdiff=True),
    dict(spectral_filter_strength=.1), dict(dealiasing_fraction=.9)])
def test_refuses_unsupported_filter_and_integrator_options(change):
    model, state = setup()
    model.config = model.config._replace(**change)
    with pytest.raises(ValueError, match='explicit diffusion and the full spectral band'):
        model.step_hybrid_implicit(state, 300.)


def test_refuses_active_water():
    model, state = setup()
    state = state._replace(tracers={'q_v': state.tracers[bench.TRACER]})
    with pytest.raises(ValueError, match='dry air and passive tracers'):
        model.step_hybrid_implicit(state, 300.)


def test_resolved_tracer_against_small_grid_explicit_control():
    """The omitted forcing projection fails this comparison with legacy filtering."""
    from legoesm.grids.gaussian import sh_analysis_3d
    model, state = setup()
    grid, coord = model.grid, model.sigma_coord
    model.config = model.config._replace(time_integrator='ssp_rk54',
        sponge_del2_nu_top_m2s=0., hyperdiff_coeff=hyperdiff_coeff_for_efold(grid, 1800.))
    qhat = (((grid.ls == 5)&(grid.ms == 1))[:, None]
            * jnp.linspace(.5, 1.5, coord.n_levels)[None, :]*.0001)
    state = state._replace(tracers={bench.TRACER: state.tracers[bench.TRACER].replace(
        data=.001+sh_synthesis_3d(grid, qhat))},
        vor_hat=state.vor_hat.replace(data=((grid.ls == 4)&(grid.ms == 1))[:, None]
            * jnp.ones((grid.n_sh, coord.n_levels), jnp.complex128)*1.e-5),
        div_hat=state.div_hat.replace(data=(((grid.ls == 4)&(grid.ms == 2))[:, None]
            * jnp.linspace(-1., 1., coord.n_levels)[None, :]*3.e-6).astype(jnp.complex128)))
    implicit = model.step_hybrid_implicit(state, 300.)
    explicit = state
    for _ in range(5): explicit = model.step(explicit, 60.)
    tails = []
    for result in (explicit, implicit):
        q = result.tracers[bench.TRACER].data
        assert float(jnp.min(q)) > 0.
        tail = q-sh_synthesis_3d(grid, sh_analysis_3d(grid, q))
        tails.append(float(jnp.linalg.norm(tail)/jnp.linalg.norm(q)))
    print('explicit60/implicit300 tracer unresolved fractions', tails, flush=True)
    assert max(tails) < 5.e-12
