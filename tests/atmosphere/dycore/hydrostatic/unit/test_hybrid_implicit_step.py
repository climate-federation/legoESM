"""Conservation, autodiff and refusal controls for the opt-in prototype."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe
from legoesm.timestepping.ssp_rk54 import ssp_rk54_step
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


def setup(resolution=5):
    grid, coord = create_gaussian_grid(resolution), bench.levels(jnp.float64)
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
    repaired = totals(model._hybrid_project(state, bad, dt=300.))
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
    assert not np.isfinite(model._hybrid_project(state, lost, dt=300.).tracers[bench.TRACER].data).all()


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


def test_reference_cancellation_of_physical_stage_tendency():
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
    """Flat T21 products are resolved; axial AAM must close."""
    from legoesm.diagnostics.angular_momentum import aam_column_from_layer_mass
    model, state = setup(21)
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


def test_rotation_is_barotropic_solid_body_and_repairs_aam():
    model, state = setup(21)
    grid, coord = model.grid, model.sigma_coord
    mode = ((grid.ls == 1)&(grid.ms == 0)).astype(jnp.complex128)[:, None]
    u, v = pe.uv_from_vordiv_3d(grid, mode, jnp.zeros_like(mode))
    ratio = u[..., 0]/grid.cos_lat[:, None]**2
    np.testing.assert_allclose(ratio, jnp.mean(ratio), rtol=2.e-13)
    np.testing.assert_array_equal(v, jnp.zeros_like(v))
    bad = state._replace(vor_hat=state.vor_hat.replace(data=state.vor_hat.data+mode*1.e-6))
    a0,_ = model._hybrid_aam_torque(state)
    ab,_ = model._hybrid_aam_torque(bad)
    assert abs(float(ab/a0-1)) > 1.e-3
    restored = model._hybrid_restore_aam(state, bad, 300.)
    ar,_ = model._hybrid_aam_torque(restored)
    assert abs(float(ar/a0-1)) < 5.e-15
    delta = restored.vor_hat.data-bad.vor_hat.data
    np.testing.assert_allclose(delta, -mode*jnp.ones((1,coord.n_levels))*1.e-6, rtol=1.e-12, atol=1.e-20)


def test_mountain_torque_budget_and_planted_omissions(monkeypatch):
    model, state = setup(21)
    model.config = model.config._replace(sponge_del2_nu_top_m2s=0.)
    grid = model.grid
    terrain = ((grid.ls == 2)&(grid.ms == 1)).astype(jnp.complex128)
    state = state._replace(phis_hat=state.phis_hat.replace(data=terrain*1.e4),
        lnps_hat=state.lnps_hat.replace(data=state.lnps_hat.data+1j*terrain*.001))
    a0, t0 = model._hybrid_aam_torque(state)
    after = model.step_hybrid_implicit(state, 300.)
    with pytest.raises(TypeError, match='dt'):
        model._hybrid_project(state, after)
    a1, t1 = model._hybrid_aam_torque(after)
    expected = 300.*(t0+t1)/2.
    assert abs(float(expected/a0))>1.e-8, 'mountain torque must be material'
    assert abs(float((a1-a0-expected)/a0))<5.e-15
    # The independent FFT longitude derivative checks torque sign and normalization.
    phi = pe.sh_synthesis(grid,state.phis_hat.data)
    wave = jnp.fft.rfft(phi,axis=1)
    slope = jnp.fft.irfft(1j*jnp.arange(wave.shape[1])*wave,n=grid.n_lon,axis=1)
    ps = jnp.exp(pe.sh_synthesis(grid,state.lnps_hat.data))
    independent = -jnp.sum(ps*slope*grid.grid_area)/model.config.g
    np.testing.assert_allclose(t0,independent,rtol=5.e-13)
    no_torque = model._hybrid_project(state,after,dt=0.)
    an,_=model._hybrid_aam_torque(no_torque)
    assert abs(float((an-a0-expected)/a0))>1.e-8
    # Omitting the rotation leaves the same strict budget assertion violated.
    monkeypatch.setattr(model,'_hybrid_restore_aam',lambda pre,post,dt:post)
    wrong = model._hybrid_project(state,state,dt=300.)
    aw,tw=model._hybrid_aam_torque(wrong)
    assert abs(float((aw-a0-300.*(t0+tw)/2.)/a0))>1.e-8


@pytest.mark.slow
def test_small_grid_order_short_explicit_reference_and_five_day_stability():
    previous=get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        grid,coord=create_gaussian_grid(42),bench.levels(jnp.float64)
        model=pe.SpectralPrimitiveEquationModel(grid,coord,pe.SpectralPEConfig(
            hyperdiff_coeff=0.,sponge_tau=0.,sponge_del2_nu_top_m2s=0.,
            energy_fixer=True,fix_mass=True,anchor_mass_to_initial=True))
        q=.001*(1+.1*jnp.cos(grid.lat2d)*jnp.cos(grid.lon2d))[...,None]
        q=jnp.broadcast_to(q,(grid.n_lat,grid.n_lon,coord.n_levels))
        state=pe.isothermal_rest_state_spectral(grid,coord,perturbation_amplitude=0.,
            tracers={bench.TRACER:Field(q,name=bench.TRACER)})
        low=((grid.ls==3)&(grid.ms==1)).astype(jnp.complex128)
        state=state._replace(T_hat=state.T_hat.replace(data=state.T_hat.data+low[:,None]),
            div_hat=state.div_hat.replace(data=state.div_hat.data+low[:,None]*1.e-6),
            vor_hat=state.vor_hat.replace(data=state.vor_hat.data+low[:,None]*2.e-6),
            lnps_hat=state.lnps_hat.replace(data=state.lnps_hat.data+low*.001))
        state=model.prepare_hybrid_tracers(state)
        model.step_hybrid_implicit(state,300.).T_hat.data.block_until_ready()
        def integrate(dt,count,initial=state):
            model.step_hybrid_implicit(initial,dt).T_hat.data.block_until_ready()
            return jax.jit(lambda s:jax.lax.fori_loop(0,count,
                lambda _,x:model.step_hybrid_implicit(x,dt),s))(initial)
        def error(a,b):
            af,bf=[bench.cell_fields('spectral_h',s,grid,coord) for s in (a,b)]
            return np.sqrt(sum(np.mean(((af[k]-bf[k])/scale)**2)
                for k,scale in {'u':1.,'v':1.,'T':1.,'ps':100.,'q':.001}.items()))
        runs=[integrate(dt,round(1200/dt)) for dt in [300.,150.,75.,37.5]]
        differences=np.asarray([error(a,b) for a,b in zip(runs[:-1],runs[1:])])
        assert min(np.log2(differences[:-1]/differences[1:]))>1.8
        explicit=jax.jit(lambda s:model._hybrid_project(s,
            ssp_rk54_step(s,model.hybrid_implicit_tendency,10.), dt=10.))
        ref=state
        for _ in range(120):ref=explicit(ref)
        assert error(runs[-1],ref)<error(runs[0],ref)/16
        # Exercise the stiff resolved wave, not a step the explicit core accepts.
        high=((grid.ls==42)&(grid.ms==42))[:,None]*.001
        stable=state._replace(T_hat=state.T_hat.replace(data=state.T_hat.data+high))
        op=model._hybrid_gravity_operator
        speed2=np.linalg.eigvals(-(np.asarray(op.H)@np.asarray(op.A)+np.outer(op.c,op.b))).real.max()
        omega=np.sqrt(speed2*42*43/grid.radius**2)
        assert 7200.*omega>5*3.278355597642481
        final=integrate(7200.,60,stable)
        fields=bench.cell_fields('spectral_h',final,grid,coord)
        assert all(np.isfinite(v).all() for v in fields.values())
        assert fields['T'].min()>0 and fields['T'].max()<600
        assert fields['q'].min()>=0 and fields['q'].max()<.01
        assert np.hypot(fields['u'],fields['v']).max()<100
        assert float(jnp.min(coord.layer_thickness_dp(jnp.asarray(fields['ps']))))>0
        area=np.asarray(grid.grid_area).ravel()
        before=bench.budgets(bench.cell_fields('spectral_h',stable,grid,coord),area)
        after=bench.budgets(fields,area)
        for k in before:assert abs(after[k]/before[k]-1)<5.e-13
        a0,_=model._hybrid_aam_torque(stable)
        a1,_=model._hybrid_aam_torque(final)
        assert abs(float(a1/a0-1))<5.e-13
    finally:
        set_policy(previous)
