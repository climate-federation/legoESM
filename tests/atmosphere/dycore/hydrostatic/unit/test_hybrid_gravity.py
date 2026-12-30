"""Reference cancellation and real grouped Schur solve at campaign levels."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe
from legoesm.atmosphere.dynamics.gcm.hybrid_gravity import build_hybrid_gravity_operator
from legoesm.core.precision import PrecisionPolicy, set_policy, get_policy
from legoesm.grids.gaussian import create_gaussian_grid
from scripts.bench.bench_dycores_era5_3h import levels


@pytest.fixture(autouse=True)
def precision():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(previous)


@pytest.mark.slow
@pytest.mark.parametrize('resolution', [42, 85])
def test_full_tendency_cancellation_and_schur(resolution):
    grid, coord = create_gaussian_grid(resolution, omega=0.), levels(jnp.float64)
    config = pe.SpectralPEConfig(hyperdiff_coeff=0., p_floor=200.)
    small_grid = create_gaussian_grid(1, radius=grid.radius, omega=0.)
    small_reference = pe.isothermal_rest_state_spectral(small_grid, coord,
        T_init=config.si_T_ref, p_s_init=coord.p_ref, perturbation_amplitude=0.)
    operator = build_hybrid_gravity_operator(grid, small_grid, small_reference,
        lambda s: pe.spectral_pe_tendencies(s, small_grid, coord, config))
    reference = pe.isothermal_rest_state_spectral(grid, coord, perturbation_amplitude=0.)
    rng = np.random.default_rng(20261229)
    def data(shape, amplitude):
        active = ((grid.ls > 0) & (grid.ls <= resolution)).reshape((-1,)+(1,)*(len(shape)-1))
        nonzonal = (grid.ms!=0).reshape((-1,)+(1,)*(len(shape)-1))
        return active*amplitude*jnp.asarray(rng.normal(size=shape)+1j*nonzonal*rng.normal(size=shape))
    tangent = jax.tree.map(jnp.zeros_like, reference)
    tangent = tangent._replace(
        div_hat=tangent.div_hat.replace(data=data(reference.div_hat.data.shape, 1.e-6)),
        T_hat=tangent.T_hat.replace(data=data(reference.T_hat.data.shape, 1.)),
        lnps_hat=tangent.lnps_hat.replace(data=data(reference.lnps_hat.data.shape, 1.e-3)))
    _, actual = jax.jvp(lambda s: pe.spectral_pe_tendencies(s, grid, coord, config),
                        (reference,), (tangent,))
    predicted = operator.apply(tangent)
    for name in ['div_hat', 'T_hat', 'lnps_hat', 'vor_hat']:
        a, b = [getattr(s, name).data for s in (actual, predicted)]
        scale = max(float(jnp.max(jnp.abs(a))), 1.e-10)
        error = float(jnp.max(jnp.abs(a-b)))/scale
        print(resolution, name, 'relative JVP error', error, flush=True)
        assert error < 5.e-9
    coefficient = 300.*(1.-2.**-.5)
    inverse = operator.inverse(coefficient)
    solved = jax.jit(lambda s: operator.solve(s, coefficient, inverse))(tangent)
    recovered = jax.tree.map(lambda x, y: x-coefficient*y, solved, operator.apply(solved))
    for a, b in zip(jax.tree.leaves(tangent), jax.tree.leaves(recovered)):
        np.testing.assert_allclose(b, a, atol=1.e-13, rtol=2.e-11)
    # This control must distinguish the implicit solve from the identity.
    assert float(jnp.max(jnp.abs(solved.T_hat.data-tangent.T_hat.data))) > 1.e-4
