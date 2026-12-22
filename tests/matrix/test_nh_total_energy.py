"""Physical-height, EOS total energy for the dry MPAS TC2 matrix case."""
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.core.conservation import compute_nh_energy
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.voronoi import create_voronoi_mesh

from legoesm import constants
from scripts.matrix.run_atmosphere_test_matrix import _mpas_nh_dry_energy_fn
from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_2_mpas import (
    dcmip25_tc2_init_mpas,
)


def test_mpas_dry_energy_matches_physical_integral_and_is_differentiable():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        mesh = create_voronoi_mesh(2)
        state, hc, tm, mesh, base = dcmip25_tc2_init_mpas(
            mesh, n_levels=6, subcase="a")
        # Excite every component; nonuniform density, terrain and velocity
        # distinguish mass weighting, physical z and native edge KE.
        state = state._replace(
            theta_prime=state.theta_prime.replace(
                data=state.theta_prime.data + 0.1),
            rho_prime=state.rho_prime.replace(
                data=state.rho_prime.data + 0.001 * base.rho),
            w=state.w.replace(data=jnp.sin(jnp.arange(state.w.data.size)).reshape(
                state.w.data.shape)))
        energy = _mpas_nh_dry_energy_fn(mesh, hc, tm, base)
        rho = base.rho + state.rho_prime.data
        theta = base.theta + state.theta_prime.data
        # Independent direct EOS, as in tc2_energy_1/probe.py.
        exner = (constants.R_d * rho * theta / constants.p_ref) ** (
            constants.R_d / (constants.c_pd - constants.R_d))
        w = 0.5 * (state.w.data[:, :-1] + state.w.data[:, 1:])
        mass = mesh.areaCell[:, None] * tm.jacobian[:, None] * hc.dz * rho
        ke = kinetic_energy_cell_3d(state.u.data, mesh) + 0.5 * w**2
        expected = jnp.sum(mass * (ke + constants.c_vd * theta * exner
                                   + constants.g * tm.z_full_3d))
        np.testing.assert_allclose(energy(state), expected,
                                   rtol=16 * np.finfo(np.float64).eps)
        # Each wrong proxy differs from the true integral, not just its label.
        wrong_z = jnp.sum(mass * (ke + constants.c_vd * theta * exner
                                  + constants.g * hc.z_full))
        wrong_temperature = jnp.sum(mass * (ke + constants.c_vd * theta * base.exner
                                  + constants.g * tm.z_full_3d))
        assert float(wrong_z) != float(expected)
        assert float(wrong_temperature) != float(expected)
        assert float(energy(state)) != float(jnp.mean(state.theta_prime.data))

        def shifted(a):
            s = state._replace(theta_prime=state.theta_prime.replace(
                data=state.theta_prime.data + a))
            return energy(s)
        derivative = jax.jit(jax.grad(shifted))(jnp.asarray(0.0))
        assert np.isfinite(derivative) and derivative != 0
    finally:
        set_policy(previous)


def test_nh_energy_legacy_defaults_keep_the_reference_formula():
    """The extension does not alter the existing reference-Exner proxy."""
    dims = (1, 2, 3, 4)
    arr = jnp.arange(np.prod(dims), dtype=jnp.float64).reshape(dims) / 100
    def f(a):
        return SimpleNamespace(data=a)

    state = SimpleNamespace(u=f(arr), v=f(2 * arr), theta_prime=f(arr),
                            rho_prime=f(arr / 10),
                            w=f(jnp.ones(dims[:-1] + (5,))))
    hc = SimpleNamespace(theta_ref=jnp.full(4, 300.0),
                         rho_ref=jnp.ones(4), exner_ref=jnp.full(4, 0.9),
                         dz=jnp.arange(1, 5, dtype=jnp.float64),
                         z_full=jnp.arange(4, dtype=jnp.float64))
    tm = SimpleNamespace(jacobian=jnp.full(dims[:-1], 0.8))
    grid = SimpleNamespace(area=jnp.arange(1, 7, dtype=jnp.float64).reshape(dims[:-1]))
    weight = (hc.rho_ref + state.rho_prime.data) * tm.jacobian[..., None] * hc.dz
    integrands = [0.5 * (arr**2 + (2 * arr)**2 + 1),
                  constants.c_vd * (hc.theta_ref + arr) * hc.exner_ref,
                  jnp.broadcast_to(constants.g * hc.z_full, dims)]
    expected = [float(jnp.sum(jnp.sum(v * weight, axis=-1) * grid.area))
                for v in integrands]
    result = compute_nh_energy(state, grid, hc, tm)
    np.testing.assert_allclose([result[k] for k in (
        'kinetic_energy', 'internal_energy', 'potential_energy')], expected,
        rtol=16 * np.finfo(np.float64).eps)
