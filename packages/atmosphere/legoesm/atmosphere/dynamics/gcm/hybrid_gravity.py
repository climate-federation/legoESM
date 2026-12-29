"""Numerical reference gravity-wave Jacobian for hybrid spectral levels.

The full dry PE tendency supplies every matrix entry via JVP at start-up.
Rotation, diffusion and nonlinear terms remain in the physical tendency.
No sigma-coordinate compatibility view or continuum replacement is used.
"""
from typing import NamedTuple
import jax
import jax.numpy as jnp
from legoesm.grids.gaussian import create_gaussian_grid


class HybridGravityOperator(NamedTuple):
    H: jax.Array
    c: jax.Array
    A: jax.Array
    b: jax.Array
    eigenvalues: jax.Array
    degrees: jax.Array
    orders: jax.Array
    packed_indices: jax.Array

    def apply(self, state):
        """Apply L, with zero vorticity, terrain and passive-tracer blocks."""
        D, T, lp = state.div_hat.data, state.T_hat.data, state.lnps_hat.data
        def real_matrix(x, matrix):
            return x.real @ matrix.T + 1j * (x.imag @ matrix.T)
        out = jax.tree.map(jnp.zeros_like, state)
        return out._replace(
            div_hat=out.div_hat.replace(data=self.eigenvalues[self.degrees, None] * (
                real_matrix(T, self.H) + lp[:, None] * self.c)),
            T_hat=out.T_hat.replace(data=real_matrix(D, self.A)),
            lnps_hat=out.lnps_hat.replace(data=D.real @ self.b + 1j*(D.imag @ self.b)))

    def inverse(self, coefficient):
        """Precompute one Schur inverse per degree for I-coefficient*L."""
        gamma = -(self.H @ self.A + self.c[:, None]*self.b)
        eye = jnp.eye(self.H.shape[0], dtype=self.H.dtype)
        return jnp.linalg.inv(eye[None] + coefficient**2*self.eigenvalues[:, None, None]*gamma)

    def solve(self, state, coefficient, inverse):
        """Apply the resolvent using real matrix products, grouped by degree."""
        D, T, lp = state.div_hat.data, state.T_hat.data, state.lnps_hat.data
        pressure = T.real @ self.H.T + 1j*(T.imag @ self.H.T) + lp[:, None]*self.c
        rhs = D + coefficient*self.eigenvalues[self.degrees, None]*pressure
        def packed_solve(value):
            padded = jnp.concatenate((value, jnp.zeros_like(value[:1])), axis=0)
            packed = padded[self.packed_indices]
            result = jnp.einsum('nij,nmj->nmi', inverse, packed)
            return result[self.degrees, self.orders]
        div = packed_solve(rhs.real) + 1j*packed_solve(rhs.imag)
        temperature = T + coefficient*(div.real @ self.A.T + 1j*(div.imag @ self.A.T))
        lnps = lp + coefficient*(div.real @ self.b + 1j*(div.imag @ self.b))
        return state._replace(div_hat=state.div_hat.replace(data=div),
                              T_hat=state.T_hat.replace(data=temperature),
                              lnps_hat=state.lnps_hat.replace(data=lnps))


def build_hybrid_gravity_operator(grid, coord, config):
    """Differentiate the model's full tendency at an isothermal dry rest.

    One real (2L+1)-square modal Jacobian at n=1 suffices: the discrete
    pressure-gradient row scales by n(n+1)/a²; continuity and heating are
    local in the horizontal mode. This separation is tested against full
    RHS JVPs at the target resolution. Reference construction is eager.
    """
    import numpy as np
    from legoesm.atmosphere.dynamics.gcm import spectral_pe as pe
    reference_grid = create_gaussian_grid(1, radius=grid.radius, omega=0.)
    reference_config = config._replace(hyperdiff_coeff=0., implicit_hyperdiff=False)
    reference = pe.isothermal_rest_state_spectral(
        reference_grid, coord, T_init=config.si_T_ref, p_s_init=coord.p_ref,
        perturbation_amplitude=0.)
    levels = coord.n_levels
    mode = int(np.flatnonzero((np.asarray(reference_grid.ls)==1)
                             & (np.asarray(reference_grid.ms)==0))[0])
    mask = (jnp.arange(reference_grid.n_sh)==mode).astype(reference.T_hat.data.dtype)
    def modal_rhs(value):
        perturbation = jax.tree.map(jnp.zeros_like, reference)
        perturbation = perturbation._replace(
            div_hat=perturbation.div_hat.replace(data=mask[:, None]*value[:levels]),
            T_hat=perturbation.T_hat.replace(data=mask[:, None]*value[levels:2*levels]),
            lnps_hat=perturbation.lnps_hat.replace(data=mask*value[-1]))
        _, result = jax.jvp(lambda s: pe.spectral_pe_tendencies(
            s, reference_grid, coord, reference_config), (reference,), (perturbation,))
        return jnp.concatenate((result.div_hat.data[mode].real,
                                result.T_hat.data[mode].real,
                                result.lnps_hat.data[mode:mode+1].real))
    matrix = jax.jit(jax.jacfwd(modal_rhs))(jnp.zeros(2*levels+1, dtype=grid.Pnm.dtype))
    lam = -reference_grid.lap[mode]
    H, c = matrix[:levels, levels:2*levels]/lam, matrix[:levels, -1]/lam
    A, b = matrix[levels:2*levels, :levels], matrix[-1, :levels]
    indices = np.full((grid.n_max+1, grid.n_max+1), grid.n_sh, dtype=np.int32)
    indices[np.asarray(grid.ls), np.asarray(grid.ms)] = np.arange(grid.n_sh)
    eigenvalues = jnp.arange(grid.n_max+1, dtype=H.dtype)
    eigenvalues = eigenvalues*(eigenvalues+1)/grid.radius**2
    return HybridGravityOperator(H, c, A, b, eigenvalues, grid.ls, grid.ms, jnp.asarray(indices))
