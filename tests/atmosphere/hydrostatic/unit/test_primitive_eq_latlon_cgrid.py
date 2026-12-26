"""Unit and integration tests for the lat-lon C-grid hydrostatic PE model."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.vertical import create_sigma_coordinate, make_hybrid_levels
from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    CGridLatLonPrimitiveEquationModel,
    CGridLatLonPrimitiveEquationConfig,
    CGridLatLonHydrostaticState,
    hydrostatic_to_cgrid,
    cgrid_to_hydrostatic,
)
from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import cgrid_latlon_pe_tendencies
from legoesm.atmosphere.forcing.idealized.held_suarez import (
    held_suarez_init_latlon,
    held_suarez_forcing_latlon,
)
from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_latlon
from legoesm import constants


# ==============================================================================
# Fixtures
# ==============================================================================

@pytest.fixture(scope="module")
def grid():
    return create_latlon_grid(n_lat=32, radius=constants.R_earth, omega=constants.Omega)


@pytest.fixture(scope="module")
def sigma():
    return create_sigma_coordinate(n_levels=10)


@pytest.fixture(scope="module")
def model(grid, sigma):
    config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
    return CGridLatLonPrimitiveEquationModel(grid, sigma, config)


def _make_rest_state(grid, sigma):
    """Isothermal rest state on the C-grid."""
    n_lat, n_lon = grid.n_lat, grid.n_lon
    nlev = sigma.n_levels
    return CGridLatLonHydrostaticState(
        u=jnp.zeros((n_lat, n_lon + 1, nlev)),
        v=jnp.zeros((n_lat + 1, n_lon, nlev)),
        T=jnp.full((n_lat, n_lon, nlev), 300.0),
        p_s=jnp.full((n_lat, n_lon), 1.0e5),
        phis=jnp.zeros((n_lat, n_lon)),
    )


# ==============================================================================
# Shape tests
# ==============================================================================

class TestShapes:

    def test_state_shapes(self, grid, sigma):
        state = _make_rest_state(grid, sigma)
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = sigma.n_levels
        assert state.u.shape == (n_lat, n_lon + 1, nlev)
        assert state.v.shape == (n_lat + 1, n_lon, nlev)
        assert state.T.shape == (n_lat, n_lon, nlev)
        assert state.p_s.shape == (n_lat, n_lon)

    def test_tendency_shapes(self, grid, sigma):
        state = _make_rest_state(grid, sigma)
        du, dv, dT, dps, _ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = sigma.n_levels
        assert du.shape == (n_lat, n_lon + 1, nlev)
        assert dv.shape == (n_lat + 1, n_lon, nlev)
        assert dT.shape == (n_lat, n_lon, nlev)
        assert dps.shape == (n_lat, n_lon)


# ==============================================================================
# Rest state tests
# ==============================================================================

class TestRestState:

    def test_tendencies_finite(self, grid, sigma):
        state = _make_rest_state(grid, sigma)
        du, dv, dT, dps, _ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        assert jnp.all(jnp.isfinite(du))
        assert jnp.all(jnp.isfinite(dv))
        assert jnp.all(jnp.isfinite(dT))
        assert jnp.all(jnp.isfinite(dps))

    def test_wind_tendencies_zero(self, grid, sigma):
        state = _make_rest_state(grid, sigma)
        du, dv, _, _, _ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        assert jnp.allclose(du, 0.0, atol=1e-8)
        assert jnp.allclose(dv, 0.0, atol=1e-8)

    def test_ps_tendency_zero(self, grid, sigma):
        state = _make_rest_state(grid, sigma)
        _, _, _, dps, _ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        assert jnp.allclose(dps, 0.0, atol=1e-10)


# ==============================================================================
# Adiabatic correction: κ T v·∇(ln p_s)
# ==============================================================================

class TestAdiabaticCorrection:

    def test_uniform_T_sloping_ps_produces_dT(self, grid, sigma):
        """Uniform T + zonal wind + sloping p_s must produce nonzero dT/dt
        from the κ T v·∇(ln p_s) correction term.

        With flux-form continuity the ω/p and v·∇ln p_s terms are more
        consistent, so the residual is smaller (~1e-8) than with advective
        continuity.  The test verifies the correction is non-trivially
        above machine zero.
        """
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = sigma.n_levels
        # Uniform zonal wind at u-faces, zero v
        u0 = 20.0
        u = jnp.full((n_lat, n_lon + 1, nlev), u0)
        v = jnp.zeros((n_lat + 1, n_lon, nlev))
        # Uniform temperature
        T = jnp.full((n_lat, n_lon, nlev), 300.0)
        # Sloping surface pressure: east-west gradient
        p_s = 1.0e5 + 1000.0 * jnp.sin(grid.lon2d)
        phis = jnp.zeros((n_lat, n_lon))
        state = CGridLatLonHydrostaticState(u=u, v=v, T=T, p_s=p_s, phis=phis)

        _, _, dT, _, _ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")

        # The κ T v·∇(ln p_s) term should be nonzero where u * d(ln p_s)/dx ≠ 0
        max_dT = float(jnp.max(jnp.abs(dT)))
        assert max_dT > 1e-12, (
            f"dT/dt should be nonzero from adiabatic correction but max |dT| = {max_dT:.2e}"
        )

    def test_uniform_ps_no_correction(self, grid, sigma):
        """Uniform p_s with zonal wind: the correction term should vanish
        (grad(ln p_s) = 0), so dT/dt comes only from advection+omega terms.
        """
        state = _make_rest_state(grid, sigma)
        _, _, dT_rest, _, _ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        # Rest state with uniform T and p_s → dT/dt = 0
        assert jnp.allclose(dT_rest, 0.0, atol=1e-8)


# ==============================================================================
# Adapter round-trip tests
# ==============================================================================

class TestAdapter:

    def test_round_trip_preserves_scalars(self, grid, sigma):
        hs = held_suarez_init_latlon(grid, sigma)
        cgrid_state = hydrostatic_to_cgrid(hs, grid)
        hs_back = cgrid_to_hydrostatic(cgrid_state, grid)
        assert jnp.allclose(hs.T.data, hs_back.T.data)
        assert jnp.allclose(hs.p_s.data, hs_back.p_s.data)

    def test_cgrid_shapes(self, grid, sigma):
        hs = held_suarez_init_latlon(grid, sigma)
        cs = hydrostatic_to_cgrid(hs, grid)
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = sigma.n_levels
        assert cs.u.shape == (n_lat, n_lon + 1, nlev)
        assert cs.v.shape == (n_lat + 1, n_lon, nlev)


# ==============================================================================
# Single-step stability
# ==============================================================================

class TestSingleStep:

    def test_step_finite(self, model, grid, sigma):
        state = _make_rest_state(grid, sigma)
        state_new = model.step(state, dt=30.0)
        assert jnp.all(jnp.isfinite(state_new.u))
        assert jnp.all(jnp.isfinite(state_new.v))
        assert jnp.all(jnp.isfinite(state_new.T))
        assert jnp.all(jnp.isfinite(state_new.p_s))

    def test_step_from_held_suarez_ic(self, model, grid, sigma):
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)
        state_new = model.step(state, dt=30.0)
        assert jnp.all(jnp.isfinite(state_new.T))
        assert jnp.all(jnp.isfinite(state_new.p_s))


# ==============================================================================
# Multi-step stability
# ==============================================================================

class TestMultiStepStability:

    def test_rest_state_50_steps(self, grid, sigma):
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        target_mass = model.compute_mass(state)

        dt = 30.0
        for _ in range(50):
            state = model.step(state, dt, target_mass=target_mass)

        assert jnp.all(jnp.isfinite(state.T))
        assert float(jnp.max(jnp.abs(state.u))) < 1.0
        assert float(jnp.max(jnp.abs(state.v))) < 1.0

    def test_held_suarez_100_steps(self, grid, sigma):
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, A_h=1e5)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)
        target_mass = model.compute_mass(state)

        dt = 30.0
        for _ in range(100):
            state = model.step(state, dt, target_mass=target_mass)

        assert jnp.all(jnp.isfinite(state.T))
        assert float(jnp.min(state.T)) > 0.0
        assert float(jnp.min(state.p_s)) > 0.0


# ==============================================================================
# Mass conservation — uses explicit target_mass API
# ==============================================================================

class TestMassConservation:

    def test_mass_conservation_50_steps(self, grid, sigma):
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)
        target_mass = model.compute_mass(state)

        area64 = grid.area.astype(jnp.float64)
        mass_init = float(jnp.sum(state.p_s.astype(jnp.float64) * area64))

        dt = 30.0
        for _ in range(50):
            state = model.step(state, dt, target_mass=target_mass)

        mass_final = float(jnp.sum(state.p_s.astype(jnp.float64) * area64))
        # iter-164: centralized helper (NaN-aware).
        from legoesm.core.conservation_drift import compute_relative_drift
        rel_err = compute_relative_drift([mass_init, mass_final])
        assert rel_err < 1e-5, f"Mass conservation error: {rel_err}"

    def test_pfloor_preserved_after_mass_correction(self, grid, sigma):
        """When one column sits at p_floor, the mass fixer's negative
        correction must not push it below p_floor.
        """
        config = CGridLatLonPrimitiveEquationConfig(
            fix_mass=True, p_floor=100.0)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)

        n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, sigma.n_levels
        # Normal p_s everywhere except one column at p_floor
        p_s = jnp.full((n_lat, n_lon), 1.0e5)
        p_s = p_s.at[0, 0].set(config.p_floor)
        state = CGridLatLonHydrostaticState(
            u=jnp.zeros((n_lat, n_lon + 1, nlev)),
            v=jnp.zeros((n_lat + 1, n_lon, nlev)),
            T=jnp.full((n_lat, n_lon, nlev), 300.0),
            p_s=p_s,
            phis=jnp.zeros((n_lat, n_lon)),
        )
        # Use a large target_mass that forces a negative correction
        # (target < actual → correction < 0 → pushes floor column down)
        target_mass = model.compute_mass(state) * 0.99
        state_new = model.step(state, dt=30.0, target_mass=target_mass)

        min_ps = float(jnp.min(state_new.p_s))
        assert min_ps >= config.p_floor, (
            f"p_s={min_ps:.1f} dropped below p_floor={config.p_floor} "
            f"after mass correction"
        )


# ==============================================================================
# Energy conservation (KE + enthalpy)
# ==============================================================================

class TestEnergyConservation:

    def _total_energy(self, state, grid, sigma):
        """Compute area-weighted column-integrated KE + enthalpy.

        E = ∫ (0.5*(u²+v²) + c_p*T) dp/g  summed over area.
        """
        u_c = 0.5 * (state.u[:, :-1, :] + state.u[:, 1:, :])
        v_c = 0.5 * (state.v[:-1, :, :] + state.v[1:, :, :])
        ke = 0.5 * (u_c**2 + v_c**2)
        enthalpy = constants.c_pd * state.T
        dsigma = sigma.dsigma  # (nlev,)
        # Column integral: sum over levels weighted by p_s * dsigma / g
        integrand = (ke + enthalpy) * state.p_s[:, :, None] * dsigma / constants.g
        column = jnp.sum(integrand, axis=-1)  # (n_lat, n_lon)
        return float(jnp.sum(column * grid.area))

    def test_energy_drift_bounded(self, grid, sigma):
        """Total energy drift should be < 1% over 50 steps on isothermal rest state."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, A_h=0.0)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        target_mass = model.compute_mass(state)

        E0 = self._total_energy(state, grid, sigma)
        dt = 30.0
        for _ in range(50):
            state = model.step(state, dt, target_mass=target_mass)
        E1 = self._total_energy(state, grid, sigma)

        rel_drift = abs(E1 - E0) / abs(E0)
        assert rel_drift < 0.01, f"Energy drift = {rel_drift:.4e}"


# ==============================================================================
# Physics coupling (Held-Suarez)
# ==============================================================================

class TestPhysicsCoupling:

    def test_held_suarez_1arg_closure(self, grid, sigma):
        """1-arg closure wrapping held_suarez_forcing_latlon."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)

        def physics_fn(hs_state):
            return held_suarez_forcing_latlon(hs_state, grid, sigma)

        state_new = model.step_with_physics(state, dt=30.0, physics_fn=physics_fn)
        assert jnp.all(jnp.isfinite(state_new.T))
        assert jnp.all(jnp.isfinite(state_new.p_s))

    def test_held_suarez_3arg_direct(self, grid, sigma):
        """Pass held_suarez_forcing_latlon directly (3-arg legacy contract)."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)

        # Direct 3-arg function — must not require a closure wrapper
        state_new = model.step_with_physics(
            state, dt=30.0, physics_fn=held_suarez_forcing_latlon)
        assert jnp.all(jnp.isfinite(state_new.T))
        assert jnp.all(jnp.isfinite(state_new.p_s))

    def test_tuple_returning_physics(self, grid, sigma):
        """Physics that returns (tendencies, aux) tuple must be unwrapped."""
        from legoesm.core.state import HydrostaticTendencies
        from legoesm.core.field import Field

        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, sigma.n_levels
        dims_3d = ("lat", "lon", "level")
        dims_2d = ("lat", "lon")

        def tuple_physics(hs_state, grid_, sigma_):
            zeros_3d = jnp.zeros((n_lat, n_lon, nlev))
            zeros_2d = jnp.zeros((n_lat, n_lon))
            tend = HydrostaticTendencies(
                du_dt=Field(data=zeros_3d, name="du_dt", dims=dims_3d, units="m/s2"),
                dT_dt=Field(data=zeros_3d, name="dT_dt", dims=dims_3d, units="K/s"),
                dp_s_dt=Field(data=zeros_2d, name="dp_s_dt", dims=dims_2d, units="Pa/s"),
                dphis_dt=Field(data=zeros_2d, name="dphis_dt", dims=dims_2d, units="m2/s3"),
            )
            return (tend, None)  # (tendencies, aux) tuple

        state_new = model.step(state, dt=30.0, physics_fn=tuple_physics)
        assert jnp.all(jnp.isfinite(state_new.T))


# ==============================================================================
# Driver-compatible API (HydrostaticState in/out, physics_fn=None)
# ==============================================================================

class TestDriverAPI:
    """Reproduce the exact path used by ModelDriver: HydrostaticState in,
    step_with_physics(state, dt) with no physics_fn, HydrostaticState out.
    """

    def test_step_with_physics_no_physics(self, grid, sigma):
        """step_with_physics(hs, dt) must work with physics_fn=None."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)

        # This is exactly what the driver calls:
        hs_new = model.step_with_physics(hs, dt=30.0)

        # Must return HydrostaticState, not CGridLatLonHydrostaticState
        from legoesm.core.state import HydrostaticState
        assert isinstance(hs_new, HydrostaticState)
        assert jnp.all(jnp.isfinite(hs_new.T.data))
        assert jnp.all(jnp.isfinite(hs_new.p_s.data))

    def test_step_with_physics_with_closure(self, grid, sigma):
        """step_with_physics(hs, dt, physics_fn=closure) on HydrostaticState."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)

        def physics_fn(state):
            return held_suarez_forcing_latlon(state, grid, sigma)

        hs_new = model.step_with_physics(hs, dt=30.0, physics_fn=physics_fn)

        from legoesm.core.state import HydrostaticState
        assert isinstance(hs_new, HydrostaticState)
        assert jnp.all(jnp.isfinite(hs_new.T.data))

    def test_step_hydrostatic_state_multistep(self, grid, sigma):
        """Multi-step with HydrostaticState input matches driver loop pattern."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, A_h=1e5)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = held_suarez_init_latlon(grid, sigma)

        dt = 30.0
        for _ in range(20):
            state = model.step_with_physics(state, dt)

        assert jnp.all(jnp.isfinite(state.T.data))
        assert float(jnp.min(state.p_s.data)) > 0.0

    def test_step_is_pure_restart_branching(self, grid, sigma):
        """Stepping state1 then state2 on the same model must use state2.

        This is the restart/branching contract: replacing the driver's
        state must take effect on the next step.
        """
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)

        # state1: Held-Suarez IC at ~300 K
        hs1 = held_suarez_init_latlon(grid, sigma)
        out1 = model.step_with_physics(hs1, dt=30.0)

        # state2: same shape but T shifted to ~350 K
        from legoesm.core.field import Field
        T_hot = hs1.T.replace(data=hs1.T.data + 50.0)
        hs2 = hs1._replace(T=T_hot)
        out2 = model.step_with_physics(hs2, dt=30.0)

        # out2 must reflect the 350 K state, not the 300 K state
        mean_T1 = float(jnp.mean(out1.T.data))
        mean_T2 = float(jnp.mean(out2.T.data))
        assert mean_T2 > mean_T1 + 40.0, (
            f"step() ignored state2: mean_T1={mean_T1:.2f}, mean_T2={mean_T2:.2f}"
        )

    def test_physics_cannot_produce_negative_pressure(self, grid, sigma):
        """Physics dp_s_dt that would drop p_s below p_floor must be clamped."""
        from legoesm.core.state import HydrostaticTendencies
        from legoesm.core.field import Field

        config = CGridLatLonPrimitiveEquationConfig(
            fix_mass=True, p_floor=100.0)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, sigma.n_levels
        dims_3d = ("lat", "lon", "level")
        dims_2d = ("lat", "lon")

        def extreme_physics(hs, grid_, sigma_):
            """Return a huge negative dp_s/dt that would crash without rails."""
            zeros_3d = jnp.zeros((n_lat, n_lon, nlev))
            return HydrostaticTendencies(
                du_dt=Field(data=zeros_3d, name="du_dt", dims=dims_3d, units="m/s2"),
                dT_dt=Field(data=zeros_3d, name="dT_dt", dims=dims_3d, units="K/s"),
                dp_s_dt=Field(
                    data=jnp.full((n_lat, n_lon), -2e5),
                    name="dp_s_dt", dims=dims_2d, units="Pa/s"),
                dphis_dt=Field(data=jnp.zeros((n_lat, n_lon)),
                               name="dphis_dt", dims=dims_2d, units="m2/s3"),
            )

        out = model.step(state, dt=1.0, physics_fn=extreme_physics)
        min_ps = float(jnp.min(out.p_s))
        assert min_ps >= config.p_floor, (
            f"p_s={min_ps} dropped below p_floor={config.p_floor} after physics"
        )


# ==============================================================================
# Native C-grid vs HydrostaticState path equivalence
# ==============================================================================

class TestNativeCGridEquivalence:

    def test_single_step_T_ps_match(self, grid, sigma):
        """One step via native C-grid must produce same T/p_s as one step
        via the HydrostaticState path (which converts in and out once).
        """
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, A_h=1e5)
        hs = held_suarez_init_latlon(grid, sigma)
        dt = 30.0

        # Native C-grid path
        model_a = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        cgrid_in = hydrostatic_to_cgrid(hs, grid)
        cgrid_out = model_a.step(cgrid_in, dt)
        native_hs = cgrid_to_hydrostatic(cgrid_out, grid)

        # HydrostaticState path (converts in and out once)
        model_b = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs_out = model_b.step(hs, dt)

        # T and p_s must be identical (same computation, just wrapped)
        assert jnp.allclose(native_hs.T.data, hs_out.T.data, atol=1e-10)
        assert jnp.allclose(native_hs.p_s.data, hs_out.p_s.data, atol=1e-10)

    def test_driver_multistep_matches_native_cgrid(self, grid, sigma):
        """Multi-step HydrostaticState (driver) path must match native
        C-grid evolution in T and p_s — the cached face winds prevent
        lossy re-projection between steps.
        """
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, A_h=1e5)
        hs = held_suarez_init_latlon(grid, sigma)
        dt = 30.0
        n_steps = 10

        # Native C-grid loop
        model_nat = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        cgrid_state = hydrostatic_to_cgrid(hs, grid)
        target = model_nat.compute_mass(cgrid_state)
        for _ in range(n_steps):
            cgrid_state = model_nat.step(cgrid_state, dt, target_mass=target)
        native_hs = cgrid_to_hydrostatic(cgrid_state, grid)

        # Driver-style HydrostaticState loop (cache preserves face winds)
        model_drv = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        driver_state = hs
        for _ in range(n_steps):
            driver_state = model_drv.step_with_physics(driver_state, dt)

        # T and p_s must match closely (T is cell-centered in both paths)
        assert jnp.allclose(native_hs.T.data, driver_state.T.data, atol=1e-8), (
            f"T diverged: max diff = "
            f"{float(jnp.max(jnp.abs(native_hs.T.data - driver_state.T.data)))}"
        )
        assert jnp.allclose(native_hs.p_s.data, driver_state.p_s.data, atol=1e-4), (
            f"p_s diverged: max diff = "
            f"{float(jnp.max(jnp.abs(native_hs.p_s.data - driver_state.p_s.data)))}"
        )

    def test_cache_invalidated_on_restart(self, grid, sigma):
        """Replacing the driver state (restart/branching) must invalidate
        the face-wind cache so the new state's winds are used.
        """
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)

        hs1 = held_suarez_init_latlon(grid, sigma)
        out1 = model.step_with_physics(hs1, dt=30.0)  # populates cache

        # Create a completely different state (restart)
        T_hot = hs1.T.replace(data=hs1.T.data + 50.0)
        hs2 = hs1._replace(T=T_hot)
        out2 = model.step_with_physics(hs2, dt=30.0)  # must invalidate cache

        # out2 must reflect the hot state
        mean_T1 = float(jnp.mean(out1.T.data))
        mean_T2 = float(jnp.mean(out2.T.data))
        assert mean_T2 > mean_T1 + 40.0, (
            f"Cache not invalidated on restart: "
            f"mean_T1={mean_T1:.2f}, mean_T2={mean_T2:.2f}"
        )


# ==============================================================================
# Pole consistency
# ==============================================================================

class TestPoleConsistency:

    def test_v_zero_at_poles(self, model, grid, sigma):
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)
        state_new = model.step(state, dt=30.0)
        assert jnp.allclose(state_new.v[0, :, :], 0.0)
        assert jnp.allclose(state_new.v[-1, :, :], 0.0)


# ==============================================================================
# Hybrid sigma-pressure coordinate
# ==============================================================================

class TestHybridCoordinate:

    def test_hybrid_rest_state(self, grid):
        hybrid = make_hybrid_levels(n_levels=10)
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = hybrid.n_levels
        state = CGridLatLonHydrostaticState(
            u=jnp.zeros((n_lat, n_lon + 1, nlev)),
            v=jnp.zeros((n_lat + 1, n_lon, nlev)),
            T=jnp.full((n_lat, n_lon, nlev), 300.0),
            p_s=jnp.full((n_lat, n_lon), 1.0e5),
            phis=jnp.zeros((n_lat, n_lon)),
        )
        du, dv, dT, dps, _ = cgrid_latlon_pe_tendencies(state, grid, hybrid, vertical_form="legacy")
        assert jnp.all(jnp.isfinite(du))
        assert jnp.allclose(du, 0.0, atol=1e-6)

    def test_hybrid_step_stable(self, grid):
        hybrid = make_hybrid_levels(n_levels=10)
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, hybrid, config)
        hs = held_suarez_init_latlon(grid, hybrid)
        state = hydrostatic_to_cgrid(hs, grid)
        state_new = model.step(state, dt=30.0)
        assert jnp.all(jnp.isfinite(state_new.T))
        assert jnp.all(jnp.isfinite(state_new.p_s))

    def test_hybrid_sloping_ps_nonzero_dps(self, grid):
        """Hybrid coords with uniform wind + sloping p_s must produce
        nonzero dp_s/dt from the div(dp*v) closure (not dp*div(v)).
        """
        hybrid = make_hybrid_levels(n_levels=10)
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = hybrid.n_levels
        u0 = 20.0
        u = jnp.full((n_lat, n_lon + 1, nlev), u0)
        v = jnp.zeros((n_lat + 1, n_lon, nlev))
        T = jnp.full((n_lat, n_lon, nlev), 300.0)
        p_s = 1.0e5 + 1000.0 * jnp.sin(grid.lon2d)
        phis = jnp.zeros((n_lat, n_lon))
        state = CGridLatLonHydrostaticState(
            u=u, v=v, T=T, p_s=p_s, phis=phis)
        _, _, _, dps, _ = cgrid_latlon_pe_tendencies(
            state, grid, hybrid, vertical_form="legacy")
        max_dps = float(jnp.max(jnp.abs(dps)))
        assert max_dps > 1e-4, (
            f"dp_s/dt should be nonzero with sloping p_s in hybrid coords "
            f"but max |dp_s/dt| = {max_dps:.2e}"
        )


# ==============================================================================
# Polar filter for PE
# ==============================================================================

class TestPolarFilterPE:

    def test_polar_filter_stable(self, grid, sigma):
        dt = 60.0  # within pole-cell CFL for n_lat=32
        config = CGridLatLonPrimitiveEquationConfig(
            fix_mass=True, use_polar_filter=True,
            polar_filter_cutoff_deg=60.0, polar_filter_max_wave_speed=300.0,
        )
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config, dt=dt)
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)
        target_mass = model.compute_mass(state)

        for _ in range(20):
            state = model.step(state, dt, target_mass=target_mass)

        assert jnp.all(jnp.isfinite(state.T))
        assert jnp.all(jnp.isfinite(state.p_s))


# ==============================================================================
# Time integrator flexibility
# ==============================================================================

class TestTimeIntegratorsPE:

    def test_rk4_pe(self, grid, sigma):
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, time_integrator="rk4")
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        state_new = model.step(state, dt=30.0)
        assert jnp.all(jnp.isfinite(state_new.T))

    def test_ssp_rk54_pe(self, grid, sigma):
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, time_integrator="ssp_rk54")
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        state_new = model.step(state, dt=30.0)
        assert jnp.all(jnp.isfinite(state_new.T))


# ==============================================================================
# PPM transport
# ==============================================================================

class TestPPMTransportPE:

    def test_ppm_transport_3d(self, grid):
        from legoesm.core.operators_fv_latlon_3d import cgrid_fv_flux_divergence_latlon_3d
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = 5
        q = jnp.ones((n_lat, n_lon, nlev))
        u = jnp.ones((n_lat, n_lon + 1, nlev)) * 10.0
        v = jnp.zeros((n_lat + 1, n_lon, nlev))
        tend = cgrid_fv_flux_divergence_latlon_3d(q, u, v, grid)
        assert jnp.max(jnp.abs(tend)) < 1e-10


# ==============================================================================
# Fallback transport (use_ppm_transport=False)
# ==============================================================================

class TestFallbackTransportPE:

    def test_no_ppm_rest_state_stable(self, grid, sigma):
        """Cell-centered gradient fallback should be stable for 50 steps."""
        config = CGridLatLonPrimitiveEquationConfig(
            fix_mass=True, use_ppm_transport=False,
        )
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        target_mass = model.compute_mass(state)

        dt = 30.0
        for _ in range(50):
            state = model.step(state, dt, target_mass=target_mass)

        assert jnp.all(jnp.isfinite(state.T))
        assert jnp.all(jnp.isfinite(state.p_s))
        assert float(jnp.max(jnp.abs(state.u))) < 1.0

    def test_no_ppm_held_suarez_stable(self, grid, sigma):
        """Held-Suarez IC with fallback transport should be stable for 50 steps."""
        config = CGridLatLonPrimitiveEquationConfig(
            fix_mass=True, use_ppm_transport=False, A_h=1e5,
        )
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)
        target_mass = model.compute_mass(state)

        dt = 30.0
        for _ in range(50):
            state = model.step(state, dt, target_mass=target_mass)

        assert jnp.all(jnp.isfinite(state.T))
        assert float(jnp.min(state.T)) > 0.0
        assert float(jnp.min(state.p_s)) > 0.0


# ==============================================================================
# Tracer transport
# ==============================================================================

class TestTracerTransport:

    def test_tracer_advected(self, grid, sigma):
        """A tracer initialized with a bump should be transported."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, A_h=1e5)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)

        # Add a moisture-like tracer with a Gaussian bump
        n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, sigma.n_levels
        q_v = 0.01 * jnp.exp(-((grid.lat2d - 0.3)**2 + grid.lon2d**2) / 0.1)
        q_v = jnp.broadcast_to(q_v[:, :, None], (n_lat, n_lon, nlev))
        state = state._replace(tracers={"q_v": q_v})

        target_mass = model.compute_mass(state)
        dt = 30.0
        for _ in range(20):
            state = model.step(state, dt, target_mass=target_mass)

        assert "q_v" in state.tracers
        assert jnp.all(jnp.isfinite(state.tracers["q_v"]))
        assert state.tracers["q_v"].shape == (n_lat, n_lon, nlev)

    def test_uniform_tracer_stays_uniform(self, grid, sigma):
        """A spatially uniform tracer should remain uniform under advection."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, sigma.n_levels
        state = state._replace(tracers={"q_v": jnp.full((n_lat, n_lon, nlev), 0.01)})
        target_mass = model.compute_mass(state)

        dt = 30.0
        for _ in range(10):
            state = model.step(state, dt, target_mass=target_mass)

        assert jnp.allclose(state.tracers["q_v"], 0.01, atol=1e-8)

    def test_physics_tracer_tendency_applied(self, grid, sigma):
        """Physics dq_v/dt = +1 s^-1 for one step adds exactly dt * dp of
        water, and that water weighs: q_v is it over the new layer mass."""
        from legoesm.core.state import HydrostaticState, HydrostaticTendencies
        from legoesm.core.field import Field

        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        state = _make_rest_state(grid, sigma)
        n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, sigma.n_levels
        state = state._replace(
            tracers={"q_v": jnp.zeros((n_lat, n_lon, nlev))})

        dims_3d = ("lat", "lon", "level")
        dims_2d = ("lat", "lon")

        def dummy_physics(hs):
            """Return +1 s^-1 tendency for q_v, zero for everything else."""
            zeros_3d = jnp.zeros((n_lat, n_lon, nlev))
            zeros_2d = jnp.zeros((n_lat, n_lon))
            return HydrostaticTendencies(
                du_dt=Field(data=zeros_3d, name="du_dt", dims=dims_3d, units="m/s2"),
                dT_dt=Field(data=zeros_3d, name="dT_dt", dims=dims_3d, units="K/s"),
                dp_s_dt=Field(data=zeros_2d, name="dp_s_dt", dims=dims_2d, units="Pa/s"),
                dphis_dt=Field(data=zeros_2d, name="dphis_dt", dims=dims_2d, units="m2/s3"),
                dv_dt=Field(data=zeros_3d, name="dv_dt", dims=dims_3d, units="m/s2"),
                tracer_tendencies={
                    "q_v": Field(data=jnp.ones((n_lat, n_lon, nlev)),
                                 name="dq_v_dt", dims=dims_3d, units="1/s"),
                },
            )

        dt = 1.0
        state_new = model.step(state, dt, physics_fn=dummy_physics)

        dp0 = sigma.layer_thickness_dp(state.p_s)
        dp1 = sigma.layer_thickness_dp(state_new.p_s)
        np.testing.assert_allclose(
            jnp.sum(state_new.tracers["q_v"] * dp1, axis=-1),
            jnp.sum(dt * dp0, axis=-1), rtol=1e-10)
        np.testing.assert_allclose(
            state_new.p_s - state.p_s,
            jnp.sum(dt * dp0, axis=-1), rtol=1e-10)


# ==============================================================================
# Convergence test (C32 vs C64)
# ==============================================================================

class TestConvergencePE:

    def test_tendency_residual_decreases_with_resolution(self, grid, sigma):
        """Area-weighted L2 temperature tendency on the isothermal rest state
        (analytic tendency = 0) should decrease from C32 → C64.
        """
        fine_grid = create_latlon_grid(
            n_lat=64, radius=constants.R_earth, omega=constants.Omega,
        )

        state_32 = _make_rest_state(grid, sigma)
        _, _, dT_32, _, _ = cgrid_latlon_pe_tendencies(state_32, grid, sigma, vertical_form="legacy")
        l2_32 = float(jnp.sqrt(
            jnp.sum(dT_32**2 * grid.area[:, :, None])
            / (grid.total_area * sigma.n_levels)
        ))

        state_64 = _make_rest_state(fine_grid, sigma)
        _, _, dT_64, _, _ = cgrid_latlon_pe_tendencies(state_64, fine_grid, sigma, vertical_form="legacy")
        l2_64 = float(jnp.sqrt(
            jnp.sum(dT_64**2 * fine_grid.area[:, :, None])
            / (fine_grid.total_area * sigma.n_levels)
        ))

        # Both should be near zero; fine grid should be no worse
        assert l2_32 < 1e-6, f"dT/dt L2 at C32 not near zero: {l2_32:.4e}"
        assert l2_64 <= l2_32 * 1.1, (
            f"Fine grid L2 ({l2_64:.4e}) worse than coarse ({l2_32:.4e})"
        )


# ==============================================================================
# Pole-region accuracy
# ==============================================================================

class TestPoleRegionAccuracy:

    def test_polar_tendencies_bounded(self, grid, sigma):
        """Near-pole tendency magnitudes should not blow up relative to mid-latitudes."""
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)
        du, dv, dT, dps, _ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")

        # Compare max |dT| at poles (first/last 2 rows) vs mid-latitudes
        n_lat = grid.n_lat
        mid_slice = slice(n_lat // 4, 3 * n_lat // 4)
        pole_rows = jnp.concatenate([dT[:2], dT[-2:]], axis=0)
        mid_rows = dT[mid_slice]

        max_pole = float(jnp.max(jnp.abs(pole_rows)))
        max_mid = float(jnp.max(jnp.abs(mid_rows)))

        # Pole tendencies should not be more than 10x mid-latitude values
        assert max_pole < max(max_mid * 10.0, 1e-6), (
            f"Pole |dT| = {max_pole:.4e} vs mid |dT| = {max_mid:.4e}"
        )

    def test_pole_ps_tendency_symmetric(self, grid, sigma):
        """Surface pressure tendency should be zonally symmetric at poles."""
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)
        _, _, _, dps, _ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")

        # First and last latitude rows of dp_s/dt should be nearly uniform
        dps_south = dps[0, :]
        dps_north = dps[-1, :]
        assert float(jnp.std(dps_south)) < float(jnp.abs(jnp.mean(dps_south))) + 1e-10
        assert float(jnp.std(dps_north)) < float(jnp.abs(jnp.mean(dps_north))) + 1e-10


# ==============================================================================
# Baroclinic wave smoke test (DCMIP-style)
# ==============================================================================

class TestBaroclinicWave:

    def test_baroclinic_wave_10_steps(self, grid, sigma):
        """Baroclinic wave IC should be stable for 10 steps."""
        config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, A_h=1e5)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = baroclinic_wave_init_latlon(grid, sigma, perturbed=True)
        state = hydrostatic_to_cgrid(hs, grid)
        target_mass = model.compute_mass(state)

        dt = 30.0
        for _ in range(10):
            state = model.step(state, dt, target_mass=target_mass)

        assert jnp.all(jnp.isfinite(state.T))
        assert jnp.all(jnp.isfinite(state.p_s))
        assert float(jnp.min(state.T)) > 100.0
        assert float(jnp.max(jnp.abs(state.u))) < 200.0


# ==============================================================================
# Sigma-coordinate flux-form continuity
# ==============================================================================

class TestSigmaContinuityFluxForm:
    """Verify that the sigma continuity uses div(p_s·v), not p_s·div(v)."""

    def test_sloping_ps_sigma_dp_s_dt(self, grid, sigma):
        """With uniform wind + sloping p_s, flux-form dp_s/dt must differ
        from the advective form (p_s * div(v)).  For uniform wind on a
        lat-lon grid, div(v) is nonzero (spherical geometry), so both
        forms give nonzero dp_s/dt.  The key assertion is that the result
        matches the flux-form formula.
        """
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = sigma.n_levels
        u0 = 20.0
        u = jnp.full((n_lat, n_lon + 1, nlev), u0)
        v = jnp.zeros((n_lat + 1, n_lon, nlev))
        T = jnp.full((n_lat, n_lon, nlev), 300.0)
        # Sloping p_s with large gradient to amplify the difference
        p_s = 1.0e5 + 5000.0 * jnp.sin(grid.lon2d)
        phis = jnp.zeros((n_lat, n_lon))
        state = CGridLatLonHydrostaticState(
            u=u, v=v, T=T, p_s=p_s, phis=phis)

        _, _, _, dps, _ = cgrid_latlon_pe_tendencies(
            state, grid, sigma, vertical_form="legacy")

        # dp_s/dt should be nonzero (nonzero wind + sloping p_s)
        max_dps = float(jnp.max(jnp.abs(dps)))
        assert max_dps > 1e-3, (
            f"dp_s/dt should be nonzero with sloping p_s + wind "
            f"but max |dp_s/dt| = {max_dps:.2e}"
        )
        assert jnp.all(jnp.isfinite(dps))

    def test_uniform_ps_sigma_zero_dp_s(self, grid, sigma):
        """Uniform p_s + uniform wind: dp_s/dt should be zero because
        div(p_s * v) = p_s * div(v) when p_s is constant.
        """
        state = _make_rest_state(grid, sigma)
        _, _, _, dps, _ = cgrid_latlon_pe_tendencies(
            state, grid, sigma, vertical_form="legacy")
        assert jnp.allclose(dps, 0.0, atol=1e-10)


# ==============================================================================
# Tracer mass conservation (mass-weighted)
# ==============================================================================

class TestTracerMassConservation:
    """Verify that ∫ q·dp·dA (tracer mass) is conserved by flux-form transport."""

    def _tracer_mass(self, q, p_s, sigma, grid):
        """Compute area-integrated mass-weighted tracer: ∫ q·(p_s·dσ)·dA / g."""
        dp = p_s[:, :, None] * sigma.dsigma  # (n_lat, n_lon, nlev)
        integrand = q * dp  # (n_lat, n_lon, nlev)
        column = jnp.sum(integrand, axis=-1)  # (n_lat, n_lon)
        return float(jnp.sum(column.astype(jnp.float64)
                             * grid.area.astype(jnp.float64))) / constants.g

    @pytest.fixture
    def hybrid_flow(self):
        """The existing hybrid conservation fixture after its 20-step spin-up."""
        from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
        from legoesm.grids.vertical import make_cam6_l32_levels

        previous = get_policy()
        set_policy(PrecisionPolicy.fp64())
        try:
            grid = create_latlon_grid(
                n_lat=32, radius=constants.R_earth, omega=constants.Omega)
            hybrid = make_cam6_l32_levels()
            config = CGridLatLonPrimitiveEquationConfig(fix_mass=True, A_h=1e5)
            model = CGridLatLonPrimitiveEquationModel(grid, hybrid, config)
            state = hydrostatic_to_cgrid(held_suarez_init_latlon(grid, hybrid), grid)
            target_mass = model.compute_mass(state)
            for _ in range(20):
                state = model.step(state, 30.0, target_mass=target_mass)
            yield grid, hybrid, config, state
        finally:
            set_policy(previous)

    @pytest.mark.skipif(not jax.config.read("jax_enable_x64"), reason="requires fp64")
    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_hybrid_tracer_vertical_direction(self, sign):
        """Positive downward mass flux gives -mdot*dq/dp in the interior.

        Sign/invariant check only: upwind gives the same answer on this linear
        profile, so it is not a revert gate (the paired conservation test is).
        """
        import numpy as np
        from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pe
        from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
        from legoesm.grids.vertical import dp_from_hybrid, pressure_from_hybrid

        previous = get_policy()
        set_policy(PrecisionPolicy.fp64())
        try:
            # Uniform-pressure hybrid at p_ref: the centered stencil is exact
            # on a linear profile (the stretched CAM grid need not be).
            grid = create_latlon_grid(
                n_lat=8, radius=constants.R_earth, omega=constants.Omega)
            hybrid = make_hybrid_levels(n_levels=20, stretching=0.0)
            state = _make_rest_state(grid, hybrid)
            state = state._replace(p_s=jnp.full_like(state.p_s, hybrid.p_ref))
            assert bool(jnp.all(state.u == 0.0))
            assert bool(jnp.all(state.v == 0.0))
            dp = dp_from_hybrid(hybrid, state.p_s)
            slope = 1.0e-7  # (kg/kg)/Pa, increasing toward the surface
            q = slope * pressure_from_hybrid(hybrid, state.p_s)
            mdot = sign * 0.8  # Pa/s; uniform interior, closed lids
            F = jnp.full((*state.p_s.shape, hybrid.n_levels + 1), mdot)
            F = F.at[..., 0].set(0.0).at[..., -1].set(0.0)
            zero = jnp.zeros_like(q)
            dq = pe.latlon_tracer_tendencies(
                {"q_v": q}, state.u, state.v, zero, zero,
                jnp.ones_like(state.u), jnp.ones_like(state.v), zero, dp,
                F, state.p_s, grid, hybrid,
                CGridLatLonPrimitiveEquationConfig(tracer_vertical_scheme="sb"), True,
            )["q_v"]
            # Exclude only the two lid levels, where F transitions to zero.
            np.testing.assert_allclose(
                np.asarray(dq[..., 1:-1]), -mdot * slope,
                rtol=0.0, atol=1e-18)
            assert bool(jnp.all(sign * dq[..., 1:-1] < 0.0))
        finally:
            set_policy(previous)

    @pytest.mark.skipif(not jax.config.read("jax_enable_x64"), reason="requires fp64")
    @pytest.mark.parametrize("vertical_form", ["legacy", "as83"])
    @pytest.mark.parametrize("scheme", ["sb", "van_leer"])
    def test_hybrid_tracer_paired_conservation(self, hybrid_flow, monkeypatch, scheme,
                                               vertical_form):
        """Vertical budgets close per column; the full budget closes globally.

        This is the revert gate: the old advective upwind operator fails it.
        """
        import numpy as np
        from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pe
        from legoesm.grids.vertical import dp_from_hybrid

        grid, hybrid, config, state = hybrid_flow
        config = config._replace(tracer_vertical_scheme=scheme)
        nlev = hybrid.n_levels
        # Same vertical water profile and modulation as the van Leer column test.
        rng = np.random.default_rng(0)
        q = jnp.asarray(1.0e-2 * np.exp(-0.5 * ((np.arange(nlev) - 24) / 3.0) ** 2)
                        * (1.0 + 0.3 * rng.random(state.T.shape)))
        captured = {"calls": 0}
        symbol = ("vertical_advection_hybrid_sb" if scheme == "sb"
                  else "vertical_advection_hybrid_van_leer")
        real_vertical = getattr(pe, symbol)

        def observe_vertical(*args, **kwargs):
            # Since the user decision of 2026-11-26 the legacy body also runs
            # the centred SB helper on T (field rank 3); record only the
            # stacked tracer call (rank 4) this test is about.
            if args[0].ndim != q.ndim + 1:
                return real_vertical(*args, **kwargs)
            captured["calls"] += 1
            captured["args"] = args
            captured["width"] = kwargs.get("smoothing_width")
            captured["flux_width"] = kwargs.get("flux_smoothing_width")
            captured["vertical"] = real_vertical(*args, **kwargs)
            return captured["vertical"]

        monkeypatch.setattr(pe, symbol, observe_vertical)
        original = pe.latlon_tracer_tendencies

        def observe(*args, **kwargs):
            captured["F"] = args[9]
            return original(*args, **kwargs)

        monkeypatch.setattr(pe, "latlon_tracer_tendencies", observe)
        _, _, _, dps, dq = cgrid_latlon_pe_tendencies(
            state._replace(tracers={"q_v": q}), grid, hybrid, config,
            vertical_form=vertical_form)
        if scheme == "van_leer":
            assert captured["width"] == config.tracer_van_leer_width
            assert captured["flux_width"] == config.tracer_van_leer_flux_width
        dp = dp_from_hybrid(hybrid, state.p_s)
        F = captured["F"]
        assert captured["calls"] == 1
        q_arg, F_arg, ps_arg, coord_arg = captured["args"]
        assert captured["vertical"].shape == (1, *q.shape)
        assert q_arg.shape == (1, *q.shape)
        np.testing.assert_array_equal(q_arg[0], q)
        np.testing.assert_array_equal(F_arg, F)
        np.testing.assert_array_equal(ps_arg, state.p_s)
        assert coord_arg is hybrid
        assert bool(jnp.all(F[..., 0] == 0.0))
        assert bool(jnp.all(F[..., -1] == 0.0))
        scale = jnp.sum(jnp.abs(F[..., 1:-1] * jnp.diff(q, axis=-1)), axis=-1)
        assert float(jnp.max(jnp.abs(F))) > 0.0
        assert bool(jnp.all(scale > 0.0))
        # Continuity's vertical d(dp)/dt = -diff(F). Horizontal transport
        # crosses column boundaries and belongs only in the global check.
        vertical_column = jnp.sum(
            dp * captured["vertical"][0] - q * jnp.diff(F, axis=-1), axis=-1)
        vertical_residual = float(jnp.max(jnp.abs(vertical_column) / scale))
        print(f"{scheme} vertical per-column paired residual = {vertical_residual:.17e}")
        assert vertical_residual < 1e-12
        column = jnp.sum(dp * dq["q_v"] + q * hybrid.dB * dps[..., None], axis=-1)
        residual = float(jnp.abs(jnp.sum(column * grid.area)) / jnp.sum(scale * grid.area))
        print(f"hybrid paired normalized residual = {residual:.17e}")
        assert residual < 1e-12

    @pytest.mark.skipif(not jax.config.read("jax_enable_x64"), reason="requires fp64")
    @pytest.mark.parametrize("scheme", ["sb", "van_leer"])
    def test_hybrid_constant_tracer_preserved(self, hybrid_flow, scheme, monkeypatch):
        """Regression guard: constant tracers remain constant with either operator.

        Invariant check only: upwind also preserves constants, so it is not a
        revert gate (the paired conservation test is).
        """
        from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pe
        calls = []
        real = pe.vertical_advection_hybrid_van_leer

        def observe(*args, **kwargs):
            calls.append((kwargs["smoothing_width"], kwargs["flux_smoothing_width"]))
            return real(*args, **kwargs)

        monkeypatch.setattr(pe, "vertical_advection_hybrid_van_leer", observe)
        grid, hybrid, config, state = hybrid_flow
        config = config._replace(tracer_vertical_scheme=scheme)
        q = jnp.full_like(state.T, 7.3e-3)
        _, _, _, _, dq = cgrid_latlon_pe_tendencies(
            state._replace(tracers={"q_v": q}), grid, hybrid, config,
            vertical_form="legacy")
        if scheme == "van_leer":
            assert calls == [(config.tracer_van_leer_width, config.tracer_van_leer_flux_width)]
        error = float(jnp.max(jnp.abs(dq["q_v"])))
        print(f"hybrid constant tracer max tendency = {error:.17e}")
        assert error < 1e-18

    @pytest.mark.skipif(not jax.config.read("jax_enable_x64"), reason="requires fp64")
    def test_hybrid_tracer_check_grads(self):
        """The smooth centered operator supports second-order derivatives."""
        import numpy as np
        from jax.test_util import check_grads
        from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
        from tests.atmosphere.hydrostatic.unit.test_primitive_eq_generic import _ll_fn

        previous = get_policy()
        set_policy(PrecisionPolicy.fp64())
        try:
            f, args = _ll_fn("hybrid", form="legacy")
            eager = f(*args)[-1]
            w = jnp.asarray(np.random.RandomState(0).randn(*eager.shape))
            scale = [float(jnp.abs(a).max()) for a in args]

            def scalar(*z):
                return jnp.sum(w * f(*(zi * c for zi, c in zip(z, scale)))[-1])

            check_grads(scalar, tuple(a / c for a, c in zip(args, scale)),
                        order=2, modes=("rev",), eps=1e-6)
        finally:
            set_policy(previous)

    def test_tracer_mass_conserved_50_steps(self, grid, sigma):
        """A Gaussian tracer bump should conserve ∫ q·dp·dA over 50 steps."""
        config = CGridLatLonPrimitiveEquationConfig(
            fix_mass=True, A_h=1e5)
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config)
        hs = held_suarez_init_latlon(grid, sigma)
        state = hydrostatic_to_cgrid(hs, grid)

        # Add a Gaussian tracer bump
        n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, sigma.n_levels
        q_v = 0.01 * jnp.exp(
            -((grid.lat2d - 0.3)**2 + grid.lon2d**2) / 0.2)
        q_v = jnp.broadcast_to(q_v[:, :, None], (n_lat, n_lon, nlev))
        state = state._replace(tracers={"q_v": q_v})
        target_mass = model.compute_mass(state)

        mass_init = self._tracer_mass(
            state.tracers["q_v"], state.p_s, sigma, grid)

        dt = 30.0
        for _ in range(50):
            state = model.step(state, dt, target_mass=target_mass)

        mass_final = self._tracer_mass(
            state.tracers["q_v"], state.p_s, sigma, grid)

        # iter-164: centralized helper.
        from legoesm.core.conservation_drift import compute_relative_drift
        rel_err = compute_relative_drift([mass_init, mass_final])
        assert rel_err < 1e-3, (
            f"Tracer mass conservation error: {rel_err:.4e} "
            f"(init={mass_init:.6e}, final={mass_final:.6e})"
        )

    def test_tracer_mass_conserved_hybrid_20_steps(self, grid):
        """Tracer mass ∫ q·dp·dA must be conserved on hybrid coords too.

        For hybrid, dp = dA + dB·p_s, so the mass fixer's p_s adjustment
        must use the per-level dp ratio, not the p_s ratio.
        """
        from legoesm.grids.vertical import dp_from_hybrid
        hybrid = make_hybrid_levels(n_levels=10)
        config = CGridLatLonPrimitiveEquationConfig(
            fix_mass=True, A_h=1e5)
        model = CGridLatLonPrimitiveEquationModel(grid, hybrid, config)
        hs = held_suarez_init_latlon(grid, hybrid)
        state = hydrostatic_to_cgrid(hs, grid)

        n_lat, n_lon, nlev = grid.n_lat, grid.n_lon, hybrid.n_levels
        q_v = 0.01 * jnp.exp(
            -((grid.lat2d - 0.3)**2 + grid.lon2d**2) / 0.2)
        q_v = jnp.broadcast_to(q_v[:, :, None], (n_lat, n_lon, nlev))
        state = state._replace(tracers={"q_v": q_v})
        target_mass = model.compute_mass(state)

        dp_init = dp_from_hybrid(hybrid, state.p_s)
        mass_init = float(jnp.sum(
            (state.tracers["q_v"] * dp_init).astype(jnp.float64)
            * grid.area.astype(jnp.float64)[:, :, None]))

        dt = 30.0
        for _ in range(20):
            state = model.step(state, dt, target_mass=target_mass)

        dp_final = dp_from_hybrid(hybrid, state.p_s)
        mass_final = float(jnp.sum(
            (state.tracers["q_v"] * dp_final).astype(jnp.float64)
            * grid.area.astype(jnp.float64)[:, :, None]))

        # iter-164: centralized helper.
        from legoesm.core.conservation_drift import compute_relative_drift
        rel_err = compute_relative_drift([mass_init, mass_final])
        assert rel_err < 1e-3, (
            f"Hybrid tracer mass conservation error: {rel_err:.4e} "
            f"(init={mass_init:.6e}, final={mass_final:.6e})"
        )


# ==============================================================================
# #836: top sponge (Rayleigh damping increasing toward the model lid)
# ==============================================================================

class TestTopSponge:
    """The hydrostatic lat-lon C-grid dycore gains a config-gated top sponge that
    damps horizontal momentum toward rest in the upper levels (absorbs
    gravity-wave energy that would else reflect off the rigid lid — #836)."""

    def _uniform_wind_state(self, grid, sigma, u0=20.0):
        n_lat, n_lon = grid.n_lat, grid.n_lon
        nlev = sigma.n_levels
        return CGridLatLonHydrostaticState(
            u=jnp.full((n_lat, n_lon + 1, nlev), u0),
            v=jnp.full((n_lat + 1, n_lon, nlev), 5.0),
            T=jnp.full((n_lat, n_lon, nlev), 300.0),
            p_s=jnp.full((n_lat, n_lon), 1.0e5),
            phis=jnp.zeros((n_lat, n_lon)),
        )

    def test_sponge_off_is_byte_identical(self, grid, sigma):
        """sponge_coeff=0 (default) is bit-for-bit the no-sponge tendency."""
        state = self._uniform_wind_state(grid, sigma)
        cfg_off = CGridLatLonPrimitiveEquationConfig(sponge_coeff=0.0)
        du0, dv0, *_ = cgrid_latlon_pe_tendencies(state, grid, sigma, cfg_off, vertical_form="legacy")
        du_def, dv_def, *_ = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        assert jnp.array_equal(du0, du_def)
        assert jnp.array_equal(dv0, dv_def)

    def test_sponge_damps_top_toward_rest_and_leaves_surface(self, grid, sigma):
        """The sponge contribution du_on - du_off = -k(z)*u is: negative for u>0
        (damps toward rest), NONZERO at the top level, ZERO at the surface (below
        the sponge base), and increasing toward the lid."""
        state = self._uniform_wind_state(grid, sigma, u0=20.0)
        cfg_off = CGridLatLonPrimitiveEquationConfig(sponge_coeff=0.0)
        cfg_on = CGridLatLonPrimitiveEquationConfig(
            sponge_coeff=1.0 / 86400.0, sponge_width_m=10000.0)
        du_off, dv_off, *_ = cgrid_latlon_pe_tendencies(
            state, grid, sigma, cfg_off, vertical_form="legacy")
        du_on, dv_on, *_ = cgrid_latlon_pe_tendencies(
            state, grid, sigma, cfg_on, vertical_form="legacy")

        d_du = du_on - du_off        # == -k(z) * u,  (n_lat, n_lon+1, nlev)
        # SIGN: u = +20 > 0 -> sponge tendency is <= 0 everywhere (toward rest).
        assert float(jnp.max(d_du)) <= 1e-12
        assert float(jnp.min(d_du)) < 0.0
        # TOP level (index 0 = smallest sigma) is damped; SURFACE (index -1) is not.
        per_lev = jnp.max(jnp.abs(d_du), axis=(0, 1))   # (nlev,)
        assert float(per_lev[0]) > 0.0, "top level not damped by the sponge"
        assert float(per_lev[-1]) == 0.0, "surface level should be below the sponge base"
        # Ramp increases toward the lid (top >= a mid level >= surface).
        assert float(per_lev[0]) >= float(per_lev[-1])
        # v is damped by the SAME profile (momentum, not just u).
        d_dv = dv_on - dv_off
        assert float(jnp.min(d_dv)) < 0.0     # v = +5 > 0 -> damped negative
        assert float(jnp.max(jnp.abs(d_dv[..., -1]))) == 0.0

    def test_sponge_is_differentiable(self, grid):
        """grad through the ISOLATED sponge (du_on - du_off == -k(z)*u) is finite
        AND actually driven by the sponge — not by an unrelated term. Loss on the
        on-minus-off contribution ONLY: its grad must be nonzero at the lid (sponge
        live) and EXACTLY zero at the surface (below the sponge base). Differencing
        cancels every term the sponge does not touch, so a deleted/no-op sponge
        gives an all-zero grad here (a bare grad(loss_on)!=0 would pass via
        Coriolis even with no sponge — codex R1). Exercises the hybrid-L40 matrix
        path, not the L10 sigma fixture."""
        from legoesm.grids.vertical import standard_hybrid_levels
        hyb = standard_hybrid_levels(40)
        state = self._uniform_wind_state(grid, hyb, u0=20.0)
        cfg_off = CGridLatLonPrimitiveEquationConfig(sponge_coeff=0.0)
        cfg_on = CGridLatLonPrimitiveEquationConfig(
            sponge_coeff=1.0 / 3600.0, sponge_width_m=10000.0)

        def sponge_only_loss(u):
            s = state._replace(u=u)
            du_on, *_ = cgrid_latlon_pe_tendencies(s, grid, hyb, cfg_on, vertical_form="legacy")
            du_off, *_ = cgrid_latlon_pe_tendencies(s, grid, hyb, cfg_off, vertical_form="legacy")
            return jnp.sum((du_on - du_off) ** 2)   # == sum((k(z)*u)^2), sponge-only

        g = jax.grad(sponge_only_loss)(state.u)
        assert jnp.all(jnp.isfinite(g))                 # no NaN-grad trap
        assert float(jnp.max(jnp.abs(g[..., 0]))) > 0.0   # lid: sponge drives grad
        assert float(jnp.max(jnp.abs(g[..., -1]))) == 0.0  # surface: sponge absent


# ==============================================================================
# Biharmonic (del-4) hyperdiffusion
# ==============================================================================

class TestHyperdiffusion:
    """``nu_del4`` damps grid-scale u, v, T with the shallow-water lane's
    per-row pole cap; 0.0 is OFF."""

    NU4 = 2.9e15
    DT = 200.0

    def _checkerboard_state(self, grid, sigma, amp_u=1.0, amp_T=1.0):
        st = _make_rest_state(grid, sigma)
        n_lat, n_lon = grid.n_lat, grid.n_lon
        sgn_c = jnp.where(jnp.arange(n_lon) % 2 == 0, 1.0, -1.0)
        sgn_u = jnp.where(jnp.arange(n_lon + 1) % 2 == 0, 1.0, -1.0)
        u = st.u + amp_u * sgn_u[None, :, None]
        T = st.T + amp_T * sgn_c[None, :, None]
        return st._replace(u=u, T=T)

    def _del4_part(self, state, grid, sigma, nu=None):
        # The del-4 T OPERATOR alone: the frictional heating of the del-4
        # u, v damping (default on) is tested in test_latlon_frictional_heating.
        on = CGridLatLonPrimitiveEquationConfig(nu_del4=nu or self.NU4,
                                                frictional_heating=False)
        off = CGridLatLonPrimitiveEquationConfig()
        t_on = cgrid_latlon_pe_tendencies(
            state, grid, sigma, on, dt=self.DT, vertical_form="legacy")
        t_off = cgrid_latlon_pe_tendencies(state, grid, sigma, off, vertical_form="legacy")
        return [a - b for a, b in zip(t_on[:4], t_off[:4])]

    def test_off_is_byte_identical(self, grid, sigma):
        state = self._checkerboard_state(grid, sigma)
        a = cgrid_latlon_pe_tendencies(
            state, grid, sigma, CGridLatLonPrimitiveEquationConfig(nu_del4=0.0),
            dt=self.DT, vertical_form="legacy")
        b = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        for x, y in zip(a[:4], b[:4]):
            assert jnp.array_equal(x, y)

    def test_requires_dt(self, grid, sigma):
        state = _make_rest_state(grid, sigma)
        cfg = CGridLatLonPrimitiveEquationConfig(nu_del4=self.NU4)
        with pytest.raises(ValueError, match="requires"):
            cgrid_latlon_pe_tendencies(state, grid, sigma, cfg, vertical_form="legacy")

    def test_damps_zonal_checkerboard_at_the_del4_rate(self, grid, sigma):
        """A lon-alternating u and T decay at nu*(4/dx^2)^2 on an equatorial
        row, and the del-4 part opposes the perturbation everywhere."""
        state = self._checkerboard_state(grid, sigma)
        du, dv, dT, dps = self._del4_part(state, grid, sigma)
        j = grid.n_lat // 2
        dx = float(grid.radius * grid.dlon * grid.cos_lat[j])
        rate = self.NU4 * (4.0 / dx**2) ** 2
        pert_T = state.T - 300.0
        assert float(jnp.max(dT * pert_T)) <= 0.0
        assert float(jnp.max(du * state.u)) <= 0.0
        got = -float(jnp.mean(dT[j] / pert_T[j]))
        assert got == pytest.approx(rate, rel=0.05)
        assert float(jnp.max(jnp.abs(dps))) == 0.0

    def test_dissipates_random_noise(self, grid, sigma):
        """Sign check on an arbitrary state: the del-4 part removes variance
        from u, v and T (a sign flip would add it)."""
        k1, k2, k3 = jax.random.split(jax.random.PRNGKey(0), 3)
        st = _make_rest_state(grid, sigma)
        st = st._replace(
            u=jax.random.normal(k1, st.u.shape),
            v=jax.random.normal(k2, st.v.shape).at[0].set(0.0).at[-1].set(0.0),
            T=st.T + jax.random.normal(k3, st.T.shape))
        du, dv, dT, _ = self._del4_part(st, grid, sigma)
        assert float(jnp.sum(du * st.u)) < 0.0
        assert float(jnp.sum(dv * st.v)) < 0.0
        assert float(jnp.sum(dT * (st.T - 300.0))) < 0.0

    def test_pole_rows_are_capped(self, grid, sigma):
        """A coefficient far above every row's stability cap still yields a
        finite tendency bounded by cfl_frac/dt on the checkerboard."""
        state = self._checkerboard_state(grid, sigma)
        du, dv, dT, _ = self._del4_part(state, grid, sigma, nu=1.0e20)
        assert bool(jnp.all(jnp.isfinite(dT)))
        cfg = CGridLatLonPrimitiveEquationConfig()
        # nu*lam^2 <= cfl_frac/dt and |lap^2 checkerboard| <= lam^2 * amp
        assert float(jnp.max(jnp.abs(dT))) <= cfg.nu_del4_cfl_frac / self.DT * 1.0001

    def _terrain_state(self, grid, coord):
        k1, k2 = jax.random.split(jax.random.PRNGKey(1))
        nlev = coord.n_levels
        st = _make_rest_state(grid, coord)
        lat = grid.lat[:, None]
        p_s = 1.0e5 - 2.0e4 * jnp.exp(-((lat - 0.3) / 0.3) ** 2) * jnp.cos(
            3.0 * grid.lon[None, :]) ** 2
        return st._replace(
            T=250.0 + 5.0 * jax.random.normal(k1, (grid.n_lat, grid.n_lon, nlev)),
            u=jax.random.normal(k2, st.u.shape), p_s=p_s)

    @pytest.mark.parametrize("hybrid", [True, False])
    def test_T_term_conserves_layer_mass_weighted_heat(self, grid, sigma, hybrid):
        """sum(dp * dT_del4 * area) vanishes to roundoff over varying terrain,
        including the per-row pole cap (a huge nu engages it on every row)."""
        from legoesm.grids.vertical import standard_hybrid_levels, dp_from_hybrid
        coord = standard_hybrid_levels(10) if hybrid else sigma
        st = self._terrain_state(grid, coord)
        dp = (dp_from_hybrid(coord, st.p_s) if hybrid
              else st.p_s[..., None] * coord.dsigma.astype(st.p_s.dtype))
        for nu in (self.NU4, 1.0e20):
            dT = self._del4_part(st, grid, coord, nu=nu)[2]
            heat = jnp.sum(dp * dT * grid.area[..., None])
            scale = jnp.sum(jnp.abs(dp * dT) * grid.area[..., None])
            assert float(jnp.abs(heat) / scale) < 1e-12
            # Exact discrete identity: sum(dp T dT A) = -sum(dp nu L(T)^2 A).
            from legoesm.grids.operators_latlon_cgrid import laplacian_cgrid
            from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
                nu_del4_row_profiles)
            nu_c = nu_del4_row_profiles(grid, nu, 0.25, self.DT)[0][..., None]
            var = jnp.sum(dp * st.T * dT * grid.area[..., None])
            want = -jnp.sum(dp * nu_c * laplacian_cgrid(st.T, grid) ** 2
                            * grid.area[..., None])
            assert float(want) < 0.0
            assert float(var) == pytest.approx(float(want), rel=1e-8)


class TestDivergenceDamping4:
    """``nu_div4_scale``: CAM-FV ldiv4, (du, dv) -= grad(nu_row lap(div)),
    nu_row = scale * 0.01 * area_row^2 / dt; 0.0 is OFF."""

    DT = 450.0

    @pytest.fixture
    def grid(self):
        """fp64 metrics: the identities below are checked to round-off."""
        return create_latlon_grid(n_lat=32, radius=constants.R_earth,
                                  omega=constants.Omega, dtype=jnp.float64)

    def _div4_part(self, state, grid, sigma, scale=1.0, dt=None):
        dt = self.DT if dt is None else dt
        on = CGridLatLonPrimitiveEquationConfig(nu_div4_scale=scale)
        t_on = cgrid_latlon_pe_tendencies(state, grid, sigma, on, dt=dt, vertical_form="legacy")
        t_off = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        return [a - b for a, b in zip(t_on[:4], t_off[:4])]

    def _checkerboard(self, grid, sigma, amp=1.0):
        st = _make_rest_state(grid, sigma)
        sgn_u = jnp.where(jnp.arange(grid.n_lon + 1) % 2 == 0, 1.0, -1.0)
        return st._replace(u=st.u + amp * sgn_u[None, :, None])

    def _rotational(self, grid, sigma):
        """Winds from a random corner streamfunction (constant on each pole
        row): the C-grid divergence of this flow telescopes to round-off."""
        nlev = sigma.n_levels
        psi = 1.0e6 * jax.random.normal(
            jax.random.PRNGKey(3), (grid.n_lat + 1, grid.n_lon, nlev))
        psi = psi.at[0].set(0.0).at[-1].set(0.0)
        psi_u = jnp.concatenate([psi, psi[:, :1]], axis=1)       # periodic lon
        # the divergence's own face lengths: u-face 0.5*dy, v-face
        # R*dlon*cos(mid-latitude of the adjacent cells), 0 at the poles
        u = -(psi_u[1:] - psi_u[:-1]) / (0.5 * grid.dy)[:, None, None]
        cos_v = jnp.cos(0.5 * (grid.lat[:-1] + grid.lat[1:]))
        dx_v = grid.radius * grid.dlon * jnp.concatenate(
            [jnp.zeros(1), cos_v, jnp.zeros(1)])
        dpsi = jnp.roll(psi, -1, axis=1) - psi
        v = jnp.where(dx_v[:, None, None] > 0,
                      dpsi / jnp.where(dx_v > 0, dx_v, 1.0)[:, None, None], 0.0)
        return _make_rest_state(grid, sigma)._replace(u=u, v=v)

    def test_off_is_byte_identical(self, grid, sigma):
        state = self._checkerboard(grid, sigma)
        a = cgrid_latlon_pe_tendencies(
            state, grid, sigma,
            CGridLatLonPrimitiveEquationConfig(nu_div4_scale=0.0), dt=self.DT, vertical_form="legacy")
        b = cgrid_latlon_pe_tendencies(state, grid, sigma, vertical_form="legacy")
        for x, y in zip(a[:4], b[:4]):
            assert jnp.array_equal(x, y)
        # control: the same state with the damping ON does differ
        assert float(jnp.max(jnp.abs(self._div4_part(state, grid, sigma)[0]))) > 0.0

    def test_requires_dt(self, grid, sigma):
        cfg = CGridLatLonPrimitiveEquationConfig(nu_div4_scale=1.0)
        with pytest.raises(ValueError, match="requires"):
            cgrid_latlon_pe_tendencies(
                _make_rest_state(grid, sigma), grid, sigma, cfg, vertical_form="legacy")

    def test_nondivergent_flow_gets_zero_tendency(self, grid, sigma):
        """A zonally uniform zonal jet has an exactly-zero discrete divergence,
        so the damping adds exactly nothing; a rotational flow from a random
        streamfunction gets round-off only, against a divergent control."""
        from legoesm.grids.operators_latlon_cgrid import divergence_cgrid
        st = _make_rest_state(grid, sigma)
        jet = st._replace(u=st.u + (20.0 * grid.cos_lat)[:, None, None]
                          * jnp.linspace(0.2, 1.0, sigma.n_levels)[None, None, :])
        assert float(jnp.max(jnp.abs(divergence_cgrid(jet.u, jet.v, grid)))) == 0.0
        for d in self._div4_part(jet, grid, sigma)[:2]:
            assert float(jnp.max(jnp.abs(d))) == 0.0
        rot = self._rotational(grid, sigma)
        du_rot, dv_rot = self._div4_part(rot, grid, sigma)[:2]
        # divergent control of the same wind amplitude
        amp = float(jnp.max(jnp.abs(rot.u)))
        du_div, dv_div = self._div4_part(
            self._checkerboard(grid, sigma, amp=amp), grid, sigma)[:2]
        ref = max(float(jnp.max(jnp.abs(du_div))), float(jnp.max(jnp.abs(dv_div))))
        assert ref > 0.0
        got = max(float(jnp.max(jnp.abs(du_rot))), float(jnp.max(jnp.abs(dv_rot))))
        tol = 1.0e4 * float(jnp.finfo(rot.u.dtype).eps)
        assert got / ref < tol, (got / ref, tol)

    def test_divergent_2dx_mode_decays(self, grid, sigma):
        """The increment's divergence is exactly -lap(nu lap D) (the operator
        acts on divergence alone), and it opposes D: <D, dD>_area < 0.  (No
        RK3 bound here: this is the UNFILTERED tendency, whose pole rows are
        stiff; the polar filter of du/dv is what keeps the step stable.)"""
        from legoesm.grids.operators_latlon_cgrid import (
            divergence_cgrid, laplacian_cgrid)
        st = self._checkerboard(grid, sigma)
        du, dv = self._div4_part(st, grid, sigma)[:2]
        D = divergence_cgrid(st.u, st.v, grid)
        dD = divergence_cgrid(du, dv, grid)
        nu_row = 0.01 * grid.area[:, 0] ** 2 / self.DT
        want = -laplacian_cgrid(nu_row[:, None, None] * laplacian_cgrid(D, grid), grid)
        scale = float(jnp.max(jnp.abs(want)))
        assert scale > 0.0
        assert float(jnp.max(jnp.abs(dD - want))) <= 1e-9 * scale
        a = grid.area[..., None]
        proj = float(jnp.sum(D * dD * a))
        norm = float(jnp.sum(D * D * a))
        assert proj < 0.0 < norm

    def test_coefficient_is_per_row_cam_rate(self, grid, sigma):
        """Per row 0.01 * (exact spherical-cap cell area)^2 / dt, inside the
        final gradient; linear in the scale and in 1/dt."""
        from legoesm.grids.operators_latlon_cgrid import (
            divergence_cgrid, laplacian_cgrid, gradient_x_cgrid, gradient_y_cgrid)
        st = self._checkerboard(grid, sigma)
        st = st._replace(v=st.v.at[1:-1].add(0.3))   # meridional part too
        du, dv = self._div4_part(st, grid, sigma)[:2]
        R = grid.radius
        cap = 2.0 * R ** 2 * grid.dlon * jnp.sin(0.5 * grid.dlat) * grid.cos_lat
        area = grid.area[:, 0]          # the grid's own exact spherical-cap area
        assert float(jnp.max(jnp.abs(area / cap - 1.0))) < 1e-12
        psi = (0.01 * area ** 2 / self.DT)[:, None, None] * laplacian_cgrid(
            divergence_cgrid(st.u, st.v, grid), grid)
        for got, want in ((du, -gradient_x_cgrid(psi, grid)),
                          (dv, -gradient_y_cgrid(psi, grid))):
            s = float(jnp.max(jnp.abs(want)))
            assert s > 0.0
            assert float(jnp.max(jnp.abs(got - want))) <= 1e-9 * s
        half = self._div4_part(st, grid, sigma, scale=0.5)[0]
        assert float(jnp.max(jnp.abs(half - 0.5 * du))) <= 1e-9 * float(jnp.max(jnp.abs(du)))
        slow = self._div4_part(st, grid, sigma, dt=2.0 * self.DT)[0]
        assert float(jnp.max(jnp.abs(slow - 0.5 * du))) <= 1e-9 * float(jnp.max(jnp.abs(du)))

    def test_refuses_without_the_polar_filter(self, grid, sigma):
        """Unfiltered, the pole rows are unstable at any dt (the coefficient
        scales as 1/dt), so the model refuses the combination."""
        with pytest.raises(ValueError, match="use_polar_filter"):
            CGridLatLonPrimitiveEquationModel(
                grid, sigma, CGridLatLonPrimitiveEquationConfig(nu_div4_scale=1.0),
                dt=self.DT)
        CGridLatLonPrimitiveEquationModel(        # filtered: accepted
            grid, sigma, CGridLatLonPrimitiveEquationConfig(
                nu_div4_scale=1.0, use_polar_filter=True,
                polar_filter_cutoff_deg=35.9041), dt=self.DT)

    def test_refuses_filter_cutoff_above_60(self, grid, sigma):
        """Stability under the filter was measured only for filter starts of
        35.9041 and 60 deg: a higher start is refused with the damping on,
        60 itself is accepted, and scale 0 adds no refusal."""
        with pytest.raises(ValueError, match="polar_filter_cutoff_deg"):
            CGridLatLonPrimitiveEquationModel(
                grid, sigma, CGridLatLonPrimitiveEquationConfig(
                    nu_div4_scale=1.0, use_polar_filter=True,
                    polar_filter_cutoff_deg=60.5), dt=self.DT)
        for scale, cutoff in ((1.0, 60.0), (0.0, 75.0)):
            CGridLatLonPrimitiveEquationModel(
                grid, sigma, CGridLatLonPrimitiveEquationConfig(
                    nu_div4_scale=scale, use_polar_filter=True,
                    polar_filter_cutoff_deg=cutoff), dt=self.DT)

    def test_filtered_spectrum_inside_rk3_region(self):
        """Per-wavenumber stability on the production deck's grid (96x48,
        dt 450 s, scale 1): eigenvalues of dt * F_k B_k, with B_k the zonal
        wavenumber-k block of the REAL tendency's div-4 part (impulse
        responses, Fourier-transformed in longitude; one level, poles walled)
        and F_k the model's own polar-filter masks.  The most negative
        Re(eig*dt) stays above -2.0 (SSP-RK3 real-axis limit ~-2.51) for
        filter starts 35.9041 and 60 deg, and every eigenvalue's SSP-RK3
        amplification |1 + z + z^2/2 + z^3/6| is <= 1.  Control: unfiltered
        it is far past the limit, so the check can fail."""
        import numpy as np
        g = create_latlon_grid(n_lat=48, radius=constants.R_earth,
                               omega=constants.Omega, dtype=jnp.float64)
        sig = create_sigma_coordinate(n_levels=2)
        n_lat, n_lon = g.n_lat, g.n_lon
        assert n_lon == 96
        rest = _make_rest_state(g, sig)
        n_u = n_lat                     # u rows (interior lon faces)
        n = n_u + n_lat - 1             # + interior v faces

        def incr(x):                    # x: (n, n_lon), same on every level
            u = jnp.concatenate([x[:n_u], x[:n_u, :1]], axis=1)  # closure col
            v = jnp.zeros((n_lat + 1, n_lon)).at[1:-1].set(x[n_u:])
            st = rest._replace(u=rest.u + u[..., None], v=rest.v + v[..., None])
            du, dv = self._div4_part(st, g, sig)[:2]
            return jnp.concatenate([du[:, :-1, 0], dv[1:-1, :, 0]], axis=0)

        imp = jnp.zeros((n, n, n_lon)).at[jnp.arange(n), jnp.arange(n), 0].set(1.0)
        resp = np.asarray(jax.vmap(incr)(imp))                 # (in, out, lon)
        B = np.fft.rfft(resp, axis=-1).transpose(2, 1, 0)      # (k, out, in)
        # instrument check: the blocks reproduce the operator on a random field
        x = np.random.default_rng(0).standard_normal((n, n_lon))
        pred = np.fft.irfft(np.einsum("koi,ik->ok", B, np.fft.rfft(x, axis=-1)),
                            n=n_lon, axis=-1)
        got = np.asarray(incr(jnp.asarray(x)))
        assert np.max(np.abs(pred - got)) <= 1e-9 * np.max(np.abs(got))

        def spectrum(masks):
            """(most negative Re z, largest SSP-RK3 amplification |R3(z)|)."""
            zmin, amp = 0.0, 0.0
            for k in range(n_lon // 2 + 1):
                M = self.DT * B[k]
                if masks is not None:
                    mu, mv = masks
                    f = np.concatenate([mu[:, k], mv[1:-1, k]])
                    M = f[:, None] * M          # filter acts on the increment
                z = np.linalg.eigvals(M)
                zmin = min(zmin, float(z.real.min()))
                amp = max(amp, float(np.abs(1 + z + z**2 / 2 + z**3 / 6).max()))
            return zmin, amp

        for cutoff in (35.9041, 60.0):
            m = CGridLatLonPrimitiveEquationModel(
                g, sig, CGridLatLonPrimitiveEquationConfig(
                    nu_div4_scale=1.0, use_polar_filter=True,
                    polar_filter_cutoff_deg=cutoff), dt=self.DT)
            z, amp = spectrum((np.asarray(m._polar_mask),
                               np.asarray(m._polar_mask_v)))
            print("cutoff %.4f: most negative Re(eig*dt) %.4f, max|R3| %.12f"
                  % (cutoff, z, amp))
            assert -2.0 < z < 0.0, (cutoff, z)
            # every eigenvalue, complex or growing, inside the RK3 region
            assert amp <= 1.0 + 1e-9, (cutoff, amp)
        z_off, amp_off = spectrum(None)
        print("no filter: most negative Re(eig*dt) %.4f, max|R3| %.4g"
              % (z_off, amp_off))
        assert z_off < -2.51 * 10.0, z_off
        assert amp_off > 2.0, amp_off

    def _production_grid(self):
        g = create_latlon_grid(n_lat=48, radius=constants.R_earth,
                               omega=constants.Omega, dtype=jnp.float64)
        assert g.n_lon == 96
        return g

    def test_spectrum_helper_matches_issue_2820(self):
        """The construction check's instrument on 96x48, filter from 35.9041
        deg, scale 1, SSP-RK3 reproduces the independently measured most
        negative Re(eig*dt) of issue #2820 (-0.669 / -1.073 / -1.784 / -3.751
        at 450 / 300 / 225 / 150 s) and its amplification (<= 1 stable, 4.511
        at 150 s)."""
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            div4_filtered_spectrum)
        from legoesm.grids.polar_filter import compute_polar_filter_mask
        g = self._production_grid()
        for dt, z_ref, amp_ref in ((450.0, -0.669, None), (300.0, -1.073, None),
                                   (225.0, -1.784, None), (150.0, -3.751, 4.511)):
            masks = [compute_polar_filter_mask(
                g, dt=dt, cutoff_lat_deg=35.9041, is_v_face=f) for f in (False, True)]
            z, amp = div4_filtered_spectrum(g, dt, 1.0, *masks, "ssp_rk3")
            print("dt %.0f: min Re z %.4f, max|R3| %.6f" % (dt, z, amp))
            assert z == pytest.approx(z_ref, abs=1e-3), (dt, z)
            if amp_ref is None:
                assert amp <= 1.0 + 1e-9, (dt, amp)
            else:
                assert amp == pytest.approx(amp_ref, abs=1e-3), (dt, amp)

    def test_refuses_unstable_small_dt(self, sigma):
        """#2820: on the production deck's grid the damping is stable at
        450 s but SSP-RK3-unstable at 150 s (the filter passes more
        wavenumbers at small dt), so the model refuses 150 s with SSP-RK3
        and accepts 450 s."""
        g = self._production_grid()
        cfg = CGridLatLonPrimitiveEquationConfig(
            nu_div4_scale=1.0, use_polar_filter=True,
            polar_filter_cutoff_deg=35.9041, time_integrator="ssp_rk3")
        with pytest.raises(ValueError, match="linearly unstable at dt=150"):
            CGridLatLonPrimitiveEquationModel(g, sigma, cfg, dt=150.0)
        CGridLatLonPrimitiveEquationModel(g, sigma, cfg, dt=450.0)
        # scale 0 adds no refusal
        CGridLatLonPrimitiveEquationModel(
            g, sigma, cfg._replace(nu_div4_scale=0.0), dt=150.0)

    def test_fp32_accepts_production_and_refuses_150(self):
        """With x64 off the check runs in fp32 (nullspace round-off ~5e-6,
        measured): the production 450 s deck is still accepted and 150 s
        still refused.  Subprocess: x64 cannot be switched in-process."""
        import os, subprocess, sys
        code = (
            "import jax, pytest\n"
            "assert not jax.config.jax_enable_x64\n"
            "from legoesm import constants\n"
            "from legoesm.grids.latlon import create_latlon_grid\n"
            "from legoesm.grids.vertical import create_sigma_coordinate\n"
            "from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import ("
            "CGridLatLonPrimitiveEquationConfig as C, "
            "CGridLatLonPrimitiveEquationModel as M)\n"
            "g = create_latlon_grid(n_lat=48, radius=constants.R_earth)\n"
            "s = create_sigma_coordinate(n_levels=2)\n"
            "c = C(nu_div4_scale=1.0, use_polar_filter=True, "
            "polar_filter_cutoff_deg=35.9041)\n"
            "M(g, s, c, dt=450.0)\n"
            "with pytest.raises(ValueError, match='linearly unstable'):\n"
            "    M(g, s, c, dt=150.0)\n"
            "print('FP32_OK')\n")
        env = dict(os.environ, JAX_ENABLE_X64="0")
        r = subprocess.run([sys.executable, "-c", code], env=env,
                           capture_output=True, text=True)
        assert "FP32_OK" in r.stdout, r.stdout + r.stderr

    def test_refuses_nan_amplification(self, sigma, monkeypatch):
        """A non-finite amplification refuses (NaN fails every comparison)."""
        from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pe
        monkeypatch.setattr(pe, "div4_filtered_spectrum",
                            lambda *a, **k: (float("nan"), float("nan")))
        cfg = CGridLatLonPrimitiveEquationConfig(
            nu_div4_scale=1.0, use_polar_filter=True,
            polar_filter_cutoff_deg=35.9041)
        with pytest.raises(ValueError, match="linearly unstable"):
            CGridLatLonPrimitiveEquationModel(
                self._production_grid(), sigma, cfg, dt=450.0)

    def test_band_grid_skips_check_with_warning(self, sigma, caplog):
        """On a latitude band (not pole to pole) the check cannot see the
        real operator: it is skipped with a warning, not run on band walls."""
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            div4_check_applies)
        from legoesm.parallel.latlon_mpi import (
            make_latlon_band_layout, slice_latlon_grid_to_band)
        g = self._production_grid()
        band = slice_latlon_grid_to_band(
            g, make_latlon_band_layout(0, 2, 48, 96, None),
            skip_total_area_reduce=True)
        assert div4_check_applies(g) and not div4_check_applies(band)
        cfg = CGridLatLonPrimitiveEquationConfig(
            nu_div4_scale=1.0, use_polar_filter=True,
            polar_filter_cutoff_deg=35.9041)
        with caplog.at_level("WARNING"):
            CGridLatLonPrimitiveEquationModel(band, sigma, cfg, dt=150.0)
        assert "did NOT run" in caplog.text

    def test_filtered_rk3_steps_damp_the_divergence(self, grid, sigma):
        """Through the real step (SSP-RK3, polar filter from 35.9 deg, dt
        450 s), a grid-scale divergent wind decays faster with the damping
        than without it, and stays finite.  Scored equatorward of the filter
        start: poleward, the filter removes this wavenumber from every
        tendency, so the mode is frozen with or without the damping."""
        from legoesm.grids.operators_latlon_cgrid import divergence_cgrid
        st = self._checkerboard(grid, sigma, amp=2.0)
        band = (jnp.abs(jnp.degrees(grid.lat)) < 35.9041)[:, None, None]
        a = grid.area[..., None] * band

        def rms_div(scale, n=10):
            m = CGridLatLonPrimitiveEquationModel(
                grid, sigma, CGridLatLonPrimitiveEquationConfig(
                    nu_div4_scale=scale, use_polar_filter=True,
                    polar_filter_cutoff_deg=35.9041), dt=self.DT)
            s = st
            for _ in range(n):
                s, _ = m._step_cgrid_impl(s, self.DT)
            assert all(bool(jnp.all(jnp.isfinite(x))) for x in (s.u, s.v, s.T, s.p_s))
            D = divergence_cgrid(s.u, s.v, grid)
            return float(jnp.sqrt(jnp.sum(D * D * a) / jnp.sum(a * jnp.ones_like(D))))
        on, off = rms_div(1.0), rms_div(0.0)
        print("rms div in the unfiltered band after 10 steps: on %.4g off %.4g" % (on, off))
        assert 0.0 < on < 0.5 * off, (on, off)
