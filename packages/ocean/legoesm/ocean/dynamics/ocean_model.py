"""Ocean model class with split-explicit barotropic/baroclinic stepping.

Uses a proper ocean split-explicit scheme:
1. Compute 3D baroclinic tendencies (slow mode)
2. Update tracers (T, S) and 3D velocity with slow tendency
3. Run barotropic substeps (forward-backward) for free surface
4. Reconcile 3D velocities with updated barotropic mode

The barotropic solver is NOT wrapped inside RK3 stages (unlike the
atmospheric split-explicit scheme) because the barotropic solver
updates the SAME variables (eta, u, v) as the slow tendency. Wrapping
it in RK3 creates inconsistencies from the convex blending of
barotropic-updated states with un-updated states.

Supported discretization: ``"cdgrid"`` (C-D grid finite volume, the only
cubed-sphere implementation).

Deprecated aliases that silently map to ``"cdgrid"``:
``"centered"``, ``"finite_volume"``, ``"fv"``.
These emit ``DeprecationWarning`` and will be removed in a future release.

Public API: state_new = model.step(state, dt)
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
from legoesm.ocean.vertical import (
    OceanZStarCoordinate, compute_layer_thickness,
    layer_depth,
    rest_cell_depth,
)
from legoesm.ocean.state import OceanState, OceanConfig
from legoesm.core.field import Field
from legoesm.core.precision import cast, cast_pytree, resolve_dtype
from legoesm.timestepping.pytree_ops import pytree_increment
from legoesm.ocean import tracer_remainder
from legoesm.ocean.dynamics.ocean_pe_cdgrid import ocean_baroclinic_tendencies_cdgrid
from legoesm.ocean.dynamics.ocean_tendency_common import column_pressure_excess
from legoesm.ocean.dynamics.tracer_transport_cdgrid import (
    energy_released_by_volumes, transport_tracers_cdgrid,
)
from legoesm.ocean.eos import make_eos_fn
from legoesm.ocean.dynamics.barotropic_duo import (
    DuoBarotropicCore, barotropic_substeps_fv3duo,
)
from legoesm.ocean.frictional_heat import (
    column_heat_capacity, face_friction_loss, flush_heat_residual, potential_energy_of_mixing,
)
from legoesm.ocean.conservation import (
    ocean_conservation_fixer, ocean_global_sum,
)
from legoesm.ocean.physics.combined import make_ocean_physics

OCEAN_DISCRETIZATIONS = ["cdgrid"]

# Legacy discretization name mapping.  The Fourier-continuation A-grid backend
# ("fc_gram"/"fc_gram_cgrid") has been REMOVED — all cubed-sphere ocean
# discretizations are the FV3 C-D grid (the atmosphere-matching staggering).
_LEGACY_DISCRETIZATION_MAP = {
    "centered": "cdgrid",
    "finite_volume": "cdgrid",
    "fv": "cdgrid",
}


def _static_dt(dt):
    """Concrete ``dt`` as a Python float, ``None`` if absent or traced."""
    if dt is None or isinstance(dt, jax.core.Tracer):
        return None
    return float(dt)


class OceanModel:
    """Boussinesq hydrostatic ocean model on the cubed-sphere.

    Uses split-explicit time stepping:
    - Baroclinic (3D) tendencies computed once per step.
    - Forward-backward barotropic substeps for free surface.

    Parameters
    ----------
    grid : CubedSphereGrid
        Horizontal grid.
    z_coord : OceanZStarCoordinate
        Vertical coordinate.
    config : OceanConfig, optional
        Model configuration. Defaults to OceanConfig().
    discretization : str, optional
        Horizontal discretization. Only "cdgrid" (FV3 C-D grid) is supported.
        Legacy names ("centered", "finite_volume", "fv") are accepted with a
        deprecation warning.

    Example
    -------
    >>> grid = create_cubed_sphere(48, gnomonic="ed")
    >>> z_coord = create_ocean_z_star(50)
    >>> model = OceanModel(grid, z_coord)
    >>> state = rest_state_ocean(grid, z_coord)
    >>> state_new = model.step(state, dt=3600.0)
    """

    def __init__(
        self,
        grid: CubedSphereGrid,
        z_coord: OceanZStarCoordinate,
        config: OceanConfig | None = None,
        discretization: str = "cdgrid",
        cdgrid=None,
    ):
        # Map legacy discretization names with deprecation warning
        if discretization in _LEGACY_DISCRETIZATION_MAP:
            import warnings
            canonical = _LEGACY_DISCRETIZATION_MAP[discretization]
            warnings.warn(
                f"Ocean discretization {discretization!r} is deprecated; "
                f"use {canonical!r} instead. All cubed-sphere ocean "
                f"discretizations map to the C-D grid implementation.",
                DeprecationWarning,
                stacklevel=2,
            )
            discretization = canonical

        if discretization not in OCEAN_DISCRETIZATIONS:
            raise ValueError(
                f"Unknown ocean discretization {discretization!r}. "
                f"Options: {OCEAN_DISCRETIZATIONS}",
            )

        self.grid = grid
        self.z_coord = z_coord
        self.config = config or OceanConfig()
        self.discretization = "cdgrid"  # Only C-D grid supported
        self._validate_config(self.config)
        if not jax.config.jax_enable_x64:
            import warnings
            warnings.warn(
                "the cubed-sphere ocean without 64-bit sums (JAX_ENABLE_X64=1) loses "
                "3e-7 of its volume and 1.7 W/m2 of its energy in 40 steps, by rounding: "
                "single precision needs x64 on here", RuntimeWarning, stacklevel=2)

        # Build C-D grid.  For single-face panels, pass a pre-built cdgrid
        # via create_cubed_sphere_panel(return_cdgrid=True).
        if cdgrid is not None:
            self._cdgrid = cdgrid
        else:
            self._cdgrid = create_cubed_sphere_cdgrid(grid)

        # Cube barotropic on the FV3 duo core (the only cube SW core): the
        # free-surface mode runs on the certified duo km=1 acoustic stepper.
        # Built once (duo context + cell map); see ``barotropic_duo``.
        self._duo_baro = DuoBarotropicCore(grid, self.config)

        self._eos_fn = make_eos_fn(self.config.eos, self.config.eos_linear)
        # Build physics function if configured
        if self.config.physics is not None:
            # The run's EOS for the vertical-mixing closures (#2243), built
            # as the cube dynamics build theirs.
            self._physics_fn = make_ocean_physics(
                self.config.physics,
                eos_fn=self._eos_fn)
            self._surface_tracer_fn = make_ocean_physics(
                self.config.physics,
                eos_fn=self._eos_fn,
                surface_only=True)
        else:
            self._physics_fn = None
            self._surface_tracer_fn = None

    def _surface_tracer_gains(self, state, surface_forcing, dt, stages):
        """External heat [K m^3] and salt [PSU m^3] at the update's stages.

        Integrate each surface tracer rate against the fixed baroclinic
        geometry, excluding interior transport/mixing drift. Salt includes
        virtual freshwater dilution, real salt and restoring as implemented
        by the selected surface scheme; the cube has no freshwater eta source.
        """
        if self._surface_tracer_fn is None:
            return 0.0, 0.0
        _M = "ocean_diagnostics"
        h_old = cast(compute_layer_thickness(
            state.eta.data, state.H_bathy.data, self.z_coord,
            min_water_column_m=self.config.min_water_column_m),
            _M, "accumulate")
        wa = cast(self.grid.area * state.land_mask.data, _M, "accumulate")
        heat_gain = 0.0
        salt_gain = 0.0
        for st, w in stages:
            tend = self._surface_tracer_fn(
                st, self.grid, self.z_coord, surface_forcing, dt=dt)
            heat_gain = heat_gain + w * jnp.sum(
                wa[..., None] * h_old * cast(tend.dT_dt.data, _M, "accumulate"))
            salt_gain = salt_gain + w * jnp.sum(
                wa[..., None] * h_old * cast(tend.dS_dt.data, _M, "accumulate"))
        return ocean_global_sum(dt * jnp.stack([heat_gain, salt_gain]))

    @staticmethod
    def _validate_config(config: OceanConfig) -> None:
        """Validate configuration ranges early (fail fast)."""
        nonnegative = {
            "A_h": config.A_h,
            "K_h": config.K_h,
            "A_v": config.A_v,
            "K_v": config.K_v,
            "hyperdiff_coeff": config.hyperdiff_coeff,
            "barotropic_diffusion_alpha": config.barotropic_diffusion_alpha,
        }
        for name, value in nonnegative.items():
            if value < 0.0:
                raise ValueError(f"{name} must be >= 0, got {value!r}")

        if config.n_barotropic_substeps < 1:
            raise ValueError(
                "n_barotropic_substeps must be >= 1, got "
                f"{config.n_barotropic_substeps!r}",
            )
        if config.barotropic_diffusion_dt_ref <= 0.0:
            raise ValueError(
                "barotropic_diffusion_dt_ref must be > 0, got "
                f"{config.barotropic_diffusion_dt_ref!r}",
            )
        if config.min_water_column_m <= 0.0:
            raise ValueError(
                "min_water_column_m must be > 0, got "
                f"{config.min_water_column_m!r}",
            )
        if config.max_abs_eta_m <= 0.0:
            raise ValueError(f"max_abs_eta_m must be > 0, got {config.max_abs_eta_m!r}")
        if config.temperature_min_c > config.temperature_max_c:
            raise ValueError(
                "temperature_min_c must be <= temperature_max_c, got "
                f"{config.temperature_min_c!r} > {config.temperature_max_c!r}",
            )
        if config.salinity_min_psu > config.salinity_max_psu:
            raise ValueError(
                "salinity_min_psu must be <= salinity_max_psu, got "
                f"{config.salinity_min_psu!r} > {config.salinity_max_psu!r}",
            )
        if config.barotropic_staggering in ("fv3sw", "fv3edge"):
            raise ValueError(
                f"barotropic_staggering={config.barotropic_staggering!r} (the "
                "legacy FV3 C-D grid shallow-water core) is retired for the "
                "ocean; use 'fv3_duo' (the FV3 duo core) on a gnomonic_ed "
                "cube: create_cubed_sphere(n, gnomonic='ed')",
            )
        if config.barotropic_staggering in ("a_grid", "c_grid"):
            raise ValueError(
                f"barotropic_staggering={config.barotropic_staggering!r} is a "
                "non-duo cubed-sphere barotropic solver; on the cubed sphere "
                "only the FV3 duo core is used: barotropic_staggering="
                "'fv3_duo' (the default) on a gnomonic_ed cube, "
                "create_cubed_sphere(n, gnomonic='ed')",
            )
        if config.barotropic_staggering != "fv3_duo":
            raise ValueError(
                "barotropic_staggering must be 'fv3_duo', got "
                f"{config.barotropic_staggering!r}",
            )

    def _assert_runtime_invariants(self, state: OceanState) -> None:
        """Host-side runtime checks for debugging/regression hardening.

        All reductions are fused into a single ``jnp.stack`` and pulled
        to host with one ``np.asarray`` call so enabling
        ``enable_runtime_checks`` costs one GPU→host sync per step
        instead of 11.
        """
        u = state.u.data
        v = state.v.data
        T = state.T.data
        S = state.S.data
        eta = state.eta.data
        H_bathy = state.H_bathy.data
        mask = state.land_mask.data

        wet = mask > 0.5
        land = ~wet
        wet3 = wet[..., jnp.newaxis]
        land3 = jnp.broadcast_to(land[..., jnp.newaxis], u.shape)
        any_wet = jnp.any(wet)
        any_land = jnp.any(land)
        water_col = eta + H_bathy

        finite_ok = (
            jnp.all(jnp.isfinite(u))
            & jnp.all(jnp.isfinite(v))
            & jnp.all(jnp.isfinite(T))
            & jnp.all(jnp.isfinite(S))
            & jnp.all(jnp.isfinite(eta))
            & jnp.all(jnp.isfinite(H_bathy))
        )

        # Mask reductions so the safe scalars can be shipped together.
        T_wet = jnp.where(wet3, T, jnp.nan)
        S_wet = jnp.where(wet3, S, jnp.nan)
        eta_wet = jnp.where(wet, eta, 0.0)
        wc_wet = jnp.where(wet, water_col, jnp.inf)

        u_land = jnp.where(land3, u, 0.0)
        v_land = jnp.where(land3, v, 0.0)
        eta_land = jnp.where(land, eta, 0.0)

        _stats = jnp.stack([
            finite_ok.astype(eta.dtype),
            any_wet.astype(eta.dtype),
            any_land.astype(eta.dtype),
            jnp.min(wc_wet).astype(eta.dtype),
            jnp.max(jnp.abs(eta_wet)).astype(eta.dtype),
            jnp.nanmin(T_wet).astype(eta.dtype),
            jnp.nanmax(T_wet).astype(eta.dtype),
            jnp.nanmin(S_wet).astype(eta.dtype),
            jnp.nanmax(S_wet).astype(eta.dtype),
            jnp.max(jnp.abs(u_land)).astype(eta.dtype),
            jnp.max(jnp.abs(v_land)).astype(eta.dtype),
            jnp.max(jnp.abs(eta_land)).astype(eta.dtype),
        ])
        host = np.asarray(_stats)
        finite_ok_h = bool(host[0] > 0.5)
        any_wet_h = bool(host[1] > 0.5)
        any_land_h = bool(host[2] > 0.5)
        min_water_col = float(host[3]) if any_wet_h else float("inf")
        eta_abs = float(host[4]) if any_wet_h else 0.0
        T_min = float(host[5]) if any_wet_h else float("nan")
        T_max = float(host[6]) if any_wet_h else float("nan")
        S_min = float(host[7]) if any_wet_h else float("nan")
        S_max = float(host[8]) if any_wet_h else float("nan")
        max_land_u = float(host[9])
        max_land_v = float(host[10])
        max_land_eta = float(host[11])

        if not finite_ok_h:
            raise FloatingPointError("Ocean runtime check failed: non-finite state detected")
        if min_water_col < self.config.min_water_column_m:
            raise ValueError(
                "Ocean runtime check failed: water column too small. "
                f"min(eta+H_bathy)={min_water_col:.6g} m, "
                f"threshold={self.config.min_water_column_m:.6g} m",
            )
        if eta_abs > self.config.max_abs_eta_m:
            raise ValueError(
                "Ocean runtime check failed: |eta| exceeded threshold. "
                f"max|eta|={eta_abs:.6g} m, threshold={self.config.max_abs_eta_m:.6g} m",
            )
        if any_wet_h and (
            T_min < self.config.temperature_min_c
            or T_max > self.config.temperature_max_c
        ):
            raise ValueError(
                "Ocean runtime check failed: temperature out of bounds. "
                f"range=[{T_min:.3f}, {T_max:.3f}] C, "
                f"bounds=[{self.config.temperature_min_c:.3f}, "
                f"{self.config.temperature_max_c:.3f}] C",
            )
        if any_wet_h and (
            S_min < self.config.salinity_min_psu
            or S_max > self.config.salinity_max_psu
        ):
            raise ValueError(
                "Ocean runtime check failed: salinity out of bounds. "
                f"range=[{S_min:.3f}, {S_max:.3f}] PSU, "
                f"bounds=[{self.config.salinity_min_psu:.3f}, "
                f"{self.config.salinity_max_psu:.3f}] PSU",
            )
        if any_land_h and max(max_land_u, max_land_v, max_land_eta) > 1.0e-8:
            raise ValueError(
                "Ocean runtime check failed: land cells are not zero. "
                f"max(|u_land|,|v_land|,|eta_land|)="
                f"{max(max_land_u, max_land_v, max_land_eta):.3e}",
            )

    def tendencies(self, state: OceanState, surface_forcing=None, dt=None):
        """Compute baroclinic tendencies (pure function wrapper)."""
        return self._compute_tendencies(state, surface_forcing, dt)

    def _compute_tendencies(self, state: OceanState, surface_forcing=None,
                            dt=None, diffusion_dt=None):
        """Compute baroclinic tendencies on the C-D grid backend."""
        return ocean_baroclinic_tendencies_cdgrid(
            state, self.grid, self.z_coord,
            self._cdgrid, self.config,
            physics_fn=self._physics_fn,
            surface_forcing=surface_forcing,
            dt=dt,
            diffusion_dt=diffusion_dt,
        )

    def _centre_shear_rotation(self, state, u_exp, v_exp, dt, *, h=None):
        """Replace the forward-Euler planetary rotation of the shear in
        ``(u_exp, v_exp)`` by the time-centred one.

        Forward Euler multiplies the energy of the shear by ``1 + (f dt)^2``
        every step (0.5 % in 40 minutes at dt = 600 s).  Centred,
        ``u' = u'_exp + (f dt/2) k-rotation of (u'_new - u'_old)``, a 2x2 solve
        per cell, the rotation changes no energy.  The depth mean, which the
        barotropic solver rotates, is untouched.
        """
        if h is None:
            h = compute_layer_thickness(
                state.eta.data, state.H_bathy.data, self.z_coord,
                min_water_column_m=self.config.min_water_column_m)
        H = jnp.maximum(jnp.sum(h, axis=-1, keepdims=True), 1.0e-10)

        def mean(q):
            return jnp.sum(h * q, axis=-1, keepdims=True) / H

        b = 0.5 * dt * self.grid.f[..., None] * state.land_mask.data[..., None]
        u0, v0 = (q - mean(q) for q in (state.u.data, state.v.data))
        u_bar, v_bar = mean(u_exp), mean(v_exp)
        x, y = u_exp - u_bar - b * v0, v_exp - v_bar + b * u0
        det = 1.0 + b * b
        return u_bar + (x + b * y) / det, v_bar + (y - b * x) / det

    def step(self, state: OceanState, dt: float,
             surface_forcing=None) -> OceanState:
        """Advance one time step (see :meth:`_step`).  A concrete ``dt`` is also
        passed as a static copy: the no-flux tracer diffusion derives its
        substep count from it, while ``dt`` itself stays traced."""
        needs_dt = self.config.K_h > 0 and self.config.tracer_diffusion_no_flux_coast
        return self._step(state, dt, surface_forcing,
                          _static_dt(dt) if needs_dt else None)

    @partial(jax.jit, static_argnums=(0, 4))
    def _step(self, state: OceanState, dt: float,
              surface_forcing=None, diffusion_dt=None) -> OceanState:
        """Advance one time step using split-explicit stepping.

        1. Compute baroclinic (slow) tendencies at current state.
        2. Update T, S with slow tendency (forward Euler).
        3. Update 3D u, v with slow tendency (forward Euler).
        4. Run barotropic substeps to update eta and reconcile u, v; then
           transport T, S in flux form with the volumes these moved.
        5. Apply conservation fixers.

        Parameters
        ----------
        state : OceanState
            Current state.
        dt : float
            Time step [seconds].
        surface_forcing : OceanSurfaceForcing or None
            External atmospheric forcing (SW, heat, wind, freshwater).

        Returns
        -------
        OceanState : State after one time step.
        """
        stored = state
        state = cast_pytree(state, None, "compute")

        h_old = compute_layer_thickness(
            state.eta.data, state.H_bathy.data, self.z_coord,
            min_water_column_m=self.config.min_water_column_m)

        if getattr(self.config, "baroclinic_rk3", False):
            # --- 1-3. Baroclinic explicit update via 3-stage SSP-RK3 ---
            # Forward-Euler (else branch) cannot carry a realistic WOA cold-start
            # (violent geostrophic adjustment -> grid-scale blowup); SSP-RK3 on the
            # slow (baroclinic) u,v,T,S update closes that gap (mirrors the lat-lon
            # tripole RK3 fix). eta is held fixed through the stages — updated ONLY
            # by the barotropic substeps below, exactly as the Euler path. 3x cost.
            def _bc(st):
                return self._compute_tendencies(st, surface_forcing, dt, diffusion_dt)

            def _upd(st, k, a):  # st + a*dt*k for u,v,T,S
                return st._replace(
                    u=st.u.replace(data=st.u.data + a * dt * k.du_dt.data),
                    v=st.v.replace(data=st.v.data + a * dt * k.dv_dt.data),
                    T=st.T.replace(data=st.T.data + a * dt * k.dT_dt.data),
                    S=st.S.replace(data=st.S.data + a * dt * k.dS_dt.data),
                )

            def _comb(sa, sb, b):
                # (1-b)*sa + b*sb per field, in increment form: the weights
                # sum to one exactly, so heat and salt are not rescaled
                return sa._replace(**{
                    n: pytree_increment(getattr(sa, n), getattr(sb, n), b)
                    for n in ("u", "v", "T", "S")})

            k1 = _bc(state)
            s1 = _upd(state, k1, 1.0)
            k2 = _bc(s1)
            s2 = _comb(state, _upd(s1, k2, 1.0), 0.25)
            # state_mid = state + dt*(k1/6 + k2/6 + 2*k3/3)
            rk3_stages = ((state, 1.0 / 6.0), (s1, 1.0 / 6.0),
                          (s2, 2.0 / 3.0))
            k3 = _bc(s2)
            state_mid = _comb(state, _upd(s2, k3, 1.0), 2.0 / 3.0)
            tends = ((k1, 1.0 / 6.0), (k2, 1.0 / 6.0), (k3, 2.0 / 3.0))
        else:
            # --- 1. Baroclinic tendencies ---
            tend = self._compute_tendencies(state, surface_forcing, dt, diffusion_dt)

            # --- 2. Update tracers (forward Euler) ---
            state_mid = tracer_remainder.step(
                state, dt * tend.dT_dt.data, dt * tend.dS_dt.data)

            # --- 3. Update 3D velocity with slow tendency ---
            u_new, v_new = self._centre_shear_rotation(
                state, state.u.data + dt * tend.du_dt.data,
                state.v.data + dt * tend.dv_dt.data, dt, h=h_old)

            rk3_stages = ((state, 1.0),)
            tends = ((tend, 1.0),)
            state_mid = state_mid._replace(
                u=state.u.replace(data=u_new),
                v=state.v.replace(data=v_new),
            )

        # --- 3b. Friction's exact share of the kinetic energy change, as heat ---
        # (viscosity and drag; the barotropic solver adds its own losses),
        loss = sum(face_friction_loss(
            getattr(state, x).data, getattr(state_mid, x).data,
            dt * sum(b * getattr(k, f"d{x}_friction") for k, b in tends), h_old)
            for x in ("u", "v"))
        # ... less the potential energy mixing raised
        rest_depth = rest_cell_depth(state.H_bathy.data, self.z_coord)
        depth_old = layer_depth(h_old, state.eta.data)
        loss = loss - potential_energy_of_mixing(
            state.T.data, state.S.data, *(dt * h_old * sum(
                b * getattr(k, f"d{x}_mixing") for k, b in tends) for x in ("T", "S")),
            h_old, depth_old, self._eos_fn,
            self.config.rho_0, self.config.g)
        slot = (state.heat_residual if state.heat_residual is not None
                else state.eta.replace(data=jnp.zeros_like(state.eta.data),
                                       name="heat_residual", units="K m"))
        state_mid = state_mid._replace(heat_residual=slot.replace(
            data=slot.data + loss * state.land_mask.data / constants.c_sw))

        # --- 4. Barotropic substeps ---
        # eta is updated ONLY by the barotropic solver's continuity equation.
        # Do NOT pre-apply tend.deta_dt here — the barotropic solver computes
        # the same depth-integrated flux divergence, so pre-applying would
        # double-count the eta tendency.
        # Slow u/v tendency is already included in state_mid.
        state_new, vol_bt = barotropic_substeps_fv3duo(
            state_mid, dt, self.config.n_barotropic_substeps,
            self.grid, self.z_coord, self.config, self._duo_baro,
            return_transport=True,
        )

        # --- 4b. Heat and salt, in flux form with the solver's volumes ---
        # replaces the transport part of the update above, which knows
        # neither the new thickness nor the volumes (RULE 0)
        if self.config.tracer_advection_constant_preserving:
            mid = tracer_remainder.step(state, *(
                dt * sum(b * getattr(k, nm) for k, b in tends)
                for nm in ("dT_source", "dS_source")))
            q_mid = jnp.stack([mid.T.data, mid.S.data], axis=-1)
            change, mixing, volumes = transport_tracers_cdgrid(
                q_mid, state_new.u.data, state_new.v.data, state.eta.data,
                state_new.eta.data, state.H_bathy.data, state.land_mask.data,
                vol_bt, dt, self.grid, self.z_coord, self._cdgrid,
                self.config.min_water_column_m,
                rk3=getattr(self.config, "baroclinic_rk3", False), return_change=True)
            # Two exchanges with potential energy the flow has no part in, as
            # heat.  The limiters' mixing lifts water, and changes the density of
            # what it blends.  And the water releases surface and interior
            # potential energy through the faces, while the flow gained the work
            # of the pressure force, averaged from the corners, in the explicit
            # step and what the free-surface solve added: the difference holds
            # that solve's damping and its A-D-A round trip too, so it replaces
            # the part of them the solver returned.
            rho_0, g = self.config.rho_0, self.config.g
            eos_fn = self._eos_fn
            rho_prime, p_prime = column_pressure_excess(
                state.T.data, state.S.data, compute_layer_thickness(
                    jnp.zeros_like(state.eta.data), state.H_bathy.data, self.z_coord),
                eos_fn, rho_0, g, return_anomalies=True)
            p_surface = 0.5 * rho_0 * g * (state.eta.data + state_new.eta.data)
            missed = energy_released_by_volumes(
                volumes, rho_prime, p_prime + p_surface[..., None], rest_depth, g,
                self._cdgrid) / (rho_0 * self.grid.area)
            for x in ("u", "v"):
                old, mid_u, new = (getattr(q, x).data for q in (state, state_mid, state_new))
                work = dt * sum(b * getattr(k, f"d{x}_pressure") for k, b in tends)
                missed = missed - 0.5 * jnp.sum(h_old * (
                    work * (old + mid_u) + (new - mid_u) * (new + mid_u)), axis=-1)
            lifted = potential_energy_of_mixing(
                q_mid[..., 0], q_mid[..., 1], mixing[..., 0], mixing[..., 1], h_old,
                depth_old, eos_fn, rho_0, g)
            h_new = compute_layer_thickness(
                state_new.eta.data, state_new.H_bathy.data, self.z_coord,
                min_water_column_m=self.config.min_water_column_m)
            moved = tracer_remainder.step(
                mid, change[..., 0], change[..., 1], h=(h_old, h_new))
            state_new = state_new._replace(
                T=moved.T, S=moved.S, T_lo=moved.T_lo, S_lo=moved.S_lo,
                heat_residual=state_new.heat_residual.replace(
                    data=state_mid.heat_residual.data
                    + (missed - lifted) * state.land_mask.data / constants.c_sw))
        else:
            h_new = None

        # --- 5. Conservation fixers ---
        if self.config.use_conservation_fixer:
            # The fixer keeps the heat the ocean takes from outside (surface
            # forcing + penetrating shortwave, as the step applied it) and
            # removes transport drift. Salt uses the same stage quadrature
            # with the selected scheme's actual freshwater/salt/restoring rate.
            expected_dHeat, expected_dSalt = self._surface_tracer_gains(
                state, surface_forcing, dt, rk3_stages)
            # ``stored``: same values as ``state`` in the dtype that is kept, so
            # the budgets close in that dtype and the last cast is exact.
            state_new = ocean_conservation_fixer(
                tracer_remainder.whole(state_new), tracer_remainder.whole(stored),
                self.grid, self.z_coord, self.config,
                expected_dHeat=expected_dHeat,
                expected_dSalt=expected_dSalt,
            )
            h_new = None

        # --- 5b. Velocity ceiling (STATIC config gate) ---
        # Pragmatic stabiliser for the quasi-uniform cube: marginal seas
        # (Med/Aegean/Gulf) are sub-grid even at 1/4deg (the ORCA tripole refines
        # coasts, the cube cannot) -> their sharp WOA fronts spin up uncarriable
        # >10 m/s jets that blow the cold-start. Clipping |u|,|v| to a physical
        # ceiling bounds those spikes (open ocean |u|<ceiling is untouched), so the
        # run is stable for a CAVEATED open-ocean comparison (the capped marginal-sea
        # cells are non-physical -- like the lat-lon Arctic caveat). Documented band-aid
        # (docs/ocean/experiments/cubed_sphere_pgf_stability.md: clipping prevents NaN).
        if self.config.velocity_ceiling > 0.0:
            vmax = self.config.velocity_ceiling
            h = compute_layer_thickness(
                state_new.eta.data, state_new.H_bathy.data, self.z_coord,
                min_water_column_m=self.config.min_water_column_m)

            def ceiling(q):
                """RULE 0: the slower layers of the column take the momentum, each
                by its distance to the ceiling.  A column whose depth mean is above
                the ceiling moves at its depth mean."""
                kept = jnp.clip(q, -vmax, vmax)
                over = jnp.sum(h * (q - kept), axis=-1, keepdims=True)
                room = jnp.where(over > 0.0, vmax - kept, vmax + kept)
                space = jnp.sum(h * room, axis=-1, keepdims=True)
                taken = jnp.clip(over, -space, space)
                return (kept + room * taken / jnp.where(space > 0.0, space, 1.0)
                        + (over - taken) / jnp.sum(h, axis=-1, keepdims=True))

            u, v = ceiling(state_new.u.data), ceiling(state_new.v.data)
            # the kinetic energy this takes away is heat of the column
            clipped = 0.5 * jnp.sum(h * (
                state_new.u.data ** 2 - u ** 2 + state_new.v.data ** 2 - v ** 2), axis=-1)
            state_new = state_new._replace(
                u=state_new.u.replace(data=u), v=state_new.v.replace(data=v),
                heat_residual=state_new.heat_residual.replace(
                    data=state_new.heat_residual.data
                    + clipped * state.land_mask.data / constants.c_sw))

        # The losses above were divided by c_sw; warmer water also stands higher
        if h_new is None:
            h_new = compute_layer_thickness(
                state_new.eta.data, state_new.H_bathy.data, self.z_coord,
                min_water_column_m=self.config.min_water_column_m)
        capacity = column_heat_capacity(
            state_new.T.data, state_new.S.data, h_new, layer_depth(h_new, state_new.eta.data),
            self._eos_fn,
            self.config.rho_0, self.config.g)
        state_new = state_new._replace(heat_residual=state_new.heat_residual.replace(
            data=slot.data + (state_new.heat_residual.data - slot.data)
            * constants.c_sw / capacity))
        # RULE 0: frictional heat the storage dtype cannot yet resolve stays
        # in heat_residual instead of being rounded away by the cast below
        state_new = flush_heat_residual(state_new, self.z_coord, self.config,
                                        resolve_dtype(None, "storage"))
        state_new = tracer_remainder.settle(state_new, resolve_dtype(None, "storage"))

        # ``allow_downcast=True`` is required here so the output state
        # matches the user-provided input dtype.  Without it the
        # ``cast_pytree(..., "compute")`` upcast at the top of ``step``
        # silently ratchets fp32 inputs to fp64 outputs under
        # ``JAX_ENABLE_X64``, breaking ``jax.lax.scan`` carry-dtype
        # invariants and any downstream consumer that expects
        # the storage-precision policy to be respected.
        return cast_pytree(state_new, None, "storage", allow_downcast=True)

    def step_checked(self, state: OceanState, dt: float,
                     surface_forcing=None) -> OceanState:
        """Advance one timestep and optionally apply host-side runtime checks."""
        state_new = self.step(state, dt, surface_forcing)
        if self.config.enable_runtime_checks:
            self._assert_runtime_invariants(state_new)
        return state_new

    def integrate(
        self,
        state: OceanState,
        duration: float,
        dt: float,
        save_every: int = 1,
    ) -> tuple[OceanState, list[OceanState]]:
        """Integrate forward for a given duration.

        Parameters
        ----------
        state : OceanState
            Initial state.
        duration : float
            Total integration time [seconds].
        dt : float
            Time step [seconds].
        save_every : int
            Save state every N steps.

        Returns
        -------
        final_state : OceanState
        trajectory : list of OceanState
        """
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt!r}")
        if duration < 0.0:
            raise ValueError(f"duration must be >= 0, got {duration!r}")
        if save_every < 1:
            raise ValueError(f"save_every must be >= 1, got {save_every!r}")

        n_steps = int(duration / dt)
        if duration > 0.0 and n_steps < 1:
            raise ValueError(
                "integration has zero steps; increase duration or reduce dt "
                f"(duration={duration!r}, dt={dt!r})",
            )
        trajectory = [state]
        step_fn = self.step_checked if self.config.enable_runtime_checks else self.step

        for i in range(n_steps):
            state = step_fn(state, dt)
            if (i + 1) % save_every == 0:
                trajectory.append(state)

        return state, trajectory

    def integrate_scan(
        self,
        state: OceanState,
        n_steps: int,
        dt: float,
    ) -> tuple[OceanState, OceanState]:
        """Integrate using jax.lax.scan (differentiable, JIT-friendly).

        Parameters
        ----------
        state : OceanState
            Initial state.
        n_steps : int
            Number of time steps.
        dt : float
            Time step [seconds].

        Returns
        -------
        final_state : OceanState
        trajectory : OceanState (stacked, each leaf shape (n_steps, ...))
        """
        if self.config.enable_runtime_checks:
            raise ValueError(
                "integrate_scan does not support host-side runtime checks. "
                "Use integrate() or disable enable_runtime_checks.",
            )
        if n_steps < 0:
            raise ValueError(f"n_steps must be >= 0, got {n_steps!r}")
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt!r}")

        if state.heat_residual is None:
            # the step returns a heat_residual Field; seed it so the scan
            # carry keeps one pytree structure
            state = state._replace(heat_residual=Field(
                data=jnp.zeros_like(state.eta.data), name="heat_residual",
                dims=state.eta.dims, units="K m"))

        def scan_fn(state, _):
            new_state = self.step(state, dt)
            return new_state, new_state

        final_state, trajectory = jax.lax.scan(
            scan_fn, state, xs=None, length=n_steps,
        )
        return final_state, trajectory
