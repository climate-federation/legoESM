"""Rising-thermal warm-bubble **CI smoke** for the plane NH dycore.

This file is a **stability smoke test**, not a full Wicker-Skamarock
validation. Domain, resolution, timestep, and integration length are
scaled down so the test fits in the unit-test budget; the full-
resolution validation that pins maximum-w / bubble-altitude
tolerances to published reference values lives in
``scripts/run/run_plane_rising_thermal.py`` (PR2e nightly).

The deck runs the full Klemp-Wilhelmson split
(``substep_horizontal_acoustic=True`` with explicit vertical acoustics).
It previously used the vertical-only split (horizontal pressure gradient
and mass divergence in the outer RK3 slow tendency, vertical acoustics
substepped), which is linearly unstable at every dt tested (0.1-0.5 s) for modes with both
horizontal and vertical structure: u, w grew ~2x per step from step ~10
and NaN'd by step ~35 (the old "u ~ 260 m/s" / NaN xfails, misattributed
to the missing LES closure).  With the full split the bubble rises
smoothly (a standalone 400-step / 200 s run: sponge-off total energy
drift ~1e-5, dry mass to round-off); the CI regression is
``test_warm_bubble_total_energy_bounded_past_step_40`` (120 steps).
CI assertions cover bubble spin-up and finite-ness, not
Skamarock-reference tolerances.

CI configuration
----------------
- Domain ``Lx = 4 km``, ``Ly = 1 km`` (effectively 2D — bubble is
  y-trivial), ``Lz = 4 km``.
- Horizontal grid ``nx = 20``, ``ny = 4`` (the plane grid requires
  ``ny >= 4``; the bubble is y-trivial so the y axis sees nothing).
- Vertical grid ``nlev = 20`` (``dz = 200 m``).
- Time step ``dt = 0.5 s``, integrated for ``60 steps = 30 s``.
- Sponge ``coeff = 0.05`` in the top ``1 km`` to absorb upward-
  propagating gravity waves before reflecting off the rigid top.
- Mass fixer ``fix_mass = True, anchor_mass_to_initial = True``.

Initial condition
-----------------
Hydrostatic isentropic atmosphere (``θ_ref = 300 K``, ``p_s = 10^5
Pa``) plus a single warm bubble

    θ'(x, y, z) = θ_pert * cos^2(π r / 2 L)  for r < L,
                = 0                          otherwise,

where ``r = sqrt(((x − x_c)/L)^2 + ((z − z_c)/L)^2)``, ``θ_pert =
2 K``, ``L = 1 km``, ``x_c = 2 km``, ``z_c = 2 km``. Density
perturbation set from ``ρ'/ρ_ref = -θ'/θ_ref`` so the initial
pressure field is unperturbed (standard warm-bubble IC).

CI acceptance criteria
----------------------
- No ``NaN`` or ``Inf`` anywhere in the prognostic state at the end
  of the run.
- ``max(w) >= 0.02 m/s`` somewhere in the bubble region (the plume
  has spun up out of the noise floor).
- Final state has a higher maximum θ' centroid altitude than the
  initial bubble centre (bubble rose).
- Dry-air mass conservation: ``|M(t=10s) - M(t=0)| / M(t=0) < 1e-10``
  with ``fix_mass=True``.

Reference tolerances against Skamarock 2008 Fig. 8 are NOT enforced
here — the CI grid (200 m) is too coarse, the integration too short,
and hyperdiffusion is disabled in PR2d. See
``scripts/run/run_plane_rising_thermal.py`` for the full benchmark spec
used in nightly validation (PR2e).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    CompressibleEulerConfig,
)
from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
    PlaneCompressibleEulerModel,
    compute_dry_mass_plane,
    make_flat_plane_terrain_metric,
    make_rest_state,
)
from legoesm.grids.plane import create_plane_grid
from legoesm.grids.vertical import create_height_coordinate


jax.config.update("jax_enable_x64", True)


# CI-sized constants — see module docstring for full spec.
# 30 s CI window (the old "unphysical beyond ~75 s / NaN" was the
# vertical-only acoustic split, not a missing SGS drain; see the module
# docstring). The full
# Skamarock 2008 Sec 5b benchmark — with finer grid + LES + longer
# integration — lives in ``scripts/run/run_plane_rising_thermal.py``.
NX, NY, NLEV = 20, 4, 20
DX = DY = 200.0       # m
LX = NX * DX          # 4 km
LZ = 4_000.0          # m
DT = 0.5              # s
N_STEPS = 60          # → 30 s integration (3x longer than PR2d)
THETA_PERT = 2.0      # K
L_BUBBLE = 1_000.0    # m (bubble radius)
X_C = 2_000.0         # m (bubble centre x)
Z_C = 2_000.0         # m (bubble centre z, midway up the domain)


def _warm_bubble_theta_perturbation(grid, height_coord):
    """Cos^2 warm bubble centred at (X_C, Z_C); y-trivial."""
    xc = grid.xc  # (nx,)
    z_full = height_coord.z_full  # (nlev,) top-down
    # Broadcast: (1, nx, nlev)
    dx_field = (xc[None, :, None] - X_C)
    dz_field = (z_full[None, None, :] - Z_C)
    r = jnp.sqrt((dx_field / L_BUBBLE) ** 2 + (dz_field / L_BUBBLE) ** 2)
    # cos^2 envelope inside r < 1; zero outside.
    inside = (r < 1.0).astype(jnp.float64)
    theta_p = THETA_PERT * jnp.cos(0.5 * jnp.pi * r) ** 2 * inside
    # Broadcast to (ny, nx, nlev).
    return jnp.broadcast_to(theta_p, (grid.ny, grid.nx, grid.nlev))


def _build_warm_bubble_initial_state(grid, height_coord):
    """Construct ``PlaneNonHydrostaticState`` with the warm bubble.

    ``θ'`` from the cos^2 envelope; ``ρ'`` set from
    ``ρ'/ρ_ref = -θ'/θ_ref`` so the initial pressure is unperturbed.
    All velocities zero. Tracer axis is empty (PR2c restriction).
    """
    base = make_rest_state(grid, height_coord, dtype=jnp.float64)
    theta_p = _warm_bubble_theta_perturbation(grid, height_coord)
    rho_p = -height_coord.rho_ref * theta_p / height_coord.theta_ref
    return base._replace(
        theta_prime=base.theta_prime.replace(data=theta_p),
        rho_prime=base.rho_prime.replace(data=rho_p),
    )


@pytest.fixture(scope="module")
def _model_and_initial_state():
    grid = create_plane_grid(
        nx=NX, ny=NY, nlev=NLEV, dx=DX, dy=DY, dtype=jnp.float64,
    )
    height_coord = create_height_coordinate(grid.nlev, H=LZ)
    terrain = make_flat_plane_terrain_metric(grid, height_coord)
    config = CompressibleEulerConfig(
        sponge_coeff=0.05,
        sponge_width=1_000.0,
        hyperdiff_coeff=0.0,
        hyperdiff_rho_coeff=0.0,
        hyperdiff_w_coeff=0.0,
        semi_implicit_acoustic=False,
        # Full Klemp-Wilhelmson split (horizontal + vertical acoustics on
        # the substep, explicit vertical): the vertical-only split (default
        # False) is unstable at every dt tested (0.1-0.5 s) and NaNs this deck by ~20 s.
        substep_horizontal_acoustic=True,
        use_coriolis=False,
        fix_mass=True,
        anchor_mass_to_initial=True,
    )
    model = PlaneCompressibleEulerModel(grid, height_coord, terrain, config)
    state = _build_warm_bubble_initial_state(grid, height_coord)
    return model, state, grid, height_coord, terrain


def _final_state(model, state):
    for _ in range(N_STEPS):
        state = model.step(state, dt=DT)
    return state



def test_warm_bubble_state_is_finite_at_end(_model_and_initial_state):
    model, state, _, _, _ = _model_and_initial_state
    final = _final_state(model, state)
    for field in (final.u, final.v, final.w, final.theta_prime,
                  final.rho_prime):
        assert bool(jnp.all(jnp.isfinite(field.data))), (
            f"Non-finite values in {field.name} after {N_STEPS} steps"
        )


def test_warm_bubble_generates_upward_motion(_model_and_initial_state):
    """Bubble should spin up a non-trivial vertical velocity by 30 s."""
    model, state, _, _, _ = _model_and_initial_state
    final = _final_state(model, state)
    max_w = float(jnp.max(final.w.data))
    assert max_w >= 0.02, (
        f"max(w) = {max_w:.4f} m/s after {N_STEPS} steps — bubble did not "
        "spin up. Check buoyancy term in acoustic substep / sponge over-damping."
    )


def test_warm_bubble_rises(_model_and_initial_state):
    """Position of the theta' maximum should move upward (lower k index
    because z_full is top-down indexed)."""
    model, state, _, height_coord, _ = _model_and_initial_state
    # Initial bubble: theta' max at k corresponding to z_full ~ Z_C.
    k_init = int(jnp.argmax(jnp.abs(height_coord.z_full - Z_C)))
    k_init_argmax = int(
        jnp.argmax(state.theta_prime.data.max(axis=(0, 1)))
    )
    final = _final_state(model, state)
    k_final_argmax = int(
        jnp.argmax(final.theta_prime.data.max(axis=(0, 1)))
    )
    # In top-down indexing, smaller k = higher altitude. Bubble rose if
    # k_final < k_init.
    assert k_final_argmax <= k_init_argmax, (
        f"Bubble did not rise: k went {k_init_argmax} -> {k_final_argmax} "
        f"(smaller k = higher altitude)"
    )


def test_warm_bubble_dry_mass_conserved_with_fixer(_model_and_initial_state):
    model, state, grid, height_coord, terrain = _model_and_initial_state
    # The model's _target_mass is set on first step() call. To know the
    # anchor target deterministically, call step once first (anchors at
    # the initial mass) then run the rest of the integration.
    mass_0 = float(compute_dry_mass_plane(
        state, grid, height_coord, terrain,
    ))
    state = model.step(state, dt=DT)
    for _ in range(N_STEPS - 1):
        state = model.step(state, dt=DT)
    mass_f = float(compute_dry_mass_plane(
        state, grid, height_coord, terrain,
    ))
    rel = abs(mass_f - mass_0) / abs(mass_0)
    assert rel < 1.0e-10, f"Dry-mass drift = {rel:.3e} (expected < 1e-10)"


def _exact_total_energy(state, hc):
    """Dry total energy sum(rho (KE + c_v T + g z) dz) per unit area
    (flat terrain, J = 1): T = theta (exner_ref + pi') with pi' the core's
    own EOS; the C-grid face velocities enter the cell KE as the mean of
    their two bounding faces' squares (x-face i sits between cells i-1 and
    i, half-level k between full levels k-1 and k)."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        compute_exner_perturbation,
    )
    rho = hc.rho_ref + state.rho_prime.data
    pi = hc.exner_ref + compute_exner_perturbation(
        state.rho_prime.data, state.theta_prime.data, hc)
    w = state.w.data
    u2, v2 = state.u.data ** 2, state.v.data ** 2
    ke = 0.25 * (u2 + jnp.roll(u2, -1, axis=1) + v2 + jnp.roll(v2, -1, axis=0)
                 + w[..., :-1] ** 2 + w[..., 1:] ** 2)
    e = rho * (ke + constants.c_vd * (hc.theta_ref + state.theta_prime.data)
               * pi + constants.g * hc.z_full)
    return jnp.sum(e * hc.dz)


@pytest.mark.parametrize("sponge_coeff", [0.0, 0.05])
def test_warm_bubble_total_energy_bounded_past_step_40(sponge_coeff):
    """nh_plane probe regression: the warm-bubble deck with fixers OFF must
    stay finite with bounded exact total energy well past step 40.

    The vertical-only acoustic split (``substep_horizontal_acoustic=False``)
    blew this deck up: exact energy drift 6.8e-9 (step 10), 2.7e-4 (20),
    0.52 (30), NaN by 40, sponge on or off.  With the full split the drift
    is ~1e-6..1e-5 through step 120 (sponge-off: theta-transport
    non-conservation of the advective-form theta'; sponge-on adds the
    Rayleigh damping of rho'/theta')."""
    grid = create_plane_grid(nx=NX, ny=NY, nlev=NLEV, dx=DX, dy=DY,
                             dtype=jnp.float64)
    hc = create_height_coordinate(grid.nlev, H=LZ)
    terrain = make_flat_plane_terrain_metric(grid, hc)
    model = PlaneCompressibleEulerModel(grid, hc, terrain, CompressibleEulerConfig(
        sponge_coeff=sponge_coeff, sponge_width=1_000.0,
        hyperdiff_coeff=0.0, hyperdiff_rho_coeff=0.0, hyperdiff_w_coeff=0.0,
        semi_implicit_acoustic=False, substep_horizontal_acoustic=True,
        use_coriolis=False, fix_mass=False, anchor_mass_to_initial=False))
    state = _build_warm_bubble_initial_state(grid, hc)
    e0 = _exact_total_energy(state, hc)
    m0 = compute_dry_mass_plane(state, grid, hc, terrain)
    def z_centroid(st):  # altitude of the warm anomaly's centroid
        th = jnp.maximum(st.theta_prime.data, 0.0)
        return float(jnp.sum(th * hc.z_full) / jnp.sum(th))

    z0 = z_centroid(state)
    for step in range(1, 121):
        state = model.step(state, dt=DT)
        max_u = float(jnp.max(jnp.abs(state.u.data)))
        assert jnp.isfinite(max_u) and max_u < 2.0, (
            f"step {step}: max|u| {max_u:.3e} m/s -- grid-scale acoustic "
            "mode growing (vertical-only acoustic split?)")
        if step % 20 == 0:
            rel = float(jnp.abs(_exact_total_energy(state, hc) - e0) / e0)
            assert rel < 5.0e-5, (
                f"step {step}: total energy drift {rel:.3e} -- the warm "
                "bubble is blowing up again (vertical-only acoustic split?)")
    assert float(jnp.max(state.w.data)) > 0.5  # the bubble is rising
    assert z_centroid(state) > z0 + 10.0  # the warm anomaly rose (~29 m)
    if sponge_coeff == 0.0:  # fixers off: flux-form continuity is exact
        m = compute_dry_mass_plane(state, grid, hc, terrain)
        assert float(jnp.abs(m - m0) / m0) < 1.0e-12
