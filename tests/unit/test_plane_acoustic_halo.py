"""The acoustic loop of the plane core: with and without a halo layout, and
against independently written stencils.

At ``layout.n_ranks == 1`` the packed halo exchange devolves to
``jnp.pad(mode='wrap')``, so :func:`plane_acoustic_substeps` with a layout must
reproduce the call without one. Multi-rank correctness is covered by
``tests/distributed/test_plane_acoustic_halo_mpi.py`` under ``mpirun``.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
    CompressibleEulerConfig,
)
from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
    PlaneCompressibleEulerModel,
    make_flat_plane_terrain_metric,
    make_rest_state,
    plane_acoustic_substeps,
    plane_compressible_euler_slow_tendencies,
    validate_plane_config,
)
from legoesm.atmosphere.dynamics.les.compressible_euler_plane_halo import (
    plane_compressible_euler_slow_tendencies_halo,
)
from legoesm.grids.plane import create_plane_grid
from legoesm.grids.vertical import create_height_coordinate
from legoesm.parallel.plane_mpi import make_plane_pencil_layout

jax.config.update("jax_enable_x64", True)

_NY, _NX, _NLEV = 6, 8, 10


def _setup(moist=False, beta_oc=0.0, semi_implicit=True):
    grid = create_plane_grid(
        nx=_NX, ny=_NY, nlev=_NLEV, dx=1000.0, dy=2000.0,
        dtype=jnp.float64,
    )
    hc = create_height_coordinate(_NLEV, H=20_000.0)
    tm = make_flat_plane_terrain_metric(grid, hc)
    cfg = CompressibleEulerConfig(
        semi_implicit_acoustic=semi_implicit,
        substep_horizontal_acoustic=True,
        acoustic_off_centering=beta_oc,
        n_acoustic_substeps=4,
        smagorinsky_cs=0.0,
        moist_buoyancy=moist,
    )
    rest = make_rest_state(grid, hc, dtype=jnp.float64)
    keys = jax.random.split(jax.random.PRNGKey(7), 6)
    state = rest._replace(
        u=rest.u.replace(
            data=0.1 * jax.random.normal(keys[0], rest.u.data.shape)),
        v=rest.v.replace(
            data=0.1 * jax.random.normal(keys[1], rest.v.data.shape)),
        w=rest.w.replace(
            data=0.01 * jax.random.normal(keys[2], rest.w.data.shape)),
        theta_prime=rest.theta_prime.replace(
            data=0.5 * jax.random.normal(
                keys[3], rest.theta_prime.data.shape)),
        rho_prime=rest.rho_prime.replace(
            data=0.001 * jax.random.normal(
                keys[4], rest.rho_prime.data.shape)),
    )
    if moist:
        tr = 1e-3 * jax.random.uniform(keys[5], (_NY, _NX, _NLEV, 3))
        state = state._replace(tracers=state.tracers.replace(data=tr))
    layout = make_plane_pencil_layout(
        rank=0, n_ranks=1, n_ranks_y=1, n_ranks_x=1,
        ny_global=_NY, nx_global=_NX,
    )
    return grid, hc, tm, cfg, state, layout


def _run_both(grid, hc, tm, cfg, state, layout, n_sub=4, dt_s=0.5):
    serial = plane_acoustic_substeps(
        state, dt_s, n_sub, hc, tm, cfg, grid)
    halo = plane_acoustic_substeps(
        state, dt_s, n_sub, hc, tm, cfg, grid, layout=layout)
    return serial, halo


@pytest.mark.parametrize("semi_implicit, beta_oc",
                         [(True, 0.0), (True, 0.1), (False, 0.0), (False, 0.1)])
def test_si_horizontal_halo_matches_serial_single_rank(beta_oc, semi_implicit):
    grid, hc, tm, cfg, state, layout = _setup(
        beta_oc=beta_oc, semi_implicit=semi_implicit)
    serial, halo = _run_both(grid, hc, tm, cfg, state, layout)
    for name in ("u", "v", "w", "theta_prime", "rho_prime"):
        np.testing.assert_allclose(
            np.asarray(getattr(halo, name).data),
            np.asarray(getattr(serial, name).data),
            rtol=0.0, atol=1e-13, err_msg=name,
        )


def test_si_horizontal_halo_matches_serial_moist():
    """Moist buoyancy leg: frozen SAM b_moist applied each substep."""
    grid, hc, tm, cfg, state, layout = _setup(moist=True)
    serial, halo = _run_both(grid, hc, tm, cfg, state, layout)
    for name in ("u", "v", "w", "theta_prime", "rho_prime"):
        np.testing.assert_allclose(
            np.asarray(getattr(halo, name).data),
            np.asarray(getattr(serial, name).data),
            rtol=0.0, atol=1e-13, err_msg=name,
        )
    # tracers unchanged by the acoustic loop
    np.testing.assert_array_equal(
        np.asarray(halo.tracers.data), np.asarray(state.tracers.data),
    )


@pytest.mark.parametrize("semi_implicit", [True, False])
def test_slow_tendency_halo_gates_pg_and_continuity(semi_implicit):
    """With substep_horizontal_acoustic=True the halo slow tendency must
    drop the horizontal PG + continuity exactly like the serial one —
    anything else double-counts once the halo acoustic substep runs
    (implicit or explicit vertical leg alike)."""
    grid, hc, tm, cfg, state, layout = _setup(semi_implicit=semi_implicit)
    serial = plane_compressible_euler_slow_tendencies(
        state, grid, hc, tm, cfg,
    )
    halo = plane_compressible_euler_slow_tendencies_halo(
        state, grid, hc, tm, cfg, layout,
    )
    for name in ("du_dt", "dv_dt", "dw_dt", "dtheta_prime_dt",
                 "drho_prime_dt"):
        np.testing.assert_allclose(
            np.asarray(getattr(halo, name).data),
            np.asarray(getattr(serial, name).data),
            rtol=0.0, atol=1e-13, err_msg=name,
        )
    # continuity fully substepped ⇒ with sponge + hyperdiff off, the
    # slow rho' tendency is exactly zero
    cfg_nosponge = cfg._replace(sponge_coeff=0.0, hyperdiff_rho_coeff=0.0)
    halo_ns = plane_compressible_euler_slow_tendencies_halo(
        state, grid, hc, tm, cfg_nosponge, layout,
    )
    assert float(jnp.max(jnp.abs(halo_ns.drho_prime_dt.data))) == 0.0


def test_full_split_explicit_vertical_uses_explicit_column_kernel():
    """substep_horizontal_acoustic with semi_implicit_acoustic=False is the
    vertically-explicit full split (Klemp-Wilhelmson; CM1 psolver=2): it
    validates, and its vertical leg is exactly the explicit
    acoustic_column_kernel (horizontal PG/divergence zero on a horizontally
    uniform state), not the tridiagonal SI kernel."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        acoustic_column_kernel,
    )
    grid, hc, tm, cfg, state, _ = _setup(semi_implicit=False)
    validate_plane_config(cfg)
    col = lambda f: jnp.broadcast_to(f.data[:1, :1], f.data.shape)  # noqa: E731
    state = state._replace(
        u=state.u.replace(data=jnp.zeros_like(state.u.data)),
        v=state.v.replace(data=jnp.zeros_like(state.v.data)),
        w=state.w.replace(data=col(state.w).at[..., 0].set(0.0)
                          .at[..., -1].set(0.0)),
        theta_prime=state.theta_prime.replace(data=col(state.theta_prime)),
        rho_prime=state.rho_prime.replace(data=col(state.rho_prime)))
    out = plane_acoustic_substeps(state, 0.5, 1, hc, tm, cfg, grid)
    w, _, rho = acoustic_column_kernel(
        state.w.data, state.theta_prime.data, state.rho_prime.data, hc,
        tm.jacobian, 0.5, 0.0, cfg.g)
    np.testing.assert_array_equal(np.asarray(out.w.data), np.asarray(w))
    np.testing.assert_allclose(np.asarray(out.rho_prime.data),
                               np.asarray(rho), rtol=0, atol=1e-16)
    # theta rides that mass flux: rho theta in flux form, centred faces, plus
    # the heat of the substep's own energy error, second order in dt (4e-8)
    rho_old = np.asarray(hc.rho_ref + state.rho_prime.data)
    th_old = np.asarray(hc.theta_ref + state.theta_prime.data)
    flux = np.zeros(w.shape)
    flux[..., 1:-1] = 0.5 * (rho_old[..., 1:] + rho_old[..., :-1]) * np.asarray(
        w)[..., 1:-1]
    flux[..., 1:-1] *= 0.5 * (th_old[..., 1:] + th_old[..., :-1])
    rho_th = rho_old * th_old - 0.5 * (
        flux[..., :-1] - flux[..., 1:]) / np.asarray(hc.dz)
    np.testing.assert_allclose(
        np.asarray(out.theta_prime.data + hc.theta_ref),
        rho_th / np.asarray(hc.rho_ref + rho), rtol=1e-7, atol=0)
    assert float(jnp.max(jnp.abs(out.u.data))) == 0.0


def test_full_split_explicit_horizontal_legs_manufactured():
    """One explicit full-split substep on a 3-D non-uniform state, checked
    against independently written C-grid stencils: u, v forward by the
    pressure difference over the face density, -(dp/dx) / mean(rho), with the
    substep-start state; rho' = vertical
    kernel result - dt * div(rho_face u_new) (explicit np.roll indexing,
    x-face i between cells i-1 and i); returned mass fluxes are the
    dt-weighted face fluxes that close that rho' increment exactly."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        acoustic_column_kernel,
        compute_exner_perturbation,
    )
    grid, hc, tm, cfg, state, _ = _setup(semi_implicit=False)
    cfg = cfg._replace(sponge_coeff=0.0)
    dt_s = 0.3
    out, (fx, fy, push_x, push_y) = plane_acoustic_substeps(
        state, dt_s, 1, hc, tm, cfg, grid, return_mass_flux=True)
    rho = np.asarray(hc.rho_ref + state.rho_prime.data)
    pi = np.asarray(hc.exner_ref + compute_exner_perturbation(
        state.rho_prime.data, state.theta_prime.data, hc))
    p = constants.p_ref * pi ** (constants.c_pd / constants.R_d)
    dx, dy = float(grid.dx), float(grid.dy)
    xm = lambda a: np.roll(a, 1, axis=1)  # noqa: E731  cell i-1
    ym = lambda a: np.roll(a, 1, axis=0)  # noqa: E731  cell j-1
    want_x, want_y = -dt_s * (p - xm(p)) / dx, -dt_s * (p - ym(p)) / dy
    u_new = np.asarray(state.u.data) + want_x / (0.5 * (rho + xm(rho)))
    v_new = np.asarray(state.v.data) + want_y / (0.5 * (rho + ym(rho)))
    np.testing.assert_allclose(np.asarray(out.u.data), u_new, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(out.v.data), v_new, rtol=0, atol=1e-12)
    Fx = 0.5 * (rho + xm(rho)) * u_new
    Fy = 0.5 * (rho + ym(rho)) * v_new
    div = ((np.roll(Fx, -1, axis=1) - Fx) / dx
           + (np.roll(Fy, -1, axis=0) - Fy) / dy)
    _, _, rho_vert = acoustic_column_kernel(
        state.w.data, state.theta_prime.data, state.rho_prime.data, hc,
        tm.jacobian, dt_s, 0.0, cfg.g)
    np.testing.assert_allclose(np.asarray(out.rho_prime.data),
                               np.asarray(rho_vert) - dt_s * div,
                               rtol=0, atol=1e-15)
    np.testing.assert_allclose(np.asarray(fx), dt_s * Fx, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(np.asarray(fy), dt_s * Fy, rtol=1e-12, atol=1e-13)
    assert float(np.max(np.abs(div))) > 0.0
    # The pressure push is that difference: it moves no net momentum.
    for push, want in ((push_x, want_x), (push_y, want_y)):
        push = np.asarray(push)
        np.testing.assert_allclose(push, want, rtol=0, atol=1e-10 * np.abs(want).max())
        assert abs(push.sum()) < 1e-10 * np.abs(push).sum()


@pytest.mark.parametrize("semi_implicit", [True, False])
def test_off_centering_damps_sound_and_returns_the_heat(semi_implicit):
    """acoustic_off_centering takes kinetic energy out of a sound wave without
    touching the total energy, the mass or the momentum. (The old form scaled
    continuity by 1 + beta: mass moved faster than the wind.)"""
    from legoesm import constants
    grid, hc, tm, cfg, state, _ = _setup(semi_implicit=semi_implicit)
    k = 2 * np.pi * jnp.arange(_NX) / _NX
    calm = make_rest_state(grid, hc, dtype=jnp.float64)
    rho1 = 1e-3 * jnp.cos(k)[None, :, None] * hc.rho_ref
    # adiabatic: rho theta moves with rho at fixed theta
    start = calm._replace(rho_prime=calm.rho_prime.replace(
        data=jnp.broadcast_to(rho1, calm.rho_prime.data.shape)))

    def run(beta):
        s = plane_acoustic_substeps(
            start, 0.5, 60, hc, tm, cfg._replace(acoustic_off_centering=beta),
            grid)
        rho = hc.rho_ref + s.rho_prime.data
        rho_x = 0.5 * (rho + jnp.roll(rho, 1, axis=1))
        rho_h = 0.5 * (rho[..., 1:] + rho[..., :-1])
        ke = 0.5 * jnp.sum(rho_x * s.u.data ** 2) + 0.5 * jnp.sum(
            rho_h * s.w.data[..., 1:-1] ** 2)
        pi = (constants.R_d * rho * (hc.theta_ref + s.theta_prime.data)
              / constants.p_ref) ** (constants.R_d / constants.c_vd)
        total = ke + jnp.sum(rho * (
            constants.c_vd * pi * (hc.theta_ref + s.theta_prime.data)
            + cfg.g * hc.z_full))
        available = ke + 0.5 * jnp.sum((constants.c_pd * hc.theta_ref / 340.0
                                        * (pi - hc.exner_ref)) ** 2 * hc.rho_ref)
        return (float(available), float(total), float(jnp.sum(rho)),
                float(jnp.sum(rho_x * s.u.data) / jnp.sum(rho)))

    free, damped = run(0.0), run(0.1)
    lost = free[0] - damped[0]
    assert lost > 0.03 * free[0]                         # it damps
    # and the heat is back (the implicit leg loses a little by itself: compare
    # with the undamped run, not with the start)
    assert abs(damped[1] - free[1]) < 0.02 * lost
    np.testing.assert_allclose(damped[2], free[2], rtol=1e-14)
    assert abs(damped[3]) < 1e-12


@pytest.mark.parametrize("semi_implicit,beta", [
    (True, 0.0), (True, 0.3), (False, 0.0), (False, 0.3)])
def test_sound_step_limit_is_where_the_step_blows_up(semi_implicit, beta):
    """:func:`acoustic_substep_courant` = 1 separates growth from decay of the
    grid-scale sound wave, off-centred or not; ``step`` warns above it."""
    from legoesm.atmosphere.dynamics.shared.cfl_diagnostic import (
        acoustic_substep_courant,
    )
    grid, hc, tm, cfg, _, _ = _setup(semi_implicit=semi_implicit)
    cfg = cfg._replace(acoustic_off_centering=beta, sponge_coeff=0.0)
    calm = make_rest_state(grid, hc, dtype=jnp.float64)
    noise = jnp.asarray(np.random.default_rng(0).standard_normal(
        calm.rho_prime.data.shape))
    start = calm._replace(rho_prime=calm.rho_prime.replace(data=1e-9 * noise))
    unit = float(acoustic_substep_courant(
        hc, grid, 1.0, 1, horizontal=True, vertical=not semi_implicit,
        off_centering=beta))

    def growth(courant):
        s = plane_acoustic_substeps(start, courant / unit, 300, hc, tm, cfg, grid)
        return float(jnp.max(jnp.abs(s.rho_prime.data))) / 1e-9
    assert growth(0.97) < 50.0
    assert not growth(1.12) < 1e6       # NaN counts as growth

    model = PlaneCompressibleEulerModel(grid, hc, tm, cfg)
    n = cfg.n_acoustic_substeps
    with pytest.warns(RuntimeWarning, match="sound Courant number"):
        model.step(calm, 1.05 * n / unit)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        model.step(calm, 0.95 * n / unit)
