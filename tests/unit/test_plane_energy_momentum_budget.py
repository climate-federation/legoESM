"""Mass, momentum and energy budgets of the plane non-hydrostatic core.

Slow tendency: every operator that takes kinetic energy out of the flow must
return it as heat, and none may move net mass or momentum. Full step: mass and
momentum to rounding, energy to an error that falls with the time step.
"""
import functools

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
    plane_compressible_euler_slow_tendencies,
)
from legoesm.grids.plane import create_plane_grid
from legoesm.grids.vertical import (
    create_height_coordinate,
    create_stretched_height_coordinate,
)
from scripts.matrix.conservation_probes import _plane_energy, _plane_momentum

QUIET = dict(sponge_coeff=0.0, hyperdiff_coeff=0.0, hyperdiff_rho_coeff=0.0,
             hyperdiff_w_coeff=0.0, use_coriolis=False, fix_mass=False,
             smagorinsky_cs=0.0, horizontal_advection_scheme="centered")


def _setup(noise=True, stretched=True, f0=0.0, n=20):
    grid = create_plane_grid(nx=n, ny=6, nlev=16, dx=200.0, dy=250.0, f0=f0,
                             coriolis_mode="f_plane" if f0 else "none",
                             dtype=jnp.float64)
    hc = (create_stretched_height_coordinate(16, 4000.0, dz_sfc=120.0)
          if stretched else create_height_coordinate(16, H=4000.0))
    tm = make_flat_plane_terrain_metric(grid, hc)
    r = jnp.sqrt(((grid.xc[None, :, None] - 2000.0) / 1000.0) ** 2
                 + ((hc.z_full[None, None, :] - 1500.0) / 1000.0) ** 2)
    warm = jnp.broadcast_to(
        2.0 * jnp.cos(0.5 * jnp.pi * r) ** 2 * (r < 1.0), (6, n, 16))
    s = make_rest_state(grid, hc, dtype=jnp.float64)
    rng = np.random.default_rng(0)

    def eddy(shape, amp):
        return amp * jnp.asarray(rng.standard_normal(shape)) if noise else 0.0
    s = s._replace(
        u=s.u.replace(data=s.u.data + 5.0 + eddy(s.u.data.shape, 0.5)),
        v=s.v.replace(data=s.v.data - 3.0 + eddy(s.v.data.shape, 0.5)),
        w=s.w.replace(data=(s.w.data + eddy(s.w.data.shape, 0.2)
                            ).at[..., 0].set(0.0).at[..., -1].set(0.0)),
        theta_prime=s.theta_prime.replace(
            data=warm + eddy(warm.shape, 0.1)),
        rho_prime=s.rho_prime.replace(data=-hc.rho_ref * warm / hc.theta_ref))
    return grid, hc, tm, s


def _totals(grid, hc, tm, s):
    """x and y momentum per air mass [m/s], air mass, total energy."""
    (px, py), mass = _plane_momentum(s, grid, hc, tm)
    return jnp.stack([px / mass, py / mass, mass,
                      _plane_energy(s, hc, tm, grid.area_T)])


ALL_DIFFUSION = dict(
    hyperdiff_coeff=1e6, hyperdiff_w_coeff=1e6, hyperdiff_rho_coeff=1e6,
    smagorinsky_cs=0.2, sgs_vertical_diffusion=True,
    vertical_theta_diffusion=10.0)


@pytest.mark.parametrize("knobs", [
    {"horizontal_momentum_advection_scheme": "upwind1"},
    {"horizontal_momentum_advection_scheme": "van_leer"},
    {"horizontal_momentum_advection_scheme": "weno5"},
    {"hyperdiff_coeff": 1e6}, {"hyperdiff_w_coeff": 1e6},
    {"hyperdiff_rho_coeff": 1e6}, {"vertical_theta_diffusion": 10.0},
    {"smagorinsky_cs": 0.2},
    {"smagorinsky_cs": 0.2, "sgs_vertical_diffusion": True},
    {"use_coriolis": True}, ALL_DIFFUSION], ids=lambda k: "+".join(k)[:40])
def test_operator_moves_no_mass_momentum_or_energy(knobs):
    """What a knob adds to the slow tendency, put through the exact derivative
    of the totals. Coriolis turns momentum, so only its energy is checked."""
    grid, hc, tm, s = _setup(f0=1e-2 if "use_coriolis" in knobs else 0.0)
    base = CompressibleEulerConfig(**QUIET)

    def slow(cfg):
        t = plane_compressible_euler_slow_tendencies(s, grid, hc, tm, cfg)
        return s._replace(
            u=s.u.replace(data=t.du_dt.data), v=s.v.replace(data=t.dv_dt.data),
            w=s.w.replace(data=t.dw_dt.data),
            theta_prime=s.theta_prime.replace(data=t.dtheta_prime_dt.data),
            rho_prime=s.rho_prime.replace(data=t.drho_prime_dt.data),
            phis=s.phis.replace(data=jnp.zeros_like(s.phis.data)),
            tracers=s.tracers.replace(data=jnp.zeros_like(s.tracers.data)))
    add = jax.tree.map(jnp.subtract, slow(base._replace(**knobs)), slow(base))
    assert max(float(jnp.abs(x).max()) for x in jax.tree.leaves(add)
               if x.size) > 0.0
    totals, rate = jax.jvp(
        functools.partial(_totals, grid, hc, tm), (s,), (add,))
    # the same with every wind and theta change counted without its sign: the
    # size of the terms that have to cancel
    mass = float(totals[2])
    speed = float(jnp.mean(jnp.abs(add.u.data)) + jnp.mean(jnp.abs(add.v.data)))
    warm = 1004.0 * float(jnp.mean(jnp.abs(add.theta_prime.data)))
    if "use_coriolis" not in knobs:
        assert abs(float(rate[0])) < 1e-13 * max(speed, 1e-3)
        assert abs(float(rate[1])) < 1e-13 * max(speed, 1e-3)
    assert abs(float(rate[2])) < 1e-15 * mass
    assert abs(float(rate[3])) < 1e-12 * mass * (6.0 * speed + warm)


@functools.lru_cache(maxsize=None)
def _run(dt, t_end=10.0, **knobs):
    grid, hc, tm, s = _setup(
        noise=False, f0=1e-2 if knobs.get("use_coriolis") else 0.0)
    cfg = {**QUIET, "horizontal_advection_scheme": "van_leer",
           "n_acoustic_substeps": 12, **knobs}
    model = PlaneCompressibleEulerModel(
        grid, hc, tm, CompressibleEulerConfig(**cfg))
    start = _totals(grid, hc, tm, s)
    end = jax.jit(lambda x: jax.lax.fori_loop(
        0, round(t_end / dt), lambda i, y: model.step(y, dt), x))(s)
    d = np.asarray(_totals(grid, hc, tm, end) - start)
    return d / np.array([1.0, 1.0, float(start[2]), float(start[3])]), end


def _knobs(**k):
    return pytest.param(k, id="+".join(f"{a}={b}" for a, b in k.items())[:60])


@pytest.mark.parametrize("knobs", [
    _knobs(), _knobs(semi_implicit_acoustic=True, implicit_buoyancy=True),
    _knobs(horizontal_advection_scheme="weno5"),
    _knobs(acoustic_theta_advection="van_leer"),
    _knobs(outer_integrator="ssp_rk3"),
    _knobs(semi_implicit_acoustic=True, implicit_buoyancy=True,
           acoustic_off_centering=0.1, sponge_coeff=0.05, sponge_width=1000.0,
           **ALL_DIFFUSION)])
def test_step_conserves_mass_and_momentum(knobs):
    drift, _ = _run(0.5, **knobs)
    # ssp_rk3 blends u, not rho u: the one momentum error left, second order
    limit = 1e-7 if knobs.get("outer_integrator") == "ssp_rk3" else 1e-12
    assert abs(drift[0]) < limit and abs(drift[1]) < limit, drift
    assert abs(drift[2]) < 1e-14, drift
    assert abs(drift[3]) < 3e-9, drift


@pytest.mark.parametrize("implicit", [False, True])
def test_energy_error_falls_with_the_time_step(implicit):
    k = dict(semi_implicit_acoustic=implicit, implicit_buoyancy=implicit)
    coarse, fine = _run(0.5, **k)[0][3], _run(0.25, **k)[0][3]
    assert abs(coarse) < 1e-9
    assert 1.6 < coarse / fine < 2.6, (coarse, fine)


def test_rotation_does_no_work():
    """f = 0.01 1/s, a hundred times the Earth's: the wind turns by 0.1 rad.
    With the slow forces in one lump before the sound steps the energy error
    is 3e-9."""
    drift, _ = _run(0.5, use_coriolis=True)
    assert abs(drift[0]) > 0.1 and abs(drift[1]) > 0.1      # it turned
    assert abs(drift[2]) < 1e-14, drift
    assert abs(drift[3]) < 5e-10, drift


def test_implicit_sound_does_not_brake_the_updraft():
    """The implicit w used to answer the pressure from before the horizontal
    flow: a vertical viscosity c_s^2 dt_s that took a quarter off the bubble's
    updraft. The implicit and explicit legs must agree."""
    w = [float(jnp.max(_run(0.5, 50.0, semi_implicit_acoustic=si,
                            implicit_buoyancy=si)[1].w.data))
         for si in (False, True)]
    assert w[0] > 1.0
    assert abs(w[1] / w[0] - 1.0) < 0.02, w
