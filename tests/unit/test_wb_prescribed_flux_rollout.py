"""The classical WB arm's prescribed-flux hand-off through the real rollout.

Pins delivery, not plumbing: the split-radiation STATEFUL ``spectral_rollout``
(the path the WB classical arm trains on) must carry the four prescribed
turbulent fluxes from the forcing dict into the surface scheme for every
step, the radiative LW boundary condition into the radiation call, and refuse
a partial flux set.  T10 / 4 levels / gray radiation so it runs in seconds.
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.dynamics.gcm.spectral_pe import SpectralPEConfig
from legoesm.grids.gaussian import create_gaussian_grid, sh_synthesis_3d
from legoesm.training.aimip_params import (
    AIMIPClassicalParams,
    make_aimip_classical_spectral_physics,
)
from legoesm.training.neural_gcm_spectral import (
    carry_to_spectral_state,
    spectral_rollout,
)

from tests.unit.test_learned_column import _mini_spectral_state

NLEV = 4
DT = 600.0
N_STEPS = 2


@pytest.fixture(scope="module")
def setup():
    grid = create_gaussian_grid(n_max=10)
    carry, sigma = _mini_spectral_state(grid, NLEV)
    state = carry_to_spectral_state(carry, grid)
    non_rad, rad = make_aimip_classical_spectral_physics(
        AIMIPClassicalParams.from_defaults(), grid, dt=DT, radiation="gray",
        split_rad=True, turbulence_scheme="louis",
        convection_scheme="zhang_mcfarlane")
    ncol = len(grid.lat) * len(grid.lon)
    base = {
        "T_sfc": jnp.full((ncol,), 300.0),
        "sic": jnp.zeros((ncol,)),
        "day_of_year": jnp.asarray(180.0),
        "seconds_of_day": jnp.asarray(43200.0),
    }
    pe = SpectralPEConfig(time_integrator="ssp_rk3")
    # ZM requires a land fraction; production's WB loader always attaches the
    # regridded ERA5 plane to the rollout grid (scale_build physics _roll:
    # grid._replace(land_frac=forcing["land_frac"]); build_spectral_forcing
    # flattens it to (ncol,) float32).  All-ocean here.
    physics_grid = grid._replace(land_frac=jnp.zeros((ncol,), jnp.float32))

    def run(forcing, n_steps=N_STEPS, init=None, **kw):
        return spectral_rollout(
            state if init is None else init, non_rad, physics_grid, sigma,
            pe, DT,
            n_steps, None, None, forcing_base=forcing, rad_physics_fn=rad,
            rad_update_interval=1, **kw)

    def lowest_T_mean(out):
        return float(sh_synthesis_3d(grid, out.T_hat.data)[..., -1].mean())

    return grid, ncol, base, run, lowest_T_mean


def _fluxes(ncol, shf=0.0, tau_x=0.0, tau_y=0.0):
    return {
        "sfc_shf": jnp.full((ncol,), shf),
        "sfc_lhf": jnp.zeros((ncol,)),
        "sfc_tau_x": jnp.full((ncol,), tau_x),
        "sfc_tau_y": jnp.full((ncol,), tau_y),
    }


def test_prescribed_sensible_flux_reaches_the_lowest_level(setup):
    """+200 W/m2 warms, -200 cools, symmetrically about the interactive run."""
    grid, ncol, base, run, lowest_T = setup
    t0 = lowest_T(run(base))
    t_up = lowest_T(run({**base, **_fluxes(ncol, shf=200.0)}))
    t_dn = lowest_T(run({**base, **_fluxes(ncol, shf=-200.0)}))
    assert t_up > t0 > t_dn
    # Louis applies the flux linearly as the diffusion's lower boundary
    # condition, so the two departures from the interactive run are mirror
    # images (they need not vanish: the interactive flux is not zero).
    d_up, d_dn = t_up - t0, t0 - t_dn
    assert abs(d_up - d_dn) < 0.05 * max(d_up, d_dn)
    assert d_up > 0.01  # K over two 600 s steps at 200 W/m2: not a rounding


def test_prescribed_stress_scales_the_momentum_tendency_linearly(setup):
    """x3 stress -> x3 vorticity departure from the zero-stress run."""
    grid, ncol, base, run, _ = setup
    rng = np.random.default_rng(0)
    tx = jnp.asarray(rng.normal(0.0, 0.1, ncol))
    ty = jnp.asarray(rng.normal(0.0, 0.1, ncol))
    ref = run({**base, **_fluxes(ncol)}).vor_hat.data
    d1 = run({**base, **_fluxes(ncol), "sfc_tau_x": tx, "sfc_tau_y": ty}
             ).vor_hat.data - ref
    d3 = run({**base, **_fluxes(ncol), "sfc_tau_x": 3 * tx, "sfc_tau_y": 3 * ty}
             ).vor_hat.data - ref
    assert float(jnp.max(jnp.abs(d1))) > 0.0
    ratio = float(jnp.max(jnp.abs(d3)) / jnp.max(jnp.abs(d1)))
    assert ratio == pytest.approx(3.0, rel=0.05)


def test_prescribed_lw_up_changes_the_radiative_state(setup):
    grid, ncol, base, run, _ = setup
    a = run({**base, "sfc_lw_up": jnp.full((ncol,), 500.0)}).T_hat.data
    b = run({**base, "sfc_lw_up": jnp.full((ncol,), 300.0)}).T_hat.data
    assert float(jnp.max(jnp.abs(a - b))) > 0.0


def test_partial_flux_set_is_refused(setup):
    grid, ncol, base, run, _ = setup
    partial = {**base, "sfc_shf": jnp.zeros((ncol,)),
               "sfc_lhf": jnp.zeros((ncol,))}
    with pytest.raises(KeyError, match="sfc_tau_x"):
        run(partial)


_RAD = {"sfc_sw_up": 30.0, "sfc_sw_down": 300.0, "sfc_lw_up": 400.0}


def _frames(ncol, shf_by_hour, lw_up=400.0):
    """(n_hours + 1, 7, ncol) climatology frames (FLUX_KEYS order): sensible
    flux per hour, fixed radiation planes."""
    f = np.zeros((len(shf_by_hour), 7, ncol))
    f[:, 0] = np.asarray(shf_by_hour)[:, None]
    f[:, 4], f[:, 5], f[:, 6] = _RAD["sfc_sw_up"], _RAD["sfc_sw_down"], lw_up
    return jnp.asarray(f)


def _rad(ncol):
    return {k: jnp.full((ncol,), v) for k, v in _RAD.items()}


def test_constant_climatology_frames_equal_the_held_planes(setup):
    grid, ncol, base, run, _ = setup
    held = run({**base, **_fluxes(ncol, shf=150.0), **_rad(ncol)})
    clim = run({**base, "sfc_flux_frames": _frames(ncol, [150.0, 150.0])})
    np.testing.assert_array_equal(np.asarray(held.T_hat.data),
                                  np.asarray(clim.T_hat.data))


def test_climatology_frames_are_re_read_every_step(setup):
    """Hour-1 frame 0 -> 1200 W/m2: the second step (600 s) reads 200 W/m2,
    so the run is warmer than one holding the step-0 value of 0."""
    grid, ncol, base, run, lowest_T = setup
    ramp = lowest_T(run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 1200.0])}))
    flat = lowest_T(run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 0.0])}))
    held = lowest_T(run({**base, **_fluxes(ncol, shf=0.0), **_rad(ncol)}))
    assert flat == held
    assert ramp > flat


def test_climatology_radiation_planes_reach_the_radiation(setup):
    grid, ncol, base, run, _ = setup
    a = run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 0.0], lw_up=500.0)})
    b = run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 0.0], lw_up=300.0)})
    assert float(jnp.max(jnp.abs(a.T_hat.data - b.T_hat.data))) > 0.0


def test_climatology_frames_guards(setup):
    grid, ncol, base, run, _ = setup
    with pytest.raises(ValueError, match="exactly one lower boundary"):
        run({**base, **_fluxes(ncol), "sfc_flux_frames": _frames(ncol, [0.0, 0.0])})
    with pytest.raises(ValueError, match="exactly one lower boundary"):
        run({**base, "sfc_lw_up": jnp.full((ncol,), 1.0),
             "sfc_flux_frames": _frames(ncol, [0.0, 0.0])})
    with pytest.raises(ValueError, match="expected"):
        run({**base, "sfc_flux_frames": jnp.zeros((2, 3, ncol))})
    with pytest.raises(ValueError, match="expected"):
        run({**base, "sfc_flux_frames": jnp.zeros((1, 7, ncol))})
    with pytest.raises(ValueError, match="cover 1 h"):
        run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 0.0])}, n_steps=7)


def _wind(grid, sigma, state):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_pe_to_grid
    f = spectral_pe_to_grid(state, grid, sigma)
    return np.asarray(f["u"])[..., -1], np.asarray(f["v"])[..., -1]


def test_drag_map_replaces_the_climatological_stress(setup):
    """With ``sfc_drag_coeff`` the frames' stress planes are not applied, the
    heat flux still is, and a larger coefficient slows the lowest wind more."""
    from legoesm.grids.vertical import create_sigma_coordinate
    grid, ncol, base, run, lowest_T = setup
    sigma = create_sigma_coordinate(NLEV)
    calm = _frames(ncol, [150.0, 150.0])
    pushed = calm.at[:, 2].set(5.0).at[:, 3].set(-5.0)

    def drag(cd, frames=calm):
        return run({**base, "sfc_flux_frames": frames,
                    "sfc_drag_coeff": jnp.full((ncol,), cd)})
    a, b = drag(2e-3), drag(2e-3, pushed)
    for x, y in ((a.vor_hat, b.vor_hat), (a.T_hat, b.T_hat)):
        np.testing.assert_array_equal(np.asarray(x.data), np.asarray(y.data))
    fixed = run({**base, "sfc_flux_frames": pushed})
    assert float(jnp.max(jnp.abs(fixed.vor_hat.data - a.vor_hat.data))) > 0.0
    w = np.cos(np.asarray(grid.lat))[:, None]
    energy = [float((w * (u ** 2 + v ** 2)).sum()) for u, v in
              (_wind(grid, sigma, drag(cd)) for cd in (5e-4, 5e-3, 5e-2))]
    assert energy[0] > energy[1] > energy[2], energy
    assert lowest_T(a) > lowest_T(drag(2e-3, _frames(ncol, [0.0, 0.0])))


def test_drag_map_guards(setup):
    grid, ncol, base, run, _ = setup
    with pytest.raises(ValueError, match="does not carry"):
        run({**base, "sfc_drag_coeff": jnp.full((ncol,), 1e-3)})
    with pytest.raises(ValueError, match="sfc_drag_coeff has shape"):
        run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 0.0]),
             "sfc_drag_coeff": jnp.full((ncol - 1,), 1e-3)})


def test_climatology_frames_follow_the_step_offset(setup):
    """Two chained 1 h segments (the second at step_offset 6) under a ramped
    climatology equal one 2 h rollout: the continued segment reads the
    frames at its own valid times, not from frame 0."""
    grid, ncol, base, run, _ = setup
    f = {**base, "sfc_flux_frames": _frames(ncol, [0.0, 150.0, 300.0])}
    whole = run(f, n_steps=12)
    mid, ps, rad_t = run(f, n_steps=6, return_phys_state=True,
                         return_rad_tendency=True)
    two = run(f, n_steps=6, init=mid, phys_state_in=ps, rad_tendency_in=rad_t,
              step_offset=6)
    np.testing.assert_array_equal(np.asarray(two.T_hat.data),
                                  np.asarray(whole.T_hat.data))
