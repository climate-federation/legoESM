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
    """(n_hours, 7, ncol) climatology frames (FLUX_KEYS order): sensible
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
    """Hourly means 0 and 1200 W/m2 (of the hours ending at 0 and 1 h): the steps
    at 0 and 600 s read 600 and 800 W/m2, between the middles of the hours."""
    grid, ncol, base, run, lowest_T = setup
    ramp = lowest_T(run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 1200.0])}))
    flat = lowest_T(run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 0.0])}))
    held = lowest_T(run({**base, **_fluxes(ncol, shf=0.0), **_rad(ncol)}))
    assert flat == held
    low, high = (lowest_T(run({**base, **_fluxes(ncol, shf=x), **_rad(ncol)}))
                 for x in (600.0, 800.0))
    assert low < ramp < high
    assert ramp - flat == pytest.approx(0.5 * (low + high) - flat, rel=0.05)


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
    # The step at 2400 s reads past the middle of the last hour the frames hold
    # (x = 1.17); the one at 1800 s reads exactly the last frame.
    two = {**base, "sfc_flux_frames": _frames(ncol, [0.0, 0.0])}
    with pytest.raises(ValueError, match="cover 1 h"):
        run(two, n_steps=5)
    run(two, n_steps=4)


def _wind(grid, sigma, state):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_pe_to_grid
    f = spectral_pe_to_grid(state, grid, sigma)
    return np.asarray(f["u"])[..., -1], np.asarray(f["v"])[..., -1]


def test_drag_map_replaces_the_climatological_stress(setup):
    """With ``sfc_drag_coeff`` the frames' stress planes are not applied, and a
    larger coefficient leaves less energy in the lowest wind."""
    from legoesm.grids.vertical import create_sigma_coordinate
    grid, ncol, base, run, _ = setup
    calm = _frames(ncol, [150.0, 150.0])
    pushed = calm.at[:, 2].set(5.0).at[:, 3].set(-5.0)

    def drag(cd, frames):
        return run({**base, "sfc_flux_frames": frames,
                    "sfc_drag_coeff": jnp.full((ncol,), cd)})

    def energy(out):
        u, v = _wind(grid, create_sigma_coordinate(NLEV), out)
        return float((np.cos(np.asarray(grid.lat))[:, None] * (u ** 2 + v ** 2)).sum())
    a, b, strong = drag(2e-3, calm), drag(2e-3, pushed), drag(5e-2, calm)
    for x, y in ((a.vor_hat, b.vor_hat), (a.T_hat, b.T_hat)):
        np.testing.assert_array_equal(np.asarray(x.data), np.asarray(y.data))
    fixed = run({**base, "sfc_flux_frames": pushed})
    assert float(jnp.max(jnp.abs(fixed.vor_hat.data - a.vor_hat.data))) > 0.0
    assert energy(strong) < energy(a)


def test_drag_map_guards(setup):
    grid, ncol, base, run, _ = setup
    with pytest.raises(ValueError, match="does not carry"):
        run({**base, "sfc_drag_coeff": jnp.full((ncol,), 1e-3)})
    with pytest.raises(ValueError, match="sfc_drag_coeff has shape"):
        run({**base, "sfc_flux_frames": _frames(ncol, [0.0, 0.0]),
             "sfc_drag_coeff": jnp.full((ncol - 1,), 1e-3)})


def _raw(x):
    return np.asarray(getattr(x, "data", x))


def _heat_frames(ncol, shf, lhf):
    return _frames(ncol, [shf, shf]).at[:, 1].set(lhf)


def _sea_by_hand(grid, T_sfc):
    """CESM's law (its own function) for the lowest level of the test state."""
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma, compute_rho
    from legoesm.core.bulk_flux import compute_sam_oceflx_fluxes
    from legoesm.thermo import charged_latent_heat, saturation_specific_humidity

    from legoesm import constants
    carry, sigma = _mini_spectral_state(grid, NLEV)
    n = len(grid.lat) * len(grid.lon)
    p_s = jnp.full((n,), 1.0e5)
    q = carry_to_spectral_state(carry, grid).tracers["q_v"]
    T, q = jnp.full((n,), 280.0), jnp.asarray(getattr(q, "data", q))[..., -1].reshape(-1)
    p, p_half = sigma.pressure_at_full(p_s), sigma.pressure_at_half(p_s)
    z = compute_heights_from_sigma(
        T[:, None], p_half[:, -2:], q[:, None])[0][:, -1]
    assert 20.0 < float(z[0]) < 2000.0
    ts = jnp.full((n,), T_sfc)
    _, _, sh, lh, *_ = compute_sam_oceflx_fluxes(
        0.0 * T, 0.0 * T, T + constants.g / constants.c_pd * z, q, ts,
        constants.q_sat_saline_fraction * saturation_specific_humidity(ts, p_s),
        compute_rho(T, p[:, -1], q), z_bot=z, variant="cesm", t_bot=T)
    return sh, lh, lh / charged_latent_heat("large_yeager_cesm", ts)


def test_heat_and_water_follow_the_air_over_open_sea_only(setup):
    """Open-sea columns get CESM's sensible heat, latent heat and water for the
    step's own air; the other columns keep the climatology's heat and the water the
    turbulence scheme derives from it."""
    from legoesm.thermo import charged_latent_heat
    grid, ncol, base, run, _ = setup
    sea = np.arange(ncol) % 2 == 0
    _, ps, _ = run({**base, "sfc_flux_frames": _heat_frames(ncol, 150.0, 80.0),
                    "sfc_drag_coeff": jnp.full((ncol,), 1.5e-3),
                    "sfc_open_sea": jnp.asarray(sea, jnp.float32)},
                   n_steps=1, return_phys_state=True, return_rad_tendency=True)
    sh, lh, water = (np.asarray(x) for x in _sea_by_hand(grid, 300.0))
    assert sh.min() > 5.0 and lh.min() > 5.0        # warm water, still air: upward
    for got, law, clim in (
            (ps.surface_shflx_override_w_m2, sh, 150.0),
            (ps.surface_lhflx_override_w_m2, lh, 80.0),
            (ps.surface_evap_override_kg_m2_s, water,
             80.0 / float(charged_latent_heat("constant", 300.0)))):
        np.testing.assert_allclose(np.asarray(got), np.where(sea, law, clim),
                                   rtol=1e-4)


def test_sea_fluxes_are_new_at_every_step(setup):
    """The fluxes of step 2 are the law's for the air after step 1, not the start's."""
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import spectral_pe_to_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.training.wb_flux_climatology import open_sea_fluxes
    grid, ncol, base, run, _ = setup
    f = {**base, "T_sfc": jnp.linspace(285.0, 303.0, ncol),
         "sfc_flux_frames": _heat_frames(ncol, 0.0, 0.0), "sfc_open_sea": jnp.ones((ncol,))}
    kw = dict(return_phys_state=True, return_rad_tendency=True)
    after_1, first, _ = run(f, n_steps=1, **kw)
    _, second, _ = run(f, n_steps=2, **kw)
    sigma = create_sigma_coordinate(NLEV)
    air = spectral_pe_to_grid(after_1, grid, sigma)
    low = [jnp.asarray(x)[..., -1].reshape(-1) for x in (
        air["u"], air["v"], air["T"], _raw(after_1.tracers["q_v"]),
        sigma.pressure_at_full(air["p_s"]))]
    want = open_sea_fluxes(
        *low, sigma.pressure_at_half(air["p_s"])[..., -2:].reshape(-1, 2), f["T_sfc"])
    for slot, x in zip(("surface_shflx_override_w_m2", "surface_lhflx_override_w_m2",
                        "surface_evap_override_kg_m2_s"), want, strict=True):
        now = np.asarray(getattr(second, slot))
        np.testing.assert_allclose(now, np.asarray(x), rtol=1e-5)
        assert np.abs(now / np.asarray(getattr(first, slot)) - 1.0).max() > 1e-3


def test_open_sea_does_not_read_the_climatology_heat(setup):
    """All open sea: the frames' heat planes no longer matter, a warmer sea warms
    the air more; without any open sea the run is the climatology's."""
    grid, ncol, base, run, lowest_T = setup

    def go(shf, lhf, sea=1.0, T_sfc=300.0):
        return run({**base, "T_sfc": jnp.full((ncol,), T_sfc),
                    "sfc_flux_frames": _heat_frames(ncol, shf, lhf),
                    "sfc_open_sea": jnp.full((ncol,), sea, jnp.float32)})
    a, b = go(150.0, 80.0), go(-300.0, 0.0)
    np.testing.assert_array_equal(np.asarray(a.T_hat.data), np.asarray(b.T_hat.data))
    np.testing.assert_array_equal(_raw(a.tracers["q_v"]), _raw(b.tracers["q_v"]))
    assert lowest_T(go(0.0, 0.0, T_sfc=302.0)) > lowest_T(a)
    land = go(150.0, 80.0, sea=0.0)
    clim = run({**base, "sfc_flux_frames": _heat_frames(ncol, 150.0, 80.0)})
    np.testing.assert_allclose(np.asarray(land.T_hat.data),
                               np.asarray(clim.T_hat.data), rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(_raw(land.tracers["q_v"]), _raw(clim.tracers["q_v"]),
                               rtol=1e-6)
    assert lowest_T(land) != lowest_T(a)


@pytest.mark.parametrize("scheme, substeps, micro, heat_tol", [
    ("louis", 1, "none", 1e-4), ("clubb", 2, "morrison", 2e-2)])
def test_the_air_gets_the_heat_and_water_the_sea_gives(scheme, substeps, micro, heat_tol):
    """Budget under the three handed-over fluxes, area means: column water gain =
    the water flux itself (here half of what the latent heat would imply, so an
    ignored water flux shows), column heat gain = sensible + latent heat less the
    reference latent heat of that water.  Calm unsaturated air: no friction heat,
    no condensation (CLUBB keeps a little of the heat as turbulent energy)."""
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import isothermal_rest_state_spectral
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.microphysics.config import (
        MicrophysicsConfig,
        MorrisonConfig,
    )
    from legoesm.atmosphere.physics.physics_state import init_physics_state
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.grids.vertical import create_sigma_coordinate

    from legoesm import constants
    grid, sigma = create_gaussian_grid(n_max=8), create_sigma_coordinate(6)
    shape = (grid.n_lat, grid.n_lon, 6)
    ncol, none = grid.n_lat * grid.n_lon, PhysicsConfig()
    state = isothermal_rest_state_spectral(
        grid, sigma, T_init=285.0, p_s_init=1.0e5, tracers={
            "q_v": jnp.full(shape, 2.0e-3),
            **{k: jnp.zeros(shape) for k in ("q_c", "q_i", "q_r")}})
    cfg = PhysicsConfig(
        radiation=none.radiation._replace(scheme="none"),
        convection=none.convection._replace(scheme="none"),
        gravity_wave_drag=none.gravity_wave_drag._replace(scheme="none"),
        microphysics=MicrophysicsConfig(
            scheme=micro, morrison=MorrisonConfig(warm_rain_scheme="kk2000")),
        turbulence=TurbulenceConfig(scheme=scheme, clubb=CLUBBConfig(prognostic=True)))
    sh, lh = 40.0, 100.0
    water = 0.5 * lh / constants.L_v
    ps = init_physics_state(ncol, 6, cfg)._replace(**{
        k: jnp.full((ncol,), v) for k, v in (
            ("surface_T_sfc_override", 290.0), ("surface_shflx_override_w_m2", sh),
            ("surface_lhflx_override_w_m2", lh), ("surface_evap_override_kg_m2_s", water),
            ("surface_cd_override", 1.5e-3))})
    out = make_physics(cfg, model_type="spectral_pe", dt=DT,
                       cld_macmic_num_steps=substeps)(state, grid, sigma, phys_state=ps)
    tend = out[0] if isinstance(out, tuple) else out
    mass = np.asarray(jnp.diff(sigma.pressure_at_half(jnp.asarray(1.0e5)))) / constants.g
    w = np.asarray(grid.weights)[:, None] / (2.0 * grid.n_lon)

    def mean(x):
        return float(((np.asarray(x) * mass).sum(-1) * w).sum())
    gain = {k: mean(_raw(tend.tracers[k])) for k in state.tracers}
    np.testing.assert_allclose(gain.pop("q_v"), water, rtol=1e-5)
    np.testing.assert_allclose(list(gain.values()), 0.0, atol=1e-6 * water)
    dT = np.asarray(sh_synthesis_3d(grid, tend.T_hat.data)).real
    np.testing.assert_allclose(constants.c_pd * mean(dT), sh + lh - constants.L_v * water,
                               rtol=heat_tol)


def test_fluxes_following_air_gradient():
    """Right against finite differences in the air and the sea temperature, for open
    sea, land without a sea temperature (sentinel) and sea ice."""
    import jax
    from jax.test_util import check_grads
    from legoesm.atmosphere.physics.physics_state import NO_SFC_T_OVERRIDE
    from legoesm.training.wb_flux_climatology import fluxes_following_air
    if not jax.config.jax_enable_x64:
        pytest.skip("finite differences need float64")
    p_half = jnp.asarray([[9.7e4, 1.0e5]] * 5)
    heat = jnp.asarray([10.0, 20.0, 30.0, 40.0, 50.0])

    def f(u, v, T, q, warmer):
        T_sfc = jnp.asarray([290.0, 295.0, 291.0, NO_SFC_T_OVERRIDE, 271.4]) + warmer
        sh, lh, water = fluxes_following_air(
            jnp.asarray([1.0, 1.0, 1.0, 0.0, 0.0]), heat, 2 * heat, T_sfc,
            u, v, T, q, p_half.mean(-1), p_half)
        return (sh + lh) / 100.0 + 1e4 * water
    air = (jnp.asarray([5.0, -8.0, 2.0, 4.0, 3.0]), jnp.asarray([3.0, 1.0, -6.0, 2.0, 1.0]),
           jnp.asarray([285.0, 296.0, 278.0, 280.0, 265.0]),
           jnp.asarray([5e-3, 1.2e-2, 2e-3, 4e-3, 1e-3]), jnp.zeros(5))
    check_grads(f, air, order=1, modes=("fwd", "rev"), eps=1e-5, rtol=1e-3)
    by_air = jax.grad(lambda T: f(air[0], air[1], T, air[3], air[4]).sum())(air[2])
    assert bool(jnp.all(jnp.isfinite(by_air))) and bool(jnp.all(by_air[:3] < 0.0))
    # dead calm, where a bare square root of the wind has no gradient
    calm = jax.grad(lambda *x: f(*x).sum(), argnums=(0, 1, 2, 3, 4))(
        jnp.zeros(5), jnp.zeros(5), *air[2:])
    assert all(bool(jnp.all(jnp.isfinite(g))) for g in calm)
    # Beside the open sea: the given heat, its water at the surface temperature,
    # which without a sea temperature is the lowest air's.
    from legoesm.thermo import charged_latent_heat
    sh, lh, water = fluxes_following_air(
        jnp.zeros(5), heat, 2 * heat, jnp.asarray([290.0, 295.0, 291.0, NO_SFC_T_OVERRIDE, 271.4]),
        *air[:4], p_half.mean(-1), p_half)
    np.testing.assert_array_equal(np.asarray(sh), np.asarray(heat))
    np.testing.assert_array_equal(np.asarray(lh), np.asarray(2 * heat))
    np.testing.assert_allclose(np.asarray(water), np.asarray(2 * heat / charged_latent_heat(
        "constant", jnp.asarray([290.0, 295.0, 291.0, 280.0, 271.4]))), rtol=1e-12)


def test_open_sea_guards(setup):
    grid, ncol, base, run, _ = setup
    frames = _frames(ncol, [0.0, 0.0])
    with pytest.raises(ValueError, match="must carry both"):
        run({**base, "sfc_open_sea": jnp.ones((ncol,))})
    with pytest.raises(ValueError, match="sfc_open_sea has shape"):
        run({**base, "sfc_flux_frames": frames, "sfc_open_sea": jnp.ones((ncol - 1,))})


def test_climatology_frames_follow_the_step_offset(setup):
    """Two chained 1 h segments (the second at step_offset 6) under a ramped
    climatology equal one 2 h rollout: the continued segment reads the
    frames at its own valid times, not from frame 0."""
    grid, ncol, base, run, _ = setup
    f = {**base, "sfc_flux_frames": _frames(ncol, [0.0, 150.0, 300.0, 450.0])}
    whole = run(f, n_steps=12)
    mid, ps, rad_t = run(f, n_steps=6, return_phys_state=True,
                         return_rad_tendency=True)
    two = run(f, n_steps=6, init=mid, phys_state_in=ps, rad_tendency_in=rad_t,
              step_offset=6)
    np.testing.assert_array_equal(np.asarray(two.T_hat.data),
                                  np.asarray(whole.T_hat.data))
