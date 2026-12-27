"""TOA incoming shortwave fed to the learned WB models (user 2026-12-04).

NeuralGCM's column network and the pure SFNO emulator (with prescribed
fluxes) read the classical lane's TOA computation: real orbit, Earth-Sun
distance included, geometry only.  Needs JAX_ENABLE_X64=1.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics import neural_physics as nph  # noqa: E402
from legoesm.atmosphere.physics.radiation.config import (  # noqa: E402
    RadiationConfig)
from legoesm.atmosphere.physics.radiation.integration import (  # noqa: E402
    compute_insolation)
from legoesm.core.solar import (  # noqa: E402
    cos_zenith_angle, earth_orbit, earth_sun_distance_factor)
from legoesm.grids.gaussian import create_gaussian_grid  # noqa: E402
from legoesm.training.scale_build import sfno_full_toa_sw_channel  # noqa: E402

LAT = jnp.deg2rad(jnp.array([-60.0, -10.0, 0.0, 23.0, 70.0]))
LON = jnp.deg2rad(jnp.array([0.0, 45.0, 180.0, 270.0, 359.0]))
PERIHELION_DOY = 3.0


def test_matches_the_classical_lane_computation():
    """The classical WB lane's radiation config (rrtmgp, diurnal, real orbit)."""
    cfg = RadiationConfig(scheme="rrtmgp", diurnal_cycle=True,
                          orbit=earth_orbit())
    for doy, sod in ((PERIHELION_DOY, 43200.0), (200.5, 3600.0)):
        ref = compute_insolation(LAT, cfg, lon=LON, day_of_year=doy,
                                 seconds_of_day=sod)[0]
        np.testing.assert_allclose(
            np.asarray(nph.toa_incoming_sw(LAT, LON, doy, sod)),
            np.asarray(ref), rtol=1e-14, atol=0.0)


def test_carries_the_earth_sun_distance():
    orbit = earth_orbit()
    eccf = float(earth_sun_distance_factor(PERIHELION_DOY, orbit))
    assert eccf > 1.03
    geo = constants.S_0 * jnp.maximum(
        cos_zenith_angle(LAT, LON, PERIHELION_DOY, 12.0, orbit=orbit), 0.0)
    np.testing.assert_allclose(
        np.asarray(nph.toa_incoming_sw(LAT, LON, PERIHELION_DOY, 43200.0)),
        eccf * np.asarray(geo), rtol=1e-14, atol=0.0)


def test_spectral_column_network_reads_it(monkeypatch):
    """The spectral NeuralGCM lane hands the helper's value to the network."""
    from legoesm.training.neural_gcm_spectral import carry_to_spectral_state
    from tests.unit.test_learned_column import _mini_spectral_state

    grid = create_gaussian_grid(n_max=10)
    carry, sigma = _mini_spectral_state(grid, 3)
    state = carry_to_spectral_state(carry, grid)
    ncol = grid.n_lat * grid.n_lon
    forcing = {"T_sfc": jnp.full((ncol,), 290.0), "sic": jnp.zeros((ncol,)),
               "day_of_year": jnp.asarray(PERIHELION_DOY),
               "seconds_of_day": jnp.asarray(43200.0)}
    seen = {}

    class _Stop(Exception):
        pass

    def _capture(net, T, u, v, q, ps, solar_col, *a, **k):
        seen["solar"] = solar_col
        raise _Stop

    monkeypatch.setattr(nph, "neural_column_forward", _capture)
    net = nph.build_column_physics(3, hidden_dim=8, n_layers=2,
                                   kept_outputs=nph.COLUMN_OUTPUT_GROUPS,
                                   key=jax.random.PRNGKey(0))
    with pytest.raises(_Stop):
        nph.make_column_physics_fn(net, grid)(state, grid, sigma, forcing)
    lat = jnp.broadcast_to(grid.lat[:, None], (grid.n_lat, grid.n_lon))
    lon = jnp.broadcast_to(grid.lon[None, :], (grid.n_lat, grid.n_lon))
    want = nph.toa_incoming_sw(lat.reshape(-1), lon.reshape(-1),
                               PERIHELION_DOY, 43200.0)
    np.testing.assert_allclose(np.asarray(seen["solar"]), np.asarray(want),
                               rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("hours", (6, 12, 24))
def test_sfno_channel_is_the_step_window_mean(hours):
    grid = create_gaussian_grid(n_max=10)
    doy0, sod0, step = 31.0, 64800.0, 2
    ch = np.asarray(sfno_full_toa_sw_channel(
        jnp.asarray(doy0), jnp.asarray(sod0), step, hours, grid.lat, grid.lon))
    assert ch.shape == (grid.n_lat, grid.n_lon, 1)
    lat = jnp.broadcast_to(grid.lat[:, None], (grid.n_lat, grid.n_lon))
    lon = jnp.broadcast_to(grid.lon[None, :], (grid.n_lat, grid.n_lon))
    acc = np.zeros((grid.n_lat, grid.n_lon))
    for k in range(hours):
        t = sod0 + (step * hours + k + 0.5) * 3600.0
        acc += np.asarray(nph.toa_incoming_sw(
            lat, lon, (doy0 + t / 86400.0 - 1.0) % 365.0 + 1.0, t % 86400.0))
    np.testing.assert_allclose(ch[..., 0], acc / hours / nph.NORM_SOLAR_W_M2,
                               rtol=1e-12, atol=1e-15)


def test_sfno_channel_24h_is_the_daily_mean_insolation():
    """A one-day window samples the whole diurnal cycle: the global mean is
    S_0 (a/r)^2 / 4 to the hourly-quadrature error (measured < 0.2 %)."""
    grid = create_gaussian_grid(n_max=21)
    ch = np.asarray(sfno_full_toa_sw_channel(
        jnp.asarray(PERIHELION_DOY), jnp.asarray(0.0), 0, 24,
        grid.lat, grid.lon))[..., 0] * nph.NORM_SOLAR_W_M2
    w = np.asarray(grid.weights)[:, None] * np.ones((1, grid.n_lon))
    gmean = float(np.sum(ch * w) / np.sum(w))
    eccf = float(earth_sun_distance_factor(PERIHELION_DOY, earth_orbit()))
    assert gmean == pytest.approx(constants.S_0 * eccf / 4.0, rel=2e-3)
