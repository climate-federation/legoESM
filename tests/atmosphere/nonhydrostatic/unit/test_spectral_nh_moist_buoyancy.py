"""Moisture enters the spectral NH core's EOS, PGF and buoyancy.

User rule: moisture always enters buoyancy.  This core's density is the
TOTAL (moist) density (its moist ICs weight J rho q with the total rho), so
the moist EOS is ``p = rho R_d T_rho``: ``pi`` from ``rho theta_rho``, PGF
``-c_p theta_rho grad pi``, ``theta_rho = theta (1 + (R_v/R_d-1) q_v - q_cond)``.

1. Water all zero is BITWISE the dry path (one model step), and a run that
   declares its tracers passive (``water_vapour_slot=None``) is bitwise the
   dry dynamics whatever the tracer values.  Bit for bit when the pressure
   force is held over the stage; to round-off in the sound-loop split.
2. A moist column at EQUAL p and T accelerates upward at the
   density-temperature buoyancy ``g ((R_v/R_d - 1) q_v - q_c)``
   (explicit and semi-implicit acoustic solvers); fails if reverted.
"""
from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
    SpectralCompressibleEulerModel, SpectralNHConfig, nh_rest_state_spectral)
from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis_3d
from legoesm.grids.vertical import compute_terrain_metric, create_height_coordinate

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs x64")
NLEV = 10


@pytest.fixture(autouse=True)
def fp64_policy():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(previous)


def _model(**kw):
    grid = create_gaussian_grid(n_max=21)
    hc = create_height_coordinate(NLEV, 30000.0)
    tm = compute_terrain_metric(jnp.zeros((grid.n_lat, grid.n_lon)), hc)
    cfg = SpectralNHConfig(sponge_coeff=0.0, n_acoustic_substeps=4, **kw)
    return grid, hc, tm, SpectralCompressibleEulerModel(
        grid, hc, tm, cfg, allow_unsupported_backend=True)


def _state(grid, hc, n_tr, q_amp=0.0):
    s = nh_rest_state_spectral(grid, hc, n_tracers=n_tr)
    lat, lon = grid.lat[:, None, None], grid.lon[None, :, None]
    z = ((jnp.arange(NLEV) + 0.5) / NLEV)[None, None, :]
    ones = jnp.ones((grid.n_lat, grid.n_lon, NLEV))
    th = 0.2 * jnp.cos(lat) * jnp.cos(lon) * jnp.sin(jnp.pi * z) * ones
    s = s._replace(theta_prime_hat=s.theta_prime_hat.replace(
        data=sh_analysis_3d(grid, th).astype(s.theta_prime_hat.data.dtype)))
    if q_amp:
        rq = hc.rho_ref * q_amp * (1 + 0.3 * jnp.sin(lat) * jnp.cos(2 * lon)) * ones
        tr = s.tracers_hat.data.at[..., 0].set(sh_analysis_3d(grid, rq))
        s = s._replace(tracers_hat=s.tracers_hat.replace(data=tr))
    return s


def _dyn(s):
    return [np.asarray(x.data) for x in (s.vor_hat, s.div_hat, s.w_hat,
                                         s.theta_prime_hat, s.jrho_prime_hat)]


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("si", [False, True])
def test_zero_water_and_passive_tracers_are_dry(si, split):
    """Bit for bit op by op with the pressure force held over the stage.  Compiled,
    XLA fuses the moist and dry branches differently: round-off, measured 9e-14 of
    the largest value (a vorticity of 6e-15 1/s) with the force in the sound loop."""
    def step(m, s):
        with contextlib.nullcontext() if split else jax.disable_jit():
            return m.step(s, 5.0)

    def same(x_all, y_all):
        for x, y in zip(_dyn(x_all), _dyn(y_all)):
            tol = 1e-12 * np.max(np.abs(x)) if split else 0.0
            np.testing.assert_allclose(y, x, rtol=0, atol=tol)

    kw = dict(semi_implicit_acoustic=si, substep_horizontal_acoustic=split)
    grid, hc, tm, m = _model(**kw)
    a = step(m, _state(grid, hc, 0))                   # one zero slot
    same(a, step(m, _state(grid, hc, 3)))              # q_v, q_c, q_r all zero
    _, _, _, mp = _model(water_vapour_slot=None, **kw)
    same(a, step(mp, _state(grid, hc, 1, q_amp=1e-2)))      # passive dye
    # and the same dye declared vapour (default layout) is NOT passive
    d = step(m, _state(grid, hc, 1, q_amp=1e-2))
    assert max(float(np.max(np.abs(x - y)) / np.max(np.abs(x)))
               for x, y in zip(_dyn(a), _dyn(d))) > 1e-9


@pytest.mark.parametrize("si", [False, True])
@pytest.mark.parametrize("q_c", [0.0, 0.004])
def test_moist_column_equal_p_T_density_buoyancy(si, q_c):
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        _acoustic_substeps_grid, _acoustic_substeps_grid_semi_implicit)
    grid, hc, tm, m = _model(semi_implicit_acoustic=si)
    shp = (grid.n_lat, grid.n_lon, NLEV)
    q_v = 0.015 * np.exp(-np.asarray(hc.z_full) / 2000.0)
    water = np.zeros(shp + (3,))
    water[..., 0] = q_v
    water[..., 1] = q_c
    eps_v = constants.R_v / constants.R_d - 1.0
    rho0 = np.asarray(hc.rho_ref)
    ratio = eps_v * q_v - q_c                      # T_rho / T - 1
    rho_p = np.broadcast_to(rho0 / (1.0 + ratio) - rho0, shp)   # equal p, T
    dt = 1.0e-3
    fn = _acoustic_substeps_grid_semi_implicit if si else _acoustic_substeps_grid
    w, _, _ = fn(jnp.zeros(shp[:-1] + (NLEV + 1,)), jnp.zeros(shp), jnp.asarray(rho_p),
                 dt, 1, hc, tm, m.config, water=jnp.asarray(water))
    dwdt = np.asarray(w[..., 1:-1]) / dt
    expect = constants.g * 0.5 * (ratio[:-1] + ratio[1:])
    # the implicit solve couples w through the dry tridiagonal: compare the
    # explicit forcing exactly, the implicit response to its leading order
    rtol = 1e-9 if not si else 1e-3
    np.testing.assert_allclose(dwdt, np.broadcast_to(expect, dwdt.shape),
                               rtol=rtol, atol=1e-12)
