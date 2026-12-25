"""Slab land with the two-leaf canopy over snow (#3121).

The snowpack under the canopy is the ground: it sublimates at L_s, charged
inside the canopy solve, and the soil bucket does not throttle it.
Transpiration comes from the bucket at L_v.  Before, the solve charged L_v
everywhere and the whole flux was divided by L_s and taken from the snow, about
11 % too little water; a dry bucket stopped sublimation.

All columns are below freezing, so nothing melts and the stores give the
streams directly: snow loss = sublimation, bucket loss = transpiration.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.config import LandConfig
from legoesm.land.slab_land import step_land_with_diagnostics
from legoesm.thermo import surface_latent_heat

from tests.land.unit._slab_two_layer_cases import canopy_params, column_state, diurnal_forcing

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="needs JAX_ENABLE_X64=1 (fp64 budgets)")
DT = 1800.0
# One column per case: (T_ground, T_air, q_air, sunlight, snow, bucket)
CASES = {
    "night": (268.0, 265.0, 5.0e-4, 0.0, 20.0, 150.0),
    "sunny": (268.0, 270.0, 1.0e-3, 500.0, 20.0, 150.0),
    "humid_night": (262.0, 270.0, 3.2e-3, 0.0, 20.0, 150.0),
    "thin_snow": (268.0, 265.0, 5.0e-4, 0.0, 1.0e-4, 150.0),
    "dry_bucket": (268.0, 265.0, 5.0e-4, 0.0, 20.0, 0.0),
}
NIGHT, SUNNY, HUMID_NIGHT, THIN_SNOW, DRY_BUCKET = range(len(CASES))


@jax.jit
def _step(T_air_shift):
    T, Ta, q, sw, snow, W = jnp.array(list(CASES.values())).T
    n = len(CASES)
    s = column_state(n, 268.0)
    s = s._replace(T_soil=s.T_soil.replace(data=T), W_bucket=s.W_bucket.replace(data=W),
                   snow_depth=s.snow_depth.replace(data=snow))
    _, f = diurnal_forcing(12, n, q=q)
    f = f._replace(T_lowest=Ta + T_air_shift, sw_down=sw,
                   cos_zenith=jnp.where(sw > 0.0, f.cos_zenith, 0.0),
                   lw_down=jnp.full(n, 220.0), rho_lowest=jnp.full(n, 1.3))
    s1, resp, _, so = step_land_with_diagnostics(
        s, f, LandConfig(), 1.0, DT, lat=jnp.zeros(n), doy=80.0, land_params=canopy_params(n))
    return s, s1, resp, so


@pytest.fixture(scope="module")
def step():
    return _step(0.0)


def test_each_stream_leaves_its_own_store_at_its_own_latent_heat(step):
    s0, s1, resp, so = step
    L_v, L_s = (surface_latent_heat(s0.T_soil.data, f) for f in (0.0, 1.0))
    np.testing.assert_allclose(so.L_soil, L_s, rtol=1e-14)

    from_snow = (s0.snow_depth.data - s1.snow_depth.data) / DT
    from_bucket = (s0.W_bucket.data - s1.W_bucket.data) / DT  # no runoff in these cases
    leaf = so.LE_canopy / L_v
    demand = so.LE_soil / L_s - so.condensation + jnp.minimum(leaf, 0.0)
    tol = dict(rtol=0, atol=1e-16)  # kg/m2/s; the fluxes are 1e-6 to 1e-5
    np.testing.assert_allclose(
        from_bucket, jnp.minimum(jnp.maximum(leaf, 0.0), s0.W_bucket.data / DT), **tol)
    np.testing.assert_allclose(
        from_snow, jnp.minimum(demand, s0.snow_depth.data / DT), **tol)
    # the cases really exercise transpiration, dew and the snow limit
    assert float(leaf[SUNNY]) > 1e-7
    assert float(from_snow[SUNNY]) > float(from_snow[NIGHT]) > 1e-6
    assert float(so.condensation[HUMID_NIGHT]) > 1e-6
    assert float(leaf[HUMID_NIGHT]) < 0.0 and float(from_snow[HUMID_NIGHT]) < 0.0
    assert float(demand[THIN_SNOW]) > float(from_snow[THIN_SNOW])
    assert float(s1.snow_depth.data[THIN_SNOW]) == 0.0

    # water and heat given to the atmosphere are those that left the stores
    np.testing.assert_allclose(resp.surface_mass_flux, from_snow + from_bucket, **tol)
    np.testing.assert_allclose(resp.lhflx, L_s * from_snow + L_v * from_bucket,
                               rtol=0, atol=1e-9)
    # column heat: net radiation = SH + LH + storage, with a converged solver
    np.testing.assert_allclose(so.residual_int, 0.0, atol=1e-9)
    cfg = LandConfig()
    stored = cfg.C_soil * cfg.d_soil * (s1.T_soil.data - s0.T_soil.data) / DT
    np.testing.assert_allclose(so.Rn_int, resp.shflx + resp.lhflx + stored,
                               rtol=0, atol=1e-7)


def test_a_dry_bucket_does_not_stop_sublimation(step):
    s0, s1, _, _ = step
    # same weather as NIGHT; the leaves feel the bucket and change the canopy air a little
    loss = s0.snow_depth.data - s1.snow_depth.data
    np.testing.assert_allclose(loss[DRY_BUCKET], loss[NIGHT], rtol=1e-3)


def test_gradient_through_the_snow_step():
    def f(d):
        s1 = _step(d)[1]
        return s1.snow_depth.data[SUNNY] + s1.W_bucket.data[SUNNY]

    g, h = float(jax.grad(f)(0.0)), 1e-3
    fd = float((f(h) - f(-h)) / (2 * h))
    assert abs(g) > 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-3)
