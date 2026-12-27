"""Issue #3036: float32 solves the canopy columns that float64 solves."""

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.land import MultiLayerLandConfig, step_multilayer_land
from legoesm.land.scm import LandColumnModel, constant_land_forcing
from legoesm.thermo import saturation_mixing_ratio

_NCOL = 64


def _cold_step(policy, x64):
    jax.config.update("jax_enable_x64", x64)
    set_policy(policy)
    rng = np.random.default_rng(0)
    T, sw, rh, wind = (rng.uniform(lo, hi, _NCOL) for lo, hi in (
        (255.0, 310.0), (0.0, 900.0), (0.2, 0.95), (0.5, 12.0)))
    forcing = constant_land_forcing(ncol=_NCOL)
    dtype = forcing.sw_down.dtype
    q = rh * np.asarray(saturation_mixing_ratio(jnp.asarray(T), jnp.asarray(1.0e5)))
    forcing = forcing._replace(**{k: jnp.asarray(v, dtype) for k, v in dict(
        T_lowest=T, sw_down=sw, q_lowest=q, u_lowest=wind,
        lw_down=0.8 * constants.sigma_sb * T**4).items()})
    config = MultiLayerLandConfig()
    model = LandColumnModel.create(config=config, ncol=_NCOL, dt=1800.0, forcing=forcing)
    state, response = jax.jit(lambda s, f: step_multilayer_land(
        s, f, config, 1.0, 1800.0, lat=None, doy=0.0)[:2])(model.state, forcing)
    # A rejected column keeps no canopy state.
    solved = np.isfinite(np.asarray(state.canopy_x)).all(axis=1)
    return solved, np.asarray(response.shflx), np.asarray(response.lhflx)


def test_float32_solves_what_float64_solves():
    solved32, sh32, lh32 = _cold_step(PrecisionPolicy.fp32(), False)
    assert sh32.dtype == np.float32
    solved64, sh64, lh64 = _cold_step(PrecisionPolicy.fp64(), True)
    assert sh64.dtype == np.float64
    assert solved64.sum() >= _NCOL - 1
    # The limit is an estimate: in a 512-column sweep one column float64 solves
    # was still rejected. The 1e-8 gate alone rejected a third of them.
    assert (solved32 != solved64).sum() <= 1
    solved = solved32 & solved64
    # 0.0584 W/m2: largest float32 error in that sweep over the 339 columns
    # the 1e-8 gate alone accepted. The rounding floor may not add to it.
    np.testing.assert_allclose(sh32[solved], sh64[solved], rtol=0, atol=0.0584)
    np.testing.assert_allclose(lh32[solved], lh64[solved], rtol=0, atol=0.0584)
