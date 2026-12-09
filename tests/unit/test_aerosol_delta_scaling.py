"""Default-off switch ``RRTMGPConfig.aerosol_delta_scaling``: SW aerosol
optics (grey and the per-band moments: volcanic, and the CAM6 modal aerosol
that is added to the same slot) delta-scaled with f = g**2 before mixing.

Equals an independent hand-built reference, differs from the off path
(fails if the switch is ignored), finite non-zero gradient; CLI round trip.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)


def _columns(ncol=2, nlev=10):
    T = jnp.broadcast_to(jnp.linspace(210.0, 290.0, nlev)[None, :], (ncol, nlev))
    p_half = jnp.broadcast_to(jnp.geomspace(5.0e2, 1.0e5, nlev + 1)[None, :],
                              (ncol, nlev + 1))
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    return dict(T=T, p_full=p_full, p_half=p_half,
                sfc_temperature=jnp.full((ncol,), 295.0),
                q_v=jnp.full((ncol, nlev), 2.0e-3),
                cos_zenith=jnp.array([0.6, 0.3])[:ncol],
                aerosol_optical_depth=jnp.full((ncol, nlev), 0.02))


def _solver(**kw):
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    cfg = RRTMGPConfig(**kw)
    return RRTMGP.from_legoesm_config(cfg), cfg


def _volc(kw, tau=0.05, ssa=0.99, g=0.72, layers=slice(1, 4)):
    ncol, nlev = kw["T"].shape
    t = jnp.zeros((ncol, nlev, 14)).at[:, layers, :].set(tau)
    return jnp.stack([t, t * ssa, t * ssa * g], axis=2)


# ---------------------------------------------------------------- delta scaling
def test_grey_delta_scaling_equals_hand_scaled_inputs():
    """ON == OFF fed tau(1 - w g^2), w' = (w - w g^2)/(1 - w g^2),
    g' = g/(1 + g); and ON differs from plain OFF."""
    kw = _columns()
    off, cfg = _solver()
    on, _ = _solver(aerosol_delta_scaling=True)
    w, g = cfg.aerosol_ssa, cfg.aerosol_g
    f = w * g * g
    ref, _ = _solver(aerosol_ssa=(w - f) / (1 - f), aerosol_g=g / (1 + g))
    a = on.solve_columns(**kw)
    # also under jit (the scalar ssa/g scaling must not need concrete inputs)
    a_jit = jax.jit(lambda k: on.solve_columns(**k))(kw)
    np.testing.assert_allclose(a_jit.sw_flux_up, a.sw_flux_up, rtol=1e-12)
    b = ref.solve_columns(**{**kw, "aerosol_optical_depth":
                             kw["aerosol_optical_depth"] * (1 - f)})
    c = off.solve_columns(**kw)
    for fld in ("sw_flux_up", "sw_flux_down", "sw_heating_rate"):
        np.testing.assert_allclose(getattr(a, fld), getattr(b, fld),
                                   rtol=1e-12, atol=1e-10)
    # Delta-scaling makes the aerosol less reflective: TOA upward SW drops.
    assert np.all(np.asarray(c.sw_flux_up[:, 0] - a.sw_flux_up[:, 0]) > 0.05)


def test_volcanic_delta_scaling_equals_moment_form():
    """Volcanic moments ON == OFF fed m_k - m2^2/m1 (the delta-M form, f=g^2),
    with no grey aerosol so only the volcanic path is tested."""
    kw = {**_columns(), "aerosol_optical_depth": None}
    off, _ = _solver()
    on, _ = _solver(aerosol_delta_scaling=True)
    volc = _volc(kw)
    s = volc[:, :, 2] ** 2 / jnp.where(volc[:, :, 1] > 0, volc[:, :, 1], 1.0)
    volc_ref = volc - s[:, :, None, :]
    a = on.solve_columns(**kw, aerosol_volcanic_moments_sw=volc)
    b = off.solve_columns(**kw, aerosol_volcanic_moments_sw=volc_ref)
    c = off.solve_columns(**kw, aerosol_volcanic_moments_sw=volc)
    for fld in ("sw_flux_up", "sw_flux_down", "sw_heating_rate"):
        np.testing.assert_allclose(getattr(a, fld), getattr(b, fld),
                                   rtol=1e-12, atol=1e-10)
    assert np.all(np.asarray(c.sw_flux_up[:, 0] - a.sw_flux_up[:, 0]) > 0.05)


def test_delta_scaling_refuses_per_band_grey_optics():
    kw = _columns()
    on, _ = _solver(aerosol_delta_scaling=True, aerosol_ssa_bands=(0.9,) * 14)
    with pytest.raises(ValueError, match="aerosol_delta_scaling needs scalar"):
        on.solve_columns(**kw)


def test_delta_scaling_is_in_the_solver_cache_key():
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    assert (RRTMGP._instance_cache_key(RRTMGPConfig())
            != RRTMGP._instance_cache_key(RRTMGPConfig(aerosol_delta_scaling=True)))


def test_delta_scaling_gradient_finite_and_correct():
    kw = _columns()
    on, _ = _solver(aerosol_delta_scaling=True)

    def toa_up(x):
        return jnp.sum(on.solve_columns(
            **{**kw, "aerosol_optical_depth": kw["aerosol_optical_depth"] * x[0]},
            aerosol_volcanic_moments_sw=_volc(kw) * x[1]).sw_flux_up[:, 0])

    x0 = jnp.array([1.0, 1.0])
    g = jax.grad(toa_up)(x0)
    assert np.all(np.isfinite(g)) and np.all(np.asarray(g) > 0.0)
    check_grads(toa_up, (x0,), order=1, modes=["rev"], atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------- CLI / config
def test_cli_flags_flow_to_config_and_rrtmgp():
    from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)
    parser = build_arg_parser()
    off = build_config_from_args(_postprocess_args(
        parser.parse_args(["--dataset", "analytical"]), parser))
    assert off.rrtmgp_aerosol_delta_scaling is False
    on = build_config_from_args(_postprocess_args(parser.parse_args([
        "--dataset", "analytical", "--rrtmgp-aerosol-delta-scaling"]), parser))
    assert on.rrtmgp_aerosol_delta_scaling is True
    assert rrtmgp_config_from_experiment(on).aerosol_delta_scaling is True
    assert rrtmgp_config_from_experiment(off).aerosol_delta_scaling is False


def test_validate_strict_refuses_inert_switches():
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError) as exc:
        ExperimentConfig(radiation="gray", rrtmgp_aerosol_delta_scaling=True
                         ).validate_strict()
    text = str(exc.value)
    assert "rrtmgp_aerosol_delta_scaling=True needs radiation" in text
