"""Delta-scaling of the shortwave aerosol optics before mixing (issue #2824,
``RRTMGPConfig.aerosol_delta_scaling``).

- mixer: switched on, the mixed moments equal the analytic delta-scaled ones
  (grey and per-band volcanic, f = g**2 per component) and the absorption
  ``tau*(1-ssa)`` is unchanged; switched off, the old mix;
- RRTMGP solve: SW column energy budget closes for both settings and the
  switch lowers TOA reflected SW over a dark surface;
- second-order gradients through the mixer; solver cache rebuilds on the flag;
- driver config, CLI and validation carry the switch.
"""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

# Test values: two g-points in bands 0 and 1; grey aerosol at the config
# defaults; volcanic band optics differ per band.
_TAU_BG, _W_BG, _G_BG = 0.3, 0.8, 0.5
_TAU_A, _W_A, _G_A = 0.2, 0.93, 0.70
_VOLC_TAU, _VOLC_W, _VOLC_G = 0.05, (0.99, 0.95), (0.72, 0.6)


def _lib():
    return SimpleNamespace(gas_optics_sw=SimpleNamespace(
        g_point_to_bnd=jnp.array([0, 1])))


def _gas(n=3):
    return {"optical_depth": jnp.full((n,), _TAU_BG),
            "ssa": jnp.full((n,), _W_BG),
            "asymmetry_factor": jnp.full((n,), _G_BG)}


def _volc(n=3):
    w = jnp.asarray(_VOLC_W)[:, None] * jnp.ones((2, n))
    g = jnp.asarray(_VOLC_G)[:, None] * jnp.ones((2, n))
    t = jnp.full((2, n), _VOLC_TAU)
    return jnp.stack([t, t * w, t * w * g])          # (3, n_bnd, n)


def _mix(delta, igpt=1, volc=True, tau_a=_TAU_A, w_a=_W_A, g_a=_G_A):
    from legoesm.atmosphere.physics.radiation.rrtmgp.rte.two_stream import (
        _mix_sw_aerosol_and_clip,
    )
    return _mix_sw_aerosol_and_clip(
        jnp.asarray(igpt), _lib(), _gas(), jnp.full((3,), tau_a), w_a, g_a,
        _volc() if volc else None, aerosol_delta_scaling=delta)


def _moments(p):
    t = p["optical_depth"]
    return np.asarray(t), np.asarray(t * p["ssa"]), np.asarray(
        t * p["ssa"] * p["asymmetry_factor"])


def _delta(tau, w, g):
    f = g * g
    return tau * (1 - w * f), w * (1 - f) / (1 - w * f), (g - f) / (1 - f)


@pytest.mark.parametrize("igpt", [0, 1])
def test_mixer_delta_scales_each_component(igpt):
    on, off = _mix(True, igpt), _mix(False, igpt)
    parts = [(_TAU_BG, _W_BG, _G_BG), _delta(_TAU_A, _W_A, _G_A),
             _delta(_VOLC_TAU, _VOLC_W[igpt], _VOLC_G[igpt])]
    want = (sum(t for t, _, _ in parts), sum(t * w for t, w, _ in parts),
            sum(t * w * g for t, w, g in parts))
    for got, ref in zip(_moments(on), want):
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0.0)
    raw = [(_TAU_BG, _W_BG, _G_BG), (_TAU_A, _W_A, _G_A),
           (_VOLC_TAU, _VOLC_W[igpt], _VOLC_G[igpt])]
    want_off = (sum(t for t, _, _ in raw), sum(t * w for t, w, _ in raw),
                sum(t * w * g for t, w, g in raw))
    for got, ref in zip(_moments(off), want_off):
        np.testing.assert_allclose(got, ref, rtol=1e-12, atol=0.0)
    # Absorption is what delta-scaling conserves.
    absorb = lambda p: np.asarray(p["optical_depth"] * (1 - p["ssa"]))  # noqa: E731
    np.testing.assert_allclose(absorb(on), absorb(off), rtol=1e-12, atol=0.0)
    assert np.all(np.asarray(on["optical_depth"]) < np.asarray(off["optical_depth"]))


def test_mixer_non_scattering_or_isotropic_aerosol_is_unchanged():
    for w_a, g_a in ((0.0, 0.7), (0.93, 0.0)):
        on, off = _mix(True, volc=False, w_a=w_a, g_a=g_a), _mix(
            False, volc=False, w_a=w_a, g_a=g_a)
        for a, b in zip(_moments(on), _moments(off)):
            np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-15)


def test_mixer_second_order_gradients():
    def f(x):
        p = _mix(True, tau_a=x[0], w_a=x[1], g_a=x[2])
        return jnp.sum(p["optical_depth"] + p["ssa"] + p["asymmetry_factor"])
    x = jnp.array([_TAU_A, _W_A, _G_A])
    check_grads(f, (x,), order=2, modes=("fwd", "rev"))
    assert np.all(np.abs(np.asarray(jax.grad(f)(x))) > 0)


def _columns(ncol=2, nlev=10):
    T = jnp.broadcast_to(jnp.linspace(210.0, 290.0, nlev)[None, :], (ncol, nlev))
    p_half = jnp.broadcast_to(jnp.geomspace(5.0e2, 1.0e5, nlev + 1)[None, :],
                              (ncol, nlev + 1))
    return dict(T=T, p_full=0.5 * (p_half[:, 1:] + p_half[:, :-1]),
                p_half=p_half, sfc_temperature=jnp.full((ncol,), 295.0),
                q_v=jnp.full((ncol, nlev), 2.0e-3),
                cos_zenith=jnp.array([0.6, 0.3])[:ncol],
                aerosol_optical_depth=jnp.full((ncol, nlev), 0.02))


def test_solve_closes_budget_and_reflects_less():
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp import constants as rc
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    kw = _columns()
    dp = kw["p_half"][:, 1:] - kw["p_half"][:, :-1]
    out = {}
    for flag in (False, True):
        cfg = RRTMGPConfig(sfc_albedo=0.06, aerosol_delta_scaling=flag)
        o = RRTMGP.from_legoesm_config(cfg).solve_columns(**kw)
        net = o.sw_flux_down - o.sw_flux_up
        # in - out - storage: TOA net - surface net - column heating = 0
        col = jnp.sum(o.sw_heating_rate * dp, axis=1) * rc.CP_D / rc.G
        resid = net[:, 0] - net[:, -1] - col
        assert np.all(np.abs(np.asarray(resid))
                      <= 1e-10 * np.asarray(o.sw_flux_down[:, 0]) + 1e-10), flag
        out[flag] = o
    d_up = np.asarray(out[True].sw_flux_up[:, 0] - out[False].sw_flux_up[:, 0])
    assert np.all(d_up < -0.1), d_up
    # same incident flux; LW untouched by an SW-only switch
    np.testing.assert_allclose(out[True].sw_flux_down[:, 0],
                               out[False].sw_flux_down[:, 0], rtol=1e-14)
    np.testing.assert_array_equal(out[True].lw_flux_up, out[False].lw_flux_up)


def test_solver_cache_key_carries_flag():
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    key = RRTMGP._instance_cache_key
    assert key(RRTMGPConfig(aerosol_delta_scaling=False)) == key(RRTMGPConfig())
    assert key(RRTMGPConfig(aerosol_delta_scaling=True)) != key(RRTMGPConfig())
    assert not RRTMGPConfig().aerosol_delta_scaling


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("tau_v", [0.0, 1e-25, 1e-13, 0.05])
def test_volcanic_gradient_finite_at_tiny_optical_depth(dtype, tau_v):
    from legoesm.atmosphere.physics.radiation.rrtmgp.rte.two_stream import (
        _mix_sw_aerosol_and_clip,
    )
    def f(t):
        w, g = jnp.asarray(0.99, dtype), jnp.asarray(0.72, dtype)
        m = jnp.stack([t, t * w, t * w * g])[:, None, None] * jnp.ones(
            (3, 2, 3), dtype)
        gas = {k: v.astype(dtype) for k, v in _gas().items()}
        p = _mix_sw_aerosol_and_clip(
            jnp.asarray(1), _lib(), gas, jnp.zeros((3,), dtype), 0.93, 0.7,
            m, aerosol_delta_scaling=True)
        return jnp.sum(p["optical_depth"] + p["ssa"] + p["asymmetry_factor"])
    gr = jax.grad(f)(jnp.asarray(tau_v, dtype))
    assert np.isfinite(np.asarray(gr)), gr


def test_driver_cli_and_validation():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import rrtmgp_config_from_experiment
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)
    from scripts.run.run_coupled import build_parser as coupled_parser
    assert rrtmgp_config_from_experiment(ExperimentConfig(
        radiation="rrtmgp", rrtmgp_aerosol_delta_scaling=True)
    ).aerosol_delta_scaling is True
    assert rrtmgp_config_from_experiment(
        ExperimentConfig(radiation="rrtmgp")).aerosol_delta_scaling is False
    p = build_arg_parser()
    off = build_config_from_args(_postprocess_args(
        p.parse_args(["--dataset", "analytical"]), p))
    on = build_config_from_args(_postprocess_args(p.parse_args(
        ["--dataset", "analytical", "--rrtmgp-aerosol-delta-scaling"]), p))
    assert (off.rrtmgp_aerosol_delta_scaling,
            on.rrtmgp_aerosol_delta_scaling) == (False, True)
    assert coupled_parser().parse_args(
        ["--rrtmgp-aerosol-delta-scaling"]).rrtmgp_aerosol_delta_scaling is True
    with pytest.raises(ValueError, match="rrtmgp_aerosol_delta_scaling"):
        ExperimentConfig(radiation="gray",
                         rrtmgp_aerosol_delta_scaling=True).validate_strict()


def test_plot_script_reflected_helper():
    from scripts.plot.plot_aerosol_delta_scaling import reflected
    off, on = reflected(0.2, [0.5], False), reflected(0.2, [0.5], True)
    assert off.shape == (1,) and np.all(on < off)
