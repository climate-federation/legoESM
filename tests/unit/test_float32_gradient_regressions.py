"""Replay the isolated failing columns with production precision, even in x64 CI."""

import operator
from contextlib import contextmanager

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from tests.unit import test_bechtold as bechtold
from tests.unit import test_diff_atmosphere_physics as atmosphere
from tests.unit import test_diff_ocean_operators as ocean


@contextmanager
def production_precision():
    previous = get_policy()
    try:
        with jax.enable_x64(False):
            set_policy(PrecisionPolicy.fp32())
            yield
    finally:
        set_policy(previous)


def morrison_qv():
    case = atmosphere.TestMicrophysicsGrad()
    case.build_column()
    case.test_grad_wrt_qv("morrison")


def morrison_ice():
    case = atmosphere.TestMicrophysicsGrad()
    case.build_column()
    case.test_grad_wrt_ice_hydrometeors_at_zero("morrison")


ATMOSPHERE_CASES = (
    bechtold.test_bechtold_f1_turnover_grad_finite,
    bechtold.test_bechtold_f1_turnover_grad_finite_on_quiescent_column,
    bechtold.test_bechtold_grad_through_cape_pbl_depth,
    bechtold.test_bechtold_grad_through_epsilon_deep,
    bechtold.test_bechtold_orchestrator_grad_through_phys_state,
    bechtold.test_ifs_cape_closure_grad_finite_convecting_and_quiescent,
    bechtold.test_penetrative_downdraft_transport_differentiable,
    morrison_qv,
    morrison_ice,
)


@pytest.mark.parametrize("case", ATMOSPHERE_CASES, ids=lambda case: case.__name__)
def test_atmosphere_float32(case):
    with production_precision():
        case()


def _microphysics_calls(q, n):
    from legoesm.atmosphere.physics.microphysics import _warm_rain as rain
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState

    cfg = MorrisonConfig(warm_rain_scheme="kk2000")
    dt = 20.0
    rho = np.ones(q.shape, dtype=q.dtype)
    T, p = 263.0 * rho, 8.0e4 * rho
    water = 1.0e-3 * rho
    return {
        "autoconversion_kk2000": lambda: rain.autoconversion_kk2000(
            q, n, rho, dt),
        "self_collection_breakup_sb2001": lambda: rain.self_collection_breakup_sb2001(
            n, q, rho, cfg, dt),
        "rain_freezing_bigg": lambda: rain.rain_freezing_bigg(
            q, n, T, rho, cfg, dt),
        "snow_deposition_m2005": lambda: rain.snow_deposition_m2005(
            water, q, n, 2 * water, T, p, rho, cfg, dt),
        "snow_riming_psacws": lambda: rain.snow_riming_psacws(
            water, q, n, T, rho, cfg, dt),
        "snow_melting_psmlt": lambda: rain.snow_melting_psmlt(
            q, n, T + 20, p, rho, cfg, dt),
        "snow_self_aggregation_nsagg": lambda: rain.snow_self_aggregation_nsagg(
            q, n, rho, cfg, dt),
        "graupel_lamg": lambda: rain.graupel_lamg(
            q, rho, cfg, n),
        "graupel_lamg_single_moment": lambda: rain.graupel_lamg(
            q, rho, cfg),
        "graupel_rain_accretion_pracg": lambda: rain.graupel_rain_accretion_pracg(
            q, n, water, T, rho, cfg, dt),
        "snow_to_graupel_pgsacw": lambda: rain.snow_to_graupel_pgsacw(
            water, q, n, water / dt, rho, cfg, dt),
        "rain_evaporation_m2005": lambda: rain.rain_evaporation_m2005(
            water, q, n, 2 * water, T, p, rho, cfg, dt),
        "morrison_microphysics": lambda: morrison_microphysics(
            T, water, HydrometeorState(q, q, q, q, q, n, n, n, n, n),
            p, jnp.broadcast_to(jnp.array([7.9e4, 8.1e4], dtype=q.dtype), (q.shape[0], 2)),
            rho, 300.0 * rho, dt, cfg),
    }


@pytest.mark.parametrize("name", _microphysics_calls(np.zeros((1, 1)), None).keys())
def test_microphysics_empty_float32(name):
    with production_precision():
        def loss(q, n):
            output = _microphysics_calls(q, n)[name]()
            return sum(jnp.sum(x) for x in jax.tree.leaves(output))

        # The aggregation donor denominator is N_s itself. Exercise its floor too.
        q = jnp.zeros((2, 1), dtype=jnp.float32)
        n = jnp.array([[1.0e4], [0.0]], dtype=q.dtype)
        for grad in jax.grad(loss, (0, 1))(q, n):
            assert grad.dtype == jnp.float32
            assert jnp.all(jnp.isfinite(grad)), grad


def test_iwm_float32(monkeypatch):
    from legoesm.ocean.physics.vertical_mixing import internal_wave_mixing as iwm

    with production_precision():
        forcing, depth, dz, h, n2, cfg = ocean.TestAuxiliaryMixingSchemes._iwm_inputs(
            True, jnp.float32)

        def evaluate(x):
            return iwm.compute_iwm_diffusivity(
                forcing, depth, dz, h, x, cfg=cfg, rho_0=float(constants.rho_ocean))

        with monkeypatch.context() as old:
            old.setattr(iwm, "stable_div", operator.truediv)
            reference = evaluate(n2)
        for actual, expected in zip(evaluate(n2), reference, strict=True):
            assert actual.dtype == jnp.float32
            np.testing.assert_array_equal(actual, expected)

        def loss(x):
            return sum(jnp.sum(y ** 2) for y in evaluate(x))

        ocean.assert_gradient_ok(jax.grad(loss)(n2), "iwm d/dN2", min_nonzero_frac=0.5)


def test_catke_float32(monkeypatch):
    from legoesm.ocean.physics.vertical_mixing import catke

    with production_precision():
        e, *args = ocean.TestCATKEClosureLeaf._inputs()

        def rate(x):
            return catke.catke_dissipation_rate(x, *args, catke.CATKEConfig())

        with monkeypatch.context() as old:
            old.setattr(catke, "stable_div", operator.truediv)
            reference = rate(e)
        assert reference.dtype == jnp.float32
        np.testing.assert_array_equal(rate(e), reference)
        # At hab=0, omega²=e/(1e-20)² has derivative 1e40, outside
        # float32. Differentiate omega itself at the identical six points.
        g = jax.grad(lambda x: jnp.sum(rate(x)))(e)
        ocean.assert_gradient_ok(g, "catke d/de", min_nonzero_frac=0.5)
        assert g[-1] > 0
