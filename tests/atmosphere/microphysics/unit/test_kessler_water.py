"""Kessler at its default smoothing creates no water in subsaturated air.

The saturation adjustment may only evaporate cloud that exists: after the step
no cloud is negative (so no downstream positivity floor can create water), and
a rain-free column keeps its total water exactly.  Tolerance (GLM/Claude vote
2026-11-04): column water change within 1e-12 of the column water, fp64.
"""
from __future__ import annotations

import runpy
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[4]
FIXTURE = ROOT / "tests/atmosphere/oracle_fixtures/kessler.npz"
PROBE = runpy.run_path(str(ROOT / "scripts/validate/oracle/kessler/clear_air_probe.py"))


def _columns(rh_scale):
    fx = np.load(FIXTURE)
    T, qv, pf, rho, dz = (jnp.asarray(fx[k]) for k in
                          ("col_T", "col_q_v", "col_p_full", "col_rho", "col_dz"))
    z = jnp.zeros_like(T)
    return T, rh_scale * qv, z, z, pf, rho, dz


@pytest.mark.parametrize("dt", [1200.0, 300.0])
def test_dry_columns_create_no_water(dt):
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_step_states
    T, qv, qc, qr, pf, rho, dz = _columns(0.3)
    T1, qv1, qc1, qr1, pr, _ = kessler_step_states(
        T, qv, qc, qr, pf, rho, dz, dt, KesslerConfig())
    assert float(jnp.min(qc1)) >= 0.0, float(jnp.min(qc1))
    assert float(jnp.min(qr1)) >= 0.0
    w0 = jnp.sum((qv + qc + qr) * rho * dz, axis=-1)
    w1 = jnp.sum((qv1 + qc1 + qr1) * rho * dz, axis=-1) + pr * dt
    rel = np.asarray(jnp.abs(w1 - w0) / w0)
    assert rel.max() <= 1.0e-12, rel.max()


@pytest.mark.parametrize("qv0", [0.0, 1.0e-10])
def test_condensation_never_exceeds_the_water_present(qv0):
    """Hot, (nearly) vapour-free columns: the smoothed switch may not condense
    more than exists (the vapour floor would create the difference)."""
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_step_states
    T, qv, qc, qr, pf, rho, dz = _columns(1.0)
    T = jnp.full_like(T, 320.0)
    qv = jnp.full_like(qv, qv0)
    out = kessler_step_states(T, qv, qc, qr, pf, rho, dz, 300.0, KesslerConfig())
    w0 = jnp.sum((qv + qc + qr) * rho * dz, axis=-1)
    w1 = jnp.sum((out[1] + out[2] + out[3]) * rho * dz, axis=-1) + out[4] * 300.0
    if qv0 == 0.0:
        # roundoff of the smoothed clip only (measured 2.5e-16 kg m-2); the
        # switch without the upper bound condensed ~3e-6 kg m-2 at 320 K
        assert float(jnp.max(jnp.abs(w1))) <= 1.0e-12, float(jnp.max(jnp.abs(w1)))
    else:
        rel = np.asarray(jnp.abs(w1 - w0) / w0)
        assert rel.max() <= 1.0e-12, rel.max()


def test_gradient_across_the_saturation_switch():
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_step_states
    T, qv, qc, qr, pf, rho, dz = _columns(1.0)
    cfg = KesslerConfig()

    def cloud_after(scale):
        out = kessler_step_states(T, scale * qv, qc, qr, pf, rho, dz, 300.0, cfg)
        return jnp.sum(out[2])

    # All cells are subsaturated at 0.95. The C2 taper is exactly zero there.
    # The old nonzero derivative came from the softplus tail.
    assert float(jax.grad(cloud_after)(jnp.asarray(0.95))) == 0.0
    for scale in (1.0, 1.05):
        g = jax.grad(cloud_after)(jnp.asarray(scale))
        assert np.isfinite(float(g)) and float(g) != 0.0, (scale, float(g))
        check_grads(cloud_after, (jnp.asarray(scale),), order=1,
                    modes=("rev",), eps=1e-6)


@pytest.mark.parametrize(("target", "cloud_fraction"), [(0.3, 0.0), (0.6, 0.5)])
def test_check_grads_through_the_saturation_band(target, cloud_fraction):
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig

    temperature, qv, qc, width = PROBE["band_cells"]([target], cloud_fraction)
    sharpness = KesslerConfig().saturation_sharpness

    def cell_after(dtemp, dvapour, dcloud=0.0, *, k=sharpness):
        temp_after, qv_after, qc_after, _ = PROBE["step"](
            temperature + dtemp, qv + dvapour * (1e-3 * width),
            qc + dcloud * (1e-3 * width), k, PROBE["CELL_DT"],
            autoconversion_rel_width=None if k == sharpness else 0.0)
        return ((temp_after - temperature)[0], ((qv_after - qv) / width)[0],
                (qc_after / width)[0])

    u = jnp.asarray(0.0)
    # Clear cell: q_c = 0 sits on the oracle's exact cloud floor
    # max(q_c - autoconversion, 0), so only T and q_v are perturbed there.
    inputs = (u, u, u) if cloud_fraction > 0.0 else (u, u)
    derivative = jax.grad(lambda v: cell_after(u, v, u)[2])(u)
    hard_derivative = jax.grad(lambda v: cell_after(u, v, u, k=1e30)[2])(u)
    assert bool(jnp.isfinite(derivative)) and derivative != 0.0
    assert abs(derivative - hard_derivative) > 1e-8 * abs(hard_derivative)
    check_grads(jax.jit(cell_after), inputs, order=2, modes=("fwd", "rev"))
    if cloud_fraction > 0.0:
        # KNOWN DIFFERENCE: this supersaturated thin cloud loses cloud under the
        # taper while the reference condenses.
        assert cell_after(u, u)[2] < cloud_fraction < cell_after(u, u, k=1e30)[2]


def test_saturation_hessian_is_continuous_at_the_band_edge():
    """C2 at the upper join (t = 1) of the clear-air band. check_grads cannot
    certify this point: its central difference crosses the jump in the third
    derivative and errs by eps*jump/4 (measured, linear in eps). Instead the
    autodiff Hessian is compared with its one-sided limits (third-order
    Richardson from samples at s, 2s, 4s). On the warm side, samples within
    about 2e-6 K of the join fall where the quintic's output clip binds and
    the sampled curvature is erratic (measured); the step keeps all samples
    outside that zone."""
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig

    temperature, qv, qc, width = PROBE["band_cells"]([1.0], 0.0)
    sharpness = KesslerConfig().saturation_sharpness

    def cell_after(dtemp):
        temp_after, qv_after, qc_after, _ = PROBE["step"](
            temperature + dtemp, qv, qc, sharpness, PROBE["CELL_DT"])
        return jnp.stack([(temp_after - temperature)[0], ((qv_after - qv) / width)[0],
                          (qc_after / width)[0]])

    hessian = jax.jit(jax.hessian(cell_after))
    step = 1.0e-5   # K; warming enters the band, cooling the exact side

    def one_sided(s):
        return (8 * hessian(s) - 6 * hessian(2 * s) + hessian(4 * s)) / 3

    at_join = hessian(0.0)
    assert bool(jnp.all(jnp.abs(at_join) > 1e-6))
    # the warm samples see the taper's curvature (measured 0.14 relative)
    assert bool(jnp.all(jnp.abs(hessian(step) - at_join) > 1e-3 * jnp.abs(at_join)))
    np.testing.assert_allclose(one_sided(-step), at_join, rtol=1e-6)
    np.testing.assert_allclose(one_sided(step), at_join, rtol=1e-6)


@pytest.mark.parametrize("target", [0.0, 0.5, 0.75, 1.0])
def test_check_grads_through_the_autoconversion_band(target):
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_step_states

    cfg = KesslerConfig()
    rw = cfg.autoconversion_rel_width
    threshold = cfg.autoconversion_threshold
    band = rw * threshold
    temperature = jnp.full((1,), 290.0)
    dt = PROBE["CELL_DT"]
    qv, _ = PROBE["kessler_saturation"](temperature, dt)
    qc = jnp.full_like(temperature, threshold * (1.0 + target * rw))

    def cell_after(dqc, dthr, *, rel_width=rw):
        inputs = PROBE["_cells"](temperature, qv, qc + dqc * (1e-3 * band))
        out = kessler_step_states(
            *inputs, dt, KesslerConfig(
                autoconversion_threshold=threshold + dthr * (1e-3 * band),
                autoconversion_rel_width=rel_width))
        return out[2][0, 1] / band, out[3][0, 1] / band

    zero = jnp.asarray(0.0)
    qc_after, qr_after = cell_after(zero, zero)
    np.testing.assert_allclose((qc_after + qr_after) * band, qc[0], rtol=1e-12, atol=0)
    cell_after_jit = jax.jit(cell_after)
    interior = 0.0 < target < 1.0
    if interior:
        derivative = jax.grad(lambda dqc: cell_after(dqc, zero)[1])(zero)
        hard_derivative = jax.grad(lambda dqc: cell_after(dqc, zero, rel_width=0.0)[1])(zero)
        assert abs(derivative - hard_derivative) > 1e-8 * abs(hard_derivative)
        # Moving cloud and threshold together keeps the excess fixed.
        one = jnp.ones_like(zero)
        _, (_, rain_tangent) = jax.jvp(cell_after_jit, (zero, zero), (one, one))
        expected = -2.0 * cfg.autoconversion_rate * dt * 1e-3 * rw * target**2 * (1.0 - target)
        np.testing.assert_allclose(rain_tangent, expected, rtol=1e-8, atol=0)
    check_grads(cell_after_jit, (zero, zero), order=2, modes=("fwd", "rev"))


def test_no_rain_at_or_below_the_autoconversion_threshold():
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig

    cfg = KesslerConfig()
    temperature = jnp.full((3,), 290.0)
    dt = PROBE["CELL_DT"]
    qv, _ = PROBE["kessler_saturation"](temperature, dt)
    qc = jnp.asarray([0.5, 0.9, 1.0]) * cfg.autoconversion_threshold
    qr_after = PROBE["step"](temperature, qv, qc, cfg.saturation_sharpness, dt)[3]
    assert bool(jnp.all(qr_after == 0.0))


def test_clear_air_below_saturation_never_condenses():
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig

    rh = jnp.tile(jnp.asarray([0.5, 0.8, 0.9, 0.97, 0.99, 0.999]), 3)
    temperature = jnp.repeat(jnp.asarray(PROBE["TEMPS_K"]), 6)
    dt = PROBE["CELL_DT"]
    qvs, _ = PROBE["kessler_saturation"](temperature, dt)
    qv = rh * qvs
    qc = jnp.zeros_like(temperature)
    after = PROBE["step"](temperature, qv, qc, KesslerConfig().saturation_sharpness, dt)
    for actual, before in zip(after[:3], (temperature, qv, qc)):
        np.testing.assert_array_equal(actual, before)


def test_subsaturated_cloud_evaporates():
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig

    temperature = jnp.full((2,), 290.0)
    dt = PROBE["CELL_DT"]
    qvs, _ = PROBE["kessler_saturation"](temperature, dt)
    qv = 0.9 * qvs
    qc = jnp.asarray([1e-5, 5e-3])
    after = PROBE["step"](temperature, qv, qc, KesslerConfig().saturation_sharpness, dt)[2]
    hard = PROBE["step"](temperature, qv, qc, PROBE["HARD"], dt, autoconversion_rel_width=0.0)[2]
    assert bool(jnp.all(after < qc))
    np.testing.assert_allclose(after, hard, rtol=1e-12, atol=0)
