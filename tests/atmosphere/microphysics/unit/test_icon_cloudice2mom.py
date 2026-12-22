"""Dust-free two-moment cloud ice against the compiled ICON CPU oracle."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics.microphysics import icon_cloudice2mom as port
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches


ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "cloudice2mom"
FIXTURES = PV / "banked" / "fixtures"
COMPARE = runpy.run_path(str(PV / "port" / "compare_port.py"))
GAPS = runpy.run_path(str(PV / "port" / "smooth_gaps.py"))
CASES = tuple(json.loads((FIXTURES / "meta.json").read_text()))
FAMILIES = tuple(port.ICON_CLOUDICE2MOM_HARD_LIMIT)


def test_compiled_hard_limit_and_mutant(tmp_path):
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1", XLA_FLAGS=COMPARE["XLA_FLAGS"])
    report = tmp_path / "hard.json"
    cmd = [sys.executable, str(PV / "port" / "compare_port.py"), str(FIXTURES), "--json", str(report)]
    checked = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    results = json.loads(report.read_text())
    assert set(results) == set(CASES)
    assert all(case["accepted"] and len(case["stats"]) == 20 for case in results.values())
    mutant = subprocess.run(cmd + ["--case", "base", "--mutant"], env=env, capture_output=True, text=True)
    assert mutant.returncode == 1, mutant.stdout + mutant.stderr
    assert json.loads(report.read_text())["base"]["stats"]["qr"]["n_not_bitwise_normal"] > 0


@pytest.fixture(scope="module", params=CASES)
def bank_case(request):
    meta, arrays, _ = COMPARE["case_inputs"](FIXTURES, request.param)
    return request.param, meta, arrays


@pytest.mark.parametrize("family", (*FAMILIES, "default"))
def test_per_column_rule5_gap(bank_case, family):
    name, meta, arrays = bank_case
    with jax.enable_x64():
        hard, _ = COMPARE["run_port"](arrays, meta, port.ICON_CLOUDICE2MOM_HARD_LIMIT)
        soft, _ = COMPARE["run_port"](arrays, meta, GAPS["widths_for"](family))
    gap = GAPS["column_gap"](soft, hard)
    expected = json.loads((PV / "banked" / "smooth_gaps.json").read_text())[name][family]
    np.testing.assert_allclose(gap, expected, rtol=1.0e-6, atol=1.0e-12)
    if family == "default":
        residual, precip = GAPS["column_water_residual"](arrays, soft, meta["opts"])
        np.testing.assert_allclose(residual, 0.0, rtol=0, atol=1.0e-12)
        assert np.max(precip) > 1.0e-8  # omitting the surface term would fail the gate
        assert float(jnp.min(soft.ninact)) >= 0.0


def _switch(family, sw, u):
    if family == "presence_width":
        x = u * 1.0e-9
        return sw.pres(x > 0.0, x, 0.0)
    if family == "temperature_width_K":
        x = u * 0.1
        return sw.tgt(x > 0.0, x)
    if family == "limiter_rel_width":
        return sw.max(1.0, 1.0 + u * 0.01)
    if family == "positive_part_rel_width":
        x = u * 0.01
        return sw.pos(jnp.maximum(x, 0.0), x, 1.0)
    return sw.cgt(1.0 + u * 0.02 > 1.0, 1.0 + u * 0.02, 1.0)


@pytest.mark.parametrize("family", FAMILIES)
def test_hard_and_default_switch_gradients(family):
    with jax.enable_x64():
        u = jnp.asarray(0.35)
        hard = Switches(port.ICON_CLOUDICE2MOM_HARD_LIMIT)
        soft = Switches(GAPS["widths_for"](family))

        def f(x):
            return _switch(family, soft, x)

        assert _switch(family, hard, u) != f(u)
        grad = jax.grad(f)(u)
        assert jnp.isfinite(grad) and grad != 0.0
        different = jax.grad(lambda x: jnp.asarray(_switch(family, hard, x), dtype=x.dtype))(u)
        assert grad != different
        check_grads(f, (u,), order=1, modes=("fwd", "rev"), eps=1.0e-5, atol=1.0e-8, rtol=1.0e-6)


def test_tropics_geometry_and_r14():
    with jax.enable_x64():
        lat = jnp.deg2rad(jnp.asarray([-31., -30., -27.5, -25., 0., 25., 27.5, 30., 31.]))
        mask = jax.jit(port.icon_tropics_mask)(lat)
        # Fortran also converts radians with a rounded 180/pi. The nearest
        # representable radian value for 30 degrees can lie inside the ramp.
        degrees = np.abs(np.asarray(lat) * (180.0 / np.pi))
        expected = np.where(degrees < 25, 1.0, np.where(degrees > 30, 0.0, (30 - degrees) / 5))
        np.testing.assert_array_equal(mask, expected)
        np.testing.assert_allclose(mask, [0, 0, 0.5, 1, 1, 1, 0.5, 0, 0], rtol=0, atol=1e-15)
        values = jnp.array([0.0, -0.0, np.nextafter(0.0, 1.0), constants.T_freeze])
        np.testing.assert_array_equal(np.asarray(port.make_normalized(values)).view(np.uint64),
                                      np.asarray(values).view(np.uint64))


def test_kernel_tangent_and_nuclei_relaxation():
    with jax.enable_x64():
        _, a, _ = COMPARE["case_inputs"](FIXTURES, "base")
        # Warm, clear columns isolate relaxation and its positivity band.
        fields = {k: jnp.asarray(v[:1, :1] if v.ndim == 2 else v[:1]) for k, v in a.items()}
        fields.update(t=jnp.full((1, 1), constants.T_freeze), ninact=jnp.full((1, 1), 100.0),
                      qv=jnp.full((1, 1), 1.0e-3), w=jnp.zeros((1, 1)))
        for name in ("qi", "qc", "qr", "qs", "qni"):
            fields[name] = jnp.zeros((1, 1))
        f = port.IconCloudice2momFields(**fields)
        config = port.IconCloudice2momConfig()
        c = port.icon_cloudice2mom_coefficients(config)

        @jax.jit
        def update(nuclei, dt=30.0):
            out = port.cloudice2mom_run(
                f._replace(ninact=nuclei.reshape(1, 1)), c, zdt=dt, qi0=0.0,
                qc0=0.0, iv_start=0, iv_end=1, k_start=0, l_cv=False,
                ldass_lhn=False, ldiag_ttend=False, ldiag_qtend=False, ithermo_water=0,
                widths=port.icon_cloudice2mom_widths(config))
            return out.ninact[0, 0]

        n0 = jnp.asarray(100.0)
        np.testing.assert_allclose(update(n0), 100.0 * (1.0 - 30.0 / 900.0), rtol=0, atol=1e-13)
        assert 0.0 < jax.grad(update)(n0) < 1.0
        check_grads(update, (n0,), order=1, modes=("fwd", "rev"), eps=1.0e-4, atol=1.0e-8)

        # A long step places the residual inside the relative clipping band.
        # Verify that a hard MAX replacing the smoothing would fail.
        def near_floor(nuclei):
            return update(nuclei, 895.0)

        after_relaxation = 1.0 - 895.0 / 900.0
        reference = 100.0 * after_relaxation
        band = config.positive_part_rel_width * (100.0 + 100.0 * 895.0 / 900.0)
        ratio = reference / band
        np.testing.assert_allclose(near_floor(n0), reference * ratio * (2.0 - ratio),
                                   rtol=1.0e-6, atol=1.0e-12)
        assert 0.0 < jax.grad(near_floor)(n0) < after_relaxation
        check_grads(near_floor, (n0,), order=1, modes=("fwd", "rev"), eps=1.0e-4, atol=1.0e-8)


def test_bottom_borrow_credits_smoothed_flux():
    from legoesm.atmosphere.physics.microphysics.icon_cloudice import icon_ice_sublimation

    with jax.enable_x64():
        sw = Switches(GAPS["default_widths"]())
        args = tuple(map(jnp.asarray, (True, True, -1.499, -2., 1.499, 1., 1., 1., 1., 1., 1., 1.)))
        stored, flux, *_ = icon_ice_sublimation(sw, *args, conserve=True)
        assert 0.0 < flux < 1.0
        np.testing.assert_allclose(stored - 1.0 + 0.5 * (flux - 1.0), 0.0, rtol=0, atol=1.0e-15)
        # Negative control: the old update credits the hard predictor amount.
        old_stored, old_flux, *_ = icon_ice_sublimation(sw, *args)
        assert abs(old_stored - 1.0 + 0.5 * (old_flux - 1.0)) > 1.0e-6


def test_nucleation_temperature_threshold_and_latent_heat():
    with jax.enable_x64():
        _, arrays, _ = COMPARE["case_inputs"](FIXTURES, "base")
        fields = {k: jnp.asarray(v[:1, :1] if v.ndim == 2 else v[:1]) for k, v in arrays.items()}
        for k in ("qc", "qi", "qr", "qs", "qni", "ninact", "w"):
            fields[k] = jnp.zeros((1, 1))
        fields.update(p=jnp.full((1, 1), 40000.0), rho=jnp.full((1, 1), 0.56),
                      dz=jnp.full((1, 1), 100.0), qv=jnp.full((1, 1), 0.002))
        config = port.IconCloudice2momConfig()
        c = port.icon_cloudice2mom_coefficients(config)
        f = port.IconCloudice2momFields(**fields)
        widths = port.icon_cloudice2mom_widths(config)

        @jax.jit
        def run(temperature):
            return port.cloudice2mom_run(
                f._replace(t=temperature.reshape(1, 1)), c, zdt=30.0, qi0=0.0, qc0=0.0,
                iv_start=0, iv_end=1, k_start=0, l_cv=False, ldass_lhn=False,
                ldiag_ttend=False, ldiag_qtend=False, ithermo_water=0, widths=widths)

        def number(temperature):
            return run(temperature).ninact[0, 0]

        temperature = jnp.asarray(c["zthet"] - widths["temperature_width_K"] / 2.0)
        out = run(temperature)
        assert number(temperature) > 0.0 and jax.grad(number)(temperature) < 0.0
        check_grads(number, (temperature,), order=1, modes=("fwd", "rev"),
                    eps=1.0e-5, atol=1.0e-6, rtol=1.0e-6)
        latent_residual = c["cp_d"] * (out.t - temperature) + c["als"] * (out.qv - f.qv)
        np.testing.assert_allclose(latent_residual, 0, rtol=0, atol=1.0e-11)


def test_fp32_homogeneous_nucleation_gradient():
    _, arrays, _ = COMPARE["case_inputs"](FIXTURES, "base")
    ncol = 16
    fields = {k: jnp.asarray(v[:ncol, :1] if v.ndim == 2 else v[:ncol], dtype=jnp.float32)
              for k, v in arrays.items()}
    for k in ("qc", "qi", "qr", "qs", "qni", "ninact"):
        fields[k] = jnp.zeros((ncol, 1), dtype=jnp.float32)
    fields.update(w=jnp.ones((ncol, 1), dtype=jnp.float32),
                  p=jnp.full((ncol, 1), 40000.0, dtype=jnp.float32),
                  rho=jnp.full((ncol, 1), 0.56, dtype=jnp.float32),
                  dz=jnp.full((ncol, 1), 100.0, dtype=jnp.float32),
                  qv=jnp.full((ncol, 1), 0.002, dtype=jnp.float32))
    config = port.IconCloudice2momConfig()
    c = port.icon_cloudice2mom_coefficients(config)
    f = port.IconCloudice2momFields(**fields)

    def result(t, w):
        out = port.cloudice2mom_run(
            f._replace(t=t, w=w), c, zdt=30.0, qi0=0.0, qc0=0.0,
            iv_start=0, iv_end=ncol, k_start=0, l_cv=False, ldass_lhn=False,
            ldiag_ttend=False, ldiag_qtend=False, ithermo_water=0,
            widths=port.icon_cloudice2mom_widths(config))
        return jnp.sum(out.qi + 1.0e-9 * out.qni)

    t = jnp.linspace(205.0, 285.0, ncol, dtype=jnp.float32)[:, None]
    dt, dw = jax.jit(jax.grad(result, (0, 1)))(t, f.w)
    assert np.isfinite(dt).all() and np.isfinite(dw).all()
    assert np.any(dt != 0.0) and np.any(dw != 0.0)


def test_fp32_gradient_across_the_synthetic_bank():
    meta, arrays, _ = COMPARE["case_inputs"](FIXTURES, "base")
    f = port.IconCloudice2momFields(**{k: jnp.asarray(v, dtype=jnp.float32) for k, v in arrays.items()})
    config = port.IconCloudice2momConfig()
    c = port.icon_cloudice2mom_coefficients(config)
    widths = port.icon_cloudice2mom_widths(config)
    opts = meta["opts"]

    def loss(t, w, ninact):
        result = port.cloudice2mom_run(
            f._replace(t=t, w=w, ninact=ninact), c, zdt=opts["zdt"], qi0=0.0, qc0=0.0,
            iv_start=0, iv_end=f.t.shape[0], k_start=0, l_cv=True, ldass_lhn=False,
            ldiag_ttend=False, ldiag_qtend=False, ithermo_water=1, widths=widths)
        return jnp.mean(1000.0 * result.qi + 1.0e-6 * (result.qni + result.ninact))

    gradients = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(f.t, f.w, f.ninact)
    for field, grad in zip(("t", "w", "ninact"), gradients):
        assert np.isfinite(grad).all(), (field, np.argwhere(~np.isfinite(grad)))
        assert np.any(grad != 0.0), field
