"""ICON 2026.10 Cariolle oracle and RULE 5 smoothing tests."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.radiation import ozone_cariolle as oc

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "cariolle"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def _load_script(relpath):
    spec = importlib.util.spec_from_file_location(f"cariolle_{Path(relpath).stem}", PV / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _load_script("port/compare_port.py")


@pytest.fixture(scope="module")
def bank():
    return dict(cp.cases(PV / "banked"))


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"),
                           str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


@pytest.fixture(scope="module")
def comparison(tmp_path_factory):
    path = tmp_path_factory.mktemp("cariolle") / "gaps.json"
    return _compare("--gaps", str(path)), path


def test_icon_cariolle_hard_limit_bitwise(comparison):
    result, _ = comparison
    assert result.returncode == 0, result.stdout + result.stderr
    assert "RESULT hard port: 24/24 arrays bitwise" in result.stdout


@pytest.mark.parametrize("name", ["real", "synthetic"])
def test_oracle_script_recreates_banked_inputs(name, bank):
    """Direct test of fixture generation, including conversion of the real table."""
    oracle = _load_script("run_oracle.py")
    live = oracle.fixture(name)
    saved = {k: v for k, v in bank[name].items() if not k.startswith("out_")}
    assert live.keys() == saved.keys()
    for k in live:
        np.testing.assert_array_equal(live[k], saved[k], err_msg=k)


def test_a8_mutant_is_rejected_by_cold_daylight_columns(bank):
    result = _compare("--mutant")
    assert result.returncode == 4, result.stdout + result.stderr
    assert "mismatches: source, tendency" in result.stdout

    z = bank["synthetic"]
    hard = cp.outputs(z)
    mutant = cp.outputs(z, mutant=True)
    active = (z["mu0"][:, None] > oc.ICON_DAYLIGHT_COSINE) & (
        z["T"] <= oc.ICON_PSC_TEMPERATURE_K)
    assert active.any() and (~active).any()
    np.testing.assert_array_equal(np.asarray(mutant["source"] != hard["source"]), active)


@pytest.mark.parametrize("name", ["real", "synthetic"])
def test_default_temperature_smoothing_gap_per_column(name, comparison):
    assert oc.OzoneCariolleConfig().temperature_width_K == 0.1
    expected = json.loads(Path(__file__).with_name("icon_cariolle_smooth_gaps.json").read_text())
    result, path = comparison
    assert result.returncode == 0, result.stdout + result.stderr
    gap = np.asarray(json.loads(path.read_text())[name])
    np.testing.assert_allclose(gap, expected[name], rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(gap > 0, np.asarray(expected[name]) > 0)
    assert bool(np.any(gap > 0)) == (name == "synthetic")


def test_default_temperature_switch_gradients(bank):
    z = bank["synthetic"]
    temperature = jnp.asarray(z["T"])
    cold = oc.ICON_PSC_TEMPERATURE_K
    width = oc.OzoneCariolleConfig().temperature_width_K
    # Test inside the C1 band, with its maximum change in the fixture.
    active_band = (z["mu0"][:, None] > oc.ICON_DAYLIGHT_COSINE) & (
        (z["T"] > cold) & (z["T"] < cold + width))
    assert active_band.any()
    col, lev = np.argwhere(active_band)[0]
    coefficients = jnp.asarray(z["coeff"])
    lat = oc.lcariolle_lat_intp_li(z["lat"], z["out_geometry"], z["out_delta_lat"], True)
    a = oc.lcariolle_interpolate(
        oc.read_fill_array(coefficients), jnp.asarray(z["p_full"]), jnp.asarray(z["plev"]),
        lat, z["month1"], z["month2"], z["w1"], z["w2"])
    vmr, factor, day = map(jnp.asarray, (
        z["out_vmr"], z["out_vmr2molm2"], z["mu0"] > oc.ICON_DAYLIGHT_COSINE))
    scale = abs(float(z["out_source"][col, lev]))
    assert scale > 0

    target = ((jnp.arange(temperature.shape[0])[:, None] == col)
              & (jnp.arange(temperature.shape[1]) == lev))

    def source(t, width=width):
        temp = jnp.where(target, t, temperature)
        result = oc.lcariolle_do3dt(vmr, temp, factor, a, day, temperature_width_K=width)
        return result[col, lev] / scale

    t = temperature[col, lev]
    smooth = jax.jit(source)
    check_grads(smooth, (t,), order=1, modes=("fwd", "rev"),
                eps=1e-5, rtol=1e-6, atol=1e-6)
    assert jax.grad(smooth)(t) != jax.grad(lambda x: source(x, 0.0))(t)

    # At the C1 join, central differences have first-order convergence.
    edge = jnp.asarray(cold)
    derivative = float(jax.grad(smooth)(edge))
    errors = [abs(float((smooth(edge + e) - smooth(edge - e)) / (2 * e)) - derivative)
              for e in (1e-4, 1e-5, 1e-6, 1e-7)]
    assert np.isfinite(derivative) and all(np.isfinite(errors))
    assert all(big >= 5 * small for big, small in zip(errors, errors[1:])), errors


def test_pressure_gradient_between_knots(bank):
    plev = jnp.asarray(bank["real"]["plev"])
    p = ((plev[10:11] + plev[11:12]) / 2)[None, :]

    def weight(p):
        return oc.lcariolle_pres_intp_li(p, plev)[0]

    check_grads(weight, (p,), order=1, modes=("fwd", "rev"))
    np.testing.assert_allclose(jax.grad(lambda x: weight(x).sum())(p),
                               -1 / (plev[11] - plev[10]))


def test_ifs_to_icon_unit_conversion_preserves_explicit_terms(bank):
    from legoesm import constants

    z = bank["real"]
    ozone, temperature, ph = (jnp.asarray(z[key]) for key in ("ozone", "T", "p_half"))
    monthly = oc.load_cariolle_coefficients(z["plev"], np.rad2deg(z["lat"]))
    k = oc.cariolle_daily_coefficients(monthly, 1.0)
    a = jnp.asarray(oc.icon_cariolle_coefficients(k))
    np.testing.assert_array_equal(a[..., 7], 0.0)
    vmr, factor = oc.icon_cariolle_aux(ozone, ph, z["g"])
    source = oc.lcariolle_do3dt(
        vmr, temperature, factor, a, jnp.ones(temperature.shape[0], dtype=bool))
    got = source * constants.M_gas_ecrad["o3"] / constants.M_air_ecrad

    k1, k2, k3, k4, k5, k6, k7 = np.moveaxis(k, -1, 0)
    layer_ozone = z["ozone"] * np.diff(z["p_half"], axis=1) / z["g"]
    mid_column = np.cumsum(layer_ozone, axis=1) - 0.5 * layer_ozone
    want = k2 + k3 * (z["ozone"] - k1) + k5 * (z["T"] - k4) + k7 * (mid_column - k6)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-24)
