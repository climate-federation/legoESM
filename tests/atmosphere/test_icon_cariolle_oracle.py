"""ICON 2026.10 Cariolle oracle and RULE 5 smoothing tests."""
import importlib.util
import json
import math
import os
import subprocess
import sys
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.radiation import ozone_cariolle as oc

from legoesm import constants

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "cariolle"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
GAPS = Path(__file__).with_name("icon_cariolle_smooth_gaps.json")
IFS_TO_ICON_MAX_ABS_BOUND = 4.0e-11  # kg/kg/s
OZONE_TO_AIR_MOLAR_MASS = constants.M_gas_ecrad["o3"] / constants.M_air_ecrad
COLUMN_SCALE = constants.N_A_icon * 1e-4 / (constants.M_gas_ecrad["o3"] * 1e-3)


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
    assert "RESULT hard port: 28/28 arrays bitwise" in result.stdout


@pytest.mark.parametrize("name, south_to_north", [("real", False), ("synthetic", True)])
def test_icon_cariolle_geometry_bitwise(name, south_to_north, bank):
    z = bank[name]
    geometry, delta_lat, l_lat_sn = oc.lcariolle_init_geometry(z["lat_deg"])
    assert l_lat_sn is south_to_north
    assert geometry.dtype == z["out_geometry"].dtype
    assert delta_lat.dtype == z["out_delta_lat"].dtype
    assert geometry.tobytes() == z["out_geometry"].tobytes()
    assert delta_lat.tobytes() == z["out_delta_lat"].tobytes()


@pytest.mark.parametrize("name", ["real", "synthetic"])
def test_icon_cariolle_conversion_order_mutant_fails(name, bank, monkeypatch):
    z = bank[name]

    def multiply_first(lat_deg):
        l_lat_sn = bool(lat_deg[0] < 0.0)
        first_pole = -90.0 if l_lat_sn else 90.0
        lat = np.concatenate(([first_pole], lat_deg, [-first_pole]))
        geometry = (math.pi * lat) / 180.0
        return geometry, np.abs(geometry[1] - geometry[2]), l_lat_sn

    monkeypatch.setattr(oc, "lcariolle_init_geometry", multiply_first)
    assert "geometry" in cp.mismatches(z, cp.outputs(z))


@pytest.mark.parametrize("name", ["real", "synthetic"])
def test_icon_cariolle_swapped_pole_pads_mutant_fails(name, bank, monkeypatch):
    z = bank[name]
    original = oc.lcariolle_init_geometry

    def swapped_poles(lat_deg):
        geometry, delta_lat, l_lat_sn = original(lat_deg)
        geometry[[0, -1]] = geometry[[-1, 0]]
        return geometry, delta_lat, l_lat_sn

    monkeypatch.setattr(oc, "lcariolle_init_geometry", swapped_poles)
    assert "geometry" in cp.mismatches(z, cp.outputs(z))


@pytest.mark.parametrize("name", ["real", "synthetic"])
def test_oracle_script_recreates_banked_inputs(name, bank):
    """Direct test of fixture generation, including conversion of the real table."""
    oracle = _load_script("run_oracle.py")
    live = oracle.fixture(name)
    saved = {k: v for k, v in bank[name].items() if not k.startswith("out_")}
    assert live.keys() == saved.keys()
    for k in live:
        if (name, k) == ("synthetic", "plev"):
            # np.geomspace: the last bit inside the grid depends on the processor.
            np.testing.assert_array_max_ulp(live[k], saved[k], maxulp=1)
            np.testing.assert_array_equal(live[k][[0, -1]], saved[k][[0, -1]], err_msg=k)
        else:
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
    expected = json.loads(GAPS.read_text())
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


@pytest.fixture(scope="module")
def real_ifs_coefficients(bank):
    z = bank["real"]
    return oc.load_cariolle_coefficients(z["plev"], np.rad2deg(z["lat"]))


@pytest.fixture(scope="module")
def daily_ifs_coefficients(real_ifs_coefficients):
    return oc.cariolle_daily_coefficients(real_ifs_coefficients, 1.0)


def _assert_explicit_terms_match(z, k, a):
    ozone, temperature, ph = (jnp.asarray(z[key]) for key in ("ozone", "T", "p_half"))
    vmr, factor = oc.icon_cariolle_aux(ozone, ph, z["g"])
    source = oc.lcariolle_do3dt(
        vmr, temperature, factor, jnp.asarray(a), jnp.ones(temperature.shape[0], dtype=bool))
    got = source * constants.M_gas_ecrad["o3"] / constants.M_air_ecrad

    k1, k2, k3, k4, k5, k6, k7 = np.moveaxis(k, -1, 0)
    layer_ozone = z["ozone"] * np.diff(z["p_half"], axis=1) / z["g"]
    mid_column = np.cumsum(layer_ozone, axis=1) - 0.5 * layer_ozone
    want = k2 + k3 * (z["ozone"] - k1) + k5 * (z["T"] - k4) + k7 * (mid_column - k6)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-24)


def test_ifs_to_icon_unit_conversion_preserves_explicit_terms(bank, daily_ifs_coefficients):
    k = daily_ifs_coefficients
    a = oc.icon_cariolle_coefficients(k)
    np.testing.assert_array_equal(a[..., 7], 0.0)
    _assert_explicit_terms_match(bank["real"], k, a)


@pytest.fixture(scope="module")
def wired_mapping(bank, real_ifs_coefficients):
    # Match the Jan 1, 600 s real-fixture comparison in port/compare_port.py.
    z = bank["real"]
    state = tuple(jnp.asarray(z[key]) for key in ("ozone", "T", "p_full", "p_half"))
    plev = jnp.asarray(z["plev"])
    day = jnp.asarray(z["mu0"] > oc.ICON_DAYLIGHT_COSINE)
    k_day = oc.cariolle_daily_coefficients(real_ifs_coefficients, 1.0)
    ifs = np.asarray(oc.cariolle_tendency(*state, jnp.asarray(k_day), 600.0))

    def column_gaps(icon_monthly):
        a_day = oc.cariolle_daily_coefficients(icon_monthly, 1.0)
        icon = np.asarray(oc.icon_cariolle_tendency(*state, jnp.asarray(a_day), plev, day))
        return np.max(np.abs(icon - ifs), axis=1)

    return oc.icon_cariolle_coefficients(real_ifs_coefficients), column_gaps


@pytest.fixture(scope="module")
def expected_mapping_gaps():
    return json.loads(GAPS.read_text())["ifs_to_icon_max_abs"]


def _assert_mapping_gap(gaps, expected):
    assert gaps.max() <= IFS_TO_ICON_MAX_ABS_BOUND
    np.testing.assert_allclose(gaps, expected, rtol=1e-6, atol=1e-12, equal_nan=False)


def test_wired_ifs_to_icon_mapping_gap_per_column(wired_mapping, expected_mapping_gaps):
    mapped, column_gaps = wired_mapping
    _assert_mapping_gap(column_gaps(mapped), expected_mapping_gaps)


@pytest.mark.parametrize(
    ("first", "second"),
    [pytest.param(i, j, id=f"a{i + 1}-a{j + 1}") for i, j in combinations(range(7), 2)],
)
def test_wired_coefficient_swaps_fail_mapping_gate(
    first, second, wired_mapping, expected_mapping_gaps,
):
    mapped, column_gaps = wired_mapping
    mutant = mapped.copy()
    mutant[..., [first, second]] = mapped[..., [second, first]]
    gaps = column_gaps(mutant)
    with pytest.raises(AssertionError):
        _assert_mapping_gap(gaps, expected_mapping_gaps)


@pytest.mark.parametrize(
    ("first", "second"),
    [pytest.param(i, j, id=f"a{i + 1}-a{j + 1}") for i, j in combinations(range(7), 2)],
)
def test_coefficient_swaps_fail_explicit_terms_identity(first, second, bank, daily_ifs_coefficients):
    k = daily_ifs_coefficients
    mutant = oc.icon_cariolle_coefficients(k)
    mutant[..., [first, second]] = mutant[..., [second, first]]
    with pytest.raises(AssertionError):
        _assert_explicit_terms_match(bank["real"], k, mutant)


@pytest.mark.parametrize(
    ("coefficient", "undo_factor"),
    [
        pytest.param(i, OZONE_TO_AIR_MOLAR_MASS, id=f"a{i}-amd-over-amo3")
        for i in (1, 3, 4, 6)
    ] + [
        pytest.param(6, COLUMN_SCALE, id="a6-S"),
        pytest.param(7, 1 / COLUMN_SCALE, id="a7-S"),
    ],
)
def test_dropped_unit_conversions_fail_explicit_terms_identity(
    coefficient, undo_factor, bank, daily_ifs_coefficients,
):
    k = daily_ifs_coefficients
    mutant = oc.icon_cariolle_coefficients(k)
    mutant[..., coefficient - 1] *= undo_factor
    with pytest.raises(AssertionError):
        _assert_explicit_terms_match(bank["real"], k, mutant)


@pytest.mark.parametrize(
    ("coefficient", "undo_factor"),
    [
        pytest.param(i, OZONE_TO_AIR_MOLAR_MASS, id=f"a{i}-amd-over-amo3")
        for i in (1, 3, 4, 6)
    ] + [
        pytest.param(6, COLUMN_SCALE, id="a6-S"),
        pytest.param(7, 1 / COLUMN_SCALE, id="a7-S"),
    ],
)
def test_wired_dropped_unit_conversions_fail_mapping_gate(
    coefficient, undo_factor, wired_mapping, expected_mapping_gaps,
):
    mapped, column_gaps = wired_mapping
    mutant = mapped.copy()
    mutant[..., coefficient - 1] *= undo_factor
    gaps = column_gaps(mutant)
    with pytest.raises(AssertionError):
        _assert_mapping_gap(gaps, expected_mapping_gaps)
