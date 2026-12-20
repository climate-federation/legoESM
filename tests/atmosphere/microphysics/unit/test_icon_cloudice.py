"""Compiled ICON cloudice oracle, coefficient getters, and column water budget."""
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import icon_cloudice as cloudice
from legoesm.atmosphere.physics.microphysics.icon_graupel import IconGraupelConfig, icon_1mom_coefficients

ROOT = Path(__file__).resolve().parents[4]
ORACLE = ROOT / ".physics-validator" / "icon_oracle" / "cloudice_1mom"
FIXTURES = ORACLE / "banked" / "fixtures"
META = json.loads((FIXTURES / "meta.json").read_text())
REAL_CASE = "icon_input_cloudice_2"
COMPARE = runpy.run_path(str(ORACLE / "port" / "compare_port.py"))
WATER = ("qv", "qc", "qi", "qr", "qs")
PRECIP = ("prr_gsp", "prs_gsp", "pri_gsp")


def test_compiled_hard_limit(tmp_path):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    report_path = tmp_path / "hard.json"
    cmd = [sys.executable, str(ORACLE / "port" / "compare_port.py"), str(FIXTURES),
           "--libm-exp", "--gap-json", str(report_path)]
    result = subprocess.run(cmd, env=env, text=True, capture_output=True, check=False)
    report = json.loads(report_path.read_text())["fixtures"]
    assert report.keys() == META.keys(), result.stdout + result.stderr
    for case, outputs in report.items():
        assert not outputs["coef_mismatch"], case
        if case != REAL_CASE:
            assert all(outputs[key]["n_not_bitwise"] == 0 for key in COMPARE["OUT_KEYS"]), case
            continue
        # R16 keeps the original real input and reports the strict verdict.
        assert all(outputs[key]["n_not_bitwise_normal"] == 0 for key in COMPARE["OUT_KEYS"]), case
        assert all(outputs[key]["nan_mismatch"] == 0 for key in COMPARE["OUT_KEYS"]), case
    has_bit_difference = any(
        outputs[key]["n_not_bitwise"] for outputs in report.values() for key in COMPARE["OUT_KEYS"]
    )
    assert result.returncode == int(has_bit_difference), result.stdout + result.stderr

    mutant = subprocess.run(cmd + ["--case", "base", "--mutant"], env=env, text=True,
                            capture_output=True, check=False)
    report = json.loads(report_path.read_text())["fixtures"]["base"]
    assert mutant.returncode == 1 and "NOT ALL BITWISE" in mutant.stdout, mutant.stdout + mutant.stderr
    assert report["qr"]["n_not_bitwise_normal"] > 0


def test_getters_bitwise():
    oracle = COMPARE["ORACLE"]
    with np.load(ORACLE / "banked" / "getters.npz") as expected:
        for igscp in (1, 2):
            config = COMPARE["config_of"](oracle["DRIVER_INIT"])
            if igscp == 1:
                coefs = cloudice.icon_cloudice_coefficients(config)
            else:
                config = IconGraupelConfig(**{
                    key: value for key, value in config._asdict().items()
                    if key in IconGraupelConfig._fields
                })
                coefs = icon_1mom_coefficients(config, igscp=2)
            for getter, keys in oracle["GETTERS"].items():
                ref = expected[f"{igscp}_{getter}"]
                if getter == "set_terminal_fall_velocity_ice":
                    configured = config._replace(tune_zvz0i=oracle["SETTER_VELOCITY"])
                    got = np.array([icon_1mom_coefficients(configured, igscp=igscp)["zvz0i"]])
                else:
                    got = np.array([
                        coefs[element] for key in keys
                        for element in ([f"{key}{i}" for i in range(1, 11)] if key in ("mma", "mmb") else [key])
                    ])
                np.testing.assert_array_equal(got.astype(ref.dtype).view(np.uint8),
                                              ref.view(np.uint8), err_msg=f"{igscp=} {getter}")


def _column_budget(arrays, output, opts):
    cols = slice(opts["ivstart"] - 1, opts["ivend"])
    layers = slice(opts["kstart"] - 1, None)
    mass = (arrays["rho"] * arrays["dz"])[cols, layers]
    storage = sum(output[q][cols, layers] - arrays[q][cols, layers] for q in WATER)
    discharge = opts["zdt"] * sum(output[q][cols] for q in PRECIP)
    initial = (mass * sum(arrays[q][cols, layers] for q in WATER)).sum(axis=1)
    return (mass * storage).sum(axis=1) + discharge, initial, discharge


@pytest.mark.parametrize("case", META)
def test_column_water_budget_matches_oracle(case):
    """The real case closes. Synthetic columns reproduce ICON's clipped residual."""
    with np.load(FIXTURES / f"{case}.npz") as fixture:
        arrays = {k[3:]: fixture[k] for k in fixture.files if k.startswith("in_")}
        oracle = {k: fixture[f"out_{k}"] for k in WATER + PRECIP}
    init, opts = META[case]["init"], META[case]["opts"]
    with jax.enable_x64():
        _, port = COMPARE["run_port"](arrays, init, opts)
    residual, initial, discharge = _column_budget(arrays, port, opts)
    expected, _, _ = _column_budget(arrays, oracle, opts)
    # Omitting surface precipitation must change this budget.
    assert np.max(discharge / initial) > 1e-12
    np.testing.assert_allclose(residual / initial, expected / initial, rtol=0, atol=1e-12)
    if case == REAL_CASE:
        np.testing.assert_allclose(residual / initial, 0, rtol=0, atol=1e-12)
    elif case == "base":
        assert np.max(np.abs(expected / initial)) > 1e-6


def test_temperature_band_shares_cloud_ice_budget():
    # This base column crosses the surface freeze/melt band. With independent
    # ice sink limits it gained 0.508 kg/m² in one step.
    case = "ldass_lhn"
    with np.load(FIXTURES / f"{case}.npz") as fixture:
        arrays = {k[3:]: fixture[k][122:123] for k in fixture.files if k.startswith("in_")}
    opts = dict(META[case]["opts"], ivstart=1, ivend=1)
    sg = runpy.run_path(str(ORACLE / "port" / "smooth_gaps.py"))
    with jax.enable_x64():
        result = sg["run"](arrays, META[case]["init"], opts, sg["one_field"]("temperature_width_K"))
    residual, initial, discharge = _column_budget(arrays, result, opts)
    assert (discharge > 0).all()
    np.testing.assert_allclose(residual / initial, 0, rtol=0, atol=1e-12)
