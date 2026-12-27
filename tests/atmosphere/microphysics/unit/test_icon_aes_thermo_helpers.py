"""ICON AES thermodynamic helpers at the hard limit and differentiable default."""
import importlib.util
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm import constants
from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[4] / ".physics-validator" / "icon_oracle" / "aes_muphys"
BANK = PV / "banked" / "fixtures"
GAPS = Path(__file__).with_name("icon_aes_thermo_helpers_smooth_gaps.json")
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def _load_script(stem, relative_path):
    spec = importlib.util.spec_from_file_location(stem, PV / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gap_tool = _load_script("aes_thermo_gaps", "port/thermo_helper_gaps.py")


def _banked_fixture(case):
    path = BANK / f"thermo_helpers_{case}.npz"
    assert path.is_file(), f"Missing banked AES thermodynamic fixture: {path}"
    with np.load(path) as z:
        return dict(z)


def _assert_bitwise(z, helper, run, keys):
    args = [jnp.asarray(z[f"in_{key}"]) for key in keys]
    got = np.asarray(run(*args))
    expected = z[f"out_{helper}"]
    assert got.dtype == expected.dtype == np.float64
    np.testing.assert_array_equal(got.view(np.uint64), expected.view(np.uint64), err_msg=helper)


def _compare_hard(thermo_args):
    assert len(thermo_args) == 7
    for case in gap_tool.CASES:
        z = _banked_fixture(case)
        for mode in ("eager", "jit"):
            for helper, keys in thermo_args.items():
                run = getattr(ag, f"icon_aes_{helper}")
                if helper == "dewpoint_temperature":
                    run = partial(run, config=gap_tool.HARD)
                _assert_bitwise(z, helper, jax.jit(run) if mode == "jit" else run, keys)
            print(f"RESULT {case} {mode}: {len(thermo_args)} helpers bitwise (0 ULP)")


def _check_mutants(thermo_args):
    z = _banked_fixture("synthetic")

    def theta_power(tk, pres):
        return tk * ag._pow(constants.p0ref_icon / pres, ag._ICON_RD_O_CPD)

    with pytest.raises(AssertionError, match="potential_temperature"):
        _assert_bitwise(z, "potential_temperature", theta_power, thermo_args["potential_temperature"])
    print("RESULT potential_temperature power mutant: bitwise comparison failed")

    with pytest.MonkeyPatch.context() as patch:
        liquid = ag._C3LES
        patch.setattr(ag, "_C3LES", ag._C3IES)
        patch.setattr(ag, "_C3IES", liquid)
        dewpoint_swapped = partial(ag.icon_aes_dewpoint_temperature, config=gap_tool.HARD)
        with pytest.raises(AssertionError, match="dewpoint_temperature"):
            _assert_bitwise(z, "dewpoint_temperature", dewpoint_swapped, thermo_args["dewpoint_temperature"])
    print("RESULT dewpoint_temperature swapped c3 mutant: bitwise comparison failed")


@pytest.mark.parametrize("probe", ["hard", "mutants"])
def test_icon_aes_thermo_oracle(probe):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), probe],
                          env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    print(proc.stdout, end="")


@pytest.mark.parametrize("case", gap_tool.CASES)
def test_dewpoint_recorded_gaps(case):
    expected = json.loads(GAPS.read_text())[case]
    for switch, gap in gap_tool.gaps(_banked_fixture(case)).items():
        np.testing.assert_allclose(gap, expected[switch], rtol=1e-6, atol=1e-12,
                                   err_msg=f"{case} {switch}")


def test_dewpoint_phase_gradients():
    offsets = jnp.array([-0.05, 0.05, 0.15], dtype=jnp.float64)

    def run(dt):
        return ag.icon_aes_dewpoint_temperature(constants.T_freeze + dt, 0.002, 90000.0)

    check_grads(run, (offsets,), order=1, modes=("fwd", "rev"), eps=1e-5)
    grad = np.asarray(jax.grad(lambda dt: run(dt).sum())(offsets))
    assert np.isfinite(grad).all()
    assert grad[1] != 0.0
    np.testing.assert_array_equal(grad[[0, 2]], 0.0)


def test_dewpoint_min_gradients():
    humidity = jnp.array([0.009, 0.0134, 0.020], dtype=jnp.float64)

    def run(scale):
        return ag.icon_aes_dewpoint_temperature(290.0, humidity * scale, 90000.0)

    scales = jnp.ones_like(humidity)
    check_grads(run, (scales,), order=1, modes=("fwd", "rev"), eps=1e-5)
    grad = np.asarray(jax.grad(lambda scale: run(scale).sum())(scales))
    assert np.isfinite(grad).all()
    assert grad[0] > 0.0 and grad[1] > 0.0 and grad[2] == 0.0
    hard = ag.icon_aes_dewpoint_temperature(290.0, humidity, 90000.0, config=gap_tool.HARD)
    gap = np.asarray(hard - run(scales))
    assert gap[1] > 0.0
    np.testing.assert_allclose(gap[[0, 2]], 0.0, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("helper, inputs", [
    (ag.icon_aes_potential_temperature, (260.0, 80000.0)),
    (ag.icon_aes_specific_humidity, (610.0, 80000.0)),
    (ag.icon_aes_dqsatdT, (0.004, 280.0)),
    (ag.icon_aes_dqsatdT_ice, (0.002, 260.0)),
    (ag.icon_aes_vaporization_energy, (280.0,)),
    (ag.icon_aes_sublimation_energy, (260.0,)),
])
def test_switch_free_thermo_gradients(helper, inputs):
    args = tuple(jnp.asarray(value, dtype=jnp.float64) for value in inputs)
    check_grads(helper, args, order=1, modes=("fwd", "rev"), eps=1e-5)


if __name__ == "__main__":
    compare = _load_script("aes_thermo_compare", "port/compare_port.py")
    oracle = _load_script("aes_thermo_oracle", "run_oracle.py")
    ag._exp = compare.glibc_hook("exp", 1)
    ag._log = compare.glibc_hook("log", 1)
    ag._pow = compare.glibc_hook("pow", 2)
    {"hard": _compare_hard, "mutants": _check_mutants}[sys.argv[1]](oracle.THERMO_ARGS)
