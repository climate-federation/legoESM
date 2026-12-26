"""ICON 2026.10 SPPT core (physics/icon_sppt.py), hard form.

Oracle: ICON's own mo_sppt_core.f90 and mo_sppt_config.f90, compiled whole; bank and rules in
.physics-validator/icon_oracle/nwp_sppt_core.  All comparisons are exact (identical bytes); the acceptance and the list of
tests are votes A9 and C9 of its RULES.md."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics import icon_sppt as sp

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_sppt_core"
FIX = PV / "banked" / "fixtures"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"

_spec = importlib.util.spec_from_file_location("nwp_sppt_core_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

HARD_RESULT = "RESULT port-vs-oracle (hard, mutant=None): 21 cases, 204 arrays, 109116 values, 204 arrays BITWISE, 0 differ"
# one changed operation of the port -> number of arrays that stop being bitwise
MUTANT_ARRAYS = {
    "taper_mean": 4, "taper_last_zero": 32, "pattern_ramp": 26, "fast_reciprocal": 45, "slow_factored": 27, "conv_no_density": 57,
    "detrain_ignored": 14, "perturb_active_ignored": 27, "clip_maximum": 23, "start_level": 72, "apply_active_ignored": 34, "added_sign": 41}


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *args], env=env, capture_output=True, text=True)


def test_icon_sppt_hard_form_bitwise():
    result = _compare()
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert HARD_RESULT in result.stdout, result.stdout[-2000:]


def test_icon_sppt_every_mutant_has_its_count():
    assert set(MUTANT_ARRAYS) == set(cp.MUTANTS)


@pytest.mark.parametrize("mutant", sorted(MUTANT_ARRAYS))
def test_icon_sppt_one_site_mutant_fails(mutant):
    result = _compare("--mutant", mutant)
    assert result.returncode == cp.MISMATCH_EXIT, result.stdout[-4000:] + result.stderr[-4000:]
    assert f" {MUTANT_ARRAYS[mutant]} differ" in result.stdout, result.stdout[-2000:]


def _stretched(nlev, top, lowest):
    """The height tables of ``uninit`` in run_oracle.py."""
    x = np.arange(nlev, -1, -1) / nlev
    return lowest * nlev * x + (top - lowest * nlev) * x**3


@pytest.mark.parametrize("height, message", [
    (_stretched(60, 20000.0, 20.0), "no level contains 50 hPa"),
    (_stretched(30, 14000.0, 60.0), "no level contains 50 hPa"),
    (_stretched(30, 20000.0, 60.0) + 2000.0, "no level contains 870 hPa"),
    (_stretched(30, 22000.0, 60.0)[::-1], "decrease from the model top downward"),
    (np.zeros((2, 31)), "one column"),
])
def test_icon_sppt_taper_refuses_tables_icon_leaves_undefined(height, message):
    with pytest.raises(ValueError, match=message):
        sp.icon_sppt_taper(height)


def test_icon_sppt_taper_refuses_traced_heights():
    with pytest.raises(jax.errors.TracerArrayConversionError):
        jax.jit(sp.icon_sppt_taper)(jnp.asarray(_stretched(30, 22000.0, 60.0)))


def test_icon_sppt_apply_refuses_wrong_arguments():
    q = {"qv": jnp.ones((2, 5))}
    for level in (0, 6):                        # also when nothing is perturbed
        with pytest.raises(ValueError, match="start_level must be from 1 to 5"):
            sp.icon_sppt_apply(q, {}, 1.0, start_level=level)
    with pytest.raises(TypeError):
        sp.icon_sppt_apply(q, {}, 1.0, start_level=1.5)

    class Two:                                  # an integer by __index__ only
        def __index__(self):
            return 2
    np.testing.assert_array_equal(sp.icon_sppt_apply(q, {"qv": q["qv"]}, 1.0, start_level=Two())[0]["qv"], [[1.0, 2.0, 2.0, 2.0, 2.0]] * 2)
    for name, tracers in (("qc", q), ("dust", {**q, "dust": q["qv"]})):         # no such tracer; a tracer that is not water
        with pytest.raises(ValueError, match=rf"perturbations of \['{name}'\], which are not water species among the tracers"):
            sp.icon_sppt_apply(tracers, {name: q["qv"]}, 1.0)


def test_icon_sppt_boundary_columns_are_not_perturbed():
    """Outside ICON's index range the slow tendencies are not touched (-0 stays -0) and water gets no perturbation."""
    zero, one = jnp.full((2, 3), -0.0), jnp.ones((2, 3))
    fast = dict.fromkeys(("t", "u", "v", "qv", "qc", "qi", "qr", "qs"), one)
    slow, water = sp.icon_sppt_perturb(0.5 * one, one, dict.fromkeys(("t", "u", "v"), zero), fast,
                                       dict.fromkeys(("qv", "qc", "qi"), one), active=jnp.array([True, False]))
    for x in slow.values():
        assert np.signbit(np.asarray(x)).tolist() == [[False] * 3, [True] * 3]
    assert set(water) == {"qv", "qc", "qi", "qr", "qs"}
    for name, x in water.items():
        assert np.asarray(x).tolist() == [[0.5 if name in ("qr", "qs") else 1.0] * 3, [0.0] * 3]
