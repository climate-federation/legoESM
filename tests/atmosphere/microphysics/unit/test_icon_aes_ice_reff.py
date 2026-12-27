"""ICON AES ice effective radius port (mo_snow_ice_reff) vs the compiled oracle, at the hard
limit (all RULE 5 widths 0; the differentiable default: test_icon_aes_ice_reff_smooth.py).

Fixtures: ``.physics-validator/icon_oracle/aes_snow_ice_reff/banked/fixtures`` (inputs
before / outputs after the call of the compiled ICON routines; gcov coverage and the
UNCOVERED list in RULES.md).  The bitwise run is a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and glibc pow /
exp hooks (``port/compare_port.py``).  XLA's CPU backend treats subnormal numbers as zero,
so the cells of the case ``subnormal`` whose own chain holds a subnormal are left out of
the verdict (vote B8); their number is pinned here, so the exemption cannot grow unseen.
"""
import json
import os
import subprocess
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aes_ice_reff as air  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "aes_snow_ice_reff"
FIX = PV / "banked" / "fixtures"
META = json.loads((FIX / "meta.json").read_text())
ENV = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
           JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
HARD = air.IconAesSnowIceReffConfig(**air.ICON_AES_SNOW_ICE_REFF_HARD_LIMIT)
EPS32 = float(np.float32(1.0e-8))   # ICON's unsuffixed literal 1.0e-8 (rule S1)
# 3 arrays x 7426 points = 22278 values: 22136 compared, 142 exempt (Moss 64, ice_x 78; job 11922794)
VERDICT = ("RESULT port-vs-oracle (hard, libm=True, mutant=''): 5 cases, 15 arrays of ported routines, "
           "22136 values compared, 142 exempt (subnormal chain): ALL BITWISE")


def _compare(*extra):
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm", *extra],
                          capture_output=True, text=True, env=ENV, timeout=1800)


def test_icon_aes_ice_reff_oracle_bitwise():
    """ice_reff_moss, ice_x and the reused ice_number on every banked temp / rho / q case."""
    r = _compare()
    assert r.returncode == 0 and VERDICT in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    for case in ("grid", "random", "thresholds", "eps_observable", "subnormal"):
        n = META["cases"][case]["n"]
        assert f"RESULT {case}: BITWISE 3/3 arrays, {n} points" in r.stdout, r.stdout[-4000:]
    # what the port returns in the exempt cells that differ: the no-ice radius and a zero mass
    for line in (f"port == oracle in 4; in the other 60 the port returns [{EPS32!r}]",
                 "port == oracle in 41; in the other 37 the port returns [0.0]"):
        assert line in r.stdout, r.stdout[-4000:]


@pytest.mark.parametrize("case", ["grid", "random", "thresholds", "eps_observable"])
def test_production_hooks_match_the_oracle(case):
    """The bitwise run swaps in glibc's pow / exp; here the port runs with its own jnp.power
    and jnp.exp and this process's XLA flags, at rtol 1e-12 (vote C5; at most 4.4e-16 was
    measured under the fixed flags).  The case ``subnormal`` is left to the bitwise run."""
    z = np.load(FIX / f"{case}.npz")
    c, temp, rho, q = air.icon_aes_ice_reff_constants(), *(jnp.asarray(z[f"in_{k}"]) for k in ("temp", "rho", "q"))
    got = dict(ice_reff_moss=jax.jit(partial(air.icon_aes_ice_reff_moss, config=HARD))(c, rho, q),
               ice_x=jax.jit(partial(air.icon_aes_ice_x, config=HARD))(c, temp, rho, q))
    for k, v in got.items():
        np.testing.assert_allclose(np.asarray(v), z[f"out_{k}"], rtol=1e-12, atol=0.0, err_msg=k)


@pytest.mark.parametrize("mutant", ["eps64", "premul", "powexp"])
def test_one_site_mutant_is_caught(mutant):
    """Controls: the literal 1.0e-8 as a double, 83.8e-6 pre-multiplied, pow as exp(b log x)."""
    r = _compare("--mutant", mutant)
    assert r.returncode == 4 and "NOT ALL BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


def test_fixtures_take_both_arms_of_both_branches():
    for case in ("grid", "random"):
        z = np.load(FIX / f"{case}.npz")
        n = z["in_q"].size
        assert 0 < (z["out_ice_reff_moss"] == EPS32).sum() < n, case
        assert 0 < (z["in_temp"] < META["tmelt"]).sum() < n, case
    z = np.load(FIX / "grid.npz")
    assert (z["in_temp"] == META["tmelt"]).any() and (z["in_q"] < 0.0).any()
    assert np.signbit(z["in_q"][z["in_q"] == 0.0]).any()   # -0.0 is banked


@pytest.mark.parametrize("config", [HARD, air.IconAesSnowIceReffConfig()], ids=["hard", "default"])
@pytest.mark.parametrize("jit", [False, True])
def test_no_ice_gives_icons_floor_and_warm_cells_zero_mass(jit, config):
    """The else branches return ICON's constants exactly, in both forms: 1.0e-8 (single
    precision) where iwc <= 0, and +0.0 at and above tmelt whatever the sign of qi."""
    c = air.icon_aes_ice_reff_constants()
    moss, ice_x = (partial(f, config=config) for f in (air.icon_aes_ice_reff_moss, air.icon_aes_ice_x))
    if jit:
        moss, ice_x = jax.jit(moss), jax.jit(ice_x)
    rho = jnp.array([1.0, 0.5, 1.2])
    r = np.asarray(moss(c, rho, jnp.array([0.0, -1.0e-6, -0.0])))
    assert r.dtype == np.float64 and np.all(r == EPS32) and EPS32 != 1.0e-8
    x = np.asarray(ice_x(c, jnp.array([c["tmelt"], 280.0, 300.0]), rho, jnp.array([1.0e-5, -1.0e-5, 1.0e-4])))
    assert np.all(x == 0.0) and not np.signbit(x).any()
    assert np.asarray(moss(c, rho, jnp.full(3, 1.0e-5))).min() > EPS32
    assert np.asarray(ice_x(c, jnp.full(3, 250.0), rho, jnp.full(3, 1.0e-5))).min() > 0.0
