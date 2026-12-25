"""ICON's upper-atmosphere heating (radiation/icon_upatmo_heating.py) against the compiled ICON routines, hard form.

Every call banked in .physics-validator/icon_oracle/upatmo_rad_srbc_euv_no/banked must be reproduced byte for byte.  The
comparison needs glibc's exp / log10 / sin and fixed XLA flags, so it runs in a subprocess (port/compare_port.py): once
jitted, where XLA sets 20 extreme-UV values below 1e-295 K/s to 0, and once with numpy in place of XLA, without exception.
"""
import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics.radiation import icon_upatmo_heating as iu

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "upatmo_rad_srbc_euv_no"
BANK = PV / "banked" / "fixtures"
# arrays compared; calls refused (invalid solar option); calls accepted, with nothing banked but ICON's error code;
# cells whose band sum is subnormal in ICON and 0 in XLA
CASES = dict(tables=(6, 0, 0, 0), srbc_layer_column=(5, 0, 0, 0), srbc_column_above=(5, 0, 0, 0), srbc_edges=(6, 0, 0, 0),
             srbc_options=(23, 4, 0, 0), srbc_zero_column=(5, 0, 0, 0), euv_columns=(9, 0, 0, 18), euv_single_gas=(1, 0, 0, 0),
             euv_edges=(2, 0, 0, 2), euv_options=(24, 0, 0, 0), euv_errors=(0, 3, 3, 0), euv_flux=(39, 0, 0, 0),
             euv_flux_sq=(3, 0, 0, 0), euv_flux_sq_error=(0, 2, 0, 0), no_columns=(1, 0, 0, 0), no_edges=(1, 0, 0, 0),
             no_options=(10, 0, 0, 0))
HOW = ("jitted", "without XLA")


def _verdict(how, counts):
    n, refused, accepted, flushed = counts
    return (f"{n} arrays compared, {refused} calls refused as in ICON, {accepted} accepted without a banked result, "
            f"{flushed if how == 'jitted' else 0} subnormal cells set to 0")


@pytest.fixture(scope="module")
def lines():
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(BANK), "--mutants"],
                       env=env, capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    return [x for x in r.stdout.splitlines() if x.startswith("RESULT")]


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("case", CASES)
def test_hard_form_is_bitwise(lines, case, how):
    assert f"RESULT {how} {case}: {_verdict(how, CASES[case])} -> BITWISE" in lines


@pytest.mark.parametrize("how", HOW)
def test_every_case_of_the_bank_is_compared(lines, how):
    assert {f.stem for f in BANK.glob("*.npz")} == {*CASES, "sun"}               # sun: inputs of the port
    total = [sum(x) for x in zip(*CASES.values(), strict=True)]
    assert f"RESULT {how} port-vs-oracle: {_verdict(how, total)}, 0 differences -> ALL BITWISE" in lines


def test_every_planted_change_is_seen(lines):
    assert lines[-1] == "RESULT mutants: 31 of 31 planted changes are seen -> ALL SEEN"


def test_the_bank_is_the_one_of_the_manifest():
    want = dict(reversed(x.split()) for x in (PV / "banked" / "manifest.txt").read_text().splitlines() if "  fixtures/" in x)
    assert want == {f"fixtures/{f.name}": hashlib.sha256(f.read_bytes()).hexdigest() for f in BANK.iterdir()}


def test_the_shipped_module_uses_jax_functions():
    """the comparison replaces these three, so it cannot see a wrong one"""
    assert (iu._exp, iu._log10, iu._sin) == (jnp.exp, jnp.log10, jnp.sin)


@pytest.fixture(scope="module")
def cp():
    spec = importlib.util.spec_from_file_location("upatmo_rad_compare_port", PV / "port" / "compare_port.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_comparison_sees_single_bits(cp):
    x = np.array([[1.0, 0.0, np.nan, 2.0]])
    assert cp.difference(x.copy(), x) is None
    assert cp.difference(np.where(np.isnan(x), -np.nan, x), x) is None           # the payload of a NaN is not compared
    for other in ([[1.0, -0.0, np.nan, 2.0]], [[1.0, 5e-324, np.nan, 2.0]], [[1.0, 0.0, np.nan, np.nextafter(2.0, 3.0)]],
                  [[1.0, 0.0, 0.0, 2.0]], [[np.nan, 0.0, np.nan, 2.0]]):
        assert cp.difference(np.array(other), x)
    assert cp.difference(x[:, :3], x) and cp.difference(x.astype(np.float32), x)


def test_the_exemption_takes_only_a_positive_zero_for_a_subnormal_band_sum(cp):
    """for this call ICON's heating is 1.1e15 times the band sum, which is subnormal below 2.2e-308"""
    kw, sun = dict(solvar_type=1, amu=np.full(6, 28.0), cp=np.full(6, 1000.0)), dict(dist_sun=[1.0])
    icon = np.array([2.0e-293, 2.0e-293, 3.0e-293, 2.0e-293, 0.0, -2.0e-293])
    got = np.array([0.0, -0.0, 0.0, 2.0e-293, 0.0, 0.0])
    assert cp.set_to_zero(kw, sun, got, icon).tolist() == [True, False, False, False, False, True]


def test_an_unrelated_error_is_not_a_refused_option(cp):
    def other():
        raise ValueError("Incompatible shapes")
    with pytest.raises(ValueError, match="Incompatible"):
        cp.refused(other)


def test_unknown_options_raise():
    a = jnp.ones((2, 3))
    euv = (a[:, 0], a, a, a, a, a, a, a, a)
    for cfg in (dict(solar_activity="transient"), dict(solar_data="Lean"), dict(solar_cycle="27day")):
        cfg = iu.IconUpatmoHeatingConfig(**cfg)
        for call in (lambda: iu.icon_srbc_heating(a, a[:, 0], a, a, a, a, config=cfg),
                     lambda: iu.icon_euv_heating(*euv, dist_sun=1.0, seconds=0.0, config=cfg),
                     lambda: iu.icon_euv_flux(0.0, cfg), lambda: iu.icon_euv_flux_sq(cfg)):
            with pytest.raises(ValueError, match="IconUpatmoHeatingConfig"):
                call()
    for sun in (dict(dist_sun=jnp.ones(3), seconds=0.0), dict(dist_sun=1.0, seconds=jnp.zeros(3))):
        with pytest.raises(ValueError, match="must be one number"):                  # it would broadcast over the levels
            iu.icon_euv_heating(*euv, **sun)


def test_leading_dimensions_and_dtype():
    """Any number of leading dimensions; float32 inputs give a float32 tendency, also with x64 on."""
    rng = np.random.default_rng(0)
    shape = (2, 3, 4)
    p, t = 10.0 ** rng.uniform(-5.0, 1.0, shape), rng.uniform(180.0, 900.0, shape)
    v, col = rng.uniform(0.1, 0.4, shape), 10.0 ** rng.uniform(15.0, 19.0, shape)
    mu0, one = rng.uniform(-0.5, 1.0, shape[:2]), np.ones(shape)

    def run(cut, dtype=np.float64):
        x = {k: jnp.asarray(cut(np.asarray(a)), dtype) for k, a in dict(p=p, t=t, v=v, c=col, mu=mu0, am=28.0 * one, cp=1000.0 * one).items()}
        return (iu.icon_srbc_heating(x["p"], x["mu"], x["am"], x["cp"], x["v"], x["c"]),
                iu.icon_euv_heating(x["mu"], x["v"], x["v"], x["v"], x["c"], x["c"], x["c"], x["am"], x["cp"], dist_sun=1.0, seconds=1.0e9),
                iu.icon_no_heating(x["v"], 1.0e-4 * x["v"], x["cp"], x["t"], x["p"], x["am"]))
    whole = run(lambda a: a)
    for w, flat in zip(whole, run(lambda a: a.reshape(6, *a.shape[2:])), strict=True):
        assert w.shape == shape and w.dtype == np.float64
        np.testing.assert_allclose(w.reshape(6, 4), flat, rtol=1e-12)            # not exact: XLA may split its loops differently
    assert all(h.dtype == np.float32 for h in run(lambda a: a, np.float32))
