"""Oracle, default-gap and gradient tests for ICON TB lightning, FOE and setup."""
from __future__ import annotations

import functools
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.physics import _ifs_thermo as thermo
from legoesm.atmosphere.physics._ifs_smooth import IfsSmooth
from legoesm.atmosphere.physics.convection import _icon_cucalclfd as lfd
from legoesm.atmosphere.physics.convection import _icon_cucalclpi as lpi
from legoesm.atmosphere.physics.convection import _icon_cuinit as cuinit
from legoesm.atmosphere.physics.convection import _icon_cumastrn as cum
from legoesm.atmosphere.physics.convection import _icon_cuparameters as params
from legoesm.core import transcendentals

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / ".physics-validator/icon_oracle/tiedtke_bechtold"
BANK = ORACLE / "banked"
NAMES = ("lpi", "koi", "mlpi", "lfd")
TH = thermo.icon_thermo()


@pytest.fixture(scope="module")
def harness():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ORACLE / "port"))
        patch.syspath_prepend(str(ORACLE / "setup"))
        yield importlib.import_module("compare_port")


@pytest.fixture
def libm(monkeypatch, harness):
    monkeypatch.setattr(thermo, "_exp", transcendentals._libm_exp)
    monkeypatch.setattr(cuinit, "_pow", transcendentals._libm_pow)
    monkeypatch.setattr(lpi, "_pow", lambda a, b: transcendentals._libm_pow(*jnp.broadcast_arrays(a, b)))
    monkeypatch.setattr(lpi, "_tanh", transcendentals._libm_tanh)


def _exact_xla(test):
    """Run ``test`` in a child pytest under the flags of the exact comparison (RULES.md D7)."""
    flags = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"

    @functools.wraps(test)
    def wrapper(**fixtures):
        if "_ICON_EXACT_XLA_CHILD" in os.environ:
            return test(**fixtures)
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=short",
                            f"{__file__}::{test.__name__}"],
                           env=dict(os.environ, XLA_FLAGS=flags, _ICON_EXACT_XLA_CHILD="1"), cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]
    return wrapper


def _verdict(checks, n):
    assert len(checks) == n
    assert not [name for name, ok in checks if not ok]


@_exact_xla
def test_lightning_enabled_cumastrn_bitwise(harness, libm):
    checks = harness.lightning_e2e(BANK, BANK / "fixtures", BANK / "trace")
    _verdict(checks["lightning"], 320)
    _verdict(checks["other"], 2400)


@_exact_xla
def test_lightning_direct_bitwise(harness, libm):
    _verdict(harness.lightning_direct(BANK), 64)
    # Require actual positive diagnostics from the original deep-convection runs.
    with np.load(BANK / "lightning_e2e.npz") as f:
        for key in ("lpi", "lfd"):
            assert sum(np.count_nonzero(f[k]) for k in f.files if k.endswith("." + key)) == 207


@_exact_xla
def test_lightning_graupel_mutant(harness, libm, monkeypatch):
    monkeypatch.setattr(lpi, "_VGRAUP", 3.1)
    bad = [name.rsplit(".", 1)[1] for name, ok in harness.lightning_direct(BANK) if not ok]
    assert "lpi" in bad and "lfd" in bad


def test_lightning_switches_independent(harness, monkeypatch):
    _, th, k, ktdia, dt, p, x, _ = next(harness.cumastrn_cases(
        BANK / "fixtures", BANK / "trace", ["L32"],
    ))
    x = {name: data[0] for name, data in x.items() if name not in NAMES}
    seen = []

    def record(fn):
        def wrapped(*args, sm, **kwargs):
            seen.append(sm.hard)
            return fn(*args, sm=sm, **kwargs)
        return wrapped

    for fn in ("icon_cucalclpi", "icon_cucalcmlpi", "icon_cucalclfd"):
        monkeypatch.setattr(cum, fn, record(getattr(cum, fn)))

    for a, b, expected in ((False, False, set()), (True, False, set(NAMES[:3])),
                           (False, True, {"lfd"}), (True, True, set(NAMES))):
        out = jax.eval_shape(
            lambda x: cum.icon_cumastrn(th, k, ktdia, dt, p, x, hard_switches=False, l_lpi=a, l_lfd=b),
            x,
        )
        assert set(out) & set(NAMES) == expected
        assert seen == [False] * (2 * a + b)
        seen.clear()


@pytest.mark.parametrize("hard_switches", [True, False])
def test_lightning_preserves_cumastrn_outputs(harness, hard_switches):
    """Both flags preserve every original output bitwise in either explicit mode.

    With the mode omitted, the enabled call must also match the exact baseline.
    Restoring the None default and its diagnostic-dependent branch fails this
    check because the enabled call switches the column to smooth physics.
    """
    same = importlib.import_module("run_oracle").same
    _, th, k, ktdia, dt, p, x, _ = next(harness.cumastrn_cases(
        BANK / "fixtures", BANK / "trace", ["L32"],
    ))
    x = {name: data for name, data in x.items() if name not in NAMES}

    def run(enabled, **mode):
        def column(col):
            return cum.icon_cumastrn(th, k, ktdia, dt, p, col, l_lpi=enabled, l_lfd=enabled, **mode)

        return jax.jit(jax.vmap(column))(x)

    without = run(False, hard_switches=hard_switches)
    with_lightning = run(True, hard_switches=hard_switches)
    assert with_lightning.keys() == without.keys() | set(NAMES)
    changed = [key for key in without if not same(without[key], with_lightning[key])]
    assert not changed, f"Lightning changed CUMASTRN outputs with {hard_switches=}: {changed}"

    if hard_switches:
        default = run(True)
        changed = [key for key in without if not same(without[key], default[key])]
        assert not changed, f"Lightning changed default CUMASTRN outputs: {changed}"


@_exact_xla
def test_foe_vector_bitwise(harness, libm):
    _verdict(harness.foe_v_stage(BANK, None), 24)


@_exact_xla
def test_foe_vector_mutant(harness, libm):
    checks = harness.foe_v_stage(BANK, "foeles_r4ies")
    assert [name.split(".")[1] for name, ok in checks if not ok].count("foeles_v") == 4


def _check_gaps(actual, group):
    expected = json.loads((BANK / "lightning_smooth_gaps.json").read_text())[group]
    assert actual.keys() == expected.keys()
    for case, fields in actual.items():
        assert fields.keys() == expected[case].keys()
        for field, values in fields.items():
            for metric in ("abs", "rel"):
                v = np.asarray(values[metric])
                ref = np.asarray(expected[case][field][metric])
                assert v.shape == ref.shape
                tolerance = np.maximum(1e-6 * np.abs(ref), 1e-12)
                np.testing.assert_array_less(
                    np.abs(v - ref) / tolerance, np.nextafter(1.0, 2.0),
                    err_msg=f"{case} {field} {metric}",
                )


@_exact_xla
def test_per_column_default_smooth_gaps(harness, libm):
    _check_gaps(harness.lightning_gaps(BANK), "direct")


@_exact_xla
def test_cumastrn_per_column_default_smooth_gaps(harness, libm):
    _check_gaps(harness.lightning_glue_gaps(BANK, BANK / "fixtures", BANK / "trace"), "cumastrn")


def _normalized_fd(fn, center=0.17, *, nonzero=True, rtol=3e-4):
    """Sweep normalized steps so both tiny root widths and Pa bands are resolvable."""
    x = jnp.asarray(center, dtype=jnp.float64)
    fn = jax.jit(fn)
    ad = np.asarray(jax.grad(fn)(x))
    assert np.isfinite(ad)
    if nonzero:
        assert ad != 0
    slopes = np.array([(fn(x + d) - fn(x - d)) / (2 * d) for d in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)])
    assert np.isfinite(slopes).all()
    assert np.count_nonzero(np.isclose(slopes, ad, atol=2e-12, rtol=rtol)) >= 2, (ad, slopes)
    return ad


@pytest.fixture(scope="module")
def edge(harness):
    for case, _, inputs, _ in harness.lightning_direct_cases(BANK):
        if case == "N13_EDGES":
            return {key: value[0] for key, value in inputs.items()}
    pytest.fail("N13 lightning branch fixture is missing")


def _lpi(x, **kw):
    return lpi.icon_cucalclpi(TH, *(x[k] for k in (
        "ktype", "ztu", "zlu", "zkineu", "zmflxs", "zten", "pap", "zdgeoh", "land",
    )), **kw)


def _lfd(x, **kw):
    return lfd.icon_cucalclfd(TH, *(x[k] for k in (
        "ktype", "ztu", "zlu", "kcbot", "zcape", "zmflxs", "zten", "pap", "zdgeoh", "zgeoh", "land",
    )), **kw)


def _mlpi(x, **kw):
    return lpi.icon_cucalcmlpi(TH, *(x[k] for k in ("lpi", "zten", "zqen", "pap", "paph")), **kw)


def _at_level(profile, level, value):
    return jnp.where(jnp.arange(profile.size) == level, value, profile)


@pytest.mark.parametrize("run,level,threshold,width", [
    (_lpi, 2, lpi._T_LPI_LOW, lpi._W_T_LPI_LOW),
    (_lpi, 5, constants.T_freeze, lpi._W_T_LPI_HIGH),
    (_lfd, 1, lfd._T_LFD_LOW, lfd._W_T_LFD_LOW),
    (_lfd, 5, constants.T_freeze, lfd._W_T_LFD_HIGH),
])
def test_temperature_window_gradients(edge, run, level, threshold, width):
    x = {**edge, "zmflxs": _at_level(edge["zmflxs"], level, edge["zmflxs"][4])}
    _normalized_fd(lambda a: run({**x, "ztu": _at_level(x["ztu"], level, threshold + a * width)}))


@pytest.mark.parametrize("level,threshold,width", [
    (5, lpi._P_LOW, lpi._W_P_800),
    (2, lpi._P_MID_TOP, lpi._W_P_500),
    (4, lpi._P_MID_BOTTOM, lpi._W_P_700),
    (6, lpi._P_MID_TOP, lpi._W_PS_500),
])
def test_mlpi_pressure_gradients(edge, level, threshold, width):
    p = edge["pap"]
    if level == 6:
        # The adjacent level also carries partial weight, with a different theta-e.
        p = _at_level(p, p.size - 2, threshold - width * 0.2)
    _normalized_fd(lambda a: _mlpi({**edge, "pap": _at_level(p, level, threshold + a * width)})[0],
                   rtol=1e-3)


def test_mlpi_800_hpa_surface_override_gradient(edge):
    from jax.test_util import check_grads

    width = lpi._W_P_800
    p = _at_level(edge["pap"], 5, lpi._P_LOW - 0.2 * width)

    def koi(offset):
        return _mlpi({**edge, "pap": _at_level(p, 6, lpi._P_LOW + offset * width)})[0]

    offset = jnp.asarray(0.17, dtype=p.dtype)
    slope = jax.grad(koi)(offset)
    assert jnp.isfinite(slope) and slope != 0
    check_grads(koi, (offset,), order=1, eps=1e-4, atol=2e-9, rtol=1e-3)


def test_mlpi_lpi_cap_gradient(edge):
    _normalized_fd(lambda a: _mlpi({**edge, "lpi": lpi._LPI_CONST + a * lpi._W_LPI})[1])


def test_mlpi_min_gradient(edge):
    # At the intersection of the fits, move their difference by a fraction of the MIN width.
    crossing = (lpi._FG / lpi._FI) ** (1.0 / (lpi._FJ - lpi._FH))
    slope = lpi._FI * lpi._FJ * crossing ** (lpi._FJ - 1.0) - lpi._FG * lpi._FH * crossing ** (lpi._FH - 1.0)
    _normalized_fd(lambda a: _mlpi({**edge, "lpi": crossing + a * lpi._W_AB / slope})[1])


@pytest.mark.parametrize("width", [lpi._W_SNOW, lpi._W_ICE, lpi._W_LIQUID])
def test_lpi_root_gradients(width):
    # Normalize the units before the FD sweep. Both joins are C1 and the zero derivative is finite.
    root = lambda a: lpi.sqrt_c1(a * width, width) / np.sqrt(width)
    _normalized_fd(root, center=0.02)
    assert jax.grad(root)(0.0) == 0.0


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_lpi_zero_frozen_flux_gradients(edge, dtype):
    edge = {key: value.astype(dtype) if jnp.issubdtype(value.dtype, jnp.floating) else value
            for key, value in edge.items()}
    x = jnp.zeros_like(edge["zmflxs"])
    grad = jax.grad(lambda snow: _lpi({**edge, "zmflxs": snow}))(x)
    assert np.all(np.isfinite(grad))
    np.testing.assert_array_equal(grad, np.zeros_like(x))


def test_mlpi_empty_pressure_windows_float32_gradient(edge):
    edge = {key: value.astype(jnp.float32) for key, value in edge.items()}
    pressure = jnp.where(edge["pap"] > 0.0, 1000.0, 0.0)
    fn = lambda p: _mlpi({**edge, "pap": p})[0]
    assert fn(pressure) == 0.0
    np.testing.assert_array_equal(jax.grad(fn)(pressure), np.zeros_like(pressure))


@pytest.mark.parametrize("exponent", [lpi._FH, lpi._FJ])
def test_mlpi_power_gradient(edge, exponent):
    _normalized_fd(lambda a: lpi._power_c1(a * lpi._W_POWER, exponent, lpi._W_POWER)
                   / lpi._W_POWER ** exponent, center=0.02)
    fn = lambda x: _mlpi({**edge, "lpi": x})[1]
    assert fn(0.0) == 0.0
    assert jax.grad(fn)(0.0) == 0.0


def test_lfd_cloud_base_cap_gradient(edge):
    _normalized_fd(lambda a: _lfd({
        **edge, "zgeoh": _at_level(
            edge["zgeoh"], edge["kcbot"], (lfd._BASE_CAP - a * lfd._W_BASE) * lfd._METRES_PER_KM * TH.RG,
        ),
    }))


def test_lfd_nonnegative_cape_root_gradient(edge):
    fn = lambda a: _lfd({**edge, "zcape": a * lfd._W_CAPE})
    _normalized_fd(fn, center=0.02)
    assert jax.grad(fn)(0.0) == 0.0
    assert fn(-1.0) == 0.0


@pytest.mark.parametrize("fn", [thermo.foedelta, thermo.foeldcp])
def test_foe_phase_gradient(fn):
    sm = IfsSmooth(False)
    _normalized_fd(lambda a: fn(TH, TH.RTT + a * thermo._W_TCU, sm), center=-0.45)


@pytest.mark.parametrize("fn", [thermo.foeewm_v, thermo.foeewmcu_v])
def test_foe_mixed_phase_gradient(fn):
    sm = IfsSmooth(False)
    _normalized_fd(lambda a: fn(TH, TH.RTWAT - a * thermo._W_TCU, 1.0, 0.5, sm), center=0.02)


def test_setup_oracle(harness):
    bank_setup = importlib.import_module("bank_setup")
    with np.load(ORACLE / "setup/setup_oracle.npz") as data:
        _verdict(bank_setup.setup_checks(data), 107)
    assert cuinit.RKAP == params.icon_suvdf()["rkap"]
    assert thermo.LPHYLIN is params.icon_suphli(TH)["lphylin"] is False


def test_setup_mutant(harness):
    bank_setup = importlib.import_module("bank_setup")
    with np.load(ORACLE / "setup/setup_oracle.npz") as data:
        assert [name for name, ok in bank_setup.setup_checks(data, mutant=True) if not ok] == [
            "suphli.rlpal1[0]", "suphli.rlpal1[1]",
        ]
