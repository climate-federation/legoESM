"""ICON 2-moment Seifert-Beheng warm-chain port vs the compiled ICON oracle (gfortran -O0).

Fixtures: ``.physics-validator/icon_oracle/sb2m/banked/fixtures`` (inputs before / outputs
after the oracle calls; see ``banked/MANIFEST.txt``).  Bitwise needs glibc ``exp`` / ``log``
/ ``pow`` / ``tanh`` and no FMA contraction, so that comparison runs in a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``.
"""
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import _icon_2mom as m

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "sb2m"
FIX = PV / "banked" / "fixtures"


def test_icon_2mom_warm_oracle_bitwise():
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm"],
                       env=env, capture_output=True, text=True, timeout=1800)
    assert r.returncode == 0 and "ALL BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]


def _fixture_state(**over):
    jax.config.update("jax_enable_x64", True)     # the stage-1 port is float64-only
    z = np.load(FIX / "mcrph_dt30.npz")
    s = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    s.update(over)
    return s


@pytest.mark.parametrize("over", ["cold", "nan", "ice", "subnormal_ice"])
def test_outside_stage1_domain_raises(over):
    s = _fixture_state()
    if over in ("cold", "nan"):
        s["tk"] = s["tk"].copy()
        s["tk"][0, -1] = m.constants.T_freeze if over == "cold" else np.nan
    elif over == "ice":
        s["qs"] = np.full_like(s["qv"], 1e-6)
    else:
        s["qi"] = np.zeros_like(s["qv"])
        s["qi"][0, 3] = 1e-310
        s["qs"] = np.full_like(s["qv"], -0.0)     # signed zero alone must not trip the guard
    with pytest.raises(Exception, match="stage-1 warm chain"):
        jax.block_until_ready(m.icon_2mom_warm(s, m.icon_2mom_constants(), 30.0))


@pytest.mark.parametrize("bad", ["dz", "float32"])
def test_invalid_geometry_or_dtype_raises(bad):
    s = _fixture_state()
    if bad == "dz":
        s["dz"] = s["dz"].copy()
        s["dz"][0, 5] = 0.0
        with pytest.raises(Exception, match="stage-1 warm chain"):
            jax.block_until_ready(m.icon_2mom_warm(s, m.icon_2mom_constants(), 30.0))
    else:
        s["tk"] = s["tk"].astype(np.float32)
        with pytest.raises(ValueError, match="must be float64"):
            m.icon_2mom_warm(s, m.icon_2mom_constants(), 30.0)


def test_timestep_must_be_finite_positive_scalar():
    s = _fixture_state()
    f = jax.jit(lambda st, c, dt: m.icon_2mom_warm(st, c, dt)["ninact"])
    with pytest.raises(Exception, match="stage-1 warm chain"):
        jax.block_until_ready(f(s, m.icon_2mom_constants(), np.inf))
    with pytest.raises(Exception, match="stage-1 warm chain"):
        jax.block_until_ready(f(s, m.icon_2mom_constants(), 0.0))
    for bad_dt in (np.array([30.0, 60.0]), np.float32(30.0), True):
        with pytest.raises(ValueError, match="float64 scalar"):
            m.icon_2mom_warm(s, m.icon_2mom_constants(), bad_dt)


@pytest.mark.parametrize("key,val", [("rain_gfak", 0.0), ("au_k1", np.nan)])
def test_non_default_constants_rejected(key, val):
    c = dict(m.icon_2mom_constants())
    assert key in c
    c[key] = val
    with pytest.raises(Exception, match="stage-1 warm chain"):
        jax.block_until_ready(m.icon_2mom_warm(_fixture_state(), c, 30.0))


def test_float32_rounded_constant_rejected():
    c = dict(m.icon_2mom_constants())
    c["q_crit"] = np.float32(c["q_crit"])
    f = jax.jit(lambda st, cc: m.icon_2mom_warm(st, cc, 30.0)["qc"])
    with pytest.raises(ValueError, match="q_crit must be a float64 scalar"):
        f(_fixture_state(), c)


def test_domain_guard_ignores_caller_tmelt():
    s = _fixture_state()
    s["tk"] = s["tk"].copy()
    s["tk"][0, -1] = m.constants.T_freeze - 5.0
    c = dict(m.icon_2mom_constants(), tmelt=200.0)
    with pytest.raises(Exception, match="stage-1 warm chain"):
        jax.block_until_ready(m.icon_2mom_warm(s, c, 30.0))


def test_guard_survives_jitted_single_output():
    s = _fixture_state()
    s["tk"] = s["tk"].copy()
    s["tk"][0, -1] = m.constants.T_freeze
    f = jax.jit(lambda st, c: m.icon_2mom_warm(st, c, 30.0)["ninact"])
    with pytest.raises(Exception, match="stage-1 warm chain"):
        jax.block_until_ready(f(s, m.icon_2mom_constants()))


@pytest.mark.parametrize("key", ["nccn", "ninpot", "qgl", "qhl"])
def test_unported_icon_fields_raise(key):
    with pytest.raises(ValueError, match="not ported"):
        m.icon_2mom_warm(_fixture_state(**{key: np.zeros((1, 1))}), m.icon_2mom_constants(), 30.0)


@pytest.mark.parametrize("fix", ["mcrph_dt30", "mcrph_dt60"])
def test_column_water_closure(fix):
    """dW = -0.5 dt (F_now + F_new) per column (ICON's time-centred outflow), x64, W taken after
    the entry clipping of negative rain.
    Tolerance 1e-12 of the column water: vote V10 in port/RULES.md."""
    jax.config.update("jax_enable_x64", True)
    z = np.load(FIX / f"{fix}.npz")
    dt = float(z["dt"])
    o = m.icon_2mom_warm({k[3:]: z[k] for k in z.files if k.startswith("in_")},
                         m.icon_2mom_constants(), dt)
    mass = z["in_rho"] * z["in_dz"]
    w0 = (mass * (z["in_qv"] + z["in_qc"] + np.maximum(z["in_qr"], 0.0))).sum(1)   # after entry clipping
    w1 = (mass * (np.asarray(o["qv"]) + np.asarray(o["qc"]) + np.asarray(o["qr"]))).sum(1)
    res = w1 - w0 + 0.5 * dt * (np.asarray(o["rain_flux_now"]) + np.asarray(o["prec_r"]))
    fnow, fnew = np.asarray(o["rain_flux_now"]), np.asarray(o["prec_r"])
    assert fnew.max() > 0.0 and np.any(fnow != fnew) and np.any(w1 < w0)   # non-vacuous
    assert np.any(z["in_qr"] < 0.0)           # the entry clip is exercised (fixture column 12)
    assert np.all(np.abs(res) <= 1e-12 * w0), np.abs(res / w0).max()
    # against the raw state the entry clip (ICON behaviour) adds exactly the clipped negative rain
    added = (mass * np.maximum(-z["in_qr"], 0.0)).sum(1)
    w0_raw = (mass * (z["in_qv"] + z["in_qc"] + z["in_qr"])).sum(1)
    assert added.max() > 0.0
    assert np.all(np.abs(w1 - w0_raw + 0.5 * dt * (fnow + fnew) - added) <= 1e-12 * w0)
