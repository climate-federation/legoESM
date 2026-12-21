"""ICON Kessler hard-limit, differentiability, budget, and dispatch controls."""
from functools import lru_cache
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

from legoesm.atmosphere.physics.microphysics import kessler as port
from legoesm.atmosphere.physics.microphysics.config import KesslerConfig, MicrophysicsConfig
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "kessler_1mom"
BANK = PV / "banked" / "fixtures"
META = json.loads((BANK / "meta.json").read_text())
PROBE = runpy.run_path(str(PV / "port" / "smooth_gaps.py"))
COMPARE = PROBE["COMPARE"]
DEFAULTS = PROBE["DEFAULTS"]
FAMILIES = PROBE["FAMILIES"]
ICON = KesslerConfig(variant="icon")
GAP_PATH = Path(__file__).with_name("icon_kessler_smooth_gaps.json")
GRADIENT_CASES = {
    "presence_width": ("qc", "qv", (0, 2, 4), 1.0e-9, 1.0e-3),
    "comparison_rel_width": ("qc", "qr", (5, 21, 45), 2.0e-8, 1.0e-6),
    "positive_part_rel_width": ("qc", "qc", (49, 50, 51), 2.0e-8, 1.0e-6),
    "limiter_rel_width": ("dz", "qr", (88, 90, 92), 1.0, 1.0e-3),
}


@lru_cache
def _inputs(name):
    return COMPARE["read_case"](BANK, name, META[name])


@lru_cache
def _default(name):
    arrays, _, _ = _inputs(name)
    return COMPARE["run_port"](arrays, META[name], DEFAULTS)[1]


def test_hard_limit_bitwise_and_mutant():
    # The XLA ISA and simplification controls must be set before importing JAX.
    env = dict(os.environ, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    cmd = [sys.executable, str(PV / "port" / "compare_port.py"), str(BANK)]
    exact = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert exact.returncode == 0, exact.stdout + exact.stderr
    for name in META:
        size = sum(a.size for a in _inputs(name)[1].values())
        assert f"RESULT {name} {size}/{size} bitwise coefs=5/5" in exact.stdout
    mutant = subprocess.run(cmd + ["--case", "base", "--mutant"], env=env,
                            capture_output=True, text=True)
    assert mutant.returncode == 1 and "mismatches={'" in mutant.stdout, mutant.stdout + mutant.stderr


@pytest.mark.parametrize("name", META)
def test_default_gaps_per_column(name):
    expected = json.loads(GAP_PATH.read_text())[name]
    arrays, oracle, _ = _inputs(name)
    default = _default(name)
    assert expected.keys() == {*FAMILIES, "default"}
    default_gap = PROBE["column_gap"](default, oracle, oracle)
    np.testing.assert_allclose(default_gap, expected["default"], rtol=1.0e-6, atol=1.0e-12)
    for family in FAMILIES:
        widths = dict(DEFAULTS, **{family: 0.0})
        _, disabled = COMPARE["run_port"](arrays, META[name], widths)
        gap = PROBE["column_gap"](default, disabled, oracle)
        np.testing.assert_allclose(gap, expected[family], rtol=1.0e-6, atol=1.0e-12,
                                   err_msg=f"{name} {family}")
        if name == "switch_edges":
            assert gap.max() > 1.0e-12, family


@pytest.mark.parametrize("name", META)
def test_column_water_and_latent_heat(name):
    arrays, _, _ = _inputs(name)
    actual = _default(name)
    opts = META[name]["opts"]
    residual = PROBE["column_water_residual"](arrays, actual, opts["zdt"])
    np.testing.assert_allclose(residual, 0.0, rtol=0, atol=2.0e-14)
    coefs = port.icon_kessler_coefficients(COMPARE["config_of"](META[name]["init"]))
    heat_inv = coefs["cvdr"] if opts["l_cv"] else coefs["cpdr"]
    latent = ((actual["t"] - arrays["t"]) / heat_inv
              + coefs["alv"] * (actual["qv"] - arrays["qv"]))
    np.testing.assert_allclose(latent, 0.0, rtol=0, atol=4.0e-11)
    for key in ("qv", "qc", "qr", "prr_gsp"):
        assert np.min(actual[key]) >= -1.0e-16, key
    if name == "base":
        broken = dict(actual, prr_gsp=0.99 * actual["prr_gsp"])
        assert np.max(np.abs(PROBE["column_water_residual"](arrays, broken, opts["zdt"]))) > 2.0e-14


@pytest.mark.parametrize("family", FAMILIES)
def test_gradients_at_the_switch_band(family):
    column, field, indices, input_scale, output_scale = GRADIENT_CASES[family]
    arrays, _, _ = _inputs("switch_edges")
    f = port.IconKesslerFields(**{k: jnp.asarray(v[np.asarray(indices)]) for k, v in arrays.items()})
    c = {k: jnp.asarray(v) for k, v in port.icon_kessler_coefficients(ICON).items()}

    if family == "comparison_rel_width":
        # Probe the two exact SB ramp edges as well as a donor-unlimited
        # interior point. Past the upper join the donor cap is already active.
        width = DEFAULTS[family]
        lower = c["qc_sb_min"]
        upper = lower * (1.0 + width) / (1.0 - width)
        f = f._replace(qc=f.qc.at[0, 0].set(lower).at[-1, 0].set(upper))

    def response(u, widths):
        changed = f._replace(**{column: getattr(f, column) + input_scale * u[:, None]})
        g = port.icon_kessler_run(changed, c, zdt=30.0, qc0=0.0, iv_start=0,
                                 iv_end=len(indices), k_start=0, l_cv=True, ldass_lhn=False,
                                 ldiag_ttend=False, ldiag_qtend=False, widths=widths)
        return getattr(g, field)[:, 0] / output_scale

    soft = jax.jit(lambda u: response(u, DEFAULTS))
    disabled = jax.jit(lambda u: response(u, dict(DEFAULTS, **{family: 0.0})))
    zero = jnp.zeros(len(indices), dtype=jnp.float64)
    grad = jax.jit(jax.jacrev(soft))(zero).diagonal()
    without = jax.jit(jax.jacrev(disabled))(zero).diagonal()
    assert np.isfinite(grad).all()
    assert np.max(np.abs(grad - without)) > 1.0e-8, (family, grad, without)
    assert np.max(np.abs(grad)) > 1.0e-8
    ladder = (1.0e-4, 1.0e-5, 1.0e-6, 3.0e-7, 1.0e-7, 3.0e-8, 1.0e-8, 3.0e-9, 1.0e-9, 3.0e-10, 1.0e-10)
    fd = np.asarray([(soft(zero + h) - soft(zero - h)) / (2.0 * h) for h in ladder])
    # Scale the FD error by the response slope so the same criterion covers
    # both slow onset and the narrow cloud donor floor.
    residual = np.abs(fd - grad) / np.maximum(1.0, np.abs(grad))
    best = residual.argmin(axis=0)
    best_error = residual.min(axis=0).max()
    assert np.isfinite(fd).all() and best_error < 1.0e-6, (family, grad, residual)
    for index, step in enumerate(best):
        # Each column is independent. A C1 join and an interior point can
        # need different FD steps before truncation or roundoff dominates.
        check_grads(lambda u: soft(u)[index], (zero,), order=1, modes=("rev",),
                    eps=ladder[step], atol=1.0e-6, rtol=1.0e-5)
    print(f"RESULT gradient {family}: reverse check_grads passed, "
          f"max |AD|={np.max(np.abs(grad)):.8e}, largest best scaled FD error={best_error:.8e}")


def _scheme_inputs(dtype):
    arrays, _, _ = _inputs("switch_edges")
    t, qv, qc, qr, pressure, rho, dz = [jnp.asarray(arrays[k], dtype=dtype)
                                      for k in ("t", "qv", "qc", "qr", "p", "rho", "dz")]
    z = jnp.zeros_like(t)
    return t, qv, HydrometeorState(qc, qr, z, z, z, z, z, z), pressure, None, rho, dz, 30.0


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.float64))
def test_scheme_gsam_sequence_and_flux(dtype):
    t, qv, h, p, p_half, rho, dz, dt = _scheme_inputs(dtype)
    cfg = ICON._replace(ldass_lhn=True)

    def run(t, qv, h):
        return port.kessler_microphysics(t, qv, h, p, p_half, rho, dz, dt, cfg)

    output = jax.jit(run)(t, qv, h)
    assert output.dT_dt.dtype == dtype
    np.testing.assert_array_equal(output.sed_flux_half[:, -1, 2], output.precipitation)
    assert np.any(np.asarray(output.precipitation) > 0)
    storage = output.dq_v_dt + output.dq_c_dt + output.dq_r_dt
    residual = (rho * dz * storage).sum(axis=1) + output.precipitation
    np.testing.assert_allclose(residual, 0.0, rtol=0, atol=2.0e-8 if dtype == jnp.float32 else 2.0e-14)
    def loss(temp, vapor, cloud, rain):
        out = run(temp, vapor, h._replace(q_c=cloud, q_r=rain))
        return jnp.sum(out.precipitation + out.dT_dt[:, 0] + out.dq_c_dt[:, 0])
    gradients = jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))(t, qv, h.q_c, h.q_r)
    assert all(np.isfinite(g).all() and np.any(np.asarray(g) != 0) for g in gradients)


def test_existing_defaults_and_variant_guards():
    config = KesslerConfig()
    variant = config._fields.index("variant")
    assert tuple(config[:variant]) == (
        0.001, 0.001, 2.2, 1.0, 5.0, 100.0, "c2_taper", 1.0e-5, False, 1.1, 5.0, True)
    assert config.variant == "escomp"
    assert MicrophysicsConfig().scheme == "none"
    assert MicrophysicsConfig(scheme="kessler").kessler == config
    with pytest.raises(ValueError, match="Unknown Kessler variant"):
        port.kessler_microphysics(*([None] * 8), config._replace(variant="other"))
    def changed(value, step):
        if isinstance(value, bool):
            return not value
        return value + "_other" if isinstance(value, str) else value + step

    for name in config._fields[:variant]:
        override = changed(getattr(config, name), 1.0)
        with pytest.raises(ValueError, match=rf"KesslerConfig\.{name} is inactive"):
            port.kessler_microphysics(*([None] * 8), ICON._replace(**{name: override}))
    for name in config._fields[variant + 1:]:
        override = changed(getattr(config, name), 1)
        with pytest.raises(ValueError, match=rf"KesslerConfig\.{name} is inactive"):
            port.kessler_microphysics(*_scheme_inputs(jnp.float64), config._replace(**{name: override}))
