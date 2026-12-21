"""Hard ICON column oracle, negative control, JIT agreement and conservation."""
from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[4]
PORT = ROOT / ".physics-validator/icon_oracle/vdiff/port"
sys.path.insert(0, str(PORT.parents[1]))
from vdiff.port import compare_port as oracle  # noqa: E402

vdiff = oracle.vdiff
JIT_RTOL = 2.0e-12
JIT_ATOL = 2.0e-11
JIT_HEAT_ATOL = 1.0e-9
ROUND_OFF_MULTIPLIER = 64.0


@pytest.fixture(scope="module")
def oracle_env():
    return dict(
        os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
        XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
    )


def test_hard_bitwise_and_mutant(oracle_env):
    command = [sys.executable, "-u", str(PORT / "compare_port.py")]
    hard = subprocess.run(command, env=oracle_env, capture_output=True, text=True, check=False)
    print(hard.stdout)
    assert hard.returncode == 0, hard.stdout + hard.stderr
    # The mutation is in the unstable Louis factor; a stable column would
    # leave it unobserved. Exit 4 means the comparison completed and differed.
    mutant = subprocess.run(
        command + ["--mutant", "unstable10"], env=oracle_env, capture_output=True, text=True, check=False,
    )
    print(mutant.stdout)
    assert mutant.returncode == oracle.MISMATCH_EXIT, mutant.stdout + mutant.stderr
    assert "RESULT mutant FAIL" in mutant.stdout


@pytest.mark.parametrize(("name", "cfg"), [
    ("stable10", vdiff.ICON_VDIFF_HARD_LIMIT),
    ("unstable47", vdiff.IconVdiffConfig()),
])
def test_jit_matches_eager(name, cfg):
    bank = oracle.banked(name)
    eager = oracle.run_port(bank, cfg)
    compiled = oracle.run_port(bank, cfg, jit=True)
    for field in eager:
        a, b = compiled[field], eager[field]
        if field == "tendency":
            np.testing.assert_allclose(a[:, 2], b[:, 2], rtol=JIT_RTOL, atol=JIT_HEAT_ATOL,
                                       err_msg="layer energy convergence")
            a, b = np.delete(a, 2, axis=-1), np.delete(b, 2, axis=-1)
        np.testing.assert_allclose(a, b, rtol=JIT_RTOL, atol=JIT_ATOL,
                                   err_msg=field)


def _check_budget(value, expected, inventory, dt):
    cancelling_scale = inventory / dt + np.abs(expected)
    tolerance = ROUND_OFF_MULTIPLIER * np.finfo(np.float64).eps * cancelling_scale
    residual = np.abs(value - expected)
    assert np.all(residual <= tolerance), (value, expected, residual, tolerance)
    scaled = np.divide(residual, tolerance, out=np.zeros_like(residual), where=tolerance > 0.0)
    return float(np.max(scaled, initial=0))


@pytest.mark.parametrize("name", oracle.CASES)
@pytest.mark.parametrize("cfg", [vdiff.ICON_VDIFF_HARD_LIMIT, vdiff.IconVdiffConfig()],
                         ids=["hard", "smooth"])
def test_column_budgets(name, cfg):
    """ICON heat convergence includes KE loss; adding KE change closes total energy."""
    bank = oracle.banked(name)
    _, _, _, bc, params, flags, _ = oracle.inputs(bank, cfg)
    col = dict(zip(oracle.FULL, bank["full"].T))
    mass = col["mass"]
    dt = params["dt"]
    result = {k: np.asarray(v) for k, v in oracle.run_port(bank, cfg).items()}
    du, dv, heat, dqv, dql, dqi = result["tendency"][:, :6].T
    budgets = []
    for k, wind, tendency in [(0, "u", du), (1, "v", dv)]:
        # Without that optional flux, ICON predicts stress against a motionless
        # surface from its implicit solution and the supplied aggregate drag.
        flow = bc[f"{wind}_flux"] if flags[f"has_{wind}_flux"] else (
            bank["scalar"][6] / dt * bank["sfc"][1] * result["solution"][-1, k]
        )
        budgets.append(_check_budget(np.sum(mass * tendency), -flow, np.sum(mass * np.abs(col[wind])), dt))

    budgets.append(_check_budget(
        np.sum(mass * dqv), -bc["qv_flux"], np.sum(mass * np.abs(col["qv"])), dt,
    ))
    for phase, tendency in [("ql", dql), ("qi", dqi)]:
        budgets.append(_check_budget(np.sum(mass * tendency), 0.0, np.sum(mass * np.abs(col[phase])), dt))
        if not np.any(col[phase]):
            np.testing.assert_array_equal(tendency, 0.0)
    if bank["tracers"].shape[-1]:
        budgets.append(_check_budget(
            np.sum(mass[:, None] * result["tr_tendency"], axis=0), bank["emissions"],
            np.sum(mass[:, None] * np.abs(bank["tracers"]), axis=0), dt,
        ))
    u_new = col["u"] + dt * du
    v_new = col["v"] + dt * dv
    ke_tendency = np.sum(0.5 * mass * (u_new**2 - col["u"]**2 + v_new**2 - col["v"]**2)) / dt
    inventory = np.sum(mass * np.abs(bank["heat"])) + np.sum(0.5 * mass * (col["u"]**2 + col["v"]**2))
    budgets.append(_check_budget(np.sum(heat) + ke_tendency, -bc["heat_flux"], inventory, dt))
    budgets.append(_check_budget(np.sum(heat) - result["diagnostics"][0], -bc["heat_flux"], inventory, dt))
    print(f"RESULT conservation {name}: max residual/tolerance = {max(budgets):.3g}")


def test_config_matches_icon_derived_defaults():
    cfg = vdiff.IconVdiffConfig()
    assert cfg.f_theta0 == -np.sqrt(cfg.f_tau0**2 / 2 / cfg.pr0)
    assert cfg.c_e == np.sqrt(cfg.f_tau0**3)


def test_tte_is_the_only_selectable_branch():
    assert {"turb", "scheme"}.isdisjoint(vdiff.IconVdiffConfig._fields)
    with pytest.raises(TypeError, match="turb"):
        vdiff.IconVdiffConfig(turb=2)


def test_branch_specific_physical_inputs():
    bank = oracle.banked("fixed47")
    col, surface, _, bc, params, _, cfg = oracle.inputs(bank, vdiff.ICON_VDIFF_HARD_LIMIT)
    options = dict(iaes=True, isrfc_type=1, ufric=vdiff.ICON_FIXED_UFRIC,
                   top_height=vdiff.ICON_TOP_HEIGHT_M)
    for name in ("ufric", "top_height"):
        with pytest.raises(ValueError, match=name):
            vdiff.vdiff_down(col, surface, params["dt"], cfg, **(options | {name: None}))
    down = vdiff.vdiff_down(col, surface, params["dt"], cfg, **options)
    args = (down.matrix, down.rhs, params["dt"], bc["delz"], down.matrix_bottom, down.rhs_bottom)
    fluxes = dict(shflx=vdiff.ICON_FIXED_SHFLX, lhflx=vdiff.ICON_FIXED_LHFLX)
    for name in fluxes:
        with pytest.raises(ValueError, match=name):
            vdiff.matrix_to_richtmyer_coeff(*args, isrfc_type=1, **(fluxes | {name: None}))
    vdiff.matrix_to_richtmyer_coeff(*args, isrfc_type=1, **fluxes)


def test_column_rejects_fewer_than_three_levels():
    bank = oracle.banked("minimum3")
    short = bank | {name: bank[name][1:] for name in ("full", "half", "tracers")}
    col, surface, _, _, params, options, cfg = oracle.inputs(short, vdiff.ICON_VDIFF_HARD_LIMIT)
    with pytest.raises(ValueError, match="nlev >= 3"):
        vdiff.vdiff_down(col, surface, params["dt"], cfg, **oracle.closure_options(params, options))
