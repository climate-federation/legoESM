"""ICON 2026.10 3-D LES turbulence with terrain metric terms (turbulence/icon_les_metric.py), hard form.

Oracle: ICON's own mo_sgs_turbmetric.f90, compiled with gfortran 10.2 -O0; banked in
.physics-validator/icon_oracle/les_sgs_3d_metric/banked/fixtures (RULES.md there): 14 cases, Smagorinsky and Deardorff,
explicit and implicit, flat layers and slopes up to 0.45, on an 80-cell triangular grid with 8 levels.

"Bitwise" holds under the XLA flags of ``_XLA`` with the C library's pow and a cell-by-cell sum in the horizontal
mean (port/compare_port.py swaps both in).
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
from legoesm.atmosphere.physics.turbulence import icon_les_metric as les

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / ".physics-validator" / "icon_oracle" / "les_sgs_3d_metric" / "port" / "compare_port.py"
_XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
_spec = importlib.util.spec_from_file_location("les_sgs_3d_metric_compare_port", SCRIPT)
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

WIND, W_WIND, SCALARS = {"vn_new", "ddt_u", "ddt_v"}, {"ddt_w", "w_new"}, {"ddt_temp", "ddt_qv", "ddt_qc"}
VISCOSITY = {"km_c", "km_iv", "km_ie", "km_ic", "kh_ic"}
TKE = {"tke_new", "tke_tracer_new"}
# mutant: exactly the banked arrays that differ in the one case it runs on
MUTANT_HITS = {
    "strain_slope_sign": {"D_12_ie", "mech_prod", "hor_tend_w", "profiles"} | VISCOSITY | WIND | W_WIND | SCALARS,
    "strain_half_weights": {"D_11_ie", "D_12_ie", "D_13_ie"} | WIND,
    "smag_factor_order": {"hor_tend_w", "profiles"} | VISCOSITY | WIND | W_WIND | SCALARS,
    "vn_slope_divergence": WIND,
    "vn_explicit_level": WIND,
    "vn_implicit_four_thirds": WIND,
    "w_vertex_level": {"hor_tend_w"} | W_WIND,
    "w_explicit_factor": W_WIND,
    "scalar_surface_sign": {"ddt_temp", "ddt_qv"},
    "scalar_surface_exner": {"ddt_temp"},
    "scalar_top_slope": SCALARS,
    "scalar_two_sums": SCALARS,
    "profile_wind_top": {"profiles"},
    "tke_solver_order": {"diff_tke"} | TKE,
    "tke_below_ignored": {"diff_tke"} | TKE,
    "tke_reset": TKE,
    "tke_surface_cap": {"hor_tend_w", "kh_ie"} | VISCOSITY | TKE | WIND | W_WIND | SCALARS,
    "tke_edge_winds": {"hor_tend_w"} | WIND | W_WIND,
    "tke_old_viscosity": {"diff_tke"} | TKE,
}


def _compare(*args):
    env = dict(os.environ, XLA_FLAGS=_XLA, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env, cwd=ROOT)


def test_hard_form_is_bitwise_with_the_oracle():
    r = _compare()
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT hard port: 14 cases, 486/487 items bitwise, 1 equal but for the sign of zero, 0 differ" in r.stdout
    assert "RESULT smag_rest: 34/35 bitwise; sign of zero: vt_ie; differ: none" in r.stdout


@pytest.fixture(scope="module")
def mutant_run():
    return _compare("--mutant", "all")


def test_every_mutant_is_found(mutant_run):
    """Exit 4: each one gave a difference (a crash exits otherwise)."""
    assert mutant_run.returncode == cp.MISMATCH_EXIT, mutant_run.stdout[-3000:] + mutant_run.stderr[-3000:]
    assert set(MUTANT_HITS) == set(cp.MUTANTS)


@pytest.mark.parametrize("mutant", sorted(cp.MUTANTS))
def test_one_changed_operation_changes_the_expected_arrays(mutant, mutant_run):
    line = next(ln for ln in mutant_run.stdout.splitlines() if ln.startswith(f"RESULT mutant {mutant}:"))
    assert set(line.split("differing arrays: ")[1].split(", ")) == MUTANT_HITS[mutant]


def test_loading_the_comparison_leaves_the_precision_alone():
    """This file loads it at import: 64-bit must not leak into the other tests of the process."""
    code = (f"import importlib.util as u, jax; s = u.spec_from_file_location('m', {str(SCRIPT)!r}); m = u.module_from_spec(s); "
            "s.loader.exec_module(m); assert not jax.config.jax_enable_x64")
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=dict(env, JAX_PLATFORMS="cpu"), cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]


@pytest.mark.parametrize("field,value", [("closure", "smag"), ("vertical_scheme", "semi")])
def test_unknown_setting_raises(field, value):
    with pytest.raises(ValueError, match=field):
        les.validate_config(les.IconLesMetricConfig(**{field: value}))


def test_too_few_levels_raise():
    """ICON's three strain loops overlap below six levels; the port has no such branch."""
    cfg, dt, st, m, grid, *_ = cp.load(cp.BANK, "smag_flat")
    with pytest.raises(ValueError, match="at least 6 levels"):
        les.les_metric_step(cfg, dt, st._replace(vn=st.vn[:, :5]), m, grid)
