"""ICON 2026.10 3-D LES turbulence with terrain metric terms (turbulence/icon_les_metric.py), hard form.

Oracle: ICON's own mo_sgs_turbmetric.f90, compiled with gfortran 10.2 -O0; banked in
.physics-validator/icon_oracle/les_sgs_3d_metric/banked/fixtures (RULES.md there): 11 cases, Smagorinsky and Deardorff,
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

SMAG_FLUXES = {"km_c", "km_iv", "km_ie", "km_ic", "vn_new", "ddt_u", "ddt_v", "hor_tend_w", "ddt_w", "w_new", "ddt_temp", "ddt_qv", "ddt_qc"}
# mutant: exactly the banked arrays that differ in the mutant's case
MUTANT_HITS = {}


def _compare(*args):
    env = dict(os.environ, XLA_FLAGS=_XLA, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env, cwd=ROOT)


def test_hard_form_is_bitwise_with_the_oracle():
    r = _compare()
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT hard port: 11 cases, 379/380 items bitwise, 1 equal but for the sign of zero, 0 differ" in r.stdout
    assert "RESULT smag_rest: 34/35 bitwise; sign of zero: vt_ie; differ: none" in r.stdout


@pytest.mark.parametrize("mutant", sorted(cp.MUTANTS))
def test_one_changed_operation_is_found(mutant):
    """Exit 4 (a difference; a crash exits otherwise) and exactly the expected arrays differ."""
    r = _compare("--mutant", mutant)
    assert r.returncode == cp.MISMATCH_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    line = next(ln for ln in r.stdout.splitlines() if ln.startswith(f"RESULT {cp.MUTANTS[mutant][0]}:"))
    assert set(line.split("differ: ")[1].split(", ")) == MUTANT_HITS[mutant]


@pytest.mark.parametrize("field,value", [("closure", "smag"), ("vertical_scheme", "semi")])
def test_unknown_setting_raises(field, value):
    with pytest.raises(ValueError, match=field):
        les.validate_config(les.IconLesMetricConfig(**{field: value}))


def test_too_few_levels_raise():
    """ICON's three strain loops overlap below six levels; the port has no such branch."""
    cfg, dt, st, m, grid, *_ = cp.load(cp.BANK, "smag_flat")
    with pytest.raises(ValueError, match="at least 6 levels"):
        les.les_metric_step(cfg, dt, st._replace(vn=st.vn[:, :5]), m, grid)
