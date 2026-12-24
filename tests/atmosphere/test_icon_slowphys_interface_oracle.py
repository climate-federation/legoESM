"""ICON 2026.10 NWP slow-physics interface kernels (physics/icon_slowphys_interface.py).

Oracle: ICON's own lines of mo_nwp_{conv,gw,cldcov}_interface.f90, compiled; banked in
.physics-validator/icon_oracle/nwp_slowphys_interface_postproc/banked/fixtures (RULES.md there).

HARD FORM: every output of the 36 banked calls bitwise (subprocess, XLA flags as banked), and one
changed operation per oracle entry makes that comparison fail.
"""
from __future__ import annotations

import importlib.util
import math
import os
import subprocess
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from legoesm.atmosphere.physics import icon_slowphys_interface as sp  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PV = ROOT / ".physics-validator" / "icon_oracle" / "nwp_slowphys_interface_postproc"
FIX = PV / "banked" / "fixtures"
_XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"

_spec = importlib.util.spec_from_file_location("slowphys_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

# mutant: the banked arrays that must differ (the control is caught by the arrays it touches, no other)
MUTANT_HITS = {
    "pre_sum": {"z_dtdt", "z_dtdt_sv"},
    "post_latent": {"ddt_temp_pconv"},
    "post_max_order": {"lpi_con_max"},
    "sso_top": {"ddt_u_sso", "ddt_v_sso"},
    "cld_sum": {"tot_cld", "clc"},
    "cld_max_order": {"tot_cld"},
    "gwd_factor": {"ddt_u_gwd", "ddt_v_gwd"},
}


def _port(*args):
    env = dict(os.environ, XLA_FLAGS=_XLA, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *args],
                          capture_output=True, text=True, env=env, cwd=ROOT)


def test_hard_form_is_bitwise_with_the_oracle():
    r = _port()
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT constants: 14/14 of the oracle's values bitwise" in r.stdout
    assert "RESULT hard port: 161/161 items bitwise (36 fixtures" in r.stdout, r.stdout[-3000:]


@pytest.mark.parametrize("mutant", sorted(cp.MUTANTS))
def test_mutant_controls_fail(mutant):
    """Exit 4 (difference found; a crash exits otherwise) on exactly the arrays the change can reach."""
    r = _port("--mutant", mutant)
    assert r.returncode == cp.MISMATCH_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    hit = {ln.split()[1].rstrip(":") for ln in r.stdout.splitlines() if "NOT bitwise" in ln}
    assert hit and hit <= MUTANT_HITS[mutant], hit


def test_every_oracle_entry_has_a_mutant():
    assert {m[0] for m in cp.MUTANTS.values()} == set(cp.ENTRIES)


def test_sso_limit_profile_values():
    """0.05 m/s2 up to and including 20 km, e-folding over 10 km above, nest offset."""
    vct_a = np.array([41000.0, 39000.0, 21000.0, 19000.0, 1000.0, 0.0])     # full levels 40, 30, 20 km, ...
    lim = sp.icon_sso_tendency_limit(vct_a, 5)
    np.testing.assert_allclose(lim, [0.05 * math.exp(-2.0), 0.05 * math.exp(-1.0), 0.05, 0.05, 0.05],
                               rtol=1e-15)
    np.testing.assert_array_equal(sp.icon_sso_tendency_limit(vct_a, 3, nshift_total=2), lim[2:])


def test_level_index_outside_the_column_is_clipped():
    """KNOWN DIFFERENCE 2: non-convective columns carry mtop_con = -1; the gather stays in range."""
    a = np.arange(6.0).reshape(2, 3)
    np.testing.assert_array_equal(sp._at_level(a, np.array([-1, 9])), [0.0, 5.0])
