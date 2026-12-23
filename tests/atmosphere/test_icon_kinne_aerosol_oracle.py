"""ICON 2026.10 Kinne aerosol optics (``set_bc_aeropt_kinne``): hard form vs the compiled oracle.

Oracle: the compiled ICON routine, banked in
``.physics-validator/icon_oracle/kinne_aerosol_optics/banked`` (``RULES.md`` there).

* BITWISE: ``port/compare_port.py`` in a subprocess under the XLA flags of the bank: every
  kernel case, every date, jitted and un-jitted.
* The comparison can fail: one-site mutants of the port's source (``compare_port.MUTANTS``),
  each seen or not seen by the bank as recorded there.
* Direct, exact checks of the kernel's branches on a small column (no tolerance).
"""
from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics.radiation import icon_kinne_aerosol as kinne

ROOT = Path(__file__).resolve().parents[2]
PV = ROOT / ".physics-validator" / "icon_oracle" / "kinne_aerosol_optics"
_XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"

_spec = importlib.util.spec_from_file_location("icon_kinne_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def _compare(*args):
    env = dict(os.environ, XLA_FLAGS=_XLA, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          capture_output=True, text=True, env=env, cwd=ROOT)


def test_hard_form_is_bitwise_with_the_compiled_oracle():
    r = _compare()
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert ("RESULT hard port: 8/8 kernel cases BITWISE (32/32 arrays, 188292 elements, jitted on every "
            "date and un-jitted on the first date of each case); 3 weights-only cases not compared"
            ) in r.stdout, r.stdout[-3000:]
    # ICON's unguarded 0/0 (mo_bc_aeropt_kinne.f90:663-665) is reproduced, and only there.
    assert "RESULT nan_piz0 cg_sw: BITWISE (728 elements, 368 NaN matched by position)" in r.stdout
    assert r.stdout.count("NaN matched by position") == 2  # the jitted and the un-jitted run
    assert r.stdout.count("NOT COMPARED") == len(cp.WEIGHT_CASES)


def test_a_one_site_mutant_fails_the_comparison():
    r = _compare("--mutant", "no_half")
    assert r.returncode == 4, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT mutant no_half: 0/8 kernel cases BITWISE" in r.stdout, r.stdout[-3000:]


def test_every_mutant_is_seen_or_not_seen_as_recorded():
    r = _compare("--mutants")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "UNEXPECTED" not in r.stdout
    for name, (_, _, seen) in cp.MUTANTS.items():
        assert f"RESULT mutant {name}: {'DETECTED' if seen else 'NOT DETECTED'} (" in r.stdout, name


# --- direct checks on a small column (exact; any precision) -------------------------------

N_SW, N_LW = 3, 2
DZ_CLIM_M = 500.0  # table top at 40 * 500 m = 20 km
# Index 0 = model top.  The top level lies above the table, the lowest in its first level.
ZF = jnp.asarray([[30000.0, 12000.0, 3000.0, 200.0], [30000.0, 12000.0, 3000.0, 200.0]])
DZ = jnp.asarray([[5000.0, 3000.0, 1000.0, 400.0], [5000.0, 3000.0, 1000.0, 400.0]])


def _tables(n_month, levels=40):
    rng = np.random.RandomState(7)

    def table(low, high, n):
        return jnp.asarray(rng.uniform(low, high, (ZF.shape[0], n, n_month)))

    return kinne.IconKinneTables(
        aod_c_s=table(0.01, 0.3, N_SW), ssa_c_s=table(0.8, 0.99, N_SW), asy_c_s=table(0.6, 0.8, N_SW),
        aod_f_s=table(0.01, 0.3, N_SW), ssa_f_s=table(0.8, 0.99, N_SW), asy_f_s=table(0.6, 0.8, N_SW),
        aod_c_f=table(0.01, 0.1, N_LW), ssa_c_f=table(0.2, 0.7, N_LW),
        z_km_aer_c_mo=table(0.1, 1.0, levels), z_km_aer_f_mo=table(0.1, 1.0, levels))


def _file_path(tables, month1=0, month2=1, weight1=0.25, weight2=0.75):
    return kinne.set_bc_aeropt_kinne(ZF, DZ, tables, DZ_CLIM_M, month1, month2, weight1, weight2,
                                     from_coupler=False)


def test_results_are_reversed_and_a_layer_above_the_table_is_empty():
    out = _file_path(_tables(2))
    assert out.tau_sw_vr.shape == out.piz_sw_vr.shape == out.cg_sw_vr.shape == (2, 4, N_SW)
    assert out.tau_lw_vr.shape == (2, 4, N_LW)
    # Reversed order: the model top (30 km, above the 20 km table) is the LAST level.
    assert np.all(np.asarray(out.tau_sw_vr[:, -1]) == 0.0)
    assert np.all(np.asarray(out.piz_sw_vr[:, -1]) == 1.0)
    assert np.all(np.asarray(out.cg_sw_vr[:, -1]) == 0.0)
    assert np.all(np.asarray(out.tau_lw_vr[:, -1]) == 0.0)
    assert np.all(np.asarray(out.tau_sw_vr[:, :-1]) > 0.0)
    assert np.all(np.asarray(out.tau_lw_vr[:, :-1]) > 0.0)


def test_coupler_path_reads_its_single_month_and_ignores_the_weights():
    tables = _tables(1)

    def coupler(*months_and_weights):
        return kinne.set_bc_aeropt_kinne(ZF, DZ, tables, DZ_CLIM_M, *months_and_weights, from_coupler=True)

    a, b = coupler(0, 0, 1.0, 0.0), coupler(7, 8, 0.3, 0.7)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert np.all(np.isfinite(np.asarray(a.tau_sw_vr)))


@pytest.mark.parametrize("month1, month2", [(2, 1), (0, 2), (-1, 1), (0, -1)])
def test_month_position_outside_the_table_gives_nan_not_another_month(month1, month2):
    out = _file_path(_tables(2), month1=month1, month2=month2)
    for x in out:
        assert np.all(np.isnan(np.asarray(x)))


def test_profile_tables_must_have_40_levels():
    with pytest.raises(ValueError, match="must have 40 levels"):
        _file_path(_tables(2, levels=39))


def test_gradient_is_finite_where_the_optical_depth_is_zero():
    tables = _tables(2)
    tables = tables._replace(aod_c_s=tables.aod_c_s.at[:, 0].set(0.0),
                             aod_f_s=tables.aod_f_s.at[:, 0].set(0.0))

    def total(aod_c_s):
        out = _file_path(tables._replace(aod_c_s=aod_c_s))
        return jnp.sum(out.tau_sw_vr) + jnp.sum(out.piz_sw_vr) + jnp.sum(out.cg_sw_vr)

    out = _file_path(tables)
    assert np.all(np.asarray(out.tau_sw_vr[..., 0]) == 0.0)  # the band without aerosol
    assert np.all(np.asarray(out.piz_sw_vr[..., 0]) == 1.0)
    assert np.all(np.asarray(out.cg_sw_vr[..., 0]) == 0.0)
    grad = np.asarray(jax.grad(total)(tables.aod_c_s))
    assert np.all(np.isfinite(grad))
    assert np.all(grad[:, 1:] != 0.0)
