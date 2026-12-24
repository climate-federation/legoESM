"""ICON 2026.10 Kinne aerosol optics (``set_bc_aeropt_kinne``): hard limit vs the compiled oracle.

Oracle: the compiled ICON routine, banked in
``.physics-validator/icon_oracle/kinne_aerosol_optics/banked`` (``RULES.md`` there).

* BITWISE: ``port/compare_port.py`` in a subprocess under the XLA flags of the bank: every
  kernel case, jitted on every date, un-jitted on the first date.
* The comparison can fail: one-site mutants of the port's source (``compare_port.MUTANTS``),
  each seen or not seen by the bank as recorded there.
* Direct, exact checks of the kernel's branches on a small column (no tolerance).

The smooth default: test_icon_kinne_aerosol_smooth.py.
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
    assert ("RESULT hard port: 9/9 kernel cases BITWISE (36/36 arrays, 195832 elements, jitted on every "
            "date and un-jitted on the first date of each case); 3 weights-only cases not compared"
            ) in r.stdout, r.stdout[-3000:]
    # ICON's unguarded 0/0 (mo_bc_aeropt_kinne.f90:663-665) is reproduced, and only there.
    assert "RESULT nan_piz0 cg_sw: BITWISE (728 elements, 368 NaN matched by position)" in r.stdout
    assert r.stdout.count("NaN matched by position") == 2  # the jitted and the un-jitted run
    assert r.stdout.count("NOT COMPARED") == len(cp.WEIGHT_CASES)


def test_a_one_site_mutant_fails_the_comparison():
    r = _compare("--mutant", "no_half")
    assert r.returncode == 4, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT mutant no_half: 0/9 kernel cases BITWISE" in r.stdout, r.stdout[-3000:]


def test_every_mutant_is_seen_or_not_seen_as_recorded():
    r = _compare("--mutants")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "UNEXPECTED" not in r.stdout
    for name, (_, _, seen) in cp.MUTANTS.items():
        assert f"RESULT mutant {name}: {'DETECTED' if seen else 'NOT DETECTED'} (" in r.stdout, name


# --- direct checks on a small column (exact; any precision) -------------------------------

HARD = kinne.IconKinneConfig(**kinne.ICON_KINNE_HARD_LIMIT)
N_SW, N_LW = 3, 2
DZ_CLIM_M = 500.0  # table top at 40 * 500 m = 20 km
# Index 0 = model top.  The top level lies above the table, the lowest in its first level.
ZF = jnp.asarray([[30000.0, 12000.0, 3000.0, 200.0], [30000.0, 12000.0, 3000.0, 200.0]])
DZ = jnp.asarray([[5000.0, 3000.0, 1000.0, 400.0], [5000.0, 3000.0, 1000.0, 400.0]])


def _tables(n_month):
    rng = np.random.RandomState(7)

    def table(low, high, n):
        return jnp.asarray(rng.uniform(low, high, (ZF.shape[0], n, n_month)))

    return kinne.IconKinneTables(
        aod_c_s=table(0.01, 0.3, N_SW), ssa_c_s=table(0.8, 0.99, N_SW), asy_c_s=table(0.6, 0.8, N_SW),
        aod_f_s=table(0.01, 0.3, N_SW), ssa_f_s=table(0.8, 0.99, N_SW), asy_f_s=table(0.6, 0.8, N_SW),
        aod_c_f=table(0.01, 0.1, N_LW), ssa_c_f=table(0.2, 0.7, N_LW),
        z_km_aer_c_mo=table(0.1, 1.0, 40), z_km_aer_f_mo=table(0.1, 1.0, 40))


def _file_path(tables, month1=0, month2=1, weight1=0.25, weight2=0.75, config=kinne.IconKinneConfig()):
    return kinne.set_bc_aeropt_kinne(ZF, DZ, tables, DZ_CLIM_M, month1, month2, weight1, weight2,
                                     from_coupler=False, config=config)


def test_hand_computed_column():
    """Every number below is exact in binary.  Lowest level first, the layers lie in climatology levels
    1, 6 and 24 and above the table; thickness * profile sums to 4096 in both modes."""
    dz = jnp.asarray([[5000.0, 2048.0, 1024.0, 512.0]])  # index 0 = model top
    coarse = np.full((1, 40, 1), 99.0)                   # 99: a level that must not be read
    fine = coarse.copy()
    coarse[0, [0, 5, 23], 0] = 2.0, 0.5, 1.25            # weights 0.25, 0.125, 0.625
    fine[0, [0, 5, 23], 0] = 1.0, 2.0, 0.75              # weights 0.125, 0.5, 0.375

    def bands(*values):
        return jnp.asarray(values)[None, :, None]

    # SW bands: coarse mode only, fine mode only, no aerosol.
    tables = kinne.IconKinneTables(
        aod_c_s=bands(0.5, 0.0, 0.0), ssa_c_s=bands(0.5, 0.5, 0.5), asy_c_s=bands(0.75, 0.75, 0.75),
        aod_f_s=bands(0.0, 2.0, 0.0), ssa_f_s=bands(0.875, 0.875, 0.875), asy_f_s=bands(0.625, 0.625, 0.625),
        aod_c_f=bands(4.0, 1.0), ssa_c_f=bands(0.5, 0.25),
        z_km_aer_c_mo=jnp.asarray(coarse), z_km_aer_f_mo=jnp.asarray(fine))
    out = kinne.set_bc_aeropt_kinne(ZF[:1], dz, tables, DZ_CLIM_M, 0, 0, 1.0, 0.0,
                                    from_coupler=False, config=HARD)
    w_c, w_f = np.array([0.25, 0.125, 0.625, 0.0]), np.array([0.125, 0.5, 0.375, 0.0])
    in_table = np.array([1.0, 1.0, 1.0, 0.0])
    zero = np.zeros(4)
    np.testing.assert_array_equal(out.tau_sw_vr[0], np.stack([0.5 * w_c, 2.0 * w_f, zero], axis=1))
    np.testing.assert_array_equal(
        out.piz_sw_vr[0], np.stack([[0.5] * 3 + [1.0], [0.875] * 3 + [1.0], [1.0] * 4], axis=1))
    np.testing.assert_array_equal(out.cg_sw_vr[0], np.stack([0.75 * in_table, 0.625 * in_table, zero], axis=1))
    np.testing.assert_array_equal(out.tau_lw_vr[0], np.stack([2.0 * w_c, 0.75 * w_c], axis=1))


def test_coupler_path_reads_its_single_month_and_ignores_the_weights():
    tables = _tables(1)

    def coupler(*months_and_weights):
        return kinne.set_bc_aeropt_kinne(ZF, DZ, tables, DZ_CLIM_M, *months_and_weights, from_coupler=True)

    one_month = _file_path(tables, month1=0, month2=0, weight1=1.0, weight2=0.0)
    for got in (coupler(0, 0, 1.0, 0.0), coupler(7, 8, 0.3, 0.9)):
        for x, y in zip(got, one_month, strict=True):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


@pytest.mark.parametrize("config", [HARD, kinne.IconKinneConfig()], ids=["hard", "default"])
@pytest.mark.parametrize("month1, month2", [(2, 1), (0, 2), (-1, 1), (0, -1)])
def test_month_position_outside_the_table_gives_nan_not_another_month(month1, month2, config):
    out = _file_path(_tables(2), month1=month1, month2=month2, config=config)
    for x in out:
        assert np.all(np.isnan(np.asarray(x)))


@pytest.mark.parametrize("name", ["z_km_aer_c_mo", "z_km_aer_f_mo"])
def test_profile_tables_must_have_40_levels(name):
    tables = _tables(2)
    with pytest.raises(ValueError, match=f"{name} must have 40 levels"):
        _file_path(tables._replace(**{name: getattr(tables, name)[:, :39]}))


@pytest.mark.parametrize("config", [HARD, kinne.IconKinneConfig()], ids=["hard", "default"])
def test_gradient_is_finite_where_the_optical_depth_is_zero(config):
    tables = _tables(2)
    tables = tables._replace(aod_c_s=tables.aod_c_s.at[:, 0].set(0.0),
                             aod_f_s=tables.aod_f_s.at[:, 0].set(0.0))

    def total(aod_c_s):
        out = _file_path(tables._replace(aod_c_s=aod_c_s), config=config)
        return jnp.sum(out.tau_sw_vr) + jnp.sum(out.piz_sw_vr) + jnp.sum(out.cg_sw_vr)

    out = _file_path(tables, config=config)
    assert np.all(np.asarray(out.tau_sw_vr[..., 0]) == 0.0)  # the band without aerosol
    assert np.all(np.asarray(out.piz_sw_vr[..., 0]) == 1.0)
    assert np.all(np.asarray(out.cg_sw_vr[..., 0]) == 0.0)
    grad = np.asarray(jax.grad(total)(tables.aod_c_s))
    assert np.all(np.isfinite(grad))
    assert np.all(grad[:, 1:] != 0.0)
