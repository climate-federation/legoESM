"""ICON 2026.10 mean sea level pressure kernels against the compiled-ICON fixtures.

Fixtures, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_pmsl/RULES.md``.
The bitwise runs are subprocesses with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'``, x64 and glibc ``exp`` / ``log``.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics import icon_pmsl as pm

from legoesm import constants

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_pmsl"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
N_CASES, N_ARRAYS = 6, 60          # five pressures per case, each eager and under jit

_spec = importlib.util.spec_from_file_location("pmsl_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


def test_icon_pmsl_hard_form_bitwise():
    r = _compare()
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert f"{N_CASES} cases, {N_ARRAYS} arrays, {N_ARRAYS} BITWISE, 0 differ" in r.stdout, r.stdout[-2000:]


# one changed operation -> the pressures that must stop being bitwise; no other pressure may move
MUTANT_WITNESS = {
    "gme_order": {"pmsl_gme"},
    "ifs_order": {"pmsl_ifs"},
    "ifs_sign": {"pmsl_ifs"},
    "sai_reach_tie": {"pmsl_sai"},
    "gradient_tie": {"pmsl_ifs", "pmsl_ifs_corr", "pmsl_dwd", "pmsl_sai"},
    "sai_clamp_operands": {"pmsl_sai"},
}


@pytest.mark.parametrize("site", sorted(MUTANT_WITNESS))
def test_icon_pmsl_one_site_mutant_fails(site):
    r = _compare("--mutant", site)
    assert r.returncode == cp.MISMATCH_EXIT, r.stdout[-4000:] + r.stderr[-4000:]
    moved = {line.split("/")[1].split()[0] for line in r.stdout.splitlines() if ": DIFF" in line}
    assert moved == MUTANT_WITNESS[site], r.stdout[-4000:]


def test_icon_pmsl_levels_bitwise():
    """prepare_extrap, prepare_extrap_ifspp, start_idx_diff_threshold, and the pressures of the icon_* cases
    from the port's own levels."""
    r = _compare("--levels")
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert "5 cases, 122 arrays, 122 BITWISE, 0 differ" in r.stdout, r.stdout[-2000:]


IFS, DWD = {"kextrap_ifs", "wfac_extrap_ifs"}, {"kextrap_dwd", "wfac_extrap_dwd"}
SAI = {"kpbl1", "wfacpbl1", "kpbl2", "wfacpbl2"}
# as MUTANT_WITNESS.  bracket_lower_tie: where a lower pair follows, the last one wins under either sign, so only the
# column whose level lies on the target with the next one above it tells them apart.  ramp_order: the last bit of
# the start height (150 m at most) is lost in the sum with a surface height above 1500 m.  The terrain limits 1500
# and 2000 m have no control: the ramp gives the same height there, bit for bit
LEVEL_MUTANT_WITNESS = {
    "bracket_upper_tie": IFS | DWD | SAI,
    "bracket_lower_tie": IFS,
    "bracket_first": IFS | SAI,
    "bracket_fallback": IFS | DWD,
    "ramp_order": {"zextrap_dwd"},
    "scan_tie": {"start"},
    "scan_never": {"start"},
}


@pytest.mark.parametrize("site", sorted(LEVEL_MUTANT_WITNESS))
def test_icon_pmsl_levels_one_site_mutant_fails(site):
    r = _compare("--levels", "--mutant", site)
    assert r.returncode == cp.MISMATCH_EXIT, r.stdout[-4000:] + r.stderr[-4000:]
    moved = {line.split("/")[1].split()[0] for line in r.stdout.splitlines() if ": DIFF" in line}
    assert {k for k in moved if not k.startswith("pmsl")} == LEVEL_MUTANT_WITNESS[site], r.stdout[-4000:]


@pytest.mark.parametrize("z, weights", [([800.0, 300.0, 0.0], (0.4, np.nan)),
                                        ([9000.0, 800.0, np.nan, 300.0, 0.0], (np.nan, 200.0 / 8200.0))])
def test_column_without_a_level_pair_is_nan(z, weights):
    """ICON stops the run (finish, mo_nh_vert_interp.f90:1133-1136); the port marks the weight and the pressure,
    whichever of the two heights is missing, and leaves the other weight alone.  The lowest pair, which the index
    falls back to, is finite in both columns: the NaN is the mark, not the data."""
    levels = pm.icon_pmsl_sai_levels(jnp.array(z))
    np.testing.assert_array_equal([levels[1], levels[3]], weights)
    t = jnp.full(len(z), 280.0)
    for cfg in (pm.IconPmslConfig(), pm.IconPmslConfig(**pm.ICON_PMSL_HARD_LIMIT)):
        assert np.isnan(pm.icon_pmsl_sai(9.5e4, t, 0.0, *levels, cfg))


def test_sea_level_terrain_returns_the_surface_pressure():
    """Exactly, except method 3 at the hard limit: ICON divides the unlimited minus the limited temperature by
    MAX(1e-4, |z|), which leaves 1.4e-8 of the pressure at 240 K and 1.1e-8 at 300 K."""
    t = jnp.array([240.0, 280.0, 300.0])
    p = jnp.full(3, 1.0e5)
    z = jnp.zeros(3)
    k, w = jnp.zeros(3, dtype=int), jnp.ones(3)
    hard = pm.IconPmslConfig(**pm.ICON_PMSL_HARD_LIMIT)
    for cfg in (pm.IconPmslConfig(), hard):
        np.testing.assert_array_equal(pm.icon_pmsl_gme(0.99 * p, p, t, z, cfg), p)
        for method in cp.METHODS.values():
            got = pm.icon_pmsl_ifs(p, jnp.stack([t, t], axis=-1), z, k, w, z, method, cfg)
            np.testing.assert_allclose(got, p, rtol=2e-8 if method == pm.ICON_PMSL_IFS and cfg is hard else 0.0)


def test_constant_lapse_column_is_the_analytic_reduction():
    """Surface 280 K at 500 m with ICON's own lapse rate: no limit acts, so the IFS kernel is
    p (T_msl / T_sfc)**(g / (R 6.5 K/km)) and the GME series agrees with it to its truncation."""
    z, t, p, lapse = 500.0, 280.0, 9.5e4, -constants.dtdz_standardatm_icon
    exact = p * (1.0 + lapse * z / t) ** (constants.g_icon / (constants.R_d_icon * lapse))
    one = jnp.ones(1)
    for method in cp.METHODS.values():
        ifs = pm.icon_pmsl_ifs(p * one, t * jnp.ones((1, 2)), z * one, jnp.zeros(1, dtype=int), one, 0.0 * one, method)
        np.testing.assert_allclose(ifs, exact, rtol=1e-13)
    np.testing.assert_allclose(pm.icon_pmsl_gme(p * one, p * one, t * one, z * one), exact, rtol=1e-7)
    assert exact > p


def test_method_numbers_are_icons():
    """mo_impl_constants.f90:524-527; the comparison passes the numbers, callers the names."""
    assert (pm.ICON_PMSL_IFS, pm.ICON_PMSL_IFS_CORR, pm.ICON_PMSL_DWD) == (3, 4, 5)


def test_one_column_without_batch_axis():
    """Scalar column values and Python integer levels give the batched answer."""
    temp, w = [268.0, 275.0, 280.0], 0.4
    one = pm.icon_pmsl_ifs(9.5e4, jnp.array(temp), 500.0, 1, w, 150.0, 3)
    many = pm.icon_pmsl_ifs(*(jnp.array([x]) for x in (9.5e4, temp, 500.0, 1, w, 150.0)), 3)
    assert one.shape == () and one > 9.5e4
    np.testing.assert_allclose(one, many[0], rtol=1e-14)
    one = pm.icon_pmsl_sai(9.4e4, jnp.array(temp), 520.0, 1, w, 0, w)
    many = pm.icon_pmsl_sai(*(jnp.array([x]) for x in (9.4e4, temp, 520.0, 1, w, 0, w)))
    assert one.shape == () and one > 9.4e4
    np.testing.assert_allclose(one, many[0], rtol=1e-14)


def test_unknown_method_and_unusable_settings_raise():
    a = jnp.ones(1)
    k = jnp.zeros(1, dtype=int)
    for method in (1, 2, 6):
        with pytest.raises(ValueError, match="method must be"):
            pm.icon_pmsl_ifs(a, jnp.ones((1, 2)), a, k, a, a, method)
        with pytest.raises(ValueError, match="method must be"):
            pm.icon_pmsl_ifs_levels(jnp.ones((1, 2)), a, method)
    for bad in (dict(zpbl1_m=0.0), dict(zpbl2_m=500.0), dict(extrapol_dist_m=0.0)):
        with pytest.raises(ValueError, match="zpbl1_m"):
            pm.icon_pmsl_sai(a, jnp.ones((1, 2)), a, k, a, k, a, pm.IconPmslConfig(**bad))
        with pytest.raises(ValueError, match="zpbl1_m"):
            pm.icon_pmsl_sai_levels(jnp.ones((1, 2)), pm.IconPmslConfig(**bad))
