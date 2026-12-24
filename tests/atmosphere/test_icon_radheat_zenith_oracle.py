"""ICON 2026.10 ``radheat`` and solar-zenith kernels against the compiled-ICON fixtures.

Hard form only (stage B of the port): bitwise on every banked case, and the controls that
show the comparison can fail.  The fixtures and the rules are in
``.physics-validator/icon_oracle/nwp_radheat_zenith`` (RULES.md).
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
from legoesm.atmosphere.physics.radiation import icon_radheat as rh
from legoesm.atmosphere.physics.radiation import icon_zenith as iz

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_radheat_zenith"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
# 14 radheat cases + 18 zenith call sequences (84 calls); the counts are those of compare_port.py
# (194 radheat, 56 + 176 zenith arrays; job 11922887); 276 = 5 constants x 32 cases + 2 x 32 + 52 calls
HARD_RESULT = ("RESULT port-vs-oracle (hard, libm=True, mutant=None): 32 cases, 426 arrays compared, "
               "426 BITWISE, 0 differ; 101 fields ICON does not write are None in the port; "
               "22 per-tile arrays NOT COMPARED (not ported); 276 constant and time-helper checks equal")


_spec = importlib.util.spec_from_file_location("radheat_zenith_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


def test_icon_radheat_zenith_hard_form_bitwise():
    result = _compare()
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert HARD_RESULT in result.stdout, result.stdout[-2000:]


# one changed operation of the port (a rounding-class change: same formula, other operation order)
# -> number of arrays that stop being bitwise, and some of them (jobs 11922888-11922890)
MUTANT_ARRAYS = {
    "heating": (14, ("rh_tiles/pdtdtradsw", "rh_minimal/pdtdtradsw", "rh_no_nh_corr_false/pdtdtradsw")),
    "hour_angle_steps": (12, ("steps_izenith4_day[0]/zsmu0", "steps_izenith4_newyear[1]/zsmu0")),
    "hour_angle_heat": (10, ("heat_izenith4[0]/zsmu0", "heat_izenith4_slope3[0]/cosmu0_slp")),
}


@pytest.mark.parametrize("mutant", sorted(MUTANT_ARRAYS))
def test_icon_radheat_zenith_one_site_mutant_fails(mutant):
    result = _compare("--mutant", mutant)
    assert result.returncode == 4, result.stdout[-4000:] + result.stderr[-4000:]
    n_diff, tags = MUTANT_ARRAYS[mutant]
    assert f"426 arrays compared, {426 - n_diff} BITWISE, {n_diff} differ" in result.stdout, result.stdout[-2000:]
    for tag in tags:
        assert f"{tag}: DIFF" in result.stdout, tag
    other = {"heating": "steps_", "hour_angle_steps": "rh_", "hour_angle_heat": "steps_"}[mutant]
    assert not [line for line in result.stdout.splitlines() if line.startswith(other) and ": DIFF" in line]


@pytest.mark.parametrize("ratio, nsteps", [(2.5, 3), (0.5, 1), (1.5, 2), (2.4999999999999996, 2), (5.0, 5),
                                           (0.49999999999999994, 0)])
def test_icon_zenith_substeps_rounds_half_away_from_zero(ratio, nsteps):
    assert iz.icon_zenith_substeps(ratio, 1.0) == nsteps


def test_icon_zenith_substep_times_are_interval_midpoints():
    assert iz.icon_zenith_substep_times(100.0, 360.0, 3) == [280.0, 640.0, 1000.0]


def test_icon_kernels_raise_on_unknown_selection_and_missing_input():
    lat = jnp.zeros(3)
    base = dict(cosmu0_dark=-1e-9, tsi_radt=1361.0, with_zsct=True, carry=iz.icon_zenith_steps_carry())
    with pytest.raises(ValueError, match="izenith must be one of"):
        iz.icon_cos_zenith_interval(lat, lat, izenith=7, **base)
    with pytest.raises(ValueError, match="izenith=4 needs"):
        iz.icon_cos_zenith_interval(lat, lat, izenith=4, **base)
    heat = dict(tsi_radt=1361.0, with_zsct=True, carry=iz.icon_zenith_heat_carry())
    with pytest.raises(ValueError, match="islope_rad must be one of"):
        iz.icon_cos_zenith_heat(lat, lat, izenith=0, islope_rad=4, **heat)
    col, half = jnp.ones((3, 2)), jnp.ones((3, 3))
    with pytest.raises(ValueError, match="islope_rad must be 0, 1, 2 or 3"):
        rh.icon_radheat(col, col, lat, half, half, c_dry=717.6, c_vapor=1407.95, nh_corr=False, islope_rad=-1)
    with pytest.raises(ValueError, match="needs .*emissivity"):
        rh.icon_radheat(col, col, lat, half, half, c_dry=717.6, c_vapor=1407.95, nh_corr=True, islope_rad=0)


def test_icon_radheat_without_nh_corr_returns_no_longwave():
    """Hazard H1: ICON leaves the longwave outputs undefined without ``opt_nh_corr``."""
    z = np.load(PV / "banked" / "rh_no_nh_corr_false.npz")
    out = rh.icon_radheat(*(jnp.asarray(z[f"in_{k}"]) for k in ("pmair", "pqv", "pi0", "ptrmsw", "pflxlw")),
                          c_dry=float(z["set_pcd"]), c_vapor=float(z["set_pcv"]), nh_corr=False, islope_rad=0)
    assert out.dT_dt_lw is None and out.lw_net_sfc is None and out.lw_net_toa is None and out.lw_up_sfc is None
    assert out.dT_dt_sw.shape == z["out_pdtdtradsw"].shape


def test_icon_radheat_slope_outputs_without_nh_corr():
    """ICON writes the slope-corrected net shortwave outside the ``opt_nh_corr`` block
    (:2251-2259) with the factors preset to 1 (:1957-1961).  No fixture has this combination
    (RULES.md UNCOVERED): read off the source."""
    z = np.load(PV / "banked" / "rh_no_nh_corr_false.npz")
    args = [jnp.asarray(z[f"in_{k}"]) for k in ("pmair", "pqv", "pi0", "ptrmsw", "pflxlw")]
    out = rh.icon_radheat(*args, c_dry=float(z["set_pcd"]), c_vapor=float(z["set_pcv"]), nh_corr=False, islope_rad=3)
    for field in (out.sw_net_sfc_os, out.sw_net_sfc_tan_os):
        np.testing.assert_array_equal(field, z["out_pflxsfcsw"])
    assert out.sw_up_sfc_os is None and out.sw_up_sfc_tan_os is None and out.sw_par_sfc_tan_os is None


def test_compare_report_rejects_wrong_shapes_and_unexpected_bank_values(capsys):
    """The comparison may not call an array equal, or unwritten, without looking at the whole of it."""
    icon, unwritten = np.arange(8.0).reshape(4, 2), np.full(4, np.nan)
    good = cp.Report()
    good.array("same", icon, icon.copy(), slice(1, 3))
    good.none("prefill", None, "not written", unwritten)
    assert (good.n, good.bad, good.unwritten, good.schema) == (1, 0, 1, 0)
    for wrong in (np.pad(icon, ((0, 0), (0, 1))), np.pad(icon, ((0, 1), (0, 0))), icon.astype(np.float32)):
        rep = cp.Report()
        rep.array("wrong", icon, wrong, slice(1, 3))
        assert rep.schema == 1
    rep = cp.Report()
    rep.none("value", None, "not written", np.where(np.arange(4) == 2, 5.0, unwritten))
    assert rep.schema == 1 and rep.unwritten == 0
    capsys.readouterr()
