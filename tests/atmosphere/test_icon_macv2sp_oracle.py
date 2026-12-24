"""ICON MACv2-SP simple plumes (radiation/icon_macv2sp.py) vs the compiled ICON routines.

Bank, rules and the comparison script: ``.physics-validator/icon_oracle/macv2_sp_simple_plumes``.
"""
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics.radiation import icon_macv2sp as sp

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "macv2_sp_simple_plumes"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def _load(relpath):
    spec = importlib.util.spec_from_file_location(f"macv2sp_{Path(relpath).stem}", PV / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _load("port/compare_port.py")
fx = _load("fixtures.py")


@pytest.fixture(scope="module")
def bank():
    return dict(cp.cases(PV / "banked"))


@pytest.fixture(scope="module")
def table(bank):
    return cp.parameter_table(sp, bank["synthetic"])


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True, timeout=1800)


def test_hard_form_is_bitwise_icon():
    """Every banked oracle array of the three tables; the 20 subnormal values count as zero."""
    r = _compare()
    want = ("RESULT port-vs-oracle (hard, mutant=none): 62/62 arrays, "
            "20 subnormal oracle values as zero, ALL BITWISE")
    assert r.returncode == 0 and want in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


@pytest.mark.parametrize("mutant, arrays", [
    ("f_order", r"DIFF (real|synthetic)/nwp_aod_550"),
    ("eta_zero_tie", r"DIFF synthetic/nwp_aod_550"),       # only the sign of three zeros moves
])
def test_one_changed_operation_is_detected(mutant, arrays):
    r = _compare("--mutant", mutant)
    assert r.returncode == cp.MISMATCH_EXIT and "NOT ALL BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
    assert re.search(arrays, r.stdout), r.stdout


def _host_inputs(z):
    return [jnp.asarray(z[f"in_{k}"]) for k in ("lon_rad", "lat_rad", "zf", "dz_td", "oro")]


def _optics(z):
    return [jnp.asarray(z[f"in_{k}"]) for k in ("wv1", "wv2", "bg_aod", "bg_ssa", "bg_asy")]


@pytest.mark.parametrize("name", sorted(fx.ABORTS))
def test_dates_outside_the_table_raise(name, table, bank):
    """The nine cases in which compiled ICON stops the model (banked/abort_cases.txt)."""
    entry, arg = fx.ABORTS[name]
    host, optics = _host_inputs(bank["synthetic"]), _optics(bank["synthetic"])
    call = {"nwp_time_weight": lambda: sp.nwp_set_time_weight(table, arg),
            "aes_time_weight": lambda: sp.aes_set_time_weight(table, arg),
            "nwp_add": lambda: sp.nwp_add_bc_aeropt_splumes(table, arg, *host, *optics),
            "aes_add": lambda: sp.aes_add_bc_aeropt_splumes_opt(table, arg, *host, *optics),
            "nwp_cloud_num": lambda: sp.nwp_cloud_num_scaling_factor(table, fx.FULL_DATE, arg, *host)}[entry]
    with pytest.raises(ValueError, match="(?i)time.*out of bounds"):
        call()


def test_no_plumes_up_to_1850(table, bank):
    """Both interfaces return the background itself; ICON leaves ``x_cdnc`` undefined (None)."""
    host, optics = _host_inputs(bank["synthetic"]), _optics(bank["synthetic"])
    nwp = sp.nwp_add_bc_aeropt_splumes(table, fx.NO_PLUME_DATE, *host, *optics)
    *aes, x_cdnc, f = sp.aes_add_bc_aeropt_splumes_opt(table, fx.NO_PLUME_DATE, *host, *optics)
    assert all(a is b for a, b in zip(nwp, optics[2:])) and all(a is b for a, b in zip(aes, optics[2:]))
    assert x_cdnc is None and f is None


def test_cached_geometry_factors_are_used_as_given(table, bank):
    """ICON computes f1..f4 once per block; a second call with the returned ones changes nothing,
    and factors of zero remove the plumes."""
    host, optics = _host_inputs(bank["synthetic"]), _optics(bank["synthetic"])
    *first, f = sp.aes_add_bc_aeropt_splumes_opt(table, fx.FULL_DATE, *host, *optics)
    *again, f_again = sp.aes_add_bc_aeropt_splumes_opt(table, fx.FULL_DATE, *host, *optics, f=f)
    assert f_again is f
    for a, b in zip(first, again):
        np.testing.assert_array_equal(a, b)
    none = sp.aes_add_bc_aeropt_splumes_opt(table, fx.FULL_DATE, *host, *optics,
                                            f=tuple(jnp.zeros_like(a) for a in f))
    np.testing.assert_array_equal(none[0], optics[2])
    np.testing.assert_array_equal(none[3], 1.0)
    assert float(jnp.max(first[0] - optics[2])) > 1e-3 and float(jnp.max(first[3])) > 1.01


def test_zero_longitude_offset_takes_the_western_widths(table):
    """MERGE(sig_E, sig_W, dlon > 0) at dlon = 0 exactly.  The bank does not see this side (its only
    zero offsets are plume centres, where the widths drop out), so it is checked against the
    Fortran expression evaluated by hand; T10 "width_ge" is the undetected mutant of RULES.md."""
    p, dlat = 3, 4.0
    f = sp.aes_precalc_sp_aop_profile(table, table.plume_lon[p:p + 1], table.plume_lat[p:p + 1] + dlat)
    for feature in (0, 1):
        t = {k: float(getattr(table, k)[feature, p]) for k in ("sig_lon_w", "sig_lat_w", "sig_lat_e", "theta", "ftr_weight")}
        assert t["sig_lat_w"] != t["sig_lat_e"]
        lon1, lat1 = np.sin(t["theta"]) * dlat, np.cos(t["theta"]) * dlat
        want = t["ftr_weight"] * np.exp(-0.5 * ((lon1 / t["sig_lon_w"]) ** 2 + (lat1 / t["sig_lat_w"]) ** 2))
        np.testing.assert_allclose(float(f[feature][0, p]), want, rtol=1e-13)
