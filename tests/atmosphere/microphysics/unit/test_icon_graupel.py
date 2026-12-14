"""ICON graupel hard-form port vs the compiled ICON oracle (gfortran -O0).

Fixtures: ``.physics-validator/icon_oracle/graupel_1mom/banked/fixtures``
(inputs before / outputs after the oracle call, banked by job 11729941).
Bitwise needs glibc ``exp`` and no FMA contraction, so that comparison runs in a
subprocess with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``
(no FMA, no quotient reassociation) and the ``_exp`` hook
swapped for glibc exp (``port/compare_port.py --libm-exp``); see the module
docstring of ``icon_graupel`` for the default-path gap.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import icon_graupel as ig

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "graupel_1mom"
FIX = PV / "banked" / "fixtures"
COEF_NAMES = ["ccsrim", "ccsagg", "ccsdep", "ccsvel", "ccsvxp", "ccslam", "ccslxp", "ccswxp",
              "ccsaxp", "ccsdxp", "ccshi1", "ccdvtp", "ccidep", "zconst", "zcev0", "zbev0",
              "zcevxp", "zbevxp", "zvzxp", "zvz0r0", "zn0r", "zar", "zceff_min", "v0snow", "zcsg",
              "zvz0i", "icesedi_exp", "rain_n0_factor", "mu_rain", "zxiconv", "ageo_snow",
              "lvariable_rain_n0", "c1es", "c3les", "c3ies", "c4les", "c4ies"]  # oracle.py order
META = json.loads((FIX / "meta.json").read_text())
GRAUPEL_CASES = [n for n, m in META.items() if "init" in m]


def _config(init):
    return ig.IconGraupelConfig(**{k: init[k] for k in (
        "tune_zceff_min", "tune_v0snow", "tune_zcsg", "tune_zvz0i", "tune_mu_rain",
        "tune_icesedi_exp", "tune_rain_n0_factor")},
        lvariable_rain_n0=bool(init["lvariable_rain_n0"]), itype_satpres=int(init["itype_satpres"]))


@pytest.mark.parametrize("case", GRAUPEL_CASES)
def test_coefficients_bitwise_vs_oracle(case):
    c = ig.icon_graupel_coefficients(_config(META[case]["init"]))
    banked = np.load(FIX / f"{case}.npz")["coefs"]
    bad = [n for i, n in enumerate(COEF_NAMES)
           if n not in ("zxiconv", "lvariable_rain_n0") and np.float64(c[n]).tobytes() != banked[i].tobytes()]
    assert banked[COEF_NAMES.index("lvariable_rain_n0")] == float(bool(META[case]["init"]["lvariable_rain_n0"]))
    assert not bad, f"{case}: coefficients not bitwise equal to the oracle: {bad}"


def test_unknown_itype_satpres_raises():
    with pytest.raises(ValueError, match="Unknown itype_satpres"):
        ig.icon_graupel_coefficients(ig.IconGraupelConfig(itype_satpres=3))


def _base_call(iv_start, iv_end, k_start, lvariable_rain_n0=False, coefs=None):
    z = np.load(FIX / "base.npz")
    fields = ig.IconGraupelFields(**{k: jnp.asarray(z[f"in_{k}"]) for k in ig.IconGraupelFields._fields})
    coefs = coefs or ig.icon_graupel_coefficients(ig.IconGraupelConfig())
    out = ig.icon_graupel(fields, coefs, zdt=30.0, qi0=0.0, qc0=0.0, iv_start=iv_start, iv_end=iv_end,
                          k_start=k_start, use3dcdnc=False, l_cv=True, ldass_lhn=False, ldiag_ttend=True,
                          ldiag_qtend=True, ithermo_water=1, lvariable_rain_n0=lvariable_rain_n0,
                          widths=ig.ICON_GRAUPEL_HARD_LIMIT)
    return fields, out


@pytest.mark.parametrize("bounds", [(0, 301, 0), (-1, 300, 0), (301, 301, 0), (0, 300, 13)])
def test_out_of_range_bounds_raise(bounds):
    with pytest.raises(ValueError, match="bounds"):
        _base_call(*bounds)


@pytest.mark.parametrize("bounds", [(5, 5, 0), (6, 5, 0), (0, 300, 12)])
def test_empty_range_is_a_no_op(bounds):
    """ICON's loops run zero times for ivstart > ivend or kstart > ke: every
    array is returned unchanged (compiled oracle: job 11736446, codex_C6)."""
    fields, out = _base_call(*bounds)
    for k in ig.IconGraupelFields._fields:
        assert np.array_equal(np.asarray(getattr(out, k)), np.asarray(getattr(fields, k))), k


def test_rain_n0_flag_mismatch_raises():
    coefs = ig.icon_graupel_coefficients(ig.IconGraupelConfig(lvariable_rain_n0=True))
    with pytest.raises(ValueError, match="lvariable_rain_n0"):
        _base_call(0, 300, 0, lvariable_rain_n0=False, coefs=coefs)
    coefs = ig.icon_graupel_coefficients(ig.IconGraupelConfig(lvariable_rain_n0=False))
    with pytest.raises(ValueError, match="lvariable_rain_n0"):
        _base_call(0, 300, 0, lvariable_rain_n0=True, coefs=coefs)


def test_gfortran_minmax_rule():
    """R2: gfortran 8 MAX/MIN keep the first operand on ties (signed zeros) and
    skip a NaN first operand."""
    import jax.numpy as jnp
    nz = jnp.asarray(-0.0)
    assert np.signbit(ig._fmax(0.0, nz)) == np.False_
    assert np.signbit(ig._fmax(nz, 0.0)) == np.True_
    assert np.signbit(ig._fmin(nz, 0.0)) == np.True_
    assert float(ig._fmax(jnp.nan, 1.0)) == 1.0 and float(ig._fmax(1.0, jnp.nan)) == 1.0
    assert float(ig._fmin(jnp.nan, 1.0)) == 1.0 and float(ig._fmin(1.0, jnp.nan)) == 1.0


def test_icon_graupel_oracle_bitwise():
    """All 13 banked synthetic variants, every OUT/INOUT array + coefficients,
    bitwise (glibc exp hook, SSE4_2 ISA cap, algsimp off, x64)."""
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp", JAX_ENABLE_X64="1",
               JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm-exp"],
                       capture_output=True, text=True, env=env, timeout=1800)
    n = len([c for c in GRAUPEL_CASES if c != "icon_input_graupel_2"])
    line = f"RESULT port-vs-oracle ({n} graupel fixtures, libm_exp=True): ALL BITWISE"
    assert r.returncode == 0 and line in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]
