"""ICON 2026.10 hail growth model HAILCAST (hard form) against the compiled-ICON fixtures and traces.

Fixtures, translation rules, votes and evidence: ``.physics-validator/icon_oracle/nwp_hailcast/RULES.md``.  The bitwise runs are
subprocesses with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``, x64 and glibc's ``exp``, ``log``,
``log10``, ``pow`` and ``sin``.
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
from legoesm.atmosphere.physics.microphysics import icon_hailcast as hc
from legoesm.atmosphere.physics.microphysics.icon_hail_radar_diagnostics import (
    ICON_HAIL_RADAR_HARD_LIMIT,
    IconHailRadarConfig,
    icon_compute_hail_statistics,
)

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_hailcast"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"

_spec = importlib.util.spec_from_file_location("nwp_hailcast_compare_port", PV / "port" / "compare_port.py")
port = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(port)


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


def _bank(case):
    with np.load(PV / "banked" / "fixtures" / f"{case}.npz") as z:
        return ({k[3:]: z[k] for k in z.files if k.startswith("in_")}, {k[4:]: z[k] for k in z.files if k.startswith("out_")})


@pytest.mark.parametrize("cases, arrays", [
    (tuple(port.OR.KERNELS), 46),                 # 23 results, eager and under jit
    (("storm",), 42), (("regime",), 42), (("levels65",), 42),      # diameters with two thresholds, 40 traced quantities
], ids=["routines", "storm", "regime", "levels65"])
def test_icon_hailcast_hard_form_bitwise(cases, arrays):
    r = _compare("--cases", *cases)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert f"{len(cases)} cases, {arrays} arrays, {arrays} BITWISE, 0 differ" in r.stdout, r.stdout[-2000:]


def test_icon_hailcast_one_site_mutants_fail():
    r = _compare("--mutants")
    assert r.returncode == port.MISMATCH_EXIT, r.stdout[-4000:] + r.stderr[-4000:]
    assert "RESULT mutants: 27 of 27 noticed" in r.stdout, r.stdout[-2000:]


def test_embryo_without_a_start_level_gives_no_hail():
    """Case ``undefined`` (ICON reads unset variables there): no level with the embryo's temperature gives no hail and keeps the
    stored diameter; a level that has exactly the temperature starts the embryo there (votes H4 and H13)."""
    a, _ = _bank("undefined")
    a["dhail"] = a["dhail"] + 1.0e-3
    d, _, first, _ = port.flight(a)
    d, starts = np.asarray(d), np.asarray(first.time) < hc._T_END
    missing = {(0, 1), (0, 2), *((1, h) for h in range(1, 6))}
    at_level = {(c, h) for c, h in port.OR.FX.UNSET if (c, h) not in missing}
    assert {(int(c), int(h) + 1) for c, h in zip(*np.where(~starts), strict=True)} == missing
    for c, h in missing:
        assert d[c, h - 1] == a["dhail"][c, h - 1]
    assert at_level == set(port.OR.FX.MOVES)
    for c, h in at_level:
        k = int(np.flatnonzero(a["temp"][c] == hc._EMBRYO_T[h - 1])[0])
        assert (int(first.lev[c, h - 1]), float(first.frac[c, h - 1]), float(first.p[c, h - 1])) == (k, 0.0, a["pres"][c, k])
        assert d[c, h - 1] > 1.0


def test_crossing_that_rounding_hides_starts_at_the_nearest_level():
    """265.155 K lies between the lower two levels, but the interpolated pressure rounds to that of the middle level and ICON's
    second test fails; the stone starts at the middle level (vote B2).  260.155 K is an ordinary crossing above it."""
    row = [jnp.asarray([x]) for x in ([250.0, np.nextafter(hc._EMBRYO_T[0], 0.0), 300.0], [49000.0, 50000.0, 50100.0], [7000.0, 6000.0, 5000.0])]
    temp, pres, height = row
    share = (temp[0, 2] - hc._EMBRYO_T[0]) / (temp[0, 2] - temp[0, 1])
    assert (1.0 - share) * pres[0, 2] + share * pres[0, 1] <= pres[0, 1]          # what ICON rejects
    same = jnp.ones((1, 3))
    c = hc._Column(temp, pres, same, same, same, height, same, same, jnp.asarray([[2]]), height[:, 2:], same, jnp.asarray([[1000.0]]))
    first = hc._start(c, jnp.zeros((1, 1)), jnp.asarray([[True]]))
    assert (np.asarray(first.time) == 0.0).all()
    assert first.lev.tolist() == [[1, 1, 1, 1, 1]] and first.p[0, :2].tolist() == [50000.0, 50000.0] and first.z[0, :2].tolist() == [6000.0, 6000.0]
    assert first.frac[0, 0] == 0.0 and 0.0 < first.frac[0, 2] < 1.0


def test_start_has_finite_slopes_beside_two_equal_pressures():
    """No level has an embryo's temperature and the two lowest pressures are equal: the pair is not used, its slope is no NaN."""
    temp, height, same = jnp.asarray([[280.0, 290.0, 300.0]]), jnp.asarray([[7000.0, 6000.0, 5000.0]]), jnp.ones((1, 3))

    def start(pres):
        c = hc._Column(temp, pres, same, same, same, height, same, same, jnp.asarray([[2]]), height[:, 2:], same, jnp.asarray([[1000.0]]))
        first = hc._start(c, jnp.zeros((1, 1)), jnp.asarray([[True]]))
        return jnp.sum(first.z + first.p + first.time)

    assert np.isfinite(jax.grad(start)(jnp.asarray([[49000.0, 50000.0, 50000.0]]))).all()


def test_start_at_a_level_is_the_limit_of_the_columns_around_it():
    """The start height is continuous where a level passes through the embryo's temperature."""
    a, _ = _bank("undefined")
    k = int(np.flatnonzero(a["temp"][2] == hc._EMBRYO_T[0])[0])
    rows = {f: np.repeat(v[2:3], 3, axis=0) for f, v in a.items()}
    rows["temp"][:, k] += [-1.0e-7, 0.0, 1.0e-7]
    _, _, first, _ = port.flight(rows)
    z = np.asarray(first.z[:, 0])
    assert (np.asarray(first.time[:, 0]) == 0.0).all()
    assert z[0] < z[1] < z[2]                             # a warmer level: the embryo's temperature is higher up
    np.testing.assert_allclose(z, z[1], rtol=0.0, atol=1.0e-4)


def test_module_as_shipped_feeds_the_hail_statistics():
    """With XLA's own functions the diameters are within 1e-12 of ICON's (measured: 4e-14), and they have the shape, the embryo
    axis and the unit that the merged ``icon_compute_hail_statistics`` takes."""
    a, ref = _bank("levels65")
    d = hc.icon_hailcast(**port.arguments(a), config=port.HARD)
    np.testing.assert_allclose(d, ref["dhail"], rtol=1.0e-12)
    d = np.asarray(d)
    largest, mean, deviation = icon_compute_hail_statistics(jnp.asarray(d), IconHailRadarConfig(**ICON_HAIL_RADAR_HARD_LIMIT))
    np.testing.assert_allclose(largest, d.max(axis=1), rtol=0.0)
    np.testing.assert_allclose(mean, d.mean(axis=1), rtol=1.0e-12)
    np.testing.assert_allclose(deviation, d.std(axis=1, ddof=1), rtol=1.0e-12)
    assert 1.0 < float(jnp.max(largest)) < 254.0          # millimetres
