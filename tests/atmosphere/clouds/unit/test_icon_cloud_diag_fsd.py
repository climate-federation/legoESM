"""ICON NWP cloud_diag and calculate_fsd_mod port vs the compiled oracle (hard form).

Fixtures: ``.physics-validator/icon_oracle/nwp_cloud_diag_fsd/banked`` (inputs before /
outputs after the oracle call; coverage, UNCOVERED list and rules in RULES.md).  The
comparison is a subprocess with the exact-arithmetic XLA flags.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.clouds import icon_cloud_diag_fsd as port  # noqa: E402

PV = Path(__file__).resolve().parents[4] / ".physics-validator" / "icon_oracle" / "nwp_cloud_diag_fsd"
META = json.loads((PV / "banked" / "meta.json").read_text())


@pytest.mark.parametrize("args,verdict", [(["--libm"], "BITWISE"), (["--tol", "1e-12"], "WITHIN 1e-12")])
def test_oracle(args, verdict):
    """Every banked call, every OUT / INOUT array at the hard limit: bitwise with glibc's exp / pow,
    and within 1e-12 of the array's largest value with JAX's own (measured: 5e-14 at most)."""
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), *args],
                       capture_output=True, text=True, env=env, timeout=1800)
    n = sum({"cloud_diag": 2, "calculate_fsd_mod": 1}[m["kind"]] for m in META.values())
    line = f"RESULT port-vs-oracle (hard, libm={'--libm' in args}): {n} arrays, 0 subnormal-only cells, ALL {verdict}"
    assert r.returncode == 0 and line in r.stdout, r.stdout[-4000:] + r.stderr[-4000:]


def test_fixtures_reach_every_option():
    cd = [m["opts"] for m in META.values() if m["kind"] == "cloud_diag"]
    fsd = [m["opts"] for m in META.values() if m["kind"] == "calculate_fsd_mod"]
    assert {o["itype_wcld"] for o in cd} == {1, 2} == {o["itype_satpres"] for o in cd}
    for key, opts in (("clc_diag", cd), ("q_crit", cd), ("iks", cd), ("lcalculate_ice_fsd", fsd),
                      ("fsd_background", fsd), ("fsd_gridlen", fsd), ("kstart", fsd)):
        assert len({o[key] for o in opts}) > 1, key


@pytest.mark.parametrize("bad", [dict(itype_wcld=0), dict(itype_wcld=3), dict(itype_satpres=3), dict(clc_diag=0.0),
                                 dict(clc_diag=1.1),
                                 dict(q_crit=0.0), dict(itype_wcld=1, clc_diag=1.0),
                                 dict(itype_wcld=1, clc_diag=0.99999999), dict(q_crit=float("nan"))])
def test_cloud_diag_config_raises(bad):
    with pytest.raises(ValueError, match=list(bad)[-1]):
        port.icon_cloud_diag_constants(port.IconCloudDiagConfig(**bad))


def test_fsd_config_raises():
    with pytest.raises(ValueError, match="fsd_gridlen"):
        port.icon_fsd_constants(port.IconFsdConfig(fsd_gridlen=0.0))
    with pytest.raises(ValueError, match="zcldlim"):
        port.icon_fsd_constants(port.IconFsdConfig(zcldlim=-1e-8))
    with pytest.raises(ValueError, match="k_start"):
        _fsd(HARD, k_start=-1)


def _fsd(cfg, k_start=0, **over):
    one = jnp.ones((1, 3))
    a = dict(deltaz=300.0 * one, qv=5e-3 * one, qi=1e-5 * one, cc_tot=0.5 * one, qv_tot=5e-3 * one,
             qc_tot=1e-4 * one, qi_tot=2e-5 * one, qx_conv=3e-5 * one, stratocumulus=jnp.zeros(1, bool))
    return np.asarray(port.icon_fsd(**{**a, **over}, consts=port.icon_fsd_constants(cfg), cfg=cfg, k_start=k_start))[0]


HARD = port.IconFsdConfig(**port.ICON_FSD_HARD_LIMIT)


def test_fsd_levels_above_k_start_keep_the_unclipped_background():
    out = _fsd(HARD._replace(fsd_background=4.0), k_start=1)
    assert out[0] == 4.0 and np.all((out[1:] >= 0.1) & (out[1:] <= 3.575))
    assert np.all(_fsd(HARD._replace(fsd_background=4.0), k_start=3) == 4.0)     # below the last level: ICON's empty loops


def test_fsd_condensate_thresholds_are_strict():
    """``> zcldlim`` (mo_fsd.f90:185, :215): at the threshold itself a phase does not count.
    No banked cell shows it (RULES.md, UNCOVERED 5), so this pins the port to the source."""
    lim, one = HARD.zcldlim, jnp.ones((1, 3))
    for tie, other in (("qc_tot", "qi_tot"), ("qi_tot", "qc_tot")):
        at = _fsd(HARD, **{tie: lim * one, other: 1e-7 * one, "qx_conv": 0.0 * one})
        above = _fsd(HARD, **{tie: np.nextafter(lim, 1.0) * one, other: 1e-7 * one, "qx_conv": 0.0 * one})
        assert np.all(np.abs(above - at) > 1e-3), tie


def test_cloud_diag_at_and_above_saturation():
    """Exact saturation gives ``clc_diag`` cover; far above it all excess water condenses,
    reduced by the latent-heat factor, and the liquid keeps T - (L/cp) q_l on the
    linearised saturation curve: qt - ql = qs(tl) + dqs/dT (L/cp) ql."""
    cfg = port.IconCloudDiagConfig(**port.ICON_CLOUD_DIAG_HARD_LIMIT)
    c = port.icon_cloud_diag_constants(cfg)
    one = jnp.ones((1, 1))
    qs = port.icon_aes_specific_humidity(port.tetens_vapor_pressure(
        jnp.exp, c["c1es"], c["c3les"], c["c4les"], c["tmelt"], 280.0), 9e4)

    def run(qv):
        out = port.icon_cloud_diag(280.0 * one, qv * one, 0.0 * one, 9e4 * one, 0.0 * one, 5e-4 * one,
                                   1e5 * one[0], c, cfg)
        return float(out.clc[0, 0]), float(out.clwc[0, 0])
    assert run(qs)[0] == cfg.clc_diag
    clc, ql = run(qs + 2e-3)
    assert clc == 1.0
    np.testing.assert_allclose(2e-3 - ql, port._dqsatdT(c, qs, 280.0) * c["alvdcp"] * ql, rtol=1e-12)
