"""ICON 2026.10 non-orographic GWD (mo_gwd_wms) as the ``icon_wms`` option of the WMS port.

Oracle: the compiled ICON routine + mo_nwp_gw_interface post-processing, banked in
.physics-validator/icon_oracle/gwd_wms/banked/fixtures (run_oracle.py; RULES.md there).

RULE 5, per switch (the four shared 49r1 widths + ICON's tendency cap):
* HARD LIMIT: every width 0 is bitwise with the oracle (subprocess, XLA flags as banked).
* GAP: each width at its default (others 0) and all at default, per fixture column,
  vs the stored tests/atmosphere/icon_wms_smooth_gaps.json (rtol 1e-6, atol 1e-12).
* GRADIENT: at the default, check_grads (reverse) through that switch on the fixture
  with its largest gap, and the VJP differs from the one with that width hard.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.gravity_wave_drag import ifs_wms as w  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PV = ROOT / ".physics-validator" / "icon_oracle" / "gwd_wms"
FIX = PV / "banked" / "fixtures"
GAPS = json.loads(Path(__file__).with_name("icon_wms_smooth_gaps.json").read_text())
_XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cp = _load("icon_wms_compare_port", PV / "port" / "compare_port.py")
CASES = {n: (z, m) for n, z, m in cp.cases(FIX)}


def _port(*args):
    env = dict(os.environ, XLA_FLAGS=_XLA, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *args],
                          capture_output=True, text=True, env=env, cwd=ROOT)


def test_hard_limit_is_bitwise_with_the_oracle():
    r = _port()
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT port: 72/72 arrays bitwise" in r.stdout, r.stdout[-3000:]


@pytest.mark.parametrize("mutant", sorted(cp.MUTANTS))
def test_mutant_controls_fail(mutant):
    r = _port("--mutant", mutant)
    assert r.returncode == cp.MISMATCH_EXIT, r.stdout[-2000:] + r.stderr[-2000:]


def test_preset_and_ifs_defaults():
    c = w.icon_wms_config()
    assert (c.n_phase_speeds, c.c_min_m_s, c.flux_launch_pa, c.launch_flux_mode,
            c.top_layer_factor, c.tendency_cap_m_s2, c.call_interval_s) == (
        20, 0.25, 2.5e-3, "constant", 0.125, 0.05, 1200.0)
    d = w.IFSWMSConfig()          # the 49r1 scheme is unchanged
    assert (d.n_phase_speeds, d.c_min_m_s, d.launch_flux_mode, d.top_layer_factor,
            d.tendency_cap_m_s2, d.call_interval_s) == (32, 0.5, "ifs", 1.0, 0.0, 0.0)
    assert set(cp.WIDTHS) == {"n2_floor_rel_width", "speed_width_m_s", "saturation_rel_width",
                              "deposit_rel_width", "tendency_cap_rel_width"}
    assert all(getattr(c, k) == v for k, v in cp.WIDTHS.items())


@pytest.mark.parametrize("dt,want", [(450.0, 1350.0), (600.0, 1200.0), (1800.0, 1800.0)])
def test_icon_call_interval_rounds_up_to_a_multiple_of_dt(dt, want):
    assert w.wms_call_interval(dt, 1200.0) == want
    assert w.wms_call_interval(dt) == 3600.0          # SUGWWMS GTPHYGWWMS (IFS), unchanged
    assert w.wms_call_interval(3600.0) == 7200.0


def test_unknown_launch_flux_mode_raises():
    z, m = next(iter(CASES.values()))
    with pytest.raises(ValueError, match="launch_flux_mode"):
        cp.run(z, m, cp.config(m, launch_flux_mode="bogus"))


def test_both_wms_schemes_in_one_composite_are_refused():
    """ifs_wms and icon_wms share one carry: a composite of both is refused."""
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import get_gwd_fn
    from legoesm.driver.config import ExperimentConfig
    with pytest.raises(ValueError, match="at most one stateful"):
        get_gwd_fn(GravityWaveDragConfig(scheme="ifs_wms+icon_wms"))
    with pytest.raises(ValueError, match="stateful"):
        ExperimentConfig(gravity_wave_drag="ifs_wms+icon_wms").validate_strict()


# Vote G11: a width whose band no fixture reaches is UNCOVERED, not iterated.  The C1 cap
# (G14) is exact outside |x -+ 0.05| < 2.5e-4 m/s2; the 69 capped cells (4 Pa arm) lie beyond
# that band, so its stored gaps are 0 (job 11794935) and a gradient test there is vacuous.
UNCOVERED = {"tendency_cap_rel_width"}


@pytest.mark.parametrize("field", sorted(GAPS))
def test_gap_at_the_default_per_column(field):
    widths = cp.WIDTHS if field == "all_default" else dict(cp.HARD, **{field: cp.WIDTHS[field]})
    got = cp.column_gaps(FIX, widths)
    assert set(got) == set(GAPS[field])
    for name, cols in GAPS[field].items():
        np.testing.assert_allclose(got[name], cols, rtol=1e-6, atol=1e-12, err_msg=f"{field} {name}")
    if field not in UNCOVERED | {"all_default"}:
        assert any(max(c) > 0.0 for c in GAPS[field].values()), f"{field}: no fixture reaches it"


@pytest.mark.parametrize("field", sorted(cp.WIDTHS) + ["all_default"])
def test_gradient_at_the_default(field):
    """One width at its default (largest-gap column), and every width at once."""
    if field in UNCOVERED:                # re-armed if a fixture ever reaches the band
        assert all(max(c) == 0.0 for c in GAPS[field].values())
        pytest.skip(f"{field}: UNCOVERED by the fixtures (vote G11)")
    name = max(GAPS[field], key=lambda n: max(GAPS[field][n]))
    z, m = CASES[name]
    col = int(np.argmax(GAPS[field][name]))
    a = {k: jnp.asarray(z[f"in_{k}"][col:col + 1]) for k in ("T", "u", "v", "p_full", "p_half",
                                                              "geo_full", "lat")}

    def fn(widths):
        cfg = cp.config(m, widths)

        def f(T, u, v):
            du, dv, fu, fv = w.wms_drag(T, u, v, a["p_full"], a["p_half"], a["geo_full"], a["lat"],
                                        jnp.ones_like(a["lat"]), launch_level=cfg.launch_level,
                                        dt_gw=m["ptstep"], cfg=cfg, g=m["g"], R_d=m["R_d"],
                                        c_pd=m["c_pd"])
            return jnp.concatenate([du.ravel(), dv.ravel(), fu.ravel() * 1e3, fv.ravel() * 1e3])
        return jax.jit(f)

    f = fn(cp.WIDTHS if field == "all_default" else dict(cp.HARD, **{field: cp.WIDTHS[field]}))
    args = (a["T"], a["u"], a["v"])
    check_grads(f, args, order=1, modes=["rev"], eps=1e-6, atol=1e-6, rtol=1e-3)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, *args).shape)
    g = jax.vjp(f, *args)[1](ct)
    gh = jax.vjp(fn(cp.HARD), *args)[1](ct)
    assert all(np.isfinite(np.asarray(x)).all() for x in g)
    assert max(float(jnp.abs(x - y).max()) for x, y in zip(g, gh)) > 0.0, field


def test_lane_kernel_recomputes_on_the_icon_interval():
    """ifs_wms_gwd with the ICON preset at dt = 600 s recomputes every 1200 s:
    steps 1 and 3 recompute, step 2 re-applies the retained tendencies."""
    from legoesm.atmosphere.physics.gravity_wave_drag.integration import gwd_carry_seed
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig
    z, m = CASES[next(n for n in CASES if n.startswith("l32"))]
    a = {k: jnp.asarray(z[f"in_{k}"]) for k in ("T", "u", "v", "p_full", "p_half", "geo_full", "lat")}
    ncol, nlev = a["T"].shape
    cfg = w.icon_wms_config(launch_level=m["klaunch"])
    carry = gwd_carry_seed(GravityWaveDragConfig(scheme="icon_wms"), ncol, nlev)
    zf = a["geo_full"] / w.constants.g
    outs = []
    for step in range(3):
        u = a["u"] * (1.0 + 0.1 * step)
        o, carry = w.ifs_wms_gwd(u, a["v"], a["T"], a["p_full"], a["p_half"], zf, None, None,
                                 a["lat"], 600.0, cfg, carry, cell_area=jnp.ones(ncol))
        outs.append(np.asarray(o.du_dt))
    assert np.array_equal(outs[0], outs[1]) and not np.array_equal(outs[1], outs[2])


def test_lane_heating_uses_the_capped_tendencies():
    """On the fixture where ICON's cap binds most (4 Pa, 86400 s arm), the lane kernel
    (hard widths, one recompute) heats with the capped tendencies it returns (vote G6),
    not the uncapped ones."""
    name = max(CASES, key=lambda k: int((np.abs(CASES[k][0]["out_tenu_post"]) == 0.05).sum()
                                        + (np.abs(CASES[k][0]["out_tenv_post"]) == 0.05).sum()))
    z, m = CASES[name]
    a = {k: jnp.asarray(z[f"in_{k}"]) for k in ("T", "u", "v", "p_full", "p_half", "geo_full", "lat")}
    ncol, nlev = a["T"].shape
    dt = float(m["ptstep"])

    def lane(cfg):
        o, _ = w.ifs_wms_gwd(a["u"], a["v"], a["T"], a["p_full"], a["p_half"],
                             a["geo_full"] / m["g"], None, None, a["lat"], dt, cfg,
                             w.wms_carry_seed(ncol, nlev, dtype=a["T"].dtype),
                             cell_area=jnp.ones(ncol), g=m["g"], c_pd=m["c_pd"])
        return o
    cfg = cp.config(m, call_interval_s=dt)
    o, o_raw = lane(cfg), lane(cfg._replace(tendency_cap_m_s2=0.0))
    cap = cfg.tendency_cap_m_s2
    du, dv, dT = (np.asarray(x) for x in (o.du_dt, o.dv_dt, o.dT_dt))
    du_raw, dv_raw = np.asarray(o_raw.du_dt), np.asarray(o_raw.dv_dt)
    hot = (np.abs(du_raw) > cap) | (np.abs(dv_raw) > cap)
    assert hot.any(), (np.abs(du_raw).max(), np.abs(dv_raw).max())
    np.testing.assert_array_equal(du, np.clip(du_raw, -cap, cap))       # signed, ICON's clip
    np.testing.assert_array_equal(dv, np.clip(dv_raw, -cap, cap))
    np.testing.assert_array_equal(dT, np.asarray(w.wms_heating(a["u"], a["v"], o.du_dt, o.dv_dt, dt,
                                                               c_pd=m["c_pd"])))
    assert np.any(dT[hot] != np.asarray(o_raw.dT_dt)[hot])
