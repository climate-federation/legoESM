"""RULE 5 tests of the smooth default of the ICON cloud_diag / calculate_fsd_mod port.

* HARD LIMIT: every width 0 is bitwise ICON (test_icon_cloud_diag_fsd.py::test_oracle).
* GAP: per width field, banked call and column, and per switch site on a cell built inside
  its band, against icon_cloud_diag_fsd_smooth_gaps.json (port/smooth_gaps.py).
* GRADIENT: at each site ``check_grads`` at the default, derivative non-zero and different
  from the one with that switch hard; finite VJP on every banked call.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.clouds import icon_cloud_diag_fsd as port  # noqa: E402

PV = Path(__file__).resolve().parents[4] / ".physics-validator" / "icon_oracle" / "nwp_cloud_diag_fsd"
_spec = importlib.util.spec_from_file_location("cloud_diag_fsd_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

GAPS = json.loads(Path(__file__).with_name("icon_cloud_diag_fsd_smooth_gaps.json").read_text())
CASES = sg.cp.cases()
SITES = sg.sites()


def test_defaults_and_hard_limit():
    assert sg.widths("cloud_diag", "all_default") == {
        "limiter_rel_width": 0.01, "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
    assert sg.widths("calculate_fsd_mod", "all_default") == {
        "presence_width": 1e-9, "limiter_rel_width": 0.01, "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
    assert not any(port.ICON_CLOUD_DIAG_HARD_LIMIT.values()) and not any(port.ICON_FSD_HARD_LIMIT.values())
    assert set(SITES) == set(GAPS["sites"])
    with pytest.raises(ValueError, match="limiter_rel_width"):
        port._switches(port.IconFsdConfig(limiter_rel_width=-0.1))


@pytest.mark.parametrize("field,name", [(f, n) for f in sorted(GAPS["fixtures"]) for n in sorted(GAPS["fixtures"][f])])
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, field, name):
    gaps = icon_gaps.measure(PV / "port" / "smooth_gaps.py")
    assert {f: set(v) for f, v in gaps["fixtures"].items()} == {f: set(v) for f, v in GAPS["fixtures"].items()}
    icon_gaps.check(gaps["fixtures"][field][name], GAPS["fixtures"][field][name])


def test_default_gap_per_site_is_the_recorded_one(icon_gaps):
    gaps = icon_gaps.measure(PV / "port" / "smooth_gaps.py")["sites"]
    assert all(v > 0.0 for v in gaps.values()), gaps
    icon_gaps.check(gaps, GAPS["sites"])


@pytest.mark.parametrize("name", sorted(SITES))
def test_gradient_at_the_site(name):
    kind, field, var, out, inputs, cfg = SITES[name]
    x0 = {**(sg.CD_CELL if kind == "cloud_diag" else sg.FSD_CELL), **inputs}[var]
    norm = max(map(abs, sg.site_values(SITES[name])))

    def f(u, w):
        return sg.cell(kind, dict(inputs, **{var: x0 * (1.0 + u)}), dict(w, **cfg))[out] / norm
    default = sg.widths(kind, "all_default")
    check_grads(lambda u: f(u, default), (0.0,), order=1, modes=["fwd", "rev"], eps=1e-6, atol=1e-6, rtol=1e-4)
    g = float(jax.grad(f)(0.0, default))
    g_hard = float(jax.grad(f)(0.0, dict(default, **{field: 0.0})))
    assert np.isfinite(g) and g != 0.0
    assert not np.isclose(g, g_hard, rtol=1e-3, atol=0.0), (g, g_hard)


def test_minimum_spread_replaces_the_grid_scale_arm():
    """The default has no ``sig <= 0`` arm: cover and liquid water do not depend on ``rcld``
    below the minimum spread, and the join at 1 % of ``qs`` is smooth (mo_cloud_diag.f90:211)."""
    def f(rcld, out="clc"):
        return sg.cell("cloud_diag", dict(qv=sg.QS + 0.5 * sg.FLOOR, rcld=rcld), {})[out]
    for out in ("clc", "clwc"):
        assert float(f(-1e-5, out)) == float(f(0.0, out)) == float(f(1e-7, out)) > 0.0
        assert float(jax.grad(f)(0.0, out)) == 0.0


@pytest.mark.parametrize("rcld", [0.0, -1e-6])
def test_negative_saturation_humidity(rcld):
    """270 K at 80 Pa: the vapour pressure exceeds ``p / o_m_rdv`` and ICON's ``qs`` is negative, so
    ICON gives full cover.  The default gives the same values and finite derivatives."""
    x = dict(t=270.0, qv=3e-6, qc=0.0, pp=80.0, p0=0.0, rcld=rcld, ps=1e5)
    soft, hard = (sg.cell("cloud_diag", x, w) for w in ({}, port.ICON_CLOUD_DIAG_HARD_LIMIT))
    assert float(soft["clc"]) == float(hard["clc"]) == 1.0
    np.testing.assert_allclose(float(soft["clwc"]), float(hard["clwc"]), rtol=1e-12)
    for out in ("clc", "clwc"):
        assert all(np.isfinite(float(v)) for v in jax.grad(lambda s: sg.cell("cloud_diag", s, {})[out])(x).values())


@pytest.mark.parametrize("clc_diag", [1.0, 1.0 / 1.005])
def test_liquid_water_has_no_kink_at_saturation(clc_diag):
    """``clc_diag = 1`` puts ``zq_max`` at 0, where the two upper arms meet with slopes gam/2
    and gam: the blending band must not vanish there, nor carry a cusp of ``|q|`` when
    ``zq_max`` is only near 0 (codex, reviews of stage B)."""
    g = jax.grad(lambda qv: sg.cell("cloud_diag", dict(qv=qv), dict(clc_diag=clc_diag))["clwc"])
    below, above = float(g(sg.QS * (1.0 - 1e-9))), float(g(sg.QS * (1.0 + 1e-9)))
    np.testing.assert_allclose(below, above, rtol=1e-4)


def _call(name, **over):
    z, m = CASES[name]
    f, a, _, _ = sg.cp.CALLS[m["kind"]](port, z, m["opts"], **over)
    return f, a, m["kind"]


@pytest.mark.parametrize("name", sorted(CASES))
def test_vjp_is_finite_on_every_banked_call(name):
    f, a, _ = _call(name)
    flag = {k: a.pop(k) for k in ("stratocumulus",) if k in a}
    out, vjp = jax.vjp(lambda s: f(dict(s, **flag)), a)
    g = vjp(jax.tree.map(lambda x: jnp.ones_like(x) / jnp.abs(x).max(), out))[0]
    assert all(np.isfinite(np.asarray(v)).all() for v in g.values())
    assert any(np.any(np.asarray(v) != 0.0) for v in g.values())


def test_gradients_without_condensate_and_without_detrainment():
    """A dry column has zero, not NaN, derivatives; at zero convective condensate the
    derivative is the finite one-sided slope (ICON's own power has an infinite one)."""
    cfg = port.IconFsdConfig()

    def fsd(q, qx):
        return sg.cell("calculate_fsd_mod", dict(qc_tot=q, qi_tot=q, qi=q, qx_conv=qx), {})["fsd"]
    assert [float(x) for x in jax.grad(fsd, argnums=(0, 1))(0.0, 0.0)] == [0.0, 0.0]
    assert float(fsd(0.0, 0.0)) == cfg.fsd_background
    g = float(jax.grad(fsd, argnums=1)(1e-5, 0.0))
    fd = float(fsd(1e-5, 1e-13) - fsd(1e-5, 0.0)) / 1e-13
    assert 0.0 < g < 1e7
    np.testing.assert_allclose(fd, g, rtol=1e-4)


@pytest.mark.parametrize("name", ["cd_gauss_base", "cd_rh_base", "fsd_base", "fsd_no_ice"])
def test_eager_equals_jit(name):
    f, a, _ = _call(name)
    with jax.disable_jit():
        eager = f(a)
    jitted = jax.jit(f)(a)
    for k in eager:
        np.testing.assert_allclose(np.asarray(eager[k]), np.asarray(jitted[k]), rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("name", sorted(CASES))
def test_default_stays_in_the_physical_range(name):
    """Cover in [0, 1]; FSD in ecRad's table range from ``k_start`` down; the Gaussian liquid
    water is non-negative where ICON's is (``clc_diag <= 0.5``)."""
    f, a, kind = _call(name)
    out, o = {k: np.asarray(v) for k, v in jax.jit(f)(a).items()}, CASES[name][1]["opts"]
    if kind == "cloud_diag":
        assert np.all((out["clc"] >= 0.0) & (out["clc"] <= 1.0))
        assert o["itype_wcld"] == 1 or o["clc_diag"] > 0.5 or np.all(out["clwc"] >= 0.0)
    else:
        fsd = out["fsd"][:, o["kstart"] - 1:]
        assert np.all((fsd >= 0.1) & (fsd <= 3.575))


def test_stratocumulus_weight():
    """The flag may be a bool or the weight of the smooth cloud-cover port: weights 1 and 0
    are the bool's values, one half lies between, and the slope is the same at 0, 1/2 and 1."""
    yes, one, half, zero, no = (float(sg.cell("calculate_fsd_mod", dict(stratocumulus=w), {})["fsd"])
                                for w in (True, 1.0, 0.5, 0.0, False))
    assert yes == one < half < zero == no
    slope = jax.grad(lambda w: sg.cell("calculate_fsd_mod", dict(stratocumulus=w), {})["fsd"])
    np.testing.assert_allclose([float(slope(w)) for w in (0.0, 0.5, 1.0)], one - zero, rtol=1e-12)


@pytest.mark.parametrize("name", ["cd_gauss_base", "cd_rh_base", "fsd_base"])
def test_float32_values_and_vjp(name):
    f, a, _ = _call(name)
    flag = {k: a.pop(k) for k in ("stratocumulus",) if k in a}
    out, vjp = jax.vjp(lambda s: f(dict(s, **flag)), {k: v.astype(jnp.float32) for k, v in a.items()})
    assert all(v.dtype == jnp.float32 and np.isfinite(np.asarray(v)).all() for v in out.values())
    assert all(np.isfinite(np.asarray(v)).all() for v in vjp(jax.tree.map(jnp.ones_like, out))[0].values())


@pytest.mark.parametrize("conf", [dict(itype_wcld=1), dict(itype_wcld=2), dict(itype_wcld=2, q_crit=0.6)])
@pytest.mark.parametrize("dtype,t,p", [
    (jnp.float32, 100.0, 1.0), (jnp.float32, 78.5, 1e5), (jnp.float32, 76.0, 100.0), (jnp.float32, 75.0, 1e5),
    (jnp.float32, 40.0, 100.0), (jnp.float32, 36.0, 100.0), (jnp.float64, 41.0, 100.0), (jnp.float64, 36.0, 100.0)])
@pytest.mark.parametrize("qv", [0.0, 1e-18, 1e-9, 1e-3])
def test_vjp_at_a_tiny_saturation_humidity(conf, dtype, t, p, qv):
    """100 K at 1 Pa: the spread is near 2e-20, whose square underflows in float32.  At 76 K one
    per cent of the saturation humidity underflows itself, at 75 K and 40 K the humidity does; in
    double it underflows below 41.5 K.  36 K is just above the pole of the saturation formula
    (35.86 K), below which nothing is finite in ICON's form either.  Under jit, where XLA also
    multiplies divisors together."""
    x = {k: dtype(v) for k, v in dict(t=t, qv=qv, qc=0.0, pp=p, p0=0.0, rcld=0.0, ps=1e5).items()}
    for out in ("clc", "clwc"):
        v, g = jax.jit(jax.value_and_grad(lambda s: sg.cell("cloud_diag", s, conf)[out]))(x)
        assert np.isfinite(float(v)) and all(np.isfinite(float(d)) for d in g.values()), (out, v, g)
