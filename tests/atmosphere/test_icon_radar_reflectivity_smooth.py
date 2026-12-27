"""RULE 5 tests of the ICON radar reflectivity port's differentiable default.

* HARD LIMIT: all widths 0 is bitwise the compiled oracle (test_icon_radar_reflectivity_oracle.py).
* GAP: per fixture cell, each width at its default (and all of them) against the hard limit, stored in
  icon_radar_reflectivity_smooth_gaps.json (``port/smooth_gaps.py --write``).
* GRADIENT: for every switch, three cells inside its band and one outside (``smooth_gaps.SWITCHES``):
  check_grads and a derivative that is finite, not zero and not the one with that switch hard.
Plus the two kinks left hard (MAX(q, 0), MAX(n, 0)), empty cells, float32, and jit == eager.
"""
import importlib.util
import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as tables  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_radar_reflectivity as irr  # noqa: E402

PV = (Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle"
      / "nwp_radar_reflectivity")
_spec = importlib.util.spec_from_file_location("reflectivity_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
GAPS = json.loads(Path(__file__).with_name("icon_radar_reflectivity_smooth_gaps.json").read_text())
DEFAULT, HARD = sg.DEFAULT, sg.HARD


def test_defaults_and_hard_limit():
    assert DEFAULT == irr.IconRadarReflectivityConfig()
    assert DEFAULT._asdict() == {"presence_width": 1e-9, "temperature_width_K": 0.1, "limiter_rel_width": 0.01}
    assert irr.ICON_RADAR_REFLECTIVITY_HARD_LIMIT == dict.fromkeys(DEFAULT._fields, 0.0)
    for field in DEFAULT._fields:
        for width in (-0.1, float("nan"), float("inf"), False):
            with pytest.raises(ValueError, match=field):
                irr.icon_radar_reflectivity_widths(DEFAULT._replace(**{field: width}))
    x = jnp.array(sg.SWITCHES["droplet_floor"].x)
    for field, limit in (("limiter_rel_width", 1.0), ("temperature_width_K", 40.0)):
        assert irr.icon_radar_reflectivity_widths(DEFAULT._replace(**{field: limit}))[field] == limit
        with pytest.raises(ValueError, match=f"{field} must be <= {limit}"):
            sg.band_z("droplet_floor", x, DEFAULT._replace(**{field: 1.001 * limit}))
    # MAX(N0, 8e5), the one limit without a gradient test, cannot bind: N0 >= n0s_lo * hlp, smallest at T >= t_melt
    s = sg.C1["snow"]
    assert s["n0s_lo"] * s["zn0s1"] > 4.0 * s["n0s_min"] and s["zn0s2"] < 0.0
    # the kernels called without config are the smooth default
    one, two = (sg.band_inputs(k, x) for k in ("ice_melting_1mom", "melting_2mom"))
    np.testing.assert_array_equal(irr.icon_compute_field_dbz_1mom(sg.C1, **one),
                                  irr.icon_compute_field_dbz_1mom(sg.C1, **one, config=DEFAULT))
    np.testing.assert_array_equal(irr.icon_compute_field_dbz_2mom(sg.C2, **two, luse_mu_dm_rain=True),
                                  irr.icon_compute_field_dbz_2mom(sg.C2, **two, luse_mu_dm_rain=True, config=DEFAULT))


@pytest.mark.parametrize("field", sorted(sg.CONFIGS))
def test_gap_per_cell_is_the_recorded_one(icon_gaps, field):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked" / "fixtures", "--write")
    assert set(got) == set(GAPS)
    got = got[field]
    assert set(got) == set(GAPS[field])
    for case, gap in got.items():
        icon_gaps.check(gap, GAPS[field][case])
    # a width moves Z inside the bands of its own switches, and nowhere outside the bands
    own = {f"{label}:{x}" for label, s in sg.SWITCHES.items() if field in (s.field, "all_default") for x in s.x[:3]}
    assert set(got["bands"]) == own


@pytest.mark.parametrize("label", sorted(sg.SWITCHES))
def test_gradient_through_each_switch_at_the_default(label):
    s, x = sg.SWITCHES[label], jnp.array(sg.SWITCHES[label].x)
    size = np.asarray(sg.band_z(label, x, HARD))
    assert (size > 0.0).all()

    def f(v, config=DEFAULT):
        return sg.band_z(label, v, config) / size
    check_grads(f, (x,), order=1, modes=["fwd", "rev"], eps=1e-6, atol=1e-6, rtol=1e-6)
    grad = np.asarray(jax.grad(lambda v: f(v).sum())(x))
    hard = np.asarray(jax.grad(lambda v: f(v, DEFAULT._replace(**{s.field: 0.0})).sum())(x))
    assert np.isfinite(grad).all() and (np.abs(grad[:3]) > 1e-4).all(), grad
    assert (np.abs(grad - hard)[:3] > 1e-4).all(), (grad, hard)              # inside: carried by the switch
    np.testing.assert_allclose(grad[3], hard[3], rtol=1e-12, atol=1e-15)     # outside: ICON's derivative


@pytest.mark.parametrize("sp", sg.cp.SPECIES)
def test_the_clips_at_zero_leave_no_kink(sp):
    """MAX(q, 0) and MAX(n, 0) stay hard: Z and its derivatives are the same on both sides of 0."""
    assert sg.C2["q_crit"] > 3e-20 * sg.C2[f"{sp}_x_max"]      # the condition of the module docstring
    v = jnp.array([-1e-6, -1e-30, 0.0, 1e-30, 1e-9])[:, None]
    base = {k: jnp.broadcast_to(a[:1], v.shape) for k, a in
            sg.band_inputs(f"{sp}_threshold_2mom", jnp.array([1.5])).items()}

    def z(a):
        return irr.icon_compute_field_dbz_2mom(sg.C2, **a, luse_mu_dm_rain=False)
    for arg, dry in ((f"q_{sp}", True), (f"n_{sp}", False)):
        a = {**base, arg: v}
        out = np.asarray(z(a))
        assert (out == 0.0).all() if dry else (out == out[0]).all() and out[0] > 0.0
        g = jax.grad(lambda a: z(a).sum())(a)
        np.testing.assert_array_equal(g[arg], 0.0)
        for k in g:
            assert (np.asarray(g[k]) == np.asarray(g[k])[0]).all(), k


def _empty_cells(routine, dtype):
    """Cells without water (the last one at 1500 K, where the crystal number underflows), with mass but no
    number (one at 370 K, with 1e-12 ice crystals per m3), with number but no mass, and with negative masses."""
    n = 6
    a = {k: jnp.zeros((n, 1), dtype) for k in sg.ARRAYS[routine]}
    a.update(t=jnp.array([200.0, 250.0, sg.TM, 280.0, 370.0, 1500.0], dtype)[:, None], rho=jnp.full((n, 1), 0.8, dtype))
    q = jnp.array([0.0, 1e-3, 0.0, -1e-6, 3e-2, 0.0], dtype)[:, None]
    for k in a:
        if k.startswith("q_"):
            a[k] = q
        elif k.startswith("n_"):
            a[k] = jnp.array([0.0, 0.0, 1e3, -1.0, 0.0, 0.0], dtype)[:, None]
    if routine == "1mom":
        a["n_cloud_s"] = a["n_cloud_s"][:, 0]
    return a


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("routine", ["1mom", "2mom"])
def test_derivatives_are_finite_in_empty_cells(routine, dtype):
    a = _empty_cells(routine, dtype)
    k, static = sg.kernel(routine)
    c = {"1mom": sg.C1, "2mom": sg.C2}[routine]
    z = k(c, **a, **static, config=DEFAULT)
    assert z.dtype == dtype and np.isfinite(np.asarray(z)).all()
    np.testing.assert_array_equal(np.asarray(z)[jnp.array([0, 2, 3, 5])], 0.0)

    def total(a, config=DEFAULT):
        return k(c, **a, **static, config=config).sum()
    g = jax.grad(total)(a)
    assert all(v.dtype == dtype and np.isfinite(np.asarray(v)).all() for v in g.values()), g
    if routine == "1mom":                       # control: ICON's hard form has none without rain
        assert np.isnan(np.asarray(jax.grad(total)(a, HARD)["q_rain"])[0]).all()


@pytest.mark.parametrize("sp", sg.cp.SPECIES)
def test_vanishing_number_has_zero_derivative_in_float32(sp):
    """5e-2 kg/kg with 1e-30 to 1e-10 particles per kg: the mean mass is at its upper limit, so Z does not depend on the
    number; the derivative of the quotient alone overflows in forward mode."""
    n = jnp.array([1e-30, 1e-22, 1e-20, 1e-10], jnp.float32)[:, None]
    a = {k: jnp.zeros_like(n) for k in sg.ARRAYS["2mom"]} | {"t": n * 0 + 260.0, "rho": n * 0 + 1.0, f"q_{sp}": n * 0 + 5e-2}

    def f(n):
        return irr.icon_compute_field_dbz_2mom(sg.C2, **{**a, f"n_{sp}": n}, luse_mu_dm_rain=False)
    z, forward = jax.jvp(f, (n,), (jnp.ones_like(n),))
    assert z.dtype == jnp.float32 and float(z[0, 0]) > 0.0 and (z == z[0]).all()
    np.testing.assert_array_equal(forward, 0.0)
    np.testing.assert_array_equal(jax.grad(lambda n: f(n).sum())(n), 0.0)


def test_dry_and_cloudy_cells_have_a_gradient_when_the_mu_d_factor_is_infinite():
    """The tuned shape mu = -1 of the oracle test: ICON evaluates the factor only in rain outside
    cloud, so only there it may reach a derivative."""
    tuned = dict(rain_coeffs_cmu0=0.0, rain_coeffs_cmu1=0.0, rain_coeffs_cmu4=-1.0)
    c = irr.icon_dbz_2mom_constants(tables.COEFFICIENTS | tuned)
    a = {k: jnp.zeros((1, 2)) for k in sg.ARRAYS["2mom"]}
    a.update(t=a["t"] + 280.0, rho=a["rho"] + 1.0, q_rain=jnp.array([[0.0, 1e-3]]),
             n_rain=jnp.array([[0.0, 1e3]]), q_cloud=jnp.array([[0.0, 1e-3]]), n_cloud=jnp.array([[0.0, 1e8]]))
    g = jax.grad(lambda a: irr.icon_compute_field_dbz_2mom(c, **a, luse_mu_dm_rain=True).sum())(a)
    assert all(np.isfinite(np.asarray(v)).all() for v in g.values()), g
    assert g["q_rain"][0, 1] > 0.0


@pytest.mark.parametrize("sp", ["graupel", "hail"])
def test_liquid_on_graupel_and_hail_counts_as_their_mass(sp):
    """inwp_gscp 7: Z and its derivative see q + ql, also where that sum changes sign or crosses the threshold."""
    ql = jnp.array([[0.0, 5e-4, 1e-6, 1e-6 + 1.05e-8 / sg.RHO]])
    a = {k: jnp.zeros_like(ql) for k in sg.ARRAYS["2mom"]}
    q = jnp.array([[5e-4, 5e-4, -1e-6, -1e-6]])
    a.update(t=a["t"] + 260.0, rho=a["rho"] + sg.RHO, n_graupel=a["t"] + 1e3, n_hail=a["t"] + 1.0)

    def f(q, ql):
        liquid = {"ql_graupel": jnp.zeros_like(ql), "ql_hail": jnp.zeros_like(ql), f"ql_{sp}": ql}
        return irr.icon_compute_field_dbz_2mom(sg.C2, **{**a, f"q_{sp}": q}, luse_mu_dm_rain=False, **liquid)
    z = np.asarray(f(q, ql))
    np.testing.assert_array_equal(z, f(q + ql, jnp.zeros_like(ql)))
    dq, dql = jax.grad(lambda q, ql: f(q, ql).sum(), argnums=(0, 1))(q, ql)
    np.testing.assert_array_equal(dq, dql)
    assert (z[0, [0, 1, 3]] > 0.0).all() and z[0, 2] == 0.0 == dq[0, 2] and (np.asarray(dq)[0, [0, 1, 3]] > 0.0).all()


@pytest.mark.parametrize("label", sorted(sg.SWITCHES))
def test_float32_agrees_with_float64(label):
    """Value and every derivative of the default, at the same (float32) inputs and constants."""
    s = sg.SWITCHES[label]
    c = jax.tree.map(np.float32, s.c or {"1mom": sg.C1, "2mom": sg.C2}[s.routine])
    a = sg.band_inputs(label, jnp.array(s.x, jnp.float32))
    k, static = sg.kernel(s.routine)
    out = []
    for dtype in (jnp.float32, jnp.float64):
        cc, aa = (jax.tree.map(lambda v: jnp.asarray(v, dtype), t) for t in (c, a))

        def f(aa, cc=cc):
            return k(cc, **aa, **static, config=sg.band_config(label, DEFAULT))
        z, g = f(aa), jax.grad(lambda aa: f(aa).sum())(aa)
        assert z.dtype == dtype and all(v.dtype == dtype for v in g.values())
        out.append({"z": z, **g})
    for name, want in out[1].items():
        np.testing.assert_allclose(np.asarray(out[0][name], np.float64), np.asarray(want), rtol=1e-3, atol=0.0,
                                   err_msg=name)


@pytest.mark.parametrize("config", [HARD, DEFAULT], ids=["hard", "default"])
def test_jit_equals_eager(config):
    for label, s in sg.SWITCHES.items():
        a = sg.band_inputs(label, jnp.array(s.x))
        f = (partial(irr.icon_compute_field_dbz_1mom, s.c or sg.C1) if s.routine == "1mom" else
             partial(irr.icon_compute_field_dbz_2mom, sg.C2, luse_mu_dm_rain=True))
        f = partial(f, config=sg.band_config(label, config))
        eager, jitted = np.asarray(f(**a)), np.asarray(jax.jit(f)(**a))
        assert (eager > 0.0).all(), label
        np.testing.assert_allclose(jitted, eager, rtol=1e-12, atol=0.0, err_msg=label)
