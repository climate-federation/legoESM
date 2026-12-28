"""RULE 5 tests of the smooth default of the ICON sea level pressure kernels.

* HARD LIMIT: every width 0 is ICON, bitwise (test_icon_pmsl_oracle.py).
* GAP: per banked column, each width field alone at its default and all together against the
  hard limit, stored in icon_pmsl_smooth_gaps.json (port/smooth_gaps.py --write).
* GRADIENT: at the default, on the ``smooth_bands`` columns, which sit 0.3 and 0.7 of the way
  into the smoothing band of the switch their label names.
* HEIGHTS: the level index and weight are ICON's at every width, because they read heights only (votes
  H1-H7).  The pressures are differentiated with respect to the heights through them, and the
  interpolated value is checked where a level passes the height searched for.
"""
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics import icon_pmsl as pm
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, if_
from legoesm.core.smooth import positive_part_rel

from legoesm import constants

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_pmsl"
_spec = importlib.util.spec_from_file_location("pmsl_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp = sg.cp

GAPS = json.loads(Path(__file__).with_name("icon_pmsl_smooth_gaps.json").read_text())
CASES = {name: rest for name, *rest in cp.cases(PV / "banked") if name != "nan_probe"}
# pressure -> positions of the traced state among the kernel's arguments (pressures, temperatures)
STATE = {"pmsl_gme": (0, 1, 2), "pmsl_ifs": (0, 1), "pmsl_ifs_corr": (0, 1), "pmsl_dwd": (0, 1), "pmsl_sai": (0, 1)}
# switch named in a smooth_bands label -> its width field
FIELD = {"cold": "temperature_width_K", "warm": "temperature_width_K", "over": "temperature_width_K",
         "cold over": "temperature_width_K", "cap": "temperature_width_K",
         "equal temperatures": "temperature_width_K",
         "clamp -8e-3": "limiter_rel_width", "clamp -5e-3": "limiter_rel_width",
         "gradient": "comparison_rel_width", "gradient step 1": "comparison_rel_width",
         "gradient step 2": "comparison_rel_width", "gradient step 3": "comparison_rel_width"}
# surface above 290.5 K but sea level (above it) below: ICON tests the surface only inside
# IF (ztmsl > t_high) (:148-149), so these two columns are controls that must not move
NOT_A_SWITCH = ("gme:warm:0.3,z=-300.0", "gme:warm:0.7,z=-300.0")

LEVELS = {name: rest for name, *rest in cp.cases(PV / "banked" / "levels", cp.LEVEL_CASES)}
# columns on a kink of ICON's height tests: in icon_default full levels exactly on every height searched for, and
# terrain 1500 and 2000 m (ends of the ramp of method 5)
_TIES = {"special_02:height ties"}
KINKS = {"pmsl_ifs": _TIES, "pmsl_ifs_corr": _TIES, "pmsl_dwd": _TIES | {"special_09", "special_13"}, "pmsl_sai": _TIES}
# columns in which the weight has no effect on methods 3, 4 and 5 (below 1e-6 Pa/m): terrain 0 and 1e-5 m, and in
# icon_default the one with the same temperature, bit for bit, at both levels of the pair
NO_WEIGHT = {"icon_alt": {"special_02", "special_03"}, "icon_default": {"special_03", "special_05"}}


def _bands(key):
    """``(columns, switch names)`` of the smooth_bands columns built for pressure ``key``."""
    kernel = "ifs" if key in ("pmsl_ifs_corr", "pmsl_dwd") else key[5:]
    labels = [str(x) for x in CASES["smooth_bands"][0]["label"]]
    parts = [x.split(":") for x in labels]
    cols = [i for i, p in enumerate(parts) if p[0] == kernel and labels[i] not in NOT_A_SWITCH]
    return np.array(cols), [parts[i][1] for i in cols]


def _kernel(case, key, cols=None, **widths):
    """The pressure over 1e5 Pa as a function of relative perturbations of its traced state."""
    fx, st, out = CASES[case]
    args = cp.port_inputs(fx, out)[key]
    args = args if cols is None else tuple(a[cols] for a in args)
    call = cp.kernels(cp.settings(st, **widths))[key]

    def f(u):
        a = list(args)
        for i, du in zip(STATE[key], u, strict=True):
            a[i] = a[i] * (1.0 + du)
        return call(*a) / 1.0e5
    return f, tuple(jnp.zeros_like(args[i]) for i in STATE[key])


def test_defaults_and_hard_limit():
    assert sg.DEFAULT == {"temperature_width_K": 0.1, "limiter_rel_width": 0.01, "comparison_rel_width": 0.01}
    assert pm.ICON_PMSL_HARD_LIMIT == dict.fromkeys(sg.DEFAULT, 0.0)
    a, t, k = jnp.ones(1), jnp.ones((1, 2)), jnp.zeros(1, dtype=int)
    for name in sg.DEFAULT:
        cfg = pm.IconPmslConfig(**{name: -0.1})
        for call in (lambda c: pm.icon_pmsl_gme(a, a, a, a, c), lambda c: pm.icon_pmsl_ifs(a, t, a, k, a, a, 3, c),
                     lambda c: pm.icon_pmsl_sai(a, t, a, k, a, k, a, c)):
            with pytest.raises(ValueError, match=name):
                call(cfg)


@pytest.mark.parametrize("arm", sorted(sg.ARMS))
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, arm):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked", "--write")
    assert got.keys() == GAPS.keys() == sg.ARMS.keys()
    assert got[arm].keys() == GAPS[arm].keys() == CASES.keys()
    for case, outs in GAPS[arm].items():
        assert got[arm][case].keys() == outs.keys() == set(cp.PMSL)
        for key, ref in outs.items():
            icon_gaps.check(got[arm][case][key], ref)


@pytest.mark.parametrize("key", cp.PMSL)
def test_every_switch_has_a_recorded_gap(key):
    """Non-vacuity: each band column moves under the width field of the switch it is built for."""
    cols, names = _bands(key)
    for i, name in zip(cols, names, strict=True):
        assert GAPS[FIELD[name]]["smooth_bands"][key].get(str(i), 0.0) > 0.0, (key, i, name)
    labels = [str(x) for x in CASES["smooth_bands"][0]["label"]]
    for label in NOT_A_SWITCH:
        assert str(labels.index(label)) not in GAPS["all"]["smooth_bands"]["pmsl_gme"]


def test_overshoot_of_the_smoothed_limits():
    """The invariant the smoothing loses: inside a band a limited temperature passes its limit, by at
    most 0.0260 K (blend onto 290.5 K) and 4/27 of the width (298.15 K cap), as documented."""
    w = sg.DEFAULT["temperature_width_K"]
    x = jnp.linspace(-w, 2.0 * w, 30001)              # temperature minus limit
    blend = if_(Switches(sg.DEFAULT).tgt(x > 0.0, x), 0.0, x)
    capped = x - positive_part_rel(x, 1.0, w)
    np.testing.assert_allclose(blend.max(), 0.2600 * w, rtol=1e-3)
    np.testing.assert_allclose(capped.max(), 4.0 / 27.0 * w, rtol=1e-6)
    for y in (blend, capped):
        np.testing.assert_array_equal(y[x <= 0.0], x[x <= 0.0])
        np.testing.assert_allclose(y[x >= w], 0.0, atol=1e-16)


@pytest.mark.parametrize("key", cp.PMSL)
def test_gradient_through_every_switch(key):
    cols, names = _bands(key)
    assert cols.size
    f, u0 = _kernel("smooth_bands", key, cols, **sg.DEFAULT)
    check_grads(f, (u0,), order=1, modes=("fwd", "rev"), eps=1e-8, atol=1e-6, rtol=1e-6)

    def by_column(fn):                             # columns are independent: one VJP gives them all
        g = jax.vjp(fn, u0)[1](jnp.ones(cols.size))[0]
        return np.concatenate([np.asarray(x).reshape(cols.size, -1) for x in g], axis=1)

    grad = by_column(f)
    assert np.isfinite(grad).all()
    for field in set(FIELD[n] for n in names):     # the smoothing itself carries derivative
        g_hard = by_column(_kernel("smooth_bands", key, cols, **{**sg.DEFAULT, field: 0.0})[0])
        moved = np.linalg.norm(grad - g_hard, axis=1) / np.linalg.norm(g_hard, axis=1)
        for i, name in enumerate(names):
            assert FIELD[name] != field or moved[i] > 1e-9, (key, name, moved[i])   # vote C9; round-off is ~1e-15


@pytest.mark.parametrize("key", cp.PMSL)
@pytest.mark.parametrize("case", sorted(CASES))
def test_default_gradient_is_finite_and_jit_equals_eager(case, key):
    f, u0 = _kernel(case, key, **sg.DEFAULT)
    p, vjp = jax.vjp(f, u0)
    assert all(np.isfinite(np.asarray(g)).all() for g in vjp(jnp.ones_like(p))[0])
    np.testing.assert_allclose(np.asarray(jax.jit(f)(u0)), np.asarray(f(u0)), rtol=1e-12)   # vote C10


@pytest.mark.parametrize("method", cp.METHODS.values(), ids=cp.METHODS)
def test_sea_level_terrain_has_no_spike(method):
    """Within 1e-4 m of sea level ICON's two formulas integrate over different heights, and a temperature difference
    of 1e-8 K selects between them.  Blended, that is a slope of 7e2 to 3e5 Pa/K in windows of 1e-6 K (vote D1),
    measured near 1e-3, 0.1 and 0.2 K beyond a limit.  A window may fall between two samples, a value that is the
    mean-temperature formula's on both sides of it may not: the other one is 5.8e-9 or more off at 5e-5 m (vote D5)."""
    d = jnp.geomspace(1e-9, 1e-2, 5001)
    d = jnp.concatenate([jnp.geomspace(1e-9, 0.3, 20001), 0.1 - d, 0.2 - d])
    t = jnp.concatenate([jnp.array([270.0]), 255.0 - d, 290.5 + d])
    k, p = jnp.zeros((), dtype=int), 9.5e4

    def pmsl(t, z):
        return pm.icon_pmsl_ifs(p, jnp.stack([t, t]), z, k, 1.0, 0.0, method)

    for z in (0.0, 5e-5, -5e-5):
        got, (dt, dz) = jax.vmap(jax.value_and_grad(pmsl, argnums=(0, 1)), (0, None))(t, z)
        if z == 0.0:
            np.testing.assert_array_equal(got, p)
        assert np.abs(dt).max() < 1e-4                                       # Pa/K
        rho_g = p * constants.g_icon / (constants.R_d_icon * np.asarray(t))
        np.testing.assert_allclose(got, p * np.exp(rho_g * z / p), rtol=1e-11)
        np.testing.assert_allclose(dz[0], rho_g[0], rtol=1e-6)
        np.testing.assert_allclose(dz, rho_g, rtol=1e-3)                     # the limits move T by up to 0.15 K
    # half an ulp of the temperature above sea level: ICON's T_msl > T_sfc depends on the last bit of T there, and
    # with it method 3 on the unlimited or the limited temperature; the default asks for the height (vote D6)
    z = 5412980321358770 * 2.0**-90
    dz = np.asarray(jax.vmap(jax.grad(pmsl, argnums=1), (0, None))(310.0 + 2.0**-44 * jnp.arange(8), z))
    np.testing.assert_allclose(dz, dz[0], rtol=1e-12)


def _from_heights(case, key, leave_out=frozenset()):
    """The pressure [Pa] as a function of changes [m] of the level heights and, for the IFS family, the surface
    height: through the level functions and the kernel."""
    fx, st, out = CASES[case]
    keep = np.array([str(x) not in leave_out for x in fx["label"]])
    p, t, z_sfc = (a[keep] for a in cp.port_inputs(fx, out)[key][:3])
    z = jnp.asarray(fx["z_mc"][keep])
    call = cp.kernels_from_heights(cp.settings(st, **sg.DEFAULT))[key]
    if key == "pmsl_sai":
        return lambda dz: call(p, t, (z + dz)[:, -1], z + dz), (jnp.zeros_like(z),)
    return lambda dz, dz_sfc: call(p, t, z_sfc + dz_sfc, z + dz), (jnp.zeros_like(z), jnp.zeros_like(z_sfc))


@pytest.mark.parametrize("key", cp.PMSL[1:])
@pytest.mark.parametrize("case", ["icon_alt", "icon_default"])
def test_gradient_with_respect_to_heights(monkeypatch, case, key):
    f, u0 = _from_heights(case, key, KINKS[key])
    check_grads(f, u0, order=1, modes=("fwd", "rev"), eps=1e-4, atol=1e-5, rtol=1e-5)      # metres, Pa/m

    def upper_levels():                              # largest |dp/dz| of a column above its lowest level [Pa/m]
        p, vjp = jax.vjp(f, *u0)
        return np.abs(np.asarray(vjp(jnp.ones_like(p))[0])[:, :-1]).max(axis=1)

    kept = [x for x in map(str, CASES[case][0]["label"]) if x not in KINKS[key]]
    flat = set() if key == "pmsl_sai" else NO_WEIGHT[case]
    np.testing.assert_array_equal(upper_levels() > 1e-6, [x not in flat for x in kept])

    every, v0 = _from_heights(case, key)             # on the kinks too: finite, and jit equal to eager
    p, vjp = jax.vjp(every, *v0)
    assert all(np.isfinite(np.asarray(g)).all() for g in vjp(jnp.ones_like(p)))
    np.testing.assert_allclose(np.asarray(jax.jit(every)(*v0)), np.asarray(p), rtol=1e-12)

    bracket = pm._bracket                            # control: those levels act through the weight only
    monkeypatch.setattr(pm, "_bracket", lambda *a: jax.lax.stop_gradient(bracket(*a)))
    assert (upper_levels() == 0.0).all()


@pytest.mark.parametrize("search", [*cp.METHODS, "zpbl1", "zpbl2"])
def test_interpolated_value_where_a_level_passes_the_target(search):
    """Index and weight jump there, the interpolated value does not; it has a kink, and the derivative is
    the one for the level moving up."""
    fx = LEVELS["levels_columns"][0]
    labels = [str(x).split(":")[0] for x in fx["label"]]
    rows = np.array([[i for i, x in enumerate(labels) if x == f"ties {side}"] for side in ("below", "tie", "above")])
    z, z_sfc = jnp.asarray(fx["z_mc"][rows]), jnp.asarray(fx["z_ifc"][rows, -1])      # (side, terrain, level)
    t = jnp.broadcast_to(280.0 + 6.0 * jnp.sin(1.7 * jnp.arange(z.shape[-1])), z.shape)

    def levels(z):
        if search in cp.METHODS:
            return pm.icon_pmsl_ifs_levels(z, z_sfc, cp.METHODS[search])[:2]
        out = pm.icon_pmsl_sai_levels(z)
        return out[:2] if search == "zpbl1" else out[2:]

    def value(z):
        return pm._interpolate(t, *levels(z))

    k, w = map(np.asarray, levels(z))
    v, on = np.asarray(value(z)), w[1] == 1.0        # a level exactly on the target
    assert on.sum() == (9 if search == "dwd" else 11)    # method 5: none at 1999 m and one ulp below 2000 m
    np.testing.assert_allclose(np.ptp(w[:, on], axis=0), 1.0, rtol=1e-9)
    np.testing.assert_allclose(v[:, on], np.broadcast_to(v[1, on], (3, on.sum())), rtol=1e-14)
    np.testing.assert_allclose(np.asarray(jax.jit(value)(z)), v, rtol=1e-12)

    at = (1, np.flatnonzero(on), k[1, on])
    grad = np.asarray(jax.grad(lambda z: value(z).sum())(z))
    assert np.isfinite(grad).all()
    up, down = ((np.asarray(value(z.at[at].add(d))) - v)[1, on] / d for d in (1e-4, -1e-4))
    np.testing.assert_allclose(grad[at], up, rtol=1e-3)
    assert (np.abs(down / up - 1.0) > 0.01).all()


def test_slope_of_the_start_height_with_terrain():
    """zextrap, height above ground, of method 5: 10 m up to 1500 m of terrain, 150 m from 2000 m on; at both
    ends the derivative is the one of the flat side."""
    z_sfc = jnp.array([1499.0, 1500.0, 1750.0, 2000.0, 2001.0])
    z = z_sfc[:, None] + jnp.array([900.0, 200.0, 100.0, 5.0])
    for method, slope in ((3, np.zeros(5)), (4, np.zeros(5)), (5, [0.0, 0.0, 0.28, 0.0, 0.0])):
        got = jax.grad(lambda s, m=method: pm.icon_pmsl_ifs_levels(z, s, m)[2].sum())(z_sfc)
        np.testing.assert_allclose(got, slope, rtol=1e-14)
