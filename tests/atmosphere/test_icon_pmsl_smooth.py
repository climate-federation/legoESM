"""RULE 5 tests of the smooth default of the ICON sea level pressure kernels.

* HARD LIMIT: every width 0 is ICON, bitwise (test_icon_pmsl_oracle.py).
* GAP: per banked column, each width field alone at its default and all together against the
  hard limit, stored in icon_pmsl_smooth_gaps.json (port/smooth_gaps.py --write).
* GRADIENT: at the default, on the ``smooth_bands`` columns, which sit 0.3 and 0.7 of the way
  into the smoothing band of the switch their label names.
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
    a = jnp.ones(1)
    for name in sg.DEFAULT:
        with pytest.raises(ValueError, match=name):
            pm.icon_pmsl_gme(a, a, a, a, pm.IconPmslConfig(**{name: -0.1}))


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
