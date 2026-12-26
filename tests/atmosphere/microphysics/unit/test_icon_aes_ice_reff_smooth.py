"""RULE 5 tests of the ICON AES ice-radius port's differentiable default.

* HARD LIMIT: all widths 0 is bitwise the compiled oracle
  (test_icon_aes_ice_reff.py::test_icon_aes_ice_reff_oracle_bitwise).
* GAP: per fixture point, one width at its default (and all of them) against the hard limit,
  stored in icon_aes_ice_reff_smooth_gaps.json (port/smooth_gaps.py --write).
* GRADIENT: at the default, inside each switch's band and outside it, check_grads and a
  derivative that is finite, not zero and not the one with that switch hard.
Plus finite derivatives at the degenerate points and closed-form derivatives elsewhere (float64
and float32), and jit == eager.
"""
import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aes_ice_reff as air  # noqa: E402

PV = Path(__file__).resolve().parents[4] / ".physics-validator" / "icon_oracle" / "aes_snow_ice_reff"
GAPS = json.loads(Path(__file__).with_name("icon_aes_ice_reff_smooth_gaps.json").read_text())
DEFAULT = air.IconAesSnowIceReffConfig()
HARD = air.IconAesSnowIceReffConfig(**air.ICON_AES_SNOW_ICE_REFF_HARD_LIMIT)
C = air.icon_aes_ice_reff_constants()
CASES = ("grid", "random", "thresholds", "eps_observable", "subnormal")
SWITCH_OUTPUT = {"presence_width": "ice_reff_moss", "temperature_width_K": "ice_x", "limiter_rel_width": "ice_x"}


def test_defaults_and_hard_limit():
    assert DEFAULT._asdict() == {"presence_width": 1e-9, "temperature_width_K": 0.1, "limiter_rel_width": 0.01}
    assert air.ICON_AES_SNOW_ICE_REFF_HARD_LIMIT == dict.fromkeys(DEFAULT._fields, 0.0)
    assert set(GAPS) == set(DEFAULT._fields) | {"all_default"} and all(set(g) == set(CASES) for g in GAPS.values())
    for width in (-0.1, 1.001):
        bad = DEFAULT._replace(limiter_rel_width=width)
        with pytest.raises(ValueError, match="limiter_rel_width"):
            air.icon_aes_ice_reff_moss(C, 1.0, 1e-5, bad)
        with pytest.raises(ValueError, match="limiter_rel_width"):
            air.icon_aes_ice_x(C, 250.0, 1.0, 1e-5, bad)
    # at the widest band allowed the mass of positive ice is still positive below tmelt
    for dtype in (jnp.float64, jnp.float32):
        temp = jnp.linspace(150.0, 273.0, 124, dtype=dtype)
        x = air.icon_aes_ice_x(C, temp, 1.0, 1e-5, DEFAULT._replace(limiter_rel_width=1.0))
        assert x.dtype == dtype and np.all(np.asarray(x) > 0.0)


@pytest.mark.parametrize("field", sorted(GAPS))
def test_gap_per_point_is_the_recorded_one(icon_gaps, field):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked" / "fixtures", "--write")[field]
    for case in CASES:
        assert set(got[case]) == {"ice_reff_moss", "ice_x"}
        for out, gap in got[case].items():
            icon_gaps.check(gap, GAPS[field][case][out])
    # each switch moves its own output on some fixture point and leaves the other alone
    if field in SWITCH_OUTPUT:
        moved = {out for case in CASES for out, gap in got[case].items() if gap}
        assert moved == {SWITCH_OUTPUT[field]}


def _band(field):
    """(f, x): the output of the switch ``field``, divided by a fixed size, as a function of its
    state variable ``x`` in units of the band (vote P9); three points inside, one outside."""
    if field == "presence_width":       # x = rho qi / width, band 0 < x < 1
        q = DEFAULT.presence_width / 0.5
        return (lambda x, cfg: air.icon_aes_ice_reff_moss(C, 0.5, q * x, cfg) / 1e-6), jnp.array([0.25, 0.5, 0.9, 1.5])
    if field == "temperature_width_K":  # x = (tmelt - temp) / width, band 0 < x < 1
        base, dt, x = C["tmelt"], -DEFAULT.temperature_width_K, jnp.array([0.1, 0.5, 0.9, 2.0])
    else:                               # around 5 EXP(0.304 (tmelt - T)) = nimax, band about -1 < x < 1
        base = C["tmelt"] - np.log(C["in_nimax"] / C["in_a"]) / C["in_b"]
        dt, x = DEFAULT.limiter_rel_width / C["in_b"], jnp.array([-0.6, 0.0, 0.6, 1.5])
    size = float(air.icon_aes_ice_x(C, base - 0.2, 0.5, 1e-5, HARD))
    return (lambda x, cfg: air.icon_aes_ice_x(C, base + dt * x, 0.5, 1e-5, cfg) / size), x


@pytest.mark.parametrize("field", DEFAULT._fields)
def test_gradients_through_each_switch_at_the_default(field):
    f, x = _band(field)
    check_grads(lambda v: f(v, DEFAULT), (x,), order=1, modes=["fwd", "rev"], eps=1e-6, atol=1e-6, rtol=1e-6)
    grad = np.asarray(jax.grad(lambda v: f(v, DEFAULT).sum())(x))
    hard = np.asarray(jax.grad(lambda v: f(v, DEFAULT._replace(**{field: 0.0})).sum())(x))
    assert np.isfinite(grad).all() and np.all(np.abs(grad[:3]) > 1e-3), grad
    assert np.all(np.abs(grad - hard)[:3] > 1e-3), (grad, hard)     # inside the band: carried by the switch
    np.testing.assert_allclose(grad[3], hard[3], rtol=1e-12)        # outside it: ICON's derivative


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_derivatives_are_finite_at_the_degenerate_points(dtype):
    q = jnp.array([0.0, -0.0, -1e-6, 1e-30, 1e-5], dtype)
    tm = C["tmelt"]
    temp = jnp.array([tm, tm + 10.0, tm - 0.05, tm - 0.05, 230.0], dtype)
    rho = jnp.ones_like(q)

    def total(fn, cfg):
        return lambda *a: fn(C, *a, cfg).sum()
    for fn, args in ((air.icon_aes_ice_reff_moss, (rho, q)), (air.icon_aes_ice_x, (temp, rho, q))):
        assert fn(C, *args).dtype == dtype
        for g in jax.grad(total(fn, DEFAULT), argnums=tuple(range(len(args))))(*args):
            assert g.dtype == dtype and np.isfinite(np.asarray(g)).all()
    # control: ICON's hard form has no usable derivative without ice
    assert not np.isfinite(np.asarray(jax.grad(total(air.icon_aes_ice_reff_moss, HARD), argnums=1)(rho, q))[0])


@pytest.mark.parametrize("dtype, rtol", [(jnp.float64, 1e-10), (jnp.float32, 1e-4)])
def test_derivatives_equal_their_closed_form(dtype, rtol):
    """All derivatives of the default against the formulas differentiated by hand, away from the
    bands at tmelt and at the ice-number cap: ordinary air, and corners of the range named in
    the module docstring, where a float32 derivative that underflows to 0 is finite and wrong."""
    temp = np.array([230.0, 260.0, 230.0, 0.0, 260.0, 0.0])
    rho = np.array([1.0, 1.0, 1e-4, 1e-4, 1e-4, 1e6])
    q = np.array([1e-5, 1e-5, 1e-18, 1e-18, 1e-18, 1e-5])
    eps = float(np.float32(1e-8))
    x = rho * q                                             # Moss: a function of rho qi only
    r = 83.8e-6 * (1000.0 * x) ** 0.216
    t = np.minimum(x / DEFAULT.presence_width, 1.0)         # its weight t**2 (3 - 2 t)
    slope = 6.0 * t * (1.0 - t) / DEFAULT.presence_width * (r - eps) + t * t * (3.0 - 2.0 * t) * 0.216 * r / x
    cooper = 5.0 * np.exp(0.304 * (C["tmelt"] - temp))
    n = np.minimum(250.0e3, cooper) / rho                   # ice number per kg of air
    want = {air.icon_aes_ice_reff_moss: (q * slope, rho * slope),
            air.icon_aes_ice_x: (np.where(cooper < 250.0e3, 0.304, 0.0) * q * n / (n + eps) ** 2,
                                 q * n / rho / (n + eps) ** 2, 1.0 / (n + eps))}
    for fn, args in ((air.icon_aes_ice_reff_moss, (rho, q)), (air.icon_aes_ice_x, (temp, rho, q))):
        args = [jnp.asarray(a, dtype) for a in args]
        grad = jax.grad(lambda *a: fn(C, *a, DEFAULT).sum(), argnums=tuple(range(len(args))))(*args)
        for g, w in zip(grad, want[fn], strict=True):
            np.testing.assert_allclose(np.asarray(g, np.float64), w, rtol=rtol, atol=0.0)


@pytest.mark.parametrize("config", [HARD, DEFAULT], ids=["hard", "default"])
def test_jit_equals_eager(config):
    z = np.load(PV / "banked" / "fixtures" / "thresholds.npz")
    temp, rho, q = (jnp.asarray(np.append(z[f"in_{k}"], extra)) for k, extra in    # + one point per band
                    (("temp", [250.0, C["tmelt"] - 0.05, 237.5586]), ("rho", [1.0] * 3), ("q", [5e-10, 1e-5, 1e-5])))
    for fn, args in ((air.icon_aes_ice_reff_moss, (rho, q)), (air.icon_aes_ice_x, (temp, rho, q))):
        fn = partial(fn, config=config)
        np.testing.assert_allclose(np.asarray(jax.jit(fn)(C, *args)), np.asarray(fn(C, *args)), rtol=1e-12, atol=0.0)
