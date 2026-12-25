"""RULE 5 tests of the smooth default of the ICON stochastic pattern generator, and of the module as shipped.

The scheme has one branch on traced state: a Fourier mode is added only if its real or its imaginary part
exceeds 1e-16.

* HARD LIMIT: bitwise the compiled ICON (test_icon_stoch_pattern_oracle.py).
* GAP: per banked map cell, the default against ICON, stored in icon_stoch_pattern_smooth_gaps.json
  (``port/smooth_gaps.py``); coefficients and maps made of spherical harmonics have none.
* GRADIENT: check_grads through the ramp, and through the whole chain.
Plus the smallest uniform random number, XLA's own functions, x64 off, and jit == eager.
"""
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics import icon_stoch_pattern as sp

from legoesm import constants

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_stoch_pattern_generator"
_spec = importlib.util.spec_from_file_location("stoch_pattern_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

GAPS = json.loads(Path(__file__).with_name("icon_stoch_pattern_smooth_gaps.json").read_text())
HARD = sp.ICON_STOCH_PATTERN_HARD_LIMIT
WIDTH, FLOOR = sg.DEFAULT["comparison_rel_width"], sg.DEFAULT["uniform_floor"]
THRESHOLD = 1.0e-16
SHIPPED_REL = 1.0e-6                 # XLA's own exp / log / sin / cos, vote V7
NO_X64_REL = 1.0e-4                  # x64 off, vote C8


def test_defaults_and_hard_limit():
    assert sg.DEFAULT == {"comparison_rel_width": 0.01, "uniform_floor": 2.0**-24}
    assert HARD == dict.fromkeys(sg.DEFAULT, 0.0)
    setup = sp.icon_stoch_pattern_setup(sp.IconStochPatternConfig(1), 360.0)
    assert (setup.comparison_rel_width, setup.uniform_floor) == (WIDTH, FLOOR)
    other = sp.IconStochPatternConfig(1, uniform_floor=2.0**-25)
    assert sp.icon_stoch_pattern_setup(other, 360.0) == setup._replace(uniform_floor=2.0**-25)
    for name, bad in (("comparison_rel_width", (-0.1, float("nan"), float("inf"), False, 1.0, 1.5)),
                      ("uniform_floor", (-0.1, float("nan"), 1.0, 1.0 - 1e-12, 1e-50))):
        for value in bad:
            with pytest.raises(ValueError, match=name):
                sp.icon_stoch_pattern_setup(sp.IconStochPatternConfig(1, **{name: value}), 360.0)


def _in_ramp(real, imag):
    """Modes that ICON adds and the default adds with less than full weight."""
    modulus = np.sqrt(real * real + imag * imag + THRESHOLD**2)
    outside = [(x <= THRESHOLD) | (x - THRESHOLD < WIDTH * modulus) for x in (real, imag)]
    return outside[0] & outside[1] & ((real > THRESHOLD) | (imag > THRESHOLD))


def test_gap_per_cell_is_the_recorded_one(icon_gaps):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked")
    assert set(got) == set(GAPS) == {p.stem for p in (PV / "banked").glob("*.npz")} - set(sg.cp.KERNELS)
    for case, gap in got.items():
        icon_gaps.check(gap, GAPS[case])


def test_gaps_are_where_a_mode_lies_in_the_ramp():
    """Non-vacuity: a synthesis has recorded gaps exactly if one of its modes is inside the ramp."""
    seen = 0
    for case, gap in GAPS.items():
        with np.load(PV / "banked" / f"{case}.npz") as z:
            fourier, rcoeff, ops, n_scales = z["out_lfourier"], z["out_rcoeff"], z["set_ops"].tolist(), int(z["out_nscales"])
        states = [ops[:k].count("init") + ops[:k].count("step") - 1 for k, op in enumerate(ops) if op == "syn"]
        inside = set()
        for synthesis, state in enumerate(states):
            c = rcoeff[state].reshape(-1, n_scales, *rcoeff.shape[2:])                      # pattern, scale, n, m
            inside |= {f"{synthesis}:{i}" for i in np.flatnonzero(_in_ramp(c.real, c.imag).any(axis=(1, 2, 3)))}
        assert {k.rsplit(":", 1)[0] for k in gap} == (inside if fourier else set()), case
        seen += len(gap)
    assert seen > 0


# ---- gradients ----
BOX = (0.7, 1.0, 0.0, 0.3)
LAT, LON = np.array([0.72, 0.8, 0.85, 0.97]), np.array([0.05, 0.11, 0.2, 0.26])


def _fourier(n_modes, **config):
    config = sp.IconStochPatternConfig(1, n_modes=(n_modes,), **config)
    setup = sp.icon_stoch_pattern_setup(config, 360.0, limited_area=True, box=BOX)
    return config, setup, sp.icon_stoch_pattern_basis(setup, LAT, LON)


def _ramp_part(fraction, other):
    """The part that lies ``fraction`` of the way into its ramp when the other part is ``other`` (width << 1)."""
    x = 0.0
    for _ in range(50):
        x = THRESHOLD + fraction * WIDTH * np.sqrt(x * x + other * other + THRESHOLD**2)
    return x


# (real, imaginary part) of 3 x 3 modes; the first five have one part in the ramp, the sixth is left out by ICON
IN_RAMP = [("real", 0.3), ("real", 0.7), ("imag", 0.3), ("imag", 0.7), ("real", 0.5)]
MODES = np.array([(_ramp_part(f, -1.0), -1.0) if part == "real" else (-1.0, _ramp_part(f, -1.0)) for part, f in IN_RAMP]
                 + [(-1.0, -0.5), (1.0, 0.5), (0.8, -0.6), (-0.6, 0.8)])


def _synthesis(setup, basis):
    def f(real, imag):
        carry = sp.IconStochPatternCarry(real, imag, jnp.int32(0))
        return sp.icon_stoch_pattern_synthesis(setup, basis, carry, jnp.zeros((1, LAT.size)))
    return f


def test_gradient_through_the_ramp():
    _, setup, basis = _fourier(3)
    real, imag = jnp.asarray(MODES.T[:, None])
    assert np.array_equal(_in_ramp(*MODES.T), np.arange(9) < 5)
    f = _synthesis(setup, basis)
    check_grads(f, (real, imag), order=1, modes=("fwd", "rev"), eps=1e-7, atol=1e-6, rtol=1e-6)

    def slopes(f):                                                                 # [part, cell, mode]
        return np.stack([np.asarray(g)[0, :, 0] for g in jax.jacrev(f, argnums=(0, 1))(real, imag)])
    smooth, hard = slopes(f), slopes(_synthesis(setup._replace(comparison_rel_width=0.0), basis))
    assert np.isfinite(smooth).all()
    for mode, (part, _) in enumerate(IN_RAMP):
        k = ("real", "imag").index(part)
        assert np.abs(smooth[k, :, mode]).max() > 1e-4
        assert np.abs(smooth - hard)[k, :, mode].max() > 1e-4                      # carried by the switch
    np.testing.assert_array_equal(smooth[:, :, 5], 0.0)                            # left out: no contribution at all
    np.testing.assert_array_equal(smooth[:, :, 6:], hard[:, :, 6:])                # outside the ramp: ICON's


def test_the_map_is_continuous_where_icon_jumps():
    """A mode with imaginary part -1 whose real part passes the threshold."""
    _, setup, basis = _fourier(1)
    x = jnp.concatenate([jnp.linspace(-1e-6, 1e-6, 3), jnp.linspace(0.0, 0.02, 2001)])

    def largest(setup):                                      # over the cells, of the change between neighbours
        f = _synthesis(setup, basis)
        y = jax.vmap(lambda re: f(re.reshape(1, 1), jnp.full((1, 1), -1.0))[0])(x)
        return float(jnp.abs(jnp.diff(y[3:], axis=0)).max()), float(jnp.abs(y[2] - y[0]).max())
    wave = float(jnp.abs(basis.sin_lon[1] * basis.sin_lat[1]).max())
    smooth, hard = largest(setup), largest(setup._replace(comparison_rel_width=0.0))
    assert smooth[1] < 1e-5 * wave and hard[1] > 0.99 * wave
    assert smooth[0] < 0.003 * wave                          # 1.5 / 0.01 per unit, steps of 1e-5


def test_the_slope_is_continuous_where_the_other_part_changes_sign():
    """Real part 0.5 % above 1e-16, inside the ramp also for an imaginary part of 0; measured against
    |re| + |im| instead of the modulus the slope would jump there by 0.7 of the wave (vote C1)."""
    _, setup, basis = _fourier(1)
    slope = jax.jacrev(_synthesis(setup, basis), argnums=1)
    below, above = (np.asarray(slope(jnp.full((1, 1), 1.005e-16), jnp.full((1, 1), im)))[0, :, 0, 0] for im in (-1e-22, 1e-22))
    assert np.abs(below).max() > 1e-4
    np.testing.assert_allclose(above, below, rtol=0.0, atol=1e-4)


def test_single_precision_keeps_small_weights():
    """At the corner of the box the map is weight * real part; a weight of 3e-10 must not round to 0."""
    _, setup, _ = _fourier(1)
    basis = sp.icon_stoch_pattern_basis(setup, BOX[:1], BOX[2:3])
    slopes = []
    for dtype in (jnp.float32, jnp.float64):
        def f(real):
            carry = sp.IconStochPatternCarry(real, jnp.full((1, 1), -1.0, dtype), jnp.int32(0))
            return sp.icon_stoch_pattern_synthesis(setup, basis, carry, jnp.zeros((1, 1)))[0, 0]
        slopes.append([float(jax.grad(f)(jnp.full((1, 1), x, dtype))[0, 0]) for x in (1e-7, 1e-5, 3e-3, 7e-3)])
    assert min(slopes[1]) > 0.0
    np.testing.assert_allclose(slopes[0], slopes[1], rtol=1e-3)


@pytest.mark.parametrize("limited_area, reference_lengths", [(False, 8.0), (True, 1.5)], ids=["spherical", "fourier"])
def test_long_length_scales_have_a_derivative_in_single_precision(limited_area, reference_lengths, monkeypatch):
    """The sum of the spectrum is below 1e-19 there and its square below the single-precision numbers.  The
    amplitude of the longest wave no longer depends on the length scale, the others are far below the tolerance."""
    length = reference_lengths * constants.R_earth * (0.6 if limited_area else 1.0)        # 0.6 rad: twice the box
    config = sp.IconStochPatternConfig(1, length_scale_m=(length,), n_modes=(3,))
    setup = sp.icon_stoch_pattern_setup(config, 360.0, limited_area=limited_area, box=BOX)

    def amplitude(change):                                                         # relative change of the length scale
        return sp.icon_stoch_pattern_spectrum(setup, config._replace(length_scale_m=(length * (1.0 + change),))).amplitude
    assert np.asarray(amplitude(0.0)).max() > 0.01
    single = [np.asarray(jac(amplitude)(0.0)) for jac in (jax.jacfwd, jax.jacrev)]
    monkeypatch.setattr(sp, "_sp", lambda x: jnp.asarray(x, jnp.float64))
    double = np.asarray(jax.jacfwd(amplitude)(0.0))
    assert single[0].dtype == jnp.float32 and double.dtype == jnp.float64
    for got in single:
        np.testing.assert_allclose(got, double, rtol=0.0, atol=1e-4)


def _chain(limited_area, n_modes, double, monkeypatch):
    """Map after init and two steps as a function of relative changes of variance, length and time scale."""
    base = dict(variance=0.7, length_scale_m=2.0e5 if limited_area else 1.0e6, time_scale_s=3600.0)
    config = sp.IconStochPatternConfig(1, n_modes=(n_modes,), **{k: (v,) for k, v in base.items()})
    setup = sp.icon_stoch_pattern_setup(config, 360.0, limited_area=limited_area, box=BOX)
    basis = sp.icon_stoch_pattern_basis(setup, LAT, LON)
    shape = (3, 1, sp.icon_stoch_pattern_draws(setup))
    uniforms = np.random.default_rng(3).integers(1, 2**24, shape).astype(np.float32) * np.float32(2.0**-24)

    def f(change):
        with monkeypatch.context() as m:
            if double:                                       # for the finite differences only
                m.setattr(sp, "_sp", lambda x: jnp.asarray(x, jnp.float64))
            scales = {k: (v * (1.0 + d),) for (k, v), d in zip(base.items(), change, strict=True)}
            spectrum = sp.icon_stoch_pattern_spectrum(setup, config._replace(**scales))
            carry = sp.icon_stoch_pattern_init(setup, spectrum, uniforms[0])
            for u in uniforms[1:]:
                carry = sp.icon_stoch_pattern_step(setup, spectrum, carry, u)
            assert carry.real.dtype == (jnp.float64 if double else jnp.float32)
            return sp.icon_stoch_pattern_synthesis(setup, basis, carry, jnp.zeros((1, LAT.size)))
    return f


@pytest.mark.parametrize("limited_area", [False, True], ids=["spherical", "fourier"])
def test_gradient_through_the_whole_chain(limited_area, monkeypatch):
    at = jnp.zeros(3)
    f = _chain(limited_area, 20, True, monkeypatch)
    check_grads(f, (at,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-5, rtol=1e-5)
    want = np.asarray(jax.jacrev(f)(at))[0]                                        # [cell, scale]
    got = np.asarray(jax.jacrev(_chain(limited_area, 20, False, monkeypatch))(at))[0]
    largest = np.abs(want).max(axis=0)
    assert np.isfinite(got).all() and (largest > 1e-4).all()
    assert (np.abs(got - want) <= 1e-3 * largest).all()


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_derivatives_are_finite_at_the_threshold_and_at_zero(dtype):
    values = [0.0, -0.0, 1e-30, 1e-16, float(np.nextafter(np.float32(1e-16), np.float32(1)))]
    pairs = np.array([(a, b) for a in values for b in values])
    _, setup, basis = _fourier(5)
    real, imag = jnp.asarray(pairs.T[:, None], dtype)
    f = _synthesis(setup, basis)
    out, vjp = jax.vjp(f, real, imag)
    tangent = jax.jvp(f, (real, imag), (jnp.ones_like(real), jnp.ones_like(imag)))[1]
    for a in (out, tangent, *vjp(jnp.ones_like(out))):
        assert np.isfinite(np.asarray(a)).all()


@pytest.mark.parametrize("real, imag", [(np.nan, np.nan), (np.inf, np.nan), (-np.inf, -1.0)])
def test_a_coefficient_that_is_not_finite_shows_in_the_map(real, imag):
    """ICON leaves out a mode if both tests are false, which they are for NaN."""
    _, setup, basis = _fourier(1)
    args = jnp.full((1, 1), real), jnp.full((1, 1), imag)
    assert not np.isfinite(_synthesis(setup, basis)(*args)).any()
    hard = _synthesis(setup._replace(comparison_rel_width=0.0), basis)(*args)
    assert (np.asarray(hard) == 0.0).all() if real != np.inf else not np.isfinite(hard).any()


# ---- the smallest uniform random number ----
def test_a_uniform_of_zero_is_the_smallest_non_zero_one():
    """ICON gives infinite or NaN normals there; every other pair of its numbers is untouched."""
    step = np.float32(2.0**-24)
    first = np.array([0.0, step, 2 * step, 0.3, 1 - step], dtype=np.float32)
    u = np.stack([np.repeat(first, 3), np.tile(np.array([0.0, 0.25, 0.7], np.float32), 5)], axis=-1).reshape(-1)
    got, icon = (np.asarray(sp.icon_box_muller(u, floor)).reshape(5, 3, 2) for floor in (FLOOR, 0.0))
    assert not np.isfinite(icon[0]).all(axis=-1).any()
    np.testing.assert_array_equal(got[0], icon[1])
    np.testing.assert_array_equal(got[1:], icon[1:])
    assert np.abs(got).max() < 5.8                           # sqrt(-2 log 2^-24) = 5.77


def test_a_uniform_of_zero_does_not_poison_the_run():
    config, setup, basis = _fourier(3)
    uniforms = np.full((1, sp.icon_stoch_pattern_draws(setup)), 0.1, dtype=np.float32)
    uniforms[0, 0] = 0.0

    def total(variance, setup):
        spectrum = sp.icon_stoch_pattern_spectrum(setup, config._replace(variance=(variance,)))
        carry = sp.icon_stoch_pattern_init(setup, spectrum, uniforms)
        return sp.icon_stoch_pattern_synthesis(setup, basis, carry, jnp.zeros((1, LAT.size))).sum()
    value, slope = jax.value_and_grad(total)(0.7, setup)
    assert np.isfinite(value) and np.isfinite(slope) and slope != 0.0
    assert not np.isfinite(total(0.7, setup._replace(uniform_floor=0.0)))


# ---- the module as shipped ----
def _relative_errors():
    rep = sg.Relative()
    assert len(list(sg.replay(PV / "banked", rep))) == 17
    assert all(e == 0.0 for tag, e in rep.error.items()
               if tag.rsplit("/")[-1].split("[")[0] in ("nstart", "nend", "nlen", "nstep", "nscales", "lfourier", "drew", "ntime"))
    return rep.error


def test_shipped_functions_stay_close_to_icon():
    """Hard limit with XLA's own exp / log / sin / cos under this process's flags, every array of the 17 sequences."""
    assert sp._exp is jnp.exp and sp._log is jnp.log and sp._sin is jnp.sin and sp._cos is jnp.cos
    error = _relative_errors()
    assert 0.0 < max(error.values()) < SHIPPED_REL, max(error, key=error.get)


def test_shipped_without_x64():
    """What ICON computes in double is single then."""
    jax.config.update("jax_enable_x64", False)
    try:
        error = _relative_errors()
    finally:
        jax.config.update("jax_enable_x64", True)
    assert 0.0 < max(error.values()) < NO_X64_REL, max(error, key=error.get)


@pytest.mark.parametrize("limited_area", [False, True], ids=["spherical", "fourier"])
def test_jit_equals_eager(limited_area):
    config = sp.IconStochPatternConfig(1, length_scale_m=(2.0e5,) if limited_area else (1.0e6,), n_modes=(12,))
    setup = sp.icon_stoch_pattern_setup(config, 360.0, limited_area=limited_area, box=BOX)
    basis = sp.icon_stoch_pattern_basis(setup, LAT, LON)
    uniforms = jax.random.uniform(jax.random.PRNGKey(5), (2, 1, sp.icon_stoch_pattern_draws(setup)), jnp.float32)

    def run(uniforms):
        spectrum = sp.icon_stoch_pattern_spectrum(setup, config)
        carry = sp.icon_stoch_pattern_step(setup, spectrum, sp.icon_stoch_pattern_init(setup, spectrum, uniforms[0]), uniforms[1])
        return carry.real, carry.imag, sp.icon_stoch_pattern_synthesis(setup, basis, carry, jnp.zeros((1, LAT.size)))
    for eager, jitted in zip(run(uniforms), jax.jit(run)(uniforms), strict=True):
        assert np.abs(eager).max() > 0.0
        np.testing.assert_allclose(jitted, eager, rtol=0.0, atol=SHIPPED_REL * np.abs(eager).max())
