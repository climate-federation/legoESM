"""ICON 2026.10 stochastic pattern generator against the compiled-ICON fixtures.

Hard form only (stage B of the port): bitwise on every banked array, and the controls that show the
comparison can fail.  Fixtures and rules: ``.physics-validator/icon_oracle/nwp_stoch_pattern_generator``
(RULES.md).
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
from legoesm.atmosphere.physics import icon_stoch_pattern as sp

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_stoch_pattern_generator"
XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
N_ARRAYS = 507
HARD_RESULT = ("RESULT port-vs-oracle (hard, libm=True, ftz=True, mutant=None): 19 cases, 507 arrays, 398935 values, "
               "507 arrays BITWISE, 0 differ; 635 expected values are ICON's in flush-to-zero mode")

_spec = importlib.util.spec_from_file_location("stoch_pattern_compare_port", PV / "port" / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)


def _compare(*args):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA)
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(PV / "banked"), *args],
                          env=env, capture_output=True, text=True)


def test_icon_stoch_pattern_hard_form_bitwise():
    result = _compare()
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert HARD_RESULT in result.stdout, result.stdout[-2000:]


# one changed operation of the port -> number of arrays that stop being bitwise, some of them, and a part of
# the scheme that must stay bitwise (job 11942825)
MUTANT_ARRAYS = {
    "spectrum_order": (40, ("sph_five_scales_nstep3/sigma", "sph_reinit/sigma"), "fou_"),
    "step_phi_single": (18, ("sph_five_scales_nstep3/rcoeff_real[3]", "sph_reinit/rcoeff_real[4]"), "rcoeff_real[0]"),
    "box_muller_pair": (177, ("kernel_box_muller/normals", "sph_default/rcoeff_real[0]"), "/sigma"),
    "packing_halves": (176, ("kernel_box_muller/pack_real", "fou_one_pattern/rcoeff_real[0]"), "/normals"),
    "packing_length": (88, ("sph_default/rcoeff_imag[0]", "sph_reinit/rcoeff_imag[4]"), "fou_"),
    "skip_abs": (14, ("fou_threshold/spg[0]", "fou_two_patterns_two_scales/spg[2]"), "sph_"),
    "plm_index": (38, ("sph_default/spg[0]", "sph_full_band/spg[0]"), "fou_"),
    "plmon_factor": (43, ("kernel_plmon/l10", "kernel_plmon/l250", "sph_default/spg[0]"), "rcoeff"),
}


@pytest.mark.parametrize("mutant", sorted(MUTANT_ARRAYS))
def test_icon_stoch_pattern_one_site_mutant_fails(mutant):
    result = _compare("--mutant", mutant)
    assert result.returncode == cp.MISMATCH_EXIT, result.stdout[-4000:] + result.stderr[-4000:]
    n_diff, tags, untouched = MUTANT_ARRAYS[mutant]
    assert f"{N_ARRAYS - n_diff} arrays BITWISE, {n_diff} differ" in result.stdout, result.stdout[-2000:]
    differ = {line.split(": DIFF")[0] for line in result.stdout.splitlines() if ": DIFF" in line}
    assert set(tags) <= differ
    assert not [tag for tag in differ if untouched in tag]


def _setup(n_patterns=1, **config):
    config = sp.IconStochPatternConfig(n_patterns, **config)
    return config, sp.icon_stoch_pattern_setup(config, 360.0)


FIVE = dict(length_scale_m=(2.0e6, 1.5e6, 1.0e6, 8.0e5, 5.0e5), n_modes=(4, 4, 4, 4, 4),
            time_scale_s=(21600.0, 14400.0, 10800.0, 7200.0, 4400.0), variance=(0.3, 0.2, 0.2, 0.2, 0.1))


def test_icon_stoch_pattern_held_calls():
    """Between two draws the coefficients and the pattern stay as they are and the uniforms are not read."""
    config, setup = _setup(5, **FIVE)
    assert setup.nstep == 3
    spectrum = sp.icon_stoch_pattern_spectrum(setup, config)
    lat, lon = np.array([[-1.0, 0.0], [0.4, 1.5]]), np.array([[0.0, 1.0], [2.0, -3.0]])
    basis = sp.icon_stoch_pattern_basis(setup, lat, lon)
    key = jax.random.PRNGKey(0)
    uniforms = jax.random.uniform(key, (5, sp.icon_stoch_pattern_draws(setup)), jnp.float32, minval=0.01)
    carry = sp.icon_stoch_pattern_init(setup, spectrum, uniforms)
    first = pattern = sp.icon_stoch_pattern_synthesis(setup, basis, carry, jnp.full((5, 2, 2), 7.0))
    assert pattern.shape == (5, 2, 2) and np.all(np.isfinite(pattern)) and not np.any(np.asarray(pattern) == 7.0)
    for call in range(1, 4):
        given = uniforms if call == 3 else jnp.full_like(uniforms, jnp.nan)
        carry = sp.icon_stoch_pattern_step(setup, spectrum, carry, given)
        pattern = sp.icon_stoch_pattern_synthesis(setup, basis, carry, pattern)
        assert int(carry.ntime) == call and np.all(np.isfinite(pattern))
        assert np.array_equal(pattern, first) == (call < 3)


def test_icon_stoch_pattern_no_mode_count_means_the_whole_band():
    """:246-248: from a third of the dominant wave number to 250, for the entry of the scale itself."""
    _, setup = _setup(length_scale_m=(1.0e5,), n_modes=(0,))
    assert (setup.nstart, setup.nend) == ((30,), (250,))                          # as in the fixture sph_full_band
    assert setup == _setup(length_scale_m=(1.0e5,), n_modes=(0, 50))[1]


def test_icon_stoch_pattern_correlation_of_one():
    """A time scale of 1e9 steps: the correlation rounds to 1, all amplitudes are 0 and the band starts at 1 (:231-255).
    One mode: ICON runs with an empty band and gives a map of 0.  More modes: 0 / 0, NaN as in ICON.  Band, numbers drawn
    and maps are those of the compiled ICON for the same settings (not banked; job 11945364, RULES.md)."""
    lat, lon = np.array([-0.5 * np.pi, 0.0, 1.0]), np.array([0.0, 1.0, 2.0])
    for n_modes, nend, nlen, size in ((1, 0, 2, 0), (4, 2, 7, 5)):
        config = sp.IconStochPatternConfig(1, time_scale_s=(1.0e9,), n_modes=(n_modes,))
        setup = sp.icon_stoch_pattern_setup(config, 1.0)
        assert (setup.nstart, setup.nend, setup.nlen) == ((1,), (nend,), (nlen,))
        uniforms = jnp.full((1, 2 * nlen), 0.3, jnp.float32)
        spectrum = sp.icon_stoch_pattern_spectrum(setup, config)
        carry = sp.icon_stoch_pattern_step(setup, spectrum, sp.icon_stoch_pattern_init(setup, spectrum, uniforms), uniforms)
        pattern = sp.icon_stoch_pattern_synthesis(setup, sp.icon_stoch_pattern_basis(setup, lat, lon), carry, jnp.full((1, 3), 7.0))
        assert spectrum.phi.shape == (size,) and carry.real.dtype == jnp.float32
        assert np.all(np.isnan(pattern)) if size else np.all(np.asarray(pattern) == 0.0)


def test_icon_stoch_pattern_places_not_given_count_as_zero():
    """ICON takes the smallest of all five time scales, so fewer than five scales give a step interval of 1."""
    short = dict(length_scale_m=(1.0e6, 8.0e5), time_scale_s=(9000.0, 7200.0), variance=(0.3, 0.2), n_modes=(4, 4))
    padded = {k: v + (0,) * 3 for k, v in short.items()}
    assert _setup(2, **short)[1] == _setup(2, **padded)[1]
    assert _setup(2, **short)[1].nstep == 1


def test_icon_stoch_pattern_setup_is_a_static_argument():
    config, setup = _setup()
    assert hash(setup) == hash(sp.icon_stoch_pattern_setup(config, 360.0))
    assert (setup.nstart, setup.nend, setup.nlen, setup.nstep) == ((1,), (34,), (631,), 1)
    draws = jax.jit(lambda s, x: x + sp.icon_stoch_pattern_draws(s), static_argnums=0)(setup, 0)
    assert int(draws) == 2 * 631


def test_icon_stoch_pattern_spectrum_is_traceable_in_the_variance():
    """Coefficients go with the root of the variance, so d(sum of squares) / d(variance) = sum / variance."""
    config, setup = _setup()
    uniforms = np.random.default_rng(1).integers(1, 2**24, (1, 2 * 631)).astype(np.float32) * np.float32(2.0**-24)

    def power(variance):
        spectrum = sp.icon_stoch_pattern_spectrum(setup, config._replace(variance=(variance,)))
        carry = sp.icon_stoch_pattern_init(setup, spectrum, uniforms)
        return jnp.sum(carry.real.astype(float) ** 2 + carry.imag.astype(float) ** 2)

    value, slope = jax.value_and_grad(power)(0.7)
    assert value > 0
    np.testing.assert_allclose(slope, value / 0.7, rtol=1e-5)


def test_icon_stoch_pattern_step_interval_is_computed_in_double():
    """:176 truncates 4320 / (4 * 360.000001) = 2.99999999 to 2; float32 time scales must not make it 3."""
    scales = dict(FIVE, time_scale_s=(jnp.float32(4320.0),) * 5)
    assert np.float32(4320.0) / np.float32(4.0 * 360.000001) == 3.0
    assert sp.icon_stoch_pattern_setup(sp.IconStochPatternConfig(5, **scales), 360.000001).nstep == 2


def test_icon_stoch_pattern_divides_the_length_in_double():
    """ICON squares length / radius in double (:193); a float32 length must not make that single."""
    config, setup = _setup(length_scale_m=(jnp.float32(6371230.0),))                  # exact in single
    ratio = 6371230.0 / setup.reference_length_m
    in_single = np.float32(6371230.0) / np.float32(setup.reference_length_m)
    kappa = sp._scale_parameters(config, 0, setup.dtime_s, setup.nstep, setup.reference_length_m)[0]
    assert kappa == np.float32(ratio * ratio) * np.float32(0.5) != in_single * in_single * np.float32(0.5)


def test_icon_real_times_complex_keeps_signed_zeros_and_poisons_infinities():
    """gfortran forms (r + 0i) * (a + bi) with all four products."""
    zero_real, zero_imag = sp._times(jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0))
    assert zero_real == 0.0 and np.signbit(zero_real) and zero_imag == 0.0 and not np.signbit(zero_imag)
    real, imag = sp._times(jnp.float32(2.0), jnp.float32(jnp.inf), jnp.float32(1.0))
    assert np.isposinf(real) and np.isnan(imag)


def test_icon_stoch_pattern_rejects_wrong_settings():
    with pytest.raises(ValueError, match="n_patterns must be"):
        _setup(0)
    with pytest.raises(ValueError, match="n_patterns must be"):
        _setup(6)
    with pytest.raises(ValueError, match="at most 5 scales"):
        _setup(1, n_modes=(1, 0, 0, 0, 0, 0))
    two = dict(length_scale_m=(1.0e6, 5.0e5), time_scale_s=(3600.0, 1800.0), variance=(0.5, 0.5), n_modes=(4, 4))
    assert len(_setup(3, **two)[1].nend) == 2
    for bad in (dict(time_scale_s=(0.0,)), dict(variance=(1.0, 1.0)), dict(length_scale_m=(0.0,)), two,
                dict(length_scale_m=(0.0,), time_scale_s=(0.0,), variance=(0.0,))):
        with pytest.raises(ValueError, match="must be positive"):
            _setup(1, **bad)                                                     # `two`: one pattern counts one scale
    for name in ("length_scale_m", "time_scale_s", "variance"):                  # a 0 between the used entries
        with pytest.raises(ValueError, match="must be positive"):
            _setup(3, **dict(two, **{name: (two[name][0], 0.0, two[name][1])}))
    with pytest.raises(TypeError, match="integer"):
        _setup(1, n_modes=(0.9,))                                                # not the whole band
    with pytest.raises(ValueError, match="need box"):
        sp.icon_stoch_pattern_setup(sp.IconStochPatternConfig(1), 360.0, limited_area=True)
    with pytest.raises(ValueError, match="positive number of modes"):
        sp.icon_stoch_pattern_setup(sp.IconStochPatternConfig(1, n_modes=(0,)), 360.0, limited_area=True,
                                    box=(0.7, 1.0, 0.0, 0.3))
    config, setup = _setup()
    spectrum = sp.icon_stoch_pattern_spectrum(setup, config)
    with pytest.raises(ValueError, match="uniforms must have shape"):
        sp.icon_stoch_pattern_init(setup, spectrum, jnp.zeros((1, 10)))
    with pytest.raises(ValueError, match="even number"):
        sp.icon_box_muller(jnp.full(3, 0.5, jnp.float32), 0.0)
    for doubles in (jnp.full(4, 0.5), np.full(4, 0.5), [0.5, 0.5]):
        with pytest.raises(ValueError, match="must be a float32 array"):
            sp.icon_box_muller(doubles, 0.0)
    jax.config.update("jax_enable_x64", False)                                   # jnp.asarray would round silently
    try:
        with pytest.raises(ValueError, match="must be a float32 array"):
            sp.icon_box_muller(np.full(4, np.nextafter(1.0, 0.0)), 0.0)
    finally:
        jax.config.update("jax_enable_x64", True)
    with pytest.raises(ValueError, match="must lie in"):
        sp.icon_stoch_pattern_basis(setup, [np.nextafter(0.5 * np.pi, 2.0) + 1e-15], [0.0])
    with pytest.raises(ValueError, match="must lie in"):                          # the pole in single precision
        sp.icon_stoch_pattern_basis(setup, np.array([0.5 * np.pi], np.float32), [0.0])
    with pytest.raises(ValueError, match="one shape"):
        sp.icon_stoch_pattern_basis(setup, [0.0, 1.0], [0.0])
    basis = sp.icon_stoch_pattern_basis(setup, [0.0, 1.0], [0.0, 1.0])
    carry = sp.IconStochPatternCarry(jnp.zeros((1, 629)), jnp.zeros((1, 629)), jnp.int32(0))
    with pytest.raises(ValueError, match="pattern must have shape"):
        sp.icon_stoch_pattern_synthesis(setup, basis, carry, jnp.zeros((2, 1)))
    two = jnp.zeros((2, 629))
    for wrong in (carry, carry._replace(real=two), carry._replace(imag=two)):   # else one row is given to both patterns
        with pytest.raises(ValueError, match="coefficients must have shape"):
            sp.icon_stoch_pattern_synthesis(_setup(2)[1], basis, wrong, jnp.zeros((2, 2)))


def test_icon_plmon_rejects_what_icon_reports_as_error():
    z = np.load(PV / "banked" / "kernel_plmon.npz")
    assert [int(z[f"out_error_{k}"]) for k in ("negative_degree", "argument_above_one", "bad_phase")] == [2, 2, 2]
    for args, text in (((-1, 0.5), "lmax"), ((10, 1.0 + 2.0**-52), "must lie in"), ((10, 0.5, 0), "csphase"),
                       ((10, 0.5, 1, 2), "cnorm")):
        with pytest.raises(ValueError, match=text):
            sp.icon_plmon(*args)


def test_compare_report_sees_every_kind_of_difference(capsys):
    """Bitwise = same type, shape, bits and signs of zero; a NaN only has to be at the same place."""
    icon = np.array([[0.0, 1.0], [2.0, -3.0]], dtype=np.float32)
    good = cp.Report()
    good.array("same", icon, icon.copy())
    good.array("nan", np.array([np.nan, 1.0]), np.array([-np.nan, 1.0]), finite=False)
    assert (good.arrays, good.bad, good.schema) == (2, 0, 0)
    last_bit, sign = icon.copy(), icon.copy()
    last_bit[1, 0] = np.nextafter(np.float32(2.0), np.float32(3.0))
    sign[0, 0] = -0.0
    for wrong in (last_bit, sign):
        rep = cp.Report()
        rep.array("wrong", icon, wrong)
        assert (rep.bad, rep.schema) == (1, 0)
    for wrong in (icon.astype(np.float64), icon[:1], icon[None], np.where(icon == 1.0, np.nan, icon).astype(np.float32)):
        rep = cp.Report()
        rep.array("wrong", icon, wrong)
        assert rep.schema == 1
    band = (np.array([0, 1]), np.array([1, 0]))
    assert cp.in_band(np.array([[0.0, 5.0], [6.0, 0.0]]), band).tolist() == [5.0, 6.0]
    with pytest.raises(AssertionError, match="outside the band"):
        cp.in_band(np.array([[0.0, 5.0], [6.0, 7.0]]), band)
    capsys.readouterr()
