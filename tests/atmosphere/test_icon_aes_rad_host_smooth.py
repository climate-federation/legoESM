"""RULE 5 tests of the ICON-AES radiation host layer (radiation/icon_aes_rad_host.py).

Every branch on the model state that has a width (a switch) has three tests: the hard limit is bitwise ICON on the banked
fixtures with glibc's functions and the fixed XLA flags, except one subnormal cell (test_icon_aes_rad_host.py); the gap of the smooth default per fixture case, width field, output and column is the recorded one
(icon_aes_rad_host_smooth_gaps.json, written by port/smooth_gaps.py); the derivative at the default inside the
switch's band agrees with finite differences and is not zero.  The switches and their bands are SWITCHES of
port/smooth_gaps.py.  The three tests on the droplet radius without a width (votes V35, V50, V52) are checked in
test_droplet_radius_without_cloud_is_the_table_minimum_from_both_sides.  Tolerances and samples: votes V43, V44, V54, V56, V57.
"""
import importlib.util
import json
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402
from legoesm.atmosphere.physics.radiation import icon_aes_rad_host as host  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "aes_rrtmgp_host_recipe"
SCRIPT = PV / "port" / "smooth_gaps.py"
GAPS = json.loads(Path(__file__).with_name("icon_aes_rad_host_smooth_gaps.json").read_text())

_spec = importlib.util.spec_from_file_location("rad_host_smooth_gaps", SCRIPT)
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

DEFAULT = host.IconAesRadHostConfig()
HARD = DEFAULT._replace(**host.ICON_AES_RAD_HOST_HARD_LIMIT)
WIDTHS = {"limiter_rel_width": 0.01, "temperature_width_K": 0.1, "pressure_width_Pa": 0.01, "cos_zenith_width": 1e-3,
          "presence_width": 1e-9, "positive_part_rel_width": 0.01, "vmr_width": 1e-9, "comparison_rel_width": 0.01}


@pytest.fixture(scope="module")
def measured(icon_gaps):
    return icon_gaps.measure(SCRIPT, PV / "banked")


def test_defaults_and_hard_limit():
    assert {k: getattr(DEFAULT, k) for k in host.WIDTH_FIELDS} == WIDTHS
    assert host.ICON_AES_RAD_HOST_HARD_LIMIT == dict.fromkeys(WIDTHS, 0.0)
    assert set(GAPS) == {*WIDTHS, "all"}
    assert {field for field, *_ in sg.SWITCHES.values()} == set(WIDTHS)


@pytest.mark.parametrize("arm", [*WIDTHS, "all"])
def test_default_gap_per_case_and_column_is_the_recorded_one(arm, measured, icon_gaps):
    assert measured[arm].keys() == GAPS[arm].keys()
    for case, recorded in GAPS[arm].items():
        assert measured[arm][case].keys() == recorded.keys(), case
        for output, columns in recorded.items():
            icon_gaps.check(measured[arm][case][output], columns)


@pytest.mark.parametrize("name", sorted(sg.SWITCHES))
def test_gap_of_every_switch_is_recorded_inside_its_band(name):
    """Non-vacuous: the four probe points differ from the hard form under the switch's own width field, and under
    no other."""
    field = sg.SWITCHES[name][0]
    assert set(GAPS[field][f"probe_{name}"]["value"]) == {"0", "1", "2", "3"}
    for other in set(WIDTHS) - {field}:
        assert GAPS[other][f"probe_{name}"] == {}, other


def test_every_ozone_input_mode_has_the_smooth_floor():
    x = sg.band_points("o3_input_floor")
    four, five, six = (host.gas_profiles(DEFAULT._replace(irad_o3=i), 0.0 * x + 5e4, x, o3_vmr=x)["o3"] for i in (4, 5, 6))
    assert np.all(np.asarray(four) < x)
    np.testing.assert_array_equal(five, four)
    np.testing.assert_array_equal(six, four)


def _in_band(name, cfg):
    """The switch as a function of the position in its band (0, 1 = the joins), scaled to O(1)."""
    fn = sg.SWITCHES[name][3]
    ends = [np.asarray(fn(DEFAULT, sg.band_points(name, np.full(4, t)))) for t in (0.0, 1.0)]
    scale = np.abs(ends[1] - ends[0]).max()
    assert scale > 0.0
    return lambda t: fn(cfg, sg.band_points(name, t)) / scale


@pytest.mark.parametrize("name", sorted(sg.SWITCHES))
def test_gradient_through_every_switch(name):
    t = jnp.asarray(sg.POINTS)
    smooth, hard = _in_band(name, DEFAULT), _in_band(name, HARD)
    check_grads(smooth, (t,), order=2, modes=("fwd", "rev"), eps=1e-4, atol=1e-6, rtol=1e-5)
    slope, slope_hard = (np.asarray(jax.grad(lambda t, f=f: f(t).sum())(t)) for f in (smooth, hard))
    assert np.isfinite(slope).all() and (np.abs(slope) > 1e-2).all(), slope
    assert (np.abs(slope - slope_hard) > 1e-2).all(), (slope, slope_hard)      # the switch itself carries it


@pytest.mark.parametrize("name", sorted(sg.SWITCHES))
def test_switch_is_continuous_and_exact_at_the_joins(name):
    """Just outside the band the default is the hard form; across each join value and slope do not jump."""
    smooth, hard = _in_band(name, DEFAULT), _in_band(name, HARD)
    outside = jnp.asarray([-1e-3, -1e-3, 1.0 + 1e-3, 1.0 + 1e-3])
    np.testing.assert_array_equal(smooth(outside), hard(outside))
    slope = jax.grad(lambda t: smooth(t).sum())
    for join in (0.0, 1.0):
        below, above = (jnp.full(4, join + d) for d in (-1e-6, 1e-6))
        np.testing.assert_allclose(smooth(below), smooth(above), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(slope(below), slope(above), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_table_limits_hold_to_the_last_bit(dtype):
    """Samples across every limiter band and beyond, crowded at its two ends: each limit is reached exactly and no
    rounding error of a smooth form carries a value past it."""
    def radii(x, liquid):                    # x [micron]
        one, no = jnp.ones_like(x), jnp.zeros(x.shape[0], bool)
        return host.prepare_cloud_particle_size_for_optics(DEFAULT, sg.RADII, sg._droplet_path(x) if liquid else one, one, 1e8 * one,
                                                           1e-6 * x, 500.0 * one, no, no)[0 if liquid else 1]

    def band(name, limit):
        if name == "temperature":
            return limit - 0.05, limit + 0.05
        return (limit * sg.DOWN, limit * sg.UP) if limit else (0.0, 0.01)

    for name, (low, high), fn in (
            ("temperature", sg.TEMP, lambda x: host.clamp_temperature(DEFAULT, x, *sg.TEMP)),
            ("play", sg.PLAY, lambda x: host.clamp_pressure(DEFAULT, x, *sg.PLAY)),
            ("plev", (0.0, 1.0e6), lambda x: host.clamp_pressure(DEFAULT, x, 0.0, 1.0e6)),
            ("droplet", sg.RADII[:2], lambda x: radii(x, True)), ("ice", sg.RADII[2:], lambda x: radii(x, False))):
        for limit in (low, high):
            lo, hi = band(name, limit)
            near = (hi - lo) * 10.0 ** np.linspace(-16.0, -1.0, 3001)
            x = np.concatenate([np.linspace(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo), 20001), lo - near, lo + near, hi - near, hi + near])
            y = np.asarray(fn(jnp.asarray(x, dtype)[:, None]))
            assert y.dtype == dtype
            assert (y.min() if limit == low else y.max()) == np.asarray(limit, dtype), (name, limit)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_droplet_radius_without_cloud_is_the_table_minimum_from_both_sides(dtype):
    """Votes V35, V52: ``IF (zlwp > 0)`` and a path / dz / number that underflows to 0 (``tiny``) need no width, both sides
    give the table minimum, and the 1/3 power has a finite derivative."""
    tiny = 100.0 * float(jnp.finfo(dtype).tiny)
    x = jnp.asarray([0.0, tiny, 1e-12, 1e-6], dtype)[:, None]
    one, no = jnp.ones_like(x), jnp.zeros(x.shape[0], bool)
    for cfg in (DEFAULT, HARD):
        def radius(path, number, c=cfg):
            return host.prepare_cloud_particle_size_for_optics(c, sg.RADII, path, one, number, 4e-5 * one, 500.0 * one, no, no)[0]

        np.testing.assert_array_equal(radius(x, 1e8 * one), sg.RADII[0])
        np.testing.assert_array_equal(jax.grad(lambda *a: radius(*a).sum(), argnums=(0, 1))(x, 1e8 * one), 0.0)
        # a clear cell does not read the droplet number (0, NaN), in the derivatives either; with liquid 0 gives the upper
        # limit, as MIN(relmax, infinity) in ICON
        for path, number in ((0.0, 0.0), (0.0, jnp.nan), (4.75e-4, 0.0), (tiny, 0.0)):
            value, slopes = jax.value_and_grad(lambda *a: radius(*a).sum(), argnums=(0, 1))(path * one, number * one)
            assert float(value) == x.size * sg.RADII[1 if path else 0]
            np.testing.assert_array_equal(slopes, 0.0)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_gradients_of_the_whole_input_preparation_are_finite(dtype):
    """All state inputs at once on the driver columns (clear and cloudy cells, night, table limits, negative
    tracers): finite everywhere, not zero for any input."""
    z = sg.cp.load_case(PV / "banked", "chain_ozone4")
    a, static = sg.cp.chain_arguments(z)
    a = jax.tree.map(lambda x: x.astype(dtype) if jnp.issubdtype(x.dtype, jnp.floating) else x, a)
    state = {k: a.pop(k) for k in ("p_half", "p_full", "T_full", "T_sfc", "m_air", "dz", "qv", "qc", "qi", "cdnc", "reff_ice",
                                   "cos_zenith", "o3_vmr", "ssi_radt", "emissivity", "alb_vis_dir")}
    cfg, spec = sg.cp.config(z, WIDTHS), sg.cp.spectral(z)

    def total(state):
        out = host.icon_aes_radiation_inputs(cfg, spec, **state, **a, **static)
        leaves = jax.tree.leaves(out)
        assert all(x.dtype == dtype for x in leaves)
        return sum(jnp.sum(x / jnp.maximum(jnp.max(jnp.abs(jax.lax.stop_gradient(x))), 1e-30)) for x in leaves)

    for name, g in jax.jit(jax.grad(total))(state).items():
        assert np.isfinite(np.asarray(g)).all(), name
        assert np.any(np.asarray(g) != 0.0), name


def test_every_output_has_the_derivative_of_every_input_that_moves_it():
    """Input by input (vote V64), on one driver case: an output of the input preparation has a non-zero derivative along the
    whole input array exactly if it changes when that array is raised by 0.1 %.  Single columns are not told apart."""
    z = sg.cp.load_case(PV / "banked", "chain_ozone4")
    a, static = sg.cp.chain_arguments(z)
    cfg, spec = sg.cp.config(z, WIDTHS), sg.cp.spectral(z)
    state = {k: a.pop(k) for k in list(a) if isinstance(a[k], jax.Array) and jnp.issubdtype(a[k].dtype, jnp.floating)}
    run = jax.jit(lambda s: jax.tree.leaves(host.icon_aes_radiation_inputs(cfg, spec, **s, **a, **static)))
    base, links = run(state), 0
    for name, x in state.items():
        slope = jax.jvp(run, (state,), ({k: x if k == name else jnp.zeros_like(v) for k, v in state.items()},))[1]
        for i, (b, m, d) in enumerate(zip(base, run(state | {name: 1.001 * x}), slope, strict=True)):
            assert np.isfinite(np.asarray(d)).all(), (name, i)
            assert np.any(np.asarray(d) != 0.0) == np.any(np.asarray(m) != np.asarray(b)), (name, i)
            links += bool(np.any(np.asarray(d) != 0.0))
    assert links >= len(state)


def test_jit_equals_eager_at_the_default():
    z = sg.cp.load_case(PV / "banked", "chain_gas_tracer")
    a, static = sg.cp.chain_arguments(z)
    cfg, spec = sg.cp.config(z, WIDTHS), sg.cp.spectral(z)

    def run(a):
        return host.icon_aes_radiation_inputs(cfg, spec, **a, **static)

    for eager, jitted in zip(jax.tree.leaves(run(a)), jax.tree.leaves(jax.jit(run)(a)), strict=True):
        np.testing.assert_allclose(jitted, eager, rtol=1e-12, atol=1e-12 * float(jnp.max(jnp.abs(eager))))


def test_limits_closer_than_their_bands_are_refused_at_the_default():
    """ICON accepts a table whose minimum and maximum radius are equal; two overlapping smooth limits would pass them."""
    x = jnp.full((2, 3), 20.0)
    no = jnp.zeros(2, bool)

    def radii(cfg, limits):
        return host.prepare_cloud_particle_size_for_optics(cfg, limits, x, x, 1e8 * x, 1e-6 * x, x, no, no)

    for limits in ((2.5, 21.5, 10.0, 10.0), (2.5, 21.5, 10.0, 10.1), (5.0, 5.0, 10.0, 180.0)):
        with pytest.raises(ValueError, match="closer than their smoothing bands"):
            radii(DEFAULT, limits)
        assert all(float(r.max()) <= high for r, high in zip(radii(HARD, limits), limits[1::2]))
    for fn, limits in ((host.clamp_pressure, (1.0e4, 1.01e4)), (host.clamp_pressure, (0.0, 0.005)),
                       (host.clamp_temperature, (200.0, 200.05))):
        with pytest.raises(ValueError, match="closer than their smoothing bands"):
            fn(DEFAULT, x, *limits)
        assert limits[0] <= float(fn(HARD, x, *limits).max()) <= limits[1]
    with pytest.raises(ValueError, match="closer than their smoothing bands"):
        host.limit_cos_zenith(DEFAULT._replace(cos_zenith_width=0.6), x[:, 0])
    for high in (2.0e-6, 3.32e-6):       # 19 fp32 epsilons = 2.27e-6 Pa: no interval left; shorter than the bands of the lowest level
        with pytest.raises(ValueError, match="closer than their smoothing bands"):
            host.clamp_pressure(DEFAULT, jnp.ones((1, 20), jnp.float32), 1.0e-6, high)
    host.clamp_pressure(DEFAULT, jnp.ones((1, 20), jnp.float32), 3.0e-6, 6.0e-6)           # wide enough at every level: accepted


def test_widths_are_validated_and_the_step_blend_is_refused():
    x = jnp.ones((2, 3))
    with pytest.raises(ValueError, match="vmr_width"):
        host.gas_profiles(DEFAULT._replace(vmr_width=-1.0), x, x)
    no = jnp.zeros(2, bool)
    args = (x, x, 250.0 * x, 250.0 * x[:, 0], 9e4 * x, 1e5 * x[:, 0], no, no, 1)
    with pytest.raises(ValueError, match="cinhoml_del1"):
        host.modify_hydrometeor_conc_by_inhomogeneity(DEFAULT._replace(cinhoml_del1=0.0), *args)
    host.modify_hydrometeor_conc_by_inhomogeneity(HARD._replace(cinhoml_del1=0.0), *args)
    with pytest.raises(ValueError, match="k_lts"):
        host.modify_hydrometeor_conc_by_inhomogeneity(DEFAULT, *args[:-1], -1)


def test_nan_state_surfaces_at_the_default():
    """ICON's compiled MAX / MIN replace a NaN pressure, temperature, cos(zenith) or, in a cell with ice, ice radius by a
    limit (operand order of port/minmax_sites.txt, kept at the hard limit); the smooth default returns NaN (votes V58, V62).
    A NaN cloud mass gives path 0, a NaN cos(zenith) an incident flux of 0 in both (ICON's MERGE; votes V47, V68)."""
    nan = jnp.full((1, 1), jnp.nan)
    for fn, limit in ((lambda c: host.clamp_pressure(c, nan, *sg.PLAY), sg.PLAY[0]),
                      (lambda c: host.clamp_pressure(c, nan, 0.0, 1.0e6), 0.0),
                      (lambda c: host.clamp_temperature(c, nan, *sg.TEMP), sg.TEMP[0]),
                      (lambda c: host.limit_cos_zenith(c, nan), 1.0),
                      (lambda c: sg._radii(c, reff_ice=jnp.nan)[1], sg.RADII[3])):
        assert np.isnan(fn(DEFAULT)).all()
        assert float(fn(HARD)[0, 0]) == limit
    for cfg in (DEFAULT, HARD):
        assert np.isnan(sg._gas("h2o", cfg, nan)).all()
        assert float(host.prepare_cloud_mass_for_optics(cfg, nan, nan)[0][0, 0]) == 0.0
        np.testing.assert_array_equal(sg._source(cfg, nan), 0.0)
        assert np.isnan(sg._radii(cfg, zlwp=-nan)[0]).sum() == 0           # NaN > 0 is false: no liquid
        assert np.isnan(sg._radii(cfg, cdnc=-1.0e8)[0]).all()              # invalid droplet number: NaN as in ICON


def _switch_free():
    """Routines without a switch: ``{ICON routine: (function, state)}``."""
    rng = np.random.default_rng(1)
    p_half = jnp.asarray(np.linspace(0.1, 1.0, 5) * np.array([[1.0], [0.9]]))                    # [1e5 Pa]
    p_full, T = 0.5 * (p_half[:, 1:] + p_half[:, :-1]), jnp.asarray(2.0 + rng.random((2, 4)))     # [100 K]
    g, flux = (jnp.asarray(rng.random((3, 2, n))) for n in (14, 5))
    lims, field = sg.cp.load_case(PV / "banked", "chain_default")["spec_sw_band_lims_wvn"], jnp.asarray(rng.random((2, 3, 4)))
    b2g = np.stack([np.arange(1, 15)] * 2)
    order = jnp.asarray(1.0 + np.arange(24.0).reshape(2, 3, 4))
    return {
        "calculate_temperature_pressure": (lambda t, s: host.calculate_temperature_pressure(p_half, p_full, t, s)[1], (T, T[:, -1])),
        "tanh_profile": (lambda p, v: host.tanh_profile(p * 1.0e3, host._TANH_VPP["ch4"], v), (p_full, T)),
        "reduce_icon": (lambda u, d: jnp.stack(list(host.reduce_icon(u, d).values())), (flux[0], flux[1])),
        "reduce_icon, partition": (lambda u, d, s: jnp.stack(list(host.surface_flux_partition(lims, b2g, u, d, s).values())),
                                   (g[0], g[1], g[2])),
        "heating": (host.radiative_heating, (flux[0], flux[1])),
        "band_albedo": (lambda v, n: host.band_albedo(v, n, np.linspace(0.0, 1.0, 3)), (T[:, 0], T[:, 1])),
        "reorient_3d_wrt2": (lambda x: host.reorient_3d_wrt2(x) ** 2 * order, (field,)),
        "rearrange_bands2rrtmgp": (lambda x: host.rearrange_bands2rrtmgp(x) ** 2 * order, (field,)),
    }


@pytest.mark.parametrize("name", list(_switch_free()))
def test_gradient_of_the_routines_without_a_switch(name):
    fn, state = _switch_free()[name]
    check_grads(fn, state, order=2, modes=("fwd", "rev"), eps=1e-4, atol=1e-6, rtol=1e-6)
    for g in jax.grad(lambda *a: (fn(*a) ** 2).sum(), argnums=tuple(range(len(state))))(*state):
        assert np.isfinite(np.asarray(g)).all() and np.any(np.asarray(g) != 0.0)


def test_stability_blend_gradient():
    """``lts`` and the liquid factor: smooth without a width (ICON's ATAN2 blend)."""
    x = jnp.full((3, 4), 50.0)
    T = jnp.asarray([[250.0, 280.0, 285.0, 290.0], [250.0, 290.0, 291.0, 291.0], [250.0, 300.0, 292.0, 292.0]])
    p = jnp.broadcast_to(jnp.asarray([2e4, 7e4, 9e4, 9.9e4]), (3, 4))
    no = jnp.zeros(3, bool)

    def factor(dT):
        return host.modify_hydrometeor_conc_by_inhomogeneity(DEFAULT, x, x, T.at[:, 1].add(dT), T[:, 3], p, jnp.full(3, 1e5),
                                                             no, no, 1)[2]

    check_grads(factor, (jnp.zeros(3),), order=2, modes=("fwd", "rev"), eps=1e-4, atol=1e-6, rtol=1e-6)
    assert (np.asarray(jax.grad(lambda d: factor(d).sum())(jnp.zeros(3))) > 0.0).all()     # more stable -> closer to sf = 0.8
