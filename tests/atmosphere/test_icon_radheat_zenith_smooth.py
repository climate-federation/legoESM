"""RULE 5 tests of the ICON ``radheat`` port, and the derivative tests of the ICON zenith kernels.

radheat (two width fields, votes S1-S8 in ``.physics-validator/icon_oracle/nwp_radheat_zenith/RULES.md``):

* HARD LIMIT: both widths 0 = the compiled ICON bitwise (test_icon_radheat_zenith_oracle.py).
* GAP: per column of the 14 banked cases and of the synthetic ``probe`` columns (one per switch and
  operand pair, port/smooth_gaps.py), each field at its default vs the hard limit, recorded in
  ``icon_radheat_smooth_gaps.json``.
* GRADIENT: ``check_grads`` in every probe column, i.e. inside every switch's band.

The zenith kernels have no smoothed switch: their selections depend on latitude, longitude and the
calendar only (vote S4).  Tested here: finite derivatives everywhere (poles, dark columns) and
``check_grads`` at sunlit columns.
"""
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.radiation import icon_radheat as rh
from legoesm.atmosphere.physics.radiation import icon_zenith as iz

jax.config.update("jax_enable_x64", True)

PORT = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_radheat_zenith" / "port"
BANK = PORT.parent / "banked"
_spec = importlib.util.spec_from_file_location("radheat_smooth_gaps", PORT / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

GAPS = json.loads(Path(__file__).with_name("icon_radheat_smooth_gaps.json").read_text())
CASES = {name: rest for name, *rest in sg.cases(BANK)}
SITES = list(sg.PROBES)


# ------------------------------------------------------------------ radheat: configuration and gaps
def test_defaults_and_hard_limit():
    assert rh.IconRadheatConfig() == (0.01, 0.01)
    assert rh.IconRadheatConfig(**rh.ICON_RADHEAT_HARD_LIMIT) == (0.0, 0.0)
    assert set(GAPS) == {"limiter_rel_width", "comparison_rel_width", "all_default"}
    assert all(set(per) == set(CASES) for per in GAPS.values()) and len(CASES) == 15
    arrays, static, *_ = CASES["rh_minimal"]
    for bad in (dict(limiter_rel_width=-0.1), dict(limiter_rel_width=2.0), dict(comparison_rel_width=float("nan"))):
        with pytest.raises(ValueError, match=next(iter(bad))):
            rh.icon_radheat(**arrays, **static, config=rh.IconRadheatConfig(**bad))


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(sg.CONFIGS))
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, field, name):
    gaps = icon_gaps.measure(PORT / "smooth_gaps.py", BANK, "--write")
    icon_gaps.check(gaps[field][name], GAPS[field][name])


def test_every_switch_has_a_recorded_gap():
    """Each probe column sits in the band of its own switch and of no other."""
    for i, (site, (field, _)) in enumerate(sg.PROBES.items()):
        other = next(f for f in sg.FIELDS if f != field)
        assert GAPS[field]["probe"].get(str(i), 0.0) > 0.0, site
        assert str(i) not in GAPS[other]["probe"], site


def test_omitted_config_is_the_smooth_default():
    arrays, static, *_ = CASES["probe"]
    omitted = rh.icon_radheat(**arrays, **static)
    explicit = rh.icon_radheat(**arrays, **static, config=rh.IconRadheatConfig(0.01, 0.01))
    hard = rh.icon_radheat(**arrays, **static, config=sg.cp.HARD)
    for k in ("dT_dt_lw", "sw_net_sfc_os", "sw_net_sfc_tan_os"):
        np.testing.assert_array_equal(getattr(omitted, k), getattr(explicit, k))
        assert np.any(np.asarray(getattr(omitted, k)) != np.asarray(getattr(hard, k))), k


# ------------------------------------------------------------------ radheat: derivatives
def _relative_fn(name, cols, config):
    """Outputs of the columns ``cols`` (each divided by its hard-form maximum over them) as a function
    of a relative change ``u`` of every input: ``x (1 + u)``, one ``u`` per input and column."""
    arrays, static, *_ = CASES[name]
    base = {k: jnp.asarray(v)[cols] for k, v in arrays.items()}
    hard = {k: v for k, v in rh.icon_radheat(**base, **static, config=sg.cp.HARD)._asdict().items() if v is not None}
    norm = {k: 1.0 / jnp.maximum(jnp.abs(v).max(), 1e-300) for k, v in hard.items()}

    def f(u):
        x = {k: v * (1.0 + u[i].reshape((-1,) + (1,) * (v.ndim - 1))) for i, (k, v) in enumerate(base.items())}
        out = rh.icon_radheat(**x, **static, config=config)
        return jnp.concatenate([(getattr(out, k) * n).ravel() for k, n in norm.items()])
    return f, jnp.zeros((len(base), len(cols)))


@pytest.mark.parametrize("site", SITES)
def test_gradients_inside_every_switch_band(site):
    cols = np.array([SITES.index(site)])
    f, u = _relative_fn("probe", cols, rh.IconRadheatConfig())
    check_grads(jax.jit(f), (u,), order=1, modes=("fwd", "rev"), eps=1e-7, atol=1e-6, rtol=1e-3)
    smooth = np.asarray(jax.jacrev(f)(u))
    hard = np.asarray(jax.jacrev(_relative_fn("probe", cols, sg.cp.HARD)[0])(u))
    assert np.isfinite(smooth).all() and np.isfinite(hard).all()
    # the smoothing carries derivative (relative input change -> relative output change); smallest measured
    # over the sites: 5.0e-3 (tqv_log_floor, job 11932146)
    assert np.abs(smooth - hard).max() > 1e-3, site


@pytest.mark.parametrize("config", [rh.IconRadheatConfig(), sg.cp.HARD], ids=["default", "hard"])
@pytest.mark.parametrize("name", sorted(CASES))
def test_vjp_finite_in_every_banked_column(name, config):
    """Night, clear sky, dry columns, slopes in shadow: no column gives a NaN or infinite derivative."""
    _, _, lo, hi = CASES[name]
    f, u = _relative_fn(name, np.arange(lo, hi), config)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0


def test_surface_pressure_derivative_is_finite():
    """The pressure derivative at the surface interface (ICON: SQRT of an exactly zero difference)."""
    arrays, static, *_ = CASES["probe"]

    def loss(p_half):
        return jnp.sum(rh.icon_radheat(**dict(arrays, p_half=p_half), **static).lw_net_sfc)
    g = np.asarray(jax.grad(loss)(arrays["p_half"]))
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0


# ------------------------------------------------------------------ radheat: direct unit tests at the default
@pytest.mark.parametrize("name", ["rh_tiles_slope3", "rh_thresholds_klev1", "probe"])
def test_eager_equals_jit(name):
    arrays, static, *_ = CASES[name]
    with jax.disable_jit():
        eager = rh.icon_radheat(**arrays, **static)
    jitted = jax.jit(lambda a: rh.icon_radheat(**a, **static))(arrays)
    for k, v in eager._asdict().items():
        assert (v is None) == (getattr(jitted, k) is None), k
        if v is not None:
            np.testing.assert_allclose(v, getattr(jitted, k), rtol=1e-9, atol=1e-18, err_msg=k)


@pytest.mark.parametrize("name", ["rh_tiles", "rh_tiles_slope3", "probe"])
def test_column_heating_equals_the_flux_difference(name):
    """Sum over the layers of m c dT/dt = net flux at the top - net flux at the surface (downward > 0)."""
    arrays, static, *_ = CASES[name]
    out = rh.icon_radheat(**arrays, **static)
    mc = arrays["air_mass"] * (static["c_dry"] + (static["c_vapor"] - static["c_dry"]) * arrays["qv"])
    for heating, top, bottom, flux in ((out.dT_dt_sw, out.sw_net_toa, out.sw_net_sfc, out.sw_net),
                                       (out.dT_dt_lw, out.lw_net_toa, out.lw_net_sfc, arrays["lw_net_flux"])):
        residual = jnp.abs(jnp.sum(mc * heating, axis=-1) - (top - bottom))
        assert bool(jnp.all(residual <= 1e-12 * jnp.abs(flux).max(axis=-1)))     # per column
    assert float(jnp.abs(out.lw_net_toa - out.lw_net_sfc).max()) > 1.0


def test_longwave_changes_only_with_the_surface_temperature():
    """Same surface temperature as at the radiation call: the stored flux comes back unchanged.  A warmer
    surface emits more, so the net downward flux falls at every interface, by at most the emission change."""
    arrays, static, *_ = CASES["rh_tiles"]
    same = rh.icon_radheat(**dict(arrays, T_sfc=arrays["T_sfc_rad"]), **static)
    np.testing.assert_array_equal(same.lw_net_sfc, arrays["lw_net_flux"][:, -1])
    np.testing.assert_array_equal(same.lw_net_toa, arrays["lw_net_flux"][:, 0])
    np.testing.assert_array_equal(same.lw_up_sfc, arrays["lw_up_sfc_rad"])
    paths = rh.column_paths(arrays["qv"], arrays["qc"], arrays["qi"], arrays["p_half"])
    emission, net = rh.lw_flux_sensitivity(*paths, arrays["p_half"], arrays["emissivity"], arrays["T_sfc"])
    assert bool(jnp.all(emission > 0.0)) and bool(jnp.all(net < 0.0)) and bool(jnp.all(-net <= emission[:, None]))


@pytest.mark.parametrize("name", ["rh_tiles_slope3", "probe"])
def test_slope_factors_keep_their_bounds_at_the_default(name):
    """The smooth total is never below its diffuse part: unshaded factor 1, shaded factor = diffuse share, in [0, 1]."""
    arrays, *_ = CASES[name]
    args = [arrays["sw_transmissivity"][:, -1]] + [arrays[k] for k in (
        "albedo", "trsol_dn_sfc_diff", "cos_zenith", "cos_zenith_slope")]
    unshaded, _ = rh.slope_factors(*args, jnp.ones_like(args[0]))
    shaded, slope_shaded = rh.slope_factors(*args, jnp.zeros_like(args[0]))
    np.testing.assert_allclose(unshaded, 1.0, rtol=1e-15)
    np.testing.assert_array_equal(shaded, slope_shaded)
    assert bool(jnp.all((shaded >= 0.0) & (shaded <= 1.0)))


def test_overcast_column_gets_no_direct_beam():
    """All surface radiation diffuse: slope and shading leave it unchanged (both factors exactly 1), in ICON
    and at the default, also where the diffuse part is in the band of the floor 0.1 (last two columns).  A
    two-sided smooth MAX gives a beam of 0.25 %, times 10 on a slope towards a low sun."""
    albedo = jnp.array([0.25, 0.0, 0.5, 0.0, 0.0, 0.0])
    diffuse = jnp.array([0.5, 0.125, 0.75, 0.3, 0.1, 0.1003])         # net / (1 - albedo) = diffuse exactly
    slope, mask = jnp.array([0.6, 0.45, 0.0, 0.05, 0.6, 0.6]), jnp.array([1.0, 1.0, 1.0, 0.0, 1.0, 1.0])
    net = diffuse * (1.0 - albedo)
    np.testing.assert_array_equal(net / (1.0 - albedo), diffuse)
    for config in (sg.cp.HARD, rh.IconRadheatConfig()):
        for factor in rh.slope_factors(net, albedo, diffuse, jnp.full(6, 0.05), slope, mask, config):
            np.testing.assert_array_equal(factor, 1.0)


@pytest.mark.parametrize("lo, hi, total_loss, slope_loss", [(0.4, 0.4, 0.0015, 0.013), (0.0985, 0.1015, 0.0030, 0.026)])
def test_weak_direct_beam_on_a_slope_facing_a_low_sun(lo, hi, total_loss, slope_loss):
    """The docstring's bounds: a beam of 0-2 % of the diffuse part, unshaded, at the largest angle ratio (10).
    The default only weakens the beam: by at most 0.15 % of the total and 1.3 % of the slope factor, twice that
    where the diffuse part is near the floor 0.1 (two bands).  The bounds are tight (reached within 5 %)."""
    diffuse, more = jnp.meshgrid(jnp.linspace(lo, hi, 61), jnp.linspace(0.0, 0.02, 401), indexing="ij")
    total, one = diffuse * (1.0 + more), jnp.ones_like(diffuse)
    args, configs = (total, 0.0 * one, diffuse, 0.05 * one, 0.6 * one), (sg.cp.HARD, rh.IconRadheatConfig())
    hard, smooth = (rh.slope_factors(*args, one, config)[1] for config in configs)
    shaded_hard, shaded_smooth = (rh.slope_factors(*args, 0.0 * one, config)[0] for config in configs)
    # fully shaded factor = diffuse / total, so the second line is the loss of the total itself
    for loss, bound in ((1.0 - smooth / hard, slope_loss), (1.0 - shaded_hard / shaded_smooth, total_loss)):
        assert float(loss.min()) >= -1e-15 and 0.95 * bound < float(loss.max()) < bound
    outside = total >= jnp.maximum(diffuse, 0.1) * 1.0101
    assert outside.any()
    np.testing.assert_array_equal(smooth[outside], hard[outside])


def test_float32_state_stays_float32():
    arrays, static, *_ = CASES["probe"]
    out = rh.icon_radheat(**{k: v.astype(jnp.float32) for k, v in arrays.items()}, **static)
    assert {v.dtype for v in out if v is not None} == {jnp.dtype("float32")}
    lat = jnp.linspace(-1.5, 1.5, 7, dtype=jnp.float32)
    zsmu0, zsct, _ = _steps(lat, lat, 1361.0, hour=(11.0, 12.0), dtype=jnp.float32)
    assert zsmu0.dtype == zsct.dtype == jnp.float32


# ------------------------------------------------------------------ zenith kernels
def _steps(lat, lon, tsi, hour, izenith=4, day=172, dtype=float):
    n = len(hour)
    return iz.icon_cos_zenith_interval(
        lat, lon, izenith=izenith, cosmu0_dark=-1e-9, tsi_radt=tsi, with_zsct=True, tsi_recalculated=False,
        carry=iz.icon_zenith_steps_carry(dtype), year=jnp.full(n, 2021), day_of_year=jnp.full(n, day),
        hour=jnp.asarray(hour, dtype))


def _heat(lat, lon, tsi, slope_angle, slope_azimuth, horizon, islope_rad=3, izenith=4):
    return iz.icon_cos_zenith_heat(
        lat, lon, izenith=izenith, islope_rad=islope_rad, tsi_radt=tsi, with_zsct=True, tsi_recalculated=False,
        carry=iz.icon_zenith_heat_carry(), year=2021, day_of_year=172, hour=13.3, slope_angle=slope_angle,
        slope_azimuth=slope_azimuth, horizon=horizon)


@pytest.fixture(scope="module")
def geometry():
    """The 48 banked columns (both poles, the equator, the date line) with their slopes and horizons."""
    z = np.load(BANK / "heat_izenith4_slope3.npz")
    assert np.any(np.abs(z["in_lat"]) == np.pi / 2)
    return tuple(jnp.asarray(a) for a in (z["in_lat"], z["in_lon"], z["in_slope_ang"][:, 0], z["in_slope_azi"][:, 0],
                                          z["in_horizon"][:, 0, :]))


def _zenith_grads(geometry, izenith):
    lat, lon, ang, azi, hor = geometry
    hours = (0.0, 6.0, 9.5, 18.0)

    def interval(lat, lon, tsi):
        zsmu0, zsct, _ = _steps(lat, lon, tsi, hours, izenith=izenith)
        return jnp.sum(zsmu0) + zsct

    def heat(lat, lon, tsi, ang, azi):
        out = _heat(lat, lon, tsi, ang, azi, hor, izenith=izenith)
        slope = 0.0 if out.cos_zenith_slope is None else jnp.sum(out.cos_zenith_slope)
        return jnp.sum(out.cos_zenith) + slope + out.zsct
    return (*jax.grad(interval, argnums=(0, 1, 2))(lat, lon, 1361.0),
            *jax.grad(heat, argnums=(0, 1, 2, 3, 4))(lat, lon, 1361.0, ang, azi))


@pytest.mark.parametrize("izenith", [3, 4])
def test_zenith_derivatives_are_finite_everywhere(izenith, geometry):
    """Dark columns (the sun never up: the mean is SQRT(0)) and both poles included."""
    lat, lon, *_ = geometry
    dark = np.asarray(_steps(lat, lon, 1361.0, (0.0,), izenith=izenith)[0]) < 0.0
    assert dark.any() and not dark.all()
    grads = _zenith_grads(geometry, izenith)
    assert all(np.isfinite(np.asarray(g)).all() for g in grads)
    assert all(np.abs(np.asarray(g)).max() > 0.0 for g in grads[:3])
    dark_only = np.asarray(jax.grad(lambda x: jnp.sum(_steps(x, lon, 1361.0, (0.0,), izenith=izenith)[0]))(lat))
    assert np.isfinite(dark_only).all() and not dark_only[dark].any() and dark_only[~dark].any()


def test_zenith_pole_guard_is_needed(geometry, monkeypatch):
    """With ICON's plain SQRT(1 - sin(lat)**2) the latitude derivative is NaN exactly where the root is 0."""
    lat, *_ = geometry
    zero = np.asarray(1.0 - jnp.sin(lat) ** 2 == 0.0)
    assert zero.any() and np.all(np.abs(np.asarray(lat)[zero]) == np.pi / 2)
    monkeypatch.setattr(iz, "safe_sqrt", jnp.sqrt)
    np.testing.assert_array_equal(~np.isfinite(np.asarray(_zenith_grads(geometry, 4)[0])), zero)


def test_zenith_check_grads_at_sunlit_columns(geometry):
    """Away from the selections (sun-up test, floors, slope cut) the kernels are smooth in geometry."""
    lat, lon, ang, azi, hor = geometry
    hours = (12.9, 13.1, 13.3, 13.5)
    out = _heat(lat, lon, 1361.0, ang, azi, hor)
    up = np.asarray((out.cos_zenith > 0.3) & (out.cos_zenith_slope > 0.1) & (jnp.abs(lat) < 1.4))
    assert up.sum() >= 5
    lat, lon, ang, azi, hor = (a[up] for a in (lat, lon, ang, azi, hor))

    def interval(lat, lon, tsi):
        zsmu0, zsct, _ = _steps(lat, lon, 1361.0 * tsi, hours)
        return zsmu0, zsct / 1361.0

    def heat(lat, lon, ang, azi):
        out = _heat(lat, lon, 1361.0, ang, azi, hor)
        return out.cos_zenith, out.cos_zenith_slope
    check_grads(interval, (lat, lon, jnp.asarray(1.0)), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    check_grads(heat, (lat, lon, ang, azi), order=1, modes=("fwd", "rev"), eps=1e-6, atol=1e-6, rtol=1e-6)
    d_lat = np.asarray(jax.grad(lambda x: jnp.sum(interval(x, lon, 1.0)[0]))(lat))
    assert np.abs(d_lat).min() > 0.0


def test_zenith_eager_equals_jit(geometry):
    lat, lon, ang, azi, hor = geometry
    for f in (lambda la, lo: _steps(la, lo, 1361.0, (0.0, 6.0, 9.5, 18.0))[:2],
              lambda la, lo: _heat(la, lo, 1361.0, ang, azi, hor)[:4]):
        with jax.disable_jit():
            eager = f(lat, lon)
        for a, b in zip(eager, jax.jit(f)(lat, lon), strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-15)


@pytest.mark.parametrize("day_dtype", [jnp.int32, jnp.int64])
def test_zenith_carry_goes_through_scan(day_dtype, geometry):
    """The carry keeps its dtypes whatever integer type the calendar has: ``lax.scan`` accepts it and gives the
    values of the call-by-call sequence (a new day at the second and the fourth call)."""
    lat, lon, ang, azi, hor = geometry
    days, hours = jnp.array([[171, 171], [171, 172], [172, 172], [173, 174]], day_dtype), jnp.array([10.0, 14.0])

    def steps(carry, day):
        zsmu0, zsct, carry = iz.icon_cos_zenith_interval(
            lat, lon, izenith=4, cosmu0_dark=-1e-9, tsi_radt=1361.0, with_zsct=True, tsi_recalculated=False,
            carry=carry, year=jnp.full(2, 2021), day_of_year=day, hour=hours)
        return carry, (zsmu0, zsct)

    def heat(carry, day):
        out = iz.icon_cos_zenith_heat(
            lat, lon, izenith=4, islope_rad=3, tsi_radt=1361.0, with_zsct=True, tsi_recalculated=False, carry=carry,
            year=2021, day_of_year=day[0], hour=13.3, slope_angle=ang, slope_azimuth=azi, horizon=hor)
        return out.carry, out[:4]
    for step, first in ((steps, iz.icon_zenith_steps_carry()), (heat, iz.icon_zenith_heat_carry())):
        last, scanned = jax.lax.scan(step, first, days)
        carry, calls = first, []
        for day in days:
            carry, out = step(carry, day)
            calls.append(out)
        assert [x.dtype for x in last] == [x.dtype for x in first]
        assert len(np.unique(scanned[1])) >= 3                  # the solar constant changes with the day
        for a, b in zip(scanned, zip(*calls, strict=True), strict=True):
            np.testing.assert_allclose(a, jnp.stack(b), rtol=1e-12, atol=1e-15)


def test_zenith_equinox_noon_and_solstice_pole():
    """izenith 3 at 12 UTC on the Greenwich meridian: cos(zenith) = cos(latitude).  izenith 4 at the north
    pole on 21 June: sin(declination), 23.44 degrees within 0.1, all day."""
    lat = jnp.linspace(-1.2, 1.2, 9)
    noon, zsct, _ = _steps(lat, jnp.zeros(9), 1361.0, (12.0,), izenith=3)
    np.testing.assert_allclose(noon, jnp.cos(lat), rtol=1e-14)
    assert float(zsct) == 1361.0
    pole, zsct, _ = _steps(jnp.array([np.pi / 2]), jnp.zeros(1), 1361.0, (0.0, 12.0))
    assert abs(np.rad2deg(np.arcsin(float(pole[0]))) - 23.44) < 0.1
    assert 0.965 < float(zsct) / 1361.0 < 0.970          # Earth near aphelion


def test_selections_that_no_fixture_pins(monkeypatch):
    """Four ICON thresholds whose value changes no banked array (RULES.md UNCOVERED 13): read off the source, checked
    1 % on either side with ICON's literals."""
    # a sub-step counts when cos(zenith) > -1e-5 (:272 = :382): izenith 3, equator, 06 UTC, cos(zenith) = sin(lon)
    zsmu0, *_ = _steps(jnp.zeros(2), jnp.array([-1.01e-5, -0.99e-5]), 1361.0, (6.0,), izenith=3)
    np.testing.assert_array_equal(zsmu0, [-1e-9, 1e-3])
    # floor 1e-5 of cos(zenith) in the slope ratio (:2000)
    cos_zenith, one = jnp.array([1e-6, 0.99e-5, 1.01e-5]), jnp.ones(3)
    factor = rh.slope_factors(0.5 * one, 0.0 * one, 0.0 * one, cos_zenith, 5e-5 * one, one, sg.cp.HARD)[1]
    np.testing.assert_array_equal(factor, 5e-5 / np.array([1e-5, 1e-5, 1.01e-5]))
    # last horizon sector (:709): 7 sectors of 51 degrees end at 357; sun at 356 and at 359 degrees: sectors 6 and 0 on
    # both sides, not a seventh sector (which puts the horizon at 21.6 degrees instead of 20 for 359)
    horizon = jnp.array([20.0, 60.0, 60.0, 60.0, 60.0, 60.0, 20.0])
    azimuth = jnp.deg2rad(jnp.repeat(jnp.array([356.0, 359.0]), 3))
    mask = iz.horizon_shading_mask(jnp.sin(jnp.deg2rad(jnp.tile(jnp.array([10.0, 21.0, 30.0]), 2))), jnp.sin(azimuth),
                                   jnp.cos(azimuth), jnp.tile(horizon, (6, 1)))
    np.testing.assert_array_equal(mask, [0.0, 1.0, 1.0] * 2)
    # slope cosine below 1e-3 set to 0 (:694): slope angles from 0 to pi in 400000 steps of 7.9e-6 rad
    angle = jnp.linspace(0.0, np.pi, 400_001)
    flat = jnp.zeros_like(angle)

    def slope_cosine():
        return np.asarray(_heat(flat + 0.5, flat, 1361.0, angle, flat, None, islope_rad=1).cos_zenith_slope)
    cut = slope_cosine()
    monkeypatch.setattr(iz, "_COS_SLOPE_MIN", -np.inf)
    raw = slope_cosine()
    assert np.any((raw > 0.99e-3) & (raw < 1e-3)) and np.any((raw > 1e-3) & (raw < 1.01e-3))
    np.testing.assert_array_equal(cut, np.where(raw < 1e-3, 0.0, raw))


def test_solar_constant_is_computed_once_per_day():
    """ICON's SAVE variables (:341-361, :655-662, hazard H6): a second call on the same day returns the solar
    constant of the first although ``tsi_radt`` changed, the next day a new one.  No fixture has this sequence
    (vote G1): read off the source.  With one sub-step the interval mean is the instantaneous cosine."""
    lat = jnp.array([0.0, 0.5, 1.0])
    static = dict(izenith=4, with_zsct=True, tsi_recalculated=False)

    def steps(carry, day, tsi):
        return iz.icon_cos_zenith_interval(
            lat, lat, cosmu0_dark=-1e-9, tsi_radt=tsi, carry=carry, year=jnp.full(1, 2021),
            day_of_year=jnp.full(1, day), hour=jnp.full(1, 12.0), **static)

    def heat(carry, day, tsi):
        out = iz.icon_cos_zenith_heat(lat, lat, islope_rad=0, tsi_radt=tsi, carry=carry, year=2021, day_of_year=day,
                                      hour=12.0, **static)
        return out.cos_zenith, out.zsct, out.carry
    cosines = []
    for call, carry in ((steps, iz.icon_zenith_steps_carry()), (heat, iz.icon_zenith_heat_carry())):
        cos_zenith, first, carry = call(carry, 172, 1361.0)
        _, same_day, carry = call(carry, 172, 1000.0)
        _, next_day, _ = call(carry, 173, 1000.0)
        assert same_day == first and 0.7 * first < next_day < 0.8 * first
        cosines.append(cos_zenith)
    np.testing.assert_allclose(*cosines, rtol=1e-14)
