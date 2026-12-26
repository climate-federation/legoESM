"""RULE 5 tests of the smooth default of ICON's hail and radar diagnostics.

* HARD LIMIT: all widths 0 is bitwise the compiled oracle (test_icon_hail_radar_diagnostics_oracle.py).
* GAP: per number of every banked call, each width at its default (and all of them) against the hard limit, stored in
  icon_hail_radar_smooth_gaps.json (``port/smooth_gaps.py --write``).
* GRADIENT: for every switch, three points inside its band and one outside (``smooth_gaps.SWITCHES``); the exact derivatives of the
  routines without a switch.
Plus: joins and corners of the bands, stored values call after call, columns without any water, float32, and jit == eager.
Votes on the numbers used here: E to J in RULES.md of the scheme.
"""
import importlib.util
import inspect
import json
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_hail_radar_diagnostics as hrd  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_radar_reflectivity as irr  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_opt_diag_hail_radar"
_spec = importlib.util.spec_from_file_location("nwp_opt_diag_hail_radar_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
GAPS = json.loads(Path(__file__).with_name("icon_hail_radar_smooth_gaps.json").read_text())
DEFAULT, HARD = sg.DEFAULT, sg.HARD


def test_defaults_and_hard_limit():
    assert sg.WIDTHS["all_default"] == {"comparison_rel_width": 0.01, "limiter_rel_width": 0.01, "temperature_width_K": 0.1,
                                        "downdraught_width_m_s": 0.1}
    assert hrd.ICON_HAIL_RADAR_HARD_LIMIT == dict.fromkeys(sg.WIDTHS["all_default"], 0.0)
    x = jnp.ones((1, 6))
    part = sg.HAIL
    calls = (
        lambda c: hrd.icon_compute_field_tcond_max(rho=x, dz=x, temp=x, qc=x, qr=x, tcond_max=x[:, 0], config=c),
        lambda c: hrd.icon_compute_field_dbzcmax(x, config=c),
        lambda c: hrd.icon_compute_field_dbzlmx(x, x, jnp.ones((1, 7)), 0.0, 1.0, config=c),
        lambda c: hrd.icon_compute_field_echotop(x, x, x[:, :1], sg.DBZ, config=c),
        lambda c: hrd.icon_compute_field_echotopinm(x, x, x[:, :1], sg.DBZ, config=c),
        lambda c: hrd.icon_compute_hail_statistics(x, c),
        lambda c: hrd.icon_compute_field_dmean_2mom(part, x, x, config=c),
        lambda c: hrd.icon_compute_field_dmhail_2mom_surf(part, x, x, c),
        lambda c: hrd.icon_compute_field_demaxhail_2mom_surf(part, q_hail=x, n_hail=x, rho=x, hail_gsp_rate=x[:, 0], kef_hail_s=x[:, 0], config=c),
        lambda c: hrd.icon_compute_field_kef_2mom_surf(part, q_hail=x, n_hail=x, config=c),
    )
    for field in sg.WIDTHS["all_default"]:
        wrong = (-0.1, float("nan"), float("inf"), False) + ((1.001,) if field.endswith("rel_width") else ())
        for width in wrong:
            for call in calls:
                with pytest.raises(ValueError, match=field):
                    call(DEFAULT._replace(**{field: width}))
        for call in calls:
            call(DEFAULT._replace(**{field: 1.0}))
    # called without config every routine is the smooth default
    default = {name: inspect.signature(f).parameters["config"].default for name, f in vars(hrd).items()
               if name.startswith("icon_compute_") and "config" in inspect.signature(f).parameters and f.__module__ == hrd.__name__}
    assert default.pop("icon_compute_field_dbz3d_lin") == irr.IconRadarReflectivityConfig()
    assert len(default) == len(calls) and set(default.values()) == {DEFAULT} == {hrd.IconHailRadarConfig()}


@pytest.mark.parametrize("field", sorted(sg.WIDTHS))
def test_gap_per_number_is_the_recorded_one(icon_gaps, field):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked" / "fixtures", "--write")
    assert set(got) == set(GAPS) == set(sg.WIDTHS)
    got = got[field]
    assert set(got) == set(GAPS[field])
    for case, gap in got.items():
        icon_gaps.check(gap, GAPS[field][case])
    # a width moves the result inside the bands of its own switches, and nowhere outside them
    own = {f"{label}:{x}" for label, s in sg.SWITCHES.items() if field in (s.field, "all_default") for x in s.x[:3]}
    assert set(got["bands"]) == own


@pytest.mark.parametrize("label", sorted(sg.SWITCHES))
def test_gradient_through_each_switch_at_the_default(label):
    s = sg.SWITCHES[label]
    x = jnp.array(s.x)                      # in units of the band
    size = max(float(np.abs(np.asarray(sg.band(label, x, sg.WIDTHS["all_default"]))).max()), 1e-30)

    def f(v, widths=sg.WIDTHS["all_default"]):
        return sg.band(label, v, widths) / size
    check_grads(f, (x,), order=1, modes=["fwd", "rev"], eps=1e-6, atol=1e-6, rtol=1e-6)
    grad = np.asarray(jax.grad(lambda v: f(v).sum())(x))
    hard = np.asarray(jax.grad(lambda v: f(v, {**sg.WIDTHS["all_default"], s.field: 0.0}).sum())(x))
    assert np.isfinite(grad).all() and (np.abs(grad[:3]) > 1e-4).all(), grad
    assert (np.abs(grad - hard)[:3] > 1e-4).all(), (grad, hard)              # inside: carried by the switch
    np.testing.assert_allclose(grad[3], hard[3], rtol=1e-12, atol=1e-15)     # outside: ICON's derivative


def _outside_the_bands():
    """{name: (function, its inputs, its exact derivatives by them)}: the routines without a switch, and the mean diameters where no
    limit is near.  Six levels, counted from 0: condensates count from level 3, vapour and diameters from level 1."""
    k, one = np.arange(6), jnp.ones((1, 6))
    rho, dz = jnp.array([[0.4, 0.5, 0.7, 0.9, 1.0, 1.1]]), jnp.array([[3000.0, 2500.0, 2000.0, 1500.0, 1000.0, 500.0]])
    q = [m * one for m in (8.0e-3, 1.0e-3, 2.0e-3, 3.0e-4, 5.0e-4, 7.0e-4, 9.0e-4)]           # vapour and six condensates
    air, vapour, moist = np.asarray(rho * dz), 1.0 * (k >= 1), 1.0 * (k >= 3)
    water = vapour * q[0] + moist * sum(q[1:])
    echo, k850 = jnp.array([sg.STORM, sg.STORM[::-1]]), jnp.array([4, 1])
    embryos = np.array([[10.0, 5.0, 3.0, 1.0, 0.5]])
    out = {
        "column water": (lambda rho, dz, qv, *qx: hrd.icon_compute_field_twater(rho=rho, dz=dz, qv=qv, condensates=qx, kstart=1, kstart_moist=3),
                         (rho, dz, *q), (dz * water, rho * water, air * vapour, *[air * moist] * 6)),
        "precipitating mass": (lambda qr, qs, qg, qh: hrd.icon_compute_field_q_sedim(qr=qr, qs=qs, qg=qg, qh=qh, kstart_moist=3),
                               q[:4], [[moist]] * 4),
        "reflectivity at 850 hPa": (lambda z: hrd.icon_compute_field_dbz850(z, k850), (echo,), (np.eye(6)[k850],)),
        "mean of the embryos": (lambda d: hrd.icon_compute_hail_statistics(d)[1], (embryos,), (np.full((1, 5), 0.2),)),
        "spread of the embryos": (lambda d: hrd.icon_compute_hail_statistics(d)[2], (embryos,),
                                  ((embryos - embryos.mean()) / (4.0 * embryos.std(ddof=1)),)),
    }
    for name, p in sg.cp.tables.PARTICLES.items():
        x = p["x_min"] * (p["x_max"] / p["x_min"]) ** np.array([[0.5, -0.2, 0.1, 0.5, 0.9, 1.2]])        # level 0 is not computed, 1 and 5 lie beyond the limits
        mass, number = 1.0e-3 * np.ones((1, 6)), 1.0e-3 / x             # ICON's 1e-20 beside the number rounds away
        slope = p["b_geo"] * p["a_geo"] * x ** p["b_geo"] * np.array([0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
        out[f"diameter, {name}"] = (lambda q, n, p=p: hrd.icon_compute_field_dmean_2mom(p, q, n, 1), (mass, number), (slope / mass, -slope / number))
    return out


@pytest.mark.parametrize("name", sorted(_outside_the_bands()))
def test_derivative_outside_the_bands_is_the_exact_one(name):
    """And the second derivatives by finite differences, in units of the inputs."""
    f, x, want = _outside_the_bands()[name]
    x = [jnp.asarray(v) for v in x]
    size = float(jnp.abs(f(*x)).max())
    check_grads(lambda *s: f(*(a * b for a, b in zip(s, x))) / size, [jnp.ones_like(v) for v in x], order=2, modes=["fwd", "rev"],
                eps=1e-6, atol=1e-6, rtol=1e-6)
    slopes = jax.grad(lambda *v: f(*v).sum(), argnums=tuple(range(len(x))))(*x)
    for slope, exact in zip(slopes, want, strict=True):
        np.testing.assert_allclose(slope, exact, rtol=1e-12)


@pytest.mark.parametrize("label", sorted(sg.SWITCHES))
def test_no_jump_and_no_kink_at_the_ends_of_a_band(label):
    """Value and derivative agree 1e-9 band widths on either side of each end.  The hard form fails this at the switch, x = 0."""
    s = sg.SWITCHES[label]
    size = float(np.abs(np.asarray(sg.band(label, jnp.array(s.x), sg.WIDTHS["all_default"]))).max())

    def sides(widths, *ends):
        x = jnp.array([e + d for e in ends for d in (-1e-9, 1e-9)])
        value, slope = np.asarray(sg.band(label, x, widths)), np.asarray(jax.grad(lambda v: sg.band(label, v, widths).sum())(x))
        return max(np.abs(np.diff(a.reshape(-1, 2))).max() / size for a in (value, slope))
    assert sides(sg.WIDTHS["all_default"], 0.0 if s.x == sg.ONE_SIDED else -1.0, 1.0) < 1e-6
    assert sides(sg.cp.HARD, 0.0) > 1e-4


def test_stored_maximum_call_after_call():
    """Neither decreases nor passes the true maximum, and lacks at most 0.53 % of it.  400 calls (or levels) here; the bound is the
    largest value of (1 - step(t)) 0.02 t / (1 - 0.01 t), 0.522 % at t = 0.42, and holds call after call: a new value above the true
    maximum lacks that much of itself, any other one leaves the result closer to the maximum or as it is."""
    rng = np.random.default_rng(1)
    new = 1.0e3 * np.cumprod(1.0 + rng.uniform(-0.008, 0.009, (400, 16)), axis=0)
    level = jnp.asarray(new.T)
    one = jnp.ones((16, 1))
    stored, true, before = jnp.zeros(16), np.zeros(16), np.zeros(16)
    for x in new:
        stored, _ = hrd.icon_compute_field_tcond_max(rho=one, dz=one, temp=one, qc=jnp.asarray(x)[:, None], qr=0.0 * one, tcond_max=stored)
        true = np.maximum(true, x)
        got = np.asarray(stored)
        assert (got >= before).all() and (got <= true).all() and (got > (1.0 - 5.3e-3) * true).all()
        before = got
    np.testing.assert_allclose(hrd.icon_compute_field_dbzcmax(level), before, rtol=1e-13)
    assert (before < true).any()


def test_a_missing_echo_top_is_never_mixed_with_a_value():
    """An echo a quarter of a band below the threshold: its own level over a missing value, a mean with a valid one, and -999
    without any echo in the band."""
    x = jnp.array([0.25, 1.5])
    for pressure, own, valid in ((True, sg.P[1], 8.0e4), (False, sg.HEIGHT[1], 2.0e3)):
        f, echo = sg.echo_top(pressure), (0.0, sg.below(sg.Z18, x), 1.0, 1.0, 1.0, 1.0)
        got = np.asarray(f(x, DEFAULT, echo))
        np.testing.assert_allclose(got, [own, -999.0], rtol=1e-12)
        weight = 1.0 - 0.25**2 * (3.0 - 2.0 * 0.25)              # C1 step
        np.testing.assert_allclose(f(x, DEFAULT, echo, valid), [valid + weight * (own - valid), valid], rtol=1e-9)


def test_two_partly_reached_levels():
    """The upper one counts with its weight g1, the lower one with (1 - g1) g2: alone, over a storm, and over a valid stored value."""
    x = jnp.array([0.25])
    g1, g2 = (1.0 - t * t * (3.0 - 2.0 * t) for t in (0.25, 0.5))      # C1 step
    for pressure, level, valid in ((True, sg.P, 8.0e4), (False, sg.HEIGHT, 2.0e3)):
        f, partly = sg.echo_top(pressure), (0.0, sg.below(sg.Z18, x), 1.0, sg.below(sg.Z18, 2.0 * x))
        first, second, rest = g1, (1.0 - g1) * g2, (1.0 - g1) * (1.0 - g2)
        both = first * level[1] + second * level[3]
        np.testing.assert_allclose(f(x, DEFAULT, (*partly, 1.0, 1.0)), both / (first + second), rtol=1e-9)
        np.testing.assert_allclose(f(x, DEFAULT, (*partly, 1.0, 1.0), valid), both + rest * valid, rtol=1e-9)
        storm = float(f(x, HARD, (0.0, 0.0, 0.0, 1.0, 1.0, 300.0))[0])
        np.testing.assert_allclose(f(x, DEFAULT, (*partly, 1.0, 300.0)), both + rest * storm, rtol=1e-9)


def test_echo_top_where_two_neighbours_are_at_the_threshold():
    """The interpolation is 0 / 0 where the first level searched and the one above are both exactly at the threshold: the result stays
    between the two levels, and the slopes stay finite and bounded all around that point."""
    grid = jnp.concatenate([-jnp.geomspace(1e-9, 1.5, 24)[::-1], jnp.zeros(1), jnp.geomspace(1e-9, 1.5, 24)])
    a, b = (v.ravel() for v in jnp.meshgrid(grid, grid))
    for pressure, upper, lower in ((True, sg.P[2], sg.P[3]), (False, sg.HEIGHT[2], sg.HEIGHT[3])):
        def f(a, b):
            z = (0.0, 0.0, sg.below(sg.Z18, a), sg.below(sg.Z18, b), 1.0, 1.0)
            return sg.echo_top(pressure)(a, DEFAULT, z, top=3)
        got = np.asarray(f(a, b))
        found = np.asarray(b) < 1.0
        assert (got[~found] == -999.0).all()
        assert (got[found] >= min(upper, lower) - 1e-6).all() and (got[found] <= max(upper, lower) + 1e-6).all()
        slope = np.abs(np.asarray(jax.grad(lambda a, b: f(a, b).sum(), argnums=(0, 1))(a, b)))
        assert np.isfinite(slope).all() and slope.max() < 4.0 * abs(upper - lower)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_two_strong_echoes_one_above_the_other(dtype):
    """Below the echo top of a storm both levels of a pair are far above the threshold: the interpolation between them, which would
    extrapolate, is not used, and must not overflow either."""
    echo = jnp.array([[0.0, 1.0, 1.0e6, 1.0e6, 1.0e7, 1.0e5]], dtype)
    for routine, level in ((hrd.icon_compute_field_echotop, sg.P), (hrd.icon_compute_field_echotopinm, sg.HEIGHT)):
        def f(z, x):
            return routine(z, x, jnp.full((1, 1), -999.0, dtype), sg.DBZ)[0, 0]
        x = jnp.array([level], dtype)
        assert sorted((level[1], float(f(echo, x)), level[2]))[1] == float(f(echo, x))
        dz, dx = jax.grad(f, argnums=(0, 1))(echo, x)
        assert np.isfinite(np.asarray(dz)).all() and np.isfinite(np.asarray(dx)).all(), (dz, dx)
        assert (np.asarray(dz)[0, 1:3] != 0.0).all() and (np.asarray(dx)[0, 1:3] > 0.0).all()


def _dry(dtype):
    """Every array argument of the routines at 0: no water, no echo, no hail, no wind; levels as in ``smooth_gaps``."""
    zero = jnp.zeros((1, 6), dtype)
    x = zero[:, 0]
    p, z = sg.levels(x, *sg.P), sg.levels(x, *sg.HEIGHT)
    stored, wind = jnp.full((1, 1), -999.0, dtype), DEFAULT._replace(lwindeffect=True)
    return {
        "condensate": (lambda q: sum(hrd.icon_compute_field_tcond_max(rho=zero + 1.0, dz=zero + 100.0, temp=zero + 250.0, qc=q, qr=q,
                                                                      tcond_max=x, tcond10_max=x)), zero, 0.0),
        "column maximum": (hrd.icon_compute_field_dbzcmax, zero, 0.0),
        "layer maximum": (lambda a: hrd.icon_compute_field_dbzlmx(a, z, sg.levels(x, *sg.HEIGHT, 0.0), 1000.0, 5000.0), zero, 0.0),
        "echo top pressure": (lambda a: hrd.icon_compute_field_echotop(a, p, stored, sg.DBZ), zero, -999.0),
        "echo top height": (lambda a: hrd.icon_compute_field_echotopinm(a, z, stored, sg.DBZ), zero, -999.0),
        "embryos": (lambda d: jnp.stack(hrd.icon_compute_hail_statistics(d)), zero, 0.0),
        "diameter": (lambda q: hrd.icon_compute_field_dmhail_2mom_surf(sg.HAIL, q, zero), zero, None),
        "diameter by number": (lambda n: hrd.icon_compute_field_dmhail_2mom_surf(sg.HAIL, zero + 1.0e-3, n), zero, None),
        "largest hail": (lambda q: hrd.icon_compute_field_demaxhail_2mom_surf(sg.HAIL, q_hail=q, n_hail=q, rho=zero + 1.0, hail_gsp_rate=q[:, 0],
                                                                              kef_hail_s=q[:, 0]), zero, 0.0),
        "energy flux": (lambda q: hrd.icon_compute_field_kef_2mom_surf(sg.HAIL, q_hail=q, n_hail=q, config=DEFAULT), zero, 0.0),
        "energy flux by wind": (lambda u: hrd.icon_compute_field_kef_2mom_surf(sg.HAIL, q_hail=zero + 1.0e-3, n_hail=zero + 1.0, u=u, v=u,
                                                                               w=jnp.concatenate([u, u[:, :1]], axis=1), config=wind), zero, None),
    }


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
@pytest.mark.parametrize("name", sorted(_dry(jnp.float64)))
def test_derivatives_are_finite_without_water_hail_and_wind(name, dtype):
    f, x, value = _dry(dtype)[name]
    out = f(x)
    assert out.dtype == dtype and np.isfinite(np.asarray(out)).all()
    if value is not None:
        np.testing.assert_array_equal(out, value)
    for g in (jax.grad(lambda v: f(v).sum())(x), jax.jvp(f, (x,), (jnp.ones_like(x),))[1]):
        assert g.dtype == dtype and np.isfinite(np.asarray(g)).all(), g


def test_a_nan_stays_visible_at_the_default():
    """The steps and the masked square roots would otherwise turn it into a plausible number."""
    nan, one, up = jnp.array([[1.0, jnp.nan, 1.0]]), jnp.ones((1, 3)), jnp.array([[3.0, 2.0, 1.0]])
    hail = dict(q_hail=1e-3 * one, n_hail=one)
    largest = dict(rho=one, hail_gsp_rate=one[:, 0], kef_hail_s=one[:, 0])
    wind = dict(u=jnp.ones((1, 6)), v=jnp.ones((1, 6)), w=jnp.ones((1, 7)))
    windy = DEFAULT._replace(lwindeffect=True)
    out = {
        "temp": hrd.icon_compute_field_tcond_max(rho=one, dz=one, temp=nan, qc=one, qr=one, tcond10_max=one[:, 0])[1],
        "q": hrd.icon_compute_field_tcond_max(rho=one, dz=one, temp=one, qc=nan, qr=one, tcond_max=one[:, 0])[0],
        "maximum": hrd.icon_compute_field_dbzcmax(nan),
        "echo top": hrd.icon_compute_field_echotopinm(100.0 * nan, up, one[:, :1], sg.DBZ),
        "embryos": jnp.stack(hrd.icon_compute_hail_statistics(nan)),
        "mass": hrd.icon_compute_field_dmean_2mom(sg.HAIL, nan, one)[:, 1],
        "number": hrd.icon_compute_field_dmean_2mom(sg.HAIL, one, nan)[:, 1],
        **{k: hrd.icon_compute_field_demaxhail_2mom_surf(sg.HAIL, **hail, **{**largest, k: nan[:, 1]}) for k in ("hail_gsp_rate", "kef_hail_s")},
        **{k: hrd.icon_compute_field_kef_2mom_surf(sg.HAIL, q_hail=jnp.ones((1, 6)), n_hail=jnp.ones((1, 6)), **{**wind, k: jnp.nan * wind[k]},
                                                   config=windy) for k in wind},
    }
    assert {k for k, x in out.items() if not np.isnan(np.asarray(x)).all()} == set()


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_condensate_of_a_dry_column_has_the_derivative_of_the_new_value(dtype):
    """MAX(0, 0) with a stored 0: the larger of the two when water appears is the new one.  100 kg/m2 of air in every layer."""
    zero = jnp.zeros((1, 6), dtype)

    def f(water):
        return jnp.stack(hrd.icon_compute_field_tcond_max(rho=zero + 1.0, dz=zero + 100.0, temp=zero + 250.0, **water, tcond_max=zero[:, 0],
                                                          tcond10_max=zero[:, 0]))[:, 0]
    slope = jax.jacrev(f)({k: zero for k in ("qc", "qr", "qi", "qs", "qg", "qh")})
    for name, s in slope.items():
        np.testing.assert_allclose(s, 100.0, rtol=1e-12 if dtype == jnp.float64 else 1e-6, err_msg=name)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_maximum_of_a_dry_column_has_the_derivative_of_its_lowest_level(dtype):
    """Of several zeros the last one searched counts; a level outside the layer of dbzlmx never does."""
    zero = jnp.zeros((1, 6), dtype)
    z, half = sg.levels(zero[:, 0], *sg.HEIGHT), sg.levels(zero[:, 0], *sg.HEIGHT, 0.0)

    def layer(echo, low, up, top=0):
        return hrd.icon_compute_field_dbzlmx(echo, z, half, low, up, top)
    for f, level in ((hrd.icon_compute_field_dbzcmax, 5), (lambda d: hrd.icon_compute_hail_statistics(d)[0], 5),
                     (lambda a: layer(a, 1000.0, 5000.0), 5), (lambda a: layer(a, 2000.0, 7000.0), 4), (lambda a: layer(a, 5000.0, 7000.0, 2), 2)):
        np.testing.assert_array_equal(jax.grad(lambda v: f(v).sum())(zero), np.eye(6)[level:level + 1])
    np.testing.assert_array_equal(jax.grad(lambda v: layer(v, 10.0, 20.0).sum())(zero), 0.0)         # no level in the layer
    echo = jnp.array([[7.0, 5.0, 3.0, 4.0, 2.0, 9.0]], dtype)
    np.testing.assert_array_equal(jnp.stack([layer(echo, 2000.0, 7000.0), layer(echo, 10.0, 20.0)]), [[4.0], [0.0]])


@pytest.mark.parametrize("label", sorted(sg.SWITCHES))
def test_float32_agrees_with_float64(label):
    """Value and derivative along the band, relative to their size there."""
    out = []
    for dtype in (jnp.float32, jnp.float64):
        x = jnp.array(sg.SWITCHES[label].x, dtype)

        def f(v):
            return sg.band(label, v, sg.WIDTHS["all_default"])
        out.append([np.asarray(f(x)), np.asarray(jax.grad(lambda v: f(v).sum())(x))])
        assert all(a.dtype == dtype for a in out[-1])
    for single, double in zip(*out):
        np.testing.assert_allclose(single, double, rtol=0.0, atol=1e-3 * np.abs(double).max())


@pytest.mark.parametrize("widths", [sg.cp.HARD, sg.WIDTHS["all_default"]], ids=["hard", "default"])
def test_jit_equals_eager(widths):
    for label, s in sg.SWITCHES.items():
        x = jnp.array(s.x)

        def f(v):
            return sg.band(label, v, widths)
        np.testing.assert_allclose(jax.jit(f)(x), f(x), rtol=1e-12, atol=0.0, err_msg=label)


def test_the_reflectivity_keeps_the_widths_of_its_own_module():
    """The dispatcher adds no switch: its default is the default of icon_radar_reflectivity, its hard form that module's."""
    q = jnp.array([[2.0e-9, 1.05e-8, 1.0e-3]])
    zero = 0.0 * q
    c = hrd.icon_dbz3d_lin_constants(1, sg.cp.radar.CONFIGS[1]())
    args = dict(t=zero + 280.0, rho=zero + 1.0, q_cloud=zero, q_rain=q, q_ice=zero, q_snow=zero)
    hard = irr.IconRadarReflectivityConfig(**irr.ICON_RADAR_REFLECTIVITY_HARD_LIMIT)
    got = [np.asarray(hrd.icon_compute_field_dbz3d_lin(c, inwp_gscp=1, **args, **kw)) for kw in ({}, {"config": hard})]
    number = jnp.full(1, c["cloud_num"])
    want = [np.asarray(irr.icon_compute_field_dbz_1mom(c, n_cloud_s=number, igscpaer=0, **args, **kw)) for kw in ({}, {"config": hard})]
    np.testing.assert_array_equal(got, want)
    assert 0.0 < got[0][0, 1] < got[1][0, 1]                          # inside the band of the sibling's threshold


def test_gradient_from_rain_water_to_the_radar_products():
    """One storm column through the whole chain: rain mass -> reflectivity -> column maximum, layer maximum, echo tops."""
    q = jnp.array([[0.0, 1.0e-6, 2.0e-4, 8.0e-4, 1.0e-3, 6.0e-4]])
    zero = 0.0 * q
    c = hrd.icon_dbz3d_lin_constants(1, sg.cp.radar.CONFIGS[1]())
    p, z, half = jnp.array([sg.P]), jnp.array([sg.HEIGHT]), jnp.array([[*sg.HEIGHT, 0.0]])
    missing = jnp.full((1, 1), -999.0)

    def f(s):
        echo = hrd.icon_compute_field_dbz3d_lin(c, inwp_gscp=1, t=zero + 280.0, rho=zero + 1.0, q_cloud=zero, q_rain=q * s, q_ice=zero, q_snow=zero)
        return jnp.stack([hrd.icon_compute_field_dbzcmax(echo)[0] / 1e4, hrd.icon_compute_field_dbzlmx(echo, z, half, 2000.0, 5000.0)[0] / 1e4,
                          hrd.icon_compute_field_echotop(echo, p, missing, sg.DBZ)[0, 0] / 1e4,
                          hrd.icon_compute_field_echotopinm(echo, z, missing, sg.DBZ)[0, 0] / 1e3])
    check_grads(f, (jnp.ones((1, 6)),), order=1, modes=["fwd", "rev"], eps=1e-6, atol=1e-6, rtol=1e-6)
    grad = np.asarray(jax.jacrev(f)(jnp.ones((1, 6))))[:, 0]
    assert np.isfinite(grad).all() and (np.abs(grad).max(axis=1) > 1e-2).all(), grad
