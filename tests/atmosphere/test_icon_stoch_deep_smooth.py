"""RULE 5 tests of the smooth default of ICON's stochastic deep convection.

* HARD LIMIT: every width 0 is ICON, bitwise, on the band cells too (test_icon_stoch_deep_oracle.py).
* GAP: per banked cell, each width field alone at its default and all together against the hard limit, stored in
  icon_stoch_deep_smooth_gaps.json (port/smooth_gaps.py).
* GRADIENT: at the default, through every switch of RULES.md.
* MEANING: averaged over the uniform numbers, the smooth count is a Poisson count, and one step from a whole number of clouds
  is ICON's expected step, value and derivative; for whole counts and whole numbers of clouds the smooth code is ICON's.
"""
import functools
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.convection import icon_stoch_deep as sd

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_stoch_deep_sde"
BANK = PV / "banked" / "fixtures"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"nwp_stoch_deep_sde_{name}", PV / "port" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sg, es = _load("smooth_gaps"), _load("ensemble_statistics")
TABLE = json.loads(Path(__file__).with_name("icon_stoch_deep_smooth_gaps.json").read_text())
CASES = sg.load(BANK)
HARD = sd.IconStochDeepConfig(**sd.ICON_NWP_STOCH_DEEP_SDE_HARD_LIMIT)
DEFAULT = sd.IconStochDeepConfig()
AREA = 2.0 ** 31                                            # m2, as the band cells of the bank
ONE = DEFAULT.mean_cloud_mass_flux / AREA                   # kg/m2/s, flux of one mean cloud
U = sd.icon_minstd_uniform(sd.icon_minstd_state(20261224))[1]


def test_defaults_and_refused_widths():
    assert sg.DEFAULT == {"count_width": 1.0, "comparison_rel_width": 0.01, "limiter_rel_width": 0.01, "positive_part_rel_width": 0.01}
    assert dict.fromkeys(sg.DEFAULT, 0.0) == sd.ICON_NWP_STOCH_DEEP_SDE_HARD_LIMIT
    for name in sg.DEFAULT:
        for bad in (-0.1, True, float("nan")):
            with pytest.raises(ValueError, match=name):
                sd.icon_deep_stoch_sde(0.01, 1, AREA, 0.0, 0.0, U, 600.0, DEFAULT._replace(**{name: bad}))
    for call in (lambda: sd.icon_poisson(1.0, 0.5, 1.5),
                 lambda: sd.icon_deep_stoch_sde(0.01, 1, AREA, 0.0, 0.0, U, 600.0, DEFAULT._replace(count_width=1.5))):
        with pytest.raises(ValueError, match="count_width"):
            call()


# ------------------------------------------------------------------------------------------------------------- gaps
@pytest.mark.parametrize("arm", sorted(sg.ARMS))
def test_default_gap_per_cell_is_the_recorded_one(icon_gaps, arm):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", BANK)[arm]
    assert got.keys() == TABLE[arm].keys() == CASES.keys()
    for case, recorded in TABLE[arm].items():
        assert got[case].keys() == recorded.keys(), case
        for name, ref in recorded.items():
            icon_gaps.check(got[case][name], ref, sg.FLOOR)


# width field, output: which cells of deep_bands must differ from ICON with this width alone, by (type, clouds, flux / ONE, bulk flux / ONE)
def _near(x, *values):
    return np.isclose(np.asarray(x)[:, None], values, rtol=1e-4, atol=0.0).any(axis=1)


BANDS = {
    ("count_width", "clouds present below 0.9: flux kept", "flux"): lambda k, n, f, m: _near(n, 0.003, 0.3, 0.7) & (f > 0),
    ("count_width", "clouds present below 0.1: counted", "cell_clouds"): lambda k, n, f, m: (k == 1) & _near(n, 0.093, 0.097),
    ("comparison_rel_width", "no cloud left: flux removed", "flux"): lambda k, n, f, m: _near(n, 0.903, 0.907) & (f > 0),
    ("comparison_rel_width", "below 0.1 clouds: not counted", "cell_clouds"): lambda k, n, f, m: (k == 1) & _near(n, 0.093, 0.097),
    ("limiter_rel_width", "floor of the number of clouds", "mean_flux"): lambda k, n, f, m: (k == 1) & (n < 2e-10) & (f > 0),
    ("positive_part_rel_width", "flux >= 0", "flux"): lambda k, n, f, m: _near(n, 1.0) & _near(f, 0.003, 0.007),
    ("positive_part_rel_width", "number >= 0", "clouds"): lambda k, n, f, m: _near(n, 0.003, 0.007),
}


@pytest.mark.parametrize("switch", BANDS, ids=lambda s: s[1])
def test_every_switch_has_a_recorded_gap(switch):
    """Non-vacuity: every band cell built for a switch moves under its width field alone."""
    z = CASES["deep_bands"][0]
    clouds, area = z["in_pclnum"] * z["in_cell_area"], z["in_cell_area"]
    cells = np.flatnonzero(BANDS[switch](z["in_ktype"], clouds, z["in_pclmf"] / ONE, z["in_mfb"] / ONE))
    assert (area == AREA).all() and cells.size >= 8
    recorded = TABLE[switch[0]]["deep_bands"][switch[2]]
    assert min(recorded.get(str(i), 0.0) for i in cells) > 1e-6


# -------------------------------------------------------------------------------------------- the count, one draw
@pytest.mark.parametrize("width", [1.0, 0.1])
@pytest.mark.parametrize("mean", [0.1, 1.0, 3.0, 100.0, 400.0])
def test_average_count_and_average_derivative_are_those_of_a_poisson_count(mean, width):
    """Over equally spaced uniform numbers.  Variance: mean - c width sum min(P(n), P(n+1)), c = int S (1 - S) over the step."""
    n = 200_000
    u = (jnp.arange(n) + 0.5) / n
    c, dc = jax.jvp(lambda m: sd.icon_poisson(m, u, width), (jnp.full(n, mean),), (jnp.ones(n),))
    p = np.exp(np.array([k * np.log(mean) - mean - es.math.lgamma(k + 1.0) for k in range(1000)]))
    np.testing.assert_allclose(c.mean(), mean, rtol=1e-4)
    np.testing.assert_allclose(dc.mean(), 1.0, rtol=5e-3)
    np.testing.assert_allclose(c.var(), mean - 0.10823 * width * np.minimum(p[1:], p[:-1]).sum(), rtol=1e-3)
    assert float(dc.min()) >= 0.0 and np.isfinite(dc).all()
    icon = sd.icon_poisson(jnp.full(n, mean), u)
    assert float(jnp.abs(c - icon).max()) <= 0.5 + 1e-9
    share = float((c != icon).mean())
    assert 0.2 * width < share / min(mean, 1.0) <= 1.5 * width


def test_count_without_a_mean_and_its_limits():
    u = jnp.array([0.0, 0.3, 1.0 - 2.0 ** -53])
    np.testing.assert_array_equal(sd.icon_poisson(0.0, u, 1.0), 0.0)
    np.testing.assert_array_equal(jax.vmap(jax.grad(lambda m, x: sd.icon_poisson(m, x, 1.0)), (None, 0))(0.0, u), 0.0)
    np.testing.assert_array_equal(sd.icon_poisson(-0.5, u, 1.0), 0.0)
    assert np.isnan(sd.icon_poisson(jnp.array([jnp.nan, jnp.inf, -0.951, 1.08e8]), 0.5, 1.0)).all()


@pytest.mark.parametrize("diff", [jax.jacfwd, jax.jacrev])
def test_first_count_of_the_table_has_no_step_below_it(diff):
    """u = 0 (seed 0) with means whose table starts above 0: ICON's count, the same for a slightly other mean, so the derivative is 0."""
    mean = jnp.array([301.0, 500.0, 1000.0])
    count = jax.vmap(lambda m: sd.icon_poisson(m, 0.0, 1.0))
    np.testing.assert_array_equal(count(mean), sd.icon_poisson(mean, 0.0))
    np.testing.assert_array_equal(count(mean * (1.0 + 1e-7)), count(mean))
    assert float(count(mean).min()) >= 1.0
    np.testing.assert_array_equal(jax.vmap(diff(lambda m: sd.icon_poisson(m, 0.0, 1.0)))(mean), 0.0)


@pytest.mark.parametrize("mean, m", [(301.0, 1), (310.0, 2)])
def test_derivatives_at_the_first_counts_of_a_table_that_starts_above_zero(mean, m):
    """The table starts at m clouds, P(m) = 6e-129 and 1e-130.  u on either side of the jump from m to m + 1 (0.75 and 1.2 P(m)) and in
    the step from m + 1 to m + 2 (100 P(m)): first and second derivative, with the P(m - 1) and P(m - 2) that the table leaves out."""
    u = np.exp(m * np.log(mean) - mean - es.math.lgamma(m + 1.0)) * np.array([0.75, 1.2, 100.0])

    def f(mean):
        return sd.icon_poisson(mean, u, 1.0)

    np.testing.assert_array_equal(sd.icon_poisson(mean, u), [m, m + 1, m + 1])
    assert (np.abs(jax.jacfwd(f)(mean)) > 0.1).all()
    check_grads(f, (mean,), order=2, modes=("fwd", "rev"), eps=1e-4)


def test_count_is_within_half_a_cloud_of_icons_at_the_ends_of_the_table():
    """The largest uniform numbers below 1 lie above the last limit of ICON's table for many means: no step there either."""
    mean = jnp.logspace(-3.0, 4.0, 200)
    u = 1.0 - 2.0 ** -53 * jnp.array([1.0, 2.0, 4.0, 8.0])
    u = jnp.concatenate([u, 1.0 - u])[:, None]
    assert float(jnp.abs(sd.icon_poisson(mean, u, 1.0) - sd.icon_poisson(mean, u)).max()) <= 0.5


def test_slope_in_the_middle_of_the_first_step():
    """u = P(N = 0) = exp(-mean): half a cloud, and d count / d mean = S'(1/2) P(0) / P(1) = 1.875 / mean, however small the mean."""
    mean = 10.0 ** -jnp.arange(1.0, 10.0)
    count, slope = jax.vmap(lambda m, x: jax.value_and_grad(lambda m: sd.icon_poisson(m, x, 1.0))(m))(mean, jnp.exp(-mean))
    np.testing.assert_allclose(count, 0.5, rtol=1e-6)                       # one bit of exp(-mean) is 1e-7 of the step at 1e-9
    np.testing.assert_allclose(slope * mean, 1.875, rtol=1e-6)


@pytest.mark.parametrize("mean", [0.5, 7.0, 310.0])
def test_count_derivatives(mean):
    """First and second derivative of the custom rule, for the first three uniform numbers on either side of ICON's jumps that
    lie in the rising part of a step."""
    u = np.linspace(0.02, 0.98, 97)
    dc = np.asarray(jax.vmap(jax.grad(lambda m, x: sd.icon_poisson(m, x, 1.0)), (None, 0))(mean, u))
    c = np.asarray(sd.icon_poisson(mean, u, 1.0))
    inside = np.flatnonzero((np.abs(c - np.floor(c) - 0.5) < 0.4))
    for side in (c > np.asarray(sd.icon_poisson(mean, u)), c < np.asarray(sd.icon_poisson(mean, u))):
        i = [k for k in inside if side[k]][:3]
        assert len(i) == 3 and (dc[i] > 0.0).all()
        check_grads(lambda m, i=np.array(i): sd.icon_poisson(m, u[i], 1.0), (mean,), order=2, modes=("fwd", "rev"), eps=1e-4)


@pytest.mark.parametrize("width", [1.0, 0.3])
def test_parts_of_the_count_are_the_poisson_probabilities(width):
    """n + r clouds are n with the weight 1 - r and n + 1 with the weight r: averaged over the uniform number, each whole number
    from 0 to 7 has its Poisson probability, and so has the derivative with respect to the mean."""
    mean, n = 2.3, 200_000
    u = (jnp.arange(n) + 0.5) / n
    k = np.arange(8)

    def share(mean):
        c = sd.icon_poisson(jnp.full(n, mean), u, width)
        lo = jnp.floor(c)
        return jnp.stack([jnp.where(lo == j, 1.0 - (c - lo), 0.0) + jnp.where(lo + 1.0 == j, c - lo, 0.0) for j in k]).mean(axis=1)

    p, dp = jax.jvp(share, (mean,), (1.0,))
    want = np.exp(-mean) * mean ** k / np.array([es.math.factorial(j) for j in k])
    np.testing.assert_allclose(p, want, atol=1e-5)
    np.testing.assert_allclose(dp, np.concatenate([[0.0], want[:-1]]) - want, atol=1e-3)


# ------------------------------------------------------------------------------------------------ between whole numbers
FIELDS = ("cloud_number", "cloud_mass_flux", "births", "deaths", "mass_flux_born", "mass_flux_died", "mean_flux_per_cloud", "death_mean")


@pytest.mark.parametrize("cell", [
    dict(area=2.5e9, clouds=4.0, flux=0.03, bulk=0.03), dict(area=2.5e9, clouds=0.0, flux=0.0, bulk=0.05),
    dict(area=4.0e8, clouds=0.35, flux=0.02, bulk=0.05), dict(area=1.0e10, clouds=17.6, flux=0.04, bulk=0.06),
    dict(area=1.0e13, clouds=2000.4, flux=0.005, bulk=0.0495), dict(area=1.0e13, clouds=40000.7, flux=0.09, bulk=0.0009),
], ids=["whole", "no cloud", "less than one cloud", "17.6 clouds", "cap", "cap, negative births"])
def test_between_whole_numbers_the_step_is_the_mean_of_icons_steps(cell, monkeypatch):
    """count_width alone: the eight steps of the hard form (clouds present, births, deaths, each at the two neighbouring whole
    numbers), weighted here by hand."""
    area, x, bulk = cell["area"], cell["clouds"], cell["bulk"]
    draw, u1, u50 = sd.icon_poisson, U[..., 0], U[..., 49]

    def step(clouds, flux, config):
        return sd.icon_deep_stoch_sde(bulk, 1, area, clouds / area, flux, U, 600.0, config)

    got = step(x, cell["flux"], HARD._replace(count_width=1.0))
    births = float(draw(got.birth_mean, u1, 1.0))
    want = dict.fromkeys(FIELDS, 0.0)
    for m in (np.floor(x), np.floor(x) + 1.0):
        weight_m, flux = 1.0 - abs(x - m), cell["flux"] * m / x if x else 0.0
        deaths = float(draw(step(m, flux, HARD).death_mean, u50, 1.0))
        for b in (np.floor(births), np.floor(births) + 1.0):
            for d in (np.floor(deaths), np.floor(deaths) + 1.0):
                monkeypatch.setattr(sd, "icon_poisson", lambda mean, u, width=0.0, b=b, d=d: jnp.where(u == u1, b, d))
                icon = step(m, flux, HARD)
                monkeypatch.setattr(sd, "icon_poisson", draw)
                for k in FIELDS:
                    want[k] += weight_m * (1.0 - abs(births - b)) * (1.0 - abs(deaths - d)) * float(getattr(icon, k))
    for k in FIELDS:
        np.testing.assert_allclose(getattr(got, k), want[k], rtol=1e-9, atol=1e-300, err_msg=k)
    assert cell["area"] < 1e13 or births + deaths + 100 > 5120
    np.testing.assert_allclose(got.cell_clouds, got.cloud_number * area, rtol=1e-15)


def test_whole_counts_through_the_smooth_code_are_icons(monkeypatch):
    """Control: with ICON's whole counts in place of the smooth ones the smooth code gives the hard form up to round-off, in every
    banked cell that holds a whole number of clouds and no flux without a cloud."""
    draw = sd.icon_poisson
    hard = sg.outputs(CASES, sg.HARD)
    monkeypatch.setattr(sd, "icon_poisson", lambda mean, u, width=0.0: draw(mean, u))
    soft, cells = sg.outputs(CASES, sg.ARMS["count_width"]), 0
    for case, (z, _, _) in CASES.items():
        clouds = z["in_pclnum"] * z["in_cell_area"]
        whole = (np.abs(clouds - np.rint(clouds)) < 1e-9) & (clouds > -0.5) & ((clouds > 0.5) | (z["in_pclmf"] == 0.0))
        cells += int(whole.sum())
        for k in sg.OUTPUTS:
            np.testing.assert_allclose(soft[case][k][whole], hard[case][k][whole], rtol=1e-9, atol=1e-9, err_msg=f"{case} {k}")
    assert cells > 700


def test_cap_sets_in_smoothly(monkeypatch):
    """Births rising from 4990 to 4992 with 29 deaths: ICON's cap at 5120 numbers takes a whole cloud from each at 4992 births.
    Between whole counts the default is the mean of the two results: no jump in any output."""
    monkeypatch.setattr(sd, "icon_poisson", lambda mean, u, width: mean)
    births = 4990.0 + jnp.arange(201) / 100.0
    out = [np.asarray(x) for x in sd.icon_deep_stoch_sde(births, 1, 1.0, 29.0, 29.0, jnp.broadcast_to(U, (201, 5120)), 1.0, DEFAULT._replace(
        mean_cloud_mass_flux=1.0, mean_cloud_lifetime_s=1.0))]
    counts = dict(zip(sd.IconStochDeepOutput._fields, out, strict=True))
    np.testing.assert_array_equal([counts["births"][[0, 100, 200]], counts["deaths"][[0, 100, 200]]], [[4990, 4991, 4991], [29, 29, 28]])
    for name, x in counts.items():
        for half in (x[:101], x[100:]):                                                         # linear in each half
            assert np.abs(np.diff(half)).max() <= 1.01 * abs(half[-1] - half[0]) / 100 + 1e-9, name


def test_whole_number_of_clouds():
    """Continuous there; the derivative with respect to the number is finite on both sides."""
    def f(clouds):
        o = sd.icon_deep_stoch_sde(0.05, 1, 1.0e10, clouds / 1.0e10, 0.03, U, 600.0)
        return jnp.stack([o.cloud_number * 1.0e10, o.cloud_mass_flux / 0.03, o.deaths])

    below, at, above = (np.asarray(f(3.0 + h)) for h in (-1e-9, 0.0, 1e-9))
    np.testing.assert_allclose(below, at, rtol=1e-7)
    np.testing.assert_allclose(above, at, rtol=1e-7)
    slopes = np.stack([np.asarray(jax.jacfwd(f)(3.0 + h)) for h in (-1e-9, 1e-9)])
    assert np.isfinite(slopes).all() and (slopes[:, 0] != 0.0).all()


def test_more_clouds_than_an_int32_gives_nan():
    out = sd.icon_deep_stoch_sde(0.0, 1, 1.0, jnp.array([2.2e9, 5.0]), 0.0, jnp.broadcast_to(U, (2, 5120)), 1.0e-3)
    assert np.isnan(out.cloud_number[0]) and np.isnan(out.cloud_mass_flux[0]) and out.cloud_number[1] == 5.0


def test_undefined_input_gives_nan_in_its_cell_only():
    nan = jnp.nan
    bulk, number, flux = jnp.array([[nan, 3e-10, 0.03], [0.05, nan, 0.03], [0.05, 3e-10, nan], [0.05, 3e-10, 0.03]]).T
    out = sd.icon_deep_stoch_sde(bulk, 1, 1.0e10, number, flux, jnp.broadcast_to(U, (4, 5120)), 600.0)
    assert np.isnan(out.cloud_mass_flux[:3]).all() and np.isnan(out.cloud_number[:2]).all()
    one = sd.icon_deep_stoch_sde(0.05, 1, 1.0e10, 3e-10, 0.03, U, 600.0)
    for a, b in zip(out, one, strict=True):
        np.testing.assert_allclose(a[3], b, rtol=1e-12)


def test_cap_beyond_4_byte_integers_gives_nan(monkeypatch):
    """Guard G5 with counts between whole numbers."""
    monkeypatch.setattr(sd, "icon_poisson", lambda mean, u, width: mean)
    births = jnp.array([1.6e6, 3.319e6, 0.0]) + 0.5
    out = sd.icon_deep_stoch_sde(births, 1, 1.0, 1.6e6, 1.0, jnp.full((3, 5120), 0.5), 1.0, DEFAULT._replace(
        mean_cloud_mass_flux=1.0, mean_cloud_lifetime_s=1.0))
    for x in (out.births, out.cloud_number, out.cloud_mass_flux):
        np.testing.assert_array_equal(np.isnan(x), [False, True, False])
    # a whole count is itself: the last one inside G5 is defined, although its neighbour is not
    births = 1049545.0 + np.arange(10.0)               # and as many deaths: a cell without clouds
    hard, soft = (sd.icon_deep_stoch_sde(births, 1, 1.0, 0.0, 0.0, jnp.full((10, 2048), 0.5), 1.0, c._replace(
        mean_cloud_mass_flux=1.0, mean_cloud_lifetime_s=1.0)).births for c in (HARD, DEFAULT))
    np.testing.assert_array_equal(np.isnan(hard), np.arange(10) > 5)
    np.testing.assert_array_equal(soft, hard)


# --------------------------------------------------------------------------------------------------------- gradients
# switch of RULES.md -> width field, output, cell: clouds, flux / ONE, bulk flux / ONE, time step [s], type
SWITCHES = {
    "births": ("count_width", "births", (3.4, 4.0, 5.0, 600.0, 1)),
    "deaths": ("count_width", "deaths", (3.4, 4.0, 5.0, 600.0, 1)),
    "part of a cloud present": ("count_width", "flux", (0.4, 0.5, 0.1, 600.0, 1)),
    "cap": ("count_width", "flux", (2000.4, 2100.0, 24750.0, 600.0, 1)),
    "flux without a cloud": ("comparison_rel_width", "flux", (0.004, 0.5, 0.1, 1.0, 1)),
    "flux without a cloud, not deep": ("comparison_rel_width", "flux", (0.004, 0.5, 0.1, 600.0, 2)),
    "flux >= 0": ("positive_part_rel_width", "flux", (1.4, 0.006, 0.1, 1.0, 1)),
    "number >= 0, not deep": ("positive_part_rel_width", "clouds", (0.004, 0.5, 0.1, 600.0, 2)),
    "floor of the clouds": ("limiter_rel_width", "mean_flux", (0.0, 0.0, 1.002e-10, 1.0, 1)),
}
# ICON's thresholds of 0.9 and 0.1 clouds: with whole counts only
SWITCHES_WHOLE = {
    "0.9 clouds": ("comparison_rel_width", "flux", (0.904, 0.5, 0.1, 1.0, 1)),
    "0.1 clouds": ("comparison_rel_width", "cell_clouds", (0.094, 0.0, 0.1, 1.0, 1)),
}
CELL_OUTPUTS = ("clouds", "flux", "cell_clouds", "births", "deaths", "mean_flux", "born", "died", "birth_mean", "death_mean", "mass_flux")


def _cells(switches, widths):
    """``f(relative changes [cell, 6])`` of bulk flux, number, flux, area, mean flux and lifetime of a cloud: CELL_OUTPUTS per cell."""
    clouds, flux, bulk, dt, ktype = np.array([c for _, _, c in switches.values()]).T
    x0 = jnp.stack(jnp.broadcast_arrays(bulk * ONE, clouds / AREA, flux * ONE, AREA, DEFAULT.mean_cloud_mass_flux,
                                        DEFAULT.mean_cloud_lifetime_s), axis=1)

    def one(x, dt, ktype):
        bulk, number, flux, area, mean_mf, tau = x
        o = sd.icon_deep_stoch_sde(bulk, ktype, area, number, flux, U, dt, DEFAULT._replace(
            mean_cloud_mass_flux=mean_mf, mean_cloud_lifetime_s=tau, **widths))
        return jnp.stack([o.cloud_number * area, o.cloud_mass_flux / ONE, o.cell_clouds, o.births, o.deaths,
                          o.mean_flux_per_cloud / DEFAULT.mean_cloud_mass_flux, o.mass_flux_born / ONE, o.mass_flux_died / ONE,
                          o.birth_mean, o.death_mean, o.mass_flux / ONE])
    return jax.jit(lambda d: jax.vmap(one)(x0 * (1.0 + d), dt, ktype)), jnp.zeros((clouds.size, 6))


@functools.lru_cache(maxsize=None)
def _gradient(whole, *hard):
    switches = SWITCHES_WHOLE if whole else SWITCHES
    f, zero = _cells(switches, {**({"count_width": 0.0} if whole else {}), **dict.fromkeys(hard, 0.0)})
    pick = np.array([[k == name for name in CELL_OUTPUTS] for _, k, _ in switches.values()], float)       # one output per cell
    return dict(zip(switches, np.asarray(jax.jit(jax.grad(lambda d: (f(d) * pick).sum()))(zero)), strict=True))


@pytest.mark.parametrize("whole", [False, True])
def test_check_grads(whole):
    """All eleven outputs of the cells of every switch."""
    f, zero = _cells(SWITCHES_WHOLE, {"count_width": 0.0}) if whole else _cells(SWITCHES, {})
    check_grads(f, (zero,), order=1, modes=("fwd", "rev"), eps=1e-7, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("switch", [*SWITCHES, *SWITCHES_WHOLE])
def test_every_switch_carries_a_derivative(switch):
    whole = switch in SWITCHES_WHOLE
    field = {**SWITCHES, **SWITCHES_WHOLE}[switch][0]
    grad, without = (_gradient(whole, *hard)[switch] for hard in ((), (field,)))
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0.0
    assert np.abs(grad - without).max() > 1e-3 * np.abs(grad).max()        # the band itself carries derivative


def test_default_gradient_is_finite_and_jit_equals_eager_in_every_banked_cell():
    for _, _, params, (bulk, ktype, area, number, flux, dt), u in sg.groups(CASES):
        config = DEFAULT._replace(mean_cloud_mass_flux=params[0], mean_cloud_lifetime_s=params[1])

        def f(bulk, number, flux, area, ktype=ktype, u=u, dt=dt, config=config):
            return sd.icon_deep_stoch_sde(bulk, ktype, area, number, flux, u, dt, config)

        state = tuple(map(jnp.asarray, (bulk, number, flux, area)))
        grads = jax.jit(jax.jacrev(lambda *a, f=f: jnp.stack([x.sum() for x in f(*a)]), argnums=(0, 1, 2, 3)))(*state)
        assert all(g.shape == (11, bulk.size) and np.isfinite(g).all() for g in grads)              # each output by itself
        for k, a, b in zip(sd.IconStochDeepOutput._fields, jax.jit(f)(*state), f(*state), strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-11, atol=1e-14, err_msg=k)


def test_derivatives_are_finite_down_to_the_smallest_numbers():
    """A bulk flux, a number of clouds or an ensemble flux as a smooth switch of a host leaves them: 10^-1 to 10^-307.  1 / clouds^2 overflows
    below 1e-154, and so would 1 / width^2 of a step above the last count of the table."""
    tiny = 10.0 ** -jnp.arange(1.0, 308.0, 3.0)
    ones = jnp.ones_like(tiny)
    for diff in (jax.jacfwd, jax.jacrev):
        count = jax.vmap(diff(lambda m: sd.icon_poisson(m, jnp.array([0.0, 0.3, 1.0 - 2.0 ** -53]), 1.0)))(tiny)
        assert np.isfinite(count).all() and (count[:, :2] == 0.0).all()
        slopes = jax.jit(jax.vmap(diff(lambda x: jnp.stack(sd.icon_deep_stoch_sde(x[0], 1, AREA, x[1] / AREA, x[2], U, 600.0)))))
        for cell in ((tiny, 0.0, 0.0), (tiny, 3.4, ONE), (5.0 * ONE, tiny, ONE), (5.0 * ONE, tiny, tiny * ONE), (0.0, 3.4, tiny), (tiny, tiny, tiny)):
            assert np.isfinite(slopes(jnp.stack([x * ones for x in cell], axis=1))).all()


def test_uniform_numbers_are_constants():
    g = jax.grad(lambda u: sd.icon_deep_stoch_sde(0.05, 1, 1.0e10, 3.4e-10, 0.03, u, 600.0).cloud_mass_flux)(U)
    np.testing.assert_array_equal(g, 0.0)
