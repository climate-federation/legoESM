"""RULE 5 tests of the smooth default of ICON's stochastic shallow convection.

* HARD LIMIT: every width 0 is ICON, bitwise under glibc's exp / log / pow / tgamma and fixed XLA flags, on the band cells too
  (test_icon_stoch_shallow_oracle.py).
* GAP: per banked cell, each width field alone at its default and all together against the hard limit, stored in
  icon_stoch_shallow_smooth_gaps.json (port/smooth_gaps.py).
* GRADIENT: at the default, through every switch of RULES.md.
* MEANING: between whole numbers of clouds a step is the mean of ICON's steps for the whole ones; from a whole number of clouds
  one step averaged over the numbers that decide the counts is ICON's expected step below the cap, value and derivative.
The smooth count itself is tested in test_icon_stoch_deep_smooth.py.
"""
import functools
import importlib.util
import itertools
import json
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.convection import icon_stoch_deep as sd
from legoesm.atmosphere.physics.convection import icon_stoch_shallow as ss

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_stoch_shallow_sde"
BANK = PV / "banked" / "fixtures"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"nwp_stoch_shallow_sde_{name}", PV / "port" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sg, es = _load("smooth_gaps"), _load("ensemble_statistics")
TABLE = json.loads(Path(__file__).with_name("icon_stoch_shallow_smooth_gaps.json").read_text())
CASES = sg.load(BANK)
HARD = ss.IconStochShallowConfig(**ss.ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT)
DEFAULT = ss.IconStochShallowConfig()
AREA = 2.0 ** 27                                            # m2, as the band cells of the bank
PASSIVE = DEFAULT.passive_cloud_mass_flux                   # kg/s, flux of a mean passive cloud
ONE = PASSIVE / AREA                                        # kg/m2/s
U = sd.icon_minstd_uniform(sd.icon_minstd_state(20261224))[1]
SURFACE = dict(sensible_heat_flux=-20.0, latent_heat_flux=-150.0, temperature=295.0, geopotential_base=9.0e3, mse_excess=1.0e4)


def _run(clouds, flux, u=U, bulk=0.05, area=AREA, dt=300.0, ktype=2, config=DEFAULT, spinup=False, **over):
    """``clouds`` per cell and ``flux`` [kg/m2/s], each (active, passive).  Under jit: faster than one compilation per operation."""
    scheme = jax.jit(functools.partial(ss.icon_shallow_stoch_sde, config=config, spinup=spinup))
    return scheme(bulk, ktype, area, *(SURFACE | over).values(), jnp.asarray(clouds) / area, jnp.asarray(flux), u, dt)


def test_defaults_and_refused_widths():
    assert sg.DEFAULT == {"count_width": 1.0, "comparison_rel_width": 0.01, "limiter_rel_width": 0.01, "positive_part_rel_width": 0.01}
    assert dict.fromkeys(sg.DEFAULT, 0.0) == ss.ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT
    for name, values in [*((k, (-0.1, True, float("nan"))) for k in sg.DEFAULT), ("count_width", (1.5,)), ("limiter_rel_width", (2.0,))]:
        for bad in values:
            with pytest.raises(ValueError, match=name):
                _run([1.0, 1.0], [0.0, 0.0], config=DEFAULT._replace(**{name: bad}))


# ------------------------------------------------------------------------------------------------------------- gaps
@pytest.mark.parametrize("arm", sorted(sg.ARMS))
def test_default_gap_per_cell_is_the_recorded_one(icon_gaps, arm):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", BANK)[arm]
    assert got.keys() == TABLE[arm].keys() == CASES.keys()
    for case, recorded in TABLE[arm].items():
        assert got[case].keys() == recorded.keys(), case
        for name, ref in recorded.items():
            icon_gaps.check(got[case][name], ref, sg.FLOOR)


def _near(x, *values):
    return np.isclose(np.asarray(x)[:, None], values, rtol=1e-4, atol=0.0).any(axis=1)


# width field, switch, output: which cells of bands (or of the case named) must differ from ICON with this width alone.  x: inputs, n: active
# clouds, f: active flux in units of ONE
BANDS = {
    ("count_width", "part of a cloud below 0.9: flux kept", "flux_a"): lambda x, n, f: _near(n, 0.3, 0.7) & _near(f, 1.0),
    ("count_width", "part of a cloud below 0.1: counted", "cell_clouds"): lambda x, n, f: _near(n + x["pclnum"][1] * x["cell_area"], 0.093, 0.097),
    ("count_width", "part of a cloud: spin-up in part", "clouds_a", "spinup_bands"): lambda x, n, f: n + x["pclnum"][1] * x["cell_area"] < 1.0,
    ("comparison_rel_width", "small upward sensible heat flux", "born_scale_a"): lambda x, n, f: _near(-x["shfl"], 0.3, 0.7),
    ("comparison_rel_width", "small upward latent heat flux", "born_scale_a"): lambda x, n, f: _near(-x["lhfl"], 0.3, 0.7),
    ("comparison_rel_width", "clouds with little flux die", "death_mean_a"): lambda x, n, f: _near(n, 1.0) & _near(f, 0.00003, 0.00007),
    ("comparison_rel_width", "above 0.9 clouds: these can die", "death_mean_a"): lambda x, n, f: _near(n, 0.903, 0.907) & (f > 0),
    ("comparison_rel_width", "no cloud left: flux removed", "flux_a"): lambda x, n, f: _near(n, 0.903, 0.907) & (f > 0),
    ("comparison_rel_width", "below 0.1 clouds: not counted", "cell_clouds"): lambda x, n, f: _near(n + x["pclnum"][1] * x["cell_area"], 0.093, 0.097),
    ("limiter_rel_width", "floor of the active flux", "born_scale_a"): lambda x, n, f: x["dh"] < 0,
    ("limiter_rel_width", "all clouds due to die", "death_mean_a"): lambda x, n, f: _near(n, 5.0) & (f < 0.01),
    ("positive_part_rel_width", "flux >= 0", "flux_a"): lambda x, n, f: _near(n, 1.0) & _near(f, 0.003, 0.007),
    ("positive_part_rel_width", "number >= 0", "clouds_a"): lambda x, n, f: _near(n, 0.003, 0.007),
}


@pytest.mark.parametrize("switch", BANDS, ids=lambda s: s[1])
def test_every_switch_has_a_recorded_gap(switch):
    """Non-vacuity: every band cell built for a switch moves under its width field alone."""
    case = f"shallow_{(*switch, 'bands')[3]}"
    x = CASES[case][0]
    cells = np.flatnonzero(BANDS[switch](x, x["pclnum"][0] * x["cell_area"], x["pclmf"][0] / ONE))
    assert (x["cell_area"] == AREA).all() and cells.size >= 2
    recorded = TABLE[switch[0]][case][switch[2]]
    assert min(recorded.get(str(i), 0.0) for i in cells) > 1e-6


# ------------------------------------------------------------------------------------------------ between whole numbers
FIELDS = ("cloud_number", "cloud_mass_flux", "births", "deaths", "mass_flux_born", "mass_flux_died", "died_scale", "death_mean")
PICK = {k: jnp.array([U[i - 1] for i in v]) for k, v in dict(births=ss._K_BIRTHS, deaths=ss._K_DEATHS, first=ss._K_SPINUP).items()}


def _hard_steps(monkeypatch, clouds, flux, counts, **kw):
    """The hard form for whole numbers of clouds ``[2]`` and sets of given counts ``[set, 6]``: births, deaths, first clouds of a spin-up,
    each (active, passive).  One cell per set."""
    draws = iter(np.moveaxis(counts.reshape(-1, 3, 2), 0, -1))
    with monkeypatch.context() as m:
        m.setattr(ss, "icon_poisson", lambda mean, u, width: jnp.asarray(next(draws)))
        n = len(counts)
        return _run(*(np.repeat(x[:, None], n, axis=1) for x in (clouds, flux)), u=jnp.broadcast_to(U, (n, U.size)), config=HARD, **kw)


def _whole(x):
    """The whole numbers next to x with their weights."""
    return [(n, 1.0 - abs(x - n)) for n in (np.floor(x), np.floor(x) + 1.0) if abs(x - n) < 1.0]


@pytest.mark.parametrize("cell", [
    dict(clouds=(4.0, 7.0), area=4.0e7), dict(clouds=(0.0, 0.0), area=1.0e7), dict(clouds=(0.35, 0.6), area=1.0e7), dict(clouds=(17.6, 0.2), area=1.0e8),
    dict(clouds=(17.6, 3.3), area=1.0e8, ktype=0), dict(clouds=(5.3, 6000.7), area=1.0e11, per_cloud=(2.0e4, 3.0e3)),
    dict(clouds=(4000.2, 9000.7), area=1.0e11, per_cloud=(2.0e3, 2.0e3), bulk=1.0e-4), dict(clouds=(0.0, 0.0), area=1.0e7, spinup=True),
    dict(clouds=(0.3, 0.6), area=1.0e7, spinup=True), dict(clouds=(0.3, 2.6), area=1.0e7, spinup=True),
], ids=["whole", "no cloud", "less than one cloud", "17.6 clouds", "not shallow", "cap", "cap, negative births", "spin-up", "spin-up in part", "no spin-up"])
def test_between_whole_numbers_the_step_is_the_mean_of_icons_steps(cell, monkeypatch):
    """count_width alone: the steps of the hard form for all choices of a neighbouring whole number (clouds there, births, deaths, first
    clouds, of both kinds), weighted here by hand."""
    x, per_cloud = np.array(cell["clouds"]), np.array(cell.get("per_cloud", (6.0e4, 5.0e4)))
    kw = {k: v for k, v in cell.items() if k not in ("clouds", "per_cloud")}
    area, spinup = cell["area"], cell.get("spinup", False)
    got = _run(x, x * per_cloud / area, config=HARD._replace(count_width=1.0), **kw)
    births = np.asarray(sd.icon_poisson(got.birth_mean, PICK["births"], 1.0))
    mavg = np.asarray(got.born_scale) * math.gamma(1.0 + 1.0 / HARD.weibull_shape)
    want, capped, weights = dict.fromkeys(FIELDS, 0.0), [], 0.0
    for a, p in itertools.product(*map(_whole, x)):
        m = np.array([a[0], p[0]])
        flux = m * per_cloud / area
        starts = spinup and m.sum() == 0.0
        numbers = [births, np.asarray(sd.icon_poisson(_run(m, flux, config=HARD, **kw).death_mean, PICK["deaths"], 1.0)), np.zeros(2)]
        if starts:
            share = np.array([HARD.active_fraction, 1.0 - HARD.active_fraction])
            numbers[2] = np.asarray(sd.icon_poisson(share * 0.05 * area / mavg, PICK["first"], 1.0))
        choices = list(itertools.product(*(_whole(n) for n in np.concatenate(numbers))))
        weight = a[1] * p[1] * np.array([math.prod(c[1] for c in choice) for choice in choices])
        counts = np.array([[c[0] for c in choice] for choice in choices])
        icon = _hard_steps(monkeypatch, m, flux, counts, **kw)
        capped += (counts[:, :4].sum(axis=1) + 200 + starts > sd.N_STREAMS).tolist()
        weights += weight.sum()
        for k in FIELDS:
            want[k] = want[k] + (np.asarray(getattr(icon, k)) * weight).sum(axis=-1)
    np.testing.assert_allclose(weights, 1.0, rtol=1e-12)
    for k in FIELDS:
        np.testing.assert_allclose(getattr(got, k), want[k], rtol=1e-9, atol=1e-300, err_msg=k)
    assert set(capped) == {area > 1.0e10}
    np.testing.assert_allclose(got.cell_clouds, got.cloud_number.sum() * area, rtol=1e-15)


def test_whole_counts_through_the_smooth_code_are_icons(monkeypatch):
    """Control: with ICON's whole counts in place of the smooth ones the smooth code gives the hard form up to round-off, in every
    banked cell that holds whole numbers of clouds and no flux without a cloud."""
    draw = ss.icon_poisson
    hard = sg.outputs(CASES, sg.HARD)
    monkeypatch.setattr(ss, "icon_poisson", lambda mean, u, width: draw(mean, u))
    soft, cells = sg.outputs(CASES, sg.ARMS["count_width"]), 0
    for case, (x, *_) in CASES.items():
        clouds = x["pclnum"] * x["cell_area"]
        whole = ((np.abs(clouds - np.rint(clouds)) < 1e-9) & (clouds > -0.5) & ((clouds > 0.5) | (x["pclmf"] == 0.0))).all(axis=0)
        cells += int(whole.sum())
        for k in sg.OUTPUTS:
            np.testing.assert_allclose(soft[case][k][whole], hard[case][k][whole], rtol=1e-9, atol=1e-9, err_msg=f"{case} {k}")
    assert cells > 700


def test_budget_of_the_mass_flux():
    """count_width alone, in units of a mean passive cloud: new flux = old flux + born - died, and more only where the clip at 0 gives
    back some of what died; what is removed with the last cloud counts as died.  (The hard form shares that code: no comparison with it
    would tell.)  Counted are cells and kinds with born + died > 0.01."""
    closed = removed = 0
    for _, _, params, switches, x, u in sg.groups(CASES):
        o = jax.jit(lambda x, u, p=params, s=switches: sg.step(x, u, p, s, sg.ARMS["count_width"]))(x, u)
        old, new, born, died = (np.asarray(v) * x["cell_area"] / params[6] for v in (x["pclmf"], o.cloud_mass_flux, o.mass_flux_born, o.mass_flux_died))
        ok = (old == 0.0) | ((old > 0.0) & (x["pclnum"] > 0.0))              # a given flux without a cloud is dropped, not counted
        ok &= not switches[0]                                                # the first clouds of a spin-up are no births
        rest, small = new - old - born + died, 1e-11 * (1.0 + old + born)
        assert ((rest >= -small) & (rest <= died + small))[ok].all()
        shut = ok & (np.abs(rest) <= small) & (born + died > 0.01)
        closed += int(shut.sum())
        removed += int((shut & (old > 0.01) & (new == 0.0)).sum())
    assert closed > 500 and removed > 5


@pytest.mark.parametrize("name", sorted(es.CASES))
def test_averaged_step_is_icons_expected_step(name):
    """From whole numbers of clouds, count_width alone: values and derivatives with respect to
    the logarithm of the bulk flux, averaged over 100000 points of a lattice in the four numbers that decide the counts."""
    area, clouds, per_cloud, bulk, spinup = es.CASES[name]
    clouds, u = jnp.array(clouds)[:, None], U[None, :es.N_U]
    flux = clouds * jnp.array(per_cloud)[:, None] / area
    icon = jax.jvp(es.expected_step(area, clouds, flux, u, spinup), (bulk,), (1.0,))
    mean = jax.jvp(es.averaged_step(area, clouds, flux, u, sg.HARD | {"count_width": 1.0}, spinup, 0), (bulk,), (1.0,))
    unit = np.array([bulk if o.startswith(("flux", "died")) else 1.0 for o in es.STEP_OUTPUTS])
    for a, b, factor in zip(mean, icon, (1.0, bulk), strict=True):
        np.testing.assert_allclose(np.asarray(a) * factor / unit, np.asarray(b) * factor / unit, rtol=0.0, atol=3e-3)


def test_derivative_with_the_state_fed_back():
    """The default, 4000 cells of 2.5 km that start without clouds, 40 steps, with respect to the logarithm of the bulk flux: the mean is
    ICON's (a quotient of two ensembles with the same numbers) and the derivative of one cell stays small.  With count_width 0.1 it grows
    from step to step and the mean is lost in the noise (flux of the passive clouds, 32000 cells: rms 13 and 54 with two sets of random
    numbers, RULES.md)."""
    key = jax.random.PRNGKey(0)
    d, icon = es.slope(6.25e6, DEFAULT, key, 40), es.icon_slope(6.25e6, key, 40)
    print("SLOPE", d.mean(axis=1), icon, "rms", np.sqrt((d ** 2).mean(axis=1)))
    assert (np.sqrt((d ** 2).mean(axis=1)) < [5.0, 5.0, 2.5, 2.5]).all()
    np.testing.assert_allclose(d.mean(axis=1), icon, rtol=0.25)


def test_whole_number_of_clouds():
    """Continuous there; the derivative with respect to the number is finite on both sides."""
    def f(clouds):
        o = _run(jnp.stack([clouds, 5.0 - clouds]), jnp.array([3.0e-3, 2.0e-3]), area=4.0e7)
        return jnp.concatenate([o.cloud_number * 4.0e7, o.cloud_mass_flux / 1.0e-3, o.deaths])

    below, at, above = (np.asarray(f(3.0 + h)) for h in (-1e-9, 0.0, 1e-9))
    np.testing.assert_allclose(below, at, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(above, at, rtol=1e-7, atol=1e-7)
    slopes = np.stack([np.asarray(jax.jacfwd(f)(3.0 + h)) for h in (-1e-9, 1e-9)])
    assert np.isfinite(slopes).all() and (slopes[:, 0] != 0.0).all()


def test_derivative_of_an_empty_cell_in_a_spin_up_is_the_slope_towards_one_cloud():
    """Relative changes of the inputs (test_check_grads) leave 0 clouds at 0."""
    def f(clouds):
        o = _run(clouds, jnp.zeros(2), area=4.0e7, spinup=True)
        return jnp.concatenate([o.cloud_number * 4.0e7, o.cloud_mass_flux / 1.0e-3, o.births, o.deaths])

    h, slope = 1e-6, np.asarray(jax.jacfwd(f)(jnp.zeros(2)))
    one_sided = [(np.asarray(f(jnp.zeros(2).at[k].set(h))) - np.asarray(f(jnp.zeros(2)))) / h for k in range(2)]
    np.testing.assert_allclose(slope, np.stack(one_sided, axis=1), rtol=1e-6, atol=1e-6)
    assert (slope[:4] != 0.0).all()


def test_undefined_input_gives_nan_in_its_cell_only():
    nan = jnp.nan
    bulk = jnp.array([nan, 0.05, 0.05, 0.05, 0.05])
    clouds = jnp.array([[4.0, nan, 4.0, 4.0, 4.0], [4.0] * 5])
    flux = jnp.array([[0.004, 0.004, nan, 0.004, 0.004], [0.004] * 5])
    shfl = jnp.array([-20.0, -20.0, -20.0, nan, -20.0])
    out = _run(clouds, flux, bulk=bulk, sensible_heat_flux=shfl, u=jnp.broadcast_to(U, (5, 5120)), area=4.0e7)
    assert np.isnan(out.mass_flux[:4]).all() and np.isnan(out.cloud_number[0, [0, 1, 3]]).all()
    for a, b in zip(out, _run([4.0, 4.0], [0.004, 0.004], area=4.0e7), strict=True):
        np.testing.assert_allclose(a[..., 4], b, rtol=1e-12)


def test_cap_beyond_4_byte_integers_gives_nan(monkeypatch):
    """Guard G6 with counts between whole numbers."""
    births = np.array([[8.0e5, 1.1e6, 0.0], [8.0e5, 1.1e6, 0.0]]) + 0.5
    draws = iter([births, jnp.broadcast_to(births, (2, 2, 3))])
    monkeypatch.setattr(ss, "icon_poisson", lambda mean, u, width: jnp.asarray(next(draws)))
    out = _run(jnp.full((2, 3), 5.0), jnp.full((2, 3), 0.01), u=jnp.full((3, 5120), 0.5))
    for x in (out.births, out.deaths, out.cloud_number, out.cloud_mass_flux):
        np.testing.assert_array_equal(np.isnan(x), [[False, True, False]] * 2)
    # five clouds, a whole number, with 3.2e6 deaths; for the next whole number 3.2e6 (inside G6) or 3.4e6 (beyond it)
    draws = iter([np.zeros((2, 2)), np.array([[[3.2e6, 3.2e6], [0.0, 0.0]], [[3.2e6, 3.4e6], [0.0, 0.0]]])])
    out = _run(jnp.full((2, 2), 5.0), jnp.full((2, 2), 0.01), u=jnp.full((2, 5120), 0.5))
    np.testing.assert_array_equal(np.isnan(out.cloud_number), [[False, True]] * 2)


# --------------------------------------------------------------------------------------------------------- gradients
CELL_OUTPUTS = (*sg.OUTPUTS, "birth_mean_a", "birth_mean_p", "born_a", "born_p", "died_a", "died_p", "mass_flux")
NAMES = ("bulk", "area", "shfl", "lhfl", "temperature", "phi", "dh", "clouds_a", "clouds_p", "flux_a", "flux_p", "dt")
BASE = dict(bulk=0.01, area=AREA, shfl=-20.0, lhfl=-150.0, temperature=295.0, phi=9.0e3, dh=1.0e4, clouds_a=3.4, clouds_p=4.4, flux_a=4.0, flux_p=5.0,
            dt=300.0, spinup=False)                                     # clouds per cell, their flux in units of ONE
N_U = 300                                                            # uniform numbers per cell; the cap follows their number
# switch of RULES.md -> width field, output, cell
SWITCHES = {
    "births": ("count_width", "births_a", dict(bulk=0.05)),
    "deaths": ("count_width", "deaths_p", {}),
    "parts of a cloud": ("count_width", "flux_a", dict(clouds_a=0.4, flux_a=0.5)),
    "first clouds": ("count_width", "clouds_a", dict(clouds_a=0.0, clouds_p=0.0, flux_a=0.0, flux_p=0.0, spinup=True)),
    "spin-up in part": ("count_width", "clouds_p", dict(clouds_a=0.4, clouds_p=0.3, flux_a=0.5, flux_p=0.3, spinup=True)),
    "cap": ("count_width", "flux_p", dict(area=1.0e9, clouds_a=200.4, clouds_p=300.4, flux_a=210.0, flux_p=100.0)),
    "sensible heat flux upward": ("comparison_rel_width", "born_scale_a", dict(shfl=-0.4)),
    "latent heat flux upward": ("comparison_rel_width", "born_scale_a", dict(lhfl=-0.4)),
    "clouds without flux": ("comparison_rel_width", "death_mean_a", dict(flux_a=3.4 * 0.00004)),
    "flux without a cloud": ("comparison_rel_width", "flux_a", dict(clouds_a=0.004, flux_a=0.5, dt=1.0)),
    "floor of the active flux": ("limiter_rel_width", "born_scale_a", dict(dh=-2321.7)),
    "all clouds due to die": ("limiter_rel_width", "death_mean_a", dict(flux_a=3.4 * 0.2546)),
    "flux >= 0": ("positive_part_rel_width", "flux_a", dict(clouds_a=1.4, flux_a=0.006, dt=0.01)),
}
# ICON's thresholds of 0.9 and 0.1 clouds: with whole counts only
SWITCHES_WHOLE = {
    "0.9 clouds, flux": ("comparison_rel_width", "flux_a", dict(clouds_a=0.904, flux_a=0.9, dt=1.0)),
    "0.9 clouds, deaths": ("comparison_rel_width", "death_mean_a", dict(clouds_a=0.904, flux_a=0.9, dt=1.0)),
    "0.1 clouds": ("comparison_rel_width", "cell_clouds", dict(clouds_a=0.050, clouds_p=0.044, flux_a=0.0, flux_p=0.0, dt=1.0)),
    "number >= 0": ("positive_part_rel_width", "clouds_a", dict(clouds_a=0.004, flux_a=0.0, dt=1.0)),
}


def _numbers(cell):
    """U with the six numbers that decide a count put into a smooth step of that count: 0.2 of its width before ICON's jump from the whole
    number below the mean to the next one (deaths: with the whole numbers of clouds below those of the cell).  Not for means below 0.1."""
    area, clouds = cell["area"], np.array([cell["clouds_a"], cell["clouds_p"]])
    per_cloud = np.array([cell["flux_a"], cell["flux_p"]]) * PASSIVE / area / np.maximum(clouds, 1e-300)
    o = _run(np.floor(clouds), np.floor(clouds) * per_cloud, u=U[:N_U], bulk=cell["bulk"], area=area, dt=cell["dt"], config=HARD, sensible_heat_flux=cell["shfl"],
             latent_heat_flux=cell["lhfl"], temperature=cell["temperature"], geopotential_base=cell["phi"], mse_excess=cell["dh"])
    share = np.array([HARD.active_fraction, 1.0 - HARD.active_fraction])
    first = share * cell["bulk"] * area / (np.asarray(o.born_scale) * math.gamma(1.0 + 1.0 / HARD.weibull_shape))
    u = np.array(U[:N_U])
    for ks, means in ((ss._K_BIRTHS, o.birth_mean), (ss._K_DEATHS, o.death_mean), (ss._K_SPINUP, first)):
        for k, mean in zip(ks, np.asarray(means), strict=True):
            if mean > 0.1:                                      # else the step is so narrow that round-off spoils the difference
                n = int(mean)
                p = [math.exp(j * math.log(mean) - mean - math.lgamma(j + 1.0)) for j in range(n + 2)]
                u[k - 1] = math.fsum(p[:-1]) - 0.2 * DEFAULT.count_width * min(p[-2:])
    return u


def _cells(switches, widths):
    """``f(relative changes [cell, 19])`` of the inputs NAMES and of the seven constants: CELL_OUTPUTS per cell."""
    cells = [BASE | c for _, _, c in switches.values()]
    x0 = jnp.array([[c[k] for k in NAMES] + list(DEFAULT[:7]) for c in cells])
    area = jnp.array([c["area"] for c in cells])
    u = jnp.array([_numbers(c) for c in cells])

    def one(x, area, u, spinup):
        v, constants = dict(zip(NAMES, x)), x[len(NAMES):]
        o = ss.icon_shallow_stoch_sde(
            v["bulk"], 2, v["area"], v["shfl"], v["lhfl"], v["temperature"], v["phi"], v["dh"], jnp.stack([v["clouds_a"], v["clouds_p"]]) / area,
            jnp.stack([v["flux_a"], v["flux_p"]]) * PASSIVE / area, u, v["dt"], ss.IconStochShallowConfig(*constants, **(sg.DEFAULT | widths)), spinup=spinup)
        kg = area / PASSIVE
        return jnp.concatenate([
            o.cloud_number * area, o.cloud_mass_flux * kg, o.cell_clouds[None], o.births, o.deaths, o.born_scale[:1] / PASSIVE, o.died_scale / PASSIVE,
            o.death_mean, o.birth_mean, o.mass_flux_born * kg, o.mass_flux_died * kg, o.mass_flux[None] * kg])

    start = np.array([c["spinup"] for c in cells])

    def f(d):
        out = jnp.zeros((len(cells), len(CELL_OUTPUTS)))
        for spinup in sorted(set(start.tolist())):
            i = np.flatnonzero(start == spinup)
            out = out.at[i].set(jax.vmap(functools.partial(one, spinup=spinup))(x0[i] * (1.0 + d[i]), area[i], u[i]))
        return out
    return jax.jit(f), jnp.zeros(x0.shape)


@functools.lru_cache(maxsize=None)
def _gradient(whole, *hard):
    switches = SWITCHES_WHOLE if whole else SWITCHES
    f, zero = _cells(switches, {**({"count_width": 0.0} if whole else {}), **dict.fromkeys(hard, 0.0)})
    pick = np.array([[k == name for name in CELL_OUTPUTS] for _, k, _ in switches.values()], float)       # one output per cell
    return dict(zip(switches, np.asarray(jax.jit(jax.grad(lambda d: (f(d) * pick).sum()))(zero)), strict=True))


@pytest.mark.parametrize("whole", [False, True])
def test_check_grads(whole):
    """All outputs of the cells of every switch, with respect to all real inputs and the seven constants."""
    f, zero = _cells(SWITCHES_WHOLE, {"count_width": 0.0}) if whole else _cells(SWITCHES, {})
    for i in range(len(zero)):
        check_grads(lambda d, i=i: f(zero.at[i].set(d))[i], (zero[i],), order=1, modes=("fwd", "rev"), eps=1e-8, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("switch", [*SWITCHES, *SWITCHES_WHOLE])
def test_every_switch_carries_a_derivative(switch):
    whole = switch in SWITCHES_WHOLE
    field = {**SWITCHES, **SWITCHES_WHOLE}[switch][0]
    grad, without = (_gradient(whole, *hard)[switch] for hard in ((), (field,)))
    assert np.isfinite(grad).all() and np.abs(grad).max() > 0.0
    assert np.abs(grad - without).max() > 1e-3 * np.abs(grad).max()        # the band itself carries derivative


def test_default_gradient_is_finite_in_every_banked_cell_and_jit_equals_eager():
    traced = [k for k in sg.INPUTS if k not in ("ktype", "ptsphy")]
    eager = {"shallow_bands", "shallow_spinup_bands"}
    for names, first, params, switches, x, u in sg.groups(CASES):
        def f(state, x=x, u=u, params=params, switches=switches):
            return sg.step(x | state, u, params, switches, sg.DEFAULT)

        state = {k: jnp.asarray(x[k]) for k in traced}
        grads = jax.jit(jax.jacrev(lambda s, f=f: jnp.stack([v.sum() for v in f(s)])))(state)         # each output by itself
        assert all(g.shape == (12, *state[k].shape) and np.isfinite(g).all() for k, g in grads.items())
        for name in eager.intersection(names):
            i = slice(*first[names.index(name):][:2])
            args = {k: v[..., i] for k, v in x.items()}, u[i], params, switches, sg.DEFAULT
            for k, a, b in zip(ss.IconStochShallowOutput._fields, jax.jit(f)(state), sg.step(*args), strict=True):
                np.testing.assert_allclose(np.asarray(a)[..., i], np.asarray(b), rtol=1e-11, atol=1e-14, err_msg=k)


@pytest.mark.parametrize("spinup", [False, True])
def test_derivatives_are_finite_down_to_the_smallest_numbers(spinup):
    """A bulk flux, a number of clouds, an ensemble flux or a surface flux as a smooth switch of a host leaves them: 10^-1 to 10^-307 (as
    the test of the deep scheme: 1 / clouds^2 overflows below 1e-154, 1 / latent flux^3 below 1e-102)."""
    tiny, surface = 10.0 ** -jnp.arange(1.0, 308.0, 3.0), tuple(SURFACE.values())
    cells = [(*cell, *surface[:2]) for cell in (
        (tiny, 0.0, 0.0, 0.0, 0.0), (tiny, 3.4, 4.4, ONE, ONE), (0.05, tiny, 4.4, ONE, ONE), (0.05, 3.4, tiny, ONE, tiny * ONE),
        (0.0, 3.4, 4.4, tiny, tiny), (0.05, tiny, tiny, 0.0, 0.0), (tiny, tiny, tiny, tiny, tiny))]
    cells += [(0.05, 3.4, 4.4, ONE, ONE, *fluxes) for fluxes in ((-20.0, -tiny), (-tiny, -150.0), (-tiny, -tiny))]
    cells += [(0.05, 0.0, 0.0, 0.0, 0.0, *fluxes) for fluxes in ((-20.0, -tiny), (-tiny, -150.0), (-tiny, -tiny))]

    def f(x):                                                                # bulk flux, clouds and fluxes of both kinds, surface fluxes
        o = ss.icon_shallow_stoch_sde(x[0], 2, AREA, x[5], x[6], *surface[2:], x[1:3] / AREA, x[3:5], U, 300.0, spinup=spinup)
        return jnp.concatenate([jnp.ravel(v) for v in o])

    for diff in (jax.jacfwd, jax.jacrev):
        slopes = jax.jit(jax.vmap(diff(f)))
        for cell in cells:
            assert np.isfinite(slopes(jnp.stack([x * jnp.ones_like(tiny) for x in cell], axis=1))).all(), cell


def test_surface_flux_formula_left_out_has_no_derivative():
    """Below the weight 1e-100 (an upward flux of 5.8e-51 W/m2) the arguments of the formula are replaced: nothing of it may reach the
    derivative.  Above it the derivative is that of the blend: the formula gives more than 78643 kg/s here."""
    def f(lhfl):
        return _run([3.4, 4.4], [0.002, 0.002], latent_heat_flux=lhfl).born_scale[0]

    slopes = np.asarray(jax.vmap(jax.grad(f))(jnp.array([-1e-60, -5.7e-51, -5.9e-51, -0.4])))
    assert (slopes[:2] == 0.0).all() and (slopes[2:] < 0.0).all()


def test_death_rate_floor():
    """The second floor 1e-10 of RULES.md, reached only below dt = 1e-10 s and hence by no banked cell: a lifetime of 1e-10 s, five clouds,
    limiter_rel_width alone.  max_rel(a, a, w) = a (1 + w / 4), and with a growing alone its logarithm has half the slope."""
    c, dt, w = DEFAULT, 5.0e-11, DEFAULT.limiter_rel_width
    per_cloud = (1.0e-10 / c.lifetime_factor) ** (1.0 / c.lifetime_exponent) * math.gamma(3.25)             # m = flux / GAMMA(3.25)

    def deaths(per_cloud, config):
        return _run([5.0, 5.0], jnp.full(2, 5.0 * per_cloud / AREA), dt=dt, config=config).death_mean[0]

    hard, soft = (deaths(per_cloud, HARD._replace(limiter_rel_width=x)) for x in (0.0, w))
    np.testing.assert_allclose([hard, soft], [2.5, 2.5 / (1.0 + w / 4.0)], rtol=1e-12)
    slope = jax.grad(lambda d: deaths(per_cloud * (1.0 + d), HARD._replace(limiter_rel_width=w)))(0.0)
    np.testing.assert_allclose(slope, -0.5 * c.lifetime_exponent * 2.5 / (1.0 + w / 4.0), rtol=1e-9)


def test_uniform_numbers_are_constants():
    g = jax.grad(lambda u: _run([3.4, 4.4], [0.002, 0.002], u=u).mass_flux)(U)
    np.testing.assert_array_equal(g, 0.0)
