"""CLM5's water on the ground against a transcription of the Fortran, its budget and slopes."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import norm

from legoesm.land.surface_water import (
    beside_snow,
    covered_fraction,
    ground_roughness,
    infiltration_capacity,
    surface_water_step,
)

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs float64")
_DT = 1800.0


def _ctsm(h2osfc, top_soil, evap, qinmax, fsat, slope, frac_sno):
    """One column in mm and mm/s: SurfaceRunoff, FracH2OSfc and Infiltration of
    release-clm5.0; ``evap`` per area of ground without snow."""
    pc, mu, slope = 0.4, 0.13889, max(slope, 0.2)        # initVerticalMod: topo_slope
    sigma = 1e3 * (slope + 0.4 ** (-1.0 / 3.0)) ** (-3.0)
    volume = lambda d: (0.5 * d * (1.0 + math.erf(d / (sigma * math.sqrt(2.0))))  # noqa: E731
                        + sigma / math.sqrt(2.0 * math.pi) * math.exp(-d**2 / (2.0 * sigma**2)))
    area = lambda d: 0.5 * (1.0 + math.erf(d / (sigma * math.sqrt(2.0))))  # noqa: E731
    d = 0.0
    for _ in range(50):                                  # threshold: the depth that covers pc
        d -= (area(d) - pc) / (math.exp(-d**2 / (2 * sigma**2)) / (sigma * math.sqrt(2 * math.pi)))
    thresh = volume(d)
    d = 0.0
    for _ in range(10):
        d -= (volume(d) - h2osfc) / area(d)
    frac = nosnow = area(d)
    if frac_sno > 1.0 - frac:
        if frac > 0.01:
            frac = max(1.0 - frac_sno, 0.01)
        frac_sno = 1.0 - frac
    surf = fsat * top_soil
    in_soil = (1.0 - frac) * (top_soil - surf) - (1.0 - frac_sno - frac) * evap
    in_h2osfc = frac * (top_soil - surf) - frac * evap
    excess = max(0.0, in_soil - (1.0 - frac) * qinmax)
    infl = in_soil - excess
    in_h2osfc += excess
    out = 0.0
    if h2osfc >= thresh:
        k_wet = 1.0e-4 * math.sin(math.pi / 180.0 * slope)
        out = min(k_wet * max(nosnow - pc, 0.0) ** mu * (h2osfc - thresh), (h2osfc - thresh) / _DT)
    h2osfc += (in_h2osfc - out) * _DT
    if h2osfc < 0.0:
        infl += h2osfc / _DT
        h2osfc = drain = 0.0
    else:
        drain = min(frac * qinmax, h2osfc / _DT)
    return h2osfc - drain * _DT, infl + drain, surf + out, (1.0 - frac_sno) * evap


def _cases(n=400, seed=0):
    r = np.random.default_rng(seed)
    return dict(
        water=np.where(r.random(n) < 0.2, 0.0, 10 ** r.uniform(-2.0, 2.2, n)),
        inflow=np.where(r.random(n) < 0.3, 0.0, 10 ** r.uniform(-6.0, -2.3, n)),
        evap=r.uniform(-2e-5, 1.5e-4, n), capacity=10 ** r.uniform(-9.0, -2.0, n),
        f_sat=r.uniform(0.0, 0.4, n), slope=10 ** r.uniform(-2.0, 1.2, n),
        f_snow=np.where(r.random(n) < 0.5, 0.0, r.uniform(0.0, 1.0, n)))


def _run(c, cell_evaporation, smoothing):
    x = [jnp.asarray(c[k]) for k in ("water", "inflow", "capacity", "f_sat", "slope", "f_snow")]
    return surface_water_step(x[0] / 1e3, x[1] / 1e3, jnp.asarray(cell_evaporation) / 1e3, x[2] / 1e3,
                              x[3], x[4], x[5], _DT, smoothing)


def test_the_hard_limit_is_ctsms():
    c = _cases()
    want = np.array([_ctsm(*(c[k][i] for k in ("water", "inflow", "evap", "capacity", "f_sat", "slope", "f_snow")))
                     for i in range(400)])
    got = np.stack([1e3 * np.asarray(x) for x in _run(c, want[:, 3], 0.0)], 1)
    np.testing.assert_allclose(got[:, 0], want[:, 0], rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(got[:, 1:], want[:, 1:3], rtol=1e-9, atol=1e-14)
    assert (want[:, 2] > 0).sum() > 100 and (want[:, 0] > 1.0).sum() > 100


def test_smooth_default_keeps_its_recorded_gaps():
    """KNOWN DIFFERENCE of the default band (0.1) from CLM5's hard minima after half an hour:
    18 of 400 cases, at most 0.05 mm of 126; the six largest, store [mm], infiltration and
    runoff [mm/s]."""
    c = _cases(seed=3)
    evap = c["evap"] * (1.0 - c["f_snow"])
    smooth, hard = (np.stack([1e3 * np.asarray(x) for x in _run(c, evap, s)], 1) for s in (0.1, 0.0))
    gap = smooth - hard
    assert (np.abs(gap).sum(1) > 0).sum() == 18
    np.testing.assert_allclose(gap[[285, 78, 184, 297, 328, 311]], [
        [0.05201774995, -2.889874997e-05, 0.0],
        [0.01430319226, -7.946217922e-06, 0.0],
        [0.009111926264, -5.062181258e-06, 0.0],
        [0.008318918204, -4.621621225e-06, 0.0],
        [0.006477331717, -3.598517621e-06, 0.0],
        [0.003851765048, -2.139869471e-06, 0.0]], rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_no_water_is_lost(smoothing):
    c = _cases(seed=1)
    evap = c["evap"] * (1.0 - c["f_snow"])
    evap[:40] *= 50.0                                  # more than a store can give
    water, soaks, runs = _run(c, evap, smoothing)
    rest = c["inflow"] - evap - 1e3 * (soaks + runs + (water - c["water"] / 1e3) / _DT)
    assert np.abs(rest).max() < 1e-14 and float(water.min()) >= 0.0 and float(runs.min()) >= 0.0


def test_puddles_cover_what_their_volume_fills():
    slope = jnp.asarray([0.2, 0.5, 5.0])
    cover = jnp.stack([covered_fraction(jnp.full(3, h), slope) for h in (0.0, 1e-3, 1e-2, 1e-1)])
    assert float(cover[0].max()) < 5e-5 and (jnp.diff(cover, axis=0) > 0.0).all()
    assert (jnp.diff(cover, axis=1) > -1e-12).all()        # steeper ground is smoother: thin water spreads
    np.testing.assert_allclose(beside_snow(jnp.asarray([0.3, 0.3, 0.005]), jnp.asarray([0.8, 1.0, 1.0]), 0.0),
                               [0.2, 0.01, 0.005])


def test_outflow_starts_at_the_threshold_as_in_ctsm():
    """Around the water that covers 40 % of the ground, where the law of the puddles' connection
    rises with a vertical slope: the Fortran's values, and derivatives that stay finite."""
    x = norm.ppf(0.4)
    thresh = 1e3 * float(ground_roughness(jnp.asarray(2.0))) * (0.4 * x + norm.pdf(x))
    water = thresh * (1.0 + np.array([-1e-6, 0.0, 1e-15, 1e-12, 1e-6, 1e-2, 1.0]))
    z = jnp.asarray(0.0)
    runoff = lambda w: 1e3 * surface_water_step(w / 1e3, z, z, z, z, jnp.asarray(2.0), z, _DT, 0.0)[2]  # noqa: E731
    got = np.asarray(jax.vmap(runoff)(jnp.asarray(water)))
    np.testing.assert_allclose(got, [_ctsm(w, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0)[2] for w in water], rtol=1e-9, atol=1e-16)
    assert got[0] == 0.0 and got[-1] > got[-2] > 1e-9
    assert np.isfinite(np.asarray(jax.vmap(jax.grad(runoff))(jnp.asarray(water)))).all()


def test_nothing_stays_on_an_ice_sheet():
    """At the slope given to ice sheets, 20 mm of meltwater a day hold less than 4 mm on the
    ground, which cover it all, and are gone a day after the last melt."""
    water, one = jnp.zeros(1), jnp.ones(1)
    for step in range(144):
        water, soaks, runs = surface_water_step(
            water, (step < 96) * 0.02 / 86400.0 * one, 0.0 * one, 0.0 * one, 0.0 * one, 90.0 * one,
            0.0 * one, _DT, 0.1)
        if step == 95:
            assert 1e-3 < float(water[0]) < 4e-3 and float(covered_fraction(water, 90.0)[0]) == 1.0
            np.testing.assert_allclose(runs, 0.02 / 86400.0, rtol=1e-3)
    assert float(water[0]) < 2e-5 and float(soaks[0]) == 0.0


def test_the_iciest_of_the_top_layers_limits():
    z = jnp.asarray([0.0, 0.02, 0.06, 0.12, 0.3])
    ice = -6.0 * math.log(10.0) * jnp.asarray([[0.0, 0.5, 0.1, 0.9], [0.0, 0.0, 0.0, 0.9]])
    K = jnp.asarray([[4e-6, 3e-6, 2e-6, 1e-6]])
    np.testing.assert_allclose(infiltration_capacity(K, ice, z, jnp.asarray([0.25, 0.0]), 0.0),
                               [0.75 * 3e-9, 2e-6], rtol=1e-12)


def test_slopes_are_right_at_the_default():
    c = {k: v[:60] for k, v in _cases(seed=2).items()}
    evap = c["evap"] * (1.0 - c["f_snow"])

    def total(water, inflow, capacity):
        w, s, r = surface_water_step(water / 1e3, inflow / 1e3, jnp.asarray(evap) / 1e3, capacity / 1e3,
                                     *(jnp.asarray(c[k]) for k in ("f_sat", "slope", "f_snow")), _DT, 0.1)
        return jnp.stack([w, _DT * s, _DT * r])
    x = [jnp.asarray(c[k]) for k in ("water", "inflow", "capacity")]
    slopes = jax.jacfwd(lambda *a: total(*a).sum(1), argnums=(0, 1, 2))(*x)
    for k, (s, step) in enumerate(zip(slopes, (1e-6, 1e-12, 1e-12))):
        assert np.isfinite(s).all()
        up, down = ([y + (j == k) * d for j, y in enumerate(x)] for d in (step, -step))
        by_step = (total(*up) - total(*down)) / (2 * step)
        inside = np.asarray(x[k]) > 10 * step
        np.testing.assert_allclose(np.asarray(s)[:, inside], np.asarray(by_step)[:, inside], rtol=2e-3, atol=2e-6)
