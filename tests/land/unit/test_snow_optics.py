"""Brightness and grain growth of layered snow as in CLM5 (``legoesm.land.snow_optics``).

Oracle: ``oracle_fixtures/clm5_snow_optics.npz`` (scripts/validate/oracle/clm5_snow_optics):
snow columns of CESM 2.1's own land restart files with the brightness it gave them, and radii
from its unmodified SnowAge_grain.

RULE 5: with ``table="nearest"`` both match the original (direct light up to its one wrong
sign, at most 2e-4); the default's interpolated tables
(and the floor under the growth so far) differ by the stored amounts per case
(``clm5_snow_optics_gaps.json``; regenerate with ``LEGOESM_REGEN_SNOW_OPTICS_GAPS=1`` and
record why); ``check_grads`` runs through the default."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.land import snow_optics as so

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 oracle; JAX_ENABLE_X64=1")

_DIR = Path(__file__).parent / "oracle_fixtures"
_GAPS = _DIR / "clm5_snow_optics_gaps.json"
_FIX = dict(np.load(_DIR / "clm5_snow_optics.npz"))
_ALBEDO, _GROWTH = ({k[7:]: jnp.asarray(v) for k, v in _FIX.items() if k.startswith(p)}
                    for p in ("albedo_", "growth_"))


def _albedo(table, dtype=jnp.float64, **other):
    c = {k: v.astype(dtype) for k, v in {**_ALBEDO, **other}.items()}
    return so.snow_layer_albedo(c["water"], c["radius"], c["mu"], c["ground"], c["soot"], table)


def _grown(table, **other):
    c = {**_GROWTH, **other}
    return so.grown_radius(c["radius"], c["T"], c["T_ground"], c["dz"] * c["cover"][:, None], c["dz_ground"],
                           c["cover"], c["density"], c["liquid_share"], float(_FIX["dt"]), table)


def test_brightness_is_the_originals():
    want, got = np.asarray(_ALBEDO["albedo"]), np.asarray(_albedo("nearest"))
    assert want.shape[1:] == (2, 2) and want.shape[0] >= 40
    np.testing.assert_allclose(got[..., 1], want[..., 1], rtol=0, atol=1e-8)       # diffuse light
    # direct light: the original's sign where layers meet (see the module), per case in the gaps
    np.testing.assert_allclose(got[..., 0], want[..., 0], rtol=0, atol=2e-4)
    assert np.median(np.abs(got - want)[..., 0]) < 1e-8
    # it needs the soot and dust: clean snow is brighter in the visible, by up to 0.05 and more
    clean = _albedo("nearest", soot=0.0 * _ALBEDO["soot"]) - want
    assert float(clean[:, 0].min()) > -1e-6 and float(clean[:, 0].max()) > 0.05


def _absorbed(table):
    c = _ALBEDO
    return so.snow_layer_albedo(c["water"], c["radius"], c["mu"], c["ground"], c["soot"], table, layers=True)


def test_what_each_layer_and_the_soil_absorb_is_the_originals():
    want = np.asarray(_ALBEDO["absorbed"])                          # (column, band, light, 5 layers + soil)
    for table in ("nearest", "linear"):
        albedo, got = map(np.asarray, _absorbed(table))
        np.testing.assert_array_equal(albedo, _albedo(table))
        np.testing.assert_allclose(got.sum(-1), 1.0 - albedo, rtol=0, atol=1e-14)
        assert got.min() > -1e-14
    got = np.asarray(_absorbed("nearest")[1])
    np.testing.assert_allclose(got[:, :, 1], want[:, :, 1], rtol=0, atol=1e-8)
    np.testing.assert_allclose(got[:, :, 0], want[:, :, 0], rtol=0, atol=2e-6)      # its sign, as above
    assert np.median(want[..., 1:].sum(-1) / want.sum(-1)) > 0.2                    # much passes the top layer


def test_thin_snow_leaves_much_of_the_light_to_the_soil():
    water = jnp.asarray([[0.4, 0.6], [4.0, 6.0], [40.0, 60.0], [0.0, 0.0]])
    albedo, takes = so.snow_layer_albedo(water, jnp.full((4, 2), 100.0), jnp.full(4, 0.5), jnp.full((4, 2), 0.2),
                                         layers=True)
    soil = np.asarray(jnp.mean(takes[:, :, 1, -1], 1) / jnp.mean(1.0 - albedo[:, :, 1], 1))
    assert soil[3] == pytest.approx(1.0, abs=1e-12) and (np.diff(soil[[2, 1, 0, 3]]) > 0.0).all()
    assert soil[0] > 0.4 and 0.05 < soil[1] < 0.4 and soil[2] < 0.05, soil
    f = lambda w, r: so.snow_layer_albedo(w, r, jnp.full(3, 0.5), jnp.full((3, 2), 0.2), layers=True)[1]     # noqa: E731
    check_grads(f, (water[:3], jnp.full((3, 2), 100.4)), order=1, modes=("rev",), eps=1e-5, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("mu", [0.5, 1e-3, 0.0, -0.2])
def test_slopes_of_the_absorbed_light_where_snow_begins_and_the_sun_sets(mu):
    """No snow, and a top layer alone, any sun: the slopes of what EVERY layer and the soil absorb are
    finite, and in the mass of either layer, empty ones too, the one-sided differences."""
    base = jnp.asarray([[0.0, 0.0], [5.0, 0.0]])
    takes = lambda w, m: so.snow_layer_albedo(w, jnp.full((2, 2), 100.0), jnp.full(2, m), jnp.full((2, 2), 0.2),   # noqa: E731
                                              layers=True)[1]
    by_mass, by_sun = jax.jacrev(takes, (0, 1))(base, mu)                 # (column, band, light, layer; column, layer)
    assert np.isfinite(by_mass).all() and np.isfinite(by_sun).all()
    h, seen = 1e-8, 0.0
    for column in (0, 1):
        for layer in (0, 1):
            fd = (takes(base.at[column, layer].add(h), mu) - takes(base, mu)) / h
            np.testing.assert_allclose(by_mass[..., column, layer], fd, rtol=1e-3, atol=1e-5)
            seen = max(seen, float(jnp.abs(fd[..., :2]).max()))
    assert seen > 1e-3                                                    # the layers themselves, not the soil


def test_growth_is_the_originals():
    np.testing.assert_allclose(_grown("nearest"), _FIX["grown"], rtol=1e-12)
    grown = _FIX["grown"] - np.clip(_FIX["growth_radius"], so.RADIUS_MIN_UM, so.RADIUS_MAX_UM)
    assert np.abs(grown).max() > 1.0


def test_gaps_of_the_interpolated_tables():
    got = {"albedo": (_albedo("linear") - _ALBEDO["albedo"]).ravel().tolist(),
           "albedo_nearest": (_albedo("nearest") - _ALBEDO["albedo"]).ravel().tolist(),
           "absorbed": np.asarray(_absorbed("linear")[1] - _ALBEDO["absorbed"]).ravel().tolist(),
           "growth_um": (_grown("linear") - _FIX["grown"]).ravel().tolist()}
    if os.environ.get("LEGOESM_REGEN_SNOW_OPTICS_GAPS"):
        _GAPS.write_text(json.dumps(got))
    want = json.loads(_GAPS.read_text())
    assert set(want) == set(got)
    for k in want:
        np.testing.assert_allclose(got[k], want[k], rtol=1e-6, atol=1e-10, err_msg=k)
    assert max(np.abs(want[k]).max() for k in ("albedo", "absorbed")) < 5e-4 and np.abs(want["growth_um"]).max() < 0.6


def test_gradients_of_the_default():
    x = {k: v[:6] for k, v in _ALBEDO.items()}
    def bright(mass, radius, mu, ground, soot):  # noqa: E306
        return so.snow_layer_albedo(x["water"] * mass, x["radius"] + radius, x["mu"] * mu,
                                    x["ground"] * ground, x["soot"] * soot)
    # between two nodes of the table (radii of 1 um)
    at = (jnp.asarray(1.02), 0.4 - (x["radius"] % 1.0), jnp.asarray(0.97), jnp.asarray(0.9), jnp.asarray(1.1))
    check_grads(bright, at, order=1, modes=("rev",), eps=1e-5, rtol=1e-4, atol=1e-6)
    g = jax.grad(lambda r: jnp.sum(bright(at[0], r, *at[2:])[:, 1]))(at[1])
    assert (np.asarray(g[:, 0]) < 0.0).all()                       # coarser grains are darker in the near infrared
    # growth: away from the nodes of the table and its ends
    n = 5
    T = jnp.linspace(236.0, 266.0, n)[:, None] + jnp.asarray([0.0, 1.1, 2.3])
    c = dict(radius=jnp.full((n, 3), 180.0), T=T, T_ground=T[:, -1] + 0.7, dz=jnp.full((n, 3), 0.07),
             density=jnp.full((n, 3), 180.0), liquid_share=jnp.full((n, 3), 0.03))
    f = lambda radius, T, T_ground, dz, density, liquid_share: so.grown_radius(  # noqa: E731
        radius, T, T_ground, dz, 0.02, jnp.full(n, 0.8), density, liquid_share, 1800.0)
    check_grads(f, tuple(c.values()), order=1, modes=("rev",), eps=1e-5, rtol=1e-4, atol=1e-6)
    fresh = jax.grad(lambda r: jnp.sum(f(r, *list(c.values())[1:])))(jnp.full((n, 3), so.RADIUS_MIN_UM))
    assert np.isfinite(fresh).all()                                # the original's slope is infinite here


def test_single_precision_and_no_snow():
    one, two = (np.asarray(_albedo("linear", dtype=t)) for t in (jnp.float32, jnp.float64))
    assert one.dtype == np.float32
    np.testing.assert_allclose(one, two, rtol=0, atol=2e-3)
    rng = np.random.default_rng(5)                                 # thin packs of unlike layers
    pack = (10.0 ** rng.uniform(-3, 1, (4000, 5)), rng.uniform(55, 1500, (4000, 5)), rng.uniform(0.05, 1, 4000),
            rng.uniform(0.05, 0.5, (4000, 2)))
    one, two = (np.asarray(so.snow_layer_albedo(*(jnp.asarray(x, t) for x in pack))) for t in (jnp.float32, jnp.float64))
    np.testing.assert_allclose(one, two, rtol=0, atol=1e-3)
    assert 0.0 < two.min() and two.max() < 1.0
    assert np.isfinite(jax.grad(lambda w: jnp.sum(so.snow_layer_albedo(
        w, jnp.full((2, 5), 100.0), jnp.asarray([0.5, -0.2]), jnp.full((2, 2), 0.1))))(jnp.zeros((2, 5)))).all()


def test_layers_against_an_independent_solution():
    """The two-stream equations of every band taken through the layers by matrix exponentials:
    no closed form of the beam, so no pole.  Thin packs of unlike layers, where the original's
    sign of one source term gives brightnesses from -3000 to 4600."""
    from scipy.linalg import expm
    t, rng, n = so.snow_tables(), np.random.default_rng(3), 60
    water, radius = 10.0 ** rng.uniform(-2.0, 0.5, (n, 3)), rng.integers(60, 1400, (n, 3)).astype(float)
    mu, ground = rng.uniform(0.1, 1.0, n), rng.uniform(0.05, 0.5, (n, 2))
    want = np.zeros((n, 5))
    for c, band in np.ndindex(n, 5):
        through = np.eye(3)                                        # of (up, down, beam)
        for w, r in zip(water[c], radius[c]):
            coalb, g, ext = (v[0, band, int(r - t.radius_0)] for v in (t.coalbedo, t.asymmetry, t.extinction))
            omega, kept = 1.0 - coalb, 1.0 - (1.0 - coalb) * g**2
            tau, omega, g, m = kept * w * ext, (1.0 - g**2) * omega / kept, g / (1.0 + g), mu[c]
            g1, g2, g3 = ((7 - omega * (4 + 3 * g)) / 4, (omega * (4 - 3 * g) - 1) / 4, (2 - 3 * g * m) / 4) \
                if band == 0 else (2 - omega * (1 + g), omega * (1 - g), (1 - 3**0.5 * g * m) / 2)
            through = expm(tau * np.array([[g1, -g2, -g3 * omega / m], [g2, -g1, (1 - g3) * omega / m],
                                           [0.0, 0.0, -1.0 / m]])) @ through
        a = ground[c, min(band, 1)]
        want[c, band] = (a * (through[1, 2] + through[2, 2]) - through[0, 2]) / (through[0, 0] - a * through[1, 0])
    got = np.asarray(so.snow_layer_albedo(*map(jnp.asarray, (water, radius, mu, ground))))[..., 0]
    np.testing.assert_allclose(got[:, 0], want[:, 0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(got[:, 1], want[:, 1:] @ (so._NIR_WEIGHTS[0] / so._NIR_WEIGHTS[0].sum()), rtol=0, atol=1e-10)
    assert 0.0 < got.min() and got.max() < 1.0


def test_between_two_decays():
    """Against the plain quotient; at the tie value and slopes of the limit."""
    f, tau = so._between_decays, 0.7
    for a, b in ((3.0, 1.2), (1.2, 3.0), (1000.0, 2.0), (2.0, 1000.0)):
        np.testing.assert_allclose(f(a, b, tau), (np.exp(-b * tau) - np.exp(-a * tau)) / (a - b), rtol=1e-12)
    for a in (2.0, 2.0 * (1.0 + 1e-9), 2.0 * (1.0 - 1e-9)):
        np.testing.assert_allclose(f(a, 2.0, tau), tau * np.exp(-2.0 * tau), rtol=1e-8)
        slopes = jax.grad(f, argnums=(0, 1))(a, 2.0, tau)
        np.testing.assert_allclose(slopes, [-0.5 * tau**2 * np.exp(-2.0 * tau)] * 2, rtol=1e-8)


def test_an_empty_layer_lets_all_light_through():
    x = {k: v[:8] for k, v in _ALBEDO.items()}
    n = x["water"].shape[1]
    def put(v, fill): return jnp.concatenate([v[:, :1], jnp.full_like(v[:, :1], fill), v[:, 1:]], axis=1)  # noqa: E306,E704
    full = so.snow_layer_albedo(x["water"], x["radius"], x["mu"], x["ground"], x["soot"])
    more = so.snow_layer_albedo(put(x["water"], 0.0), put(x["radius"], 700.0), x["mu"], x["ground"], put(x["soot"], 1e-6))
    np.testing.assert_allclose(more, full, rtol=0, atol=1e-13)
    # no snow at all is the ground, at any sun and at night
    none = so.snow_layer_albedo(jnp.zeros((8, n)), x["radius"], x["mu"].at[:3].set(jnp.asarray([-0.2, 0.0, 1.0])),
                                x["ground"], x["soot"])
    np.testing.assert_allclose(none, jnp.stack([x["ground"]] * 2, -1), rtol=0, atol=1e-13)


def test_the_beam_runs_through_every_sun_height():
    """Where lam = 1/mu the usual closed form is 0/0: values and slope in the sun's height run
    through, in a pack of unlike layers (the last snow of a column of the spring runs)."""
    water, ground = jnp.asarray([[0.062, 0.068, 0.072, 0.081, 0.099]]), jnp.full((1, 2), 0.2)
    radius = jnp.asarray([[210.0, 220.0, 261.0, 393.0, 586.0]])
    f = jax.vmap(lambda mu: so.snow_layer_albedo(water, radius, mu[None], ground)[0].ravel())
    mu = jnp.linspace(0.02, 1.0, 4001)
    a, slope = np.asarray(f(mu)), np.asarray(jax.vmap(jax.jacfwd(lambda m: f(m[None])[0]))(mu))
    assert np.isfinite(a).all() and np.abs(np.diff(a, 2, axis=0)).max() < 1e-4
    np.testing.assert_allclose(slope[1:-1, 0::2], ((a[2:] - a[:-2]) / (mu[2] - mu[0]))[:, 0::2], atol=0.02)


def test_new_snow_and_the_choices():
    T = constants.T_freeze + jnp.asarray([-60.0, -30.0, -15.0, 0.0, 5.0])
    np.testing.assert_allclose(so.fresh_snow_radius(T), [54.526, 54.526, 129.526, 204.526, 204.526], rtol=1e-12)
    np.testing.assert_allclose(jnp.sum(so.soot_species(jnp.asarray(2.0), jnp.asarray(3.0))), 5.0, rtol=1e-12)
    np.testing.assert_allclose([so.SOOT_WASHED, so.DUST_WASHED], [0.1439, 0.01017], rtol=1e-12)
    with pytest.raises(ValueError, match="unknown table lookup"):
        _albedo("cubic")


def test_the_fixture_takes_lit_columns_with_five_layers(tmp_path):
    spec = importlib.util.spec_from_file_location("make_fixture", Path(__file__).parents[3]
                                                  / "scripts/validate/oracle/clm5_snow_optics/make_fixture.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    rng, n = np.random.default_rng(1), 30
    layers, mu, unit = rng.choice([-5, -4], n), rng.uniform(-0.5, 1.0, n), rng.choice([1, 3], n)
    with netCDF4.Dataset(tmp_path / "r.nc", "w") as r:
        for d, k in (("column", n), ("levsno", 12), ("levtot", 37), ("numrad", 2)):
            r.createDimension(d, k)
        for v, x in (("SNLSNO", layers), ("coszen", mu), ("cols1d_ityplun", unit)):
            r.createVariable(v, "f8", ("column",))[:] = x
        for v in ("H2OSOI_ICE", "H2OSOI_LIQ"):
            r.createVariable(v, "f8", ("column", "levtot"))[:] = rng.uniform(1.0, 9.0, (n, 37))
        for v in ["snw_rds"] + ["mss_" + s for s in m.AEROSOLS]:
            r.createVariable(v, "f8", ("column", "levsno"))[:] = rng.uniform(1.0, 9.0, (n, 12))
        for v in ("albsoi", "albsnd_hst", "albsni_hst"):
            r.createVariable(v, "f8", ("column", "numrad"))[:] = rng.uniform(0.0, 1.0, (n, 2))
        r.createDimension("levsno1", 13)
        for v in ("dv", "dn", "iv", "in"):                                   # layer by layer, the soil last
            r.createVariable("flx_abs" + v, "f8", ("column", "levsno1"))[:] = np.arange(13.0)
    c = m.columns_of_restart(tmp_path / "r.nc", per_choice=50)
    good = (layers == -5) & (mu > 1e-3) & (unit == 1)
    np.testing.assert_allclose(np.sort(c["mu"]), np.sort(mu[good]))
    assert c["water"].shape == (good.sum(), 5) and c["soot"].shape == (good.sum(), 5, 8)
    assert (c["soot"][..., 2:4] == 0.0).all() and c["albedo"].shape == (good.sum(), 2, 2)
    assert c["absorbed"].shape == (good.sum(), 2, 2, 6) and (c["absorbed"] == np.arange(7.0, 13.0)).all()
