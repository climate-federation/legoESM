"""Who absorbs the sunlight in a canopy, CLM5's way (``CanopyConfig.sw_scheme = "clm5"``).

The shares of one canopy are compared with CTSM's own code in
``test_canopy_snow_albedo.py::test_matches_executed_ctsm_fortran``."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.land import multilayer_land
from legoesm.land.canopy.radiative_transfer import (
    broadband_albedo, canopy_column_albedo, clm5_canopy_light, clm5_two_stream, split_sw_components)
from legoesm.land.multilayer_land import step_multilayer_land_with_diagnostics
from tests.land.unit.test_plant_types import (
    _BARE, _C4, _COLD, _CROP, _DAY, _SPRUCE, _TROPICAL, _cfg, _lp, _scheme, _start)

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"), reason="float64 budgets; JAX_ENABLE_X64=1")

# Four cells of three types: snow-free, snow under trees, night, no plants at all.
SW, COSZ = jnp.asarray([600.0, 150.0, 0.0, 400.0]), jnp.asarray([0.7, 0.2, -0.3, 0.5])
GROUND = (jnp.asarray([0.10, 0.85, 0.2, 0.15]), jnp.asarray([0.20, 0.60, 0.3, 0.30]))
SHARE = jnp.asarray([[0.5, 0.3, 0.2], [0.6, 0.4, 0.0], [0.4, 0.4, 0.2], [1.0, 0.0, 0.0]])
KIND = jnp.asarray([[_SPRUCE, _CROP, _BARE], [_SPRUCE, _C4, _BARE], [_TROPICAL, _C4, _BARE], [_BARE] * 3], float)
ELAI = jnp.asarray([[3.0, 2.0, 0.0], [2.5, 0.0, 0.0], [5.0, 1.0, 0.0], [0.0] * 3])
ESAI = jnp.asarray([[1.0, 0.3, 0.0], [0.9, 0.2, 0.0], [0.8, 0.5, 0.0], [0.0] * 3])
ALB = (jnp.asarray([0.05, 0.30, 0.1, 0.15]), jnp.asarray([0.25, 0.35, 0.2, 0.30]))


def _light(elai=ELAI, esai=ESAI, ground=GROUND, cosz=COSZ, alb=ALB, snow=0.0):
    return clm5_canopy_light(SW, cosz, *alb, ground, SHARE, elai, esai, KIND, snow)


def test_the_column_absorbs_what_its_brightness_leaves():
    x = _light(snow=jnp.asarray([0.0, 0.8, 0.0, 0.0]))
    total = jnp.sum(SHARE * (x.sw_sun + x.sw_sha + x.sw_ground), axis=1)
    left = (1.0 - broadband_albedo(*ALB, "clm5")) * SW
    np.testing.assert_allclose(total, left, rtol=1e-13)
    for name, v in x._asdict().items():
        assert np.isfinite(v).all() and (np.asarray(v) >= 0.0).all(), (name, v)
    bare = np.asarray(ELAI + ESAI) == 0.0
    for v in (x.fSun, x.sw_sun, x.sw_sha, x.par_sun, x.leaf_sun, x.leaf_sha):
        assert (np.asarray(v)[bare] == 0.0).all()                       # no plants: all of it to the ground
        if v is not x.fSun and v is not x.leaf_sun and v is not x.leaf_sha:
            assert (np.asarray(v)[2] == 0.0).all()                      # night
    assert float(x.sw_ground[3, 0]) == pytest.approx(float(left[3]), rel=1e-13)


def _own(sw, cosz, ground, elai, esai, kind, snow=0.0):
    """Per band the light [W/m2] and each type's own two-stream albedo, nothing buried.  The
    visible band holds the ultraviolet (CLM5: all light up to 0.7 um)."""
    par_dir, par_dif, nir_dir, nir_dif, uv = split_sw_components(sw, cosz)
    out, tall, free = [], jnp.full(sw.shape, 20.0), jnp.zeros(sw.shape)
    for band, (s_dir, s_dif) in enumerate(((par_dir, par_dif), (nir_dir, nir_dif))):
        light = s_dir + s_dif
        f_dif = jnp.where(light > 0.0, s_dif / jnp.where(light > 0.0, light, 1.0), 1.0)
        out.append((light + (uv if band == 0 else 0.0), jnp.stack([canopy_column_albedo(
            ground[band], band, elai[:, k], esai[:, k], tall, 0.5 * tall, kind[:, k], free,
            cosz, f_dif, snow) for k in range(3)], 1)))
    return out


def test_a_type_absorbs_its_own_share_where_the_brightness_is_that_of_the_step():
    """Given the column's own two-stream albedo no factor acts: each type's leaves and ground
    absorb what its two-stream says of the beam and the diffuse light."""
    own = _own(SW, COSZ, GROUND, ELAI, ESAI, KIND)
    x = _light(alb=[jnp.sum(SHARE * a, axis=1) for _, a in own])
    vis, nir = ((1.0 - a) * light[:, None] for light, a in own)
    np.testing.assert_allclose(x.sw_sun + x.sw_sha + x.sw_ground, vis + nir, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sum(light for light, _ in own), SW, rtol=1e-12)


@pytest.mark.parametrize("kind,sunlit_leaf_holds_it", [(_SPRUCE, True), (_C4, False), (_CROP, False)])
def test_capacity_of_sunlit_and_shaded_leaves(kind, sunlit_leaf_holds_it):
    """Quadrature over the canopy: capacity falls as exp(-0.3 L), a leaf is sunlit with exp(-K L)."""
    from legoesm.land.canopy.radiative_transfer import _clm5_leaf_angle, _leaf_optics
    lai, sai, cz = 4.0, 1.0, 0.6
    one = jnp.ones((1, 1))
    x = clm5_canopy_light(jnp.asarray([500.0]), jnp.asarray([cz]), jnp.asarray([0.05]), jnp.asarray([0.2]),
                          (jnp.asarray([0.1]), jnp.asarray([0.2])), one, lai * one, sai * one, kind * one)
    phi1, phi2 = (float(v) for v in _clm5_leaf_angle(_leaf_optics(jnp.asarray(kind), 0)[0]))
    K = phi1 / cz + phi2
    f_sun = (1.0 - np.exp(-K * (lai + sai))) / (K * (lai + sai))
    at, w = np.polynomial.legendre.leggauss(40)
    at, w = 0.5 * lai * (at + 1.0), 0.5 * lai * w
    sun, both = (w * np.exp(-0.3 * at) * np.exp(-K * at)).sum(), (w * np.exp(-0.3 * at)).sum()
    per = f_sun * lai / sun if sunlit_leaf_holds_it else 1.0
    np.testing.assert_allclose([float(x.fSun[0, 0]), float(x.leaf_sun[0, 0]), float(x.leaf_sha[0, 0])],
                               [f_sun, per * sun, per * (both - sun)], rtol=1e-12)


def test_smooth_where_the_two_extinctions_meet():
    """K = h is 0/0 in the closed form; the values and slopes pass through it."""
    leaf = dict(rhol=0.10, taul=0.05, rhos=0.16, taus=0.001, xl=0.25)

    def ground(cz):
        return clm5_two_stream(jnp.asarray(3.0), 0.9, leaf["rhol"], leaf["taul"], leaf["rhos"], leaf["taus"],
                               leaf["xl"], cz, jnp.asarray(0.3))
    # the sun height where K = phi1 / cz + phi2 (the code's own) meets h (CLM5's, written out here)
    from legoesm.land.canopy.radiative_transfer import _clm5_leaf_angle
    phi1, phi2 = (float(v) for v in _clm5_leaf_angle(jnp.asarray(leaf["xl"])))
    rho, tau = 0.10 * 0.9 + 0.16 * 0.1, 0.05 * 0.9 + 0.001 * 0.1
    om = rho + tau
    betai = 0.5 * (om + (rho - tau) * ((1.0 + leaf["xl"]) / 2.0) ** 2) / om
    avmu = (1.0 - phi1 / phi2 * np.log((phi1 + phi2) / phi1)) / phi2
    b, c1 = 1.0 - om + om * betai, om * betai
    h = np.sqrt(b * b - c1 * c1) / avmu
    cz = phi1 / (h - phi2)
    assert 0.2 < cz < 1.0, cz
    flat = lambda c: jnp.concatenate([jnp.stack(x) for x in ground(c)])  # noqa: E731
    at, below, above = (np.asarray(flat(jnp.asarray(cz + d))) for d in (0.0, -1e-3, 1e-3))
    np.testing.assert_allclose(at, 0.5 * (below + above), rtol=0, atol=5e-6)       # it steps 6e-6 aside
    for d in (0.0, 1e-7, -1e-6, 1e-5, 1e-4):                  # at the point itself and beside it
        slope = np.asarray(jax.jacfwd(flat)(jnp.asarray(cz + d)))
        np.testing.assert_allclose(slope, (above - below) / 2e-3, rtol=0, atol=1e-3)


def test_the_first_light_and_a_ground_that_reflects_all_of_a_band():
    """What the column absorbs is (1 - brightness) S: its derivative at S = 0 too, and with one
    band or both wholly reflected."""
    one, cosz = jnp.ones((1, 1)), jnp.asarray([0.5])

    def absorbed(sw, vis, nir):
        alb = (jnp.asarray([vis]), jnp.asarray([nir]))
        x = clm5_canopy_light(sw * jnp.ones(1), cosz, *alb, alb, one, 0.0 * one, 0.0 * one, _BARE * one)
        return (x.sw_sun + x.sw_sha + x.sw_ground)[0, 0]
    for vis, nir in ((0.1, 0.2), (1.0, 0.3), (1.0, 1.0)):
        left = 1.0 - float(broadband_albedo(jnp.asarray(vis), jnp.asarray(nir), "clm5"))
        assert float(absorbed(300.0, vis, nir)) == pytest.approx(300.0 * left, rel=1e-12, abs=1e-12)
        assert float(jax.grad(absorbed)(0.0, vis, nir)) == pytest.approx(left, rel=1e-12, abs=1e-12)
    alb = (jnp.asarray([0.1]), jnp.asarray([0.3]))
    spruce = lambda sw: jnp.stack(clm5_canopy_light(                               # noqa: E731
        sw * jnp.ones(1), cosz, *alb, alb, one, 3.0 * one, one, _SPRUCE * one)[3:6])[:, 0, 0]
    np.testing.assert_allclose(jax.jacfwd(spruce)(0.0), spruce(1e-6) / 1e-6, rtol=1e-6)     # all light is diffuse then


def test_gradients():
    f = lambda e, g, c: _light(elai=ELAI * e, ground=(GROUND[0] * g, GROUND[1] * g), cosz=COSZ * c)  # noqa: E731
    check_grads(f, (1.1, 0.9, 1.05), order=1, modes=("rev",), rtol=1e-5)
    g = jax.grad(lambda e: jnp.sum(_light(elai=e).sw_ground))(ELAI)
    assert np.isfinite(g).all() and float(g[0, 0]) < 0.0


# --- in the land step --------------------------------------------------------------------------------------------

def _step(weather, scheme, start, lp=None):
    cfg = _cfg(3, sw_scheme=scheme)
    return step_multilayer_land_with_diagnostics(start(cfg), weather, cfg, 1.0, 1800.0,
                                                 lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=lp or _lp(3, sw_scheme=scheme))


def test_plants_hide_the_ground_and_a_buried_plant_takes_nothing():
    """Same absorption with either scheme, but for the ultraviolet that snow reflects under the
    clm5 one; there the snowy ground gets less of it."""
    out = {s: _step(_COLD._replace(sw_down=jnp.full(3, 200.0)), s, lambda c: _start(c, 268.0, snow=150.0))
           for s in ("ryu", "clm5")}
    for new, resp, _, so in out.values():
        assert int(np.asarray(so.n_held).sum()) == 0
    a, b = out["ryu"][3], out["clm5"][3]
    ultraviolet = np.asarray(a.sw_net - b.sw_net) / 200.0
    assert (ultraviolet > 0.0).all() and (ultraviolet < 0.02 * 0.95).all(), ultraviolet
    assert float(b.sw_ground[0]) < 0.8 * float(a.sw_ground[0])           # spruce over snow
    # crops 0.6 m high under 0.6 m of snow: the ground absorbs all
    np.testing.assert_allclose(b.sw_ground[2], b.sw_net[2], rtol=1e-12)


def test_a_crop_vanishes_smoothly_under_the_snow():
    """The last thousandth, then millionth, of a crop above the snow: the leaf balance is solved
    and brightness and heat run into those of the buried crop."""
    from scipy.optimize import brentq
    from legoesm.land.multilayer_land import _depth_over_cover
    cfg = _cfg(3, sw_scheme="clm5")
    deep = lambda swe: float(_depth_over_cover(jnp.asarray(swe), cfg)) - 0.2          # noqa: E731
    out = []
    for below in (1e-3, 1e-6, -1e-6):
        swe = brentq(lambda s: deep(s) + 0.2 * below, 1.0, 5.0, xtol=1e-12)
        _, resp, _, so = _step(_COLD._replace(sw_down=jnp.full(3, 200.0)), "clm5",
                               lambda c: _start(c, 268.0, snow=swe))
        assert int(np.asarray(so.n_held).sum()) == 0
        out.append([float(x[2]) for x in (100.0 * resp.albedo, resp.shflx, resp.lhflx, so.sw_ground)])
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out[0], out[2], atol=0.3)
    np.testing.assert_allclose(out[1], out[2], atol=2e-3)


def test_the_step_divides_the_light_with_the_two_stream_of_its_brightness(monkeypatch):
    """The brightness and the division see the same plants, snow and light: no factor in the
    step either (snow on the ground and on the leaves, crops half buried)."""
    seen, real = {}, multilayer_land.clm5_canopy_light
    monkeypatch.setattr(multilayer_land, "clm5_canopy_light", lambda *a: seen.update(a=a) or real(*a))
    so = _step(_COLD._replace(sw_down=jnp.full(3, 200.0)), "clm5",
               lambda c: _start(c, 268.0, snow=30.0)._replace(W_canopy_snow=jnp.asarray([4.0, 1.0, 0.0])))[3]
    sw, cosz, vis, nir, ground, share, elai, esai, kind, snow = seen["a"]
    np.testing.assert_allclose(so.sw_net, (1.0 - broadband_albedo(vis, nir, "clm5")) * sw, rtol=1e-12)
    assert float(snow[0]) > 0.0 and float(elai[2, 0]) < 3.0                        # leaf snow, burial
    for want, (_, own) in zip((vis, nir), _own(sw, cosz, ground, elai, esai, kind, snow)):
        np.testing.assert_allclose(jnp.sum(share * own, axis=1), want, rtol=1e-12)


def test_stems_make_the_canopy_rough_and_leaves_exchange_as_clm5s(monkeypatch):
    """The roughness counts leaves and stems above the snow, and CLM5's leaves are 0.04 m
    wide; this model's own light and plants keep the leaves alone and 0.025 m.  A width
    that comes with the plants (tower sites) wins over both."""
    from legoesm.land.surface_scheme import two_leaf_canopy
    seen = {}
    rough, bundle = two_leaf_canopy.compute_aerodynamics, two_leaf_canopy.CanopyForcingBundle
    monkeypatch.setattr(two_leaf_canopy, "compute_aerodynamics",
                        lambda hc, area, *a, **k: seen.update(area=area, **k) or rough(hc, area, *a, **k))
    monkeypatch.setattr(two_leaf_canopy, "CanopyForcingBundle",
                        lambda **k: seen.update(width=k["d_leaf"]) or bundle(**k))
    plain = _lp(3)
    leaves, stems = (np.asarray(getattr(plain.tiles.params, k)).ravel() for k in ("LAI", "SAI_dom"))
    own = plain._replace(tiles=plain.tiles._replace(params=plain.tiles.params._replace(
        d_leaf=jnp.full_like(plain.tiles.params.LAI, 0.002))))
    ours = _scheme(3, sw_scheme="ryu")._replace(plant_constants="calibrated", stomatal_model="ball_berry")
    for scheme, lp, area, width in ((_scheme(3, sw_scheme="clm5"), plain, leaves + stems, 0.04),
                                    (_scheme(3, sw_scheme="ryu"), plain, leaves, 0.04),
                                    (_scheme(3, sw_scheme="clm5"), own, leaves + stems, 0.002),
                                    (ours, plain, leaves, 0.025)):
        cfg = _cfg(3)._replace(surface_scheme=scheme)
        step_multilayer_land_with_diagnostics(_start(cfg, 290.0), _DAY, cfg, 1.0, 1800.0,
                                              lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=lp)
        np.testing.assert_allclose(np.asarray(seen["area"]).ravel(), area, rtol=1e-12)
        np.testing.assert_allclose(np.asarray(seen["width"]).ravel(), width, rtol=1e-12)
        np.testing.assert_allclose(seen["z0mg"], 0.01, rtol=1e-12)                  # no snow


def test_the_exchange_below_the_canopy_feels_the_roughness_of_snow(monkeypatch):
    """Deep snow, the canopy's own roughness held fixed: the ground's vapour changes in every
    cell (by 0.5 to 0.8 %, up or down: energy limits it), so the length reaches the solve."""
    from legoesm.land.surface_scheme import two_leaf_canopy
    rough = two_leaf_canopy.compute_aerodynamics
    monkeypatch.setattr(two_leaf_canopy, "compute_aerodynamics", lambda *a, z0mg=None: rough(*a))
    vapour = {}
    for name in ("snow", "soil"):
        if name == "soil":
            monkeypatch.setattr(multilayer_land, "snowy_ground_roughness", lambda swe, width: 0.01 + 0.0 * swe)
        vapour[name] = np.asarray(_step(_COLD._replace(sw_down=jnp.full(3, 300.0)), "clm5",
                                        lambda c: _start(c, 270.0, snow=80.0))[3].LE_soil)
    assert (np.abs(vapour["snow"] / vapour["soil"] - 1.0) > 2e-3).all(), vapour


def test_leaves_and_ground_share_the_day():
    new, resp, _, so = _step(_DAY, "clm5", lambda c: _start(c, 290.0))
    leaves = np.asarray(so.sw_net - so.sw_ground)
    assert (leaves > 0.0).all() and (np.asarray(so.sw_ground) > 0.0).all()
    np.testing.assert_allclose(so.sw_net, (1.0 - np.asarray(so.albedo)) * 600.0, rtol=1e-6)


def test_refusals():
    with pytest.raises(ValueError, match="canopy_two_stream_albedo"):
        cfg = _cfg(3, sw_scheme="clm5")._replace(canopy_two_stream_albedo=False, albedo_by_band=False)
        step_multilayer_land_with_diagnostics(_start(cfg, 290.0), _DAY, cfg, 1.0, 1800.0,
                                              lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=_lp(3))
    with pytest.raises(ValueError, match="plant_constants"):
        _scheme(1, sw_scheme="clm5")._replace(plant_constants="calibrated").validate()
