"""Snow and melt ponds on prescribed sea ice (``ice.prescribed_cover``).

Budgets: water and energy of one step close to round-off, term by term
(``IceCoverExchange``).  The brightness and skin constants are a fit to an
unchanged CESM 2.1 run; this file guards the rule, not the fit.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.core.time_utils import NOLEAP_MONTH_STARTS  # noqa: E402
from legoesm.ice import prescribed_cover as C  # noqa: E402
from legoesm.ice.shortwave import sea_ice_albedo  # noqa: E402

TF, TB, LF, LS = constants.T_freeze, constants.T_freeze_ocean, constants.L_f, constants.L_s
CFG = C.PrescribedCoverConfig()
HARD = CFG._replace(limit_sharpness=np.inf, flooding_width_kg_m2=0.0)
DT, WIDTH = 1800.0, 0.01

# one column per regime: polar night; melting snow; snow gone within the step;
# bare melting ice with ponds; sublimation of the last snow; overloaded slab
CASES = dict(
    T=[245.0, 273.1, 273.1, 273.1, 268.0, 262.0],
    snow=[60.0, 90.0, 0.4, 0.0, 0.02, 230.0],
    pond=[0.0, 5.0, 60.0, 300.0, 0.0, 0.0],
    sw=[0.0, 90.0, 180.0, 170.0, 20.0, 0.0],
    lw=[-35.0, -15.0, 10.0, -5.0, -40.0, -20.0],
    sh=[-10.0, -5.0, -20.0, -4.0, 5.0, 0.0],
    lh=[-1.0, 3.0, 2.0, 6.0, 90.0, 1.0],
    fall=[2.0e-6, 1.0e-5, 0.0, 0.0, 0.0, 3.0e-5],
    h=[2.0, 2.0, 2.0, 1.0, 1.0, 2.0],
)
NAMES = ("night", "melting snow", "last snow melts", "ponds", "last snow sublimates", "flooding")


def _col(sic=1.0):
    c = {k: jnp.asarray(v) for k, v in CASES.items()}
    return (C.IceCover(c["T"], c["snow"], c["pond"]), c["sw"], c["lw"], c["sh"], c["lh"], c["fall"],
            jnp.full(len(NAMES), sic)), c["h"]


def _step(cfg=CFG, width=WIDTH, sic=1.0):
    args, h = _col(sic)
    return args, C.advance_ice_cover(*args, dt_s=DT, h_ice_m=h, melt_cap_width_K=width, cfg=cfg)


@pytest.mark.parametrize("cfg,width", [(CFG, WIDTH), (HARD, 0.0)], ids=["smooth", "hard"])
def test_water_and_energy_close(cfg, width):
    (old, sw, lw, sh, lh, fall, _), (new, ex) = _step(cfg, width)
    d_snow = ex.snowfall - ex.snow_to_air - ex.snow_melted - ex.snow_flooded
    np.testing.assert_allclose(new.snow - old.snow, d_snow, atol=1e-12)
    # all the vapour the air was given comes from the snow or the slab
    np.testing.assert_allclose(ex.snow_to_air + ex.ice_to_air, lh / LS * DT, atol=1e-15)
    np.testing.assert_allclose(ex.snowfall, fall * DT, atol=1e-15)
    heat = (DT * (sw + lw - sh - lh) - ex.sunlight_below + ex.conducted
            - LF * (ex.snow_melted + ex.ice_melted))
    np.testing.assert_allclose(cfg.skin_heat_capacity_J_m2_K * (new.T_skin - old.T_skin), heat, atol=1e-6)
    assert float(new.snow.min()) >= 0.0 and float(new.T_skin.max()) <= TF
    for k in ("snowfall", "ice_to_air", "snow_melted", "ice_melted", "snow_flooded", "sunlight_below"):
        assert float(getattr(ex, k).min()) >= -1e-15, k


def test_each_regime_is_reached():
    """The columns above are what their names say (hard limits)."""
    (old, *_), (new, ex) = _step(HARD, 0.0)
    at = dict(zip(NAMES, range(len(NAMES))))
    assert float(new.T_skin[at["night"]]) < old.T_skin[at["night"]]
    assert float(ex.snow_melted[at["melting snow"]]) > 0.0 == float(ex.ice_melted[at["melting snow"]])
    i = at["last snow melts"]
    assert float(new.snow[i]) == 0.0 < float(ex.ice_melted[i])
    assert float(new.pond[at["ponds"]]) > float(old.pond[at["ponds"]])
    i = at["last snow sublimates"]
    assert float(new.snow[i]) == 0.0 < float(ex.ice_to_air[i])
    i = at["flooding"]
    assert float(new.snow[i]) == pytest.approx((constants.rho_ocean - constants.rho_ice) * 2.0)
    assert float(ex.snow_flooded[i]) > 0.0




# RULE 5: snow left after the step [kg/m2 of ice], smooth default minus the hard
# limits, per column above.  Remeasure when the form or its defaults change.
GAP_SNOW = (0.0, 0.0, 0.000411644003296463, 0.0, 5.624212586000099e-07, 0.0)


def test_smooth_limits_gap_per_case():
    (_, (smooth, _)), (_, (hard, _)) = _step(CFG, 0.0), _step(HARD, 0.0)
    gap = np.asarray(smooth.snow - hard.snow)
    for name, got, want in zip(NAMES, gap, GAP_SNOW):
        assert got == pytest.approx(want, rel=1e-6, abs=1e-12), name


def test_no_ice_is_the_state_new_ice_starts_from():
    _, (new, _) = _step(sic=0.0)
    np.testing.assert_array_equal(new.T_skin, TB)
    np.testing.assert_array_equal(new.snow, 0.0)
    np.testing.assert_array_equal(new.pond, 0.0)


def test_gradients_at_the_default():
    """Finite, correct derivatives in every regime, also with no snow, no
    ponds and at the melting point."""
    args, h = _col()

    def f(T, snow, pond, sw, lh):
        new, _ = C.advance_ice_cover(C.IceCover(T, snow, pond), sw, args[2], args[3], lh, args[5], args[6],
                                     dt_s=DT, h_ice_m=h, melt_cap_width_K=WIDTH)
        return jnp.stack([new.T_skin, new.snow, new.pond / 100.0,
                          100.0 * C.prescribed_ice_albedo(new.T_skin, new.snow, new.pond, h)])

    x = (args[0].T_skin, args[0].snow + 0.3, args[0].pond + 1.0, args[1], args[4])
    check_grads(f, x, order=1, modes=("fwd", "rev"), atol=2e-3, rtol=2e-3, eps=1e-5)
    g = jax.jacrev(f, argnums=(0, 1, 2, 3, 4))(args[0].T_skin, args[0].snow, args[0].pond, args[1], args[4])
    assert all(bool(jnp.isfinite(v).all()) for v in g)


def test_brightness():
    a = lambda T, s, p, h=2.0: float(C.prescribed_ice_albedo(jnp.asarray(T), jnp.asarray(s), jnp.asarray(p), h))  # noqa: E731
    deep = 0.5 * constants.rho_snow
    assert a(250.0, deep, 0.0) == pytest.approx(CFG.alpha_snow_cold, abs=0.01)
    assert a(TF, deep, 0.0) == pytest.approx(CFG.alpha_snow_melting, abs=0.02)
    bare = CFG.alpha_bare * (1.0 - np.exp(-2.0 / CFG.bare_ice_depth_m))
    assert a(TF, 0.0, 0.0) == pytest.approx(bare)
    assert a(TF, 0.0, 0.0, 1.0) < a(TF, 0.0, 0.0)                  # thinner slab, darker
    assert a(TF, 0.0, 200.0) < a(TF, 0.0, 20.0) < a(TF, 0.0, 0.0)   # ponds darken
    assert a(TF - 10.0, 0.0, 200.0) == pytest.approx(bare)         # refrozen
    assert a(TF, 5.0, 200.0) > a(TF, 0.0, 200.0)                   # fresh snow brightens
    share = C.pond_share(jnp.asarray([0.0, 1.0, 200.0, 1.0e6]))
    assert float(share[0]) == 0.0 and bool((jnp.diff(share) > 0).all()) and float(share[-1]) <= 1.0
    assert float(share[2]) == pytest.approx(0.5, abs=0.02)          # sqrt(0.2 m / 0.8 m)


def test_brightness_by_band():
    """Light with the fit's visible share meets the broadband brightness; the split
    is that of the surface showing; both bands stay between 0 and 1."""
    T, s, p, h = (jnp.asarray(v) for v in np.meshgrid(
        [230.0, 272.5, TF], [0.0, 3.0, 60.0, 0.5 * constants.rho_snow], [0.0, 30.0, 900.0], [0.2, 1.0, 2.0]))
    mean, split = C.prescribed_ice_albedo_by_band(T, s, p, h)
    v = CFG.visible_share
    np.testing.assert_allclose(v * (mean + split) + (1.0 - v) * (mean - split),
                               C.prescribed_ice_albedo(T, s, p, h), rtol=1e-12)
    assert bool((mean + split < 1.0).all() and (mean - split > 0.0).all() and (split > 0.0).all())
    d = lambda T, s, p: float(C.prescribed_ice_albedo_by_band(*(jnp.asarray(v) for v in (T, s, p)), 2.0)[1])  # noqa: E731
    slab = 1.0 - np.exp(-2.0 / CFG.bare_ice_depth_m)
    assert d(250.0, 0.5 * constants.rho_snow, 0.0) == pytest.approx(CFG.split_snow_cold, abs=0.003)
    assert d(TF, 0.0, 0.0) == pytest.approx(slab * CFG.split_bare)
    assert d(TF, 0.0, 1.0e9) == pytest.approx(slab * CFG.split_pond, rel=1e-3)
    np.testing.assert_array_equal(sea_ice_albedo("snow_ponds", 0.8, T_skin=T, h_ice_m=h, snow=s, pond=p, by_band=True), mean)
    with pytest.raises(ValueError, match="by band"):
        sea_ice_albedo("constant", 0.8, by_band=True)


def test_dispatch():
    x = [jnp.asarray(v) for v in (272.0, 10.0, 20.0)]
    np.testing.assert_array_equal(sea_ice_albedo("snow_ponds", 0.8, T_skin=x[0], h_ice_m=2.0, snow=x[1], pond=x[2]),
                                  C.prescribed_ice_albedo(*x, 2.0))
    with pytest.raises(ValueError, match="snow_ponds"):
        sea_ice_albedo("snow_ponds", 0.8, T_skin=x[0], h_ice_m=2.0)
    np.testing.assert_array_equal(C.prescribed_thickness(jnp.asarray([1.2, -1.2])), [2.0, 1.0])


def test_start_values_between_month_starts(tmp_path):
    snow = np.arange(12.0)[:, None] * np.ones(3)
    np.savez(tmp_path / "s.npz", snow=snow, pond=10.0 * snow)
    for day, want in ((0.0, 0.0), (365.0 + 181.0, 6.0), (NOLEAP_MONTH_STARTS[6] + 15.5, 6.5), (365.0 - 15.5, 5.5)):
        s, p = C.snow_pond_at_day(tmp_path / "s.npz", day)
        np.testing.assert_allclose(s, want)
        np.testing.assert_allclose(p, 10.0 * want)
