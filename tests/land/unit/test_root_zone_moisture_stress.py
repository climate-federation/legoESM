"""Direct tests for the shared root-zone soil-moisture stress used by BOTH the
multilayer land SEB and the coupler's atmospheric land tile.

Guards the fix for the multilayer-land over-evaporation: the atmosphere used to
re-derive the land surface humidity at ``beta = 1`` (a saturated swamp surface,
land hfls ~775 W/m^2, Bowen ~0.04) while the land model throttled internally.
``root_zone_moisture_stress`` / ``land_tile_beta_soil`` are the single source of
the soil-moisture throttle both sides now share.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants

jax.config.update("jax_enable_x64", True)

from legoesm.land.multilayer_land import (
    land_tile_beta_soil,
    root_zone_moisture_stress,
)
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.soil_grid import make_soil_grid


def _z_interface(n=10):
    # Monotone increasing layer-interface depths [m], surface first.
    return jnp.linspace(0.0, 3.0, n + 1)


def test_beta_floor_at_wilting_point():
    """theta <= theta_wp everywhere -> w_frac_rz = 0 -> beta = beta_min."""
    ncol, n = 4, 10
    beta_min, wp, fc = 0.1, 0.15, 0.30
    theta = jnp.full((ncol, n), wp)  # exactly at wilting point
    beta, _, beta_root, w = root_zone_moisture_stress(
        theta, beta_min, 1.0, wp, fc, _z_interface(n), ncol)
    np.testing.assert_allclose(np.asarray(beta), beta_min, atol=1e-12)
    np.testing.assert_allclose(np.asarray(w), 0.0, atol=1e-12)
    assert np.all(np.asarray(beta_root) == 0.0)


def test_beta_saturates_at_field_capacity():
    """theta >= theta_fc everywhere -> w_frac_rz = 1 -> beta = 1."""
    ncol, n = 4, 10
    beta_min, wp, fc = 0.1, 0.15, 0.30
    theta = jnp.full((ncol, n), fc + 0.05)  # above field capacity -> clipped to 1
    beta, _, _, w = root_zone_moisture_stress(
        theta, beta_min, 1.0, wp, fc, _z_interface(n), ncol)
    np.testing.assert_allclose(np.asarray(beta), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(w), 1.0, atol=1e-12)


def test_beta_monotonic_in_soil_moisture():
    """Wetter soil -> larger beta (bounded in [beta_min, 1])."""
    ncol, n = 1, 10
    beta_min, wp, fc = 0.1, 0.15, 0.30
    z = _z_interface(n)
    betas = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        theta = jnp.full((ncol, n), wp + frac * (fc - wp))
        b, _, _, _ = root_zone_moisture_stress(
            theta, beta_min, 1.0, wp, fc, z, ncol)
        betas.append(float(b[0]))
    assert betas == sorted(betas)                      # monotone non-decreasing
    assert betas[0] == pytest.approx(beta_min)          # dry -> floor
    assert betas[-1] == pytest.approx(1.0)              # wet -> potential
    assert all(beta_min - 1e-9 <= b <= 1.0 + 1e-9 for b in betas)


def test_degenerate_thresholds_do_not_blow_up():
    """theta_fc == theta_wp (pathological PFT row) -> 1e-3 floor keeps beta finite."""
    ncol, n = 2, 8
    theta = jnp.full((ncol, n), 0.2)
    beta, _, _, _ = root_zone_moisture_stress(
        theta, 0.1, 1.0, 0.2, 0.2, _z_interface(n), ncol)
    assert np.all(np.isfinite(np.asarray(beta)))
    assert np.all((np.asarray(beta) >= 0.1 - 1e-9) & (np.asarray(beta) <= 1.0 + 1e-9))


def test_land_tile_beta_soil_throttles_unsaturated_soil():
    """The coupler convenience returns beta in [beta_min, 1] and beta < 1 for
    unsaturated soil (so q_sfc = beta*q_sat < q_sat throttles land evaporation
    below the saturated-surface potential rate)."""
    cfg = MultiLayerLandConfig()   # beta_min=0.1, theta_wp=0.15, theta_fc=0.30
    grid = make_soil_grid(cfg.soil_grid)
    n = grid.z_node.shape[0]
    ncol = 5
    # Unsaturated but plant-available soil (the run's mean theta ~0.177).
    theta = jnp.full((ncol, n), 0.20)
    T_warm = jnp.full_like(theta, constants.T_freeze + 15.0)
    beta = land_tile_beta_soil(theta, T_warm, cfg, land_params=None)
    beta = np.asarray(beta)
    assert beta.shape == (ncol,)
    assert np.all((beta >= cfg.beta_min - 1e-9) & (beta < 1.0))
    # Dry vs wet ordering.
    beta_dry = np.asarray(land_tile_beta_soil(
        jnp.full((ncol, n), cfg.theta_wp), T_warm, cfg))
    beta_wet = np.asarray(land_tile_beta_soil(
        jnp.full((ncol, n), cfg.theta_fc), T_warm, cfg))
    assert np.all(beta_dry <= beta) and np.all(beta <= beta_wet)
    np.testing.assert_allclose(beta_dry, cfg.beta_min, atol=1e-9)
    np.testing.assert_allclose(beta_wet, 1.0, atol=1e-9)


# ---------------------------------------------------------------------------
# The plant wilting point is resolved in ONE place, because the two callers
# used to disagree: the land step fell straight back to the scalar config
# value, so a wilting point that varies by plant functional type reached soil
# evaporation and was inert in transpiration and GPP. Found by codex on the
# calibrated-LMIP PR, which is the first configuration to ship such an array.
# ---------------------------------------------------------------------------

class _Params:
    """Stand-in for the per-column params object (attribute lookup only)."""

    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


def test_a_per_column_wilting_point_reaches_the_plant_stress():
    from legoesm.land.multilayer_land import resolve_plant_wilting_point
    cfg = MultiLayerLandConfig(theta_wp=0.15)
    per_col = jnp.array([0.08, 0.11, 0.12, 0.09])
    got = resolve_plant_wilting_point(_Params(theta_wp=per_col), cfg)
    np.testing.assert_allclose(np.asarray(got), np.asarray(per_col))
    assert np.asarray(got).shape == (4,), (
        "the per-column wilting point collapsed to a scalar, so every column "
        "runs the same plant stress whatever the calibration says")


def test_an_explicit_plant_wilting_point_still_wins():
    from legoesm.land.multilayer_land import resolve_plant_wilting_point
    cfg = MultiLayerLandConfig(theta_wp=0.15)
    plant = jnp.array([0.05, 0.06, 0.07, 0.04])
    got = resolve_plant_wilting_point(
        _Params(theta_wp=jnp.full((4,), 0.11), theta_wp_plant=plant), cfg)
    np.testing.assert_allclose(np.asarray(got), np.asarray(plant))


def test_nothing_set_reproduces_the_single_wilting_point():
    from legoesm.land.multilayer_land import resolve_plant_wilting_point
    cfg = MultiLayerLandConfig(theta_wp=0.15)
    assert resolve_plant_wilting_point(None, cfg) == 0.15
    assert resolve_plant_wilting_point(_Params(), cfg) == 0.15
    cfg2 = MultiLayerLandConfig(theta_wp=0.15, theta_wp_plant=0.06)
    assert resolve_plant_wilting_point(_Params(), cfg2) == 0.06


def test_both_callers_resolve_it_the_same_way():
    """The defect was two copies of this chain that had drifted apart."""
    import ast
    import inspect

    from legoesm.land import multilayer_land as ml

    for fn in (ml.land_tile_beta_soil, ml._step_multilayer_land_impl):
        # Straight into an assignment: the step also calls the helper in its
        # plant-type branch, which most setups never run.
        direct = [n for n in ast.walk(ast.parse(inspect.getsource(fn).lstrip()))
                  if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                  and getattr(n.value.func, "id", None) == "plant_water_limits"]
        assert direct, (
            f"{fn.__name__} resolves the plants' water limits itself instead "
            "of through the shared helper, which is how the two paths came "
            "to disagree in the first place")


# ---------------------------------------------------------------------------
# #2808: the exponential root density is integrated over each layer.  Sampling
# it at layer midpoints without the layer thickness put ~13 % of the roots in
# the 3 mm top layer of the stretched production grid (exact: 0.31 %), and the
# weight of a fixed depth range grew as that range was split into more layers.
# ---------------------------------------------------------------------------

def _production_grid():
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    return make_soil_grid(biophysics_lmip_two_leaf_setup()["soil_grid"])


def _exact_share(z_top, z_bot, root_depth, z_total):
    """Closed-form share of exp(-z/r) roots in [z_top, z_bot] over [0, Z]."""
    return ((np.exp(-z_top / root_depth) - np.exp(-z_bot / root_depth))
            / (1.0 - np.exp(-z_total / root_depth)))


def test_root_fraction_is_invariant_under_grid_refinement():
    from legoesm.land.soil_grid import exponential_root_fraction, make_soil_grid_custom
    deep_dz = (0.10, 0.20, 0.40, 0.80, 1.45)          # [5 cm, 3 m] held fixed
    expected = _exact_share(0.0, 0.05, 1.0, 3.0)      # 5.13 %
    for m in (1, 2, 4, 8, 16):
        g = make_soil_grid_custom(tuple([0.05 / m] * m) + deep_dz)
        rf = np.asarray(exponential_root_fraction(g.z_interface, 1.0))
        np.testing.assert_allclose(rf[:m].sum(), expected, rtol=1e-12,
                                   err_msg=f"top 5 cm split into {m} layers")


def test_root_fraction_matches_layer_integral_on_production_grid():
    from legoesm.land.soil_grid import exponential_root_fraction
    g = _production_grid()
    zi = np.asarray(g.z_interface)
    for rd in (0.5, 1.0, 1.706):
        rf = np.asarray(exponential_root_fraction(g.z_interface, rd))
        want = _exact_share(zi[:-1], zi[1:], rd, zi[-1])
        np.testing.assert_allclose(rf, want, rtol=1e-12)
        np.testing.assert_allclose(rf.sum(), 1.0, rtol=1e-14)


def test_dry_surface_layers_hold_only_their_integrated_roots():
    """Top 4 layers (0-4.4 cm) at the wilting point, rest at field capacity:
    the root-zone wetness is the root share BELOW 4.4 cm (0.955), not 0.475."""
    g = _production_grid()
    ncol, n = 3, g.n_layers
    theta = jnp.full((ncol, n), 0.30).at[:, :4].set(0.15)
    root_depth = jnp.array([0.5, 1.0, 1.706])
    _, rf, _, w = root_zone_moisture_stress(
        theta, 0.1, root_depth, 0.15, 0.30, g.z_interface, ncol)
    zi = np.asarray(g.z_interface)
    want = 1.0 - _exact_share(0.0, zi[4], np.asarray(root_depth), zi[-1])
    np.testing.assert_allclose(np.asarray(w), want, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(rf).sum(axis=-1), 1.0, rtol=1e-14)


def test_root_fraction_tends_to_thickness_share_for_deep_roots():
    from legoesm.land.soil_grid import exponential_root_fraction
    g = _production_grid()
    rf = np.asarray(exponential_root_fraction(g.z_interface, 1.0e6))
    np.testing.assert_allclose(rf, np.asarray(g.dz) / float(g.z_interface[-1]),
                               rtol=1e-5)


def test_root_fraction_gradient_wrt_root_depth():
    from jax.test_util import check_grads
    from legoesm.land.soil_grid import exponential_root_fraction
    g = _production_grid()
    depth_weight = jnp.arange(g.n_layers, dtype=jnp.float64)

    def mean_layer(rd):
        return jnp.sum(exponential_root_fraction(g.z_interface, rd) * depth_weight)

    check_grads(mean_layer, (1.0,), order=2, modes=("fwd", "rev"))
    assert float(jax.grad(mean_layer)(1.0)) > 0.0     # deeper roots -> deeper mean


def test_land_step_uses_the_layer_integrated_root_fraction(monkeypatch):
    """Behavioural: the land step builds its own root_frac (beta_soil, canopy
    water stress, Richards root sink).  With the top 4.4 cm at the wilting
    point, swapping the shared helper for the old midpoint weights must change
    the step's latent heat flux -- so the step's answer runs through the helper."""
    from legoesm.land import multilayer_land as ml
    from legoesm.land.config import biophysics_lmip_two_leaf_setup
    from legoesm.land.lmip_forcing import make_synthetic_lmip_forcing

    cfg = MultiLayerLandConfig(soil_grid=biophysics_lmip_two_leaf_setup()["soil_grid"])
    g = make_soil_grid(cfg.soil_grid)
    state = ml.init_multilayer_land_state(1, cfg, T_init=constants.T_freeze + 25.0)
    theta = jnp.full((1, g.n_layers), cfg.theta_fc).at[:, :4].set(cfg.theta_wp)
    state = state._replace(theta_soil=theta)
    lat = 30.0 * jnp.pi / 180.0
    forcing = make_synthetic_lmip_forcing(lat, 0.0, jnp.asarray(180.0), jnp.asarray(12.0))

    def lhflx():
        _, resp, _ = ml.step_multilayer_land(
            state, forcing, cfg, 1.0, 1800.0, lat=jnp.asarray([lat]),
            doy=jnp.asarray(180.0))
        return float(resp.lhflx[0])

    le_integral = lhflx()

    def midpoint(z_interface, root_depth):
        z_node = 0.5 * (z_interface[:-1] + z_interface[1:])
        raw = jnp.exp(-z_node / jnp.asarray(root_depth)[..., None])
        return raw / jnp.sum(raw, axis=-1, keepdims=True)

    monkeypatch.setattr(ml, "exponential_root_fraction", midpoint)
    le_midpoint = lhflx()
    print(f"lhflx layer-integral={le_integral:.3f} midpoint={le_midpoint:.3f} W/m2")
    assert np.isfinite(le_integral) and np.isfinite(le_midpoint)
    # Midpoint weights put ~half the roots in the dry top 4.4 cm, so the step
    # must evaporate visibly less with them (measured 150.0 -> 78.2 W/m2).
    assert le_midpoint < 0.95 * le_integral
