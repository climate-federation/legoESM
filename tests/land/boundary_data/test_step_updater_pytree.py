"""The per-step land-params updater must be usable THROUGH ``jax.jit``.

The updater used to close over its host arrays, so a calibrator that batches
grid cells inside a jitted function could not hand it in.  It is now a
host-side ``precompute_canopy_updater`` returning a pytree plus a pure
``apply_canopy_updater``; ``make_step_land_params_updater`` stays as the
wrapper every driver already calls.

What is pinned here: the split reproduces the wrapper BIT-FOR-BIT (the
refactor is behaviour-preserving), the pytree really does survive a jit
boundary as an argument (the point of the change), and the optional per-PFT
root-zone table is carried on both paths.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.boundary_data.builders import build_canopy_params, glacier_mask
from legoesm.land.boundary_data.ec_site import _persistent_litter_lai
from legoesm.land.boundary_data.gap_fill import fill_land_param_gaps
from legoesm.land.boundary_data.step_updater import (
    CanopyUpdaterInputs,
    apply_canopy_updater,
    make_step_land_params_updater,
    precompute_canopy_updater,
    slice_canopy_updater,
)
from legoesm.land.canopy import CanopyConfig
from legoesm.land.canopy.config import LITTER_PERSISTENCE_DAYS

from legoesm.land.global_surface_data import (
    GlobalSurfaceData, GlobalSurfaceDataConfig, decaying_maximum_monthly, interp_monthly)
from legoesm.land.surface_params import CLM5_PFT_NAMES, N_PFT_CLM5


_THETA = jnp.asarray([0.28])
_BE = CLM5_PFT_NAMES.index("broadleaf_evergreen_tropical")
_C4 = CLM5_PFT_NAMES.index("c4_grass")


def _forest_then_grass():
    """1-column transient cover: pure forest in 1850, pure C4 grass in 2000
    (same shape as the transient test's fixture; kept local so this module has
    no cross-test import)."""
    ncol, npft = 1, N_PFT_CLM5
    pft = np.zeros((2, ncol, npft))
    pft[0, 0, _BE] = 1.0
    pft[1, 0, _C4] = 1.0
    lai = np.zeros((12, ncol, npft))
    lai[:, 0, _BE], lai[:, 0, _C4] = 5.0, 1.5
    htop = np.zeros((12, ncol, npft))
    htop[:, 0, _BE] = 25.0
    z = np.zeros((ncol, 4))
    return GlobalSurfaceData(
        sand_frac=jnp.asarray(np.full((ncol, 4), 0.4)),
        clay_frac=jnp.asarray(np.full((ncol, 4), 0.2)),
        organic=jnp.asarray(z), bulk_density=jnp.asarray(z),
        soil_color=jnp.asarray(np.array([5])),
        cell_area=jnp.ones(ncol),
        years=jnp.asarray(np.array([1850.0, 2000.0])),
        f_land=jnp.ones((2, ncol)), f_lake=jnp.zeros((2, ncol)),
        f_glacier=jnp.zeros((2, ncol)),
        pft_frac=jnp.asarray(pft),
        months=jnp.arange(12.0),
        lai_monthly=jnp.asarray(lai), sai_monthly=jnp.zeros((12, ncol, npft)),
        htop_monthly=jnp.asarray(htop), hbot_monthly=jnp.zeros((12, ncol, npft)),
        config=GlobalSurfaceDataConfig(),
    )


def _mixed_columns():
    """Three columns exercising every branch of the updater at once: a
    transient vegetated column, a GLACIER column (albedo override, no leaves)
    and an UNCOVERED column (gap-filled from the bare template)."""
    ncol, npft, years = 3, N_PFT_CLM5, [1850.0, 2000.0]
    pft = np.zeros((2, ncol, npft))
    pft[0, 0, _BE] = 1.0          # col 0: forest -> grass
    pft[1, 0, _C4] = 1.0
    pft[:, 1, _C4] = 1.0          # col 1: vegetated but glaciated
    # col 2 keeps zero cover -> not surfdata-covered -> bare fallback
    lai = np.zeros((12, ncol, npft))
    lai[:, 0, _BE], lai[:, 0, _C4], lai[:, 1, _C4] = 5.0, 1.5, 2.0
    htop = np.zeros((12, ncol, npft))
    htop[:, 0, _BE] = 25.0
    # A column counts as ice only where the glacier fraction EXCEEDS both the
    # land and lake fractions (builders.glacier_mask), so the land fraction has
    # to be lowered on that column as well.
    f_land = np.ones((2, ncol))
    f_land[:, 1] = 0.1
    f_glac = np.zeros((2, ncol))
    f_glac[:, 1] = 0.9
    z = np.zeros((ncol, 4))
    return GlobalSurfaceData(
        sand_frac=jnp.asarray(np.full((ncol, 4), 0.4)),
        clay_frac=jnp.asarray(np.full((ncol, 4), 0.2)),
        organic=jnp.asarray(z), bulk_density=jnp.asarray(z),
        soil_color=jnp.asarray(np.array([5, 3, 8])),
        cell_area=jnp.ones(ncol),
        years=jnp.asarray(np.asarray(years, dtype=float)),
        f_land=jnp.asarray(f_land), f_lake=jnp.zeros((2, ncol)),
        f_glacier=jnp.asarray(f_glac),
        pft_frac=jnp.asarray(pft),
        months=jnp.arange(12.0),
        lai_monthly=jnp.asarray(lai), sai_monthly=jnp.zeros((12, ncol, npft)),
        htop_monthly=jnp.asarray(htop), hbot_monthly=jnp.zeros((12, ncol, npft)),
        config=GlobalSurfaceDataConfig(),
    )
_ROOTS = {"root_depth": np.array([0.5] * 17), "theta_wp": np.array([0.1] * 17),
          "theta_fc": np.array([0.3] * 17)}


def _leaves_equal(a, b):
    la, lb = jax.tree.leaves(a), jax.tree.leaves(b)
    assert len(la) == len(lb), (len(la), len(lb))
    for x, y in zip(la, lb):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def test_split_reproduces_the_wrapper_bitwise():
    """precompute+apply == the closure the drivers call, on every leaf."""
    gsd = _forest_then_grass()
    cfg = CanopyConfig()
    wrapper = make_step_land_params_updater(gsd, cfg)
    pre = precompute_canopy_updater(gsd)
    for doy, year in ((15.0, 1850.0), (200.0, 1925.0), (355.0, 2000.0)):
        lp_w, lai_w = wrapper(_THETA, jnp.asarray(doy), jnp.asarray(year))
        lp_s, lai_s = apply_canopy_updater(pre, _THETA, jnp.asarray(doy),
                                           jnp.asarray(year))
        _leaves_equal(lp_w, lp_s)
        np.testing.assert_array_equal(np.asarray(lai_w), np.asarray(lai_s))


def test_the_pytree_crosses_a_jit_boundary_as_an_argument():
    """The reason for the split: an outer jit may take the inputs as an ARG.

    A closure over host arrays cannot be passed in; this can, and must give
    the same answer as calling it eagerly.
    """
    gsd = _forest_then_grass()
    pre = precompute_canopy_updater(gsd)

    @jax.jit
    def step(pre_in, theta, doy, year):
        lp, lai = apply_canopy_updater(pre_in, theta, doy, year)
        return lp.LAI, lp.hc, lai

    got = step(pre, _THETA, jnp.asarray(200.0), jnp.asarray(2000.0))
    want = apply_canopy_updater(pre, _THETA, jnp.asarray(200.0),
                                jnp.asarray(2000.0))
    np.testing.assert_allclose(np.asarray(got[0]), np.asarray(want[0].LAI),
                               rtol=0, atol=0)
    np.testing.assert_allclose(np.asarray(got[1]), np.asarray(want[0].hc),
                               rtol=0, atol=0)


def test_optional_root_table_is_carried_on_both_paths():
    """With per-PFT root parameters the leaf is present and identical; without
    them it is None on BOTH paths (the model then falls back to its scalars)."""
    gsd = _forest_then_grass()
    cfg = CanopyConfig()
    args = (_THETA, jnp.asarray(200.0), jnp.asarray(2000.0))

    with_w = make_step_land_params_updater(gsd, cfg, pft_root_params=_ROOTS)(*args)[0]
    with_s = apply_canopy_updater(
        precompute_canopy_updater(gsd, pft_root_params=_ROOTS), *args)[0]
    assert with_w.root_depth is not None and with_s.root_depth is not None
    np.testing.assert_array_equal(np.asarray(with_w.root_depth),
                                  np.asarray(with_s.root_depth))

    without_w = make_step_land_params_updater(gsd, cfg)(*args)[0]
    without_s = apply_canopy_updater(precompute_canopy_updater(gsd), *args)[0]
    assert without_w.root_depth is None and without_s.root_depth is None


def test_every_leaf_agrees_on_glacier_bare_and_vegetated_columns():
    """The split must reproduce the wrapper on EVERY leaf with all branches
    live at once -- a transient vegetated column, a glacier column with a
    custom ice albedo, and an uncovered column filled from the bare template.
    Selected-field tests would miss a quietly dropped leaf such as ``rd``
    (codex review)."""
    gsd = _mixed_columns()
    cfg = CanopyConfig()
    theta = jnp.asarray([0.28, 0.05, 0.40])
    glac = (0.7, 0.55)
    wrapper = make_step_land_params_updater(
        gsd, cfg, glacier_alb=glac, pft_root_params=_ROOTS)
    pre = precompute_canopy_updater(gsd, glacier_alb=glac,
                                    pft_root_params=_ROOTS)
    for doy, year in ((15.0, 1850.0), (200.0, 1925.0), (355.0, 2000.0)):
        w = wrapper(theta, jnp.asarray(doy), jnp.asarray(year))
        s_ = apply_canopy_updater(pre, theta, jnp.asarray(doy),
                                  jnp.asarray(year))
        _leaves_equal(w, s_)
    # The branches really are live: ice albedo on the glacier column, no
    # leaves there, and the bare template on the uncovered one.
    lp, _lai = wrapper(theta, jnp.asarray(200.0), jnp.asarray(2000.0))
    np.testing.assert_allclose(float(lp.ALB_VIS[1]), glac[0])
    assert float(lp.LAI[1]) == 0.0
    assert float(lp.LAI[2]) == 0.0


def _stationary_edge_columns():
    """Single-year (nyear == 1) 6-column fixture exercising every cover edge
    case at once: vegetated forest, exact PFT tie, NaN entry (uncovered gap),
    sub-epsilon cover (collapsed to bare PFT 0), glacier, and zero cover."""
    ncol, npft = 6, N_PFT_CLM5
    pft = np.zeros((1, ncol, npft), dtype=np.float64)
    pft[0, 0, _BE] = 1.0                       # col 0: vegetated forest
    pft[0, 1, _BE] = 0.5
    pft[0, 1, _C4] = 0.5                       # col 1: exact tie -> first idx
    pft[0, 2, _BE] = 0.6
    pft[0, 2, _C4] = np.nan                    # col 2: NaN -> uncovered gap
    pft[0, 3, _C4] = 1e-8                      # col 3: < _ZERO_COVER_EPS -> bare
    pft[0, 4, _C4] = 1.0                       # col 4: vegetated but glaciated
    # col 5: all-zero cover -> bare soil
    lai = np.zeros((12, ncol, npft), dtype=np.float64)
    months = np.arange(12.0)
    lai[:, :, _BE] = (1.0 + 4.0 * np.sin(np.pi * (months + 0.5) / 12.0))[:, None]
    lai[:, :, _C4] = (0.5 + 1.5 * np.sin(np.pi * (months + 0.5) / 12.0))[:, None]
    sai = 0.1 * lai
    htop = np.zeros((12, ncol, npft), dtype=np.float64)
    htop[:, :, _BE] = 24.0
    htop[:, :, _C4] = 1.2
    hbot = 0.25 * htop
    f_land = np.ones((1, ncol), dtype=np.float64)
    f_land[:, 4] = 0.1
    f_glac = np.zeros((1, ncol), dtype=np.float64)
    f_glac[:, 4] = 0.9
    z = np.zeros((ncol, 4), dtype=np.float64)
    return GlobalSurfaceData(
        sand_frac=jnp.asarray(np.full((ncol, 4), 0.4)),
        clay_frac=jnp.asarray(np.full((ncol, 4), 0.2)),
        organic=jnp.asarray(z), bulk_density=jnp.asarray(z),
        soil_color=jnp.asarray(np.array([2, 5, 7, 9, 3, 12])),
        cell_area=jnp.ones(ncol),
        years=jnp.asarray(np.array([2015.0])),
        f_land=jnp.asarray(f_land), f_lake=jnp.zeros((1, ncol)),
        f_glacier=jnp.asarray(f_glac),
        pft_frac=jnp.asarray(pft),
        months=jnp.arange(12.0),
        lai_monthly=jnp.asarray(lai), sai_monthly=jnp.asarray(sai),
        htop_monthly=jnp.asarray(htop), hbot_monthly=jnp.asarray(hbot),
        config=GlobalSurfaceDataConfig(),
    )


@pytest.mark.parametrize("roots", [None, _ROOTS])
def test_stationary_precompute_extracts_dom_pft_and_matches_3d_bitwise(roots):
    """For single-year surfdata (nyear == 1), precompute_canopy_updater must
    resolve dom_idx once during setup and store 2D (12, ncol) dominant-PFT
    monthly slices with no argmax left in the traced jaxpr — while reproducing
    the full 3D (12, ncol, npft) path bit-for-bit on every column edge case."""
    gsd = _stationary_edge_columns()
    ncol = 6
    glac = (0.72, 0.52)
    theta = jnp.asarray([0.28, 0.12, 0.35, 0.05, 0.20, 0.40])

    pre = precompute_canopy_updater(gsd, glacier_alb=glac, pft_root_params=roots)
    assert pre.dom_idx is not None and pre.dom_idx.shape == (ncol,)
    assert pre.pft_years is None and pre.years is None
    for name in ("lai_monthly", "htop_monthly", "sai_monthly", "hbot_monthly"):
        assert getattr(pre, name).shape == (12, ncol), name

    # Reference: legacy 3D (dom_idx=None) CanopyUpdaterInputs on the same gsd.
    legacy = CanopyUpdaterInputs(
        lai_monthly=jnp.asarray(gsd.lai_monthly),
        htop_monthly=jnp.asarray(gsd.htop_monthly),
        sai_monthly=jnp.asarray(gsd.sai_monthly),
        hbot_monthly=jnp.asarray(gsd.hbot_monthly),
        soil_color=pre.soil_color, glacier_col=pre.glacier_col,
        covered=pre.covered,
        pft_years=jnp.asarray(gsd.pft_frac),
        years=jnp.asarray(np.asarray(gsd.years, dtype=np.float64)),
        lut_hc=pre.lut_hc, lut_fc4=pre.lut_fc4, lut_vc3=pre.lut_vc3,
        lut_vc4=pre.lut_vc4, lut_rz0m=pre.lut_rz0m, lut_rd=pre.lut_rd,
        lut_isveg=pre.lut_isveg, glac_vis=pre.glac_vis, glac_nir=pre.glac_nir,
        bare_fb=pre.bare_fb,
        lut_root_depth=pre.lut_root_depth,
        lut_theta_wp=pre.lut_theta_wp, lut_theta_fc=pre.lut_theta_fc,
        dom_idx=None,
    )
    wrapper = make_step_land_params_updater(
        gsd, CanopyConfig(), glacier_alb=glac, pft_root_params=roots)
    assert isinstance(wrapper.canopy_updater_inputs, CanopyUpdaterInputs)

    # No argmax primitive left in the traced stationary updater.
    jaxpr = jax.make_jaxpr(apply_canopy_updater)(
        pre, theta, jnp.asarray(200.0), jnp.asarray(2015.0))
    assert not any("argmax" in eq.primitive.name for eq in jaxpr.jaxpr.eqns)

    # Stationary pytree still crosses @jax.jit as an argument and agrees
    # bit-for-bit with the 3D reference across dates and years (compare eager
    # vs eager and jit vs jit so XLA FMA fusion matches on both sides).
    jitted = jax.jit(apply_canopy_updater)
    for doy, year in ((15.0, 2015.0), (200.0, 1850.0), (355.0, 2100.0)):
        d, y = jnp.asarray(doy), jnp.asarray(year)
        want_eager = apply_canopy_updater(legacy, theta, d, y)
        _leaves_equal(want_eager, apply_canopy_updater(pre, theta, d, y))
        _leaves_equal(want_eager, wrapper(theta, d, y))
        _leaves_equal(jitted(legacy, theta, d, y), jitted(pre, theta, d, y))

    # Exact tie on col 1 picks the smaller PFT index (_BE < _C4).
    assert int(pre.dom_idx[1]) == min(_BE, _C4)
    # Sub-epsilon cover on col 3 collapses to bare soil PFT 0.
    assert int(pre.dom_idx[3]) == 0


def test_stationary_fp32_near_tie_matches_legacy_canopy_parameters():
    # Finite normalized cover. PFT 3 is one fp32 step below PFT 7.
    # A host NumPy reduction can round the normalized covers to an exact tie.
    row = jnp.asarray([
        0.02153262495994568, 0.05632274970412254, 0.03968055173754692,
        0.2499999850988388, 0.023596271872520447, 0.026175493374466896,
        0.011908803135156631, 0.25, 0.05408782884478569,
        0.004202343989163637, 0.05460027605295181, 0.030746206641197205,
        0.057298511266708374, 0.04818366467952728, 0.05585244297981262,
        0.0006213475135155022, 0.015190827660262585,
    ], dtype=jnp.float32)
    assert row[3] == jnp.nextafter(row[7], jnp.float32(0))

    gsd = _stationary_edge_columns()
    pft = jnp.broadcast_to(row, gsd.pft_frac.shape)
    lai = jnp.zeros_like(gsd.lai_monthly).at[:, :, 3].set(2).at[:, :, 7].set(5)
    gsd = gsd._replace(pft_frac=pft, lai_monthly=lai, htop_monthly=4 * lai)
    update = make_step_land_params_updater(gsd, CanopyConfig())
    legacy = update.canopy_updater_inputs._replace(
        dom_idx=None, pft_years=pft, years=gsd.years, lai_monthly=lai,
        htop_monthly=gsd.htop_monthly, sai_monthly=gsd.sai_monthly,
        hbot_monthly=gsd.hbot_monthly,
    )
    args = (jnp.full((pft.shape[1],), 0.2),
            jnp.asarray(180.0), jnp.asarray(2015.0))
    for current, reference in ((update, apply_canopy_updater),
                               (jax.jit(update), jax.jit(apply_canopy_updater))):
        actual, _ = current(*args)
        expected, _ = reference(legacy, *args)
        for field in ("pft_dom", "LAI", "hc"):
            np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))


def test_litter_outlives_the_leaves():
    """The litter on the ground follows the running maximum of the leaf area with which its resistance was calibrated at
    the flux towers; bare ground, ice and gaps have none.  The set-up's parameters agree."""
    gsd, theta, year = _stationary_edge_columns(), jnp.full(6, 0.2), jnp.asarray(2015.0)
    leaves = lambda months: np.asarray(jax.vmap(lambda d: interp_monthly(months, d))(jnp.arange(3 * 365.0)))
    towers = lambda months: _persistent_litter_lai(leaves(months), 86400.0)[2 * 365:]
    forest = jnp.asarray([0.2, 0.2, 0.4, 1.0, 3.2, 5.0, 5.0, 4.8, 3.6, 1.6, 0.4, 0.2])
    for months in (forest, 6.0 * (jnp.arange(12) == 1), jnp.full(12, 5.0)):         # deciduous, one month only, evergreen
        got = jax.vmap(lambda d: decaying_maximum_monthly(months, d, LITTER_PERSISTENCE_DAYS))(jnp.arange(365.0))
        np.testing.assert_allclose(np.asarray(got), towers(months), rtol=0.02)
    tower = towers(gsd.lai_monthly[:, 0, _BE])
    two_years = gsd._replace(years=jnp.asarray([2000.0, 2030.0]), **{
        k: jnp.concatenate([getattr(gsd, k)] * 2) for k in ("pft_frac", "f_land", "f_lake", "f_glacier")})
    for pre in (precompute_canopy_updater(gsd), precompute_canopy_updater(two_years)):
        lp = jax.vmap(lambda d: apply_canopy_updater(pre, theta, d, year)[0])(jnp.arange(365.0))
        np.testing.assert_allclose(np.asarray(lp.litter_LAI[:, 0]), tower, rtol=0.02)
        np.testing.assert_array_equal(np.asarray(lp.litter_LAI[:, 2:]), 0.0)
        assert float(lp.litter_LAI[15, 0]) > 1.3 * float(lp.LAI[15, 0])
    setup = fill_land_param_gaps(build_canopy_params(gsd, 288.0, theta), gsd)
    np.testing.assert_allclose(np.asarray(setup.litter_LAI[:3]), np.asarray(lp.litter_LAI[288, :3]), rtol=1e-12)


def test_soot_and_dust_of_the_day_reach_every_column():
    """What falls on the snow (kg/m2/s) at mid-month is the month's, in the uncovered columns
    too.  A file without it hands on None."""
    gsd = _stationary_edge_columns()
    n = int(gsd.soil_color.shape[0])
    at = (jnp.full(n, 0.2), jnp.asarray(196.0), jnp.asarray(2000.0))          # 15 July
    assert apply_canopy_updater(precompute_canopy_updater(gsd), *at)[0].soot_dust_deposition is None
    falls = jnp.arange(12.0)[:, None, None] * jnp.arange(1.0, n + 1)[None, :, None] * jnp.asarray([1e-13, 1e-11])
    pre = precompute_canopy_updater(gsd._replace(soot_dust_monthly=falls))
    got = np.asarray(apply_canopy_updater(pre, *at)[0].soot_dust_deposition)
    np.testing.assert_allclose(got, np.asarray(falls[6]), rtol=0.02)
    one = apply_canopy_updater(slice_canopy_updater(pre, jnp.asarray([2, 1])), at[0][:2], *at[1:])[0]
    np.testing.assert_array_equal(one.soot_dust_deposition, got[[2, 1]])


def test_saturated_area_of_the_day_and_slope_reach_every_column():
    """Both come from the surface file (None without them); an ice sheet has no soil to
    saturate and is so steep that its meltwater leaves within hours."""
    gsd = _stationary_edge_columns()
    n = int(gsd.soil_color.shape[0])
    at = (jnp.full(n, 0.2), jnp.asarray(196.0), jnp.asarray(2000.0))          # 15 July
    none = apply_canopy_updater(precompute_canopy_updater(gsd), *at)[0]
    assert none.saturated_area is None and none.topographic_slope_deg is None
    ice = glacier_mask(gsd)
    assert ice.any() and not ice.all()
    area = 0.02 * jnp.arange(12.0)[:, None] * jnp.ones(n) + 0.01 * jnp.arange(n)
    pre = precompute_canopy_updater(gsd._replace(saturated_area_monthly=area, slope_deg=jnp.arange(1.0, n + 1)))
    lp = apply_canopy_updater(pre, *at)[0]
    np.testing.assert_allclose(lp.saturated_area, np.where(ice, 0.0, area[6]), rtol=0.02)
    np.testing.assert_array_equal(lp.topographic_slope_deg, np.where(ice, 90.0, np.arange(1.0, n + 1)))
    one = apply_canopy_updater(slice_canopy_updater(pre, jnp.asarray([2, 1])), at[0][:2], *at[1:])[0]
    np.testing.assert_array_equal(one.saturated_area, lp.saturated_area[jnp.asarray([2, 1])])
    np.testing.assert_array_equal(one.topographic_slope_deg, lp.topographic_slope_deg[jnp.asarray([2, 1])])


def test_transient_precompute_preserves_3d_tables():
    """Multi-year surfdata (nyear > 1) must keep 3D (12, ncol, npft) monthly
    tables and pft_years so land-cover transitions still flip dom_idx."""
    gsd = _mixed_columns()
    pre = precompute_canopy_updater(gsd)
    assert pre.dom_idx is None
    assert pre.pft_years is not None and pre.pft_years.shape == (2, 3, N_PFT_CLM5)
    assert pre.years is not None and pre.years.shape == (2,)
    assert pre.lai_monthly.shape == (12, 3, N_PFT_CLM5)


@pytest.mark.parametrize("stationary", [True, False])
@pytest.mark.parametrize("idx", [[0, 2], [0, 2, 0, 2]])
def test_slice_canopy_updater_matches_gather_bitwise(stationary, idx):
    """slice_canopy_updater on both stationary and transient inputs — including
    repeated padding slots from shard_land_columns — must match
    gather_land_columns of the full-grid updater bit-for-bit."""
    from legoesm.land.multilayer_land import gather_land_columns

    gsd = _stationary_edge_columns() if stationary else _mixed_columns()
    ncol = int(gsd.soil_color.shape[0])
    glac = (0.7, 0.55)
    theta = jnp.linspace(0.05, 0.40, ncol)
    pre = precompute_canopy_updater(gsd, glacier_alb=glac, pft_root_params=_ROOTS)
    idx_jnp = jnp.asarray(idx)
    sliced = slice_canopy_updater(pre, idx_jnp)

    assert sliced.lai_monthly.shape[1] == len(idx)
    assert sliced.soil_color.shape == (len(idx),)
    assert sliced.bare_fb.LAI.shape == (len(idx),)
    if stationary:
        assert sliced.dom_idx is not None and sliced.dom_idx.shape == (len(idx),)
    else:
        assert sliced.pft_years is not None and sliced.pft_years.shape[1] == len(idx)

    for doy, year in ((15.0, 1850.0), (200.0, 2000.0)):
        d, y = jnp.asarray(doy), jnp.asarray(year)
        full_lp, full_lai = apply_canopy_updater(pre, theta, d, y)
        want_lp = gather_land_columns(full_lp, idx_jnp, ncol)
        want_lai = full_lai[idx_jnp]
        got_lp, got_lai = apply_canopy_updater(sliced, theta[idx_jnp], d, y)
        _leaves_equal(want_lp, got_lp)
        np.testing.assert_array_equal(np.asarray(want_lai), np.asarray(got_lai))
