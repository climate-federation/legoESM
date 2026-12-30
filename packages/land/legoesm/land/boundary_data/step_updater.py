"""JAX-native per-step LAI / albedo updater for ``lax.scan`` time loops.

The host-side builders in :mod:`.builders` are convenient at simulation start
but block a ``lax.scan`` body — each call would host-roundtrip through numpy.
This module gives the same end result through a JAX-pure
``(theta_top, doy, year) -> (land_params, lai_col)`` closure: all static
per-column inputs (soil_color, glacier / surfdata-covered masks, PFT lookups,
bare-fallback templates) are captured once when the factory is built, and the
returned function ingests the three things that change per step.

**Transient land cover.** The PFT cover fraction is interpolated to the traced
calendar ``year`` via :func:`interp_annual` inside the step, so a transient
surfdata (e.g. LUH2 land use, ``pft_frac`` shape ``(nyear, ncol, npft)``) drives
the LAI weighting, the PFT-weighted surface parameters and the dominant PFT as
land use changes.  A single-year (stationary) surfdata is the ``nyear == 1``
special case — ``interp_annual`` returns that one slice for any ``year``, so the
same code path serves both with no behaviour change for a static file.

See :func:`make_step_land_params_updater` for the entry point.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from legoesm.land.param_providers import PFTParamProvider
from legoesm.land.canopy.config import LITTER_PERSISTENCE_DAYS, CanopyLandParams, PlantTiles
from legoesm.land.soil_albedo import (
    soil_albedo_bounds, soil_albedo_broadband, wet_soil_albedo)
from legoesm.land.global_surface_data import decaying_maximum_monthly, interp_annual, interp_monthly

from legoesm.land.boundary_data._internals import (
    CI_DEFAULT, ALF_DEFAULT,
    M_C3, M_C4, B0_C3, B0_C4,
    TGC_DEFAULT_C, HC_MIN_M,
    EMISS_VEG, RZ0M_BARE,
    GLACIER_ALB_VIS, GLACIER_ALB_NIR, GLACIER_ALBEDO_DEFAULT,
    annual_leaf_area, leaf_mixture, pft_lookup_arrays, plant_lookup_arrays,
)
from legoesm.land.boundary_data.builders import dominant_pft_index, glacier_mask
from legoesm.land.boundary_data.gap_fill import (
    surfdata_covered,
    bare_canopy_params, bare_land_surface_params,
    gap_fill_tree,
)

# Below this per-column cover sum a cell has no PFT information (ocean / ice /
# desert gap); it is collapsed to the bare-soil PFT so ``fracs @ table`` yields a
# valid (nonzero) bare row instead of an all-zero, divide-by-zero column.
_ZERO_COVER_EPS = 1e-6
_NORM_DENOM_FLOOR = 1e-10


def _cover_fracs_at_year(pft_years, years_jnp, year):
    """Interpolate PFT cover to ``year`` and collapse zero-cover cells to bare.

    Returns a normalised ``(ncol, npft)`` weight (sums to 1 per column), the
    JAX-pure per-step equivalent of the host-side zero-cover handling in
    :func:`~legoesm.land.boundary_data.builders.surface_data_param_provider`.
    """
    fracs = interp_annual(pft_years, years_jnp, year)          # (ncol, npft)
    fracs = jnp.where(jnp.isfinite(fracs), fracs, 0.0)
    total = jnp.sum(fracs, axis=-1, keepdims=True)             # (ncol, 1)
    zero = total < _ZERO_COVER_EPS
    # Zero-cover columns -> pure bare soil (PFT index 0).
    bare = jnp.zeros_like(fracs).at[:, 0].set(1.0)
    fracs = jnp.where(zero, bare, fracs)
    return fracs / jnp.maximum(
        jnp.sum(fracs, axis=-1, keepdims=True), _NORM_DENOM_FLOOR)


def _select_dom_monthly(table, dom_idx: jnp.ndarray) -> jnp.ndarray:
    """Gather the dominant PFT's monthly values for each column."""
    return jnp.take_along_axis(table, dom_idx[None, :, None], axis=2)[:, :, 0]

# Meltwater on an ice sheet leaves within hours, as in CLM5 (qflx_qrgwl, at once): the water on
# the ground of land.surface_water runs off with the slope, and none stays back at this one.
_ICE_SHEET_SLOPE_DEG = 90.0


class CanopyUpdaterInputs(NamedTuple):
    """Host-precomputed, step-invariant inputs of the canopy per-step updater —
    a pytree of arrays, so a caller may hand it THROUGH a jitted function (an
    offline calibrator batching over cells) instead of closing over it.

    For stationary surfdata (``nyear == 1``), :func:`precompute_canopy_updater`
    resolves ``dom_idx`` once during setup and stores only the dominant-PFT
    ``(12, ncol)`` monthly slices (setting ``pft_years`` and ``years`` to
    ``None``), shrinking the tables by ``npft`` (17x) and removing the
    constant-folded ``argmax`` reduction from compiled land steps.  Transient
    surfdata (``nyear > 1``) keeps the full ``(12, ncol, npft)`` monthly tables
    and ``(nyear, ncol, npft)`` cover fractions with ``dom_idx=None``.
    """
    lai_monthly: jnp.ndarray     # (12, ncol, npft) or (12, ncol) when stationary
    htop_monthly: jnp.ndarray    # (12, ncol, npft) or (12, ncol) when stationary
    sai_monthly: jnp.ndarray     # (12, ncol, npft) or (12, ncol) when stationary
    hbot_monthly: jnp.ndarray    # (12, ncol, npft) or (12, ncol) when stationary
    soil_color: jnp.ndarray      # (ncol,)
    glacier_col: jnp.ndarray     # (ncol,) 1.0 on glacier-dominant columns
    covered: jnp.ndarray         # (ncol,) surfdata-covered mask
    pft_years: jnp.ndarray | None  # (nyear, ncol, npft) transient; None when stationary
    years: jnp.ndarray | None      # (nyear,) transient; None when stationary
    lut_hc: jnp.ndarray          # per-PFT lookups (npft,)
    lut_fc4: jnp.ndarray
    lut_vc3: jnp.ndarray
    lut_vc4: jnp.ndarray
    lut_rz0m: jnp.ndarray
    lut_rd: jnp.ndarray
    lut_isveg: jnp.ndarray
    glac_vis: jnp.ndarray        # () ice-surface albedo pair
    glac_nir: jnp.ndarray
    bare_fb: CanopyLandParams    # bare-column fallback template (gap fill)
    lut_root_depth: jnp.ndarray | None = None   # optional per-PFT root tables
    lut_theta_wp: jnp.ndarray | None = None
    lut_theta_fc: jnp.ndarray | None = None
    dom_idx: jnp.ndarray | None = None          # (ncol,) precomputed when nyear == 1
    # C4 share and leaf capacity of all plant types of a column, each weighted
    # with its leaf area (None = the dominant type's values)
    mixture: jnp.ndarray | None = None          # (ncol, 3) fC4, C3, C4 when stationary
    leaf_area_pft: jnp.ndarray | None = None    # (ncol, npft) annual mean, transient cover
    # For CanopyLandParams.plant_types (None = not built): leaf area, stem area, top
    # and bottom height of every type, (12, ncol, npft, 4), and the cover shares
    # (ncol, npft), None when they follow the year.
    types_monthly: jnp.ndarray | None = None
    types_frac: jnp.ndarray | None = None
    # Stomatal slope and intercept per type (None = one value for all, M_C3 ...)
    lut_slope: jnp.ndarray | None = None
    lut_intercept: jnp.ndarray | None = None
    # For CanopyLandParams.tiles: index and share of the largest types, (ncol, n)
    tile_type: jnp.ndarray | None = None
    tile_share: jnp.ndarray | None = None
    # For CanopyLandParams.soot_dust_deposition, (12, ncol, 2) (None = the file has none)
    soot_dust_monthly: jnp.ndarray | None = None
    # For CanopyLandParams.saturated_area, (12, ncol), and topographic_slope_deg, (ncol,)
    # (None = the file has none); on ice sheets 0 and _ICE_SHEET_SLOPE_DEG
    saturated_area_monthly: jnp.ndarray | None = None
    slope_deg: jnp.ndarray | None = None


def _largest_types(fracs, n: int):
    """``(index, share)``, both ``(ncol, n)``: the ``n`` largest plant types of every
    column (ties: the lower index, as the dominant type's argmax), shares summing to 1.
    A column with fewer types repeats its largest one with share 0."""
    f = np.asarray(fracs)
    top = np.argsort(-f, axis=1, kind="stable")[:, :n]
    share = np.take_along_axis(f, top, axis=1)
    top = np.where(share > 0.0, top, top[:, :1])
    return jnp.asarray(top, jnp.int32), jnp.asarray(share / share.sum(axis=1, keepdims=True))


def precompute_canopy_updater(gsd, *, glacier_alb=None, pft_root_params=None,
                              plant_mixture=False, vcmax25_scale=None,
                              plant_types=False, plant_constants="calibrated",
                              n_plant_types=1) -> CanopyUpdaterInputs:
    """The setup-time, step-invariant half of the canopy per-step updater.

    ``plant_mixture`` (``CanopyConfig.plant_mixture``): capacity and C4 share of
    the leaves of all plant types of a column instead of the dominant type's.
    ``vcmax25_scale`` (``CanopyConfig.vcmax25_scale_per_pft``): factor on each
    plant type's leaf capacity.
    ``plant_types``: also carry area share, leaves, stems and heights of every
    type (``CanopyLandParams.plant_types``).
    ``plant_constants``, ``n_plant_types``: the fields of ``CanopyConfig``.
    """
    if n_plant_types > 1 and not (plant_types and np.shape(gsd.pft_frac)[0] == 1):
        raise ValueError("n_plant_types > 1 needs plant_types=True and a surface file with "
                         "one year of plant cover")
    _glac_vis = GLACIER_ALB_VIS if glacier_alb is None else float(glacier_alb[0])
    _glac_nir = GLACIER_ALB_NIR if glacier_alb is None else float(glacier_alb[1])
    lut = plant_lookup_arrays(plant_constants, vcmax25_scale)
    _tiles = (None, None)
    _rta = (None if pft_root_params is None
            else {k: jnp.asarray(np.asarray(v, dtype=np.float64))
                  for k, v in pft_root_params.items()})
    pft_raw = jnp.asarray(gsd.pft_frac)
    nyear, ncol = int(pft_raw.shape[0]), int(pft_raw.shape[1])
    mixture = leaf_area_pft = None
    if plant_mixture:
        leaf_area_pft = annual_leaf_area(gsd)
    if nyear == 1:
        # Use the step's JAX normalization: fp32 reduction order can decide a near tie.
        years = jnp.asarray(gsd.years)
        fracs = _cover_fracs_at_year(pft_raw, years, years[0])
        dom_idx = jnp.argmax(fracs, axis=-1).astype(jnp.int32)
        if n_plant_types > 1:
            _tiles = _largest_types(fracs, n_plant_types)
        lai_monthly = _select_dom_monthly(gsd.lai_monthly, dom_idx)
        htop_monthly = _select_dom_monthly(gsd.htop_monthly, dom_idx)
        sai_monthly = _select_dom_monthly(gsd.sai_monthly, dom_idx)
        hbot_monthly = _select_dom_monthly(gsd.hbot_monthly, dom_idx)
        if plant_mixture:
            mixture = leaf_mixture(fracs, leaf_area_pft,
                                   *(jnp.asarray(lut[k]) for k in ("fc4", "vc3", "vc4")))
            leaf_area_pft = None
        pft_years = None
        years = None
    else:
        lai_monthly = jnp.asarray(gsd.lai_monthly)
        htop_monthly = jnp.asarray(gsd.htop_monthly)
        sai_monthly = jnp.asarray(gsd.sai_monthly)
        hbot_monthly = jnp.asarray(gsd.hbot_monthly)
        pft_years = pft_raw
        years = jnp.asarray(np.asarray(gsd.years, dtype=np.float64))
        dom_idx = fracs = None
    return CanopyUpdaterInputs(
        lai_monthly=lai_monthly,
        htop_monthly=htop_monthly,
        sai_monthly=sai_monthly,
        hbot_monthly=hbot_monthly,
        soil_color=jnp.asarray(np.asarray(gsd.soil_color)),
        glacier_col=jnp.asarray(glacier_mask(gsd).astype(np.float64)),
        covered=jnp.asarray(surfdata_covered(gsd)),
        pft_years=pft_years,
        years=years,
        lut_hc=jnp.asarray(lut["hc"]), lut_fc4=jnp.asarray(lut["fc4"]),
        lut_vc3=jnp.asarray(lut["vc3"]), lut_vc4=jnp.asarray(lut["vc4"]),
        lut_rz0m=jnp.asarray(lut["rz0m"]), lut_rd=jnp.asarray(lut["rd"]),
        lut_isveg=jnp.asarray(lut["is_veg"]),
        glac_vis=jnp.asarray(_glac_vis), glac_nir=jnp.asarray(_glac_nir),
        bare_fb=bare_canopy_params(ncol, pft_root_params=pft_root_params,
                                   soil_bounds=True, canopy_structure=True,
                                   plant_types=plant_types)._replace(litter_LAI=jnp.zeros(ncol)),
        lut_root_depth=None if _rta is None else _rta["root_depth"],
        lut_theta_wp=None if _rta is None else _rta["theta_wp"],
        lut_theta_fc=None if _rta is None else _rta["theta_fc"],
        dom_idx=dom_idx, mixture=mixture, leaf_area_pft=leaf_area_pft,
        types_monthly=None if not plant_types else jnp.stack(
            [jnp.asarray(getattr(gsd, f"{k}_monthly"))
             for k in ("lai", "sai", "htop", "hbot")], axis=-1),
        types_frac=fracs if plant_types else None,
        lut_slope=jnp.asarray(lut["slope"]) if "slope" in lut else None,
        lut_intercept=jnp.asarray(lut["intercept"]) if "slope" in lut else None,
        tile_type=_tiles[0], tile_share=_tiles[1],
        soot_dust_monthly=gsd.soot_dust_monthly,
        saturated_area_monthly=(None if gsd.saturated_area_monthly is None else
                                jnp.where(glacier_mask(gsd), 0.0, gsd.saturated_area_monthly)),
        slope_deg=(None if gsd.slope_deg is None else
                   jnp.where(glacier_mask(gsd), _ICE_SHEET_SLOPE_DEG, gsd.slope_deg)),
    )


def slice_canopy_updater(pre: CanopyUpdaterInputs, idx) -> CanopyUpdaterInputs:
    """Restrict ``pre`` to column indices ``idx`` (e.g. packed land columns).

    Because :func:`apply_canopy_updater` is purely column-local, applying the
    sliced pytree to ``theta_top[idx]`` reproduces ``gather_land_columns`` of
    the full-grid updater bit-for-bit without carrying ocean or off-rank
    columns into the compiled land step.  Works for both stationary
    (``(12, ncol)``) and transient (``(12, ncol, npft)``) inputs, and accepts
    repeated indices (e.g. device-sharding padding slots).
    """
    ncol = int(pre.soil_color.shape[0])
    idx_jnp = jnp.asarray(idx)
    bare_fb = jax.tree_util.tree_map(
        lambda x: (x[idx_jnp]
                   if (hasattr(x, "shape") and getattr(x, "ndim", 0) >= 1
                       and x.shape[0] == ncol)
                   else x),
        pre.bare_fb,
    )
    return pre._replace(
        lai_monthly=pre.lai_monthly[:, idx_jnp],
        htop_monthly=pre.htop_monthly[:, idx_jnp],
        sai_monthly=pre.sai_monthly[:, idx_jnp],
        hbot_monthly=pre.hbot_monthly[:, idx_jnp],
        soil_color=pre.soil_color[idx_jnp],
        glacier_col=pre.glacier_col[idx_jnp],
        covered=pre.covered[idx_jnp],
        pft_years=None if pre.pft_years is None else pre.pft_years[:, idx_jnp],
        bare_fb=bare_fb,
        dom_idx=None if pre.dom_idx is None else pre.dom_idx[idx_jnp],
        mixture=None if pre.mixture is None else pre.mixture[idx_jnp],
        leaf_area_pft=(None if pre.leaf_area_pft is None
                       else pre.leaf_area_pft[idx_jnp]),
        types_monthly=(None if pre.types_monthly is None
                       else pre.types_monthly[:, idx_jnp]),
        types_frac=None if pre.types_frac is None else pre.types_frac[idx_jnp],
        tile_type=None if pre.tile_type is None else pre.tile_type[idx_jnp],
        tile_share=None if pre.tile_share is None else pre.tile_share[idx_jnp],
        soot_dust_monthly=(None if pre.soot_dust_monthly is None
                           else pre.soot_dust_monthly[:, idx_jnp]),
        saturated_area_monthly=(None if pre.saturated_area_monthly is None
                                else pre.saturated_area_monthly[:, idx_jnp]),
        slope_deg=None if pre.slope_deg is None else pre.slope_deg[idx_jnp],
    )


def _tile_params(pre: CanopyUpdaterInputs, theta_top, doy, year) -> PlantTiles:
    """The parameters of a column's largest plant types: the same rebuild with each of
    them in the place of the dominant one."""
    ncol, n = pre.tile_type.shape
    m = jnp.take_along_axis(pre.types_monthly, pre.tile_type[None, :, :, None],
                            axis=2).reshape(12, ncol * n, 4)
    one = pre._replace(
        types_monthly=None, types_frac=None, tile_type=None, tile_share=None,
        soot_dust_monthly=None, saturated_area_monthly=None, slope_deg=None,
        bare_fb=pre.bare_fb._replace(plant_types=None, ice_sheet=None))
    one = slice_canopy_updater(one, jnp.repeat(jnp.arange(ncol), n))._replace(
        dom_idx=pre.tile_type.reshape(-1), lai_monthly=m[..., 0], sai_monthly=m[..., 1],
        htop_monthly=m[..., 2], hbot_monthly=m[..., 3])
    p, _ = apply_canopy_updater(one, jnp.repeat(theta_top, n), doy, year)
    return PlantTiles(pre.tile_share, jax.tree.map(lambda x: x.reshape(ncol, n), p))


def apply_canopy_updater(pre: CanopyUpdaterInputs, theta_top: jnp.ndarray,
                         doy: jnp.ndarray, year: jnp.ndarray):
    """The JAX-pure per-step half: ``(CanopyLandParams, lai_col)`` at the traced
    ``theta_top`` / ``doy`` / ``year`` from the precomputed inputs."""
    ncol = int(pre.soil_color.shape[0])
    full = lambda v: jnp.full(ncol, v)
    if pre.dom_idx is not None:
        dom_idx = pre.dom_idx
    else:
        fracs = _cover_fracs_at_year(pre.pft_years, pre.years, year)  # (ncol, npft)
        dom_idx = jnp.argmax(fracs, axis=-1)                          # (ncol,) traced
    is_veg_col = pre.lut_isveg[dom_idx]
    hc_default = pre.lut_hc[dom_idx]
    mixture = pre.mixture
    if pre.leaf_area_pft is not None:
        mixture = leaf_mixture(fracs, pre.leaf_area_pft, pre.lut_fc4, pre.lut_vc3, pre.lut_vc4)
    if mixture is None:
        fC4 = pre.lut_fc4[dom_idx]
        Vcmax25_C3 = pre.lut_vc3[dom_idx]
        Vcmax25_C4 = pre.lut_vc4[dom_idx]
    else:
        fC4, Vcmax25_C3, Vcmax25_C4 = mixture[:, 0], mixture[:, 1], mixture[:, 2]
    rz0m = jnp.where(is_veg_col > 0.0, pre.lut_rz0m[dom_idx], RZ0M_BARE)
    rd = jnp.where(is_veg_col > 0.0, pre.lut_rd[dom_idx], 0.0)

    def _monthly_dom(table):
        m = interp_monthly(table, doy)
        if m.ndim == 2:
            return jnp.take_along_axis(m, dom_idx[:, None], axis=1)[:, 0]
        return m

    LAI = _monthly_dom(pre.lai_monthly)
    # The litter of the leaves outlives them, as at the flux towers (ec_site).
    litter = decaying_maximum_monthly(jnp.nan_to_num(
        pre.lai_monthly if pre.dom_idx is not None else _select_dom_monthly(pre.lai_monthly, dom_idx)),
        doy, LITTER_PERSISTENCE_DAYS)
    hc_surf = _monthly_dom(pre.htop_monthly)
    SAI = _monthly_dom(pre.sai_monthly)
    hbot_surf = _monthly_dom(pre.hbot_monthly)
    LAI = jnp.where(is_veg_col > 0.0,
                    jnp.where(jnp.isfinite(LAI), LAI, 0.0), 0.0)
    SAI = jnp.where(is_veg_col > 0.0,
                    jnp.where(jnp.isfinite(SAI), SAI, 0.0), 0.0)
    hc = jnp.where(jnp.isfinite(hc_surf) & (hc_surf > 0.0),
                   hc_surf, hc_default)
    hc = jnp.maximum(hc, HC_MIN_M)
    ice = pre.glacier_col > 0.0
    is_veg = jnp.where(ice, 0.0, is_veg_col)
    LAI = jnp.where(ice, 0.0, LAI)
    SAI = jnp.where(ice, 0.0, SAI)
    hbot = jnp.clip(jnp.where(jnp.isfinite(hbot_surf), hbot_surf, 0.0), 0.0, hc)
    plant_types = None
    if pre.types_monthly is not None:
        m = interp_monthly(pre.types_monthly, doy)             # (ncol, npft, 4)
        lai_p, sai_p, top_p, bot_p = jnp.moveaxis(
            jnp.where(jnp.isfinite(m), m, 0.0), -1, 0)
        veg_p = jnp.where(ice[:, None], 0.0, pre.lut_isveg)
        top_p = jnp.maximum(jnp.where(top_p > 0.0, top_p, pre.lut_hc), HC_MIN_M)
        plant_types = jnp.stack(
            [fracs if pre.types_frac is None else pre.types_frac, lai_p * veg_p,
             sai_p * veg_p, top_p, jnp.clip(bot_p, 0.0, top_p)], axis=-1)
    # Same bounds as build_canopy_params (glacier: dry == sat == ice albedo).
    dry_vis, dry_nir, sat_vis, sat_nir = (
        jnp.where(ice, g, b) for g, b in zip(
            (pre.glac_vis, pre.glac_nir, pre.glac_vis, pre.glac_nir),
            soil_albedo_bounds(pre.soil_color)))
    av = wet_soil_albedo(dry_vis, sat_vis, theta_top)
    an = wet_soil_albedo(dry_nir, sat_nir, theta_top)
    lp = CanopyLandParams(
        LAI=LAI, litter_LAI=litter * is_veg,
        hc=hc, fC4=fC4, FNonVeg=1.0 - is_veg,
        CI=full(CI_DEFAULT), kn=None,
        Vcmax25_C3_leaf=Vcmax25_C3, Vcmax25_C4_leaf=Vcmax25_C4,
        m_C3=full(M_C3) if pre.lut_slope is None else pre.lut_slope[dom_idx],
        m_C4=full(M_C4) if pre.lut_slope is None else pre.lut_slope[dom_idx],
        b0_C3=full(B0_C3) if pre.lut_slope is None else pre.lut_intercept[dom_idx],
        b0_C4=full(B0_C4) if pre.lut_slope is None else pre.lut_intercept[dom_idx],
        alf=full(ALF_DEFAULT), TgC=full(TGC_DEFAULT_C),
        ALB_VIS=av, ALB_NIR=an,
        emissivity=full(EMISS_VEG), rz0m=rz0m, rd=rd,
        ALB_VIS_DRY=dry_vis, ALB_VIS_SAT=sat_vis,
        ALB_NIR_DRY=dry_nir, ALB_NIR_SAT=sat_nir,
        SAI_dom=SAI, hbot_dom=hbot, pft_dom=dom_idx.astype(LAI.dtype),
        plant_types=plant_types,
        ice_sheet=None if plant_types is None else pre.glacier_col.astype(LAI.dtype),
        # None when not selected -> multilayer_land._get falls back to the
        # scalar MultiLayerLandConfig values (behaviour-preserving).
        root_depth=(None if pre.lut_root_depth is None
                    else pre.lut_root_depth[dom_idx]),
        theta_wp=(None if pre.lut_theta_wp is None
                  else pre.lut_theta_wp[dom_idx]),
        theta_fc=(None if pre.lut_theta_fc is None
                  else pre.lut_theta_fc[dom_idx]),
    )
    lp_filled = gap_fill_tree(lp, pre.bare_fb, pre.covered)
    if pre.soot_dust_monthly is not None:
        lp_filled = lp_filled._replace(
            soot_dust_deposition=interp_monthly(pre.soot_dust_monthly, doy))
    if pre.saturated_area_monthly is not None:
        lp_filled = lp_filled._replace(
            saturated_area=interp_monthly(pre.saturated_area_monthly, doy),
            topographic_slope_deg=pre.slope_deg)
    if pre.tile_type is not None:
        tiles = _tile_params(pre, theta_top, doy, year)
        lp_filled = lp_filled._replace(
            tiles=tiles, LAI=jnp.sum(tiles.share * tiles.params.LAI, axis=1),
            SAI_dom=jnp.sum(tiles.share * tiles.params.SAI_dom, axis=1))
    return lp_filled, lp_filled.LAI


def _update_seb(inputs, theta_top: jnp.ndarray, doy: jnp.ndarray, year: jnp.ndarray):
    """Return ``(LandSurfaceParams, lai_col)``: ``lai_col`` is the
    PFT-weighted column LAI driving the albedo blend, useful as a
    diagnostic in the scan body."""
    lai_monthly, soil_color, glacier_col, covered_jnp, pft_years, years_jnp, bare_fb, lut_fc4, glac_bb = inputs
    fracs = _cover_fracs_at_year(pft_years, years_jnp, year)       # (ncol, npft)
    # PFT-weighted surface parameters at this year (public provider API; the
    # CLM5 default table is data-independent, so XLA hoists it out of the loop).
    base_lp = PFTParamProvider.from_defaults(fracs)()
    # Fold the dominant-PFT C4 flag (from THIS year's cover) onto the SEB
    # params so the big-leaf FvCB path runs the right pathway; from_defaults
    # does not set fC4.
    fc4_col = lut_fc4[jnp.argmax(fracs, axis=-1)]                   # (ncol,)
    base_lp = base_lp._replace(fC4=fc4_col)
    lai_m = interp_monthly(lai_monthly, doy)                       # (ncol, npft)
    lai_col = jnp.sum(jnp.where(jnp.isfinite(lai_m), lai_m, 0.0) * fracs, axis=-1)
    soil_bg = soil_albedo_broadband(soil_color, theta_top)
    f_veg = 1.0 - jnp.exp(-0.5 * lai_col)
    alb = base_lp.albedo_veg * f_veg + soil_bg * (1.0 - f_veg)
    alb = jnp.where(glacier_col > 0.0, glac_bb, alb)
    lp = base_lp._replace(albedo_veg=alb)
    return gap_fill_tree(lp, bare_fb, covered_jnp), lai_col


def make_step_land_params_updater(gsd, surface_scheme, *, glacier_alb=None,
                                  pft_root_params=None, plant_types=False):
    """Build a JAX-pure ``(theta_top, doy, year) -> (land_params, lai_col)``
    closure for use inside a ``lax.scan`` time loop.

    ``glacier_alb`` is an optional ``(vis, nir)`` ice-surface albedo pair
    overriding the uncalibrated :data:`GLACIER_ALB_VIS`/:data:`GLACIER_ALB_NIR`;
    it MUST match whatever was passed to
    :func:`~legoesm.land.boundary_data.init_land_surface_data`, since this
    updater rebuilds the params every step and would otherwise silently revert
    the initial override.  ``None`` = the uncalibrated default (bit-identical to
    the pre-override behaviour).

    ``pft_root_params`` (optional dict of per-PFT length-17 tables, keys
    ``root_depth`` [m] / ``theta_wp`` / ``theta_fc`` [m3/m3]) fills the optional
    per-column root-zone fields at the (traced) dominant PFT.  Like
    ``glacier_alb`` it MUST match what was passed to ``init_land_surface_data``,
    since this updater rebuilds the params every step.

    ``plant_types`` (canopy schemes only) also fills ``CanopyLandParams.plant_types``.

    Splits :func:`~legoesm.land.boundary_data.surface_data_to_land_params` +
    :func:`~legoesm.land.boundary_data.fill_land_param_gaps` into a static
    precompute (soil_color, glacier / surfdata-covered masks, PFT lookups,
    bare-fallback templates — computed once during setup) and a JAX-pure per-step
    updater that ingests the inputs that change with time: ``theta_top``
    (top-layer wetness; varies with the soil state), ``doy`` (day-of-year,
    advances each step) and ``year`` (calendar year; drives transient cover).

    Inside the updater:
      - PFT cover is interpolated to the traced ``year`` (:func:`interp_annual`),
        so LAI weighting, the PFT-weighted parameters and the dominant PFT all
        follow transient land use.
      - LAI / canopy-height are picked from the monthly climatology via
        :func:`interp_monthly` at the traced ``doy``.
      - Soil-background albedo is recomputed from the precomputed soil colour
        and the traced ``theta_top``.
      - Glacier override (ice albedo + zero LAI) and surfdata-gap fill are
        applied with precomputed masks.

    Returns a function ``(theta_top, doy, year) -> (land_params, lai_col)``, a
    ``jax.tree_util.Partial`` whose leaves are its per-column tables, so that it
    can also be an argument of a compiled function:
    ``land_params`` has the same type as
    :func:`~legoesm.land.boundary_data.surface_data_to_land_params` for the
    given scheme; ``lai_col`` is the per-column LAI driving the albedo blend
    (dominant-PFT LAI for canopy, PFT-weighted column LAI for SEB), a handy
    diagnostic for the scan body.
    """
    from legoesm.land.canopy import CanopyConfig
    is_canopy = isinstance(surface_scheme, CanopyConfig)

    if is_canopy:
        pre = precompute_canopy_updater(gsd, glacier_alb=glacier_alb,
                                        pft_root_params=pft_root_params,
                                        plant_mixture=surface_scheme.plant_mixture,
                                        vcmax25_scale=surface_scheme.vcmax25_scale_per_pft,
                                        plant_types=plant_types,
                                        plant_constants=surface_scheme.plant_constants,
                                        n_plant_types=surface_scheme.n_plant_types)

        update = jax.tree_util.Partial(apply_canopy_updater, pre)
        update.canopy_updater_inputs = pre
        return update

    # Ice-surface albedo pair: the calibrated override when supplied, else the
    # uncalibrated module default.  Resolved ONCE here (static Python floats, so
    # they constant-fold into the traced updater — no retrace, no extra leaf).
    _glac_vis = GLACIER_ALB_VIS if glacier_alb is None else float(glacier_alb[0])
    _glac_nir = GLACIER_ALB_NIR if glacier_alb is None else float(glacier_alb[1])
    # SEB path consumes the BROADBAND integral of that pair (0.5/0.5 weights).
    _glac_bb = (GLACIER_ALBEDO_DEFAULT if glacier_alb is None
                else 0.5 * (_glac_vis + _glac_nir))

    # Inputs that don't change across steps (cast once to JAX).
    lai_monthly = jnp.asarray(gsd.lai_monthly)
    htop_monthly = jnp.asarray(gsd.htop_monthly)
    soil_color = jnp.asarray(np.asarray(gsd.soil_color))
    glacier_col = jnp.asarray(glacier_mask(gsd).astype(np.float64))
    covered_jnp = jnp.asarray(surfdata_covered(gsd))
    # Transient-cover slices + their calendar years (interpolated per step).
    pft_years = jnp.asarray(np.asarray(gsd.pft_frac))          # (nyear, ncol, npft)
    years_jnp = jnp.asarray(np.asarray(gsd.years, dtype=np.float64))  # (nyear,)
    ncol = int(pft_years.shape[1])

    # ---- SEB / slab path: PFT-weighted params + LAI -> albedo_veg blend ----
    bare_fb = bare_land_surface_params(ncol)
    # PFT->C4-flag lookup (0/1), indexed in-scan by the DOMINANT PFT of the
    # per-year cover so the big-leaf FvCB pathway tracks land-cover transitions
    # (the in-scan twin of surface_data_param_provider's fc4_col; a big leaf is
    # a single photosynthetic pathway). Traced, not host-materialised, so a
    # forest->C4-grass transition flips the pathway with the fracs.
    lut_fc4 = jnp.asarray(np.asarray(pft_lookup_arrays()["fc4"]))       # (npft,)

    return jax.tree_util.Partial(
        _update_seb, (lai_monthly, soil_color, glacier_col, covered_jnp, pft_years, years_jnp, bare_fb, lut_fc4, _glac_bb))
