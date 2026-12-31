"""Global CLM reference surface map → default plant + soil land parameters.

Reads a CLM (CESM) ``surfdata`` file — the community reference dataset — and maps
it onto the model grid:

* **PFT classification + spatial variation**: ``PCT_NAT_PFT`` (natural PFT %) +
  ``PCT_NATVEG`` / ``PCT_CROP`` → per-column fractions over the 17 CLM5 PFTs, fed
  to the existing :class:`~legoesm.land.param_providers.PFTParamProvider` so the
  vegetation parameters (albedo, z0, root depth, Vc_max, …) come from the CLM5 PFT
  table weighted by the real land-cover map.
* **Reference soil parameters**: ``PCT_SAND`` / ``PCT_CLAY`` (root-zone mean) →
  USDA texture (:mod:`legoesm.land.soil_texture`) → van-Genuchten curve →
  per-column wilting point / field capacity, which override the PFT-table
  ``theta_wp`` / ``theta_fc`` (those are soil, not vegetation, properties).

The full van-Genuchten retention parameters (``theta_sat``/``alpha_vg``/``n_vg``/
``K_sat``) are also returned per column for callers that thread a spatial soil
hydraulics field into the Richards solver (follow-up; the solver currently reads a
single ``MultiLayerLandConfig.hydraulics``).

Surfdata is a large NetCDF; fetch once with :func:`download_clm_surfdata` (cached).
"""
from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np

import equinox as eqx

from legoesm import constants
from legoesm.land.surface_params import (
    LandSurfaceParams, clm5_pft_table, CLM5_PFT_NAMES, PARAM_NAMES)
from legoesm.land import soil_texture

# Present-day CLM5 16-PFT surface dataset, 1.9x2.5 deg (CESM public inputdata).
_SURFDATA_URL = (
    "https://svn-ccsm-inputdata.cgd.ucar.edu/trunk/inputdata/lnd/clm2/"
    "surfdata_map/surfdata_1.9x2.5_16pfts_CMIP6_simyr2000_c170706.nc")
_N_PFT = len(CLM5_PFT_NAMES)            # 17
_ROOTZONE_LAYERS = 5                    # top ~5 CLM soil layers ≈ root zone
_I_CROP_C3 = CLM5_PFT_NAMES.index("crop_c3")
# --- Differentiably-calibrated DEFAULT per-PFT land parameters (PR: land-tuning) ---
# Tuned against ERA5 (skin temperature + forecast albedo) with end-to-end gradients
# under PHYSICAL per-PFT bounds (scripts/run/train_land_params_era5.py), so every
# value is realistic: forests dark (~0.14), bare/desert bright (~0.38), grass/crop
# mid; rooting depth forests deep / grass shallow.  CLM5 PFT order (17).
# Reduces the global ERA5 land T bias +3.1 -> +1.8 K (RMSE 4.4 -> 3.0).  CAVEAT:
# tuned to OFFLINE monthly ERA5 forcing; re-tune with a coupled diurnal cycle for a
# fully coupled run.  Set CLMSurfaceParamProvider(tuned=False) for the raw CLM5 table.
# 2026-08 DUAL-TARGET recalibration (ERA5 latent heat + skin T, MONTHLY-bias-first
# objective; scripts/run/train_land_params_era5.py, 400 it, full monthly forcing):
# monthly skin-T bias 3.46 -> 1.70 K, monthly LE bias 7.08 -> 3.15 W/m2; annual
# per-cell (all 5551 land cells): skin-T bias +3.33 -> +1.61 K, LE -5.9 -> -1.3.
# root_depth is NOT slab-trainable (no gradient path: slab stress is beta(W/W_max))
# -> kept from the earlier bake.  See docs/land/land_dual_target_calibration_runbook.md.
_TUNED_PFT_ALBEDO = (0.3902, 0.1391, 0.1390, 0.1592, 0.1592, 0.1595, 0.1696, 0.1700,
                     0.1700, 0.2184, 0.2191, 0.2191, 0.2280, 0.2394, 0.2482, 0.2548, 0.2359)
_TUNED_PFT_EMISSIVITY = (0.9869, 0.9885, 0.9863, 0.9889, 0.9888, 0.9888, 0.9888, 0.9880,
                         0.9851, 0.9888, 0.9888, 0.9889, 0.9792, 0.9821, 0.9889, 0.9875, 0.9806)
_TUNED_PFT_ROOT_DEPTH = (0.10, 2.00, 1.50, 1.50, 1.50, 1.80, 1.50, 1.50, 1.20,
                         0.80, 0.80, 0.80, 0.50, 0.50, 0.50, 0.50, 0.50)
_TUNED_PFT_WMAX = (282.1, 308.3, 301.5, 274.4, 312.2, 310.8, 310.7, 309.5, 249.5,
                   311.7, 306.8, 290.3, 240.3, 302.6, 311.4, 310.3, 306.1)
# tuned snow/ice + bulk parameters (config-level; applied on the CLM default path).
TUNED_GLACIER_ALBEDO = 0.7318     # snow-free ice-sheet base albedo
TUNED_SNOW_ALBEDO_MAX = 0.8388    # LandAlbedoConfig.alpha_snow_max
TUNED_CH = 0.004575              # LandConfig.Ch_land / Cd_land bulk transfer

# --- MULTILAYER (8-layer Richards) default per-PFT + snow/ice parameters ----------
# Calibrated against 24-hour ERA5 with the coupled diurnal surface (MOST exchange ->
# roughness z0 trainable) and the PER-CELL TEXTURE soil thermal model (k_solid/C_solid
# from sand/clay x a per-PFT scale -> seasonal cycle); plus albedo/emissivity/root and
# the PLANT btran water-stress thresholds theta_wp/theta_fc (distinct from the soil
# van-Genuchten retention).  Full-grid: RMSE 3.13 K, bias +0.44, seasonal-amp RMS 4.05.
# Selected via CLMSurfaceParamProvider(variant="multilayer"); slab unchanged.  (17 PFTs.)
# 2026-07 recalibration (v4): 24-h ERA5, MINI-BATCH SGD over the FULL global land grid
# (~5.4k cells), 80/20 train/test split, corrected albedo physics (Niu-Yang tanh snow
# cover + trainable snow albedo + CLM dry-soil brightening) AND the per-cell CLM
# soil-COLOUR bare-soil albedo (bright deserts).  HELD-OUT (1087 never-trained cells):
# skin-T RMSE 2.63 -> 2.26 K, bias +0.53 -> +0.30 K; albedo RMSE 0.110 -> 0.104, bias
# +0.011 -> +0.006.  Regional albedo bias vs the first tune: Antarctica -0.146 -> -0.061,
# NH>55 -0.060 -> +0.019, Sahara -0.066 -> -0.007 (soil colour), Tibet -0.088 -> -0.106
# (worse: the correct dark Tibetan soil now shows through the sub-grid-snow deficit).
# (pft_ch is inert under MOST -> kept from the constant-Ch bake.)
# 2026-07 recalibration (v5): re-tuned WITH the field-capacity gravity-drainage limiter
# on (RichardsConfig.fc_drain_saturation=0.5, #862), warm-started from the v4 tune via the
# new --init-json path (#891) — the correct "beat the current best" baseline (from the
# baked prior the offline loss is flat).  Full-grid controlled eval (era5_hourly, limiter
# on): global skin-T bias +0.682 -> +0.589 K, N-America JJA +1.365 -> +1.188, Sahara
# +2.072 -> +1.877, T-RMSE 2.478 -> 2.470; cost albedo RMSE +0.0026 (the optimizer's
# endorsed trade-off).  Soil moisture unchanged (structural, not param-tunable).  smscale +
# elevation-band params left at v4 defaults (worth only +0.001 K, not baked here).
# 2026-08 recalibration (v6, DUAL TARGET): ERA5 latent heat + skin T + soil moisture,
# MONTHLY-bias-first objective (train_multilayer_land_era5.py, mini-batch full grid,
# 900 it, warm-started from v5; docs/land/land_dual_target_calibration_runbook.md).
# Farquhar stomata ON -> Vc_max25/g1/LCMA calibrated for the first time (new
# _TUNED_PFT_{VCMAX,G1,LCMA}_MULTILAYER below).  Full-grid annual per-cell:
# skin-T bias +1.74 -> +0.36 K (RMSE 2.26 -> 1.53), albedo -0.047 -> -0.004,
# LE -12.4 -> -0.3 W/m2; monthly-mean biases T 0.38 K / LE 1.0 W/m2.  HELD-OUT
# (1110 never-trained cells): skin-T RMSE 2.53 -> 2.05 K, bias +1.61 -> +0.34 K.
_TUNED_PFT_ALBEDO_MULTILAYER = (0.3000, 0.1180, 0.1163, 0.0973, 0.1177, 0.1528, 0.1610, 0.1700, 0.1700, 0.2127, 0.2529, 0.1804, 0.1964, 0.1777, 0.1828, 0.1583, 0.1727)
_TUNED_PFT_EMISSIVITY_MULTILAYER = (0.9838, 0.9550, 0.9498, 0.9444, 0.9518, 0.9747, 0.9651, 0.9656, 0.9588, 0.9856, 0.9860, 0.9619, 0.9636, 0.9591, 0.9668, 0.9592, 0.9616)
_TUNED_PFT_ROOT_DEPTH_MULTILAYER = (0.082, 1.628, 1.094, 0.923, 1.331, 1.784, 1.484, 1.299, 0.797, 0.721, 0.515, 0.484, 0.362, 0.398, 0.410, 0.360, 0.415)  # const-ok: baked per-PFT root-depth calibration table (v5 multilayer tuning, #892), not a physical constant — same class as the annotated-by-budget _TUNED_PFT_*_MULTILAYER siblings above

# --- Biophysics LMIP calibration (two-leaf canopy) -------------------------
# Source: templates/land/biophysics/lmip_biophys_2deg.yaml — the as-run values
# of the 10-year, 2-degree offline CRU-JRA configuration.
#
# PROVENANCE, STATED HONESTLY. That template RUNS the two-leaf canopy, but these
# parameter values were FITTED under SimpleSEB, and the template says so: it
# calls the root tables "the TEST half, NOT a known-good default ... the pairing
# is a hypothesis. Run against the scalar-default baseline before adopting", and
# notes the albedo terms have "not been re-validated" with the canopy. They are
# adopted here as a deliberate choice, not because the pairing is established.
# Any run using them is an ARM to be scored against the same run with the
# defaults — not a calibrated baseline.
# CLM5 PFT order, 17 entries. root depth [m]; theta_wp / theta_fc [m3/m3].
BIOPHYS_LMIP_N_LAYERS = 10        # [-] soil layers in the LMIP calibration
BIOPHYS_LMIP_SOIL_DEPTH_M = 3.0   # [m] total soil column depth
BIOPHYS_LMIP_SOIL_GROWTH = 2.0    # [-] layer-thickness growth ratio
_BIOPHYS_LMIP_PFT_ROOT_DEPTH_M = (
    0.088, 1.706, 1.469, 1.414, 1.631, 1.675, 1.527, 1.408, 1.088,
    0.716, 0.622, 0.723, 0.457, 0.507, 0.504, 0.488, 0.477)  # const-ok: baked per-PFT calibration table (LMIP biophysics 2-deg), not a physical constant
_BIOPHYS_LMIP_PFT_THETA_WP = (
    0.0846, 0.0915, 0.0942, 0.0907, 0.1154, 0.0988, 0.1162, 0.1062, 0.1035,
    0.0988, 0.0838, 0.0839, 0.0865, 0.0874, 0.0869, 0.0822, 0.0988)  # const-ok: baked per-PFT calibration table (LMIP biophysics 2-deg)
_BIOPHYS_LMIP_PFT_THETA_FC = (
    0.1706, 0.2249, 0.2351, 0.2253, 0.2890, 0.2492, 0.2918, 0.2676, 0.2599,
    0.2635, 0.1995, 0.2045, 0.2164, 0.2171, 0.2193, 0.2123, 0.2469)  # const-ok: baked per-PFT calibration table (LMIP biophysics 2-deg)

# Scalar snow / soil albedo settings of the SAME calibration. These are
# LandAlbedoConfig field values; the offline LMIP consumes them through
# ``lmip_config`` (physics.albedo), and the coupled path applies them in
# ``land.config.apply_biophysics_lmip_two_leaf``.
_BIOPHYS_LMIP_SNOW_ALBEDO_MAX = 0.8077    # [-] fresh-snow albedo
_BIOPHYS_LMIP_SNOW_ALBEDO_MIN = 0.5207    # [-] aged-snow albedo
_BIOPHYS_LMIP_SNOW_DCRIT = 15.4229        # [kg/m2] Niu-Yang half-cover SWE
_BIOPHYS_LMIP_SNOW_TAU_S = 317424.96      # [s] snow-age decay (3.674 days)
_BIOPHYS_LMIP_SOIL_DRY_BOOST = 0.1458     # [-] dry-soil brightening
_BIOPHYS_LMIP_GLACIER_ALBEDO = (0.8178, 0.6178)   # [-] (visible, near-infrared)


def biophysics_lmip_pft_root_params() -> dict:
    """Per-PFT root / soil-moisture tables of the biophysics LMIP calibration.

    Shape and ordering match every other ``pft_root_params`` consumer
    (``build_canopy_land_params``, ``make_step_land_params_updater``): length-17
    CLM5 order, applied at the column's DOMINANT PFT.
    """
    return {
        "root_depth": _BIOPHYS_LMIP_PFT_ROOT_DEPTH_M,
        "theta_wp": _BIOPHYS_LMIP_PFT_THETA_WP,
        "theta_fc": _BIOPHYS_LMIP_PFT_THETA_FC,
    }


def biophysics_lmip_glacier_albedo() -> tuple:
    """(visible, near-infrared) ice albedo of the same calibration.

    Passed to the canopy parameter builder as ``glacier_alb``; without it the
    builder takes its 0.70 / 0.50 default and the calibrated pair is inert.
    """
    return _BIOPHYS_LMIP_GLACIER_ALBEDO


def biophysics_lmip_albedo_scalars() -> dict:
    """``LandAlbedoConfig`` scalar fields of the biophysics LMIP calibration.

    SCALARS ONLY, deliberately: the coupled ``land_albedo`` also carries the
    per-column ``snow_cover_scale`` map built from the surfdata, and replacing
    the whole object would throw that away.
    """
    return {
        "alpha_snow_max": _BIOPHYS_LMIP_SNOW_ALBEDO_MAX,
        "alpha_snow_min": _BIOPHYS_LMIP_SNOW_ALBEDO_MIN,
        "snow_depth_crit": _BIOPHYS_LMIP_SNOW_DCRIT,
        "tau_snow_decay": _BIOPHYS_LMIP_SNOW_TAU_S,
        "soil_dry_albedo_boost": _BIOPHYS_LMIP_SOIL_DRY_BOOST,
    }

# per-PFT roughness length z0 [m] (drives the MOST surface exchange -> tall forests
# rough ~1-2 m, grass/crop/bare smooth ~0.02-0.23 m).  Calibrated under MOST (the
# coupled diurnal-surface default); the constant-bulk fallback ignores it.
_TUNED_PFT_Z0_MULTILAYER = (0.0068, 1.7353, 1.5921, 2.3923, 2.4027, 2.3483, 2.5256, 2.0208, 1.4078, 0.0356, 0.8637, 0.4465, 0.2691, 0.1163, 0.2214, 0.2465, 0.2512)
# per-PFT bulk heat/moisture exchange coefficient [-] (constant-bulk fallback only;
# inert under the MOST default -> retained from the constant-Ch calibration).
_TUNED_PFT_CH_MULTILAYER = (0.003113, 0.005482, 0.004555, 0.005126, 0.005625, 0.005629, 0.005195, 0.005527, 0.004722, 0.002040, 0.005474, 0.004351, 0.005020, 0.004351, 0.005545, 0.004121, 0.003000)
# per-PFT calibration SCALE on the per-cell texture-derived soil thermal properties
# (k_solid / C_solid from sand/clay, Oleson 2013): the per-cell texture sets the
# spatial pattern, the per-PFT scale sets the magnitude.  k_scale ~0.2-0.5 brings the
# physical mineral k (3-9 W/m/K) down to the effective seasonal-cycle value.
_TUNED_PFT_KSCALE_MULTILAYER = (0.1338, 0.1378, 0.4166, 0.1523, 0.1881, 0.2112, 0.2616, 0.2351, 0.2632, 0.1243, 0.1223, 0.1837, 0.2135, 0.1252, 0.1219, 0.1646, 0.1576)
_TUNED_PFT_CSCALE_MULTILAYER = (0.4493, 0.5304, 0.9211, 0.5682, 0.4415, 0.5262, 1.0321, 0.6093, 0.6897, 0.4377, 0.3542, 0.5986, 0.6230, 0.3541, 0.6070, 0.5184, 0.5026)
# per-PFT PLANT btran water-stress thresholds (wilting / field capacity) [m3/m3]
_TUNED_PFT_WP_MULTILAYER = (0.0670, 0.0666, 0.0700, 0.0674, 0.1160, 0.0599, 0.0653, 0.0745, 0.0738, 0.0749, 0.0593, 0.0673, 0.0598, 0.0596, 0.0574, 0.0608, 0.0776)
_TUNED_PFT_FC_MULTILAYER = (0.1257, 0.1442, 0.1584, 0.1489, 0.2928, 0.1195, 0.1425, 0.1754, 0.1707, 0.1886, 0.1162, 0.1481, 0.1220, 0.1204, 0.1125, 0.1315, 0.1818)
TUNED_GLACIER_ALBEDO_MULTILAYER = 0.7789    # snow-free ice-sheet base (raised: ERA5 ~0.85)
TUNED_SNOW_ALBEDO_MAX_MULTILAYER = 0.8362
# aged-snow albedo floor, tanh snow-cover SWE half-scale [kg/m2], snow-albedo age
# e-folding [days], and the CLM dry-soil albedo brightening (deserts) — the snow/soil
# albedo processes the v3 recalibration made trainable to close the high-lat / ice-sheet
# / desert albedo bias.  snow_dcrit is now the Niu-Yang tanh half-cover scale (NOT the
# old linear full-cover depth).
TUNED_SNOW_ALBEDO_MIN_MULTILAYER = 0.7097
TUNED_SNOW_DCRIT_MULTILAYER = 18.3243       # kg/m2 for full snow cover       # kg/m2 for full snow cover
TUNED_SNOW_TAU_DAYS_MULTILAYER = 11.6391   # snow-albedo age e-folding [days]   # snow-albedo age e-folding [days]
TUNED_SOIL_DRY_BOOST_MULTILAYER = 0.1553   # CLM dry-soil albedo brightening   # CLM dry-soil albedo brightening
# scale on the per-cell CLM soil-COLOUR bare-soil albedo (~1 -> the raw MODIS-calibrated
# soil colour is right; gives the model CLM's bright-desert skill).
TUNED_SOIL_ALB_SCALE_MULTILAYER = 1.4017
# deep-ice thermal-inertia boost on glacier cells (on top of pure-ice C=rho_ice*c_pi):
# parameterises the large thermal mass of a deep ice sheet that the finite 3 m soil
# column under-represents -> damps the polar seasonal over-amplitude.  Calibrated:
# fixes the Antarctica seasonal-amplitude bias +2.62 -> -0.02 K.
TUNED_GLACIER_CBOOST_MULTILAYER = 3.4524
# --- ice sheets as snow and firn (Jordan 1991, as CLM5): :func:`firn_glacier_thermal` ---
_GLACIER_PORE_WATER = 0.28      # [m3/m3] frozen water our glacier columns hold (0.25 to 0.30)
_GLACIER_COLD_K = 240.0         # [K] all pore water but the residual film is ice
# --- organic matter in the soil (CLM5 SoilStateInitTimeConstMod.F90) ---
_ROCK_PORES = 0.02              # [m3/m3] of bedrock, dry: small, above soil_hydraulics.ICE_FREE_PORES_MIN
_ORGANIC_PEAT_KG_M3 = 130.0     # [kg/m3] density at which the soil is all peat (organic_max)
# lower edges [m] of the ten surface-file levels of PCT_SAND, PCT_CLAY, ORGANIC (zisoifl)
_SURFDATA_LEVEL_BOTTOM_M = (0.0175, 0.0451, 0.0906, 0.1655, 0.2891, 0.4929, 0.8289, 1.3828, 2.2961, 3.4331)
# Water in organic soil, value at the surface, its change down to the depth where peat is sapric, and its bound there.
_SAPRIC_DEPTH_M = 0.5
_PEAT_THETA_SAT = (0.93, -0.1, 0.83)          # [m3/m3], at least
_PEAT_B_CH = (2.7, 9.3, 12.0)                 # [-], at most
_PEAT_SUCTION_SAT_M = (0.0103, -0.0002, 0.0101)   # [m], at most: CLM5's own min(10.3 - 0.2 z / 0.5, 10.1)
_PEAT_K_SAT_M_S = (2.8e-4, -2.799e-4)         # [m/s], at least the minerals'
_PERCOLATION_THRESHOLD, _PERCOLATION_EXPONENT = 0.5, 0.139   # organic share above which its pores connect
# scalar fallback Ch (PFT mean) for the rare no-grid path where the per-cell map
# (clm_multilayer_ch) cannot be built; the per-cell value is used when a grid exists.
TUNED_CH_MULTILAYER = float(np.mean(_TUNED_PFT_CH_MULTILAYER))
# Farquhar canopy conductance (v6 dual-target LE calibration): EFFECTIVE-conductance
# values fitted to monthly ERA5 latent heat under the offline fixed-humidity scheme —
# g1 ~10 is ~2x the Medlyn physiological envelope (part monthly-VPD convexity, part
# conductance absorbing aerodynamic/humidity error; GLM review 2026-08-18).  Do NOT
# reuse as photosynthetic capacity in the carbon cycle, and do NOT enable coupled
# without a controlled A/B (#741 over-transpiration, predicted worse here).  Coupled
# consumption is TRIPLE-gated: stomata.enabled AND carbon.scheme=="differland" AND a
# prescribed carbon state, none of which AMIP sets by default.  Index 0 = bare soil.
_TUNED_PFT_VCMAX_MULTILAYER = (0.00, 77.59, 57.59, 71.93, 52.12, 71.03, 42.98, 73.50, 62.42, 47.42, 67.29, 55.74, 63.28, 67.13, 28.99, 72.05, 58.87)
_TUNED_PFT_G1_MULTILAYER = (1.000, 10.657, 8.395, 10.587, 9.276, 10.161, 9.896, 11.037, 10.713, 5.599, 10.608, 9.307, 8.592, 8.653, 6.095, 9.895, 7.483)
_TUNED_PFT_LCMA_MULTILAYER = (60.92, 88.43, 83.77, 85.68, 53.69, 59.19, 60.97, 67.12, 62.24, 33.43, 52.47, 70.27, 46.52, 52.60, 38.34, 53.64, 46.91)
# Per-PFT snow-cover masking scale (v7, canopy snow burial): forests hide ground
# snow (<1), open tundra/shrub/crop whitens faster than the global snow_depth_crit
# implies (>1); consumed as LandAlbedoConfig.snow_cover_scale (PFT-weighted per
# cell).  Closed the NH>55 mean albedo bias (-0.028 -> +0.003).
TUNED_PFT_SNOWMASK_MULTILAYER = (0.922, 0.885, 0.988, 1.027, 0.988, 0.998, 1.009, 0.979, 1.025, 1.087, 1.120, 1.048, 1.042, 0.990, 1.063, 0.993, 1.112)
# btran needs theta_fc > theta_wp per PFT; PFT-weighting (a convex combination) then
# preserves the ordering for every mixed cell, so the stress range never inverts.
assert all(fc > wp for wp, fc in zip(_TUNED_PFT_WP_MULTILAYER, _TUNED_PFT_FC_MULTILAYER)), \
    "multilayer plant theta_fc must exceed theta_wp for every PFT"
# every baked per-PFT tuple must have exactly _N_PFT entries (a wrong-length paste is
# the bake's main footgun -> a load-time tripwire instead of a deep matmul error).
assert all(len(t) == _N_PFT for t in (
    _TUNED_PFT_ALBEDO_MULTILAYER, _TUNED_PFT_EMISSIVITY_MULTILAYER,
    _TUNED_PFT_ROOT_DEPTH_MULTILAYER, _TUNED_PFT_Z0_MULTILAYER, _TUNED_PFT_CH_MULTILAYER,
    _TUNED_PFT_KSCALE_MULTILAYER, _TUNED_PFT_CSCALE_MULTILAYER,
    _TUNED_PFT_WP_MULTILAYER, _TUNED_PFT_FC_MULTILAYER,
    _TUNED_PFT_VCMAX_MULTILAYER, _TUNED_PFT_G1_MULTILAYER,
    _TUNED_PFT_LCMA_MULTILAYER, TUNED_PFT_SNOWMASK_MULTILAYER)), \
    f"every _TUNED_PFT_*_MULTILAYER tuple must have {_N_PFT} entries"

# Per-variant lookup: snow-free per-PFT (albedo, emissivity, root_depth) columns +
# glacier ice base albedo.  The slab W_max is reused for both (W_max is the bucket
# store of the 1-layer slab; the Richards multilayer ignores it -> it gets no
# gradient in the multilayer calibration, so there is nothing distinct to bake).
_VARIANT_TUNED = {
    "slab": (_TUNED_PFT_ALBEDO, _TUNED_PFT_EMISSIVITY, _TUNED_PFT_ROOT_DEPTH,
             TUNED_GLACIER_ALBEDO),
    "multilayer": (_TUNED_PFT_ALBEDO_MULTILAYER, _TUNED_PFT_EMISSIVITY_MULTILAYER,
                   _TUNED_PFT_ROOT_DEPTH_MULTILAYER, TUNED_GLACIER_ALBEDO_MULTILAYER),
}

# Snow-free albedo of glacier / ice-sheet ice used as the snow-free BASE over
# glacier cells so ice sheets stay bright when summer snow melts (snow feedback
# layers on top) instead of exposing dark bare soil — the "Greenland problem".
_GLACIER_ALBEDO = TUNED_GLACIER_ALBEDO


def _surfdata_candidates(cache: str) -> list[str]:
    """Ordered local paths to probe for the CLM surfdata before any network I/O.

    ``cache`` (node-local /tmp by default) first, then the ``LEGOESM_CLM_SURFDATA``
    env override, then shared-filesystem ``data/clm/surfdata_*.nc`` under the repo
    root and the CWD.  A fresh compute node has an empty /tmp, and worktrees do
    not carry the (gitignored) ``data/`` tree — without these probes every such
    run fell through to the UCAR SVN download, which currently dies with an SSL
    hostname-mismatch and killed whole SLURM jobs at startup (#869/#847 probes).
    """
    import glob
    cands = [cache, os.environ.get("LEGOESM_CLM_SURFDATA", "")]
    repo_root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), *[os.pardir] * 4))
    for base in (repo_root, os.getcwd()):
        # sorted() -> deterministic pick if several surfdata files coexist
        cands.extend(sorted(glob.glob(os.path.join(base, "data", "clm",
                                                   "surfdata_*.nc"))))
    return [c for c in cands if c]


def download_clm_surfdata(cache: str = "/tmp/clm_surfdata.nc") -> str:
    """Return a local CLM surfdata path, downloading to ``cache`` as a last resort.

    Probes local/shared-filesystem candidates first (see
    :func:`_surfdata_candidates`); only if none exists is the UCAR SVN download
    attempted.  A download failure raises an actionable error instead of a bare
    urllib traceback.
    """
    for cand in _surfdata_candidates(cache):
        if os.path.exists(cand):
            return cand
    import urllib.request
    try:
        urllib.request.urlretrieve(_SURFDATA_URL, cache)
    except Exception as exc:
        raise RuntimeError(
            f"CLM surfdata not found locally and the download failed ({exc!r}).\n"
            f"Tried: {_surfdata_candidates(cache)}\n"
            f"URL: {_SURFDATA_URL}\n"
            "Fix: pass --clm-surfdata-path (run scripts), set LEGOESM_CLM_SURFDATA "
            "to an existing surfdata NetCDF, or place one under <repo>/data/clm/."
        ) from exc
    return cache


def _nearest_regrid(src_lat, src_lon, field, tgt_lat_deg, tgt_lon_deg):
    """Nearest-neighbour regrid ``field[...,nlat,nlon]`` (last two axes on the
    source grid) to target columns (1-D tgt_lat/lon in degrees)."""
    src_lat = np.asarray(src_lat); src_lon = np.asarray(src_lon) % 360.0
    tlat = np.asarray(tgt_lat_deg); tlon = np.asarray(tgt_lon_deg) % 360.0
    jlat = np.abs(src_lat[None, :] - tlat[:, None]).argmin(axis=1)
    # Longitude is periodic: use the modular (great-circle-in-lon) distance so a
    # target near the 0/360 seam picks the true nearest source cell across the
    # wrap rather than a within-hemisphere cell up to one grid spacing farther.
    dlon = np.abs(src_lon[None, :] - tlon[:, None])
    dlon = np.minimum(dlon, 360.0 - dlon)
    jlon = dlon.argmin(axis=1)
    return np.asarray(field)[..., jlat, jlon]      # (..., ncol)


# --- CLM soil-colour broadband albedo (Oleson et al. 2013, CLM Tech Note, Table 3.3) ---
# 20 soil-colour classes.  CLM sets the soil colour so the resulting soil albedo matches
# the SATELLITE-OBSERVED (MODIS) albedo, which is why real CLM nails bright deserts.  We
# adopt the same per-cell SATURATED broadband albedo as the model's bare-soil base (the
# spatial pattern); the wet<->dry range is added on top by the moisture-dependent
# dry-soil brightening.  Broadband = 0.5*(visible + near-infrared).
_SOIL_ALBSAT_VIS = np.array([.25,.23,.21,.20,.19,.18,.17,.16,.15,.14,.13,.12,.11,.10,.09,.08,.07,.06,.05,.04])
_SOIL_ALBSAT_NIR = np.array([.50,.46,.42,.40,.38,.36,.34,.32,.30,.28,.26,.24,.22,.20,.18,.16,.14,.12,.10,.08])
_SOIL_ALB_SAT = 0.5 * (_SOIL_ALBSAT_VIS + _SOIL_ALBSAT_NIR)   # per class (index 0..19)


def soil_color_albedo(color_class):
    """Per-cell snow-free bare-soil broadband albedo from the CLM soil-colour class
    (1..20) — the spatially-varying 'dark forest soil vs bright desert soil' pattern that
    a single per-PFT bare-soil albedo cannot represent.  Returns the SATURATED value; the
    dynamic dry brightening is applied separately (see surface_albedo.dry_soil_brightening)."""
    idx = np.clip(np.asarray(color_class).astype(int), 1, 20) - 1  # coeff-ok: CLM soil-colour classes are 1..20 (table-size index clamp)
    return _SOIL_ALB_SAT[idx]


def load_clm_surface(path, tgt_lat_deg, tgt_lon_deg, *, vg_air_entry_m) -> dict:
    """Map a CLM surfdata file to the target columns.

    Parameters
    ----------
    path : str — CLM surfdata NetCDF (see :func:`download_clm_surfdata`), or an
        already-open ``xarray.Dataset`` with the same variables.
    tgt_lat_deg, tgt_lon_deg : 1-D arrays — target column centres [deg].
    vg_air_entry_m : float — the run's van Genuchten air-entry head [m] (<= 0; 0 =
        classic curve), for the soil wilting point / field capacity.  No default.

    Returns
    -------
    dict with ``pft_fractions`` (ncol, 17), ``theta_wp`` / ``theta_fc`` (ncol,),
    ``texture_index`` (ncol,), the per-column VG arrays
    (``theta_sat``/``alpha_vg``/``n_vg``/``K_sat``/``theta_r``), and ``lai`` (ncol,)
    — the prescribed per-cell LAI climatology (or ``None`` if the surfdata lacks
    ``MONTHLY_LAI``/``PCT_CFT``).
    """
    import xarray as xr
    ds = path if isinstance(path, xr.Dataset) else xr.open_dataset(path)
    slat = ds["LATIXY"].values[:, 0] if "LATIXY" in ds else ds["lsmlat"].values
    slon = ds["LONGXY"].values[0, :] if "LONGXY" in ds else ds["lsmlon"].values

    pct_nat = ds["PCT_NAT_PFT"].values            # (n_natpft, nlat, nlon), % of natveg
    pct_natveg = ds["PCT_NATVEG"].values          # (nlat, nlon), % of gridcell
    pct_crop = ds["PCT_CROP"].values              # (nlat, nlon), % of gridcell
    pct_glacier = ds["PCT_GLACIER"].values        # (nlat, nlon), % of gridcell (ice sheet)
    n_nat = pct_nat.shape[0]
    # --- Spatial LAI climatology (REUSE the canonical CLM5 crop-split reader) ---
    # The two-leaf canopy needs a per-cell LAI; rather than re-read MONTHLY_LAI and
    # PFT-weight with a bespoke (crop_c3-only) cover map, reuse the ONE canonical
    # PCT_CFT-aware 17-PFT weight reconstruction shared with read_clm5_cover_veg
    # (surface_data.sources.clm5_surfdata) so crop cells get the correct c3/c4 split.
    # The per-cell LAI is the grid-cell-mean over that 17-PFT cover of the annual-mean
    # per-PFT MONTHLY_LAI; bare/lake/glacier cover carries LAI~0 so barren cells end
    # up ~0 (no spurious over-shading canopy).  Gated on MONTHLY_LAI + PCT_CFT being
    # present: a minimal/synthetic surfdata lacking them yields None -> the canopy
    # falls back to its scalar default.  Weighting on the native grid then
    # nearest-regridding the scalar is identical to per-PFT-regrid-then-weight.
    # Canonical PCT_CFT-aware 17-PFT cover (shared with read_clm5_cover_veg), used
    # for BOTH the per-cell parameter weighting (fr, below) and the LAI so crop cells
    # get a CONSISTENT c3/c4 split.  None when the surfdata lacks PCT_CFT (minimal /
    # synthetic files) -> fr falls back to the crop_c3-only cover and LAI to None
    # (canopy scalar default).
    pft_frac_pct = None
    if "PCT_CFT" in ds:
        from legoesm.land.surface_data.sources.clm5_surfdata import (
            reconstruct_clm5_pft_frac)
        pft_frac_pct = reconstruct_clm5_pft_frac(   # (n_pft, nlat, nlon) % of gridcell
            pct_natveg, pct_crop, pct_nat, ds["PCT_CFT"].values)
    lai_native = None
    if "MONTHLY_LAI" in ds and pft_frac_pct is not None:
        lai_annual = np.asarray(
            ds["MONTHLY_LAI"].values, dtype=np.float64).mean(axis=0)  # (n_pft, nlat, nlon)
        if lai_annual.shape[0] != _N_PFT:
            raise ValueError(
                f"MONTHLY_LAI has {lai_annual.shape[0]} PFTs, expected {_N_PFT} "
                "(CLM5 17-PFT ordering aligned with the reconstructed cover).")
        lai_native = np.sum(
            (pft_frac_pct / 100.0) * lai_annual, axis=0)   # (nlat, nlon) grid-cell mean
    # root-zone mean sand/clay (top layers)
    sand = ds["PCT_SAND"].values[:_ROOTZONE_LAYERS].mean(0)   # (nlat, nlon)
    clay = ds["PCT_CLAY"].values[:_ROOTZONE_LAYERS].mean(0)
    organic = ds["ORGANIC"].values if "ORGANIC" in ds.variables else None   # (level, nlat, nlon) kg/m3
    soil_color = ds["SOIL_COLOR"].values if "SOIL_COLOR" in ds.variables else None
    # Sub-grid elevation std [m] (drives the elevation-band snow scheme); zero
    # (flat) when the surfdata predates STD_ELEV, e.g. a synthetic test map.
    std_elev = ds["STD_ELEV"].values if "STD_ELEV" in ds.variables else None
    bedrock_depth = ds["zbedrock"].values if "zbedrock" in ds.variables else None      # [m]

    # regrid to target columns
    pct_nat_c = _nearest_regrid(slat, slon, pct_nat, tgt_lat_deg, tgt_lon_deg)  # (n_nat, ncol)
    natveg_c = _nearest_regrid(slat, slon, pct_natveg, tgt_lat_deg, tgt_lon_deg)
    crop_c = _nearest_regrid(slat, slon, pct_crop, tgt_lat_deg, tgt_lon_deg)
    glac_c = _nearest_regrid(slat, slon, pct_glacier, tgt_lat_deg, tgt_lon_deg)
    sand_c = _nearest_regrid(slat, slon, sand, tgt_lat_deg, tgt_lon_deg)
    clay_c = _nearest_regrid(slat, slon, clay, tgt_lat_deg, tgt_lon_deg)
    lai_c = (_nearest_regrid(slat, slon, lai_native, tgt_lat_deg, tgt_lon_deg)
             if lai_native is not None else None)              # (ncol,) or None
    pft_frac_pct_c = (
        _nearest_regrid(slat, slon, pft_frac_pct, tgt_lat_deg, tgt_lon_deg)  # (17, ncol) %
        if pft_frac_pct is not None else None)
    ncol = natveg_c.shape[0]
    # per-cell CLM soil-colour bare-soil albedo (fallback to a mid class if the surfdata
    # predates SOIL_COLOR, e.g. a synthetic test map).
    soil_alb_c = (soil_color_albedo(_nearest_regrid(slat, slon, soil_color,
                                                    tgt_lat_deg, tgt_lon_deg))
                  if soil_color is not None else np.full(ncol, float(_SOIL_ALB_SAT[14])))
    std_elev_c = (_nearest_regrid(slat, slon, std_elev, tgt_lat_deg, tgt_lon_deg)
                  if std_elev is not None else np.zeros(ncol))

    # PFT fractions over the 17 CLM5 classes.  With PCT_CFT present, reuse the ONE
    # canonical crop-split cover (so the per-cell params and the LAI weight by the
    # SAME 17-PFT split, incl. crop_c3/crop_c4); else fall back to the crop_c3-only
    # cover for surfdata lacking PCT_CFT.
    if pft_frac_pct_c is not None:
        fr = pft_frac_pct_c.T / 100.0                          # (ncol, 17) fraction of gridcell
    else:
        fr = np.zeros((ncol, _N_PFT))
        fr[:, :n_nat] = (pct_nat_c.T / 100.0) * (natveg_c[:, None] / 100.0)
        fr[:, _I_CROP_C3] += crop_c / 100.0
    # normalise per column (bare-soil floor keeps the weighted avg well-defined
    # where the gridcell is non-vegetated land — lakes/glacier/urban remainder).
    fr[:, 0] += np.maximum(1.0 - fr.sum(1), 0.0)
    fr = fr / np.maximum(fr.sum(1, keepdims=True), 1e-12)

    tex = soil_texture.usda_texture_index(jnp.asarray(sand_c), jnp.asarray(clay_c))
    vg = soil_texture.vg_params_from_index(tex)
    wp, fc = soil_texture.wilting_field_capacity(vg, vg_air_entry_m=vg_air_entry_m)
    return dict(pft_fractions=jnp.asarray(fr), texture_index=np.asarray(tex),
                glacier_frac=jnp.asarray(np.clip(glac_c / 100.0, 0.0, 1.0)),
                # per-cell %sand/%clay (root-zone mean) -> per-cell soil thermal props
                pct_sand=jnp.asarray(sand_c), pct_clay=jnp.asarray(clay_c),
                # the same per surface-file level [%], (ncol, level)
                pct_sand_levels=jnp.asarray(_nearest_regrid(
                    slat, slon, ds["PCT_SAND"].values, tgt_lat_deg, tgt_lon_deg)).T,
                pct_clay_levels=jnp.asarray(_nearest_regrid(
                    slat, slon, ds["PCT_CLAY"].values, tgt_lat_deg, tgt_lon_deg)).T,
                # organic matter density per surface-file level [kg/m3], (ncol, level)
                organic=(None if organic is None else jnp.asarray(
                    _nearest_regrid(slat, slon, organic, tgt_lat_deg, tgt_lon_deg)).T),
                bedrock_depth=(None if bedrock_depth is None else jnp.asarray(
                    _nearest_regrid(slat, slon, bedrock_depth, tgt_lat_deg, tgt_lon_deg))),     # [m]
                # per-cell CLM soil-colour bare-soil albedo (spatial 'bright desert' map)
                soil_albedo=jnp.asarray(soil_alb_c),
                # sub-grid elevation std [m] (elevation-band snow scheme)
                std_elev=jnp.asarray(np.maximum(std_elev_c, 0.0)),
                # per-cell prescribed LAI climatology on the target columns (None if
                # the surfdata lacks MONTHLY_LAI/PCT_CFT) -> LandSurfaceParams.LAI
                lai=(jnp.asarray(lai_c) if lai_c is not None else None),
                theta_wp=wp, theta_fc=fc, **{k: vg[k] for k in vg})


class CLMSurfaceParamProvider(eqx.Module):
    """Land params from the CLM reference map: PFT-weighted CLM5 vegetation params
    with the wilting-point / field-capacity overridden by the reference soil map.

    Mirrors ``PFTParamProvider`` (``__call__() -> LandSurfaceParams``) so it drops
    into ``make_coupler(land_param_provider=...)`` unchanged."""
    pft_fractions: jax.Array          # (ncol, 17)
    soil_theta_wp: jax.Array          # (ncol,)
    soil_theta_fc: jax.Array          # (ncol,)
    glacier_frac: jax.Array           # (ncol,) ice-sheet fraction [0,1]
    raw_table: jax.Array              # (17, 12) per-PFT parameter table (tuned or CLM5)
    _glacier_albedo: float = eqx.field(static=True)   # snow-free ice base albedo
    plant_theta_wp: jax.Array = None  # (ncol,) PFT-weighted PLANT btran wilting (or None)
    plant_theta_fc: jax.Array = None  # (ncol,) PFT-weighted PLANT btran field cap (or None)
    soil_albedo: jax.Array = None     # (ncol,) per-cell CLM soil-colour bare-soil albedo
    _soil_alb_scale: float = eqx.field(static=True, default=1.0)   # tuned scale on it
    lai: jax.Array = None             # (ncol,) prescribed per-cell LAI climatology (or None)

    def __init__(self, pft_fractions, soil_theta_wp, soil_theta_fc, glacier_frac,
                 tuned: bool = True, variant: str = "slab", soil_albedo=None, lai=None):
        self.pft_fractions = pft_fractions
        self.soil_theta_wp = soil_theta_wp
        self.soil_theta_fc = soil_theta_fc
        self.glacier_frac = glacier_frac
        self._glacier_albedo = TUNED_GLACIER_ALBEDO
        self.plant_theta_wp = None
        self.plant_theta_fc = None
        self.soil_albedo = soil_albedo
        self._soil_alb_scale = 1.0
        self.lai = lai
        table = np.asarray(clm5_pft_table())
        if tuned:   # overwrite the calibrated per-PFT columns (physical bounds)
            if variant not in _VARIANT_TUNED:
                raise ValueError(
                    f"unknown tuned variant {variant!r}; expected one of "
                    f"{sorted(_VARIANT_TUNED)}")
            alb, emis, root, glac_alb = _VARIANT_TUNED[variant]
            table = table.copy()
            table[:, PARAM_NAMES.index("albedo_veg")] = alb
            table[:, PARAM_NAMES.index("emissivity")] = emis
            table[:, PARAM_NAMES.index("root_depth")] = root
            table[:, PARAM_NAMES.index("W_max")] = _TUNED_PFT_WMAX
            self._glacier_albedo = glac_alb
            if variant == "multilayer":  # PLANT btran thresholds override the soil map
                self.plant_theta_wp = pft_fractions @ jnp.asarray(_TUNED_PFT_WP_MULTILAYER)
                self.plant_theta_fc = pft_fractions @ jnp.asarray(_TUNED_PFT_FC_MULTILAYER)
                # calibrated MOST roughness (drives the coupled diurnal exchange)
                table[:, PARAM_NAMES.index("z0")] = _TUNED_PFT_Z0_MULTILAYER
                self._soil_alb_scale = TUNED_SOIL_ALB_SCALE_MULTILAYER
                # v6 Farquhar canopy conductance (dual-target LE calibration);
                # active only when the stomata path runs, harmless otherwise
                table[:, PARAM_NAMES.index("Vc_max25")] = _TUNED_PFT_VCMAX_MULTILAYER
                table[:, PARAM_NAMES.index("g1")] = _TUNED_PFT_G1_MULTILAYER
                table[:, PARAM_NAMES.index("LCMA")] = _TUNED_PFT_LCMA_MULTILAYER
        self.raw_table = jnp.asarray(table)

    def __call__(self) -> LandSurfaceParams:
        vals = self.pft_fractions @ self.raw_table          # (ncol, 12) PFT-weighted
        params = {name: vals[:, i] for i, name in enumerate(PARAM_NAMES)}
        # theta_wp/theta_fc: the PLANT btran thresholds (multilayer variant) when
        # calibrated, else the reference-soil van-Genuchten wilting/field capacity.
        if self.plant_theta_wp is not None:
            params["theta_wp"] = self.plant_theta_wp
            params["theta_fc"] = self.plant_theta_fc
        else:
            params["theta_wp"] = self.soil_theta_wp
            params["theta_fc"] = self.soil_theta_fc
        # Bare soil (PFT 0): use the per-cell CLM soil-COLOUR albedo (spatial desert/soil
        # pattern) x the tuned scale, instead of the single per-PFT bare value — CLM's
        # bright-desert skill, from the MODIS-calibrated soil colour.
        if self.soil_albedo is not None:
            bare = self.pft_fractions[:, 0]
            alb0 = self.raw_table[0, PARAM_NAMES.index("albedo_veg")]
            params["albedo_veg"] = (params["albedo_veg"] - bare * alb0
                                    + bare * self.soil_albedo * self._soil_alb_scale)
        # Glacier / ice-sheet cells: blend the snow-free base albedo toward ice so
        # ice sheets stay bright when summer snow melts (the snow feedback layers on
        # top of this base) instead of exposing dark bare soil — the Greenland fix.
        fg = self.glacier_frac
        params["albedo_veg"] = (1.0 - fg) * params["albedo_veg"] + fg * self._glacier_albedo
        # Prescribed per-cell LAI climatology (PFT-weighted CLM MONTHLY_LAI with the
        # crop c3/c4 split; barren/glacier cells ~0) -> the two-leaf canopy reads this
        # instead of a spurious uniform LAI.  None-safe: LAI stays None for a surfdata
        # without MONTHLY_LAI (the canopy then uses its scalar default).
        if self.lai is not None:
            params["LAI"] = jnp.maximum(jnp.asarray(self.lai), 0.0)
        return LandSurfaceParams(**params)


def clm_hydraulics_config(surface_map: dict):
    """Per-column :class:`SoilHydraulicsConfig` from a :func:`load_clm_surface`
    result — the reference-soil van-Genuchten retention map, shaped ``(ncol, 1)``
    so it broadcasts over soil layers in the Richards/thermal solvers (the solver
    is per-column heterogeneous; per-layer would need ``(ncol, n_layers)``).

    Drop into ``MultiLayerLandConfig(hydraulics=...)`` for spatially-varying soil
    hydrology; the non-VG fields keep their (scalar) defaults."""
    from legoesm.land.soil_hydraulics import SoilHydraulicsConfig
    col = lambda k: jnp.asarray(surface_map[k]).reshape(-1, 1)
    return SoilHydraulicsConfig(
        theta_r=col("theta_r"), theta_sat=col("theta_sat"),
        alpha_vg=col("alpha_vg"), n_vg=col("n_vg"), K_sat=col("K_sat"))


def multilayer_thermal_arrays(pft_fractions, pct_sand, pct_clay, glacier_frac,
                              kscale, cscale, glacier_cboost):
    """Per-cell soil thermal (k_solid, C_soil) as the texture base x per-PFT scale,
    blended toward ICE on glacier-fraction cells.  Pure (arrays in -> arrays out) so
    the offline calibrator and the bake share ONE definition (no re-derivation).

    The glacier blend fixes the polar over-amplitude: an ice sheet is a deep, large
    thermal mass, but the finite 3 m column under-damps the seasonal wave, so the
    glacier heat capacity carries a calibrated deep-ice boost (>1) on top of the pure-
    ice C = rho_ice * c_pi; conductivity blends toward k_ice."""
    from legoesm.land.soil_texture import (
        soil_solid_conductivity, soil_solid_heat_capacity)
    pft = jnp.asarray(pft_fractions)
    k_soil = soil_solid_conductivity(pct_sand, pct_clay) * (pft @ jnp.asarray(kscale))
    c_soil = soil_solid_heat_capacity(pct_sand, pct_clay) * (pft @ jnp.asarray(cscale))
    fg = jnp.clip(jnp.asarray(glacier_frac), 0.0, 1.0)   # guard regrid boundary values
    k_ice = constants.k_ice_default
    c_ice = constants.rho_ice * constants.c_pi * glacier_cboost
    k_eff = (1.0 - fg) * k_soil + fg * k_ice
    c_eff = (1.0 - fg) * c_soil + fg * c_ice
    return k_eff, c_eff


def clm_multilayer_thermal_config(surface_map: dict):
    """Per-column :class:`SoilThermalConfig` (shaped ``(ncol, 1)``): per-cell texture
    soil thermal inertia x per-PFT scale, blended toward ICE on glacier cells (see
    :func:`multilayer_thermal_arrays`).  Drop into ``MultiLayerLandConfig(thermal=)``."""
    from legoesm.land.soil_thermal import SoilThermalConfig
    k_eff, c_eff = multilayer_thermal_arrays(
        surface_map["pft_fractions"], surface_map["pct_sand"], surface_map["pct_clay"],
        surface_map["glacier_frac"], _TUNED_PFT_KSCALE_MULTILAYER,
        _TUNED_PFT_CSCALE_MULTILAYER, TUNED_GLACIER_CBOOST_MULTILAYER)
    return SoilThermalConfig(C_soil=c_eff.reshape(-1, 1), k_solid=k_eff.reshape(-1, 1))


def _file_level(z_interface):
    """Index of the surface-file level whose sand, clay and organic matter CLM5 gives to each soil layer: the
    first for the top layer, below it the one that holds the layer's BOTTOM (SoilStateInitTimeConstMod.F90)."""
    level = np.searchsorted(_SURFDATA_LEVEL_BOTTOM_M, np.asarray(z_interface)[1:], side="right")
    level[0] = 0
    return np.minimum(level, len(_SURFDATA_LEVEL_BOTTOM_M) - 1)


def calibrated_organic_soil_thermal_config(surface_map: dict, z_interface):
    """:func:`clm_multilayer_thermal_config` with the organic matter of the surface file mixed into its calibrated
    minerals, per layer: conductivity and heat capacity of the solids here, the dry conductivity in
    :func:`legoesm.land.soil_thermal.compute_thermal_conductivity`.  Formulas and minerals stay the calibrated ones.

    ``surface_map`` holds it as ``organic`` [kg/m3] on the levels of CLM's surface file, or on those whose lower edges
    ``organic_bottom_m`` gives (:func:`legoesm.land.global_surface_data.organic_matter_of_surfdata`).
    A layer between the depths ``z_interface`` [m] holds the MEAN organic matter of its depth (share = density /
    130 kg/m3; below the file, its last level), so the column holds what the file holds.  The calibrated minerals
    read a mean too (one texture per column, the file's top five levels).  KNOWN DIFFERENCE to CLM5 and to
    :func:`clm5_soil_thermal_config`: they read the one level at the layer's bottom (:func:`_file_level`), which on
    this land's ten layers of doubling thickness would lose 37 % of the file's organic matter.  Glacier shares hold none."""
    from legoesm.land.soil_thermal import C_ORGANIC_SOLID, K_ORGANIC_SOLID
    if surface_map.get("organic") is None:
        raise ValueError("the calibrated_organic soil heat scheme needs ORGANIC in the CLM surface file")
    edges, bottom = np.asarray(z_interface, np.float64), np.array(
        (*surface_map.get("organic_bottom_m", _SURFDATA_LEVEL_BOTTOM_M)[:-1], np.inf))
    overlap = np.maximum(np.minimum(bottom[:, None], edges[1:]) - np.maximum(np.r_[0.0, bottom[:-1]][:, None], edges[:-1]), 0.0)
    organic = (jnp.clip(jnp.asarray(surface_map["organic"]) @ (overlap / np.diff(edges)) / _ORGANIC_PEAT_KG_M3, 0.0, 1.0)
               * (1.0 - jnp.clip(jnp.asarray(surface_map["glacier_frac"]), 0.0, 1.0)[:, None]))
    base = clm_multilayer_thermal_config(surface_map)
    k_mineral, c_mineral = (x[:, None] for x in multilayer_thermal_arrays(      # without the ice of glacier shares
        surface_map["pft_fractions"], surface_map["pct_sand"], surface_map["pct_clay"],
        jnp.zeros_like(jnp.asarray(surface_map["glacier_frac"])), _TUNED_PFT_KSCALE_MULTILAYER,
        _TUNED_PFT_CSCALE_MULTILAYER, TUNED_GLACIER_CBOOST_MULTILAYER))
    return base._replace(organic_frac=organic, k_solid=base.k_solid + organic * (K_ORGANIC_SOLID - k_mineral),
                         C_soil=base.C_soil + organic * (C_ORGANIC_SOLID - c_mineral))


def clm5_soil_thermal_config(surface_map: dict, z_interface):
    """Per-column, per-layer :class:`SoilThermalConfig` with CLM5's soil heat formulas (``scheme="clm5"``).

    Minerals from texture WITHOUT the calibrated plant-type factors of :func:`clm_multilayer_thermal_config`, mixed
    with the organic matter of the surface file (its density / 130 kg/m3), both from the level :func:`_file_level`
    of layers between the depths ``z_interface`` [m].  Glacier shares keep their ice endpoint and hold no organic matter."""
    from legoesm.land.soil_texture import (
        soil_solid_conductivity, soil_solid_heat_capacity)
    from legoesm.land.soil_thermal import (
        C_ORGANIC_SOLID, K_ORGANIC_SOLID, SoilThermalConfig)
    if surface_map.get("organic") is None:
        raise ValueError("the clm5 soil heat scheme needs ORGANIC in the CLM surface file")
    level, glacier = _file_level(z_interface), surface_map["glacier_frac"]
    sand, clay, density = (jnp.asarray(surface_map[k])[:, level] for k in ("pct_sand_levels", "pct_clay_levels", "organic"))
    share = jnp.clip(density / _ORGANIC_PEAT_KG_M3, 0.0, 1.0)
    organic = share * (1.0 - jnp.clip(jnp.asarray(glacier), 0.0, 1.0)[:, None])
    k_eff, c_eff = jax.vmap(lambda s, c: multilayer_thermal_arrays(
        surface_map["pft_fractions"], s, c, glacier, (1.0,) * _N_PFT, (1.0,) * _N_PFT,
        TUNED_GLACIER_CBOOST_MULTILAYER), in_axes=1, out_axes=1)(sand, clay)
    return SoilThermalConfig(
        scheme="clm5", organic_frac=organic,
        k_solid=k_eff + organic * (K_ORGANIC_SOLID - soil_solid_conductivity(sand, clay)),
        C_soil=c_eff + organic * (C_ORGANIC_SOLID - soil_solid_heat_capacity(sand, clay)))


def clm5_soil_hydraulics_config(surface_map: dict, z_interface, base):
    """``base`` with CLM5's soil water properties per column and layer (SoilStateInitTimeConstMod.F90).

    Minerals by Cosby et al. (1984) from the texture of the surface-file level :func:`_file_level` of layers between
    the depths ``z_interface`` [m], mixed by volume with organic matter (its density / 130 kg/m3) whose properties change from fibric to sapric
    peat over 0.5 m; retention and conductivity after Clapp and Hornberger (1978).  Water passes the connected part of
    the organic matter (percolation) beside the rest, where minerals and organic matter lie in series.  Glacier shares
    hold no organic matter, as in :func:`clm5_soil_thermal_config`."""
    from legoesm.land.pedotransfer import cosby_hydraulic_params
    if surface_map.get("organic") is None:
        raise ValueError("the clm5 soil water scheme needs ORGANIC in the CLM surface file")
    edges, level = np.asarray(z_interface), _file_level(z_interface)
    z = 0.5 * (edges[1:] + edges[:-1])
    at = lambda name: jnp.asarray(surface_map[name])[:, level]  # noqa: E731
    organic = (jnp.clip(at("organic") / _ORGANIC_PEAT_KG_M3, 0.0, 1.0)
               * (1.0 - jnp.clip(jnp.asarray(surface_map["glacier_frac"]), 0.0, 1.0)[:, None]))
    mineral = cosby_hydraulic_params(at("pct_sand_levels"), at("pct_clay_levels"))
    depth = jnp.asarray(z / _SAPRIC_DEPTH_M)
    peat = lambda c: c[0] + c[1] * depth  # noqa: E731
    mix = lambda soil, om: soil + organic * (om - soil)  # noqa: E731
    k_peat = jnp.maximum(peat(_PEAT_K_SAT_M_S), mineral.K_sat)
    connected = organic * jnp.where(
        organic > _PERCOLATION_THRESHOLD,
        (jnp.where(organic > _PERCOLATION_THRESHOLD, organic - _PERCOLATION_THRESHOLD, 1.0)
         / (1.0 - _PERCOLATION_THRESHOLD)) ** _PERCOLATION_EXPONENT,
        0.0)
    rest = 1.0 - connected
    k_rest = rest / jnp.maximum((1.0 - organic) / mineral.K_sat + (organic - connected) / k_peat, 1e-30)
    return base._replace(
        retention_curve="clapp_hornberger", theta_r=0.0,
        theta_sat=mix(mineral.theta_sat, jnp.maximum(peat(_PEAT_THETA_SAT), _PEAT_THETA_SAT[2])),
        b_ch=mix(mineral.b_ch, jnp.minimum(peat(_PEAT_B_CH), _PEAT_B_CH[2])),
        psi_sat=mix(mineral.psi_sat, -jnp.minimum(peat(_PEAT_SUCTION_SAT_M), _PEAT_SUCTION_SAT_M[2])),
        K_sat=rest * k_rest + connected * k_peat)


def with_clm5_bedrock(cfg, surface_map: dict):
    """``cfg`` (MultiLayerLandConfig on CLM5's soil grid) with CLM5's rock below the soil, from ``zbedrock``
    of the surface file: rock conducts and stores heat as granite and has next to no pores.  The water step
    then has a water table and no drainage through the bottom (:mod:`~legoesm.land.water_table`)."""
    from legoesm.land.soil_grid import make_soil_grid
    from legoesm.land.soil_thermal import C_BEDROCK_J_M3_K
    from legoesm.land.water_table import bedrock_layers
    if surface_map.get("bedrock_depth") is None:
        raise ValueError("the clm5 soil column needs zbedrock in the CLM surface file")
    rock = bedrock_layers(surface_map["bedrock_depth"], make_soil_grid(cfg.soil_grid).z_interface)
    tight = lambda h: None if h is None else h._replace(  # noqa: E731
        theta_sat=jnp.where(rock, _ROCK_PORES, h.theta_sat), b_ch=jnp.where(rock, 1.0, h.b_ch))
    thermal = cfg.thermal
    return cfg._replace(hydraulics=tight(cfg.hydraulics), thermal=thermal._replace(
        bedrock=rock, supercooled=tight(thermal.supercooled),
        C_soil=jnp.where(rock, C_BEDROCK_J_M3_K / (1.0 - _ROCK_PORES), thermal.C_soil)))


def firn_glacier_thermal(thermal, surface_map: dict, hydraulics, density_kg_m3: float):
    """``thermal`` of :func:`clm_multilayer_thermal_config` with the glacier share of each cell taking up heat
    like snow and firn of ``density_kg_m3`` instead of deep ice.

    CLM5 has a snow and firn pack on its ice sheets.  With the deep-ice endpoint (conductivity of ice, heat capacity
    of ice x ``TUNED_GLACIER_CBOOST_MULTILAYER``, fitted offline to skin temperature) the ground's heat flux swings
    2 to 3 times as much over the year as CLM5's under the same skin temperature.  Targets: conductivity of Jordan
    (1991) and ``density x c_ice``.  The solver knows only the soil mixture, so the solid part of each cell is set to
    give these EFFECTIVE values in its own pore space with ``_GLACIER_PORE_WATER`` frozen in it (``thermal`` must have
    freeze/thaw on); other water contents shift them by the water's own share.  The glacier endpoints are exchanged
    after the bake: soil part, area weights and the offline default stay as they are.  Constant in time: the soil's
    energy budget closes as before while the setting stays the same.  Cells that are mostly ice sheet are marked
    ``firn_ground``: the snow thermal node leaves them alone."""
    from legoesm.land.soil_thermal import (
        compute_apparent_heat_capacity, compute_thermal_conductivity, snow_thermal_conductivity)
    soil = thermal
    if thermal.supercooled is not None:      # the pore water of an ice sheet freezes completely
        thermal = thermal._replace(supercooled=None, theta_liq_residual_frac=0.0)
    solid = 1.0 - hydraulics.theta_sat
    water = jnp.minimum(_GLACIER_PORE_WATER, hydraulics.theta_sat)
    # both mixtures at solid-part values 0 and 1: the capacity is linear in C_soil, the conductivity in
    # k_solid ** solid
    cold = jnp.full_like(water, _GLACIER_COLD_K)
    c_water = compute_apparent_heat_capacity(cold, water, hydraulics, thermal._replace(C_soil=0.0))
    k_0, k_1 = (compute_thermal_conductivity(
        water, hydraulics, thermal._replace(k_solid=x, organic_frac=0.0), cold) for x in (0.0, 1.0))
    c_firn = (density_kg_m3 * constants.c_pi - c_water) / solid
    ratio = (snow_thermal_conductivity(density_kg_m3) - k_0) / (k_1 - k_0)
    if not bool((c_firn > 0.0).all() and (ratio > 0.0).all()):
        raise ValueError(f"firn density {density_kg_m3} kg/m3: the frozen pore water alone stores or conducts more")
    share = jnp.clip(jnp.asarray(surface_map["glacier_frac"]), 0.0, 1.0).reshape(-1, 1)
    c_ice = constants.rho_ice * constants.c_pi * TUNED_GLACIER_CBOOST_MULTILAYER
    return soil._replace(
        C_soil=soil.C_soil + share * (c_firn - c_ice),
        k_solid=soil.k_solid + share * (ratio ** (1.0 / solid) - constants.k_ice_default),
        firn_ground=share[:, 0] > 0.5)


def clm_multilayer_ch(surface_map: dict):
    """PFT-weighted, ERA5-calibrated per-cell bulk heat/moisture exchange coefficient
    (ncol,) for the multilayer CLM default path (``LandConfig.Ch_land``/``Cd_land``)."""
    return jnp.asarray(surface_map["pft_fractions"]) @ jnp.asarray(_TUNED_PFT_CH_MULTILAYER)


def clm_surface_provider(tgt_lat_deg, tgt_lon_deg, surfdata_path: str | None = None,
                         variant: str = "slab", *,
                         vg_air_entry_m) -> CLMSurfaceParamProvider:
    """Build the default CLM PFT + reference-soil parameter provider for the given
    target columns (downloads the surfdata file if ``surfdata_path`` is None).

    ``variant`` selects the baked tuned set: ``"slab"`` (default, 1-layer slab land)
    or ``"multilayer"`` (8-layer Richards land).  ``vg_air_entry_m`` is passed to
    :func:`load_clm_surface` (the run's air-entry head; no default)."""
    path = surfdata_path or download_clm_surfdata()
    m = load_clm_surface(path, tgt_lat_deg, tgt_lon_deg, vg_air_entry_m=vg_air_entry_m)
    return CLMSurfaceParamProvider(m["pft_fractions"], m["theta_wp"], m["theta_fc"],
                                   m["glacier_frac"], variant=variant, lai=m.get("lai"))


def clm_multilayer_setup(surface_map: dict, base_config=None, variant: str = "multilayer"):
    """The faithful CLM-default MULTILAYER land setup from a :func:`load_clm_surface`
    map: per-column ``(LandSurfaceParams, MultiLayerLandConfig)``.

    Composes the already-factored pieces (no re-derivation): PFT-weighted veg params
    (:class:`CLMSurfaceParamProvider`), reference-soil van-Genuchten hydraulics
    (:func:`clm_hydraulics_config`), and per-cell texture x per-PFT-scale soil thermal
    inertia blended toward ice on glacier cells (:func:`clm_multilayer_thermal_config`).
    ``base_config`` (a ``MultiLayerLandConfig``) supplies the non-spatial defaults
    (soil grid, Richards, carbon, stomata); only ``hydraulics``/``thermal`` are
    overwritten with the spatial maps.  Pure — the model driver and any calibrator
    share ONE definition."""
    from legoesm.land import MultiLayerLandConfig
    base = base_config if base_config is not None else MultiLayerLandConfig()
    provider = CLMSurfaceParamProvider(
        surface_map["pft_fractions"], surface_map["theta_wp"], surface_map["theta_fc"],
        surface_map["glacier_frac"], variant=variant,
        soil_albedo=surface_map.get("soil_albedo"), lai=surface_map.get("lai"))
    # Calibrated SNOW albedo (fresh/aged brightness + cover threshold + age decay) baked
    # ONCE here so every consumer (the AMIP segment model_driver, the CMIP coupled driver,
    # complexity) gets the full 2026-07 recalibration — clm_multilayer_setup is the single
    # multilayer-land setup, so the snow feedback belongs here, not duplicated per driver.
    land_albedo = base.land_albedo._replace(
        # v7 per-PFT canopy snow masking, PFT-weighted to a per-cell scale (forests
        # hide ground snow, open tundra whitens faster) — closed the NH>55 mean
        # albedo bias offline (-0.028 -> +0.003).
        # glacier/lake/urban remainder is folded into PFT 0 upstream, which would
        # hand an ice sheet the BARE-SOIL mask (0.92) despite having no canopy —
        # blend the mask toward 1 (full exposed-snow cover) with glacier fraction.
        snow_cover_scale=(
            (1.0 - jnp.asarray(surface_map["glacier_frac"]))
            * (jnp.asarray(surface_map["pft_fractions"])
               @ jnp.asarray(TUNED_PFT_SNOWMASK_MULTILAYER))
            + jnp.asarray(surface_map["glacier_frac"])),
        alpha_snow_max=TUNED_SNOW_ALBEDO_MAX_MULTILAYER,
        alpha_snow_min=TUNED_SNOW_ALBEDO_MIN_MULTILAYER,
        snow_depth_crit=TUNED_SNOW_DCRIT_MULTILAYER,
        tau_snow_decay=TUNED_SNOW_TAU_DAYS_MULTILAYER * 86400.0,  # days -> s
        soil_dry_albedo_boost=TUNED_SOIL_DRY_BOOST_MULTILAYER)    # CLM dry-soil (deserts)
    cfg = base._replace(
        hydraulics=clm_hydraulics_config(surface_map),
        thermal=clm_multilayer_thermal_config(surface_map),
        land_albedo=land_albedo, snow_albedo_feedback=True)
    return provider(), cfg


# ===========================================================================
# Transient land-use cover (LULC): re-weight the vegetation params by year
# ===========================================================================
# The CLM map above bakes a single-year PFT cover.  For a transient land-use run
# the annual cover comes from a harmonized ``legoesm_surfdata`` (LUH2/HYDE/... —
# see ``surface_data/``), whose ``pft_frac(year, npft, lat, lon)`` is nearest-
# regridded onto the SAME model columns as ``load_clm_surface`` (identical
# ``_nearest_regrid`` targets => cell-for-cell aligned).  Only the PFT-weighted
# VEGETATION params (albedo/z0/root/emissivity/stomata + the plant btran
# thresholds) re-derive from the year's cover; per-cell SOIL hydraulics/thermal/
# Ch and the prescribed LAI stay frozen from the base map (land use changes
# vegetation, not soil texture; transient LAI is a documented follow-up).


def load_transient_cover_on_columns(surfdata_path, tgt_lat_deg, tgt_lon_deg):
    """Read a transient ``legoesm_surfdata`` cover and regrid it onto columns.

    Returns ``(cover, years)`` with ``cover`` shape ``(nyear, ncol, 17)`` — a
    per-column within-land PFT composition summing to 1 (bare-soil floor for empty
    columns), matching :func:`load_clm_surface`'s ``fr`` so the two are
    interchangeable in :class:`CLMSurfaceParamProvider` — and integer ``years``.
    """
    import xarray as xr

    ds = xr.open_dataset(surfdata_path, decode_times=False)
    try:
        slat = np.asarray(ds["lat"].values, dtype=np.float64)
        slon = np.asarray(ds["lon"].values, dtype=np.float64)
        years = np.rint(np.asarray(ds["year"].values)).astype(int)
        # Transpose by NAME to the documented (year, npft, lat, lon): a file stored
        # with a different axis order (or where lat happens to be length 17) would
        # otherwise be silently mis-indexed by the positional regrid below.
        da = ds["pft_frac"].transpose("year", "npft", "lat", "lon")
        pft = np.asarray(da.values, dtype=np.float64)               # (nyear,17,nlat,nlon) %
        if pft.shape[1] != _N_PFT:
            raise ValueError(
                f"transient cover has {pft.shape[1]} PFTs on the npft axis; expected "
                f"the CLM5 {_N_PFT}-PFT axis (same order as load_clm_surface).")
    finally:
        ds.close()

    cov = _nearest_regrid(slat, slon, pft, tgt_lat_deg, tgt_lon_deg)  # (nyear,17,ncol)
    cov = np.moveaxis(cov, 1, -1) / 100.0                            # (nyear,ncol,17) frac
    # Per-column within-land composition (sum 1), bare-soil floor where the cover
    # is short of a full cell — identical to load_clm_surface's normalisation.
    cov = np.nan_to_num(cov, nan=0.0)
    short = np.maximum(1.0 - cov.sum(axis=-1), 0.0)                  # (nyear,ncol)
    cov[..., 0] += short
    cov = cov / np.maximum(cov.sum(axis=-1, keepdims=True), 1e-12)
    return jnp.asarray(cov), jnp.asarray(years, dtype=float)


def clm_provider_rebuild(surface_map: dict, variant: str = "multilayer",
                         *, include_soil_albedo: bool = True):
    """Return ``rebuild(fracs) -> CLMSurfaceParamProvider``: the SAME per-cell soil,
    glacier, soil-colour albedo and prescribed LAI as ``surface_map`` (frozen),
    with only the PFT cover ``fracs`` (ncol, 17) swapped in.

    Used to re-weight the vegetation params at a new land-use year.  The PFT-
    weighted params (incl. the plant btran wilting/field-capacity thresholds)
    re-derive from ``fracs``; soil texture stays fixed.  ``include_soil_albedo``
    mirrors the consumer's non-transient provider so enabling transient cover with
    an unchanged slice is a no-op: ``clm_multilayer_setup`` uses the soil-colour
    albedo (True), the coupled ``clm_surface_provider`` omits it (pass False)."""
    _soil_albedo = surface_map.get("soil_albedo") if include_soil_albedo else None

    def rebuild(fracs):
        return CLMSurfaceParamProvider(
            jnp.asarray(fracs), surface_map["theta_wp"], surface_map["theta_fc"],
            surface_map["glacier_frac"], variant=variant,
            soil_albedo=_soil_albedo, lai=surface_map.get("lai"))
    return rebuild


class TransientCoverProvider(eqx.Module):
    """Land-param provider whose PFT cover varies by calendar year.

    Wraps a reference provider ``base`` (used when ``year`` is None) plus an annual
    cover series; ``__call__(year=...)`` re-weights the vegetation params at that
    year via a ``rebuild`` closure (soil frozen).  Mirrors the provider protocol
    (callable -> ``LandSurfaceParams``) so it drops into
    ``make_coupler(land_param_provider=...)`` unchanged; ``year_varying`` marks it
    so the coupler forwards the per-segment year."""
    base: eqx.Module
    cover: jax.Array                                  # (nyear, ncol, 17)
    years: jax.Array                                  # (nyear,)
    _rebuild: object = eqx.field(static=True)         # fracs -> provider
    year_varying: bool = eqx.field(static=True, default=True)

    def __call__(self, *, year=None):
        if year is None:
            return self.base()
        from legoesm.land.global_surface_data import interp_annual
        fracs = interp_annual(self.cover, self.years, jnp.asarray(float(year)))
        return self._rebuild(fracs)()

    def at_year(self, year):
        """The reference provider re-baked at ``year`` (for drivers that swap the
        whole provider rather than pass a year each call, e.g. the AMIP attribute)."""
        from legoesm.land.global_surface_data import interp_annual
        fracs = interp_annual(self.cover, self.years, jnp.asarray(float(year)))
        return self._rebuild(fracs)
