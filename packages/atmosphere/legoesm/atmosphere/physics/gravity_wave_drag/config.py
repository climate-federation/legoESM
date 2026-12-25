"""Configuration for gravity wave drag schemes.

Provides configuration NamedTuples for:
1. Rayleigh: simple Rayleigh friction drag
2. Lindzen: smoothed Lindzen (1981) orographic GWD
3. McFarlane: smoothed McFarlane (1987) orographic GWD
4. Hines: Hines (1997) Doppler-spread parameterization
5. PrognosticSpectral: prognostic spectral GWD
6. MLEmulator: ML-based GWD emulator (Equinox MLP)
7. GravityWaveDragConfig: top-level selector

References
----------
- Lindzen, R. S. (1981). Turbulence and stress owing to gravity wave and
  tidal breakdown. J. Geophys. Res., 86, 9707-9714.
- McFarlane, N. A. (1987). The effect of orographically excited gravity
  wave drag on the general circulation of the lower stratosphere and
  troposphere. J. Atmos. Sci., 44, 1775-1800.
- Hines, C. O. (1997). Doppler-spread parameterization of gravity-wave
  momentum deposition in the middle atmosphere. 1. Basic formulation.
  J. Atmos. Solar-Terr. Phys., 59, 371-386.
"""

from __future__ import annotations

import math
from typing import NamedTuple


# Legal Hines launch pressure [Pa]: above the boundary layer, below the
# upper troposphere.  The ONE range for ``HinesConfig.launch_p`` and the
# driver's ``hines_launch_p`` (validated in ``ExperimentConfig``).
HINES_LAUNCH_P_RANGE_PA = (3.0e4, 9.0e4)


__param_spec__ = {
    "E3SMBeresConfig": {
        "scheme_key": "atm.gwd.E3SMBeresConfig",
        "excluded": {
            "source_wind_p": "selects a level INDEX (the last reference interface with p below the value, E3SM gw_init), so the drag is piecewise-constant in it and its gradient is identically zero (review F4; Hines launch_p precedent)",
            "z_heat_max": "bounds the integer heating-depth search window (a comparison), so the drag is piecewise-constant in it and its gradient is identically zero (review F4; Hines launch_p precedent)",
            "hdepth_min_km": "threshold of the launch gate (E3SM's 2.5 km convention; a smooth ramp since #2569, hard and gradient-free at hdepth_gate_width 0); not a continuum closure (review F4; Hines launch_p precedent)",
            "mfcc_uh_slope": "stand-in-table-only surrogate slope (default 0 = uh-independent); the real source spectrum is the offline mfcc table, not a trained scalar",
            "storm_speed_min": "ground-relative storm-speed floor used only to truncate the integer Doppler cell-speed CS; a discretisation threshold, not a continuum closure",
            "crit_minmax_sharpness": "numerics: sharpness [s/m] of the soft min/max of the heating-range wind (critical-level bin bounds; RULE 5, #2545; inf = E3SM), value voted by Claude+GLM+codex",
            "index_round_width": "numerics: width (index units) of the smooth NINT/INT staircases of the table lookup, Doppler shift and critical-level bins (RULE 5, #2545; 0 = E3SM), value voted by Claude+GLM+codex",
            "heating_ramp_width": "numerics: width [K/s] of the smoothstep that replaces the per-level netdt > 0 test of the heating-range scan (RULE 5, #2569; 0 = E3SM), value voted by Claude+GLM+codex",
            "q0_max_sharpness": "numerics: sharpness [s/K] of the soft max of netdt over the heating range (RULE 5, #2569; inf = E3SM), value voted by Claude+GLM+codex",
            "hdepth_gate_width": "numerics: width [km] of the launch-gate ramp below hdepth_min_km (RULE 5, #2569; 0 = E3SM), value voted by Claude+GLM+codex",
        },
        "params": {
            # --- convective source amplitude (Beres et al. 2004) ---
            "cf": {"units": "1", "bounds": (5.0, 60.0), "tunable_tier": 1, "transform": "sigmoid", "category": "source_spectrum", "reference": "Beres et al. (2004); E3SM gw_convect_hcf", "shape": None},
            "al": {"units": "m", "bounds": (1.0e4, 1.0e6), "tunable_tier": 1, "transform": "sigmoid", "category": "source_spectrum", "reference": "Beres et al. (2004); E3SM AL", "shape": None},
            "hdepth_scaling_factor": {"units": "1", "bounds": (0.25, 4.0), "tunable_tier": 2, "transform": "sigmoid", "category": "source_spectrum", "reference": "Beres et al. (2004); E3SM hdepth_scaling_factor", "shape": None},
            # --- analytic stand-in spectrum surrogate (not Beres-faithful) ---
            "mfcc_peak": {"units": "Pa", "bounds": (1.0e-4, 1.0e-1), "tunable_tier": 2, "transform": "sigmoid", "category": "source_spectrum", "reference": "stand-in mfcc surrogate (E3SM mfcc table replacement)", "shape": None},
            "mfcc_c0": {"units": "m/s", "bounds": (5.0, 90.0), "tunable_tier": 2, "transform": "sigmoid", "category": "source_spectrum", "reference": "stand-in mfcc surrogate phase-speed width", "shape": None},
            "mfcc_hdepth_growth": {"units": "1/km", "bounds": (0.0, 0.5), "tunable_tier": 3, "transform": "sigmoid", "category": "source_spectrum", "reference": "stand-in mfcc surrogate depth-growth slope", "shape": None},
        },
    },
    "E3SMCAMConfig": {
        "scheme_key": "atm.gwd.E3SMCAMConfig",
        "excluded": {
            "ediff_kbot_p": "selects a level INDEX (the last reference interface with p below the value, E3SM gw_init), so the drag is piecewise-constant in it and its gradient is identically zero (review F4; Hines launch_p precedent)",
            "alpha_newtonian": "uniform Newtonian-cooling coefficient (default 0 = off); when used it is replaced by the E3SM height profile, not a single trained scalar",
            "kwv": "E3SM module PARAMETER (gw_drag.F90:79-83 kwv = 6.28e-5), not a namelist knob; fixed by the oracle",
            # dc is the phase-speed bin width but the frontal source quadrature
            # turns it into a Python integer sub-interval COUNT
            # (e3sm_cam._front_fav: n_sub = int(math.floor(dc/dca + 0.5)) - 1,
            # then jnp.arange(1, n_sub+1)). A traced trainable would hit int() on
            # a tracer / fix a static, non-differentiable quadrature shape. Not
            # trainable until the quadrature uses a fixed max grid with masking.
            "dc": "phase-speed bin width -> Python int quadrature count (jnp.arange shape) in _front_fav; not traceable",
            "softmin_sharpness": "p of the p-norm smooth min of the saturation cap and the tendency limiters (RULE 5, #2241); a differentiability/smoothing width, not a closure",
            "crit_level_sharpness": "sigmoid sharpness of the smooth critical-level filter (RULE 5, #2241); a differentiability/smoothing width, not a closure",
            "crit_level_floor": "(u - c) offset at which the smooth critical-level filter is half-on; a smoothing/regulariser offset, not a closure (default 0 = E3SM)",
            "umcfac_abs_width": "numerics: width of the smooth |c - u| in the umcfac tendency limit (RULE 5, #2241; 0 = E3SM's |x|), value voted by Claude+GLM+codex",
            "taumin_ramp_width": "numerics: width [Pa] of the smooth taumin stress zeroing (RULE 5, #2241; 0 = E3SM's hard zeroing), value voted by Claude+GLM+codex",
            "umcfac_sign_width": "numerics: width of the smooth sign(c - u) of the limited tendency (RULE 5, #2241; 0 = E3SM's sign), value voted by Claude+GLM+codex",
        },
        "params": {
            # --- efficiency (primary amplitude knob) ---
            "effgw": {"units": "1", "bounds": (0.0, 1.0), "tunable_tier": 1, "transform": "sigmoid", "category": "efficiency", "reference": "CAM gw_drag effgw_oro/effgw_cm", "shape": None},
            # --- saturation / wave breaking ---
            "fcrit2": {"units": "1", "bounds": (0.5, 2.0), "tunable_tier": 1, "transform": "sigmoid", "category": "saturation", "reference": "Lindzen (1981)/McFarlane (1987); CAM fcrit2", "shape": None},
            "umcfac": {"units": "1", "bounds": (0.1, 0.9), "tunable_tier": 2, "transform": "sigmoid", "category": "wave_breaking", "reference": "Scinocca (2003); E3SM gw_common umcfac", "shape": None},
            # --- saturation floors ---
            "n2min": {"units": "1/s^2", "bounds": (1.0e-9, 1.0e-7), "tunable_tier": 3, "transform": "sigmoid", "category": "numerics", "reference": "E3SM gw_prof N^2 floor", "shape": None},
            "taumin": {"units": "Pa", "bounds": (1.0e-12, 1.0e-8), "tunable_tier": 3, "transform": "sigmoid", "category": "numerics", "reference": "E3SM gw_common minimum-stress floor", "shape": None},
            "ubmc2mn": {"units": "m^2/s^2", "bounds": (1.0e-3, 1.0e-1), "tunable_tier": 3, "transform": "sigmoid", "category": "numerics", "reference": "E3SM gw_common (u-c)^2 floor", "shape": None},
            "tndmax_per_day": {"units": "m/s/day", "bounds": (100.0, 1000.0), "tunable_tier": 3, "transform": "sigmoid", "category": "damping", "reference": "E3SM gw_common tendency ceiling", "shape": None},
            # --- GW-induced eddy diffusion ---
            "dback": {"units": "m^2/s", "bounds": (0.0, 1.0), "tunable_tier": 2, "transform": "sigmoid", "category": "saturation", "reference": "E3SM gw_common background diffusivity dback", "shape": None},
            "prndl": {"units": "1", "bounds": (0.05, 1.0), "tunable_tier": 2, "transform": "sigmoid", "category": "saturation", "reference": "E3SM gw_diffusion inverse Prandtl number", "shape": None},
            "egwd_max": {"units": "m^2/s", "bounds": (10.0, 500.0), "tunable_tier": 3, "transform": "sigmoid", "category": "saturation", "reference": "E3SM gw_diffusion eddy-diffusivity cap", "shape": None},
        },
    },
    "E3SMFrontalConfig": {
        "scheme_key": "atm.gwd.E3SMFrontalConfig",
        "excluded": {
            "front_p": "selects a level INDEX (the last reference interface with p below the value, E3SM gw_init), so the drag is piecewise-constant in it and its gradient is identically zero (review F4; Hines launch_p precedent)",
            "launch_p": "selects a level INDEX (the last reference interface with p below the value, E3SM gw_init), so the drag is piecewise-constant in it and its gradient is identically zero (review F4; Hines launch_p precedent)",
            "frontgfc": "enters only a hard on/off comparison, so the drag is piecewise-constant in it and its gradient is identically zero (review F4; Hines launch_p precedent)",
            "front_spectrum_dc_resolution": "sub-bin c-grid quadrature spacing dca for the Gaussian integration; a numerical resolution of the spectrum, not a closure",
        },
        "params": {
            # --- frontal source amplitude / triggering ---
            "taubgnd": {"units": "Pa", "bounds": (1.0e-4, 1.0e-2), "tunable_tier": 1, "transform": "sigmoid", "category": "momentum_flux", "reference": "Charron & Manzini (2002); CAM taubgnd", "shape": None},
            "c0": {"units": "m/s", "bounds": (10.0, 90.0), "tunable_tier": 2, "transform": "sigmoid", "category": "source_spectrum", "reference": "CAM gw_front Gaussian phase-speed width c0", "shape": None},
        },
    },
    "E3SMOrographicConfig": {
        "scheme_key": "atm.gwd.E3SMOrographicConfig",
        "excluded": {
            "oro_min_wind": "E3SM orovmin launch threshold, held at the oracle value; with oro_wind_ramp_width > 0 the drag is smooth in it, but it is a protocol constant, not a trained closure",
            "oro_min_h": "enters only a hard on/off comparison, so the drag is piecewise-constant in it and its gradient is identically zero (review F4; Hines launch_p precedent)",
            "oro_wind_ramp_width": "numerics: smooth-switch width of the U > oro_min_wind launch gate (RULE 5, #2241), same value as LindzenConfig",
            "sgh_default": "default subgrid-orography stddev (default 0 = no oro waves); a per-column boundary input supplied by the dataset, not a trained scalar",
        },
        "params": {
        },
    },
    "GWDMLEmulatorConfig": {
        "scheme_key": "atm.gwd.GWDMLEmulatorConfig",
        "excluded": {
            "norm_u": "input feature-normalisation wind scale; a preprocessing constant for the MLP, not a physical closure",
            "norm_T": "input feature-normalisation temperature scale; a preprocessing constant for the MLP, not a physical closure",
            "norm_z": "input feature-normalisation height scale; a preprocessing constant for the MLP, not a physical closure",
        },
        "params": {
        },
    },
    "HinesConfig": {
        "scheme_key": "atm.gwd.HinesConfig",
        "excluded": {
            "launch_p": "selects a launch level INDEX by argmin, so the drag is piecewise-constant in it and not usefully differentiable (E3SM selects kbotbg statically at init)",
            "f1": "Hines/McLandress closure constant, fixed by the reference (LMDZ hines_setup)",
            "f2": "Hines/McLandress closure constant, fixed by the reference (LMDZ hines_setup)",
            "f3": "Hines/McLandress closure constant, fixed by the reference (LMDZ hines_setup)",
            "kstar_min": "Hines/McLandress horizontal-wavenumber constant, fixed by the reference (LMDZ hines_setup)",
            "kstar_max": "Hines/McLandress horizontal-wavenumber constant, fixed by the reference (LMDZ hines_setup)",
            "smooth_sharpness": "smoothing width of the differentiable switch forms; numerics, not a closure",
        },
        "params": {
            # --- launch source spectrum (Hines 1997) ---
            "total_rms_wind": {"units": "m/s", "bounds": (0.25, 4.0), "tunable_tier": 1, "transform": "sigmoid", "category": "source_spectrum", "reference": "Hines (1997) launch rms wind; LMDZ rmscon = 1.0", "shape": None},
        },
    },
    "LindzenConfig": {
        "scheme_key": "atm.gwd.LindzenConfig",
        "excluded": {
            "Fr_sharpness": "p-norm exponent of the smooth min(taudmp, tausat), the tendency limiters, dscal/diffusivity and the launch Froude cap (#2241); a differentiability/smoothing width, not a closure",
            "crit_level_sharpness": "sigmoid sharpness of the smooth critical-level filter; a differentiability/smoothing width, not a closure",
            "crit_level_floor": "signed source-projected wind U_proj (NOT a wind magnitude) at which the smooth critical-level filter is half-on; a smoothing/regulariser offset, not a closure",
            "oro_wind_ramp_width": "numerics: smooth-switch width of the U > oro_min_wind launch gate (RULE 5), value decided by codex+GLM (#2241)",
            "umcfac_abs_width": "numerics: width of the smooth |c - u| in the umcfac tendency limit (RULE 5, #2241; 0 = E3SM's |x|), value voted by Claude+GLM+codex",
            "taumin_ramp_width": "numerics: width [Pa] of the smooth taumin stress zeroing (RULE 5, #2241; 0 = E3SM's hard zeroing), value voted by Claude+GLM+codex",
            "umcfac_sign_width": "numerics: width of the smooth sign(c - u) of the limited tendency (RULE 5, #2241; 0 = E3SM's sign), value voted by Claude+GLM+codex",
        },
        "params": {
            # --- orographic launch amplitude ---
            "h_topo": {"units": "m", "bounds": (50.0, 2000.0), "tunable_tier": 1, "transform": "sigmoid", "category": "orographic", "reference": "E3SM gw_oro sgh: subgrid orographic stddev (hdsp = 2*sgh) for columns without h_topo_col", "shape": None},
            # --- saturation / wave breaking ---
            "fcrit2": {"units": "1", "bounds": (0.5, 2.0), "tunable_tier": 1, "transform": "sigmoid", "category": "saturation", "reference": "Lindzen (1981) / E3SM fcrit2: critical Froude number squared (effkwv = kwv*fcrit2, gw_common.F90:153; launch Froude cap, gw_oro.F90)", "shape": None, "legacy_name": "critical_Fr"},
            # --- tendency limiters ---
            "tndmax_per_day": {"units": "m/s/day", "bounds": (100.0, 1000.0), "tunable_tier": 3, "transform": "sigmoid", "category": "damping", "reference": "E3SM gw_common tendency ceiling (orographic)", "shape": None},
            "umcfac": {"units": "1", "bounds": (0.1, 0.9), "tunable_tier": 3, "transform": "sigmoid", "category": "damping", "reference": "E3SM gw_common umcfac no-reversal limiter", "shape": None},
        },
    },
    "McFarlaneConfig": {
        "scheme_key": "atm.gwd.McFarlaneConfig",
        "excluded": {
            "crit_level_floor": "signed source-projected wind U_proj (NOT a wind magnitude) at which the smooth critical-level filter is half-on; a smoothing/regulariser offset, not a closure",
            "crit_level_sharpness": "sigmoid sharpness of the smooth critical-level filter; a differentiability/smoothing width, not a closure",
            "min_wind_sharpness": "sigmoid sharpness of the smooth min-wind activation; a differentiability/smoothing width, not a closure",
            "softmin_sharpness": "p of the p-norm smooth min of the saturation cap min(taudmp, tausat) and of the umcfac / tndmax tendency limiters; a differentiability/smoothing width, not a closure",
            "umcfac_abs_width": "numerics: width of the smooth |ubm| in the umcfac tendency limit (RULE 5, #2546; 0 = CAM's |x|), E3SM value voted by Claude+GLM+codex",
            "umcfac_sign_width": "numerics: width of the smooth sign(-ubm) of the limited tendency (RULE 5, #2546; 0 = CAM's sign), E3SM value voted by Claude+GLM+codex",
            "taumin_ramp_width": "numerics: width [Pa] of the smooth taumin stress zeroing (RULE 5, #2546; 0 = CAM's hard zeroing), E3SM value voted by Claude+GLM+codex",
        },
        "params": {
            # --- orographic launch amplitude / efficiency ---
            "G_0": {"units": "1", "bounds": (0.1, 2.0), "tunable_tier": 1, "transform": "sigmoid", "category": "orographic", "reference": "McFarlane (1987)/Palmer et al. (1986) launch-flux factor E", "shape": None},
            "efficiency": {"units": "1", "bounds": (0.0, 1.0), "tunable_tier": 1, "transform": "sigmoid", "category": "efficiency", "reference": "McFarlane (1987) breaking efficiency", "shape": None},
            "effgw_oro": {"units": "1", "bounds": (0.0, 1.0), "tunable_tier": 1, "transform": "sigmoid", "category": "efficiency", "reference": "CAM gw_drag effgw_oro", "shape": None},
            "h_topo": {"units": "m", "bounds": (50.0, 2000.0), "tunable_tier": 1, "transform": "sigmoid", "category": "orographic", "reference": "McFarlane (1987) subgrid topographic height", "shape": None},
            # --- saturation / wave breaking ---
            "fcrit2": {"units": "1", "bounds": (0.5, 2.0), "tunable_tier": 2, "transform": "sigmoid", "category": "saturation", "reference": "McFarlane (1987); E3SM fcrit2 Froude cap", "shape": None},
            "envelope_scale": {"units": "1", "bounds": (0.25, 4.0), "tunable_tier": 2, "transform": "sigmoid", "category": "saturation", "reference": "McFarlane (1987) vertical envelope scale", "shape": None},
            "directional_spread": {"units": "1", "bounds": (0.25, 4.0), "tunable_tier": 2, "transform": "sigmoid", "category": "source_spectrum", "reference": "McFarlane (1987) multi-directional spreading factor", "shape": None},
            # --- source activation / clips / tendency limiters ---
            "min_wind": {"units": "m/s", "bounds": (0.5, 6.0), "tunable_tier": 2, "transform": "sigmoid", "category": "orographic", "reference": "McFarlane (1987) minimum source-level wind", "shape": None},
            "tndmax_per_day": {"units": "m/s/day", "bounds": (100.0, 1000.0), "tunable_tier": 3, "transform": "sigmoid", "category": "damping", "reference": "CAM6 gw_common tndmax = 400 m/s/day (cam_cesm2_1_rel_60)", "shape": None},
            "umcfac": {"units": "1", "bounds": (0.1, 0.9), "tunable_tier": 3, "transform": "sigmoid", "category": "damping", "reference": "CAM6 gw_common umcfac no-reversal limiter", "shape": None},
        },
    },
    "CAM6RidgeConfig": {
        "scheme_key": "atm.gwd.CAM6RidgeConfig",
        "excluded": {
            "softmin_sharpness": "p of the p-norm smooth min (displacement caps, min(tauoro, tausat), the profile's stress cap, the tendency limiters); a differentiability/smoothing width, not a closure",
            "crit_level_sharpness": "sigmoid sharpness of the smooth critical-level filter; a differentiability/smoothing width, not a closure",
            "crit_level_floor": "offset of the smooth critical-level sign tests (CAM c = 0); a smoothing/regulariser offset, not a closure",
            "m2_gate_sharpness": "sigmoid sharpness of the smooth m2src > orom2min gate; a differentiability/smoothing width, not a closure",
            "frx_ramp_width": "width of the C1 clip of the Fr2(Frx) ramp; a differentiability/smoothing width, not a closure",
            "height_clip_sharpness": "sharpness of the C1 max(., 0) of the flow-diversion / linear-wave heights; a differentiability/smoothing width, not a closure",
            "orohmin_m": "minimum ridge height for any drag (CAM gw_rdg_orohmin); a numerics floor on static ridge data",
            "orostratmin": "minimum interface N for the source saturation stress (CAM gw_rdg_orostratmin); a numerics floor that cannot bind above gw_prof's n2min",
            "orom2min": "minimum normalised vertical wavenumber squared for wave behaviour (CAM gw_rdg_orom2min); a regime threshold of the numerics, not a closure",
            "umcfac_abs_width": "numerics: width of the smooth |ubm| in the umcfac tendency limit (RULE 5; 0 = CAM's |x|), McFarlane's value, voted A/A/A author/GLM/codex 2026-12-04",
            "umcfac_sign_width": "numerics: width of the smooth sign(-ubm) of the limited tendency (RULE 5; 0 = CAM's sign), McFarlane's value, voted A/A/A 2026-12-04",
            "taumin_ramp_width": "numerics: width [Pa] of the smooth taumin stress zeroing (RULE 5; 0 = CAM's hard zeroing), McFarlane's value, voted A/A/A 2026-12-04",
            "effgw_rdg_max": "upper cap on the per-ridge area-fraction efficiency (CAM effgw_rdg_beta_max); a cap, not a closure",
        },
        "params": {
            # --- efficiency / low-level drag ---
            "effgw_rdg": {"units": "1", "bounds": (0.0, 2.0), "tunable_tier": 1, "transform": "sigmoid", "category": "efficiency", "reference": "CAM6 effgw_rdg_beta (build-namelist: 1.0)", "shape": None},
            "cd_llb": {"units": "1", "bounds": (0.0, 4.0), "tunable_tier": 2, "transform": "sigmoid", "category": "orographic", "reference": "CAM6 rdg_beta_cd_llb low-level flow-diversion drag coefficient (1.0)", "shape": None},
            # --- dividing-streamline regime (DS2017) ---
            "c_gammamax": {"units": "1", "bounds": (0.0, 4.0), "tunable_tier": 2, "transform": "sigmoid", "category": "orographic", "reference": "CAM6 gw_rdg_C_GammaMax max ratio Fr2:Fr1 - 1 (2.0)", "shape": None},
            "frx0": {"units": "1", "bounds": (1.0, 2.9), "tunable_tier": 3, "transform": "sigmoid", "category": "orographic", "reference": "CAM6 gw_rdg_Frx0 (2.0)", "shape": None},
            "frx1": {"units": "1", "bounds": (2.95, 6.0), "tunable_tier": 3, "transform": "sigmoid", "category": "orographic", "reference": "CAM6 gw_rdg_Frx1 (3.0)", "shape": None},
            # CAM's value is the physical ceiling, on the bound: a sigmoid cannot seed it.
            "fr_c": {"units": "1", "bounds": (0.5, 1.0), "tunable_tier": 0, "transform": "sigmoid", "category": "saturation", "reference": "CAM6 gw_rdg_Fr_c critical inverse Froude number (1.0 with do_divstream; must be <= 1)", "shape": None},
            # --- diffusion / tendency limiters ---
            "prndl": {"units": "1", "bounds": (0.1, 1.0), "tunable_tier": 3, "transform": "sigmoid", "category": "damping", "reference": "CAM6 gw_prndl inverse Prandtl number with use_gw_rdg_beta (build-namelist: 0.5)", "shape": None},
            "tndmax_per_day": {"units": "m/s/day", "bounds": (100.0, 1000.0), "tunable_tier": 3, "transform": "sigmoid", "category": "damping", "reference": "CAM6 gw_common tndmax = 400 m/s/day (cam_cesm2_1_rel_60)", "shape": None},
            "umcfac": {"units": "1", "bounds": (0.1, 0.9), "tunable_tier": 3, "transform": "sigmoid", "category": "damping", "reference": "CAM6 gw_common umcfac no-reversal limiter", "shape": None},
        },
    },
    "PrognosticSpectralConfig": {
        "scheme_key": "atm.gwd.PrognosticSpectralConfig",
        "excluded": {
            "breaking_sharpness": "sigmoid sharpness of the breaking transition; a differentiability/smoothing width, not a closure",
            "direction_sign_width": "tanh width of the smooth sign(c - U_launch) launch-fixed directional deposition factor; a differentiability/smoothing width, not a closure",
        },
        "params": {
            # --- launch source spectrum ---
            "launch_flux": {"units": "Pa", "bounds": (1.0e-4, 1.0e-2), "tunable_tier": 1, "transform": "sigmoid", "category": "momentum_flux", "reference": "prognostic-spectral scheme launch momentum flux", "shape": None},
            # --- saturation / wave breaking ---
            "breaking_threshold": {"units": "1", "bounds": (0.5, 2.0), "tunable_tier": 1, "transform": "sigmoid", "category": "saturation", "reference": "Lindzen (1981) Froude breaking threshold", "shape": None},
            # --- prognostic relaxation timescale ---
            "tau_decay": {"units": "s", "bounds": (3.6e3, 2.592e5), "tunable_tier": 2, "transform": "sigmoid", "category": "damping", "reference": "prognostic-spectral relaxation timescale", "shape": None},
        },
    },
    "RayleighConfig": {
        "scheme_key": "atm.gwd.RayleighConfig",
        "excluded": {
            "sponge_sharpness": "smoothing width of the sponge cutoff (numerics, RULE 5), not physics",
        },
        "params": {
            # --- boundary-layer Rayleigh drag ---
            "k_max": {"units": "1/s", "bounds": (1.0e-6, 1.0e-4), "tunable_tier": 1, "transform": "sigmoid", "category": "damping", "reference": "Held & Suarez (1994) boundary-layer drag rate", "shape": None},
            "sigma_b": {"units": "1", "bounds": (0.5, 0.95), "tunable_tier": 2, "transform": "sigmoid", "category": "damping", "reference": "Held & Suarez (1994) boundary-layer top sigma", "shape": None},
            # --- upper sponge ---
            "sponge_k": {"units": "1/s", "bounds": (1.0e-6, 1.0e-4), "tunable_tier": 1, "transform": "sigmoid", "category": "damping", "reference": "Polvani & Kushner (2002) sponge rate; Isca damping_driver rfactr", "shape": None},
            "sponge_pbottom_Pa": {"units": "Pa", "bounds": (1.0, 1.0e4), "tunable_tier": 2, "transform": "sigmoid", "category": "damping", "reference": "Polvani & Kushner (2002) sponge bottom; Isca damping_driver sponge_pbottom", "shape": None, "legacy_name": "sponge_top"},
        },
    },
}


from legoesm.atmosphere.physics.gravity_wave_drag.ifs_wms import IFSWMSConfig, icon_wms_config

class RayleighConfig(NamedTuple):
    """Configuration for Rayleigh friction drag.

    Fields
    ------
    k_max : float
        Maximum drag coefficient [1/s] (default 1/(1*86400)).
    sigma_b : float
        Boundary layer top sigma level (default 0.7).
    sponge_pbottom_Pa : float
        Sponge bottom pressure [Pa], Isca ``sponge_pbottom`` (default 50).
        Replaces the former sigma field ``sponge_top`` (units differ; not
        convertible by a factor).
    sponge_k : float
        Sponge rate at p -> 0 [1/s], Isca ``rfactr`` (default 1/(0.5*86400)).
    sponge_sharpness : float
        Sharpness of the C1 cutoff at p = sponge_pbottom_Pa (default 100 =
        width 0.01 in (p_sb - p)/p_sb); ``inf`` = Isca's hard form.
    """
    k_max: float = 1.0 / 86400.0
    sigma_b: float = 0.7
    sponge_pbottom_Pa: float = 50.0
    sponge_k: float = 1.0 / (0.5 * 86400.0)
    sponge_sharpness: float = 100.0


class LindzenConfig(NamedTuple):
    """Configuration for the Lindzen-saturation orographic GWD (``lindzen.py``,
    the E3SM v3.0.1 orographic-only ``gw_oro_src`` + ``gw_drag_prof`` path).

    Fields
    ------
    h_topo : float
        Subgrid orographic standard deviation ``sgh`` [m] used in every column
        when no per-column ``h_topo_col`` is passed (default 500).  E3SM
        displaces ``hdsp = 2*sgh``.  KNOWN LIMITATION (user
        decision 2026-10-28: keep 500 m): the knob is partly inert.  At 500 m,
        4 of the 16 drag columns of the E3SM oracle fixture barely respond to
        it (measured: a +10 % ``h_topo`` changes du_dt by < 0.5 % there and
        by 1-81 % in the other 12).  The only committed Lindzen runs (AIMIP
        stage-1 sweep, Gaussian lane, no subgrid-orography file) use this
        scalar.
    k_wave : float
        Horizontal wavenumber [1/m], E3SM ``kwv`` (default ``2*pi/100e3``, the
        value the oracle audit ran; E3SM's own parameter is ``6.28e-5``).
    fcrit2 : float
        Critical Froude number squared (E3SM ``fcrit2``): scales the saturation
        stress (``effkwv = kwv*fcrit2``, gw_common.F90:153), the launch Froude
        cap ``fcrit2*(U/N)^2`` and the orographic-only tendency cap.  Default 1.
    Fr_sharpness : float
        Exponent p of the p-norm smooth ``min(taudmp, tausat)`` =
        ``(taudmp^-p + tausat^-p)^(-1/p)`` (default 20.0); the same p smooths
        the tendency limiters, ``dscal``, the diffusivity ``max`` and the
        launch Froude cap (#2241).  Exact E3SM ``min``/``max`` at infinite
        sharpness.
    crit_level_sharpness : float
        Sigmoid sharpness [s/m] of the smooth critical-level test (default
        10.0): the saturation stress is multiplied by a smooth XNOR of the two
        ``ubi - crit_level_floor`` sign tests across the layer (E3SM
        gw_common.F90:485 zeroes it where ``ubi`` changes sign; exact at
        infinite sharpness with ``crit_level_floor = 0``).
    crit_level_floor : float
        Signed projected wind [m/s] at which the smooth critical-level test is
        centred (default 0.5); E3SM is 0 (c = 0).
    tndmax_per_day : float
        Tendency ceiling [m/s/day] (default 500.0, E3SM ``tndmax`` for
        orographic-only, gw_common.F90:161).
    umcfac : float
        Maximum fraction of ``|c - ubm|`` (c = 0) the wind may change per step
        (default 0.5, E3SM ``umcfac``).
    oro_wind_ramp_width : float
        Width [m/s] of the smooth ``U > oro_min_wind`` (2 m/s) launch gate
        (default 0.5, RULE 5, #2241): the launch stress is multiplied by
        ``smoothstep_quintic((U - 2)/w)``, exactly 0 at and below 2 m/s and
        exact from 2.5 m/s.  ``0.0`` is E3SM's hard gate (the stress jumps
        from tau(2 m/s) to 0).  The mountain-height gate (``hdsp > 10 m``) and
        the 1 Pa pressure floors stay hard: they are static (orography; the
        model-top interface), not model state.
    umcfac_abs_width : float
        Width [m/s] of the smooth ``|c - u|`` in the ``umcfac`` tendency limit
        ``umcfac*|c - u|/dt`` (RULE 5, #2241; default 0.01, Claude/GLM/codex
        vote 3-0): ``(c-u)*tanh((c-u)/w)``, 0 at a critical level, never above
        ``|c - u|``.  ``0.0`` is E3SM's ``abs``, whose kink at a critical
        level propagates down through the re-derived stress.
    umcfac_sign_width : float
        Width [m/s] of the smooth ``sign(c - u)`` the limited tendency takes,
        ``tanh((c-u)/ws)`` (RULE 5, #2241; default 1e-3, vote 3-0: with the
        smooth ``|c - u|`` alone the signed tendency is ~ ``x|x|/w``, C1 but
        not C2; 1e-3 leaves the oracle gap of the smooth ``|c - u|``
        unchanged, 0.01 raised it to 2.6e-2).  ``0.0`` is E3SM's ``sign``.
    taumin_ramp_width : float
        Width [Pa] of the smooth ``taumin`` zeroing of ``tausat``/``taudmp``
        (RULE 5, #2241; default 1e-10 = ``taumin``, vote 3-0): the stress is
        multiplied by ``smoothstep_quintic((tau - taumin)/w)``, exactly 0 at and
        below ``taumin`` and exact from ``taumin + w``.  ``0.0`` is E3SM's
        hard zeroing (a jump of ``taumin``).
    """
    h_topo: float = 500.0
    k_wave: float = 2.0 * math.pi / 100e3
    fcrit2: float = 1.0
    Fr_sharpness: float = 20.0
    crit_level_sharpness: float = 10.0
    crit_level_floor: float = 0.5
    tndmax_per_day: float = 500.0
    umcfac: float = 0.5
    oro_wind_ramp_width: float = 0.5
    umcfac_abs_width: float = 0.01
    umcfac_sign_width: float = 1.0e-3
    taumin_ramp_width: float = 1.0e-10


class McFarlaneConfig(NamedTuple):
    """Configuration for the CAM6 ``gw_oro`` orographic GWD (``mcfarlane``).

    Defaults are the CAM6 (cam_cesm2_1_rel_60) values; see ``mcfarlane.py``
    for the algorithm and the smoothing fields' hard-switch limits.

    Fields
    ------
    h_topo : float
        Sub-grid topographic height [m] (default 500).
    k_wave : float
        Horizontal wavenumber [1/m] (default 2*pi/100e3).
    G_0 : float
        Dimensionless launch-flux efficiency factor (default 0.5).
        The orographic launch stress is
        ``tau_0 = G_0 * rho * N * k * h^2 * U`` [Pa] — ``G_0`` is the
        dimensionless prefactor; the dimensional content comes from the
        thermodynamics / wind / wavenumber.  (Earlier docstring labeled
        ``G_0`` as Pa, which combined with the missing ``k_wave`` factor
        in the formula produced stress with the wrong units.)
    efficiency : float
        Breaking efficiency (default 0.5).
    min_wind : float
        Minimum wind for wave activity [m/s] (default 2.0).
    envelope_scale : float
        Vertical envelope scale (default 1.0).
    directional_spread : float
        Multi-directional spreading factor (default 1.0).
    min_wind_sharpness : float
        Sigmoid sharpness for the smooth ``U > min_wind`` activation
        (default 20.0).  Higher values approach a hard step.
    softmin_sharpness : float
        Exponent p of the p-norm smooth min (default 50.0): the smooth form
        of CAM's ``tau = min(taudmp, tausat)``,
        ``(taudmp^-p + tausat^-p)^(-1/p)`` (the Lindzen form, #2241); never
        above either stress, exact ``min`` as p -> inf.  The same p smooths
        the ``umcfac`` and ``tndmax`` tendency limiters (#2241).
    fcrit2 : float
        Critical Froude number squared (default 1.0, CAM ``fcrit2``).  Used in
        the McFarlane (1987) / E3SM ``gw_oro_src`` displacement-height cap
        ``min(h_disp^2, fcrit2*(U/N)^2)`` (gw_oro.F90:166; ``h_disp`` per the
        resolved ``use_e3sm_hdsp``: E3SM's ``2*sgh`` when active, ``h``
        otherwise) so the
        launched streamline-displacement amplitude saturates at the Fr = 1
        marginal-instability value rather than the raw orographic height.
    use_e3sm_hdsp : bool | str
        Streamline-displacement convention: one of ``False`` | ``True`` |
        ``"auto"`` (default ``"auto"``; any other value raises at the scheme
        entry).  ``True`` forms the displacement as E3SM does — ``hdsp =
        2*sgh`` (gw_oro.F90:117), i.e. the launch cap becomes ``min((2h)^2,
        fcrit2*(U/N)^2)`` — closing the declared ~4x launch-amplitude
        departure (exactly 4x below the Froude cap, equal above it, 1-4x in
        the band between; with ``G_0 = 0.5`` = E3SM ``oroko2`` the launch is
        then EXACTLY ``gw_oro_src``).  ``False`` keeps the legacy direct-``h``
        displacement (``h_topo`` effectively a tuned amplitude).  ``"auto"``
        (the production-faithfulness default since 2026-07-19) resolves per
        input shape: the E3SM doubling when a real per-column ``h_topo_col``
        is wired (``grid.subgrid_topo_stddev``), the legacy displacement on
        the scalar ``config.h_topo`` fallback — because quadrupling a uniform
        500 m pseudo-mountain would silently quadruple drag over OCEAN (no
        landfrac factor in this scheme).  ``True`` on the scalar fallback
        still raises for the same reason.
    use_depth_averaged_source : bool
        When ``True`` the source ``rho``/``N``/``U`` and the wave direction
        come from E3SM's dp-weighted low-level averages over the levels the
        mountain penetrates (``hdsp > sqrt(zm[k]*zm[k+1])``, the shared
        ``oro_source.depth_averaged_oro_source``; gw_oro.F90:119-145), the
        launch wind is the depth-averaged magnitude, and — as in E3SM, where
        tau is held CONSTANT from the surface up to ``src_level``
        (gw_oro.F90:178-186) — NO drag deposits inside the source region.
        Default ``False`` keeps the legacy bottom-midpoint source (surface
        ``rho``/``N``/``U``, deposition allowed from the bottom level).  The
        displacement entering the penetration test follows ``use_e3sm_hdsp``
        (``2*h`` when set, ``h`` otherwise); the oracle-faithful combination
        is both flags ON.  Closes the declared surface-only-source departure
        (PBL-contaminated N/U; nocturnal weak surface wind killing a launch
        a real 700-1400 m average would sustain; spurious low-level
        deposition).  ``True`` DEFAULT since 2026-07-17 (AMIP A/B: stable,
        small deltas; oracle behavior).
    crit_level_sharpness : float
        Sigmoid sharpness [s/m] of the smooth critical-level test (default
        10.0).  CAM6 zeroes the saturation stress of a layer whose interface
        projected winds ``ubi`` differ in sign (gw_common.F90 ``(ubmc > 0)
        .eqv. (ubi(k+1) > c)``, c = 0), so the residual stress is DEPOSITED
        in that layer.  Each sign test is relaxed to
        ``sigmoid(crit_level_sharpness*(ubi - crit_level_floor))`` and the
        two are combined as a smooth XNOR multiplying ``tausat``; the hard
        limit (sharpness -> inf, floor -> 0) is CAM's test exactly.
    crit_level_floor : float
        Offset [m/s] of the two smoothed sign tests (default 0.0 = CAM's
        orographic phase speed ``c = 0``, gw_common.F90:485 in
        cam_cesm2_1_rel_60).
    tndmax_per_day : float
        Absolute ceiling on ``|du/dt|`` [m/s/day] (default 400.0, CAM6
        ``tndmax = 400/86400`` in cam_cesm2_1_rel_60 gw_common.F90, applied
        to the summed tendency with ``gw_apply_tndmax = .true.``).
    umcfac : float
        Maximum fraction of ``|c - U_proj|`` the wind may change per step
        (default 0.5, CAM ``umcfac``; gw_common.F90:642).  Prevents the
        single-step tendency from reversing the wind past the phase speed.
    effgw_oro : float
        Orographic gravity-wave efficiency (default 0.125, CAM
        ``effgw_oro``, namelist_defaults_cam.xml non-WACCM L32).  Scales the
        stress profile after propagation (``tau *= effgw``); with a land
        fraction the per-column efficiency is ``effgw_oro*landfrac`` (issue
        #1712).
    umcfac_abs_width : float
        Width [m/s] of the smooth ``|ubm|`` in the ``umcfac`` tendency limit
        ``umcfac*|0 - ubm|/dt``: ``x*tanh(x/w)`` (RULE 5, #2546; default 0.01,
        the E3SM value of #2241).  ``0.0`` is CAM's ``abs``, kinked where
        the projected wind changes sign.
    umcfac_sign_width : float
        Width [m/s] of the smooth sign the limited tendency takes,
        ``tanh(-ubm/ws)`` (RULE 5, #2546; default 1e-3, the E3SM value).
        ``0.0`` is CAM's ``sign``.
    taumin_ramp_width : float
        Width [Pa] of the smooth ``taumin`` zeroing of ``tausat``/``taudmp``
        (RULE 5, #2546; default 1e-10 = ``taumin``, the E3SM value):
        ``tau*smoothstep_quintic((tau - taumin)/w)``.  ``0.0`` is CAM's hard
        zeroing (a jump of ``taumin``).
    """
    h_topo: float = 500.0
    k_wave: float = 2.0 * math.pi / 100e3
    G_0: float = 0.5
    efficiency: float = 0.5
    min_wind: float = 2.0
    envelope_scale: float = 1.0
    directional_spread: float = 1.0
    min_wind_sharpness: float = 20.0
    softmin_sharpness: float = 50.0
    fcrit2: float = 1.0
    use_e3sm_hdsp: bool | str = "auto"
    use_depth_averaged_source: bool = True
    crit_level_sharpness: float = 10.0
    crit_level_floor: float = 0.0
    tndmax_per_day: float = 400.0
    umcfac: float = 0.5
    effgw_oro: float = 0.125
    umcfac_abs_width: float = 0.01
    umcfac_sign_width: float = 1.0e-3
    taumin_ramp_width: float = 1.0e-10


class CAM6RidgeConfig(NamedTuple):
    """Configuration for the CAM6 ridge orographic GWD (``cam6_ridge``).

    Defaults are the CAM6 f09 L32 (cam_cesm2_1_rel_60) namelist values; see
    ``cam6_ridge.py`` for the algorithm, the CAM branches that are not
    ported and each smoothing field's hard-switch limit.

    Fields
    ------
    n_rdg : int
        Ridges used per column (CAM ``n_rdg_beta`` = 10 of the file's 16).
    effgw_rdg, effgw_rdg_max : float
        Efficiency and its cap; the per-ridge efficiency is
        ``min(effgw_rdg_max, effgw_rdg*hwdth*clngt/gbxar)`` (CAM 1.0, 1.0).
    cd_llb : float
        Low-level flow-diversion drag coefficient (CAM ``rdg_beta_cd_llb``).
    c_gammamax, frx0, frx1, fr_c : float
        Dividing-streamline regime: ``Fr2 = fr_c*(1 + c_gammamax*anixy*ramp)``,
        ``ramp = clip((frx1 - Frx)/(frx1 - frx0), 0, 1)`` (CAM 2, 2, 3, 1).
    orohmin_m, orostratmin, orom2min : float
        CAM limiters: minimum ridge height [m], interface N [1/s] and
        normalised vertical wavenumber squared for wave behaviour.
    prndl : float
        Inverse Prandtl number of the gravity-wave diffusion (CAM 0.5 with
        the ridge scheme).
    tndmax_per_day, umcfac : float
        Tendency limiters, as ``McFarlaneConfig``.
    softmin_sharpness, crit_level_sharpness, crit_level_floor : float
        Smoothing shared with ``McFarlaneConfig`` (same values; hard limit
        1e12, 1e12, 0).
    m2_gate_sharpness : float
        Sigmoid sharpness of the ``m2src > orom2min`` gate (default 50;
        ``math.inf`` = CAM's step).
    frx_ramp_width : float
        Width, in ramp units, of the C1 clip of the ``Fr2(Frx)`` ramp
        (default 0.1; 0 = CAM's clip).
    height_clip_sharpness : float
        Sharpness [1/m] of the C1 ``max(., 0)`` of the flow-diversion and
        linear-wave heights (default 1; ``math.inf`` = CAM's ``max``).
    umcfac_abs_width, umcfac_sign_width : float
        Widths [m/s] of the smooth ``|0 - ubm|`` and ``sign(0 - ubm)`` of the
        umcfac tendency limit (``x*tanh(x/w)``, ``tanh(x/w)``; 0 = CAM's
        ``abs`` and sign).  McFarlane's values (votes A/A/A 2026-12-04).
    taumin_ramp_width : float
        Width [Pa] of the smooth zeroing of stresses at or below taumin
        (1e-10 Pa; 0 = CAM's hard zeroing).  McFarlane's value.
    """
    n_rdg: int = 10
    effgw_rdg: float = 1.0
    effgw_rdg_max: float = 1.0
    cd_llb: float = 1.0
    c_gammamax: float = 2.0
    frx0: float = 2.0
    frx1: float = 3.0
    fr_c: float = 1.0
    orohmin_m: float = 0.01
    orostratmin: float = 0.002
    orom2min: float = 0.1
    prndl: float = 0.5
    tndmax_per_day: float = 400.0
    umcfac: float = 0.5
    softmin_sharpness: float = 50.0
    crit_level_sharpness: float = 10.0
    crit_level_floor: float = 0.0
    m2_gate_sharpness: float = 50.0
    frx_ramp_width: float = 0.1
    height_clip_sharpness: float = 1.0
    umcfac_abs_width: float = 0.01
    umcfac_sign_width: float = 1.0e-3
    taumin_ramp_width: float = 1.0e-10


class HinesConfig(NamedTuple):
    """Configuration for the Hines (1997) Doppler-spread scheme (LMDZ r5891
    ``hines_gwd.f90`` port; defaults = LMDZ ``hines_setup`` / driver values).

    Fields
    ------
    total_rms_wind : float
        Total rms gravity-wave wind at the launch level [m/s] (LMDZ
        ``rmscon = 1.0``).
    f1, f2, f3 : float
        Hines closure factors (LMDZ 1.5, 0.3, 1.0): Doppler-spread cutoff
        (f1), turbulent cutoff (f2), molecular cutoff (f3).
    kstar_min, kstar_max : float
        Horizontal wavenumber ``k* = kstar_min / (cos(lat) + kstar_min /
        kstar_max)`` [1/m] (LMDZ 1e-5, 1e-4).
    smooth_sharpness : float
        Sharpness of the smooth forms of the oracle's hard switches, on
        dimensionless ratios (100 = 0.01 relative width); ``math.inf`` = the
        oracle's exact hard forms.
    launch_p : float
        Launch pressure [Pa], default 700 hPa, legal range
        ``HINES_LAUNCH_P_RANGE_PA``: the spectrum is launched at the level
        nearest ``launch_p`` in each column (LMDZ launches at the fixed level
        third from the bottom; a near-surface launch is not offered).  A
        column whose nearest level is its lowest level gets no source.
    """
    total_rms_wind: float = 1.0
    f1: float = 1.5
    f2: float = 0.3
    f3: float = 1.0
    kstar_min: float = 1.0e-5
    kstar_max: float = 1.0e-4
    smooth_sharpness: float = 100.0
    launch_p: float = 7.0e4


class PrognosticSpectralConfig(NamedTuple):
    """Configuration for prognostic spectral GWD.

    Fields
    ------
    n_azimuths : int
        Number of azimuthal directions (default 4).
    n_wavenumbers : int
        Number of spectral bins (default 20).
    k_min : float
        Minimum horizontal wavenumber [1/m] (default 2*pi/100e3).
    k_max : float
        Maximum horizontal wavenumber [1/m] (default 2*pi/1e3).
    launch_flux : float
        Source momentum flux [Pa] (default 1e-3).
    breaking_threshold : float
        Froude threshold for wave breaking (default 1.0).
    breaking_sharpness : float
        Sigmoid sharpness for breaking transition (default 10.0).
    direction_sign_width : float
        Width [m/s] of the smooth ``tanh((c - U_launch)/width)`` directional
        sign factor in the stress deposition (default 1.0).  A differentiable
        stand-in for ``sign(c - U_launch)`` evaluated at the LAUNCH (surface)
        level and held FIXED with height (F-GWD-1); small against typical
        intrinsic phase speeds (O(1-100 m/s)) so the sign saturates to +-1
        except within ~1 m/s of a launch-level critical line.
    tau_decay : float
        Relaxation timescale for prognostic spectrum [s] (default 86400).
    thermal_tendency : bool
        If True, return the diagnosed kinetic-energy-to-thermal tendency.
        Set False for SCM realism sweeps where prognostic-spectral momentum
        deposition is exercised but its currently unvalidated energetics must
        not cool/heat the thermodynamic column.
    """
    n_azimuths: int = 4
    n_wavenumbers: int = 20
    k_min: float = 2.0 * math.pi / 100e3
    k_max: float = 2.0 * math.pi / 1e3
    launch_flux: float = 1e-3
    breaking_threshold: float = 1.0
    breaking_sharpness: float = 10.0
    direction_sign_width: float = 1.0
    tau_decay: float = 86400.0
    thermal_tendency: bool = True


class E3SMOrographicConfig(NamedTuple):
    """Configuration for the E3SM/CAM orographic source (``gw_oro_src``).

    Faithful to ``components/eam/src/physics/cam/gw_oro.F90``.

    Fields
    ------
    sgh_default : float
        Default subgrid orographic standard deviation [m] used when no
        per-column ``sgh`` is supplied (default 0.0 -> no oro waves).
        ``hdsp = 2 * sgh`` is the streamline displacement height.
    oro_min_h : float
        Minimum displacement height ``hdsp`` for orographic waves [m]
        (``orohmin`` in oracle, default 10).
    oro_min_wind : float
        Minimum source-level wind for orographic waves [m/s]
        (``orovmin`` in oracle, default 2).
    oro_wind_ramp_width : float
        Width [m/s] of the smooth ``U > oro_min_wind`` launch gate (default
        0.5, RULE 5, #2241; the LindzenConfig form): launch stress times
        ``smoothstep_quintic((U - oro_min_wind)/w)``.  ``0.0`` is E3SM's hard
        gate.  The mountain-height gate stays hard (static orography).
    """
    sgh_default: float = 0.0
    oro_min_h: float = 10.0
    oro_min_wind: float = 2.0
    oro_wind_ramp_width: float = 0.5


class E3SMFrontalConfig(NamedTuple):
    """Configuration for the E3SM/CAM frontal source (``gw_cm_src``).

    Faithful to ``components/eam/src/physics/cam/gw_front.F90``.

    Fields
    ------
    taubgnd : float
        Background source strength [Pa] (default 1.5e-3, CAM ``taubgnd``).
    frontgfc : float
        Frontogenesis-function critical threshold [K^2/(m^2 s)] above which
        the frontal source launches (default 1.25e-15 — the E3SM OPERATIONAL
        namelist value, namelist_defaults_eam.xml:524; the coarse 4x5 grid
        uses 7.5e-16).  The earlier default of 1.0e-10 sat ~5 ORDERS OF
        MAGNITUDE above anything the resolved flow produces (10-day r16 AMIP
        A/B 2026-07-20: max frontgf 5.4e-15, p99 2.4e-16), so the frontal
        source could NEVER fire; 1.25e-15 sits at the observed
        distribution's tail, selecting only the strongest resolved fronts —
        exactly the CAM design intent.
    c0 : float
        Gaussian width in phase speed [m/s] (default 30.0, CAM ``c0``).
    launch_p : float
        Pressure [Pa] of the wave LAUNCH interface ``kbot`` (E3SM ``kbotbg``,
        the last reference interface above 500 hPa, gw_drag.F90:346;
        default 5.0e4).
    front_p : float
        Pressure [Pa] of the frontogenesis TRIGGER level ``kfront`` (E3SM
        ``kfront``, the layer whose top reference interface is the last one
        above 600 hPa, gw_drag.F90:417-420; default 6.0e4).  E3SM tests the trigger at ``kfront`` but launches at
        ``kbot`` — these are NOT the same level.
    front_spectrum_dc_resolution : float
        Sub-bin c-grid spacing [m/s] for the Gaussian phase-speed
        quadrature in ``gw_front_init`` (``dca``); each phase-speed bin
        of width ``dc`` is integrated over ``nint(dc/dca)`` sub-intervals
        (default 0.1, E3SM ``gw_front.F90`` ``dca``).
    effgw : float or None
        Efficiency applied to THIS source's drag (CAM ``effgw_cm``; CAM6 f09
        namelist 1.0).  ``None`` (default, byte-identical) falls back to
        ``E3SMCAMConfig.effgw`` for the single-source path; a multi-source
        ``E3SMCAMConfig.source`` ("orographic+frontal+convective") uses the
        per-source value where set so each source keeps its own CAM
        efficiency.
    latitude_taper : bool
        Apply the ``cos(lat)`` polar taper to the frontal tendencies.  E3SM
        sets this BY DYCORE (gw_drag.F90:829-833: ``do_latitude_taper =
        .not. dycore_is('UNSTRUCTURED')``): ``True`` on structured lat-lon
        grids, ``False`` on the unstructured (SE-family) dycore — which
        dycore a production campaign ran is not provable from the vendored
        tree.  legoESM's
        cubed-sphere / icosahedral / MPAS grids correspond to the
        UNSTRUCTURED branch, so the E3SM-equivalent value there is
        ``False``, which is the default here since 2026-09-17 (user decision).
        It was ``True`` — E3SM's structured branch — and that suppressed the
        drag toward the poles, exactly where the polar-night jet needs it;
        the same class of defect as the surface-launch default this repo
        already carries a rule about.  Set it ``True`` only for a genuinely
        structured lat-lon lane.
    """
    taubgnd: float = 1.5e-3
    frontgfc: float = 1.25e-15
    c0: float = 30.0
    launch_p: float = 5.0e4
    front_p: float = 6.0e4
    front_spectrum_dc_resolution: float = 0.1
    latitude_taper: bool = False
    effgw: float | None = None


class E3SMBeresConfig(NamedTuple):
    """Configuration for the E3SM/CAM Beres (2004) convective source.

    Faithful to ``components/eam/src/physics/cam/gw_convect.F90``
    (``gw_beres_src``) and the namelist defaults in ``gw_drag.F90``.

    The Beres source builds the launched phase-speed spectrum from the
    deep-convective heating profile: the heating depth ``hdepth`` and the
    maximum heating rate ``q0`` index an OFFLINE-generated mean-flux lookup
    table ``mfcc(hdepth, uh, c)`` (the ``newmfspectra*.nc`` /
    ``gw_drag_file`` netcdf, variable ``mfcc``).  That table is NOT bundled
    with this repository, so a documented analytic stand-in spectrum is used
    by default (``use_stand_in_table=True``); set ``mfcc_table`` to the real
    table array to recover bit-faithfulness with E3SM (see ``gw_beres_src``).

    Fields
    ------
    cf : float
        Heating-rate conversion factor ``CF`` (E3SM ``gw_convect_hcf``,
        default 20.0) used to scale the convective heating into the source
        amplitude ``q0 = CF * max(netdt)``.
    hdepth_scaling_factor : float
        Tunable multiplier on the diagnosed heating depth (E3SM
        ``hdepth_scaling_factor``, default 1.0).
    al : float
        Averaging length ``AL`` [m] in the source amplitude
        ``tau0 = mfcc * q0^2 / AL`` (E3SM ``AL = 1.0e5``, default 1.0e5).
    hdepth_min_km : float
        Minimum heating depth [km] for a non-zero source (E3SM ``2.5``,
        default 2.5).  Below this the column launches no convective waves.
    z_heat_max : float
        Maximum altitude [m] of the heating-depth search window (E3SM
        ``20000``, default 20000.0).
    storm_speed_min : float
        Storm-speed floor [m/s] below which the cell speed ``CS`` is zero
        (E3SM ``10``, default 10.0).
    source_wind_p : float
        Pressure [Pa] of the source-wind level ``k700`` (E3SM selects the
        layer whose top reference interface is the last one above 700 hPa,
        gw_drag.F90:453-456; default 7.0e4).  The 700 hPa winds set the
        source direction and the storm speed.
    maxh : int
        Heating-depth table dimension (E3SM ``maxh = 20``); the diagnosed
        ``hdepth`` [km] is clamped to ``[1, maxh]`` and rounded to index it.
    maxuh : int
        Mean-wind table half-dimension (E3SM ``maxuh = 40``); ``uh`` is
        clamped to ``[-maxuh, maxuh]`` and rounded to index the table.
    use_stand_in_table : bool
        Default ``False``: with no real ``mfcc_table`` the kernel RAISES
        (the stand-in launches almost nothing, so it must never run silently;
        2026-11-04).  When ``True`` (explicit opt-in) use the documented analytic stand-in
        spectrum (a normalized Gaussian in phase speed, peak ``mfcc_peak``,
        width ``mfcc_c0``) so the scheme RUNS and is testable WITHOUT the
        offline E3SM table.  This is NOT bit-faithful to Beres (2004); it
        reproduces the ALGORITHM with a clearly-labelled placeholder table.
        Set ``False`` and supply ``mfcc_table`` for the real lookup.
    mfcc_peak : float
        Peak value of the analytic stand-in ``mfcc`` spectrum
        [kg m^-1 s^-2 per (K/s)^2 ... normalized], default 1.0e-2.  Only
        used when ``use_stand_in_table=True``.
    mfcc_c0 : float
        Phase-speed width [m/s] of the analytic stand-in Gaussian
        (default 30.0).  Only used when ``use_stand_in_table=True``.
    mfcc_hdepth_growth : float
        Fractional growth of the stand-in spectrum amplitude per km of
        heating depth (default 0.05), a documented monotone surrogate for
        the real table's deepening-convection dependence.  Only used when
        ``use_stand_in_table=True``.
    effgw : float or None
        Efficiency applied to THIS source's drag (CAM ``effgw_beres_dp``;
        CAM6 f09 namelist 0.4).  ``None`` (default, byte-identical) falls
        back to ``E3SMCAMConfig.effgw``; see ``E3SMFrontalConfig.effgw``.
    mfcc_table_path : str
        Path of the offline Beres lookup-table netcdf (CAM/E3SM
        ``gw_drag_file``, e.g. ``newmfspectra40_dc25.nc``: dims ``PS``, ``MW``,
        ``HD``, variable ``mfcc``).  Empty (default) = no file; the kernel then
        follows ``use_stand_in_table``.  When set, the GWD factories load it
        once (``e3sm_cam.load_mfcc_table``) and thread it as ``mfcc_table``,
        which the kernel uses regardless of ``use_stand_in_table``.
    spectrum_shift : str
        How the looked-up spectrum is Doppler-shifted to ground-relative
        speeds: ``"circular"`` (E3SM ``cshift``, wraps the spectrum ends;
        default) or ``"end_off"`` (CAM6 ``eoshift``, shifted-in bins are
        zero).  CAM6 ``gw_convect.F90:239``.
    storm_speed_truncate : bool
        ``True`` (E3SM, default): the cell speed ``CS`` is truncated to an
        integer before it shifts ``uh`` and the spectrum.  ``False`` (CAM6):
        ``CS`` is kept real (``gw_convect.F90:217``; ``uh - CS`` real,
        ``shift = -nint(CS/dc)``).
    hd_index_rule : str
        How the heating depth picks the table row: ``"nint"`` (E3SM
        ``NINT(hdepth [km])``, half-km ties round UP; default) or
        ``"nearest_grid"`` (CAM6 ``index_of_nearest(hdepth, hd)``,
        gw_convect.F90:308-325: ``idx = 1 + count(hdepth > interfaces)`` with
        interfaces at the half-km points, so an exact tie takes the LOWER
        row).  Identical away from exact ties.
    source_level_rule : str
        Which midpoint supplies the source wind: ``"interface_below_p"``
        (default; E3SM gw_drag.F90:453-456 and CAM6 gw_drag.F90:871-874, the
        same rule): the lowest midpoint whose TOP reference interface
        (``pref_edge``) is below ``source_wind_p``, i.e. the layer
        straddling it.  ``"nearest_midpoint"`` (column-mean pressure nearest
        ``source_wind_p``) matches neither oracle and raises.
    mfcc_uh_slope : float
        Fractional change of the stand-in spectrum amplitude per (m/s) of the
        heating-region mean wind ``uh`` (default 0.0 -> uh-independent).  The
        real E3SM ``mfcc`` table depends on ``uh`` (the source spectrum tilts
        with the background wind); the default stand-in is uh-independent for
        simplicity, but a non-zero slope makes the stand-in exercise the
        ``uh`` table-column lookup (used by the oracle harness to validate
        that the ``uh_idx``/``uh_col`` mapping is correct).  Only used when
        ``use_stand_in_table=True``.
    index_round_width : float
        RULE 5 (#2545) width, in index units, of the C2 staircases
        (``core.smooth.smooth_round`` / ``smooth_trunc``) that replace E3SM's
        ``NINT``/``INT`` of traced state: the table row ``NINT(hdepth)``, the
        column ``NINT(uh)``, the cell speed ``INT(CS)``, the Doppler shift
        ``NINT(CS/dc)`` and the critical-level bins ``NINT(Umin/dc)``,
        ``NINT(Umax/dc)``; lookups and shifts blend the two neighbouring
        integers linearly.  Each was a jump in the launched spectrum (a wind
        scan found 10 kinks there, #2545).  In (0, 1]; ``0.0`` = E3SM exactly.
        At a width > 0 the ``hd_index_rule`` choice is not distinguished (the
        two rules differ only at exact half-km ties; vote 3-0).
    crit_minmax_sharpness : float
        RULE 5 (#2545) sharpness [s/m] of the log-sum-exp soft min/max of the
        projected wind over the heating range (E3SM ``Umin``/``Umax``, the
        critical-level bin bounds); default 100 (vote 3-0), overestimating
        the extremum by at most ``ln(n_levels)/100`` m/s.  ``math.inf`` =
        E3SM's ``min``/``max`` exactly.
    heating_ramp_width : float
        RULE 5 (#2569) width [K/s] of ``smoothstep_quintic(netdt/w)``, the
        per-level heating indicator that replaces E3SM's ``netdt > 0`` in the
        heating-range scan (exactly 0 for ``netdt <= 0``, 1 from ``w``).  The
        scan becomes a survival recurrence whose per-level weights feed
        hdepth, uh, q0, Umin/Umax and the expected launch interface (blended
        over two neighbouring interfaces through ``index_round_width``).
        ``0.0`` = E3SM exactly.
    q0_max_sharpness : float
        RULE 5 (#2569) sharpness [s/K] of the range-weighted log-sum-exp
        that replaces E3SM's ``q0 = max(0, netdt over the range)``; above the
        max by at most ``ln(n_range + 1)/q0_max_sharpness``.  ``math.inf`` =
        E3SM.
    hdepth_gate_width : float
        RULE 5 (#2569) width [km] of the launch-gate ramp
        ``smoothstep_quintic((hdepth - hdepth_min_km)/w + 1)``: E3SM's value at
        and above ``hdepth_min_km``, 0 below ``hdepth_min_km - w``.  ``0.0`` =
        E3SM's ``hdepth >= hdepth_min_km``.
    """
    cf: float = 20.0
    hdepth_scaling_factor: float = 1.0
    al: float = 1.0e5
    hdepth_min_km: float = 2.5
    z_heat_max: float = 20000.0
    storm_speed_min: float = 10.0
    source_wind_p: float = 7.0e4
    maxh: int = 20
    maxuh: int = 40
    use_stand_in_table: bool = False     # True = explicit opt-in to the stand-in (tests only)
    mfcc_peak: float = 1.0e-2
    mfcc_c0: float = 30.0
    mfcc_hdepth_growth: float = 0.05
    mfcc_uh_slope: float = 0.0
    effgw: float | None = None
    mfcc_table_path: str = ""
    spectrum_shift: str = "circular"
    storm_speed_truncate: bool = True
    source_level_rule: str = "interface_below_p"
    hd_index_rule: str = "nint"
    index_round_width: float = 0.1
    crit_minmax_sharpness: float = 100.0
    heating_ramp_width: float = 1.0e-7
    q0_max_sharpness: float = 1.0e8
    hdepth_gate_width: float = 0.1


class E3SMCAMConfig(NamedTuple):
    """Configuration for the faithful E3SM/CAM gravity-wave scheme.

    Drives the ``gw_prof`` + ``gw_drag_prof`` spectral solver
    (``components/eam/src/physics/cam/gw_common.F90``) and selects the
    wave source(s).  All tunables match the CAM namelist / module
    parameters; magic numbers from ``gw_common.F90`` (``dback``,
    ``taumin``, ``umcfac``, ``ubmc2mn``, ``n2min``) are kept as named
    fields here so no literal lives in the JAX body (repo rule).

    Fields
    ------
    source : str
        Wave source: ``"orographic"`` (McFarlane c=0), ``"frontal"``
        (uniform Gaussian spectrum tied to frontogenesis), ``"background"``
        or ``"convective"`` (Beres 2004 source from the deep-convective
        heating profile) — or a ``+``-joined set of them (e.g.
        ``"orographic+frontal+convective"``, the CAM6 f09 suite): each source
        runs its own ``gw_drag_prof`` solve with its own efficiency
        (``frontal.effgw`` / ``beres.effgw``, falling back to ``effgw``) and
        the tendencies are summed, as CAM's ``gw_tend`` accumulates them
        into ``ptend``.  The Beres convective source's full
        bit-faithfulness needs an offline ``mfcc`` lookup table that is not
        bundled with the repo; by default ``"convective"`` runs with a
        documented analytic stand-in spectrum (see ``E3SMBeresConfig``).
    pgwv : int
        Half-width of the phase-speed spectrum (waves -pgwv..pgwv).
        ``pgwv=0`` is the single-wave (orographic) path; ``pgwv>0`` the
        full spectral path.  (default 0)
    dc : float
        Phase-speed bin width [m/s] (default 2.5, CAM ``dc``).
    kwv : float
        Effective horizontal wavenumber [1/m] (default 6.28e-5, the E3SM
        ``gw_drag.F90:79-83`` parameter; was 2*pi/1e5, 5.07e-4 relative
        larger).
    fcrit2 : float
        Critical Froude number squared (default 1.0, CAM ``fcrit2``).
    effgw : float
        Tendency efficiency factor applied to the drag (default 0.125,
        CAM orographic ``effgw_oro``; frontal uses ``effgw_cm``).
    alpha_newtonian : float
        Newtonian-cooling coefficient [1/s] used uniformly at all
        interfaces (default 0.0 -> off; CAM uses a height profile).
    dback : float
        Background diffusivity [m^2/s] (``gw_common`` parameter, 0.05).
    taumin : float
        Minimum non-zero stress [Pa] (``gw_common`` parameter, 1e-10).
    umcfac : float
        Max fraction of ``|c-u|`` the wind may change per step
        (``gw_common`` parameter, 0.5).
    ubmc2mn : float
        Minimum ``(u-c)^2`` [m^2/s^2] (``gw_common`` parameter, 0.01).
    tndmax_per_day : float
        Maximum wind tendency before efficiency [m/s/day]
        (``gw_common`` 400 for spectral, 500 for oro-only).
    n2min : float
        Minimum N^2 [1/s^2] (``gw_prof`` parameter, 1e-8).
    dttke_use_intrinsic : bool
        KE->thermal heating form for the spectral path.  ``False`` (default)
        matches the pinned E3SM-3.0.1 oracle ``dttke = sum_l c_l*gwut_l``
        (gw_common.F90:727).  ``True`` uses the newer CAM/EAM-trunk
        intrinsic-frequency form ``sum_l (c_l - ubm)*gwut_l``.
    use_discrete_ke_heating : bool
        Orographic heating closure.  ``True`` (DEFAULT since 2026-07-17,
        flipped after the AMIP A/B campaign — oracle behavior) uses the
        E3SM driver-level DISCRETE-step closure
        ``dT/dt = -(du*(u + 0.5*dt*du) + dv*(v + 0.5*dt*dv))/c_pd``
        (gw_drag.F90:908-913, default no-energy-fix branch), which returns
        exactly the discrete resolved-KE change as heat so the discrete
        column energy budget closes; ``False`` keeps the legacy
        continuous-rate identity ``dT/dt = -(u*du + v*dv)/c_pd``, which
        over-heats by ``0.5*dt*(du^2+dv^2)/c_pd`` per step.  Orographic
        source only.
    use_newtonian_profile : bool
        ``True`` (DEFAULT, E3SM): the height-dependent Newtonian-cooling
        profile (``alpha0``/``palph`` from gw_drag.F90, interpolated onto
        the REFERENCE interfaces ``pref_edge``, gw_drag.F90:313-341) in the
        saturation/diffusivity of every spectral source and of the
        orographic member of a spectral suite.  ``False`` is a legacy
        non-E3SM opt-out (uniform ``alpha_newtonian``).  The orographic-only
        suite always uses the uniform ``alpha_newtonian`` (E3SM: 1e-6 1/s).
    use_e3sm_spectral_heating : bool
        E3SM-faithful spectral thermal term (``True`` DEFAULT since
        2026-07-17 — the oracle applies it unconditionally; ``False`` =
        legacy).
        E3SM's spectral (``ngwv > 0``) ``gw_drag_prof`` UNCONDITIONALLY
        (a) band-limits ``dttke`` to midpoints ``ktop+1..kbotbg``
        (gw_common.F90:726-728; ``ktop = 0``, ``kbotbg`` = the interface
        above 500 hPa) and (b) adds the dse-diffusion heating ``dttdf``
        (``ttgw = dttke + dttdf``, :721,731) — with NO u/v diffusion
        (``egwdffi`` is exported only as the EKGWSPEC diagnostic; E3SM
        never diffuses u/v with it).  ``True`` applies both.  The legacy
        default sums ``dttke`` over ALL levels (a deep Beres source
        deposits ground-relative heating below 500 hPa that E3SM does not)
        and omits ``dttdf``.  Composes with ``do_eddy_diffusion`` (dttdf
        added exactly once).  Behavioral -> AMIP-gated flip.
    do_eddy_diffusion : bool
        STANDALONE ADDITION (default ``False``; spectral path only; NO
        E3SM analog for the momentum part): diffuse u/v through the GW
        eddy diffusivity ``egwdffi`` — E3SM never applies this anywhere —
        and add the ``dttdf`` dse-diffusion heating.  Kept for standalone
        use so the GW momentum eddy flux is not silently dropped when no
        host boundary-layer scheme consumes an exported diffusivity.  For
        the E3SM-faithful thermal term WITHOUT the momentum addition use
        ``use_e3sm_spectral_heating``.
    do_energy_conservation : bool
        When ``True`` (spectral path only) apply the C.-C. Chen column
        momentum & energy fixer (``momentum_energy_conservation``,
        gw_common.F90) so the column total-energy budget self-closes to
        machine precision.  ``True`` (DEFAULT since 2026-07-17, matching
        the oracle: E3SM v3.0.1 calls the fixer UNCONDITIONALLY after each
        spectral ``gw_drag_prof`` — Beres gw_drag.F90:800, CM :863).
        ``False`` leaves the raw tendencies (legacy departure).
    prndl : float
        Inverse Prandtl number for the GW eddy diffusivity (E3SM
        ``prndl = 0.25``, gw_diffusion.F90).
    egwd_max : float
        Cap on the GW eddy diffusivity at interfaces [m^2/s] (E3SM
        ``150``, gw_diffusion.F90).
    ediff_kbot_p : float
        Pressure [Pa] of the eddy-diffusion bottom level ``kbotbg`` (E3SM
        selects the last reference interface above 500 hPa,
        gw_drag.F90:346; default 5.0e4).
    orographic : E3SMOrographicConfig
        Orographic source sub-config.
    frontal : E3SMFrontalConfig
        Frontal source sub-config.
    beres : E3SMBeresConfig
        Convective (Beres 2004) source sub-config.
    softmin_sharpness : float
        RULE 5 (#2241): exponent p of the p-norm smooth min used for
        ``min(taudmp, tausat)`` and the tendency limiters (orographic
        saturation, ``umcfac``, ``tndmax``) in ``gw_drag_prof`` (default 50,
        the McFarlaneConfig value); the same p smooths ``dscal = min(1, .)``,
        the diffusivity ``max(dback, .)`` over waves and the orographic Froude
        cap.  1e12 = E3SM's hard ``min``/``max``.
    crit_level_sharpness : float
        RULE 5 (#2241): sigmoid sharpness [s/m] of the smooth critical-level
        test (both ``u - c`` signs agree across the layer; the mcfarlane.py
        form), default 100 (#2241 vote: fixture gaps at round-off; the
        McFarlane/Lindzen value 10 left 5-13 % gaps).  1e12 = E3SM's hard
        test.
    crit_level_floor : float
        Offset [m/s] of the smooth critical-level test (default 0.0 = E3SM's
        ``(u-c)`` sign test).
    umcfac_abs_width : float
        Width [m/s] of the smooth ``|c - u|`` in the ``umcfac`` tendency limit
        ``umcfac*|c - u|/dt`` (RULE 5, #2241; default 0.01, Claude/GLM/codex
        vote 3-0): ``(c-u)*tanh((c-u)/w)``, 0 at a critical level, never above
        ``|c - u|``.  ``0.0`` is E3SM's ``abs``, whose kink at a critical
        level propagates down through the re-derived stress.
    umcfac_sign_width : float
        Width [m/s] of the smooth ``sign(c - u)`` the limited tendency takes,
        ``tanh((c-u)/ws)`` (RULE 5, #2241; default 1e-3, vote 3-0: with the
        smooth ``|c - u|`` alone the signed tendency is ~ ``x|x|/w``, C1 but
        not C2; 1e-3 leaves the oracle gap of the smooth ``|c - u|``
        unchanged, 0.01 raised it to 2.6e-2).  ``0.0`` is E3SM's ``sign``.
    taumin_ramp_width : float
        Width [Pa] of the smooth ``taumin`` zeroing of ``tausat``/``taudmp``
        (RULE 5, #2241; default 1e-10 = ``taumin``, vote 3-0): the stress is
        multiplied by ``smoothstep_quintic((tau - taumin)/w)``, exactly 0 at and
        below ``taumin`` and exact from ``taumin + w``.  ``0.0`` is E3SM's
        hard zeroing (a jump of ``taumin``).
    """
    source: str = "orographic"
    pgwv: int = 0
    dc: float = 2.5
    kwv: float = 6.28e-5        # E3SM v3.0.1 gw_drag.F90:79-83 ``kwv = 6.28e-5_r8``
    fcrit2: float = 1.0
    effgw: float = 0.125
    alpha_newtonian: float = 0.0
    dback: float = 0.05
    taumin: float = 1.0e-10
    umcfac: float = 0.5
    ubmc2mn: float = 0.01
    tndmax_per_day: float = 400.0
    n2min: float = 1.0e-8
    dttke_use_intrinsic: bool = False
    use_discrete_ke_heating: bool = True
    use_e3sm_spectral_heating: bool = True
    use_newtonian_profile: bool = True
    do_eddy_diffusion: bool = False
    do_energy_conservation: bool = True
    prndl: float = 0.25
    egwd_max: float = 150.0
    ediff_kbot_p: float = 5.0e4
    orographic: E3SMOrographicConfig = E3SMOrographicConfig()
    frontal: E3SMFrontalConfig = E3SMFrontalConfig()
    beres: E3SMBeresConfig = E3SMBeresConfig()
    softmin_sharpness: float = 50.0
    crit_level_sharpness: float = 100.0
    crit_level_floor: float = 0.0
    umcfac_abs_width: float = 0.01
    umcfac_sign_width: float = 1.0e-3
    taumin_ramp_width: float = 1.0e-10


class GWDMLEmulatorConfig(NamedTuple):
    """Configuration for ML-based GWD emulator.

    Fields
    ------
    n_input : int
        Number of input features per level (default 7).
    n_hidden : int
        Hidden layer width (default 128).
    n_layers : int
        Number of MLP layers (default 3).
    n_output : int
        Number of output tendencies per level (default 3).
    seed : int
        Random seed for initialization (default 0).
    use_residual : bool
        Scale outputs for residual learning (default True).
    """
    n_input: int = 7
    n_hidden: int = 128
    n_layers: int = 3
    n_output: int = 3
    seed: int = 0
    use_residual: bool = True
    norm_u: float = 30.0     # Wind scale [m/s] for u, v normalization
    norm_T: float = 300.0    # Temperature scale [K]
    norm_z: float = 30000.0  # Height scale [m]


class GravityWaveDragConfig(NamedTuple):
    """Top-level gravity wave drag configuration.

    Selects the active scheme and holds sub-configurations.

    Fields
    ------
    scheme : str
        Active GWD scheme: "rayleigh", "lindzen", "mcfarlane", "cam6_ridge",
        "hines", "prognostic_spectral", "e3sm_cam", "ml_emulator", "ifs_wms",
        "icon_wms", or "none".
    rayleigh : RayleighConfig
        Configuration for Rayleigh friction scheme.
    lindzen : LindzenConfig
        Configuration for Lindzen orographic scheme.
    mcfarlane : McFarlaneConfig
        Configuration for McFarlane orographic scheme.
    hines : HinesConfig
        Configuration for Hines Doppler-spread scheme.
    prognostic_spectral : PrognosticSpectralConfig
        Configuration for prognostic spectral scheme.
    e3sm_cam : E3SMCAMConfig
        Configuration for the faithful E3SM/CAM gw_drag_prof scheme.
    ml_emulator : GWDMLEmulatorConfig
        Configuration for ML emulator scheme.
    ifs_wms : IFSWMSConfig
        Configuration for the OpenIFS 49r1 WMS non-orographic scheme.
    icon_wms : IFSWMSConfig
        The same scheme with ICON 2026.10's settings (:func:`icon_wms_config`).
    cam6_ridge : CAM6RidgeConfig
        Configuration for the CAM6 ridge orographic scheme.
    """
    scheme: str = "none"
    rayleigh: RayleighConfig = RayleighConfig()
    lindzen: LindzenConfig = LindzenConfig()
    mcfarlane: McFarlaneConfig = McFarlaneConfig()
    hines: HinesConfig = HinesConfig()
    prognostic_spectral: PrognosticSpectralConfig = PrognosticSpectralConfig()
    e3sm_cam: E3SMCAMConfig = E3SMCAMConfig()
    ml_emulator: GWDMLEmulatorConfig = GWDMLEmulatorConfig()
    ifs_wms: IFSWMSConfig = IFSWMSConfig()
    icon_wms: IFSWMSConfig = icon_wms_config()
    cam6_ridge: CAM6RidgeConfig = CAM6RidgeConfig()
