"""Configuration for ocean vertical mixing schemes."""

from __future__ import annotations

from typing import NamedTuple

from legoesm import constants
from legoesm.ocean.physics.vertical_mixing.tidal import TidalMixingConfig
from legoesm.ocean.physics.vertical_mixing.internal_wave_mixing import (
    IWMConfig,
)
from legoesm.ocean.physics.vertical_mixing.double_diffusion import (
    DoubleDiffusionConfig,
)


__param_spec__ = {
    "EPBLConfig": {
        "scheme_key": "ocean.vm.epbl",
        "excluded": {
            "dt_s": "the model timestep, not a closure parameter",
            "mld_tol": "solver convergence tolerance, not physics",
            "ustar_min": "numerical floor that exists to avoid division by zero",
            "eqd_v0_lower_cap": "Sane et al. (2026) training-range guard, not a trained coefficient",
            "eqd_v0_upper_cap": "Sane et al. (2026) training-range guard, not a trained coefficient",
            "eqd_bflux_lower_cap": "Sane et al. (2026) training-range guard, not a trained coefficient",
            "eqd_bflux_upper_cap": "Sane et al. (2026) training-range guard, not a trained coefficient",
            "eqd_sigma_max_lower_cap": "Sane et al. (2026) asymptote guard on the shape function",
            "eqd_sigma_max_upper_cap": "Sane et al. (2026) asymptote guard on the shape function",
            "eqd_eh_upper_cap": "Sane et al. (2026) asymptote guard on the shape function",
            "eqd_lh_cap": "Sane et al. (2026) asymptote guard on the shape function",
            "eqd_f_lower": "Coriolis floor for the v0 scheme; a guard, not a closure knob",
            "eqd_shape_function_epsilon": "below-boundary-layer floor that keeps the iterative solver well posed",
            "vonkar": "von Karman constant; a measured universal constant, not tunable",
            "min_mix_len": "numerical floor on the mixing length (MOM6 default 0 = no floor)",
            "smooth_bflux_sharpness_s3m2": "RULE 5 smoothing sharpness of the ePBL buoyancy-flux switches; a numerics regulariser, not physics",
            "smooth_energy_sharpness_m2j": "RULE 5 smoothing sharpness of the ePBL energy switches; a numerics regulariser, not physics",
            "smooth_colht_sharpness_per_m": "RULE 5 smoothing sharpness of the ePBL column-height switches; a numerics regulariser, not physics",
            "smooth_ratio_sharpness": "RULE 5 smoothing sharpness of the ePBL nondimensional caps; a numerics regulariser, not physics",
            "smooth_velocity_sharpness_s_m": "RULE 5 smoothing sharpness of the ePBL velocity caps; a numerics regulariser, not physics",
            "smooth_slope_sharpness": "RULE 5 smoothing sharpness of the ePBL column-height slope switches; a numerics regulariser, not physics",
        },
        "params": {
            "nstar": {"units": "1", "bounds": (0.02, 0.4), "tunable_tier": 1, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Reichl & Hallberg (2018) NSTAR: fraction of released PE available to drive entrainment", "shape": None},
            "fixed_mstar": {"units": "1", "bounds": (0.3, 3.0), "tunable_tier": 1, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Reichl & Hallberg (2018) MSTAR: TKE input per unit u_star^3 (CONSTANT scheme)", "shape": None},
            "tke_decay": {"units": "1", "bounds": (0.001, 12.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "TKE_DECAY: ratio of the Ekman depth to the TKE decay scale", "shape": None},
            "wstar_ustar_coef": {"units": "1", "bounds": (0.5, 20.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "WSTAR_USTAR_COEF: efficiency of convective relative to mechanical TKE", "shape": None},
            "ekman_scale_coef": {"units": "1", "bounds": (0.3, 3.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "EKMAN_SCALE_COEF: rotational inhibition of the mixing length", "shape": None},
            # Off by default: the default sits on a bound, so a sigmoid cannot seed it.
            "mke_to_tke_effic": {"units": "1", "bounds": (0.0, 0.2), "tunable_tier": 0, "transform": "sigmoid", "category": "vertical_mixing", "reference": "MKE_TO_TKE_EFFIC: conversion of resolved shear KE into TKE", "shape": None},
            "mstar_cap": {"units": "1", "bounds": (-1.0, 20.0), "tunable_tier": 0, "transform": "none", "category": "vertical_mixing", "reference": "MSTAR_CAP: upper bound on mstar (OM4 scheme only, as in MOM6); negative disables", "shape": None},
            "mstar_coef": {"units": "1", "bounds": (0.1, 1.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "MSTAR2_COEF1: rotation/stabilization balance (OM4 scheme)", "shape": None},
            "c_ek": {"units": "1", "bounds": (0.02, 0.5), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "MSTAR2_COEF2: Ekman-limited mixing coefficient (OM4 scheme)", "shape": None},
            "mstar_convect_coef": {"units": "1", "bounds": (0.0, 1.0), "tunable_tier": 0, "transform": "sigmoid", "category": "vertical_mixing", "reference": "MSTAR_CONV_ADJ: reduction of mstar under convection", "shape": None},
            "rh18_mstar_cn1": {"units": "1", "bounds": (0.05, 1.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "RH18_MSTAR_CN1 (Reichl & Hallberg 2018 value 0.275)", "shape": None},
            "rh18_mstar_cn2": {"units": "1", "bounds": (1.0, 30.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "RH18_MSTAR_CN2 (Reichl & Hallberg 2018 value 8.0)", "shape": None},
            "rh18_mstar_cn3": {"units": "1", "bounds": (-12.0, -1.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "RH18_MSTAR_CN3 (Reichl & Hallberg 2018 value -5.0)", "shape": None},
            "rh18_mstar_cs1": {"units": "1", "bounds": (0.05, 1.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "RH18_MSTAR_CS1 (Reichl & Hallberg 2018 value 0.2)", "shape": None},
            "rh18_mstar_cs2": {"units": "1", "bounds": (0.1, 1.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "RH18_MSTAR_CS2 (Reichl & Hallberg 2018 value 0.4)", "shape": None},
            "mixlen_exponent": {"units": "1", "bounds": (0.5, 3.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "MIX_LEN_EXPONENT: shape of the mixing-length profile (1 = law of the wall, 2 = KPP-like)", "shape": None},
            "translay_scale": {"units": "1", "bounds": (0.0, 0.5), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "EPBL_TRANSITION_SCALE: mixing length in the transition layer as a fraction of the boundary-layer depth", "shape": None},
            "vstar_scale_fac": {"units": "1", "bounds": (0.2, 3.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "EPBL_VEL_SCALE_FACTOR: overall scaling of the turbulent velocity", "shape": None},
            "vstar_surf_fac": {"units": "1", "bounds": (0.5, 4.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "VSTAR_SURF_FAC: surface mechanical contribution to vstar (REICHL_H18 scheme)", "shape": None},
            "omega_frac": {"units": "1", "bounds": (0.0, 1.0), "tunable_tier": 0, "transform": "sigmoid", "category": "vertical_mixing", "reference": "ML_OMEGA_FRAC: blend of 2*Omega with the local f in the rotational scale", "shape": None},
            "K_bg": {"units": "m^2/s", "bounds": (1e-6, 1e-4), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KD: background tracer diffusivity added below the boundary layer", "shape": None},
            "A_bg": {"units": "m^2/s", "bounds": (1e-5, 1e-3), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KV: background viscosity added below the boundary layer", "shape": None},
        },
    },
    "ConstantVerticalMixingConfig": {
        "scheme_key": "ocean.vm.constant",
        "excluded": {
            "N_ref": "Gregg et al. (2003) fixed published reference stratification N_0 (5.24e-3 1/s); the latitude-scaling normalisation, not a trained closure knob",
        },
        "params": {
            "A_v": {"units": "m^2/s", "bounds": (0.00033, 0.003), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "constant vertical mixing", "shape": None},
            "K_v": {"units": "m^2/s", "bounds": (3.3e-05, 0.0003), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "constant vertical mixing", "shape": None},
            "K_bg_eq": {"units": "m^2/s", "bounds": (3.3e-06, 3e-05), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Gregg et al. (2003) latitude-dependent internal-wave background (CVMix bkgnd) — equatorial diffusivity", "shape": None},
            "K_bg_pole": {"units": "m^2/s", "bounds": (3.3e-05, 0.0003), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Gregg et al. (2003) latitude-dependent internal-wave background (CVMix bkgnd) — polar diffusivity", "shape": None},
        },
    },
    "RichardsonVerticalMixingConfig": {
        "scheme_key": "ocean.vm.richardson",
        "excluded": {
            "Pr_t": "dead field: the Pr-Ri scaling is built into the K formula; richardson.py only warns when Pr_t != default and never reads it — phantom trainable",
            "ri_clip_width": "numerics: RULE 5 smoothing width (0 = hard reference)",
        },
        "params": {
            "A_bg": {"units": "m^2/s", "bounds": (3.3e-05, 0.0003), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Pacanowski-Philander Richardson mixing", "shape": None},
            "K_0": {"units": "m^2/s", "bounds": (0.00165, 0.015), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Pacanowski-Philander Richardson mixing", "shape": None},
            "K_bg": {"units": "m^2/s", "bounds": (3.3e-06, 3e-05), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Pacanowski-Philander Richardson mixing", "shape": None},
            "alpha": {"units": "1", "bounds": (1.65, 15.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Pacanowski-Philander Richardson mixing", "shape": None},
        },
    },
    "TKEConfig": {
        "scheme_key": "ocean.vm.tke",
        "excluded": {
            "bg_diff_amp": "Bryan-Lewis 1979 fixed published arctan offset",
            "bg_diff_arctan_coeff": "Bryan-Lewis 1979 fixed published arctan amplitude",
            "bg_diff_depth_m": "Bryan-Lewis 1979 fixed published transition depth",
            "bg_diff_width_m": "Bryan-Lewis 1979 fixed published transition width",
            "bshear_floor": "NEMO rn_bshear namelist_ref fixed background-shear floor (numerics: division-by-zero guard, not a trained closure knob)",
            "cfl_cap_dt_s": "numerics: solver/CFL/smoothing parameter",
            "kappaH_min": "numerics: floor/cap",
            "kappaM_max": "numerics: floor/cap",
            "kappaM_min": "numerics: floor/cap",
            "mxl_min": "numerics: floor/cap",
            "mxl0_min_m": "numerics: floor/cap (NEMO rn_mxl0 ln_mxl0 surface length floor)",
            "prandtl_ri_coeff": "Galperin/Veros fixed Pr-Ri slope (6.6)",
            "tke_background": "numerics: floor/cap",
            "tke_surface_min": "numerics: floor/cap",
        },
        "params": {
            "surface_flux_coeff": {"units": "1", "bounds": (0.5, 10.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "FESOM2 namelist tke_cd (3.75) / Veros surface TKE flux (1.0)", "shape": None},
            "Prandtl_tke0": {"units": "1", "bounds": (3.3, 30.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Gaspar TKE vertical mixing", "shape": None},
            "lc_coeff": {"units": "1", "bounds": (0.05, 0.5), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "NEMO zdftke rn_lc / Axell 2002 Langmuir cells", "shape": None},
            "etau_frac": {"units": "1", "bounds": (0.01, 0.2), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "NEMO zdftke rn_efr sub-ML TKE penetration", "shape": None},
            "alpha_tke": {"units": "1", "bounds": (1.0, 90.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "TKE vertical-diffusion coeff: NEMO avm x1 (zdftke); Veros/Gaspar 30", "shape": None},
            "bg_diff_scale": {"units": "m^2/s", "bounds": (3.3e-05, 0.0003), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Bryan-Lewis (1979) background-diffusivity amplitude", "shape": None},
            "c_eps": {"units": "1", "bounds": (0.231, 2.1), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Gaspar TKE vertical mixing", "shape": None},
            "c_k": {"units": "1", "bounds": (0.033, 0.3), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "Gaspar TKE vertical mixing", "shape": None},
        },
    },
    "CATKEConfig": {
        "scheme_key": "ocean.vm.catke",
        "excluded": {
            "c_entr_u": "calibrated to 0 (momentum entrainment-penetration length disabled in Wagner 2025)",
            "c_entr_e": "calibrated to 0 (TKE entrainment-penetration length disabled in Wagner 2025)",
            "c_entr_diss": "calibrated to 0 (dissipation entrainment-penetration length disabled)",
            "minimum_tke": "numerics: floor",
            "minimum_convective_buoyancy_flux": "numerics: regulariser floor",
            "negative_tke_damping_time_s": "numerics: negative-TKE damping timescale (iteration-coupled)",
            "maximum_viscosity": "numerics: cap",
            "maximum_tracer_diffusivity": "numerics: cap",
            "maximum_tke_diffusivity": "numerics: cap",
        },
        "params": {
            "c_surface_shear": {"units": "1", "bounds": (0.3, 3.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) mixing length", "shape": None},
            "c_bottom_shear": {"units": "1", "bounds": (0.05, 1.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) mixing length", "shape": None},
            "c_ri_lower": {"units": "1", "bounds": (0.05, 0.7), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) stability function", "shape": None},
            "c_ri_width": {"units": "1", "bounds": (0.3, 3.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) stability function", "shape": None},
            "c_sheared_plume": {"units": "1", "bounds": (0.1, 1.5), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) convective length", "shape": None},
            "c_hi_u": {"units": "1", "bounds": (0.05, 0.8), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) momentum length", "shape": None},
            "c_lo_u": {"units": "1", "bounds": (0.1, 1.2), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) momentum length", "shape": None},
            "c_un_u": {"units": "1", "bounds": (0.1, 1.2), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) momentum length", "shape": None},
            "c_hi_c": {"units": "1", "bounds": (0.02, 0.5), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) tracer length", "shape": None},
            "c_lo_c": {"units": "1", "bounds": (0.1, 1.2), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) tracer length", "shape": None},
            "c_un_c": {"units": "1", "bounds": (0.1, 1.8), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) tracer length", "shape": None},
            "c_hi_e": {"units": "1", "bounds": (0.1, 1.8), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) TKE length", "shape": None},
            "c_lo_e": {"units": "1", "bounds": (2.0, 24.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) TKE length", "shape": None},
            "c_un_e": {"units": "1", "bounds": (0.4, 4.5), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) TKE length", "shape": None},
            "c_conv_u": {"units": "1", "bounds": (1.0, 12.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) convective length", "shape": None},
            "c_conv_c": {"units": "1", "bounds": (1.0, 15.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) convective length", "shape": None},
            "c_entr_c": {"units": "1", "bounds": (0.02, 0.5), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) entrainment length", "shape": None},
            "c_conv_e": {"units": "1", "bounds": (1.0, 12.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) convective length", "shape": None},
            "c_hi_diss": {"units": "1", "bounds": (0.1, 1.8), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) dissipation length", "shape": None},
            "c_lo_diss": {"units": "1", "bounds": (0.5, 5.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) dissipation length", "shape": None},
            "c_un_diss": {"units": "1", "bounds": (0.3, 3.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) dissipation length", "shape": None},
            "c_conv_diss": {"units": "1", "bounds": (1.0, 10.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) dissipation length", "shape": None},
            "c_w_ustar": {"units": "1", "bounds": (1.0, 8.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) surface TKE flux", "shape": None},
            "c_w_conv": {"units": "1", "bounds": (0.1, 1.2), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "CATKE (Wagner 2025) surface TKE flux", "shape": None},
        },
    },
    "KPPConfig": {
        "scheme_key": "ocean.vm.kpp",
        "excluded": {
            "Cv": "Large 1994 fixed nondim constant",
            "neg_beta_T": "Large 1994 fixed nondim constant (-beta_T, App. B; V_t^2 prefactor)",
            "Ri_conv": "default 0 = disabled/off (enable via config, not training)",
            "a_m": "Large 1994 fixed nondim constant",
            "a_s": "Large 1994 fixed nondim constant",
            "c_m": "Large 1994 fixed nondim constant",
            "c_s": "Large 1994 fixed nondim constant",
            "businger_stable_coeff": "Businger-Dyer 1971 fixed MOST stability-function constant",
            "businger_unstable_coeff": "Businger-Dyer 1971 fixed MOST stability-function constant",
            "cfl_cap_dt_s": "numerics: solver/CFL/smoothing parameter",
            "crossing_sharpness": "numerics: solver/CFL/smoothing parameter",
            "crossing_threshold": "numerics: solver/CFL/smoothing parameter",
            "conv_n2_width": "numerics: smoothing width of a switch on model state",
            "bl_edge_width": "numerics: smoothing width of a switch on model state",
            "nonlocal_gate_width": "numerics: smoothing width of a switch on model state",
            "stability_branch_width": "numerics: smoothing width of a switch on model state",
            "zeta_join_width": "numerics: smoothing width of a switch on model state",
            "n2_floor_width": "numerics: smoothing width of a switch on model state",
            "crossing_weight_floor": "numerics: floor/cap",
            "surrogate_width_sigma": "numerics: backward-pass surrogate width (gradients only, never fitted)",
            "surrogate_width_n2": "numerics: backward-pass surrogate width (gradients only, never fitted)",
            "mo_limit_width_m": "numerics: RULE 5 smoothing width of the Monin-Obukhov depth limit (0 = hard CVMix min)",
            "mo_stable_width_bf": "numerics: RULE 5 smoothing width of the stable part of -B_f (0 = hard max)",
            "min_vt2": "numerics: floor/cap (CVMix minVtsqr)",
            "min_vt2_width": "numerics: solver/CFL/smoothing parameter",
            "bl_min_depth_width_frac": "numerics: solver/CFL/smoothing parameter",
            "epsilon_lmd": "numerics: floor/cap",
            "gamma_S": "Large 1994 fixed nondim constant",
            "gamma_T": "Large 1994 fixed nondim constant",
            "zeta_m_abs": "Large 1994 fixed nondim constant",
            "zeta_s_abs": "Large 1994 fixed nondim constant",
        },
        "params": {
            "A_bg": {"units": "m^2/s", "bounds": (3.3e-05, 0.0003), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP (Large et al. 1994)", "shape": None},
            "K_0_shear": {"units": "m^2/s", "bounds": (0.00165, 0.015), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP (Large et al. 1994)", "shape": None},
            "K_bg": {"units": "m^2/s", "bounds": (3.3e-06, 3e-05), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP (Large et al. 1994)", "shape": None},
            "K_conv": {"units": "m^2/s", "bounds": (0.33, 3.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP (Large et al. 1994)", "shape": None},
            "K_max": {"units": "m^2/s", "bounds": (0.33, 3.0), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP (Large et al. 1994)", "shape": None},
            "Ri_0": {"units": "1", "bounds": (0.231, 2.1), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP (Large et al. 1994)", "shape": None},
            "Ri_crit": {"units": "1", "bounds": (0.099, 0.9), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP (Large et al. 1994)", "shape": None},
            "ustar_speed_ratio": {"units": "1", "bounds": (0.0033, 0.03), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP u* surface-speed proxy (Large et al. 1994)", "shape": None},
            "langmuir_coeff": {"units": "1", "bounds": (0.02, 0.3), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "KPP-Langmuir enhancement C_L (McWilliams & Sullivan 2000; Li et al. 2016 CVMix)", "shape": None},
            "langmuir_number_default": {"units": "1", "bounds": (0.2, 0.6), "tunable_tier": 2, "transform": "sigmoid", "category": "vertical_mixing", "reference": "fully-developed-sea turbulent Langmuir number ~0.3 (Van Roekel et al. 2012)", "shape": None},
        },
    },
}


class ConstantVerticalMixingConfig(NamedTuple):
    """Constant-coefficient vertical mixing.

    With ``lat_dependent=False`` (default) the vertical viscosity ``A_v`` and
    diffusivity ``K_v`` are spatial constants (BIT-IDENTICAL legacy).  With
    ``lat_dependent=True`` the background is REPLACED, on the IMPLICIT
    vertical-mixing path (``k_profiles.compute_vertical_K_profiles``), by the
    Gregg et al. (2003) latitude/stratification-scaled internal-wave background
    (CVMix ``bkgnd`` / MOM6 ``Henyey_IGW_background``): the diapycnal
    diffusivity is reduced toward the equator — where the Coriolis parameter
    vanishes and internal-wave breaking is suppressed — ranging from
    ``K_bg_eq`` (equator) to ``K_bg_pole`` (poleward); the momentum viscosity is
    scaled by the SAME factor, preserving the configured Prandtl ratio
    ``A_v/K_v``.  REPLACED means end-to-end: the model-level fallback floors
    the dynamics caller passes (``K_v_background``/``A_v_background``, i.e.
    ``LatLonCGridOceanConfig.K_v``/``A_v``) are suppressed as well, so the
    constant-BACKGROUND contribution lies exactly in ``[K_bg_eq, K_bg_pole]``
    with the configured Prandtl ratio (no double-added constant floor).
    Additive closures configured on top (``enhanced_diffusion`` convection,
    internal-wave mixing) still stack onto that background, and non-wet
    (sub-seafloor) interfaces are zeroed — the exact-range guarantee is for
    the background term at wet interfaces, not the total after other
    closures.  The EXPLICIT ``constant_vertical_mixing`` tendency path cannot
    apply a latitude field and RAISES if ``lat_dependent=True`` (no silent
    no-op).  See ``_shared.latitude_background_diffusivity``.
    """
    A_v: float = 1e-3   # Vertical viscosity [m^2/s]
    K_v: float = 1e-4   # Vertical diffusivity [m^2/s]
    # --- Latitude-dependent internal-wave background (Gregg 2003 / CVMix bkgnd) ---
    lat_dependent: bool = False   # opt-in; False => spatial-constant A_v/K_v (legacy)
    K_bg_eq: float = 1e-5         # equatorial background diffusivity [m^2/s]
    K_bg_pole: float = 1e-4       # polar background diffusivity [m^2/s]
    N_ref: float = 5.24e-3        # Gregg (2003) reference stratification N_0 [1/s]


class RichardsonVerticalMixingConfig(NamedTuple):
    """Pacanowski & Philander (1981) Richardson-number dependent mixing."""
    K_0: float = 5e-3    # Maximum diffusivity [m^2/s]
    alpha: float = 5.0   # Stability parameter
    n: int = 2           # Exponent
    K_bg: float = 1e-5   # Background diffusivity [m^2/s]
    A_bg: float = 1e-4   # Background viscosity [m^2/s]
    Pr_t: float = 10.0   # Turbulent Prandtl number
    # ----- Static-stability N^2 mode for the gradient Richardson number -----
    # ``"insitu"`` (default, BIT-IDENTICAL legacy) / ``"insitu_signed"``: N^2
    #   from the in-situ density difference (``eos.compute_buoyancy_frequency``,
    #   already signed/unclipped here — ``_pp81_diffusivities``
    #   clips Ri>=0), which carries the compressibility bias (~too stable).
    # ``"adiabatic"``: PP81's TRUE static stability via adiabatic parcel
    #   displacement to the upper cell's pressure
    #   (``eos.compute_buoyancy_frequency_adiabatic``), SIGNED. Requires the
    #   caller to thread cell-centre pressure ``p_cell`` (+ the model EOS) to
    #   ``richardson_vertical_mixing``. Both integration factory and the
    #   implicit k_profiles path supply it when this is selected.
    n2_mode: str = "insitu"
    # RULE 5 width [1] of the C1 Ri >= 0 clip (0 = CVMix's hard clip).
    ri_clip_width: float = 0.01


class TKEConfig(NamedTuple):
    """Gaspar (1990) / Burchard (2002) prognostic TKE closure.

    Veros's canonical vertical-mixing scheme (``enable_tke=True``).
    Solves a prognostic budget for turbulent kinetic energy per unit
    mass, then derives the eddy diffusivities ``K_M`` / ``K_H`` from
    TKE and a mixing-length closure.

    Closure equations (per column, at interfaces unless noted):

        dTKE/dt = P_s + P_b - eps + d/dz(alpha_tke * K_M * dTKE/dz)

    with

        P_s   = K_M * (du/dz)^2 + K_M * (dv/dz)^2     (shear production)
        P_b   = -K_H * N^2                            (buoyancy work)
        eps   = c_eps * TKE^(3/2) / l_eps             (dissipation)
        K_M   = c_k * l_k * sqrt(2 * TKE)
        K_H   = K_M

    The mixing lengths ``l_k`` (for K_M) and ``l_eps`` (for dissipation)
    follow the Bougeault-Lacarrere asymmetric construction
    (``tke_mxl_choice=2``): an upward and downward integration of TKE
    against the local Brunt-Vaisala frequency gives ``l_up`` and
    ``l_dn``; ``l_k = sqrt(l_up * l_dn)`` and
    ``l_eps = max(l_up, l_dn)``. ``tke_mxl_choice=1`` selects a simple
    parabolic-bounded length scale; choice ``2`` is the production
    default.

    Surface flux into TKE is ``(|tau|/rho_0)^(3/2)`` (Wallace surface
    parameterisation).

    Parameter naming mirrors Veros's settings 1:1 so the legoESM-Veros
    recipe maps each knob directly. Defaults are Veros's DINO / ACC
    canonical values.
    """
    c_k: float = 0.1
    c_eps: float = 0.7
    alpha_tke: float = 30.0
    mxl_min: float = 1.0e-8
    tke_mxl_choice: int = 2          # 1/2 = Veros; 3 = NEMO nn_mxl=3 (lup/ldown
                                     # sweeps + the ln_mxl0 stress anchor);
                                     # 4 = NEMO nn_mxl=2 (same sweeps, but a
                                     # SINGLE length: l_eps = l_k = min(lup,ldn)).
                                     # NOTE the numbering is Veros-derived and
                                     # does NOT match NEMO's nn_mxl values.
    # NEMO dry-w-point TKE.  NEMO closes tke_tke with
    #     en(ji,jj,jk) = MAX( en(ji,jj,jk), rn_emin ) * wmask(ji,jj,jk)
    # (DINO cfgs/DINO/MY_SRC/zdftke.F90:565 = upstream
    # src/OCE/ZDF/zdftke.F90:469), i.e. en is EXACTLY 0 below the seafloor.
    # legoESM transcribed the MAX and DROPPED the `* wmask`, so its post-solve
    # en at the dry sub-seafloor w-rows is `tke_background` (>0) instead.
    # That matters one routine later: tke_avn's buoyancy length (:759 / :651)
    # carries NO wmask, so NEMO's dry rows sit at exactly `rmxl_min` while
    # legoESM's are O(10^3 m) (sqrt(2e)/N with N -> 0) -- and the nn_mxl
    # lup/ldown sweeps (:799-812 / :691-704) run THROUGH those rows, so every
    # dry row re-widens the ldown carry and the bottom limitation
    # `ldn(mbkt) = MIN(rmxl_min + e3t(mbkt+1,Kmm), l_int(mbkt))` never reaches
    # each column's own seafloor.  True (needs a wet mask threaded from the
    # caller) restores NEMO's line; False (default) is BIT-IDENTICAL.
    # Requires positivity="floor" (the Veros positivity branch returns before
    # the `MAX(en,rn_emin)` this mask rides on).
    tke_dry_wmask: bool = False
    # ----- NEMO rmxl_min provenance (zdftke.F90:841-848) -----------------
    # NEMO picks the mixing-length floor in TWO arms:
    #   ln_zdfiwm=.TRUE.  -> rn_emin FORCED to 1e-10 and rmxl_min FORCED to
    #                        1e-3 (zdftke.F90:842-843); the derivation below
    #                        is never evaluated.
    #   ln_zdfiwm=.FALSE. -> rmxl_min = 1e-6/(rn_ediff*SQRT(rn_emin))
    #                        (zdftke.F90:846), i.e. derived from c_k and
    #                        tke_background, and the namelist floor is unused.
    # ``False`` (DEFAULT, main's behaviour): the floor IS ``mxl_min``, whatever
    #   the card set.  That is also the correct value for an ln_zdfiwm=.TRUE.
    #   card, which simply sets ``mxl_min=1.0e-3`` (ORCA1, ORCA2).
    # ``True``: take the ln_zdfiwm=.FALSE. derivation.  Only a NEMO-literal
    #   card that runs ln_zdfiwm=.FALSE. selects it (GYRE, DINO).  The
    #   derivation is evaluated in binary64 and RAISES without x64, so the
    #   requirement lands only on the cards that ask for it.
    nemo_derived_mxl_min: bool = False
    # ``ln_mxl0`` surface-anchor masking (zdftke.F90:602 evaluates
    # ``taum(:,:)*tmask(:,:,1)``).  ``False`` (DEFAULT, main's behaviour):
    # the anchor is built from ``taum`` alone and a caller that has no
    # surface T-mask (FESOM) is accepted.  ``True``: the compiled masked
    # statement, and a missing ``surface_tmask`` is a hard error.  Only the
    # NEMO-literal cards select it.
    nemo_mxl0_surface_tmask: bool = False
    # ----- NEMO rn_mxl0: the ln_mxl0 surface-anchor FLOOR ------------------
    # ``tke_avn`` floors the wind anchor at ``rn_mxl0``
    # (``zmxlm(ji,1) = MAX( rn_mxl0, zmxlm(ji,1) )``, GYRE ppsrc
    # zdftke.f90:610), so on a CALM column the anchor IS this value.
    # ``zdf_tke_init`` then OVERWRITES the namelist ``rn_mxl0`` with the
    # active mixing-length floor ``rmxl_min`` whenever ``ln_mxl0`` is true
    # (shipped zdftke.F90:859-862; GYRE ppsrc zdftke.f90:828-831).
    # ``False`` (DEFAULT, main's behaviour): NO overwrite -- the floor is the
    #   card's own ``mxl0_min_m``, i.e. the namelist ``rn_mxl0``.  DECISION 72
    #   (user, 2026-09-28) keeps the ORCA1 OMIP card on this arm.
    # ``True``: take NEMO's overwrite, i.e. the mixing-length floor.  Only the
    #   NEMO-literal cards select it (GYRE and everything built on it, the
    #   ORCA2-zps testcase card, and the NEMO DINO cards).
    nemo_mxl0_rmxl_min_overwrite: bool = False
    mxl0_min_m: float = constants.kappa_von_karman * constants.nemo_mxl0_z0_m  # NEMO rn_mxl0 [m] = kappa*z0
    kappaM_min: float = 2.0e-4
    kappaM_max: float = 100.0            # convective ceiling on K_M [m^2/s] (Veros default)
    kappaH_min: float = 2.0e-5
    enable_kappaH_profile: bool = True
    # --- Galperin Pr-Ri + Bryan-Lewis (1979) bg-diffusivity profile (#518 §10) ---
    prandtl_ri_coeff: float = 6.6        # Galperin/Veros fixed Pr = max(1, min(10, 6.6*Ri)) slope
    bg_diff_amp: float = 0.8             # Bryan-Lewis arctan offset (published fit)
    bg_diff_arctan_coeff: float = 1.05   # Bryan-Lewis arctan amplitude (published fit)
    bg_diff_depth_m: float = 2500.0      # Bryan-Lewis transition depth [m] (published fit)
    bg_diff_width_m: float = 222.2       # Bryan-Lewis transition width [m] (published fit)
    bg_diff_scale: float = 1.0e-4        # abyssal tracer-diffusivity floor amplitude [m^2/s]
    tke_surface_min: float = 1.0e-4      # surface TKE floor [m^2/s^2]
    # Surface TKE boundary condition:
    #   "veros_flux" (default)  — Neumann wind-work flux injection
    #                             surface_flux=(|tau|/rho0)^1.5 (Veros tke.py).
    #   "nemo_dirichlet"        — NEMO nn_bc_surf=1: HOLD the top interface at
    #                             en(1)=max(rn_emin0, rn_ebb*|tau|/rho0)
    #                             (zdftke.F90:264-269) as a Dirichlet value in
    #                             the implicit solve. ~60x larger surface TKE
    #                             than the flux BC under an ~0.07 Pa wind.
    surface_bc: str = "veros_flux"
    # Multiplies the Veros wind-work surface TKE flux (|tau|/rho0)^1.5.
    # FESOM2 applies cd = 3.75 (namelist tke_cd); Veros uses 1.0.
    # Default 1.0 keeps existing runs bit-identical.
    surface_flux_coeff: float = 1.0
    # Surface TKE BC PLACEMENT (Phase-2 #1317 T3 — the #1 ranked suspect).
    # NEMO holds en(1) at the z=0 W-POINT and SOLVES the tridiagonal from
    # jk=2, the first INTERIOR w-level (zdftke.F90:264,403-410).
    #   "interior_pinned" (default, BIT-IDENTICAL legacy): the Dirichlet
    #     value (surface_bc="nemo_dirichlet") is held AT interior interface
    #     0 itself (legoESM's topmost carried level) — one w-level too
    #     deep vs NEMO. Synthetic-column probe: en(20m) 8.6x, avt(30m) ~50x
    #     NEMO with this placement alone held as the only variable.
    #   "nemo_z0": prepend a VIRTUAL surface row (z=0, Dirichlet) to the
    #     tridiagonal so interior interface 0 becomes a genuinely SOLVED
    #     row coupled to it, matching NEMO's jk=2 exactly. Only meaningful
    #     with surface_bc="nemo_dirichlet" (raises otherwise — "nemo_z0"
    #     changes WHERE the Dirichlet value sits, not whether one exists).
    tke_surface_bc_level: str = "interior_pinned"
    tke_background: float = 1.0e-6       # interior TKE floor [m^2/s^2]
    # ----- Static-stability N^2 mode (deep-ocean ventilation / convection) -----
    # ``"insitu"`` (default, BIT-IDENTICAL legacy): N^2 from the in-situ
    #   density difference at native pressures, clipped >= 0 (convection
    #   never fires through the TKE -- a static-stability bias that leaves
    #   the abyss unventilated).
    # ``"adiabatic"``: N^2 by adiabatic parcel displacement to the upper
    #   cell's pressure (Veros thermodynamics.py:99-103), SIGNED (not
    #   clipped). With this, a statically-unstable column gives N^2 < 0, the
    #   buoyancy length scale blows up, and K_M saturates toward
    #   ``kappaM_max`` -- i.e. the TKE itself convects, exactly as Veros's
    #   ``enable_tke`` path does. Requires the caller to pass T/S/pressure
    #   + an EOS to :func:`tke_vertical_mixing`.
    n2_mode: str = "insitu"
    # Which alpha/beta the n2_mode="nemo_bn2" assembly uses. "seos" (default,
    # BIT-IDENTICAL legacy) is the 3-term simplified fit; "teos10" is NEMO's
    # Roquet polynomial with the TEOS-10 coefficient set -- what ORCA1 runs
    # (ln_teos10=.true., namelist_cfg:308). Ignored by every other n2_mode.
    n2_eos_form: str = "seos"
    # ----- Diffusivity-stage N² time level (NEMO eosbn2 Nnow sequencing) -----
    # ``False`` (default, BIT-IDENTICAL legacy): the vertical-mixing
    #   diffusivity-stage N² is sampled on the POST-advection mid-step T/S
    #   (the state the implicit-mixing call acts on).
    # ``True``: sample it on the BEFORE-advection (start-of-step, Nnow) T/S,
    #   matching NEMO ``stp``: ``eos → bn2(Nnow)`` at step start, THEN
    #   ``tra_adv/tra_ldf/tra_zdf`` consume that ``avt``. The single-step
    #   ``fct2`` tracer drift at the deepest wet cell was flipping the
    #   marginal bottom interface to N²<0 (spurious deep convection, 2400×
    #   avt spike; BOTTOM_N2_DIAGNOSIS_FINDINGS.md). Only the diffusivity-
    #   stage N² source changes (the post-mixing ``taup1`` N² recompute is
    #   untouched); consulted only for ``n2_mode="adiabatic"``.
    n2_before_advection: bool = False
    # ----- rn2b time level for Prandtl/Langmuir (Phase-2 #1317 T8/T13) -----
    # NEMO feeds TWO genuinely different N² time levels into zdftke: ``rn2``
    # (Nnow, step-entry T/S — the buoyancy sink + mixing length,
    # zdftke.F90:418,650) and ``rn2b`` (Nbb, the LEAP-FROG BEFORE level — one
    # full leap-frog step behind Nnow — the Prandtl zri :384-395 and the
    # Langmuir PE integral :340-344). ``n2_before_advection`` above supplies
    # only ONE before-tracer set (Nnow, correct for rn2); this axis supplies
    # the SECOND, genuinely-older level for the rn2b consumers.
    # ``"step_entry"`` (default, BIT-IDENTICAL legacy): rn2b consumers reuse
    #   the SAME N² as rn2 (the historical relabelling — not a true Nbb).
    # ``"nemo_before"``: the caller supplies the true leap-frog BEFORE
    #   tracers (``state.T_before``/``S_before``, MLF integrator only —
    #   construction raises on FE, which carries no before-state) as
    #   ``T_n2b``/``S_n2b`` to ``tke_vertical_mixing``; Prandtl zri and the
    #   Langmuir PE integral are evaluated on that TRUE Nbb level.
    tke_n2_time_level: str = "step_entry"
    # Evaluation lifetime of NEMO's rn2/rn2b and live W-grid geometry.
    # ``implicit_solve_state`` (default, BIT-IDENTICAL legacy) rebuilds them
    # from the state presented to the implicit solve. ``step_entry`` consumes
    # a frozen TKEEntryN2Bundle built before the explicit update, matching
    # stpmlf.F90:204-210 -> zdf_phy. Complete DINO NEMO cards select it.
    tke_n2_evaluation_stage: str = "implicit_solve_state"
    # ----- Veros vertical-metric slots (the TKE metric-consistency fix) -----
    # legoESM's historical TKE chain mixes vertical-metric conventions: it
    # uses the centre spacing ``dz_half`` (Veros dzw) in slots where Veros
    # uses the CELL thickness ``dzt``, reconstructs a midpoint interface
    # spacing for the adiabatic N² even on a u_centered (Veros) coordinate,
    # approximates the per-interface control volume as an average of
    # adjacent face spacings, and injects the surface TKE flux over
    # ``dz_half[0]`` instead of Veros's surface half-volume ``0.5·dzw_top``.
    # On a midpoint coordinate the slots nearly coincide; on a Veros
    # u_centered coordinate (the faithful recipes) they alternate by up to
    # ±50% per level and the chain equilibrates onto a spurious deep-TKE
    # branch (ACC_Basic diagnosis, .physics-validator/accbasic_regression/).
    #
    # ``veros_dz_slots=True`` evaluates every slot as Veros does
    # (veros/core/tke.py:54-65,185-225 + thermodynamics.py:99):
    #   - adiabatic N² over the caller's dz_half (= Veros dzw);
    #   - buoyancy-length growth allowance = dzt, Veros pass order;
    #   - TKE-diffusion face gradients over dzt, control volumes = dzw;
    #   - surface injection over 0.5·dzw_top (= -z_full_ref[0]·J).
    # Requires the caller to pass dz_ref/jacobian/dz_surface (the
    # k_profiles bridge does). These are outright metric bugs vs the
    # scheme's own reference — canonical in spirit — but gated behind this
    # flag so every existing default/legacy config stays BIT-IDENTICAL
    # (repo bit-identity doctrine); the Veros-faithful recipes opt in.
    veros_dz_slots: bool = False
    # ----- TKE positivity treatment (Veros tke.py:224-245) -----
    # ``"floor"`` (default, BIT-IDENTICAL legacy): the buoyancy sink is
    #   linearised IMPLICITLY (sign-aware split) and the solved TKE is
    #   floored at ``tke_background`` everywhere + ``tke_surface_min`` at
    #   the top interface. The floor erases the interior energy DEBT that
    #   the stratification sink runs up each step — a systematic spurious
    #   energy injection. On the Veros-faithful recipes this feeds a deep
    #   TKE reservoir (~1e-2 m²/s² vs Veros's 1e-4-class/negative;
    #   .physics-validator/tke_metric_fix/ re-ablation).
    # ``"veros_surface_correction"``: Veros's treatment — the buoyancy work
    #   ``P_b = -K_H·N²`` enters the RHS EXPLICITLY (Veros forc =
    #   K_diss_v − P_diss_v, both explicit), the dissipation linearisation
    #   uses ``sqrt(max(0, e))`` (tke.py:30), interior TKE MAY GO NEGATIVE
    #   (an energy debt; sqrt(max(0,e)) shuts the closure off there), and
    #   only the SURFACE level is clamped at zero (tke.py:238-245 — Veros
    #   records the clamp as ``tke_surf_corr``; legoESM's collapsed surface
    #   point is the topmost interior interface). No ``tke_background`` /
    #   ``tke_surface_min`` floors.
    positivity: str = "floor"
    # ----- Dissipation time-discretization in the TKE solve -----
    # "backward_euler" (default, BIT-IDENTICAL legacy): fully-implicit
    #   linearized dissipation, diagonal += dt*c_eps*sqrt(e)/l_eps.
    # "nemo_1p5_split": NEMO zdftke's semi-implicit split (zfact2/zfact3,
    #   zdftke.F90:241-242,414,419): 1.5x on the diagonal + 0.5x explicit on
    #   the RHS, linearized at the carried sqrt(e)/l_eps. Same first-order
    #   dissipation; different discrete decay factor at large dt.
    dissipation_discretization: str = "backward_euler"
    # ----- Buoyancy-sink discretization (Phase-2 #1317 T6) -----
    # "implicit_linearized" (default, BIT-IDENTICAL legacy): the stable-
    #   branch sink -K_H*N^2 (N^2>=0) is linearised IMPLICITLY on the
    #   diagonal (rate K_H*N^2/e); the unstable branch is explicit. See
    #   the sign-aware split documented at the call site.
    # "nemo_explicit": NEMO zdftke.F90:417-418 — the WHOLE term
    #   -p_avt(jk)*rn2(jk) enters the RHS EXPLICITLY using the PREVIOUS-
    #   step (before-solve) diffusivity (legoESM's carried K_H_old), for
    #   EITHER sign of N^2; the post-solve floor en=MAX(en,rn_emin)
    #   (zdftke.F90:468-470, already applied unconditionally by this
    #   solver's tail) catches any negative overshoot from a large stable
    #   sink. The lego linearised form instead damps toward the floor
    #   smoothly (an implicit sink asymptotes, it never drives e below its
    #   pre-sink value in one step the way an explicit sink can); NEMO's
    #   explicit sink can clamp en sharply to rn_emin at the ML base —
    #   the "hard mixing cutoff" vs "soft tail" contrast in the Phase-1
    #   audit (T6, ranked suspect #3).
    tke_buoyancy_sink: str = "implicit_linearized"
    # ----- K-from-TKE amplitude convention -----
    # ``"gaspar_sqrt2e"`` (default, BIT-IDENTICAL legacy):
    #   K_M = c_k·l_k·sqrt(2·max(e, tke_background)) — the Gaspar form.
    #   On the SIGNED-N² (Veros buoyancy-length) path this DOUBLE-COUNTS
    #   the sqrt(2): the buoyancy length already is mxl = √2·√e/√N̄
    #   (tke.py:34), so K_M comes out ×1.414 vs Veros everywhere the
    #   caps/floors don't bind — and P_s = K_M·S², K_H = K_M/Pr inherit it.
    # ``"veros_sqrte"``: Veros tke.py:73 — K_M = c_k·l_k·sqrt(max(0, e))
    #   (kappaM = c_k·mxl·sqrttke; sqrttke = sqrt(max(0, tke)), consistent
    #   with the negative-TKE energy debt of
    #   positivity="veros_surface_correction").
    kappa_convention: str = "gaspar_sqrt2e"
    # ----- TKE buoyancy-term timing (the Veros step-order option) -----
    # Veros assembles the TKE forcing from REALIZED dissipation diagnostics
    # of the SAME step, evaluated AFTER the implicit T/S vertical mixing
    # (veros.py:239-298 step order: set_tke_diffusivities[tau] → momentum →
    # thermodynamics{advect → vertmix → calc_eq_of_state(taup1) →
    # surf_densityf → diag_P_diss_v} → integrate_tke):
    #   forc = K_diss_v − P_diss_v          (tke.py:142)
    #   P_diss_v = kappaH·Nsqr[taup1]       (thermodynamics.py:385: the
    #     POST-MIXING N² — the implicit solve has already removed most of
    #     the instability, so convective TKE production is only the
    #     residual),
    #   P_diss_v[surface W] = −(g/ρ0)·forc_rho_surface (thermodynamics.py:
    #     386-388 + surf_densityf 304-317 — the surface buoyancy-flux TKE
    #     source/sink at taup1 surface T/S).
    #
    # ``"pre_mixing"`` (default, BIT-IDENTICAL legacy): the TKE budget is
    #   solved BEFORE the tracer implicit mixing, charging the PRE-mixing
    #   N² inside the same K-profile computation that feeds the tracer
    #   solve. With persistent surface-forced instability this charges the
    #   FULL instability every step — measured ~100× too much TKE in
    #   convecting columns vs the Veros equilibrium
    #   (.physics-validator/tke_metric_fix/).
    # ``"post_mixing_veros"``: the Veros ordering inside
    #   ``_apply_implicit_vertical_mixing`` — (1) K_M/K_H for the TRACER and
    #   MOMENTUM solves are derived from the CARRIED tke (Veros
    #   set_tke_diffusivities from tke[tau]; kappa consumed by tracers is
    #   the previous step's TKE); (2) the implicit T/S solve runs; (3) N² is
    #   recomputed from the MIXED T/S (the dzw-slotted adiabatic N²);
    #   (4) ONE backward-Euler TKE solve charges that POST-mixing N² plus
    #   the surface buoyancy-flux P_diss_v slot, with an internal surface-W
    #   row (Veros's surface half-volume point, seeded from the topmost
    #   interior interface — legoESM does not carry it across steps; the
    #   documented residual approximation). Requires ``prognostic=True``,
    #   ``veros_dz_slots=True``, ``n2_mode="adiabatic"`` and
    #   ``positivity="veros_surface_correction"`` (fail loudly otherwise).
    # DEFERRED Veros forc terms (oracle runs enable_conserve_energy=True):
    #   −P_diss_nonlin (cabbeling; needs dynamic-enthalpy diagnostics),
    #   −P_diss_adv (globally-redistributed advection dissipation), and the
    #   no-EKE branch ``+K_diss_gm + K_diss_h − P_diss_skew`` (tke.py:174-176;
    #   acc_basic class). K_diss_gm ≡ 0 in the oracle (no TEM friction).
    #   K_diss_h − P_diss_skew partially cancel; wiring them needs a
    #   TKE-side gate for the flux-form K_diss_h density (today gated by
    #   ``EKEConfig.source_kdiss_h``) + a constant-kappa call of
    #   ``compute_realized_gm_skew_conversion`` in the tendency — real
    #   plumbing, documented gap, not silently approximated.
    buoyancy_timing: str = "pre_mixing"
    # ----- TKE shear-production form (Veros realized K_diss_v) -----
    # ``"pre_solve"`` (default, BIT-IDENTICAL legacy): P_s = K_M·S² from the
    #   PRE-solve velocities — the parameterised explicit form.
    # ``"realized_veros"``: Veros friction.py:131-151 — the realized
    #   implicit-friction dissipation K_diss_v = κ·(∂u_new/∂z)·(∂u_old/∂z)
    #   summed over u and v, faces→centres at the interior interfaces. The
    #   old ocean-expert audit measured the pre-solve explicit K_M·S² as
    #   ~6.1× Veros's realized form on the same state. Only consulted under
    #   ``buoyancy_timing="post_mixing_veros"`` (the realized increments
    #   exist only after the friction solve); fail loudly otherwise.
    shear_production: str = "pre_solve"
    # ----- TKE shear-production DISCRETIZATION (Phase-2 #1317 T4) -----
    # Orthogonal to ``shear_production`` above (which selects the Veros
    # realized-friction form, ``post_mixing_veros`` only): this axis is the
    # standard ``pre_mixing`` (MLF) closure's own shear stencil.
    # ``"squared_centered"`` (default, BIT-IDENTICAL legacy): P_s = K_M·S²
    #   with S² = (du/dz)² + (dv/dz)² from a SINGLE (now) velocity state
    #   (:func:`_shared.vertical_shear_squared`) — always >= 0.
    # ``"nemo_burchard"``: Burchard (2002) energy-conserving now×before
    #   cross term (zdfsh2.F90:44-92; :func:`_shared.vertical_shear_burchard`)
    #   — P_s = K_M·[(du_now/dz)(du_before/dz) + (dv_now/dz)(dv_before/dz)],
    #   built from the CARRIED leap-frog before-velocities
    #   (``state.u_before``/``v_before``). May be negative (a genuine
    #   feature — the implicit friction and the shear production it feeds
    #   are built from the SAME du/dz history). Requires
    #   ``outer_integrator="leapfrog"`` (construction raises otherwise — the
    #   before-velocities do not exist under forward_euler/ab2); the FE/AB2
    #   kamm cards keep "squared_centered" (a documented FE-frame fidelity
    #   ceiling, the same class as the existing FE-frame notes on those
    #   cards). Still COLLAPSES u/v to the T-point BEFORE differencing —
    #   only the TIME discretization is transcribed, not the face-native
    #   geometry below.
    # ``"nemo_face_native"`` (#1226 ``sh2_walk.py`` Candidate E/F —
    #   :func:`_shared.vertical_shear_face_native`): the DOMINANT gap the
    #   walk isolated, on top of "nemo_burchard"'s time-level fix — NEMO
    #   differences the RAW u-/v-FACE velocities first (one vertical
    #   difference PER FACE) and combines the two faces bracketing each
    #   T-point (with the wet-only coast-doubling weight) ONLY AFTER
    #   squaring/cross-multiplying (zdfsh2.F90:78-94), instead of collapsing
    #   u/v to the T-point BEFORE differencing. Walk evidence: corr
    #   0.982/ratio 0.975 unrestricted (0.912 restricted-to-signal) vs the
    #   T-collapse-first form's corr 0.963/ratio 0.556 — roughly halves the
    #   undershoot. ALWAYS built from the now×before cross term (real NEMO
    #   has no "face-native but now-squared-only" branch), so this
    #   SUPERSEDES "nemo_burchard" when selected — requires the SAME
    #   leap-frog before-velocities (``outer_integrator="leapfrog"``,
    #   construction raises otherwise) PLUS the raw (uncollapsed) C-grid
    #   face state, threaded by the caller.
    #   NORMALISATION (fixed 2026-08 — the note that stood here claimed the
    #   dropped avm face-average was "without changing the dominant effect";
    #   that was FALSE by exactly 2x): this option returned HALF of
    #   ``(du/dz)²+(dv/dz)²`` because it kept NEMO's literal 0.25 T-point
    #   prefactor while ALSO dropping the ``avm(i+1)+avm(i)`` face SUM that
    #   the 0.25 is paired with (zdfsh2.F90:80 vs :93). The prefactor is now
    #   0.5, so this form is normalised IDENTICALLY to "squared_centered" /
    #   "nemo_burchard" and to NEMO's own ``p_sh2/avm``. The pre-fix halving
    #   hit BOTH consumers (the TKE source ``P_s`` and the ``prandtl_mode=
    #   "nemo_ri"`` denominator ``zdiv``); no shipped card selected the
    #   affected combination, so nothing in production moved.
    #   Remaining scope limits (see :func:`_shared.
    #   vertical_shear_face_native` docstring): the viscosity is the
    #   caller's single per-interface ``K_M``, which cannot carry a
    #   spatially VARYING ``avm`` inside the face sum — set
    #   ``tke_shear_avm_weighting="nemo_face"`` below for that; and the
    #   vertical metric stays the static reference ``dz_half`` (NEMO's live
    #   QCO-stretched ``e3uw(Kmm)·e3uw(Kbb)``; measured negligible for DINO
    #   by the walk's Candidate B, corr 1.000/ratio 0.9999).
    tke_shear_production: str = "squared_centered"
    # ----- avm face-averaging inside p_sh2 (#1455 sh2 chain-walk, unpark) -----
    # "nemo_face_native"'s remaining scope limit is that a SINGLE external
    # K_M cannot carry a spatially VARYING avm inside the face sum — this
    # axis is that transcription, gated SEPARATELY so the shear-geometry fix
    # (above) and the avm-weighting fix (this field) can be measured/enabled
    # independently.
    # ``"tpoint"`` (default, BIT-IDENTICAL legacy): ``p_sh2 = K_M * shear_sq``
    #   with a single per-interface T-point ``K_M`` multiplying the
    #   (already T-collapsed) ``shear_sq`` — the existing production path.
    # ``"nemo_face"``: NEMO's literal ``zdfsh2.F90:80-94`` — ``K_M`` is
    #   face-SUMMED (``avm(i+1)+avm(i)``, NOT meaned) separately at each
    #   u-/v-face via array rolls on the existing 3-D ``K_M`` (no new
    #   staggered state), multiplied into the per-face shear BEFORE the
    #   0.25 T-point coast-doubled combine
    #   (:func:`_shared.avm_weighted_shear_production`).
    #   CORRECTED 2026-08 (the note here claimed "EXACTLY 2 * K_M *
    #   shear_sq_tpoint ... NOT bit-identical to tpoint even in the
    #   uniform-K_M limit"): that 2x was the "nemo_face_native" halving,
    #   not a property of this option. With that prefactor fixed, uniform
    #   K_M now gives EXACTLY ``K_M * shear_sq_tpoint`` — this option IS
    #   bit-identical to "tpoint" in the uniform-K_M limit, and differs
    #   only where K_M varies horizontally (which is the whole point).
    #   Requires ``tke_shear_production="nemo_face_native"`` (the avm
    #   weighting is only meaningful with the matching face-native shear
    #   geometry; construction raises otherwise) and the same raw C-grid
    #   face state that mode already requires.
    tke_shear_avm_weighting: str = "tpoint"
    # Which closure coefficients feed the PRE-solve zdftke chain.
    # ``current_subiteration`` is the historical legoESM formulation.
    # ``carried_previous_step`` is NEMO's avm_k/avt_k lifetime: the pair
    # carried from the preceding step feeds zdf_sh2, Prandtl, the TKE matrix
    # and RHS, and is overwritten only by post-solve tke_avn.
    tke_preclosure_coeff_source: str = "current_subiteration"
    # TKE diffusion-matrix evaluation. ``factored`` is the historical shared
    # solver construction. ``nemo_literal`` evaluates zdftke.F90:499-510 in
    # source order from carried avm/dissl and raw live e3t/e3w operands.
    # Complete DINO NEMO cards select the literal form; every generic and
    # non-oracle card retains the byte-identical factored default.
    tke_matrix_evaluation: str = "factored"
    # Solver recurrence. ``shared_thomas`` preserves the generic historical
    # path; complete DINO NEMO cards select the literal zdftke scan order.
    tke_solver_evaluation: str = "shared_thomas"
    # Arithmetic used by the nn_etau penetration profile. ``jax_expression``
    # is the historical single jnp.exp call. ``nemo_literal`` reproduces the
    # ordinary-range glibc-2.34 vector EXP linked into the DINO oracle; only
    # the two complete DINO oracle cards select it. ``nemo_scalar_libm`` is the
    # historical selector name for the source-written expression: it calls the
    # precision policy's exp (scalar libm on exact cards, native XLA on the
    # explicitly selected fast-literal card; round-off-only difference).
    tke_etau_exponential_evaluation: str = "jax_expression"
    # Latitude-profile arithmetic for nn_htau=1. ``jax_expression`` is the
    # historical jnp.deg2rad+jnp.sin path. ``nemo_literal`` consumes native
    # mesh degrees and transcribes glibc-2.34's two-lane vector SIN arithmetic.
    # Only complete DINO oracle cards select it. ``nemo_scalar_libm`` takes the
    # same native-degree phase through the precision policy's sin (scalar libm
    # on exact cards, native XLA on the explicitly selected fast-literal card;
    # round-off-only difference).
    tke_htau_evaluation: str = "jax_expression"
    # Raw nn_mxl buoyancy length. ``factored`` preserves the historical
    # sqrt(2)*sqrt(e)/sqrt(max(N2,1e-12)) expression. ``nemo_literal`` uses
    # zdftke.F90 source association and NEMO's runtime rsmall.
    tke_mxl_raw_evaluation: str = "factored"
    # Langmuir source evaluation. ``vectorized`` is the historical shared
    # construction. ``nemo_literal`` preserves zdftke.F90:422-463 operation
    # order, including the per-column mbkt+1 no-crossing fallback. Only the
    # complete DINO NEMO cards select it; all other cards remain vectorized.
    tke_langmuir_evaluation: str = "vectorized"
    # Langmuir source vs NEMO's explicit dissipation add-back.  NEMO adds the
    # Langmuir increment to en BEFORE the matrix (zdftke.F90:367), so the RHS
    # add-back zfact3*dissl*en (:419) multiplies the post-Langmuir en.
    # ``separate`` (historical): Langmuir is a plain RHS source and the
    # add-back uses the pre-Langmuir e_old.  ``nemo_pre_solve``: the add-back
    # also acts on dt*source, as in NEMO (factored matrix + nemo_1p5_split
    # only; the literal matrix already assembles it that way).
    tke_langmuir_rhs_coupling: str = "separate"
    # Evaluation lifetime of NEMO's zdf_sh2 operand.  The historical path
    # evaluates from the state handed to the implicit solve.  Complete DINO
    # NEMO cards instead freeze p_sh2 from selected step-entry face levels and
    # carried avm_k, matching zdfphy.F90:268 before the explicit update reaches
    # zdftke.F90.  Kept legacy by default so all other cards remain unchanged.
    tke_shear_evaluation_stage: str = "implicit_solve_state"
    # Vertical divisor in face-native zdf_sh2.  Historical legoESM uses one
    # T-point dz_half(J_now) for both factors.  Complete DINO NEMO cards use
    # the live QCO u/v-face metrics at NOW and BEFORE separately.
    tke_shear_metric_source: str = "tpoint_jacobian"
    # ----- Tracer/momentum Prandtl chain (abyssal over-diffusion fix) -----
    # ``"unit"`` (default, BIT-IDENTICAL legacy): K_H = max(K_M, kappaH_min)
    #   -- the MOMENTUM floor ``kappaM_min`` leaks into the TRACER floor
    #   (``kappaH_min`` is dead) -> abyssal K_H ~ kappaM_min, ~6-10x too
    #   diffusive vs Veros.
    # ``"constant"``: K_H = max(kappaH_min, K_M / Prandtl_tke0).
    # ``"richardson"``: Veros ``enable_Prandtl_tke=True`` --
    #   Prandtl = max(1, min(10, 6.6 * Ri)) with the gradient Richardson
    #   number Ri = N^2 / max(shear^2, eps); K_H = max(kappaH_min,
    #   K_M / Prandtl). In the stratified interior Pr -> 10 (small abyssal
    #   K_H); in a convecting column Ri < 0 -> Pr -> 1 (K_H tracks the large
    #   convective K_M). This is the Veros ACC default.
    # ``"nemo_ri"`` (Phase-2 #1317 T8; formula fixed #1226 item 11): NEMO's
    #   EXACT nn_pdl=1 Richardson number (zdftke.F90:381-401) —
    #   zri = rn2b*p_avm / (p_sh2 + rn_bshear), pdlr = max(0.1,
    #   ri_cri/max(ri_cri, zri)), Pr = 1/pdlr. ``p_sh2`` is the AVM-WEIGHTED
    #   shear-production term [m^2/s^3] (zdfsh2.F90:80-94: face-averaged OLD
    #   avm times the Burchard velocity-gradient product) — NOT the plain
    #   gradient-shear ``shear_sq`` [1/s^2] "richardson" divides by. Differs
    #   from "richardson" (Veros's own formula, Ri = N2/shear_sq) in BOTH
    #   the numerator (extra p_avm=K_M_old factor) AND the denominator units
    #   (avm-weighted p_sh2, not bare shear_sq) — NOT the same formula
    #   despite both being "Richardson-number Prandtl"; NEMO's zri is
    #   PHYSICALLY a bulk/flux Richardson-like ratio K_M*N^2/S^2 (an eddy-
    #   viscosity-weighted stability measure), not the plain gradient Ri.
    #   The prior nemo_dino_kamm card used "richardson" with
    #   prandtl_ri_coeff=1/ri_cri, which reproduces NEMO's pdlr TRANSFORM
    #   (the clamp/scaling) but NOT NEMO's zri INPUT (missing avm in BOTH
    #   the numerator and the denominator weighting) — this mode is the fix.
    #   ``prandtl_ri_coeff`` still supplies ``1/ri_cri`` (unchanged meaning:
    #   Pr = clamp(coeff*zri, 1, 10)).
    prandtl_mode: str = "unit"
    # NEMO rn_bshear (namelist_ref) [m^2/s^3] — a floor on the AVM-WEIGHTED
    # p_sh2 denominator (matching p_sh2's units), not on bare shear_sq
    # [1/s^2] (#1226 item 11 fix).
    bshear_floor: float = 1.0e-20
    Prandtl_tke0: float = 10.0           # constant Prandtl number (Veros Prandtl_tke0)
    # ----- NEMO zdftke surface terms (Langmuir + sub-ML TKE penetration) -----
    # Faithful ports of NEMO 5.0.1 ``zdftke.F90``. BOTH are ON in NEMO's
    # ``namelist_ref`` defaults, hence active in the DINO and ORCA1 oracles;
    # both default OFF here (bit-identical legacy) and are enabled by the
    # NEMO-faithful recipes (DINO).
    # ``lc``: Langmuir-circulation TKE source (Axell 2002; NEMO ln_lc).
    #   Stokes drift from the surface stress (Axell Eq. 44 via |τ| =
    #   ρ_air·C_d·U₁₀²): ½W_lc² = ½·0.016²·|τ|/(ρ_air·C_d); LC depth h_lc
    #   from the cumulative-PE criterion (Axell Eq. 47, zdftke.F90:338-356);
    #   source u_s³·(lc_coeff·sin(πz/h_lc))³/h_lc added to the TKE RHS at
    #   interfaces shallower than h_lc (zdftke.F90:358-370).
    # ``etau_mode``: penetration of surface TKE below the mixed layer due to
    #   near-inertial waves (NEMO nn_etau): "none" (=0, default) |
    #   "below_ml" (=1): e(k) += etau_frac·e_sfc·exp(-z/h_tau) with
    #   e_sfc = max(emin0, ebb·|τ|/ρ0) (zdftke.F90:265,492-496); applied
    #   AFTER the TKE solve, BEFORE the K_M/K_H computation (NEMO step
    #   order: tke_tke ends with etau, then tke_avn computes the K's).
    # ``etau_htau_mode``: h_tau profile (NEMO nn_htau): "constant10m" (=0,
    #   10 m everywhere — the namelist_ref/DINO default) | "latitude" (=1,
    #   max(0.5, min(30, 45·|sin φ|)) m — requires ``lat_deg`` threading).
    lc: bool = False
    lc_coeff: float = 0.15               # NEMO rn_lc — LC vertical-velocity coefficient
    etau_mode: str = "none"              # "none" | "below_ml"  (NEMO nn_etau 0/1)
    etau_frac: float = 0.05              # NEMO rn_efr — fraction of surface TKE penetrating
    etau_htau_mode: str = "constant10m"  # "constant10m" | "latitude" (NEMO nn_htau 0/1)
    # ----- Bottom TKE boundary condition (Phase-2 #1317 T15) -----
    # ``False`` (default, BIT-IDENTICAL legacy): the deepest carried
    #   interface keeps its natural no-flux Neumann row (no special bottom
    #   BC — the prior legoESM behaviour).
    # ``True``: NEMO's bottom friction TKE source (zdftke.F90:279-288):
    #   en(mbkt+1) = max(0.001875·CdU_bot·|u_bot|, rn_emin)·ssmask, held as
    #   a Dirichlet identity row at each column's bathymetry-relative
    #   ``bottom_level``-adjacent W interface when the caller supplies a
    #   partial-cell bottom index.  The legacy flat-bottom interface remains
    #   supported by pinning ``e_new[..., -1]`` when no bottom index exists.
    #   Requires the model-step caller to thread the bottom-cell velocities
    #   + the NEMO bottom-drag rate (reusing
    #   ``nemo_effective_bottom_drag_r`` — single-owner doctrine, no
    #   re-derived drag coefficient) as ``bottom_dirichlet`` to
    #   ``tke_vertical_mixing``. Deep/not entrainment-relevant (Phase-1
    #   audit T15) — a small correction far from the thermocline.
    bottom_tke_bc: bool = False
    # ----- Prognostic TKE carry (Veros enable_tke PROGNOSTIC form) -----
    # ``prognostic=False`` (default, BIT-IDENTICAL): the Mode-B quasi-steady
    #   diagnostic chain runs in ``compute_vertical_K_profiles`` — ``tke_old=None``
    #   seeded at background, ``n_iterations=3``, ``dt=86400`` (drives the implicit
    #   solve to the local quasi-steady equilibrium). No TKE field is carried.
    # ``prognostic=True``: the TKE field is CARRIED on the ocean state
    #   (``state.tke``, interior interfaces ``(n_lat, n_lon, nlev-1)``). Each model
    #   step runs ONE backward-Euler TKE solve with ``dt = dt_mom`` (the MOMENTUM
    #   timestep — Veros tke.py:137 ``dt_tke = dt_mom`` even though TKE advances
    #   once per tracer step), ``n_iterations=1``, seeded from the carried field.
    #   The updated TKE is returned and stored back on the state at the END of the
    #   model step. Requires the recipe (or driver) to seed ``state.tke`` so the
    #   ``lax.scan`` carry pytree stays constant.
    prognostic: bool = False
    # ----- Energy-recycling sources (Veros forc += eke_diss_iw + K_diss_bot) -----
    # Each default OFF; only consulted when ``prognostic=True``. They add the
    # dissipated mechanical energy from OTHER schemes back into the TKE source
    # ``forc`` (Veros integrate_tke_kernel forc assembly), recycling energy that
    # would otherwise be lost — the Veros ACC energetically-consistent closure.
    #
    # ``source_eke_diss``: add the EKE dissipation rate (Veros ``eke_diss_iw =
    #   c_int·E`` with ``c_int = eke_c_eps·√E/eke_len`` — the SAME sink the EKE
    #   step already computes). The EKE step runs AFTER the TKE K-profile solve in
    #   the legoESM model step (the K-profiles are computed first in
    #   ``_apply_implicit_vertical_mixing``), so the EKE dissipation is carried
    #   across via a state field (``state.eke_diss``) — a documented ONE-STEP LAG.
    #
    # ``source_bottom_drag_diss``: add ``K_diss_bot`` — the bottom-drag KE
    #   extraction (Veros friction.linear_bottom_friction: ``diss = r_bot·u²`` at
    #   the bottom level, mapped to the W-grid). legoESM surfaces this as a
    #   tendency diagnostic (``LatLonCGridOceanTendencies.K_diss_bot``, mirroring
    #   the ``Ah_visc_u/v`` K_diss_h pattern) and routes it to the TKE source at
    #   the interior interfaces.
    #
    # ``P_diss_adv`` (advective) and ``P_diss_nonlin`` (cabbeling/non-linear EOS)
    # are DEFERRED — they need advection/cabbeling dissipation diagnostics that
    # legoESM does not yet surface (Veros tke.py:142,149). Documented gap.
    source_eke_diss: bool = False
    source_bottom_drag_diss: bool = False
    # ----- Lateral/vertical ADVECTION of the prognostic TKE field -----
    # Veros ``enable_tke_superbee_advection`` (global_4deg sets it True; the
    # ACC setup does not). Valid: "none" | "superbee"; anything else raises at
    # model-config construction AND at the dispatch site (dispatch hardening).
    #
    # ``"none"`` (default, BIT-IDENTICAL): no advection — not a single traced
    #   op is added (static Python gate in the model step).
    # ``"superbee"``: each step computes the W-grid superbee advective
    #   tendency of the CARRIED tke (Veros tke[tau]) from the PRE-STEP
    #   velocities (Veros u[tau] via calculate_velocity_on_wgrid) and applies
    #   it AFTER the implicit TKE solve with Adams-Bashforth-2 weights on the
    #   tendency history (Veros tke.py:286-323):
    #       tke ← tke + dt_tracer·((1.5+AB_eps)·dtke^n − (0.5+AB_eps)·dtke^{n-1})
    #   NOTE the dt's: the implicit TKE solve uses dt_mom (Veros tke.py:137)
    #   but the advection AB2 increment AND its uCFL weight use dt_tracer
    #   (Veros tke.py:318, advection.py:47) — they differ under asynchronous
    #   dt_mom≠dt_tracer stepping (global_4deg: 1800 s vs 86400 s). AB_eps is
    #   the model's ``ab2_epsilon`` (the one AB2 epsilon — not redefined).
    #   The tendency history is carried on ``state.dtke`` (zero on the first
    #   step, like Veros's zero-initialised dtke[taum1]). Requires
    #   ``prognostic=True`` (advecting a diagnostic TKE is a config error).
    advection_scheme: str = "none"
    # HISTORICAL / currently unused: the MPAS TKE bridge no longer applies an
    # explicit-diffusion CFL post-cap (make_tke_profiles_mpas is implicit-only
    # — the backward-Euler solve is unconditionally stable; the C-grid zdftke
    # path and NEMO cap nothing, and a 0.25*dz^2/cfl_cap_dt_s ceiling bound in
    # convective columns, breaking closure equivalence across grids).  The
    # field is retained for config compatibility; the KPP MPAS bridge keeps
    # ITS cap via KPPConfig.cfl_cap_dt_s (KPP also has an explicit path).
    cfl_cap_dt_s: float = 300.0
    # ``eice``: under-ice attenuation of the lc/etau wave-driven TKE sources
    #   (NEMO nn_eice).  0 (default, BIT-IDENTICAL) = no attenuation — the
    #   orchestrators do not thread ice concentration, so both kernels inject
    #   full wave TKE even under compact ice.  Nonzero modes thread
    #   ``surface_forcing.ice_concentration`` as an EFFECTIVE ``ice_frac``
    #   into the kernels' built-in ``(1-ice_frac)`` factor:
    #     1 -> eff = tanh(10*fi)   (factor 1-tanh(10*fi), NEMO nn_eice=1)
    #     2 -> eff = fi            (factor 1-fi, NEMO nn_eice=2)
    #     3 -> eff = min(4*fi, 1)  (factor max(0,1-4*fi), NEMO nn_eice=3 —
    #          the ORCA1 namelist choice; wave TKE killed at fi >= 0.25).
    #   2026-07-18 audit: the kernels ALWAYS supported ``ice_frac`` but no
    #   caller supplied it — under-ice TKE injection over-mixed the Arctic.
    eice: int = 0              # 0 off | 1 tanh(10fi) | 2 fi | 3 min(4fi,1)


# --- LMD94 nonlocal-transport constants (Large, McWilliams & Doney 1994, eq. 20 + App. B) ---

    # NEMO nn_mxlice: the ln_mxl0 anchor under sea ice (zdftke.f90:605-633).
    # 0 (DEFAULT, main's behaviour) = CASE 0, no scaling.  2 = CASE 2,
    # ``((1-fr_i)*zraug*taum + fr_i*hm_i*2)*tmask`` with raw ``fr_i`` and SI3's
    # mean thickness ``hm_i`` (OceanSurfaceForcing.ice_concentration and
    # .ice_mean_thickness_hm_i, both required); needs the masked anchor.
    nemo_mxlice: int = 0
    # NEMO's nn_mxl bottom-up scan starts at jpkm1 and therefore reads
    # e3t_3d(jpk), the masked dummy-bottom T-cell thickness. Generic grids do
    # not carry that extra slot. A record-backed NEMO card may select this arm
    # and supply ``z_coord.nemo_e3t_jpk``; missing data then raises.
    nemo_mxl_terminal_e3t: bool = False
    # nn_etau=1 penetration masks, zdftke.f90:500-501 (`* wmask(jk) *
    # tmask(1)`). The historical injection also fills dry W rows, which the
    # nn_mxl bottom-up sweep then carries into wet cells. Card-selected.
    nemo_etau_wmask: bool = False
    # NEMO's rab_3d_t/bn2_t (eosbn2.F90) with every source operation rounded
    # before its consumer; the compiled default lets XLA contract them.
    # Card-selected.
    nemo_bn2_source_rounded: bool = False
    # zdf_sh2's r3u/r3v at the whole-step entry level (RK3 zdf_phy(Nbb,Nbb),
    # zdfsh2.F90 e3w_1d*(1+r3u(Kmm))), not the stage Kmm. Card-selected.
    # None preserves main's resolved RK3-WS behavior: use step-entry SSH when
    # that operand is supplied.  Certified cards state True or False.
    nemo_sh2_step_entry_ssh: bool | None = None
    # zdftke.f90:466,472 recurrences with each product rounded before its
    # subtraction (NEMO's build has no FMA); the default lets XLA contract.
    # Card-selected.
    nemo_tke_solve_source_rounded: bool = False
    # zdf_sh2 on the T-pivot row's north V face (zdfsh2.f90:98-113): wet raw
    # vmask, north avm_k and r3v ssh from the fold images (lbcnfd.f90:584-720)
    # instead of a wall. Card-selected.
    nemo_sh2_fold_top_v: bool = False
    # zdftke.f90:420 zdiag and :423-426 RHS with every operation rounded in
    # written order (NEMO's build has no FMA). Card-selected.
    nemo_tke_matrix_rhs_source_rounded: bool = False
    # zdf_sh2's step-entry r3u/r3v rounded before zdfsh2.f90:104-108 adds 1
    # (NEMO stores pr3u/pr3v, domqco.f90:266-269); the default lets XLA fuse
    # the quotient into an FMA with the "1 +". Card-selected.
    nemo_sh2_r3_source_rounded: bool = False
    # zdf_sh2's step-entry r3u/r3v as NEMO forms them, (num * r1_hu_0) times
    # the stored 1/e1e2u (domqco.f90:266-269); the default divides, which
    # XLA folds with r1_hu_0 into one constant. Card-selected.
    nemo_sh2_r3_stored_reciprocal: bool = False

_LMD94_C_S = 98.96       # c_s, scalar convective constant (App. B)
_LMD94_EPSILON = 0.1     # epsilon, surface-layer fraction (App. A/B)
# C_s = C* kappa (c_s kappa epsilon)^(1/3) (LMD94 eq. 20; POP/CVMix ``Cg``). At kappa = 0.4
# this is 6.3275155; LMD94 prints 6.33 (rounded) and CVMix hard-codes 6.32739901.
_LMD94_GAMMA_NONLOCAL = (constants.lmd94_c_star * constants.kappa_von_karman
                         * (_LMD94_C_S * constants.kappa_von_karman * _LMD94_EPSILON) ** (1.0 / 3.0))


class KPPConfig(NamedTuple):
    """LMD94-style K-Profile Parameterization.

    Extends the Large, McWilliams & Doney (1994) KPP boundary-layer
    parameterization with linear interpolation for h_bl, proper
    turbulent velocity scales, and interior convective instability
    handling.

    The caller should supply surface wind stress (tau_x, tau_y) and
    surface buoyancy flux (B_f) so that friction velocity and turbulent
    velocity scales can be computed correctly.  If these are not
    provided, simplified proxies from the ocean state are used.
    """
    Ri_crit: float = 0.3    # Critical bulk Richardson number (Large, McWilliams & Doney 1994; matches NCAR POP2 / MOM6 default)
    Cv: float = 1.6          # Unresolved shear coefficient
    kappa_vk: float = constants.kappa_von_karman
    K_max: float = 1.0       # Maximum diffusivity [m^2/s]
    K_bg: float = 1e-5       # Background diffusivity [m^2/s]
    A_bg: float = 1e-4       # Background viscosity [m^2/s]
    gamma_T: float = _LMD94_GAMMA_NONLOCAL  # Non-local transport coefficient for T
    gamma_S: float = _LMD94_GAMMA_NONLOCAL  # Non-local transport coefficient for S
    K_conv: float = 1.0      # Convective mixing diffusivity [m^2/s]
    Ri_conv: float = 0.0     # Ri threshold for convective instability
    K_0_shear: float = 5e-3  # LMD94 interior shear instability peak K [m^2/s]
    Ri_0: float = 0.7        # LMD94 critical Ri for interior shear mixing
    c_s: float = _LMD94_C_S  # LMD94 scalar stability constant (App. B; V_t^2 + scalar convective scale)
    epsilon_lmd: float = _LMD94_EPSILON  # LMD94 surface-layer fraction (App. A/B)
    # LMD94 Eq. 23 unresolved-shear variance V_t^2 carries a (-beta_T)^1/2
    # prefactor (beta_T = -0.2 fixed, App. B); applied EXPLICITLY in kpp.py so
    # Cv keeps its standard standalone value 1.6 (it does NOT absorb sqrt(0.2)).
    neg_beta_T: float = 0.2   # = -beta_T (LMD94 App. B; V_t^2 prefactor)
    # LMD94 Appendix B separate momentum/scalar velocity scales w_m, w_s.
    # In the code's sign convention zeta = d/L_MO ≥ 0 for unstable, so the
    # weakly-unstable→convective transition is at |zeta| = zeta_{m,s}_abs
    # (= −zeta_{m,s} of LMD94).  a_*/c_* are chosen by LMD94 so the
    # convective scale w = kappa·(a·u*³ + c·kappa·B_f·d)^{1/3} joins the
    # weakly-unstable kappa·u*·(1+16|zeta|)^{1/4 (m), 1/2 (s)} continuously.
    zeta_m_abs: float = 0.2   # |zeta| momentum weakly→convective join (LMD94 zeta_m=−0.2)
    zeta_s_abs: float = 1.0   # |zeta| scalar   weakly→convective join (LMD94 zeta_s=−1.0)
    a_m: float = 1.26         # LMD94 momentum convective constant
    c_m: float = 8.38         # LMD94 momentum convective constant
    a_s: float = -28.86       # LMD94 scalar convective constant (slope = c_s)
    crossing_sharpness: float = 20.0  # Sigmoid sharpness for h_bl crossing-depth selector
    crossing_threshold: float = 0.1   # Crossing-strength threshold for h_bl blend
    # Timestep [s] used to derive the explicit-diffusion CFL ceiling
    # A_v_max = 0.25 * min(dz_k, dz_k+1)^2 / cfl_cap_dt_s on the MPAS path.
    # MUST be set to the ocean dynamics dt for the cap to be correct: a
    # value smaller than the real dt over-damps; larger risks instability.
    # Default 300.0 preserves the historical hard-coded estimate.
    cfl_cap_dt_s: float = 300.0
    # --- Monin-Obukhov similarity (Businger-Dyer) + u* proxy (#518 item 10) ---
    # Businger-Dyer MOST stability-function constants (Businger et al. 1971,
    # used by LMD94): the unstable (1 + 16|zeta|) and stable (1 + 5*zeta)
    # coefficients in the weakly-(un)stable velocity scales.  Fixed published
    # constants (like a_m/c_m above) — excluded from training.
    businger_unstable_coeff: float = 16.0   # (1 + 16|zeta|)^{1/4,1/2} weakly-unstable scale
    businger_stable_coeff: float = 5.0      # 1/(1 + 5*zeta) stable suppression
    # u_star proxy ratio when wind stress is absent: u* ~ ratio*|U_surface|
    # (~sqrt(C_d) drag-like closure knob).
    ustar_speed_ratio: float = 0.01
    # --- Langmuir turbulence (KPP-Langmuir wave-enhanced surface mixing) ---
    # Langmuir circulations (wind + Stokes-drift shear) enhance surface
    # boundary-layer mixing. Enhancement factor eps_L = sqrt(1 + C_L/La_t^2)
    # (>= 1) on the KPP velocity scales, where La_t is the turbulent Langmuir
    # number. Opt-in; default off is byte-identical to classical KPP.
    enable_langmuir: bool = False    # opt-in Langmuir enhancement
    langmuir_coeff: float = 0.08     # C_L in eps_L = sqrt(1 + C_L/La_t^2)
    langmuir_number_default: float = 0.3  # fallback La_t when no Stokes-drift input
    # ``eice``: under-ice attenuation of the KPP turbulent velocity scales
    #   (NEMO nn_eice numbering; mirrors TKEConfig.eice).  Compact sea ice caps
    #   the surface, so the surface-forcing-driven w_m/w_s — and hence BOTH the
    #   bulk-Ri boundary-layer depth (via V_t^2) and the mixing coefficients —
    #   are scaled by (1 - eff) under ice.  0 (default, BIT-IDENTICAL) = off;
    #   1 = eff=tanh(10fi) (factor 1-tanh(10fi));
    #   2 = linear eff=fi (factor 1-fi);
    #   3 = eff=min(4*fi,1) (max(0,1-4*fi), matches NEMO nn_eice=3, mixing
    #   killed at fi>=0.25).  Consumes surface_forcing.ice_concentration
    #   (2026-07-19: the KPP grids' Arctic halocline erosion — over-deep MLD +
    #   Siberian salty — that TKEConfig.eice fixed on the TKE grid but never
    #   reached the KPP grids).
    eice: int = 0              # 0 off | 1 tanh(10fi) | 2 fi | 3 min(4fi,1)
    # N^2 for V_t^2, the interior Richardson number and the convective trigger (ENSO core-0030).
    # "adiabatic": the local buoyancy gradient (both cells of an interface at one pressure), as LMD94,
    # CVMix/MOM6, MITgcm and POP.  "insitu_signed": the earlier difference of in-situ densities at each
    # cell's own pressure (biased by g^2/c_s^2, about +4e-5 s^-2), kept bit for bit.  User-approved default 2026-11-20 (published form).
    n2_mode: str = "adiabatic"
    # Velocity scale w_s inside the unresolved shear V_t^2 of the bulk Richardson
    # number.  "column" (the old behaviour, kept selectable): w_s at each depth d for
    # a boundary layer of depth h_bl_prev, or of the full column when the caller
    # passes no h_bl_prev (no caller in any lane does), so the surface-layer cap
    # d_eff = min(d, epsilon*h) does not act and wind-driven mixing is scaled with
    # the whole ocean depth (tropical h_bl 279 m on a coupled aquaplanet day-30
    # state).  "candidate" (default): the CVMix / MOM6 form,
    # each candidate depth d is its own boundary-layer depth and w_s is taken at
    # sigma = epsilon of it, d_eff = epsilon*d, in stable and unstable forcing
    # (CVMix cvmix_kpp_compute_turbulent_scales_1d_OBL with l_LMD_ws = .false.,
    # its default; MOM6 MOM_CVMix_KPP.F90 KPP_compute_BLD, Vt_layer = 1.0 and
    # OBL_depth = cell-centre depth).
    vt2_velocity_scale: str = "candidate"
    # Surface buoyancy flux in the KPP velocity scales.  True (default, user decision
    # 2026-11-26): the actual flux, with zeta = d_eff kappa B_f / u*^3 written without a
    # division by B_f, as LMD94 and CVMix (cvmix_kpp_compute_turbulent_scales_1d_OBL) use
    # it.  False (legacy): |B_f| below float32 machine epsilon (1.19e-7 m^2/s^3) is
    # replaced by that floor with the same sign, which covers most tropical fluxes.
    actual_buoyancy_flux: bool = True
    # Gradient surrogates (docs/88 6.12 (a2)): the boundary-layer base switch (K_bl inside, interior K below
    # sigma = 1) and the convective switch (K_conv where N2 < Ri_conv) keep their exact forward values but
    # take the derivative of a logistic blend in the backward pass, with these widths (numerical, stated
    # before use, never fitted).  False (default): exact gradients of the step functions.
    gradient_surrogates: bool = False
    surrogate_switches: str = "bl_base,convective"   # which switches get a surrogate (comma list)
    surrogate_width_sigma: float = 0.1     # in sigma = depth / h_bl
    surrogate_width_n2: float = 1.0e-6     # in N2 [s^-2]
    # Stable-forcing Monin-Obukhov depth limit (LMD94 Sec. 4; CVMix lMonOb, not
    # Stokes-MOST): under stabilising surface buoyancy forcing the boundary layer
    # is no deeper than L = u*^3 / (kappa * B_stab), B_stab = max(-B_f, 0).
    # The min is C1-smoothed over ``mo_limit_width_m`` [m] and the stable part of
    # -B_f over ``mo_stable_width_bf`` [m^2/s^3] (RULE 5); both 0 give CVMix's
    # hard limit exactly.  False: no limit (CVMix / MOM6 default .false.).
    monin_obukhov_limit: bool = True
    mo_limit_width_m: float = 1.0
    mo_stable_width_bf: float = 1.0e-10
    # Boundary-layer structure: "legacy" (top-cell potential-density reference,
    # centre-depth crossing average, centre K averaged to interfaces) or
    # "cvmix" (MOM6 surface-layer/local-pressure reference, CVMix (1-eps/2) Ri,
    # smoothed first-crossing quadratic interpolation, interface K).
    # "legacy" stays the default (#2583, vote of 2026-12-31).  30 days of January
    # 2010 on the 1-degree tripole, 75 levels, ERA5 forcing, start from ORAS5; rms
    # error against ORAS5 daily means, days 1-30, ice-free cells (mean error):
    #
    #                     surface temperature [K]        mixed-layer depth [m]
    #                     legacy         cvmix           legacy         cvmix
    #   global            0.54 (+0.12)   0.73 (+0.42)    36.5 (+9.2)    23.4 (-5.6)
    #   65S-40S           0.58 (-0.04)   0.93 (+0.61)    22.0 (+11.3)   14.6 (-8.4)
    #   40S-15S           0.60 (+0.33)   0.89 (+0.71)     8.8 (-1.6)     9.8 (-6.1)
    #   15S-15N           0.42 (+0.19)   0.49 (+0.33)    18.7 (-2.8)    17.9 (-8.4)
    #   15N-40N           0.52 (-0.10)   0.49 (+0.10)    42.3 (+21.7)   20.4 (-2.1)
    #   40N-65N           0.55 (-0.01)   0.54 (-0.07)    91.9 (+50.4)   58.3 (+4.2)
    #
    # One January only.  cvmix is the closer one to compiled CVMix, and its
    # mixed layer in the southern summer is too shallow and too warm.
    bld_structure: str = "legacy"
    # cvmix structure only: CVMix floor V_t^2 >= minVtsqr [m^2/s^2], applied as
    # a C1 smooth max of this width (0 = CVMix's hard max).  Exact outside
    # |V_t^2 - min_vt2| >= width/2; at most width/8 above the hard max.
    min_vt2: float = 1e-10
    min_vt2_width: float = 1e-11
    # cvmix structure only: the boundary-layer depth is floored at the top-cell
    # thickness (MOM6) by a C1 smooth max of this width, as a fraction of that
    # thickness (0 = MOM6's hard max).
    bl_min_depth_width_frac: float = 0.01
    # Half-widths of the C2 quintic smooth forms of five switches on model state
    # (kpp._smooth_step; RULE 5).  0.0 selects the hard switch exactly.
    conv_n2_width: float = 0.0        # [1/s^2] N^2 width of the interior convective switch
    bl_edge_width: float = 0.0        # [-] sigma width of the inside/outside boundary-layer blend
    nonlocal_gate_width: float = 0.0  # [m^2/s^3] surface-buoyancy-flux width of the non-local gate
    stability_branch_width: float = 0.0  # [m^2/s^3] B_f width of the stable/unstable velocity-scale blend
    zeta_join_width: float = 0.0      # [-] |zeta| width of the weak-unstable/convective join
    # Gradient-conditioning forms of the "legacy" boundary-layer depth search
    # ("cvmix" has its own smooth forms and refuses these).  Off = unchanged.
    n2_floor_width: float = 0.0       # [1/s^2] smooth positive part of N^2 in the V_t^2 N
    crossing_weight_floor: float = 0.0  # [-] additive floor of the crossing-weight normaliser
    # True: crossing depth linearly interpolated inside the selected level bracket
    # (LMD94 form, continuous in the state); False: level depth z_k.
    crossing_linear_interp: bool = False


class CATKEConfig(NamedTuple):
    """CATKE: Convective-Adjustment Turbulent-Kinetic-Energy vertical mixing.

    One-equation prognostic-TKE closure (Wagner et al. 2025, JAMES,
    doi:10.1029/2024MS004522), calibrated to a suite of large-eddy
    simulations. Distinct from :class:`TKEConfig` (Gaspar/Burchard): CATKE
    derives a DYNAMIC convective mixing length (Deardorff ``w*^3/Jb`` scaling
    — predicting both convective-layer depth AND timescale) and blends three
    Richardson-number regimes (high/low/negative Ri) with SEPARATE coefficients
    for momentum (u), tracers (c) and TKE (e).

    Diffusivities at interfaces:  ``K_X = l_X * w*`` with ``w* = sqrt(max(e, e_min))``.
    Mixing length:  ``l_X = min(H, max(sigma_X * l_stable, l_convective_X))`` with

        l_stable     = min(c_surface_shear*depth, c_bottom_shear*hab, w*/sqrt(N^2+))
        sigma_X(Ri)  = scale(Ri; c_un_X, c_lo_X, c_hi_X, c_ri_lower, c_ri_width)
        l_convective = c_conv_X * w*^3/(Jb+Jb_eps) * (1 - c_sheared_plume*Ri_f)  [convecting]
                     = c_entr_X * Jb/(w* N^2 + Jb_eps)                           [entraining]

    Dissipation:  ``eps = e * sqrt(|e|) / l_D`` (l_D uses the ``c_*_diss`` regime
    coefficients: ``l_stable / sigma_D`` max'd with the convective length).
    Surface TKE flux:  ``Q_e = -c_w_ustar*u*^3 - c_w_conv*wConv^3``.

    Field names map 1:1 to Oceananigans ``CATKEMixingLength`` / ``CATKEEquation``
    (Cˢ→c_surface_shear, Cᶜc→c_conv_c, CʰⁱD→c_hi_diss, ...); defaults are the
    LES-calibrated values from Wagner et al. (2025), except ``c_bottom_shear``, which
    the LES do not constrain and Oceananigans sets so the bottom von Kármán constant is 0.4.
    """
    # --- stable (shear) mixing length: surface/bottom + stratification ---
    c_surface_shear: float = 1.131       # Cˢ  surface-distance coefficient
    # Cᵇ bottom-distance coefficient. Oceananigans CATKEMixingLength (main, 8e4f98d, 5 November 2026): Cᵇ = 0.967,
    # chosen so that the near-bottom similarity constant Cᵇ (Cˡᵒu^3 / CˡᵒD)^(1/4) is 0.4, because Cᵇ is not
    # constrained by the surface-forced calibration LES (Wagner et al. 2025, section 3.1.3). Was 0.28 (ENSO core-0026).
    c_bottom_shear: float = 0.967
    c_ri_lower: float = 0.254            # CRi⁰ stability-function lower Ri
    c_ri_width: float = 1.02             # CRiᵟ stability-function width
    c_sheared_plume: float = 0.505       # Cˢᵖ sheared-convective-plume coefficient
    # --- per-variable shear-length coefficients (high / low / negative Ri) ---
    c_hi_u: float = 0.242                # Cʰⁱu momentum, high Ri
    c_lo_u: float = 0.361                # Cˡᵒu momentum, low Ri
    c_un_u: float = 0.370                # Cᵘⁿu momentum, negative Ri
    c_hi_c: float = 0.098                # Cʰⁱc tracers, high Ri
    c_lo_c: float = 0.369               # Cˡᵒc tracers, low Ri
    c_un_c: float = 0.572                # Cᵘⁿc tracers, negative Ri
    c_hi_e: float = 0.548                # Cʰⁱe TKE, high Ri
    c_lo_e: float = 7.863                # Cˡᵒe TKE, low Ri
    c_un_e: float = 1.447                # Cᵘⁿe TKE, negative Ri
    # --- per-variable convective / entrainment length coefficients ---
    c_conv_u: float = 3.705              # Cᶜu  momentum convective length
    c_entr_u: float = 0.0                # Cᵉu  momentum entrainment length
    c_conv_c: float = 4.793              # Cᶜc  tracer convective length
    c_entr_c: float = 0.112              # Cᵉc  tracer entrainment length
    c_conv_e: float = 3.642              # Cᶜe  TKE convective length
    c_entr_e: float = 0.0                # Cᵉe  TKE entrainment length
    # --- dissipation length (CATKEEquation) ---
    c_hi_diss: float = 0.579             # CʰⁱD dissipation, high Ri
    c_lo_diss: float = 1.604             # CˡᵒD dissipation, low Ri
    c_un_diss: float = 0.923             # CᵘⁿD dissipation, negative Ri
    c_conv_diss: float = 3.254           # CᶜD  dissipation convective length
    c_entr_diss: float = 0.0             # CᵉD  dissipation entrainment length
    # --- surface TKE flux ---
    c_w_ustar: float = 3.179             # Cᵂu★ shear-driven surface TKE flux
    c_w_conv: float = 0.383              # CᵂwΔ convective surface TKE flux
    # --- numerics floors / caps (NOT trainable) ---
    minimum_tke: float = 1.0e-9                     # e floor for w* background mixing
    minimum_convective_buoyancy_flux: float = 1.0e-11  # Jb_eps regulariser
    negative_tke_damping_time_s: float = 60.0       # damp spurious negative TKE
    # Diffusivity caps default to inf (= no clip), matching Oceananigans
    # CATKEVerticalDiffusivity; the unconditionally-stable implicit vertical
    # solve tolerates large K.  Set a finite value to clip if desired.
    maximum_viscosity: float = float("inf")           # K_u cap [m^2/s]
    maximum_tracer_diffusivity: float = float("inf")  # K_c cap [m^2/s]
    maximum_tke_diffusivity: float = float("inf")     # K_e cap [m^2/s]
    # Shortwave in CATKE's surface buoyancy flux Jb (ENSO core-0027). Oceananigans' CATKE takes Jb from the top boundary
    # fluxes of T and S only (catke_vertical_diffusivity.jl, top_buoyancy_flux of the top tracer BCs); with
    # penetrating radiation (NumericalEarth/ClimaOcean TwoColorRadiation) the whole shortwave is a body forcing and
    # shortwave_radiative_forcing returns zero for the top flux (radiative_forcing.jl, apply_air_sea_radiative_fluxes.jl),
    # so Jb is formed from the non-solar flux. "exclude" (default) does the same here when the surface forcing
    # carries sw_down: Jb uses q_net - sw_down. "include" keeps the earlier behaviour (Jb from the full q_net).
    # With a skin fraction above 0 (the "auto" or default jerlov_2band path, or sweeney_2band) part of sw_down is
    # absorbed at the top and still sits in the tracer surface flux; it is left out of Jb all the same, as
    # NumericalEarth leaves all shortwave out even where most is absorbed in the top cell. The regional driver uses
    # skin fraction 0, where the split is exact.
    surface_buoyancy_flux_shortwave: str = "exclude"
    # N^2 for CATKE (ENSO core-0029). Oceananigans' CATKE uses the local buoyancy gradient ∂z_b = g (alpha ∂zT - beta ∂zS)
    # (SeawaterBuoyancy), with no compressibility term. "adiabatic" (default) evaluates both cells of an interface
    # at the upper cell's pressure (eos.compute_buoyancy_frequency_adiabatic), which is that local gradient for any
    # EOS. "insitu_signed" keeps the earlier behaviour: the difference of in-situ densities, biased stable by the
    # compressibility of seawater (about +4e-5 s^-2 near the surface with Wright).
    n2_mode: str = "adiabatic"


class EPBLConfig(NamedTuple):
    """Energetic Planetary Boundary Layer (Reichl & Hallberg 2018) settings.

    Field-for-field the MOM6 ``MOM_energetic_PBL`` runtime parameters, with
    MOM6's own defaults except ``vonkar``: legoESM uses 0.4 (the repo's core
    von Karman value) where MOM6 uses 0.41.  A MOM6 parameter block maps onto
    this config one name at a time.  The MOM6 name of each field is given in
    its comment.

    ``dt_s`` has no MOM6 counterpart: MOM6 passes the timestep as an argument,
    while legoESM's vertical-mixing factory signature carries no timestep, so
    ePBL — which is an energy-per-timestep closure — reads it from the config.
    It MUST equal the model timestep; the scheme raises if it is not positive.
    The lat-lon C-grid model does not read it: that model passes its step dt
    to ePBL at run time, as it does for CATKE.
    """
    # --- timestep (no MOM6 equivalent; see class docstring) ---
    dt_s: float = 1800.0

    # --- rotation / decay ---
    omega_frac: float = 0.0        # ML_OMEGA_FRAC
    tke_decay: float = 2.5         # TKE_DECAY
    ekman_scale_coef: float = 1.0  # EKMAN_SCALE_COEF

    # --- energy partition ---
    nstar: float = 0.2                 # NSTAR
    mke_to_tke_effic: float = 0.0      # MKE_TO_TKE_EFFIC
    wstar_ustar_coef: float = 1.0      # WSTAR_USTAR_COEF

    # --- mstar (TKE input = mstar * rho0 * ustar^3 * dt) ---
    mstar_scheme: str = "constant"     # EPBL_MSTAR_SCHEME: constant|om4|reichl_h18
    fixed_mstar: float = 1.2           # MSTAR
    mstar_cap: float = -1.0            # MSTAR_CAP, om4 only (<=0 disables)
    mstar_coef: float = 0.3            # MSTAR2_COEF1 (om4 scheme)
    c_ek: float = 0.085                # MSTAR2_COEF2 (om4 scheme)
    mstar_convect_coef: float = 0.0    # MSTAR_CONV_ADJ
    rh18_mstar_cn1: float = 0.275      # RH18_MSTAR_CN1
    rh18_mstar_cn2: float = 8.0        # RH18_MSTAR_CN2
    rh18_mstar_cn3: float = -5.0       # RH18_MSTAR_CN3
    rh18_mstar_cs1: float = 0.2        # RH18_MSTAR_CS1
    rh18_mstar_cs2: float = 0.4        # RH18_MSTAR_CS2

    # --- mixing length / boundary-layer depth iteration ---
    use_mld_iteration: bool = True     # USE_MLD_ITERATION
    mld_bisection: bool = False        # EPBL_MLD_BISECTION
    # KNOWN DIFFERENCE vs corrected MOM6 logic: True reproduces MOM6's
    # documented EPBL_MLD_ITER_BUG (wrong next-iteration bounds when successive
    # guesses rise by exactly mld_tol), which is MOM6's default via
    # ENABLE_BUGS_BY_DEFAULT=.true. (MOM_energetic_PBL.F90:3991-3996, 0e9a561).
    # Set False for the corrected bound ordering.
    mld_iter_bug: bool = True          # EPBL_MLD_ITER_BUG
    max_mld_its: int = 20              # EPBL_MLD_MAX_ITS
    mld_tol: float = 1.0               # EPBL_MLD_TOLERANCE [m]
    mixlen_exponent: float = 2.0       # MIX_LEN_EXPONENT
    translay_scale: float = 0.1        # EPBL_TRANSITION_SCALE
    min_mix_len: float = 0.0           # EPBL_MIN_MIX_LEN [m]
    vonkar: float = constants.kappa_von_karman  # VON_KARMAN (legoESM 0.4; MOM6 0.41)

    # --- turbulent velocity scale ---
    wt_scheme: str = "cube_root_tke"   # EPBL_VEL_SCALE_SCHEME: cube_root_tke|reichl_h18
    vstar_scale_fac: float = 1.0       # EPBL_VEL_SCALE_FACTOR
    vstar_surf_fac: float = 1.2        # VSTAR_SURF_FAC

    # --- solver numerics ---
    max_kd_its: int = 20               # ePBL_column's hard-coded max_itt
    ustar_min: float = 1.45842e-18     # EPBL_USTAR_MIN [m/s]

    # --- machine-learning equation-discovery options (Sane et al. 2026) ---
    eqdisc_shape: bool = False         # EPBL_EQD_DIFFUSIVITY_SHAPE
    eqdisc_v0: bool = False            # EPBL_EQD_DIFFUSIVITY_VELOCITY
    eqdisc_v0h: bool = False           # EPBL_EQD_DIFFUSIVITY_VELOCITY_H
    eqd_v0_lower_cap: float = 1.0e-4   # EPBL_EQD_DIFFUSIVITY_V0_LOWER_CAP [m/s]
    eqd_v0_upper_cap: float = 0.1      # EPBL_EQD_DIFFUSIVITY_V0_UPPER_CAP [m/s]
    eqd_bflux_lower_cap: float = -7.0e-7  # ..._BFLUX_LOWER_CAP [m^2/s^3]
    eqd_bflux_upper_cap: float = 7.0e-7   # ..._BFLUX_UPPER_CAP [m^2/s^3]
    eqd_sigma_max_lower_cap: float = 0.1  # ..._SIGMA_MAX_LOWER_CAP
    eqd_sigma_max_upper_cap: float = 0.7  # ..._SIGMA_MAX_UPPER_CAP
    eqd_eh_upper_cap: float = 2.0         # ..._EH_UPPER_CAP
    eqd_lh_cap: float = 8.0               # ..._LH_CAP
    eqd_f_lower: float = 2.5384e-7        # ..._CORIOLIS_LOWER_CAP [1/s]
    eqd_shape_function_epsilon: float = 0.01  # ..._SHAPE_FUNCTION_EPSILON

    # --- RULE 5 smooth switches (no MOM6 equivalent; issue #2180) ---
    # Sharpness [1/units of the switched quantity] of the logsumexp/softplus/
    # sigmoid forms (legoesm.core.smooth) that replace MOM6's max/min/clip/
    # where on traced state.  math.inf = MOM6's exact switch.  One field per
    # unit class; the default width is 1/sharpness.  The sites each field
    # controls and the gap to MOM6 they cost are listed in epbl.py.
    smooth_bflux_sharpness_s3m2: float = 1.0e10   # [s^3/m^2] buoyancy flux
    smooth_energy_sharpness_m2j: float = 1.0e6    # [m^2/J] TKE / PE per area
    smooth_colht_sharpness_per_m: float = 1.0e10  # [1/m] column-height change
    smooth_ratio_sharpness: float = 1.0e3         # [1] nondimensional ratios
    smooth_velocity_sharpness_s_m: float = 1.0e6  # [s/m] velocity scales
    smooth_slope_sharpness: float = 1.0e10        # [1] d(ColHt)/d(Kddt_h), ~1e-5

    # --- background floors added to the ePBL diffusivity ---
    K_bg: float = 1.0e-5               # KD   [m^2/s]
    A_bg: float = 1.0e-4               # KV   [m^2/s]

    # --- operator-split ordering (no MOM6 parameter; see note) ---
    # False (legoESM default, same as KPP): K is diagnosed from the
    # step-entry state, before this step's surface flux is applied.
    # True: K is diagnosed from the state AFTER the surface flux, as MOM6
    # does (applyBoundaryFluxes precedes energetic_PBL).  Both converge to
    # the same answer as dt -> 0.  Honoured by the ocean SCM only; every
    # other driver raises if it is set.
    k_after_surface_flux: bool = False


#: Canonical set of vertical-mixing closures ``compute_vertical_K_profiles``
#: dispatches. SINGLE SOURCE OF TRUTH -- the k_profiles.py fail-loud raise reads
#: this instead of a hand-copied literal list, exactly as ``VALID_EOS_SCHEMES``
#: backs ``make_eos_fn`` (so the dispatch and the "valid schemes" message can
#: never drift). Every member is reachable through the public YAML key
#: ``ocean.physics.vertical_mixing.scheme`` (pinned by test_config_footguns).
VALID_VERTICAL_MIXING_SCHEMES = frozenset(
    {"none", "constant", "richardson", "tke", "catke", "kpp", "epbl"}
)


class VerticalMixingConfig(NamedTuple):
    """Top-level vertical mixing configuration."""
    scheme: str = "constant"  # one of VALID_VERTICAL_MIXING_SCHEMES
    constant: ConstantVerticalMixingConfig = ConstantVerticalMixingConfig()
    richardson: RichardsonVerticalMixingConfig = RichardsonVerticalMixingConfig()
    kpp: KPPConfig = KPPConfig()
    epbl: EPBLConfig = EPBLConfig()
    tke: TKEConfig = TKEConfig()
    catke: CATKEConfig = CATKEConfig()
    # Tidal mixing is ADDITIVE: when ``tidal.enabled=True`` the
    # caller computes a ``K_tidal(x, y, z)`` field via
    # :func:`legoesm.ocean.physics.vertical_mixing.tidal.compute_tidal_diffusivity`
    # and adds it on top of the diffusivity field from ``scheme``
    # before applying the tracer mixing step.  Default off
    # (``enabled=False``) preserves bit-exact regression on legacy
    # configs.  NOTE: ``make_vertical_mixing_physics`` / ``make_ocean_physics``
    # do NOT apply tidal mixing and RAISE if ``enabled=True`` — apply it via
    # ``ocean.coupler.tidal_mixing_apply.apply_tidal_mixing_step`` so it cannot
    # silently no-op inside the physics composition.
    tidal: TidalMixingConfig = TidalMixingConfig()
    # Internal wave-driven mixing (NEMO zdfiwm, de Lavergne 2020) is
    # ADDITIVE like tidal, but — unlike tidal — it contributes to BOTH the
    # tracer diffusivity and the momentum viscosity, so it is applied
    # inside ``k_profiles.compute_vertical_K_profiles`` (the implicit
    # vertical-mixing path), AFTER the primary closure — exactly NEMO's
    # zdfphy ordering (zdf_tke, then zdf_iwm adds onto avt/avs/avm).
    # ``make_vertical_mixing_physics`` / ``make_ocean_physics`` RAISE if
    # ``iwm.enabled=True`` (the explicit-tendency path cannot honour it),
    # mirroring the tidal guard above.  Default off ⇒ bit-exact legacy.
    iwm: IWMConfig = IWMConfig()
    # Double-diffusive mixing (NEMO zdfddm; Merryfield 1999) is ADDITIVE like
    # iwm, but contributes a SEPARATE salt (avs) vs heat (avt) diffusivity, so
    # it is applied in the implicit vertical-mixing path AFTER the primary
    # closure and routes the salinity solve through its own diffusivity
    # (``K_v + (avs - avt)``); momentum (avm) is untouched, matching zdfddm.
    # Requires ``implicit_vertical_mixing=True`` (the shared-K explicit/pair
    # path cannot carry avs != avt).  Default off ⇒ bit-exact legacy.
    ddm: DoubleDiffusionConfig = DoubleDiffusionConfig()
    # ----- Background composition (Phase-2 #1317 T23) -----
    # How the model-level background floors (``A_v``/``K_v`` on the ocean
    # config, threaded to ``compute_vertical_K_profiles`` as
    # ``A_v_background``/``K_v_background``) compose with the ACTIVE
    # closure's own output (``K_vmix``/``A_vmix``, which already carries its
    # OWN internal MAX-floor — e.g. NEMO zdftke avm=max(rn_ediff*mxl*sqrt(en),
    # avm0), zdftke.F90:713-716).
    #   "additive" (default, BIT-IDENTICAL legacy): K_v_total = K_v_background
    #     + K_vmix — the model-level floor is ADDED on top of the closure's
    #     own (already-floored) output. NEMO has NO such extra addition: its
    #     background enters ONLY as the MAX floor inside zdftke/zdfevd
    #     themselves. In a stable thermocline where zdftke's own MAX floor
    #     already binds at avtb (=K_v_background under the nemo_dino_kamm
    #     card), the additive composition DOUBLES the background diffusivity
    #     (K_v_background + K_v_background = 2x avtb) before any EVD
    #     contribution is even added.
    #   "nemo_max_floor": K_v_total = max(K_v_background, K_vmix) — the
    #     model-level floor participates in the SAME max-floor semantics
    #     NEMO uses everywhere (zdftke avm/avt, zdfevd's stable branch),
    #     nothing is ADDED. Convection (enhanced_diffusion) composes the
    #     same way: the "stable branch" background (K_bg / nu_bg, the EVD
    #     zdfevd non-firing value) folds INTO the same max, not a second
    #     additive term — EVD acting only where ``N²<0`` still fires the
    #     K_conv branch (unaffected; only the STABLE branch's contribution
    #     to the total changes from +K_bg to a no-op max).
    # Unknown values raise (dispatch hardening); consulted only by
    # ``compute_vertical_K_profiles`` (k_profiles.py).
    vmix_background_mode: str = "additive"


# --- FESOM2-JAX FORCA20 TKE constants (fesom_jax/config.py, fesom_jax/tke.py,
#     fesom_jax/cvmix_tke.py; CORE2 namelist) ---
_FESOM2_TKE_CD = 3.75           # namelist tke_cd: surface TKE flux coefficient
_FESOM2_TKE_C66 = 6.6           # Prandtl law Pr = clamp(6.6 Ri, 1, 10)
_FESOM2_A_VER = 1.0e-4          # background vertical viscosity [m^2/s]
_FESOM2_K_VER = 1.0e-5          # background vertical diffusivity [m^2/s]
_FESOM2_KAPPAM_MAX = 100.0      # KappaM ceiling [m^2/s]
_FESOM2_TKE_MIN = 1.0e-6        # TKE floor [m^2/s^2]


def tke_fesom2_card() -> TKEConfig:
    """TKE constant set matching the FESOM2-JAX reference closure (TkeConfig).

    Field-by-field mapping to FESOM2 (fesom_tke.c / cvmix_tke, TkeConfig):

    - prognostic=True             FESOM2 carries prognostic TKE (one backward-
                                   Euler step per model step); legoESM default
                                   is the diagnostic Mode-B chain.
    - prandtl_mode="richardson"   FESOM2 Pr = clamp(6.6*Ri, 1, 10); the Veros
                                   "richardson" branch is clamp(prandtl_ri_coeff*Ri, 1, 10).
    - prandtl_ri_coeff=6.6        FESOM2 TKE_C66.
    - enable_kappaH_profile=False FESOM2 background Kv is a constant (no Bryan-Lewis).
    - kappaM_min=1.0e-4           FESOM2 A_VER (background Av).
    - kappaH_min=1.0e-5           FESOM2 K_VER (background Kv).
    - kappaM_max=100.0            FESOM2 kappaM_max (binds only off the "unit" Prandtl path).
    - tke_background=1.0e-6       FESOM2 tke_min (interior floor).
    - tke_surface_min=1.0e-6      FESOM2 has ONE floor (tke_min); legoESM's
                                   separate 1e-4 surface floor would hold 100x
                                   FESOM's TKE under weak wind.
    - surface_bc="veros_flux"     FESOM2 Neumann (flux) surface BC.
    - surface_flux_coeff=3.75     FESOM2 namelist tke_cd multiplying (|tau|/rho0)^1.5.
    - kappa_convention="veros_sqrte"  FESOM2 KappaM = c_k*mxl*sqrt(tke) (Veros);
                                   the legacy Gaspar form uses sqrt(2 tke).
    - n2_mode="nemo_bn2"          SIGNED N^2 from the locally linearised EOS
                                   (NEMO bn2: alpha dT/dz - beta dS/dz), the same
                                   construction as FESOM2's pressure_bv; a signed
                                   mode also selects the Veros/FESOM2 single
                                   buoyancy length with the wall recursion for
                                   mxl_choice 2, where the legacy clipped in-situ
                                   N^2 selects the two-cell Bougeault-Lacarrere
                                   cap. ("adiabatic" is not wired on MPAS.)

    Already equal by default and left untouched: c_k 0.1, c_eps 0.7,
    alpha_tke 30, mxl_min 1e-8, tke_mxl_choice 2 (Blanke-Delecluse).

    NOT matched: the surface-flux injection thickness -- FESOM2 divides the
    flux by hnode/2 (cvmix_tke dzt_surf, Veros' 0.5*dzw_top) while the legacy
    slots here divide by the interior centre spacing (half the source on
    equal layers); the Veros slots (veros_dz_slots=True) are not wired on the
    MPAS ocean, so the card keeps the legacy slots on BOTH lanes rather than
    differ per lane. FESOM2 adds its Av/Kv backgrounds to the TKE-derived
    diffusivities, legoESM applies kappaM_min/kappaH_min as floors (max), so
    the two differ where the closure's K falls below the background; FESOM2's
    tke_min is a per-step hard floor on the field, legoESM's tke_background is
    the closure's seed/floor value, not a bit-identical implementation.
    """
    return TKEConfig(
        prognostic=True,
        prandtl_mode="richardson",
        prandtl_ri_coeff=_FESOM2_TKE_C66,
        enable_kappaH_profile=False,
        kappaM_min=_FESOM2_A_VER,
        kappaH_min=_FESOM2_K_VER,
        kappaM_max=_FESOM2_KAPPAM_MAX,
        tke_background=_FESOM2_TKE_MIN,
        tke_surface_min=_FESOM2_TKE_MIN,
        surface_bc="veros_flux",
        surface_flux_coeff=_FESOM2_TKE_CD,
        kappa_convention="veros_sqrte",
        n2_mode="nemo_bn2",
    )
