# Everywhere-on aerosol defaults — RULE 3

Owner decision: 2026-12-18; comparison against 1251e0201a after merging main 31aebfeb8a.
Both scaling preferences are shown; external = RRTMGP grey/volcanic, CAM = species-wise bulk optics.
Resolved through read_yaml_with_includes + each driver's shared AMIP parser defaults; CLI overrides absent.
These are configuration changes, not simulated climate measurements. Non-RRTMGP rows change a dormant preference only.

| Committed argument deck | External before | External after | CAM before | CAM after | Radiation |
|---|---|---|---|---|---|
| `config/amip/amip_aug13_control.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_aug13_land.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_campaign_mpas.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_canopy_snow_mask_ab.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_ifs49r1.yaml` | False | True | None | True | ecrad_ifs |
| `config/amip/amip_ifs49r1_enthcons.yaml` | False | True | None | True | ecrad_ifs |
| `config/amip/amip_kain_fritsch_wrf_c12.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_land_calibrated.yaml` | False | True | None | True | gray |
| `config/amip/amip_land_v6.yaml` | False | True | None | True | gray |
| `config/amip/amip_production.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_boutle_relvar.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_cam6_cirrus.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_cam6_conv_water_rad.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_cam6_rad_specified_nc.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_cam6_snow_rad.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_cam6_subgrid_growth.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_clubb_host_omega.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_clubb_mf.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_dynamics_only_gradient.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_edge_damping.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_emanuel.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_flux_fct.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_fp32_land64_micro64.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_fv3duo_c24.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_fv3duo_c48.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_icon_wms.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_kh_pressure.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_l36.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_production_latlon48.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_mg2_specified_nc_sed.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_positivity_after_zm.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_ppm.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_prognostic_nc.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_saved_mesh.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_seaice_melt_albedo.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_spectral_t31.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_production_vert4_tracer.yaml` | True | True | None | True | rrtmg |
| `config/amip/amip_realism_c12.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_reference_r5_land.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_sota.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_sundqvist_l36.yaml` | False | True | None | True | rrtmg |
| `config/amip/amip_sundqvist_latlon24.yaml` | False | True | None | True | rrtmg |
| `config/cmip/cmip_ocean_3D.yaml` | False | True | None | True | rrtmg |
| `config/cmip/cmip_ocean_slab.yaml` | False | True | None | True | rrtmg |
| `config/cmip/cmip_tuned_physics.yaml` | False | True | None | True | rrtmgp |
| `config/esoteric/deepmip_eocene_1x.yaml` | True | True | None | True | rrtmg |
| `config/esoteric/deepmip_eocene_5x.yaml` | True | True | None | True | rrtmg |
| `config/esoteric/em2009_aquaplanet.yaml` | True | True | None | True | rrtmg |
| `config/esoteric/em2009_base.yaml` | True | True | None | True | rrtmg |
| `config/esoteric/em2009_drake.yaml` | True | True | None | True | rrtmg |
| `config/esoteric/em2009_eqpas.yaml` | True | True | None | True | rrtmg |
| `config/esoteric/em2009_ridge.yaml` | True | True | None | True | rrtmg |

Unchanged on both preferences (explicitly on): `config/amip/amip_cam6_bulk_aerosol.yaml`

The CAM bulk deck still selects True explicitly; its per-call False prevents a second scaling of species-wise pre-scaled moments. ecRad already delta-scales aerosols in its own optics.

## Drivers and adapters

All call sites below omit the external flag or inherit the common default; the resolved preference moves False to True when no explicit override is supplied. Absent an override, every caller also inherits the CAM preference None to True; that preference only runs when a CAM aerosol file is selected. Direct RRTMGPConfig users (RCE leaf, AIMIP training, NeuralGCM, radiation matrix) were already True and do not change transport.

| Committed caller | Before | After |
|---|---|---|
| `packages/coupler/legoesm/driver/config.py` (lines 6936, 6376, 740) | False | True |
| `packages/ml/legoesm/da/generate_nmc.py` (lines 644) | False | True |
| `packages/tools/legoesm/forcing/experiments.py` (lines 567, 568) | False | True |
| `scripts/bench/run_levante_gpu_scaling.py` (lines 1023) | False | True |
| `scripts/experiment/check_real_era5_full_loop.py` (lines 62) | False | True |
| `scripts/experiment/ck_sensitivity_vs_era5.py` (lines 253) | False | True |
| `scripts/experiment/write_amip_clubb_lite_config.py` (lines 83) | False | True |
| `scripts/plot/plot_spectral_terrain_restart_2765.py` (lines 34) | False | True |
| `scripts/run/ml_physics_parameterization.py` (lines 141) | False | True |
| `scripts/run/run_amip.py` (lines 162, 3599) | False | True |
| `scripts/run/run_coupled.py` (lines 638) | False | True |
| `scripts/run/run_dry_held_suarez_cube.py` (lines 60) | False | True |
| `scripts/run/run_held_suarez_icos_0p5deg.py` (lines 49) | False | True |
| `scripts/run/run_held_suarez_rrtmgp_allgrids.py` (lines 86) | False | True |
| `scripts/run/run_rce.py` (lines 388) | False | True |
| `scripts/run/run_rce_convection_sweep.py` (lines 380) | False | True |
| `scripts/run/train_coupled_land_era5.py` (lines 106) | False | True |
| `scripts/validate/check_ifs_supersaturation_cap.py` (lines 476) | False | True |
| `scripts/validate/coupled_owned_closure.py` (lines 392) | False | True |
| `scripts/validate/diag_hybrid_tracer_smoothing.py` (lines 62, 1040) | False | True |
| `scripts/validate/mpas_microphysics_water_budget.py` (lines 55) | False | True |
| `scripts/validate/mpas_water_closure_stages.py` (lines 61) | False | True |
| `scripts/validate/quantify_blended_vs_tiled_surface_1320.py` (lines 268) | False | True |
| `scripts/validate/validate_clm_ml_coupled_scale.py` (lines 103) | False | True |
| `scripts/validate/validate_driver_cs_spmd_parity.py` (lines 48) | False | True |
| `scripts/validate/validate_restart_continuation.py` (lines 53) | False | True |

Legacy AMIP adapter and missing-field solver builder/cache fallbacks also move False to True. The four low-level SW helper defaults move False to True; explicit False still selects the legacy result.

Schema-only, parameter, training-suite and other non-argument YAML files are excluded, with every exclusion recorded in the accompanying JSON. They do not use the shared AMIP/coupled argument loader; the changed common ExperimentConfig callers are enumerated above. AIMIP suites construct their radiation leaf separately (already on).

## Budget evidence

Only the SW aerosol scattering choice changes; no mass or momentum state is updated.
The equations and LW path are unchanged. In committed `test_aerosol_delta_scaling.py`,
`test_mixer_delta_scales_each_component` independently checks aerosol absorption
`tau*(1-ssa)` at relative tolerance 1e-12; `test_off_is_bitwise_legacy_mix` retains
explicit-off identity. `test_production_radiation_budget_includes_overhead_absorption`
measures maximum SW flux-budget residuals of 2.5579538487363607e-13 (off) and
1.9895196601282805e-13 (on) W/m2 on the synthetic fixture, including the overhead layer.
The flux-budget check is a divergence identity; the independent optical absorption
check carries the conservation claim. The focused fp64-policy batch (29848802)
passed all 54 optics/driver tests, including the existing gradient checks.
These are synthetic column checks, not climate-skill or production-run statistics.
