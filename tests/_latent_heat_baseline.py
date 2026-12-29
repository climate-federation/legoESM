"""Shrink-only baseline for tests/test_no_bare_latent_heat.py (generated 2026-09-28).

Per-file count of bare ``constants.L_v/L_s/L_f`` READS in production code and
scripts (every read, not every line). Entries may only decrease, except a
source-verified deferred-to-oracle reclassification may transfer existing reads
without growing the combined per-file allowance. Retain zero entries."""

LATENT_BUDGET: dict[str, int] = {
    'packages/atmosphere/legoesm/atmosphere/dynamics/crm/rce_diagnostics.py': 3,
    'packages/atmosphere/legoesm/atmosphere/dynamics/crm/sam_case_setup.py': 1,
    'packages/atmosphere/legoesm/atmosphere/dynamics/les/compressible_euler_plane.py': 2,
    'packages/atmosphere/legoesm/atmosphere/forcing/scm/dephy_scm.py': 1,
    'packages/atmosphere/legoesm/atmosphere/forcing/scm/sam_case_scm.py': 1,
    'packages/atmosphere/legoesm/atmosphere/forcing/scm/sccm_arm.py': 1,
    'packages/atmosphere/legoesm/atmosphere/idealized/land_rce.py': 1,
    'packages/atmosphere/legoesm/atmosphere/les_suite/scm_coupling.py': 3,
    'packages/atmosphere/legoesm/atmosphere/les_suite/scm_runner.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/_zm_cam6.py': 7,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/_zm_dilute.py': 3,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/bechtold.py': 14,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/dca.py': 3,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/kain_fritsch.py': 3,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/mass_flux.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/sbm.py': 3,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/fast_sbm/column.py': 2,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/kessler.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/p3.py': 3,
    'packages/atmosphere/legoesm/atmosphere/_future/pdf_condensation.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/sdm/box_model.py': 2,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/sdm/column.py': 2,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/sdm/coupling.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/sdm/lagrangian.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/ml_parameterization.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/thermodynamics.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/clubb.py': 10,
    'packages/core/legoesm/core/bulk_flux.py': 1,
    'packages/coupler/legoesm/coupler/mpas_adapter.py': 1,
    'packages/coupler/legoesm/driver/compiled_segments.py': 0,
    'packages/coupler/legoesm/driver/model_driver.py': 0,
    'packages/coupler/legoesm/driver/physics_pipeline.py': 3,
    'packages/ice/legoesm/ice/config.py': 1,
    'packages/ice/legoesm/ice/constants_config.py': 2,
    'packages/land/legoesm/land/boundary_data/ec_site.py': 1,
    'packages/land/legoesm/land/slab_land.py': 0,
    'packages/land/legoesm/land/snow_bands.py': 3,
    'packages/land/legoesm/land/snow_budget.py': 0,
    'packages/ocean/legoesm/ocean/bulk_flux_omip.py': 1,
    'packages/ocean/legoesm/ocean/physics/frazil.py': 1,
    'packages/ocean/legoesm/ocean/physics/ice_shelf.py': 1,
    'packages/ocean/legoesm/ocean/physics/surface_forcing/config.py': 1,
    'packages/ocean/legoesm/ocean/simple_ocean.py': 1,
    'packages/ocean/legoesm/ocean/simple_ocean_mpas.py': 2,
    'scripts/data/build_rcemip1_small_reference.py': 1,
    'scripts/data/fetch_rcemip_reference.py': 1,
    'scripts/matrix/run_atmosphere_test_matrix.py': 0,
    'scripts/plot/plot_ec_site_canopy_comparison.py': 1,
    'scripts/plot/plot_ec_site_canopy_summary.py': 1,
    'scripts/plot/plot_rce_convection_snapshots.py': 1,
    'scripts/plot/plot_rce_endstate_comparison.py': 1,
    'scripts/run/run_bomex_les.py': 1,
    'scripts/run/run_dycoms_les.py': 0,
    'scripts/run/run_omip.py': 2,
    'scripts/run/run_rce.py': 2,
    'scripts/run/run_rce_convection_sweep.py': 1,
    'scripts/run/run_rcemip_long.py': 2,
    'scripts/run/run_rcemip_plane.py': 4,
    'scripts/run/run_scm_rce_campaign.py': 1,
    'scripts/validate/amip_bias/rain_evap_timestep.py': 2,
    'scripts/validate/amip_bias/rain_sink_scale_offline.py': 1,
    'scripts/validate/amip_bias/surface_switch_2x2.py': 1,
    'scripts/validate/check_scm_rce_surface_humidity.py': 1,
    'scripts/validate/compare_lmip_biophys_clm.py': 1,
    'scripts/validate/diag_layer_thickness_condensation.py': 1,
    'scripts/validate/evap_decomposition.py': 1,
    'scripts/validate/mpas_energy_budget_leak.py': 2,
    'scripts/validate/mpas_ledger_report.py': 2,
    'scripts/validate/ocean_fidelity/ice_volume_vs_nemo_gateway.py': 1,
    'scripts/validate/scm_microphysics_cases.py': 2,
    'scripts/validate/scm_rce_water_budget.py': 2,
    'scripts/validate/validate_amip_run.py': 1,
    'scripts/validate/validate_bomex_new_vs_spectral.py': 1,
    'scripts/validate/validate_convection_physics.py': 6,
}

# Count deferred reads, including multiple reads on one line. Shrink these caps as #2973 is resolved.
DEFERRED_BUDGET: dict[str, int] = {
    'packages/atmosphere/legoesm/atmosphere/dynamics/gcm/icon_nh_column.py': 0,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/tiedtke.py': 0,
    'packages/atmosphere/legoesm/atmosphere/physics/five.py': 0,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py': 0,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/routec.py': 0,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/surface_layer.py': 0,
    'packages/core/legoesm/core/conservation.py': 0,
    'packages/coupler/legoesm/driver/functional_rollout.py': 0,
    'packages/coupler/legoesm/driver/model_driver.py': 0,
    'packages/land/legoesm/land/carbon/climate_features.py': 0,
    'packages/land/legoesm/land/multilayer_land.py': 0,
    'packages/land/legoesm/land/slab_land.py': 0,
    'packages/land/legoesm/land/snow_budget.py': 0,
    'packages/land/legoesm/land/snow_column.py': 0,
    'packages/tools/legoesm/forcing/jra55_do.py': 0,
    'scripts/plot/plot_les_positivity_water_budget.py': 0,
    'scripts/run/rce_checkpoint.py': 0,
    'scripts/plot/plot_rf02_inversion_flux_probe.py': 0,
    'scripts/run/run_dycoms_les.py': 0,
    'scripts/run/run_ec_twin.py': 0,
    'scripts/run/run_rce.py': 0,
    'scripts/run/run_rce_convection_sweep.py': 0,
    'scripts/run/run_scm_rce_campaign.py': 0,
    'scripts/validate/enso_rain_west.py': 0,
    'scripts/validate/enso_zm_offline.py': 0,
    'scripts/validate/most_revisit/flux_gradient_sites.py': 0,
    'scripts/validate/most_revisit/groups.py': 0,
    'scripts/validate/most_revisit/load_towers_d.py': 0,
    'scripts/validate/most_revisit/r7.py': 0,
    'scripts/validate/mpas_pressure_filter_budget.py': 0,
    'scripts/validate/tiedtke_water_budget.py': 0,
}

# Only reviewed scheme and fixture references qualify in their own file.
# A generic reason (even one containing "oracle") cannot create an exemption.
ORACLE_REASONS: dict[str, set[str]] = {
    'packages/atmosphere/legoesm/atmosphere/physics/_ifs_thermo.py': {
        'IFS oracle constants RLVTT/RLMLT',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/convection/bechtold.py': {
        'Bechtold oracle constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/convection/kain_fritsch_wrf.py': {
        'KF-Eta XLV0 argument (constant L_v, XLV1 = 0)',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/convection/tiedtke.py': {
        'reference energy definition',
        'WRF Tiedtke oracle constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/convection/zhang_mcfarlane.py': {
        'CAM6 ZM oracle constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/five.py': {
        'CLUBB oracle constant (theta_l definition)',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/_warm_rain.py': {
        'MG2 oracle constant',
        'MG2 oracle constant (calc_ab, xxlv)',
        'MG2 oracle constant (xxls)',
        'MG2 oracle constant (xxls_squared)',
        'MG2 oracle constant (xxlv)',
        'MG2 oracle constant (xxlv_squared)',
        'SAM M2005 oracle constant',
        'gSAM oracle constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/arg_activation.py': {
        'CAM6 ndrop/ARG oracle constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/morrison.py': {
        'MG2 oracle constant (xlf)',
        'Morrison/MG2 oracle constant',
        'gSAM microphysics.f90 satadj_liquid (L_v/c_pd)',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/sundqvist.py': {
        'Zhao-Carr oracle constant (hfus)',
        'Zhao-Carr oracle constant (hvap [149])',
        'Zhao-Carr oracle constant (hvap)',
        'Zhao-Carr oracle constant (hvap+hfus [150])',
        'Zhao-Carr oracle constant (hvap+hfus [210])',
        'Zhao-Carr zhaocarr_gscond.f:154 (hvap squared)',
        'Zhao-Carr zhaocarr_gscond.f:155 (hvap/cp)',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/ml_parameterization.py': {
        'Zhao-Carr oracle constant (hvap)',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/clubb.py': {
        'CAM6 clubb_intr energy-fix reference constant',
        'CLUBB thlm2T_in_K reference constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/clubb_mf.py': {
        'CLUBB MF oracle liquid potential temperature',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/ifs_vdf.py': {
        'IFS VDF oracle CRLVTT',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/myj_wrf.py': {
        'WRF MYJ oracle constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/mynnedmf_wrf.py': {
        'WRF MYNN oracle constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/routec.py': {
        'CLUBB oracle constant (theta_l definition)',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/sfclayrev_wrf.py': {
        'WRF sfclayrev oracle constant',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/smagorinsky.py': {
        'WRF km_opt=3 oracle constant',
    },
    'packages/core/legoesm/core/bulk_flux.py': {
        'CICE oracle constant (Lsub)',
    },
    'packages/ice/legoesm/ice/bitz_lipscomb.py': {
        'Bitz-Lipscomb mushy-ice enthalpy at the melting point (oracle thermodynamics)',
    },
    'packages/core/legoesm/core/process_ledger.py': {
        'atmosphere moist-enthalpy reference L (constant by convention)',
    },
    'packages/tools/legoesm/diagnostics/energy_budget.py': {
        'atmosphere moist-enthalpy reference L (constant by convention; surface gap booked by surface_layer.latent_enthalpy_correction)',
    },
    'scripts/validate/oracle/bechtold_ifs/make_fixture.py': {
        'IFS oracle constant (audit harness convention)',
        'IFS oracle constant RLVTT',
        'IFS oracle constants RLVTT/RLMLT',
    },
    'scripts/validate/oracle/cam6_sequencing/make_fixture.py': {
        'CAM6 oracle constant',
    },
    'scripts/validate/oracle/clubb_glue/build_inputs.py': {
        'CAM6 CLUBB oracle constant',
    },
    'scripts/validate/oracle/cam6_ndrop_bam/make_fixture.py': {
        'ndrop_bam oracle constant',
    },
    'scripts/validate/oracle/cam_qneg4/make_fixture.py': {
        'CAM6 qneg4 oracle constant',
    },
    'scripts/validate/oracle/clubb_mf/make_fixture.py': {
        'clubb_mf oracle fixture constants',
    },
    'scripts/validate/oracle/emanuel_convect43c/make_fixture.py': {
        'Emanuel oracle constant',
    },
    'scripts/validate/oracle/ifs_vdf/make_fixture.py': {
        'ifs_vdf oracle fixture constants',
    },
    'scripts/validate/oracle/kain_fritsch/make_fixture.py': {
        'KF argument constant XLV0',
        'KF argument constants (XLS unused by KF_eta_PARA)',
    },
    'scripts/validate/oracle/kessler/make_fixture.py': {
        'Kessler oracle constant',
    },
    'scripts/validate/oracle/louis/make_fixture.py': {
        'Louis oracle constant',
    },
    'scripts/validate/oracle/morrison_mg2_warm_rain/make_fixture.py': {
        'CAM6 MG2 DYCOMS-II input uses mg2_driver.F90:34 latvap',
    },
    'scripts/validate/oracle/myj/make_fixture.py': {
        'WRF MYJ oracle constant',
    },
    'scripts/validate/oracle/mynn25/make_fixture.py': {
        'WRF MYNN oracle constant',
    },
    'scripts/validate/oracle/p3/make_fixture.py': {
        'gSAM DYCOMS sounding thl',
        'gSAM DYCOMS sounding thl (constant fac_cond)',
    },
    'scripts/validate/oracle/p3/patch_p3.py': {
        'WRF P3 oracle constant',
    },
    'scripts/validate/oracle/sfclayrev/make_fixture.py': {
        'WRF sfclayrev oracle constant',
    },
    'scripts/validate/oracle/smag_wrf_km3/make_fixture.py': {
        'WRF km_opt=3 oracle constant',
    },
    'scripts/validate/oracle/sundqvist_zhao_carr/make_fixture.py': {
        'Zhao-Carr oracle constant (hvap, hfus inputs)',
    },
    'scripts/validate/oracle/sundqvist_zhao_carr_gscond/make_fixture.py': {
        'Zhao-Carr oracle constant (hvap, hfus inputs)',
    },
    'scripts/validate/oracle/ysu/make_fixture.py': {
        'WRF YSU oracle constant',
    },
    'scripts/validate/oracle/zm_detrain/make_fixture.py': {
        'CAM6 ZM oracle constant',
    },
    # --- constant L defines the budgeted energy, or converts an observed/diagnosed flux (#2973 audit) ---
    'packages/atmosphere/legoesm/atmosphere/dynamics/gcm/icon_nh_column.py': {
        'reference energy definition',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py': {
        'reference energy definition',
    },
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/surface_layer.py': {
        'reference energy definition',
    },
    'packages/core/legoesm/core/conservation.py': {
        'reference energy definition',
    },
    'packages/coupler/legoesm/driver/compiled_segments.py': {
        'reference energy definition',
    },
    'packages/coupler/legoesm/driver/functional_rollout.py': {
        'reference energy definition',
    },
    'packages/coupler/legoesm/driver/coupled_esm_driver.py': {
        'reference energy definition',
    },
    'packages/coupler/legoesm/driver/model_driver.py': {
        'reference energy definition',
    },
    'packages/land/legoesm/land/carbon/climate_features.py': {
        'diagnostic conversion',
    },
    'packages/land/legoesm/land/multilayer_land.py': {
        'reference energy definition',
    },
    'packages/land/legoesm/land/snow_column.py': {
        'reference energy definition',
    },
    'scripts/plot/plot_les_positivity_water_budget.py': {
        'reference energy definition',
    },
    'scripts/plot/plot_rf02_inversion_flux_probe.py': {
        'diagnostic conversion',
    },
    'scripts/run/rce_checkpoint.py': {
        'reference energy definition',
    },
    'scripts/run/run_dycoms_les.py': {
        'reference energy definition',
    },
    'scripts/run/run_ec_twin.py': {
        'diagnostic conversion',
    },
    'scripts/run/run_rce.py': {
        'reference energy definition',
    },
    'scripts/run/run_rce_convection_sweep.py': {
        'reference energy definition',
    },
    'scripts/run/run_scm_rce_campaign.py': {
        'diagnostic conversion',
    },
    'scripts/validate/enso_rain_west.py': {
        'diagnostic conversion',
    },
    'scripts/validate/enso_zm_offline.py': {
        'diagnostic conversion',
    },
    'scripts/validate/most_revisit/flux_gradient_sites.py': {
        'diagnostic conversion',
    },
    'scripts/validate/most_revisit/groups.py': {
        'diagnostic conversion',
    },
    'scripts/validate/most_revisit/load_towers_d.py': {
        'diagnostic conversion',
    },
    'scripts/validate/most_revisit/r7.py': {
        'diagnostic conversion',
    },
    'scripts/validate/mpas_pressure_filter_budget.py': {
        'reference energy definition',
    },
    'scripts/validate/mpas_turbulence_edge_work.py': {
        'reference energy definition',
    },
    'scripts/validate/tiedtke_water_budget.py': {
        'reference energy definition',
    },
}

# Reviewed reads, including every read on a shared tag line. Shrink only.
ORACLE_BUDGET: dict[str, int] = {
    'packages/atmosphere/legoesm/atmosphere/physics/_ifs_thermo.py': 2,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/bechtold.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/kain_fritsch_wrf.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/tiedtke.py': 5,
    'packages/atmosphere/legoesm/atmosphere/physics/convection/zhang_mcfarlane.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/five.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/_warm_rain.py': 29,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/arg_activation.py': 5,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/morrison.py': 8,
    'packages/atmosphere/legoesm/atmosphere/physics/microphysics/sundqvist.py': 11,
    'packages/atmosphere/legoesm/atmosphere/physics/ml_parameterization.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/clubb.py': 4,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/clubb_mf.py': 2,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/ifs_vdf.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/myj_wrf.py': 3,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/mynnedmf_wrf.py': 3,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/routec.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/sfclayrev_wrf.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/smagorinsky.py': 1,
    'packages/core/legoesm/core/bulk_flux.py': 1,
    'packages/ice/legoesm/ice/bitz_lipscomb.py': 6,
    'packages/tools/legoesm/diagnostics/energy_budget.py': 2,
    'packages/core/legoesm/core/process_ledger.py': 4,
    'scripts/validate/oracle/bechtold_ifs/make_fixture.py': 3,
    'scripts/validate/oracle/cam6_ndrop_bam/make_fixture.py': 1,
    'scripts/validate/oracle/cam_qneg4/make_fixture.py': 2,
    'scripts/validate/oracle/cam6_sequencing/make_fixture.py': 3,
    'scripts/validate/oracle/clubb_glue/build_inputs.py': 1,
    'scripts/validate/oracle/clubb_mf/make_fixture.py': 2,
    'scripts/validate/oracle/emanuel_convect43c/make_fixture.py': 2,
    'scripts/validate/oracle/ifs_vdf/make_fixture.py': 1,
    'scripts/validate/oracle/kain_fritsch/make_fixture.py': 3,
    'scripts/validate/oracle/kessler/make_fixture.py': 1,
    'scripts/validate/oracle/louis/make_fixture.py': 2,
    'scripts/validate/oracle/morrison_mg2_warm_rain/make_fixture.py': 1,
    'scripts/validate/oracle/myj/make_fixture.py': 2,
    'scripts/validate/oracle/mynn25/make_fixture.py': 3,
    'scripts/validate/oracle/p3/make_fixture.py': 2,
    'scripts/validate/oracle/p3/patch_p3.py': 2,
    'scripts/validate/oracle/sfclayrev/make_fixture.py': 1,
    'scripts/validate/oracle/smag_wrf_km3/make_fixture.py': 1,
    'scripts/validate/oracle/sundqvist_zhao_carr/make_fixture.py': 2,
    'scripts/validate/oracle/sundqvist_zhao_carr_gscond/make_fixture.py': 2,
    'scripts/validate/oracle/ysu/make_fixture.py': 1,
    'scripts/validate/oracle/zm_detrain/make_fixture.py': 2,
    # --- constant L defines the budgeted energy, or converts an observed/diagnosed flux (#2973 audit) ---
    'packages/atmosphere/legoesm/atmosphere/dynamics/gcm/icon_nh_column.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py': 1,
    'packages/atmosphere/legoesm/atmosphere/physics/turbulence/surface_layer.py': 2,
    'packages/core/legoesm/core/conservation.py': 6,
    'packages/coupler/legoesm/driver/compiled_segments.py': 1,
    'packages/coupler/legoesm/driver/functional_rollout.py': 3,
    'packages/coupler/legoesm/driver/coupled_esm_driver.py': 1,
    'packages/coupler/legoesm/driver/model_driver.py': 2,
    'packages/land/legoesm/land/carbon/climate_features.py': 1,
    'packages/land/legoesm/land/multilayer_land.py': 3,
    'packages/land/legoesm/land/snow_column.py': 1,
    'scripts/plot/plot_les_positivity_water_budget.py': 2,
    'scripts/plot/plot_rf02_inversion_flux_probe.py': 1,
    'scripts/run/rce_checkpoint.py': 2,
    'scripts/run/run_dycoms_les.py': 3,
    'scripts/run/run_ec_twin.py': 1,
    'scripts/run/run_rce.py': 1,
    'scripts/run/run_rce_convection_sweep.py': 1,
    'scripts/run/run_scm_rce_campaign.py': 2,
    'scripts/validate/enso_rain_west.py': 1,
    'scripts/validate/enso_zm_offline.py': 1,
    'scripts/validate/most_revisit/flux_gradient_sites.py': 1,
    'scripts/validate/most_revisit/groups.py': 1,
    'scripts/validate/most_revisit/load_towers_d.py': 2,
    'scripts/validate/most_revisit/r7.py': 2,
    'scripts/validate/mpas_pressure_filter_budget.py': 4,
    'scripts/validate/mpas_turbulence_edge_work.py': 2,
    'scripts/validate/tiedtke_water_budget.py': 4,
}
