# Classical CAM6 merge: test classification (2026-12-15)

**Review pending; this is not GPU launch clearance.** Four checks that passed
at the pre-merge baseline and failed after the merge are fixed in
`fe85ddc0c4`. The combined final record accounts for all **10,287** collected
cases: **10,028 PASS, 249 FAIL, 9 SKIP, 1 XFAIL**. This is coverage assembled
from the captured run and explicit replays, not a claim that one final clean
full-suite invocation passed.

## Classification rule and result

The handoff defines a merge-caused failure as FAIL on merged and PASS on
pre-merge. A newly introduced test has no pre-merge verdict and is kept as a
separate category; it is not silently called pre-existing or fixed.

| Classification | Cases | Final disposition |
| --- | ---: | --- |
| Merge-caused | 4 | Fixed; all four targeted checks pass |
| Pre-existing | 232 | Still FAIL on both trees |
| New coverage without a baseline verdict | 17 | Still FAIL; review required |
| Baseline failures resolved by merge | 3 | PASS on merged |
| Retired baseline test | 1 | Replaced by the tiled-dycore retirement test |

The 17 new-coverage failures comprise 16 tests that stop at the already
baseline-reproduced `run_amip` explicit-convection guard, and one newly
collected hardcoded-constant audit case for
`tests/unit/test_track1_coupled_spmd_and_ad.py`. Those 16 tests have not reached
the new behavior they intend to exercise. No convection default was changed,
no guard bypassed, and no new test was assigned a fabricated baseline PASS.
Their disposition before launch remains a review question.

The three baseline failures now passing are the Zhao-Carr whole-call oracle
cases A and C and the radiation split mesh reuse test. The removed baseline
case is `test_enable_tiled_dycore_flag_flows_to_config`; its replacement
`test_enable_tiled_dycore_is_retired` is among the new-coverage failures.

## Corrections and controls

- The snow seed assertion now follows main's Zhao-Carr lag-state seeding,
  matching the existing `test_era5_latlon_carry` check. Kessler retains the
  empty warm-rain seed check.
- The exact Morrison ordered suffix assertion includes the four fields
  appended on main; the default-off checks remain.
- The splinter-source spy checks both ice-number sink calls introduced by
  the merged limiter pairing, as well as the original ice-mass source.
- The SI3 bisection stopping tolerance is annotated as numerical for the
  inline-physics-coefficient audit. Its values and dtype selection are unchanged.

The pre-edit captured records show all four checks FAIL on merged and PASS
on baseline. The corrected checks report `4 passed in 9.77s` in `four_fixes.out`
and pass again in the recovery batch. No model calculation, physical/default
value, test tolerance, campaign deck, trainable leaf, or gradient gate changed.

## Provenance and completeness

Artifact directory: `/scratch/b/b381103/nrprof/merge/`.

| Record | Tree | Decisive result / limitation |
| --- | --- | --- |
| Original job 29752405 | archive `cls_82b15406c4` | 236 failed, 9745 passed, 9 skipped, 1 xfailed; original launcher retained only 149 failure lines |
| Original job 29752404 | live merged checkout | Interrupted; 252 failed, 9989 passed, 9 skipped, 1 xfailed reported; not complete and not used as final coverage |
| `capture_premerge_capture_29753057.xml` | archive `cls_82b15406c4` | 236 failed, 9745 passed, 9 skipped, 1 xfailed; complete baseline record |
| `capture_merged_capture_29753061.xml` | pre-correction `eb760dee4c` checkout | Interrupted; 252 failed, 9937 passed, 9 skipped, 1 xfailed recorded; 88 collected node IDs missing |
| `capture_merged_recovery_29753842.xml` | corrected checkout, committed as `fe85ddc0c4` | 1 failed, 91 passed; all 88 missing cases plus four corrected checks |
| `baseline_golden_git.xml` | isolated clean Git worktree `82b15406c4` | Four golden comparisons FAIL on baseline too, beyond the archive's missing-Git failure |
| `isolated_kessler_merged.xml` | pre-correction merged checkout | Both sedimentation reporting cases PASS in a fresh process after a captured worker segmentation fault |
| `four_fixes.xml` | corrected checkout | Four corrected checks PASS |

All runs use the same test interpreter
`/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python`, CPU,
`JAX_ENABLE_X64=1`, `OMP_NUM_THREADS=4`, and the original XLA flags. These are
pytest results under the tests' own precision policies, not independent fp64
oracle-fidelity measurements. The full-output reruns preserve the original
test list, 24 workers and 3000 s timeout; only log retention/JUnit output changed.
The recovery batch uses four fresh workers and the same timeout, following the
repo instruction to split large compiler-heavy suites. CPU allocation limits
were shortened for scheduling; they are not test acceptance thresholds.

The original merged worker and coordinators were interrupted during diagnosis.
The long tail includes six-day JW tests; treating lack of completion as proof
of a stall was premature. Both interrupted runs are explicitly incomplete.
The recovery batch completed normally, including those slow cases. Its sole
failure is the Kessler fixture provenance/input reproduction assertion, which
also fails in the baseline. There is no remaining unrun selected case.

`merged_collection.txt` contains 10,287 unique selected node IDs.
`merged_missing_nodes.txt` contains the exact 88-node set difference against
the partial merged JUnit record. Combining that record with the recovery and
four corrected-check records yields exactly the collection set: no missing
or extra node IDs. Repeat results replace earlier results only for the
explicit recovery/corrected-check node IDs; the four original regressions
remain listed below. `classified_results.json` retains all input statuses,
messages and the final mapping. `test_artifact_hashes.json` records SHA-256
hashes of the input artifacts. The two parsed rows spot-checked directly
against raw results were the snow bridge failure (present on both) and the
snow seed assertion (baseline PASS, merged FAIL, corrected PASS).

The archive baseline has no `.git`: the four switch-off golden checks failed
there before reaching their numerical assertion. A separate clean worktree
at `/scratch/b/b381103/nrprof/merge/wt_premerge_compare` reproduces their
numerical failures, so they are not classified as pre-existing merely because
the archive harness failed. Their golden tolerances/fixtures were not changed.

Figure (Okabe-Ito colours):
`/scratch/b/b381103/nrprof/merge/test_classification.svg`.
This plots the classification counts in the table, not a physics metric.

## Review boundary and open questions

The requested scope is the handoff's First tasks. Changes follow existing
main behavior and existing test conventions; no scientific/default decision
was made. No production compute was launched, nothing pushed, and no PR merged.
Claude and GLM review/votes are pending the requested handoff review file.

Review must decide the 17 new-coverage failures' disposition before launch and
review the four corrections. Persistent JIT-cache policy remains undecided
(the original launcher is untouched); collect the required three votes before
changing it. The new `mg2_berg_eff_factor` leaf has not passed the production
8-step gradient gate in this session. A gate failure must be reported to the
owner, never handled by freezing a leaf here.

## Complete failure classification

One row per node ID that failed in the baseline, initial captured merged run,
or recovery. NOT RECORDED is kept distinct from PASS. New-coverage rows cannot
satisfy the handoff's baseline-PASS criterion.

| Test node ID | Baseline | Captured merged | Final combined | Classification |
| --- | --- | --- | --- | --- |
| `tests/atmosphere/microphysics/unit/test_boutle2014_relvar.py::test_driver_flags_reach_the_morrison_leaf` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_cam6_activation_wiring.py::test_experiment_config_cli_and_threading` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_cam6_bulk_activation.py::test_experiment_config_and_cli` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/atmosphere/microphysics/unit/test_ccn_aod_lon_oracle.py::test_generator_reproduces_fixture` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_fast_sbm_column.py::test_dispatch_via_public_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_kessler_conserving_sedimentation.py::test_oracle_form_keeps_the_recorded_per_column_excess[1200.0]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_kessler_conserving_sedimentation.py::test_oracle_form_keeps_the_recorded_per_column_excess[300.0]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_kessler_oracle.py::test_fixture_provenance_and_inputs_reproduce` | FAIL | NOT RECORDED | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_mg2_ice_snow_oracle.py::test_fixture_provenance_and_inputs_reproduce` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_mg2_ice_snow_oracle.py::test_whole_call_snow_matches_mg2` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_mg2_snow_accretes_ice.py::test_switch_wiring` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/atmosphere/microphysics/unit/test_mg2_warm_rain_oracle.py::test_fixture_provenance_and_inputs_reproduce` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_cirrus_nucleation.py::test_run_amip_cli_round_trip` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_drop_early_reset_smooth.py::test_default_gap_per_column_is_the_recorded_one[mg2_prognostic_nc_act]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_drop_early_reset_smooth.py::test_default_gap_per_column_is_the_recorded_one[mg2_prognostic_nc_melt]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_drop_early_reset_smooth.py::test_default_gap_per_column_is_the_recorded_one[mg2_prognostic_nc_sed]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_drop_early_reset_smooth.py::test_flat_field_validation_cli_and_deck` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_drop_readjust_smooth.py::test_flat_field_validation_cli_and_deck` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_sed_reset_smooth.py::test_default_gap_per_column_is_the_recorded_one[mg2_prognostic_nc]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_sed_reset_smooth.py::test_default_gap_per_column_is_the_recorded_one[mg2_prognostic_nc_sed]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_sed_reset_smooth.py::test_flat_field_validation_cli_and_decks` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_mg2_specnc_reset_smooth.py::test_default_gap_per_column_is_the_recorded_one[warm_rv1]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_prognostic_nc_rime.py::test_splinters_are_sources_of_the_ice_limiters` | PASS | FAIL | PASS | MERGE-CAUSED FIXED |
| `tests/atmosphere/microphysics/unit/test_morrison_specified_nc_sed.py::test_deck_key_and_cli_flag_reach_the_scheme` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_switch_off_golden.py::test_switch_defaults_off` | PASS | FAIL | PASS | MERGE-CAUSED FIXED |
| `tests/atmosphere/microphysics/unit/test_morrison_switch_off_golden.py::test_switch_off_is_bit_identical[kk2000]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_switch_off_golden.py::test_switch_off_is_bit_identical[kk2000_cam6_incloud]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_switch_off_golden.py::test_switch_off_is_bit_identical[kk2000_cam6_incloud_predict]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_morrison_switch_off_golden.py::test_switch_off_is_bit_identical[seifert_beheng]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_p3_oracle.py::test_generator_rebuilds_the_analytic_inputs` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_sdm_column.py::test_factory_dispatch_selects_sdm` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/atmosphere/microphysics/unit/test_sundqvist_zhao_carr_oracle.py::test_whole_call_matches_zhao_carr[A]` | FAIL | PASS | PASS | RESOLVED BY MERGE |
| `tests/atmosphere/microphysics/unit/test_sundqvist_zhao_carr_oracle.py::test_whole_call_matches_zhao_carr[C]` | FAIL | PASS | PASS | RESOLVED BY MERGE |
| `tests/test_no_hardcoded_constants.py::test_no_hardcoded_physical_constants[packages/core/legoesm/grids/vertical.py]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/test_no_hardcoded_constants.py::test_no_hardcoded_physical_constants[tests/atmosphere/test_matrix_cube_duo_dcmip_transport.py]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/test_no_hardcoded_constants.py::test_no_hardcoded_physical_constants[tests/matrix/test_modon_energy_enstrophy.py]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/test_no_hardcoded_constants.py::test_no_hardcoded_physical_constants[tests/unit/test_track1_coupled_spmd_and_ad.py]` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/test_no_inline_physics_coeffs.py::test_no_inline_physics_coefficients[packages/ice/legoesm/ice/si3_orca2_state.py]` | PASS | FAIL | PASS | MERGE-CAUSED FIXED |
| `tests/unit/test_morrison_warm_rain_unset.py::test_every_morrison_deck_names_its_warm_rain_law` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_resolved_inactive_fields.py::test_sets_follow_the_resolved_options` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_aimip_classical_overrides_force_sundqvist_microphysics` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_aimip_classical_overrides_respect_explicit_microphysics` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_aimip_classical_overrides_warn_mpas_backend` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_amip_default_physics_all_active` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_bechtold_cape_threshold_defaults_to_scheme_default` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_bechtold_cape_threshold_rejects_negative` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_bechtold_conv_top_pa_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_bechtold_subsidence_solve_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_budget_ledger_flag_flows_to_output_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_build_config_includes_surfdata_path` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_build_config_surfdata_defaults_empty` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_bulk_thermo_convention_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_c_land_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_cam6_h2o_ch4ox_file_round_trips` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_cam_dew_limiter_round_trips` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_cam_dry_adjustment_round_trips` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_canopy_scheme_requires_multilayer_land` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clm_ml_use_surfdata_pft_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clm_surfdata_path_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_cloud_cover_condensate_q_ref_round_trip_and_bounds` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_cloud_inhomogeneity_factor_round_trips` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_cloud_optics_inhomogeneity_round_trips_and_threads` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_cloud_saturation_scheme_round_trips_and_threads` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_cloud_sensitivity_flags_round_trip_and_validate` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_cloud_tuning_flags_default_none` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_cloud_tuning_flags_thread_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_host_omega_flag_reaches_the_turbulence_kernel` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_liquid_partition_flag_reaches_the_turbulence_kernel` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_liquid_partition_requires_clubb_and_the_prognostic_path` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_mf_alphturb_flag_reaches_the_clubb_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_mf_cldfrac_fac_flag_reaches_the_cloud_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_mf_flag_reaches_the_turbulence_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_prognostic_flag_reaches_the_turbulence_kernel` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_prognostic_under_another_closure_is_refused` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_q_flux_scale_reaches_the_turbulence_kernel` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_q_flux_scale_validate_strict_refuses_bad_band_scheme_and_prognostic` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_trop_cloud_top_press_reaches_the_turbulence_kernel` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_clubb_trop_cloud_top_press_validate_strict_bounds_and_scheme` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_config_yaml_builds_and_validates_strict[amip_land_calibrated.yaml]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_config_yaml_builds_and_validates_strict[amip_land_v6.yaml]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_conv_cloud_condensate_flag_resolves_to_cloudconfig` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_conv_cloud_condensate_out_of_bounds_rejected` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_convective_cloud_boolean_optional_action_can_disable_config_default` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_convective_cloud_defaults_off` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_convective_cloud_flag_threads_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_convective_precip_split_round_trips` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_corner_fill_flag_round_trip_and_production_pin` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_diagnostic_condensate_scheme_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_distributed_mode_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_dry_run_all_present_returns_0` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_dry_run_builtin_topography_is_not_a_file` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_dry_run_finds_suffixless_aimip_checkpoint` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_dry_run_reports_missing_aimip_checkpoint_before_loading` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_dry_run_reports_missing_input_and_returns_1` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_dry_run_reports_missing_ml_stats` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_dry_run_suffixless_aimip_checkpoint_checks_the_eqx_file` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_dynamics_virtual_temperature_flag_flows_to_config` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_dynamics_virtual_temperature_refusals` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_enable_latlon_spmd_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_enable_tiled_dycore_flag_flows_to_config` | FAIL | NOT RECORDED | REMOVED | RETIRED |
| `tests/unit/test_run_amip_cli.py::test_enable_tiled_dycore_is_retired` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_era5_allow_flat_phis_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_evaluate_climateeval_python_env_var_default` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_evaluate_climateeval_python_nonexistent_rejected` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_evaluate_climateeval_python_unset_rejected` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_evaluate_data_root_dir_unset_rejected` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_evaluate_default_suites_empty_means_all_tiers` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_evaluate_defaults_off` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_evaluate_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_evaluate_valid_climateeval_config_passes` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_explicit_zero_p_top_and_stretching_survive` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_explicit_zero_sic_scale_and_sst_offset_preserved` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_factory_threads_vertical_form_into_the_dycore[latlon-latlon_cgrid-grid_args0]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_forcing_hold_outside_file_years_round_trips_and_defaults_off` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_geography_flags_round_trip` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_gustiness_defaults_scheme_native` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_gustiness_zi_threads_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_hard_sat_override_bounds_enforced` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_hard_sat_override_flags_flow_and_validate` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_hard_sat_override_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_hard_sat_override_without_gate_is_refused` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_hard_saturation_adjustment_accepted_by_every_guarded_scheme` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_hard_saturation_adjustment_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_hard_saturation_adjustment_requires_a_guarded_scheme` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_ic_default_is_backward_compatible` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_ic_era5_threads_through_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_ifs_methox_round_trips` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_ifs_ozone_chem_round_trips` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_infiltration_params_reject_nan_and_negative` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_issue484_new_amip_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_flags_round_trip_and_production_pin` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_flags_without_two_leaf_are_refused[--land-canopy-interception]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_flags_without_two_leaf_are_refused[--no-land-canopy-stress-b0]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_implicit_flux_and_fallback_round_trip_and_validate` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_max_iters_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_most_n_iters_round_trip_and_validate` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_smoothing_widths_round_trip_and_validate` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_snow_masking_round_trip_and_refusal` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_snow_round_trip_widths_and_refusal` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_canopy_solve_group_round_trip_and_validate` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_compute_precision_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_gs_max_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_gs_max_validate_strict_rejects_nonpositive_or_nonfinite` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_ic_path_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_interface_flux_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_interface_flux_unified_requires_turbulence` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_insulation_round_trip_and_production_deck` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_insulation_with_clm_ml_canopy_is_refused` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_insulation_with_layered_snowpack_is_refused` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_insulation_with_simple_seb_is_accepted` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_insulation_without_multilayer_land_is_refused` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_options_refused_when_invalid[argv0-use_multilayer_land]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_options_refused_when_invalid[argv1-land_snow_emissivity]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_scheme_and_emissivity_round_trip_and_decks` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_tau_days_out_of_range_is_refused[0.1]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_snow_tau_days_out_of_range_is_refused[500]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_soil_freeze_thaw_round_trip_and_decks` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_soil_freeze_thaw_without_multilayer_land_is_refused` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_soil_ice_impedance_exponent_round_trip_deck_and_range` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_soil_moisture_init_frac_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_soil_water_numerics_round_trip_deck_and_range` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_stomatal_beta_defaults_off` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_stomatal_beta_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_stomatal_beta_requires_bucket_rejected` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_surface_scheme_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_surface_scheme_validate_strict_rejects_unknown` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_land_update_seconds_flows_to_config_and_validates` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_latlon_qv_smooth_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_latlon_spmd_compiled_segments_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_louis_cloudtop_entrainment_efficiency_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_louis_cloudtop_entrainment_threads_into_louis_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_max_wallclock_seconds_threads_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_microphysics_compute_precision_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_moisture_advection_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_moisture_flux_form_flag_flows_to_dycore_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_momentum_budget_diag_flag_flows_to_output_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_morrison_flavor_round_trips` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_morrison_flavor_yaml_route` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_morrison_ice_snow_d_auto_round_trips` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_land_beta_soil_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_land_boundary_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_land_params_refresh_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_land_stress_from_land_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_nu_vert4_t_flag_flows_to_dycore_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_nu_vert4_tracer_flag_flows_to_dycore_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_ocean_flux_on_ocean_surface_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_qv_biharmonic_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_qv_smoothing_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_vert4_flux_form_tracers_flag_flows_to_dycore_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_mpas_vert4_log_form_tracers_flag_flows_to_dycore_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_multicontroller_requires_enable_latlon_spmd` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_multilayer_land_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_no_sponge_overrides_yaml_default` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_no_surface_tiled_overrides_yaml_default` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_no_use_multilayer_land_overrides_yaml_default` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_orbit_flags_round_trip_and_validate` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_orbital_insolation_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_params_calibration_applies_to_atm_experimentconfig` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_persistent_dgrid_flag_flows_to_config_1028` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_physics_gradient_cli_json_flows_to_config_and_round_trips` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_physics_gradient_default_is_the_exact_derivative` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_physics_gradient_frozen_module_without_a_scheme_is_refused_early` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_physics_gradient_refused_off_the_column_lane` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_physics_gradient_refuses_the_lossy_legacy_export` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_physics_gradient_unknown_names_are_refused` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_physics_gradient_yaml_mapping_flows_to_config` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_positivity_condensate_from_vapour_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_precision_default_is_fp32` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_precision_flag_flows_to_config_and_validates` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_preset_dataset_defaults_and_override` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_q_c_diagnostic_threads_to_config[1e-5]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_q_c_diagnostic_threads_to_config[3e-4]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_radiation_column_chunk_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_restart_still_requires_forcing_path_for_real_data` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_rh_crit_out_of_bounds_rejected` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_rrtmgp_ghg_trcmix_width_reaches_the_config` | NOT COLLECTED | FAIL | FAIL | NEW-COVERAGE DEBT |
| `tests/unit/test_run_amip_cli.py::test_run_amip_refuses_retired_clubb_lite` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_sb81_omega_conversion_flag_flows_to_dycore_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_sea_ice_flux_split_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_slab_land_active_default_is_false` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_slab_land_active_flag_threads_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_slurm_ntasks_1_does_not_trigger_distributed` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_slurm_ntasks_4_triggers_distributed` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_snow_albedo_ageing_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_snow_albedo_feedback_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_soil_bucket_defaults_off` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_soil_bucket_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_soil_bucket_rejects_bad_beta_min` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_soil_bucket_requires_active_land_rejected` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_sponge_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_sub_daily_diag_days_round_trips_and_never_disables_the_check` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_subgrid_autoconv_defaults_off` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_subgrid_autoconv_flag_threads_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_surface_height_and_saline_flags_round_trip` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_surface_tiled_accepts_flux_consuming_schemes[clubb]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_surface_tiled_accepts_flux_consuming_schemes[louis]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_surface_tiled_defaults_off` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_surface_tiled_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_surface_tiled_unsupported_turbulence_rejected` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_surfdata_without_land_mask_warns` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_top_sponge_flags_flow_to_dycore_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_tracer_vertical_flags_round_trip[None-1e-10-0.0]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_tracer_vertical_flags_round_trip[sb-1e-10-1e-06]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_tracer_vertical_flags_round_trip[van_leer-0.0-0.0]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_tracer_vertical_flags_round_trip[van_leer-2e-10-3e-06]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_transient_land_cover_flags_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_transient_land_cover_validate_strict_requires_multilayer_and_surfdata` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_truncation_conflicting_grid_or_discretization_errors` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_truncation_only_triggers_spectral_fallback` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_tuned_slab_knobs_flow_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_two_leaf_implicit_ground_flux_with_snow_node_is_refused_strict` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_use_clubb_cloud_fraction_flag_flows_to_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_run_amip_cli.py::test_vertical_form_flag_flows_to_dycore_config` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_wb_campaign_dt_stability.py::test_campaign_deck_within_advective_cfl[_mem_substeps_1]` | FAIL | FAIL | FAIL | PRE-EXISTING |
| `tests/unit/test_wb_column_sharding.py::test_radiation_split_reuses_the_step_mesh` | FAIL | PASS | PASS | RESOLVED BY MERGE |
| `tests/unit/test_wb_snow_number.py::test_the_seed_follows_the_driver_registry_slot_rule` | PASS | FAIL | PASS | MERGE-CAUSED FIXED |
| `tests/unit/test_wb_snow_number.py::test_the_spectral_bridge_reads_and_writes_the_snow_number` | FAIL | FAIL | FAIL | PRE-EXISTING |
