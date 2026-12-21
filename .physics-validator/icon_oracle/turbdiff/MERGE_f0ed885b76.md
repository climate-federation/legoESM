# Merge of main f0ed885b76 into 3571381042

Locations refer to the original conflict markers. Each row records one conflict hunk.

- `packages/atmosphere/legoesm/atmosphere/dynamics/gcm/fv3_duo_column.py:751` | Branch adds turbulence kinematics to FV3-Duo forcing. | Main adds host pressure velocity for the supported option. | **union**. Both forcing keys survive on their respective selections.
- `packages/atmosphere/legoesm/atmosphere/dynamics/gcm/latlon_cgrid_column.py:254` | Branch adds turbulence kinematics to C-grid column forcing. | Main adds column host pressure velocity. | **union**. Extend the existing forcing map so neither producer overwrites the other.
- `packages/atmosphere/legoesm/atmosphere/forcing/scm/scm.py:370` | Branch adds ICON turbulence and sea-ice inputs to the SCM tendency factory. | Main adds the option-tracer inventory. | **union**. Keep the three independent keyword-only inputs.
- `packages/atmosphere/legoesm/atmosphere/forcing/scm/scm.py:751` | Branch passes ICON surface and turbulence flags to the SCM tendency factory. | Main passes option-tracer inventory. | **union**. The single factory call receives all inputs.
- `packages/atmosphere/legoesm/atmosphere/forcing/scm/scm.py:927` | Branch refuses multistage time integration for ICON COSMO turbulence. | Main refuses it for ICON TTE. | **union**. Both schemes have evolving carries and retain the integrator guard.
- `packages/atmosphere/legoesm/atmosphere/physics/combined.py:160` | Branch appends the KOE config. | Main appends hydrostatic module checkpointing. | **union**. Retain each default and append the branch option after main's tuple fields.
- `packages/atmosphere/legoesm/atmosphere/physics/combined.py:1187` | Branch passes KOE options into convection. | Main passes the ICON mountain mask. | **union**. The factory receives both contracts.
- `packages/atmosphere/legoesm/atmosphere/physics/combined.py:1761` | Branch computes KOE after its plume and SDSS sources and chooses radiation profiles. | Main selects the isolated TOFD split even at one macmic step. | **rewritten**. Retain both standalone schedules and refuse the overlapping order pending a vote.
- `packages/atmosphere/legoesm/atmosphere/physics/combined.py:2315` | Branch passes land fraction to spectral COSMO turbulence. | Main passes cloud config to spectral TTE. | **union**. Feed both option-specific inputs to the turbulence factory.
- `packages/atmosphere/legoesm/atmosphere/physics/convection/bechtold.py:2135` | Branch adds KOE keywords to Bechtold. | Main adds ICON terrain, latitude and condensate keywords. | **union**. Keep two distinct keyword inputs to the public entry.
- `packages/atmosphere/legoesm/atmosphere/physics/convection/bechtold.py:2239` | Branch supplies KOE arguments to OpenIFS ascent. | Main dispatches ICON ascent with its own terrain and condensate keywords. | **rewritten**. Route keywords by ascent variant and mark the joint ICON-ascent/KOE plume contract VOTE-PENDING.
- `packages/atmosphere/legoesm/atmosphere/physics/convection/integration.py:400` | Branch adds KOE options to the convection factory. | Main adds ICON mountain mask. | **union**. The factory accepts both sets of inputs.
- `packages/atmosphere/legoesm/atmosphere/physics/convection/integration.py:455` | Branch forwards KOE options to hydrostatic convection. | Main forwards terrain mask. | **union**. Forward both to the same host adapter.
- `packages/atmosphere/legoesm/atmosphere/physics/convection/integration.py:510` | Branch adds KOE options to the hydrostatic adapter. | Main adds ICON mountain mask. | **union**. Preserve separate keyword inputs.
- `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_graupel.py:531` | Branch exports the snow PSD polynomial for ICON effective radius. | Main uses the same polynomial privately in the extracted snow helper. | **ours**. Keep the public name and point the extracted helper to it.
- `packages/atmosphere/legoesm/atmosphere/physics/microphysics/icon_graupel.py:769` | Branch inlines graupel snow PSD and fallout. | Main extracts the same operations into a helper shared with cloud-ice. | **theirs**. Reuse the shared helper with the preserved public polynomial.
- `packages/atmosphere/legoesm/atmosphere/physics/physics_state.py:334` | Branch appends option-only turbulence and KOE carries. | Main appends optional TTE state. | **union**. Preserve the TTE field and append both branch leaves with their defaults.
- `packages/atmosphere/legoesm/atmosphere/physics/physics_state.py:600` | Branch returns seeded COSMO turbulence and KOE leaves. | Main returns seeded TTE state. | **union**. Populate every field in the constructor.
- `packages/atmosphere/legoesm/atmosphere/physics/physics_state.py:786` | Branch returns updated COSMO turbulence and KOE leaves. | Main returns updated TTE state. | **union**. Retain both schemes' updates.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/config.py:794` | Branch documents MPAS-only IFS VDF and COSMO turbulence. | Main documents ICON TTE. | **union**. List both ICON schemes and retain the tested IFS scope.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/config.py:875` | Branch adds COSMO turbulence config. | Main adds TTE config. | **union**. Both static options retain their defaults.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:173` | Branch registers COSMO turbulence state. | Main registers TTE state. | **union**. Both carry names remain distinguishable by scheme.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:334` | Branch dispatches COSMO turbulence kernel. | Main dispatches TTE kernel. | **union**. Keep independent arms and the unknown-scheme refusal.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:369` | Branch classifies COSMO turbulence as stateful. | Main classifies TTE as stateful. | **union**. Both retain the stateful traits.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:393` | Branch resolves the COSMO carry field. | Main resolves the TTE carry field. | **union**. Neither scheme falls through to scalar TKE.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:981` | Branch forwards structured-lane land fraction. | Main forwards TTE cloud config. | **union**. Forward both in hydrostatic and spectral factories.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:1023` | Branch adds COSMO cold-start and runtime column helpers. | Main adds TTE boundary exchange, saline humidity and grid bridge helpers. | **union**. Preserve independent helpers.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:1169` | Branch adds hydrostatic COSMO land fraction argument. | Main adds TTE cloud config argument. | **union**. Accept both keyword inputs.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:1217` | Branch counts columns from surface pressure. | Main counts columns from temperature and level count. | **ours**. Both expressions agree for a valid hydrostatic column layout.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:1276` | Branch runs COSMO turbulence with host kinematics and cloud liquid. | Main runs TTE grid-step adapter. | **union**. Place both before the generic carry branch in a mutually exclusive chain.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:1345` | Branch routes COSMO liquid exchange. | Main routes TTE condensate exchange. | **union**. Include both alongside the MYNN condition.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:2101` | Branch runs COSMO turbulence with MPAS kinematics, mass and host flux. | Main runs TTE with land tiles, glacier conductance, cloud inputs and carry checks. | **union**. Use mutually exclusive scheme branches before the shared TKE path.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:2303` | Branch routes COSMO liquid exchange on MPAS. | Main routes TTE condensate exchange on MPAS. | **union**. Both publish their condensate tendencies once.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:2781` | Branch adds keyword-only spectral land fraction. | Main adds spectral cloud config. | **union**. Accept both host keyword inputs.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:2845` | Branch has no TTE dispatch flag. | Main caches the spectral TTE selection. | **theirs**. Retain the flag used by TTE-only paths.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:2941` | Branch runs COSMO turbulence on the spectral grid. | Main runs TTE with SST fallback and grid metadata. | **union**. Select one kernel, then fall through to the existing generic path for other schemes.
- `packages/atmosphere/legoesm/atmosphere/physics/turbulence/integration.py:3029` | Branch publishes spectral COSMO liquid tendency. | Main publishes spectral TTE liquid tendency. | **union**. Keep both condensate routes and the pre-existing liquid partition.
- `packages/core/legoesm/constants.py:279` | Branch adds no definitions at the shared insertion. | Main adds ICON sublimation heat and angular velocity. | **theirs**. Keep one definition per name as consumed by the ICON microphysics and grid code.
- `packages/core/legoesm/core/physics_output.py:103` | Branch appends COSMO, KOE and KOE heating output. | Main appends TTE, land exchange and named microphysics tendencies. | **union**. Preserve each option-only output.
- `packages/core/legoesm/core/state.py:236` | Branch appends KOE heating diagnostic. | Main appends prescribed-land and TOFD diagnostics. | **union**. Keep the full diagnostic field inventory.
- `packages/coupler/legoesm/driver/compiled_segments.py:377` | Branch appends COSMO and KOE segment leaves. | Main appends TTE, land exchange and named microphysics moisture. | **union**. Preserve all leaves with defaults and append branch fields last.
- `packages/coupler/legoesm/driver/compiled_segments.py:412` | Branch accepts COSMO and KOE carry seeds. | Main accepts TTE, land exchange and named moisture carry seeds. | **union**. Keep all keyword arguments in the packer.
- `packages/coupler/legoesm/driver/compiled_segments.py:1441` | Branch appends intermediate COSMO and KOE leaves. | Main adds intermediate option moisture. | **union**. The shared segment result retains both groups.
- `packages/coupler/legoesm/driver/compiled_segments.py:1756` | Branch passes COSMO and KOE into regular segment physics. | Main passes TTE and TTE land state. | **union**. Include all four in the option-only pass-through.
- `packages/coupler/legoesm/driver/compiled_segments.py:2854` | Branch passes COSMO and KOE into subcycled segments. | Main passes TTE and TTE land state. | **union**. Include all four in the subcycled path.
- `packages/coupler/legoesm/driver/config.py:701` | Branch recognizes icon_turb. | Main recognizes icon_vdiff. | **union**. Strict validation accepts the two explicit selections.
- `packages/coupler/legoesm/driver/config.py:2678` | Branch appends the optional KOE config. | Main appends radiation, aerosol, ICON Bechtold and microphysics variants. | **union**. Preserve main's field positions and every default, then append KOE.
- `packages/coupler/legoesm/driver/model_driver.py:9267` | Branch describes the spectral checkpoint layout. | Main also documents that the active ICON path writes evolving physics. | **theirs**. Main's comment covers both facts.
- `packages/coupler/legoesm/driver/model_driver.py:9483` | Branch uses the central stateful carry list for the global checkpoint guard. | Main adds TTE to the inline checkpoint guard. | **rewritten**. Put the TTE key in the central list used by both guards.
- `packages/coupler/legoesm/driver/model_driver.py:9658` | Branch uses the central stateful carry list for the Zarr guard. | Main adds TTE to the inline Zarr guard. | **rewritten**. Reuse the union of stateful keys.
- `packages/coupler/legoesm/driver/model_driver.py:9929` | Branch validates COSMO and KOE carries including step-zero restarts. | Main validates TTE shape and finiteness. | **union**. Retain separate option-specific validators.
- `packages/coupler/legoesm/driver/model_driver.py:10002` | Branch validates active COSMO and KOE at MPAS load. | Main validates the option tracer inventory, TTE carry and held land fluxes. | **union**. Run all checks against the same resolved column dimensions.
- `packages/coupler/legoesm/driver/model_driver.py:10758` | Branch restores Gaussian COSMO and KOE carry. | Main validates TTE spectral metadata and history and clears old physics keys. | **rewritten**. Validate COSMO early and install it after stale-key cleanup so it is not erased.
- `packages/coupler/legoesm/driver/model_driver.py:11063` | Branch validates active COSMO and KOE in the generic NPZ path. | Main validates TTE and discards inactive TTE state. | **union**. Run both on the normalized carry dictionary.
- `packages/coupler/legoesm/driver/model_driver.py:14831` | Branch supplies a zero-land mask for an explicit no-land COSMO run. | Main loads and guards prescribed land forcing. | **union**. Keep the mask branch and independent prescribed-land setup.
- `packages/coupler/legoesm/driver/model_driver.py:15162` | Branch retains land fraction for COSMO turbulence. | Main retains land fraction for native and prescribed land exchange. | **union**. Enable the input for the union of existing predicates.
- `packages/coupler/legoesm/driver/model_driver.py:15515` | Branch requires SST/SIC for COSMO. | Main requires SST anchor for prescribed land. | **union**. Keep both refusals.
- `packages/coupler/legoesm/driver/model_driver.py:15671` | Branch exports sea-ice fraction for COSMO and ice splitting. | Main exports non-land temperature for prescribed land. | **union**. Both keys reach the stepping path.
- `packages/coupler/legoesm/driver/model_driver.py:19810` | Branch passes KOE radiation and macmic cadence options. | Main passes bulk gain and actual bulk interval into spectral physics. | **union**. Keep both keyword groups.
- `packages/coupler/legoesm/driver/model_driver.py:19868` | Branch seeds COSMO and KOE from cold start or checkpoint. | Main restores spectral TTE PhysicsState with strict validation. | **union**. Keep both modes and exempt inactive COSMO placeholders from historical TTE checkpoint requirements.
- `packages/coupler/legoesm/driver/model_driver.py:21629` | Branch initializes COSMO and KOE local carries. | Main initializes TTE and land local carries. | **union**. Initialize all four option locals.
- `packages/coupler/legoesm/driver/model_driver.py:21751` | Branch selects seeded COSMO and KOE leaves. | Main selects TTE and validates evolving land exchange. | **union**. Keep separate branches selected by the energy field.
- `packages/coupler/legoesm/driver/model_driver.py:21821` | Branch exports COSMO and KOE in the run context. | Main exports TTE and TTE land carries. | **union**. Preserve all context entries.
- `packages/coupler/legoesm/driver/model_driver.py:22051` | Branch packs COSMO, KOE and standard ice/number tracers. | Main packs TTE, land and standard plus named tracers through a shared helper. | **rewritten**. Use the full tracer helper and pass all four independent physics leaves.
- `packages/coupler/legoesm/driver/model_driver.py:22158` | Branch reads COSMO and KOE from the compiled context. | Main reads TTE and TTE land state. | **union**. Retain both inputs for the segment packer.
- `packages/coupler/legoesm/driver/model_driver.py:22555` | Branch seeds COSMO and KOE into each segment. | Main seeds TTE and land exchanges into each segment. | **union**. Preserve all carry inputs.
- `packages/coupler/legoesm/driver/model_driver.py:22829` | Branch harvests evolved COSMO and KOE for the next chunk/checkpoint. | Main harvests TTE and evolved land exchange. | **union**. Publish both into carry_aux.
- `packages/coupler/legoesm/driver/model_driver.py:23247` | Branch reads COSMO and KOE in the Python loop. | Main reads TTE and TTE land state in the Python loop. | **union**. Preserve both sets of locals.
- `packages/coupler/legoesm/driver/model_driver.py:23267` | Branch passes COSMO and KOE when active. | Main passes TTE and its land state and geopotential when active. | **rewritten**. Preserve the carry routes and supply geopotential once when TTE, option microphysics or both need it.
- `packages/coupler/legoesm/driver/model_driver.py:23476` | Branch stores outputs from the first Python physics call for COSMO and KOE. | Main stores the first TTE and land outputs. | **union**. Preserve all first-step hand-offs.
- `packages/coupler/legoesm/driver/model_driver.py:23663` | Branch threads subsequent Python outputs for COSMO and KOE. | Main threads subsequent TTE and land outputs. | **union**. Preserve all step-to-step hand-offs.
- `packages/coupler/legoesm/driver/physics_pipeline.py:1228` | Branch adds COSMO and KOE inputs to non-radiative physics. | Main adds TTE, surface, terrain, pressure velocity and named tracer inputs. | **union**. Accept all independent keyword arguments.
- `packages/coupler/legoesm/driver/physics_pipeline.py:1664` | Branch supplies KOE plume options. | Main supplies ICON Bechtold latitude, condensate and explicit mountain mask with sharding. | **union**. Keep routing and validation for each.
- `packages/coupler/legoesm/driver/physics_pipeline.py:2542` | Branch runs COSMO with required cloud liquid and grid-relative kinematics. | Main runs TTE with native tile exchange, Coriolis and sharding. | **union**. Select only the active turbulence kernel and retain its guards.
- `packages/coupler/legoesm/driver/physics_pipeline.py:2683` | Branch routes COSMO cloud-liquid exchange and MYNN condensates. | Main routes TTE and MYNN condensates. | **union**. Keep the COSMO path and the shared paired-condensate path.
- `packages/coupler/legoesm/driver/physics_pipeline.py:3342` | Branch passes KOE carry into core radiation. | Main passes the TTE land exchange carry. | **union**. Both optional inputs reach the host radiation core.
- `packages/coupler/legoesm/driver/physics_pipeline.py:3716` | Branch feeds KOE optics into the radiation closure. | Main feeds MG2 smoothing width. | **union**. Preserve both cloud optics inputs.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4040` | Branch accepts COSMO and KOE in the unified step. | Main accepts TTE land, terrain mask, option moisture and host omega. | **union**. Preserve every keyword-only argument.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4110` | Branch wraps radiation to run before or after KOE per cadence. | Main returns optional TTE land exchange from the radiation core. | **rewritten**. Use a single radiation closure with both option inputs and recover the optional ninth output.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4217` | Branch passes COSMO and KOE to refreshed-radiation physics. | Main passes TTE and related boundary data. | **union**. Forward all options, including already-merged microphysics inputs.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4236` | Branch adds fused KOE radiation tendencies and ledger after cloud diagnosis. | Main returns the refreshed TTE land carry. | **rewritten**. Preserve both post-radiation updates using the common radiative result.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4270` | Branch exempts COSMO and KOE from refresh-arm storage casts. | Main exempts TTE and land carry from casts. | **union**. Save all four before casting.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4280` | Branch restores COSMO and KOE dtypes after refresh. | Main restores TTE and land dtypes. | **union**. Use distinct tuple slots.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4330` | Branch passes COSMO and KOE to held-radiation physics. | Main passes TTE and related boundary data. | **union**. Forward all options on the held arm as on refresh.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4361` | Branch exempts COSMO and KOE from held-arm storage casts. | Main exempts TTE and land carry from casts. | **union**. Save all four before casting.
- `packages/coupler/legoesm/driver/physics_pipeline.py:4371` | Branch restores COSMO and KOE dtypes on the held arm. | Main restores TTE and land dtypes. | **union**. Match the refresh branch pytree.
- `packages/coupler/legoesm/driver/physics_pipeline.py:6389` | Branch adds the direct SCM column-area keyword. | Main adds auxiliary-column and geopotential keywords. | **union**. Preserve the full factory interface.
- `packages/coupler/legoesm/driver/physics_pipeline.py:6411` | Branch documents direct SCM column area. | Main documents the explicit ICON convection terrain input. | **union**. Keep both parameter descriptions.
- `packages/coupler/legoesm/driver/physics_pipeline.py:6428` | Branch validates COSMO column area and KOE pairing, cadence and config. | Main refuses TTE with a land scheme lacking native conductances. | **union**. Preserve independent guards.
- `packages/coupler/legoesm/driver/physics_pipeline.py:6537` | Branch resolves COSMO turbulence grid spacing. | Main supplies TTE's auxiliary-only builder path. | **union**. Keep TTE special dispatch and COSMO's positive-spacing check.
- `packages/coupler/legoesm/driver/physics_pipeline.py:6679` | Branch publishes the resolved cloud scheme and KOE config. | Main publishes option-tracer inventory and microphysics scheme. | **union**. Keep all attributes and reuse the resolved cloud scheme.
- `packages/ice/legoesm/ice/sea_ice.py:79` | Branch repeats sea-ice imports at their old location. | Main removes the duplicate location after moving those imports above. | **theirs**. All symbols remain available from the existing imports.
- `packages/ml/legoesm/training/param_collector.py:99` | Branch adds ICON turbulence utilities to contract scanning. | Main adds ICON two-moment kernel to contract scanning. | **union**. Discover both sets of parameter declarations.
- `tests/test_dispatch_hardening.py:138` | Branch adds the horizontal kinematics dispatch baseline. | Main adds Kessler and Seifert–Beheng dispatch baselines. | **union**. Preserve every baseline entry.
- `tests/unit/test_compiled_segments.py:162` | Branch includes COSMO and KOE leaves in optional carry comparison. | Main includes named microphysics moisture. | **union**. Keep all optional fields in the comparison.
- `tests/unit/test_compiled_segments.py:1084` | Branch adds COSMO and KOE keywords to the test step. | Main adds named option moisture. | **union**. Test double accepts the full merged pass-through interface.
- `tests/unit/test_run_amip_cli.py:7463` | Branch adds ICON KOE CLI and deck tests. | Main adds CLI tests for default convection, halogens, ICON Kessler, initial state, TTE and ozone. | **union**. Keep all test functions.

## Semantic audit

- Checked the files touched by both parents, then traced constructors and consumers for `PhysicsState`, `PhysicsOutput` and `SegmentCarry`. The direct and compiled paths preserve option moisture by name, including `q_h` and the extra number tracers. The radiation refresh and held branches preserve both ICON carry families and their dtypes. The lat-lon banded lanes retain the branch's existing COSMO/KOE refusal.
- Spectral carry cleanup had to precede installing COSMO/KOE checkpoint leaves. The strict TTE restore excludes the inactive COSMO/KOE placeholders, which pre-merge TTE checkpoints did not contain. The strict active-state checks still apply.
- On the Python reference loop, TTE and option microphysics both supplied the same geopotential keyword. The warmup and subsequent steps now pass the field once for either consumer.
- The one-moment snow refactor uses the branch's public snow polynomial for both microphysics and effective radius. `L_s_icon` and `Omega_icon` each have one definition. The SCM's named tracer inventory feeds the same tendency factory as ICON kinematics and surface forcing.
- Moved the Tiedtke and OpenIFS KOE class-weight imports into the calls that use them. Main's added imports from convection otherwise close a module-initialization cycle through KOE and microphysics. Removed the auto-merged reference to the retired sea-ice `strain_rates` path. The call sites use the branch's shared grid helper.
- Main's ML/ICON Kessler guard appended to an undefined error list inside warning-only validation. Moved it to strict validation, alongside the other Kessler guards, and exercised it in the CLI test.
- The existing KOE pairing and cadence checks still apply. The direct compiled test also exercises ICON Kessler together with fused KOE and checks that the step produces rain while updating the two ICON carries.
- Updated the BOMEX and macmic SSO probes to receive runtime arrays through JAX callbacks under main's module rematerialization. The legacy checkpoint test supplies a valid turbulence leaf so its malformed KOE leaf reaches the intended guard. The TTE and default-convection pins account for the appended leaves explicitly while retaining their byte comparisons. The SCM Seifert–Beheng pin checks the new inactive placeholders for exact zero bytes and retains the banked comparisons for all older leaves.

## VOTE-PENDING

- ICON Bechtold ascent with KOE. OpenIFS Bechtold has a `KoeConvection` export. ICON Bechtold has terrain, condensate and velocity inputs but no voted plume mapping. The joint path raises at the convection entry.
- Native MPAS TOFD with KOE. The KOE path supplies cloud profiles to radiation on the original state. The TOFD split supplies radiation with the evolved post-TOFD state. The joint path raises at physics construction pending an ordering decision.

Independent Claude and GLM review remains open.

## Validation

Targeted pytest in the prescribed conda environment with JAX x64 on CPU and workspace package paths.

- `test_icon_turb.py` — 28 passed in 260.42s (0:04:20)
- `test_icon_cloud_cover.py` — 22 passed in 44.14s
- `test_icon_koe_lanes.py` — 23 passed, 7 warnings in 441.47s (0:07:21)
- `test_physics_state_carry.py` — 45 passed, 2 warnings in 641.82s (0:10:41)
- `test_physics_state_migration.py::test_default_physics_matches_pre_icon_bytes` — 1 passed in 32.44s
- `test_production_convection_bitwise.py` — 6 passed in 175.61s (0:02:55)
- `test_compiled_segments.py` — 92 passed in 251.98s (0:04:11)
- `test_run_amip_cli.py` — 499 passed, 2 skipped, 1 warning in 65.89s (0:01:05)
- `test_dispatch_hardening.py` — 24 passed in 23.23s
- `test_validate_strict_coverage.py` — 90 passed in 104.82s (0:01:44)
- `test_physics_contracts.py` — 183 passed in 14.45s
- `test_param_specs.py` — 97 passed in 18.07s
- `test_sam_case_scm.py::test_icon_turb_bomex_single_column_budget` — 3 passed in 166.57s (0:02:46)
- `test_icon_cloudice.py` — 16 passed in 91.93s (0:01:31)
- `test_icon_cloudice2mom.py` — 78 passed in 401.82s (0:06:41)
- `test_icon_cloudice_scheme.py` — 3 passed in 43.90s
- `test_icon_cloudice_smooth.py` — 85 passed in 560.42s (0:09:20)
- `test_icon_kessler.py` — 32 passed in 114.10s (0:01:54)
- `test_icon_2mom.py` — 40 passed in 285.24s (0:04:45)
- `test_icon_2mom_smooth.py` — 37 passed in 1211.42s (0:20:11)
- `test_sb2m_default_unchanged.py` — 7 passed in 109.90s (0:01:49)
- `test_icon_cloudice2mom_tracer.py` — 69 passed, 4 skipped across eight batches
  - 10 passed, 1 skipped, 1 warning in 933.25s (0:15:33)
  - 10 passed, 1 skipped, 2 warnings in 1153.38s (0:19:13)
  - 10 passed, 1 skipped, 2 warnings in 855.99s (0:14:15)
  - 11 passed, 2 warnings in 1087.11s (0:18:07)
  - 10 passed, 1 skipped, 1 warning in 728.47s (0:12:08)
  - 6 passed in 205.78s (0:03:25)
  - 6 passed in 207.14s (0:03:27)
  - 6 passed in 242.13s (0:04:02)
- `test_run_seifert_beheng_variant_cli.py` — 28 passed, 1 warning in 10.65s
- `test_mg2_slope_floor_smooth.py` — 11 passed in 36.02s
- `test_mg2_snow_accretes_ice.py` — 12 passed in 36.70s
- `test_latlon_mpi_icon_2mom_checkpoint.py` — 2 failed in 8.89s in a single-rank attempt. Both tests require two ranks. The two-rank launch failed before collection. PMIx could not start its listener, and Slurm reported Operation not permitted while opening its stream socket.
- `test_icon_graupel_smooth.py::test_defaults_and_hard_limit` — 1 passed in 10.50s
- `test_icon_graupel_smooth.py::test_eager_vs_jit_parity_at_the_default` — 1 passed in 105.93s (0:01:45)
- `test_icon_vdiff_wiring.py` — 16 passed in 140.19s (0:02:20)
- `test_icon_vdiff_lanes.py::test_public_lane_step_and_checkpoint[latlon-finite_volume-8-False-False-icon_cloudice2mom]` — 1 passed in 94.28s (0:01:34)
- `test_icon_tb_wiring.py::test_default_bechtold_bitwise_pin` — 1 passed in 45.80s
- `test_icon_tb_wiring.py::test_hydrostatic_bechtold_call_kwargs` — 2 passed in 11.32s

The eight tracer batches covered all 73 distinct collected cases. The redundant serial run was stopped after the batches finished. The extra full graupel sweep was stopped in favor of the two focused checks above.

The requested marker grep returned exit 1 with empty output across all 22 paths. Ruff's undefined-name and redefinition checks passed. The index retains the original unmerged entries.

## Task 5q review of aa748f5d85

- K1 (a). ICON Bechtold with `icon_koe` raises while building combined or direct physics. The kernel retains a guard for standalone callers. The missing ICON plume mapping is recorded above.
- K2 (b). Restored main's learned-physics validation verbatim and removed the strict-validation assertion added by the merge. For the coordinator's separate main PR, `config.py:6514` initializes `warns` and `config.py:6567` appends to undefined `errors` when learned physics selects ICON Kessler, raising `NameError`.

1. The two MPAS joint paths use the same `radiation.cloud_scheme == "icon_koe"` option. The tests build each path with KOE off and require its specific construction error with KOE on. The direct ICON Bechtold path has its own construction test. Removing the three construction guards gives three `DID NOT RAISE` failures. TOFD's KOE radiation ordering remains VOTE-PENDING.
2. The spectral save filter only runs under `icon_vdiff` (`model_driver.py:9307`). The `icon_turb` writer already saves the active COSMO and KOE leaves at `model_driver.py:9284–9300`. The round-trip test runs spectral physics with both options enabled and compares both evolved leaves on disk and after load. Omitting the saved KOE leaf fails at the restore validator.
3. `model_driver.py:9984–10005` gates the tracer inventory on native MPAS and validates physics carry on native MPAS and column adapters. Both use the two-dimensional host temperature shape for columns and levels, with the global cell count substituted for a partitioned MPAS checkpoint.
4. Gaussian restore already gates each leaf in `_validated_icon_checkpoint_carry` (`model_driver.py:9924–9938`). A successful restore now clears the model's live physics carry even when the checkpoint supplies no active leaves. The round-trip test reuses the loader with the options off and checks both the live and staged carry. Restoring the conditional clear fails the live-carry check.
5. The fused compiled-segment case selects `cloud_scheme="icon_koe"` and ICON Kessler. The test asserts changed `qc_sgs` from the input seed, matches the radiation optics to the evolved profiles, and checks that Kessler produces rain. Disabling fusion fails the optics comparison.
6. The merge raised the legacy MPAS fixture from five to eight levels so its turbulence carry can hold all eight interface coefficients. The malformed legacy file supplies a correctly shaped turbulence leaf and a two-dimensional KOE leaf. The test requires the four-profile `PhysicsState.qc_sgs` error and fails when that guard is removed.
7. `fv3_duo_column.py:753–759` builds turbulence kinematics first and merges host pressure velocity from that augmented forcing. A native FV3-duo column step now exercises both keys together. Merging from the original forcing makes the test fail on the missing kinematics key.
