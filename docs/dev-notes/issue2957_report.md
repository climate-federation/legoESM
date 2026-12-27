# Import-boundary exceptions: what was moved and what is left (#2957)

## Result

Nineteen ignored edges removed: **52 → 33 ignore entries**, **48 → 29 distinct pairs**. Every matching ignore is deleted with its contract's fix. No formula, default, production configuration, smoothing, precision policy, or dtype is changed. Old pure leaves are deleted, never copied. Package facades that only re-exported the moved names are removed; retained imports in the former mixed modules are used by those modules themselves.

| Contract | Before | After | Removed |
|---|---:|---:|---:|
| core is the shared substrate (imports nothing above it) | 8 | 8 | 0 |
| Earth-system components are independent of each other | 9 | 6 | 3 |
| Components must not import the orchestration layers above them | 26 | 12 | 14 |
| legoesm-core member imports nothing above it | 9 | 7 | 2 |

## Pair-by-pair disposition

Contract numbers follow the table above. Duplicate pairs in separate contracts count as separate ignored entries.

| Contract | Pair | Action / reason |
|---|---|---|
| 1 | `legoesm.core -> legoesm.runtime.backend` | Left: deferred runtime imports avoid initialization cycles; changing ownership/init protocol needs design. |
| 1 | `legoesm.core.conservation -> legoesm.runtime.backend` | Left: deferred runtime imports avoid initialization cycles; changing ownership/init protocol needs design. |
| 1 | `legoesm.core.precision -> legoesm.runtime.backend` | Left: deferred runtime imports avoid initialization cycles; changing ownership/init protocol needs design. |
| 1 | `legoesm.core.operators_latlon -> legoesm.grids.halo_latlon` | Left: halo backend dispatch reaches parallel/runtime; changing that ownership or initialization needs design rather than an isolated helper move. |
| 1 | `legoesm.core.operators_latlon_3d -> legoesm.grids.halo_latlon` | Left: halo backend dispatch reaches parallel/runtime; changing that ownership or initialization needs design rather than an isolated helper move. |
| 1 | `legoesm.core.operators_fv_latlon -> legoesm.grids.halo_latlon` | Left: halo backend dispatch reaches parallel/runtime; changing that ownership or initialization needs design rather than an isolated helper move. |
| 1 | `legoesm.core.operators_fv_latlon_3d -> legoesm.grids.halo_latlon` | Left: halo backend dispatch reaches parallel/runtime; changing that ownership or initialization needs design rather than an isolated helper move. |
| 1 | `legoesm.grids.cubed_sphere -> legoesm.runtime.backend` | Left: deferred runtime imports avoid initialization cycles; changing ownership/init protocol needs design. |
| 2 | `legoesm.ice.si3_orca2_state -> legoesm.ocean.eos` | Moved nemo_eos_fzp + its polynomial coefficients to core.seawater_freezing. |
| 2 | `legoesm.ice.si3_orca2_state -> legoesm.ocean.fidelity.nemo_recipe` | Left: compensated reducer is in source being rewritten by open PR #2096; defer that helper move. |
| 2 | `legoesm.ice.si3_orca2_state -> legoesm.ocean.constants_config` | Moved the constant-config leaf verbatim to core.ocean_constants. |
| 2 | `legoesm.ocean.bulk_flux_omip -> legoesm.ice.si3_finalize` | Left: consumes live ice physics/state/coupling lifecycle; moving it below components needs an orchestration/interface design. |
| 2 | `legoesm.ocean.bulk_flux_omip -> legoesm.ice.si3_orca2_state` | Left: consumes live ice physics/state/coupling lifecycle; moving it below components needs an orchestration/interface design. |
| 2 | `legoesm.ocean.bulk_flux_omip -> legoesm.ice.si3_o17` | Left: consumes live ice physics/state/coupling lifecycle; moving it below components needs an orchestration/interface design. |
| 2 | `legoesm.ocean.bulk_flux_omip -> legoesm.ice.dynamics` | Left: payload schemas alone do not delete the edge; the metrics helper calls SI3-specific boundary machinery, so removing the pair needs shared boundary/metric ownership design. |
| 2 | `legoesm.forcing.jra55_do -> legoesm.atmosphere.physics.radiation.solar` | Moved solar geometry + OrbitalParameters to core.solar. |
| 2 | `legoesm.land.surface_scheme.simple_seb -> legoesm.atmosphere.physics.turbulence.surface_layer` | Left: beta_limited_surface_humidity is pure, but source + destination bulk_flux are rewritten in open PR #2575. |
| 3 | `legoesm.atmosphere.dynamics.neural.sfno_sw -> legoesm.ml.sfno` | Left: actual learned dynamical-core model dependency; not a shared utility/schema move. |
| 3 | `legoesm.atmosphere.dynamics.neural.sfno_sw -> legoesm.ml.normalization` | Moved NormalizationStats and normalization helpers to core.normalization. |
| 3 | `legoesm.atmosphere.dynamics.neural.sfno_sw -> legoesm.ml.channel_packing` | Left: pack/unpack routines construct atmosphere state objects; moving the schema alone cannot remove this pair; caller state factories need interface design. |
| 3 | `legoesm.atmosphere.dynamics.neural.sfno_pe -> legoesm.ml.sfno` | Left: actual learned dynamical-core model dependency; not a shared utility/schema move. |
| 3 | `legoesm.atmosphere.dynamics.neural.sfno_pe -> legoesm.ml.normalization` | Moved NormalizationStats and normalization helpers to core.normalization. |
| 3 | `legoesm.atmosphere.dynamics.neural.sfno_pe -> legoesm.ml.channel_packing` | Left: pack/unpack routines construct atmosphere state objects; moving the schema alone cannot remove this pair; caller state factories need interface design. |
| 3 | `legoesm.atmosphere.dynamics.neural.sfno_pe -> legoesm.ml.conservation` | Moved array-only correctors to grids.neural_conservation. |
| 3 | `legoesm.atmosphere.dynamics.neural.ucast_pe -> legoesm.ml.ucast` | Left: actual learned dynamical-core model dependency; not a shared utility/schema move. |
| 3 | `legoesm.atmosphere.dynamics.neural.ucast_pe -> legoesm.ml.normalization` | Moved NormalizationStats and normalization helpers to core.normalization. |
| 3 | `legoesm.atmosphere.dynamics.neural.ucast_pe -> legoesm.ml.channel_packing` | Left: pack/unpack routines construct atmosphere state objects; moving the schema alone cannot remove this pair; caller state factories need interface design. |
| 3 | `legoesm.atmosphere.dynamics.neural.ucast_pe -> legoesm.ml.conservation` | Moved array-only correctors to grids.neural_conservation. |
| 3 | `legoesm.atmosphere.physics.ml_parameterization -> legoesm.ml.normalization` | Moved NormalizationStats and normalization helpers to core.normalization. |
| 3 | `legoesm.atmosphere.physics.ml_parameterization -> legoesm.ml.physics.io` | Left: actual learned-physics model/checkpoint dependency; separating it requires a component/plugin interface. |
| 3 | `legoesm.atmosphere.physics.ml_parameterization -> legoesm.ml.physics.model` | Left: actual learned-physics model/checkpoint dependency; separating it requires a component/plugin interface. |
| 3 | `legoesm.ocean.dynamics.sfno_ocean -> legoesm.ml.sfno` | Left: actual learned dynamical-core model dependency; not a shared utility/schema move. |
| 3 | `legoesm.ocean.dynamics.sfno_ocean -> legoesm.ml.normalization` | Moved NormalizationStats and normalization helpers to core.normalization. |
| 3 | `legoesm.ocean.dynamics.sfno_ocean -> legoesm.ml.conservation` | Moved array-only correctors to grids.neural_conservation. |
| 3 | `legoesm.ocean.experiments.stommel_gyre_tracer -> legoesm.diagnostics` | Moved scalar drift helpers to core.conservation_drift. |
| 3 | `legoesm.ocean.forcing.qflux -> legoesm.forcing.amip` | Moved regrid_monthly_latlon_to_grid to grids.regridding; climatology_interp_indices to core.time_utils. |
| 3 | `legoesm.atmosphere._future.arm_obs_score -> legoesm.diagnostics.column_integrals` | Moved column integrals to core.column_integrals. |
| 3 | `legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas -> legoesm.diagnostics.process_ledger` | Left: pure ledger source is being rewritten in open PR #2770; defer implementation move. Its column-integral import alone follows the relocated helper. |
| 3 | `legoesm.atmosphere.physics.combined -> legoesm.diagnostics.process_ledger` | Left: pure ledger source is being rewritten in open PR #2770; defer implementation move. Its column-integral import alone follows the relocated helper. |
| 3 | `legoesm.parallel.voronoi_mpi -> legoesm.diagnostics.process_ledger` | Left: pure ledger source is being rewritten in open PR #2770; defer implementation move. Its column-integral import alone follows the relocated helper. |
| 3 | `legoesm.atmosphere.physics.radiation.ozone_cariolle -> legoesm.forcing.time_utils` | Moved calendar utilities to core.time_utils. |
| 3 | `legoesm.ocean.forcing.jra55_do -> legoesm.forcing.jra55_do` | Moved JRA55DoConfig + RECORDS_PER_DAY to core.jra55_schema. |
| 3 | `legoesm.ocean.forcing.jra55_do -> legoesm.forcing.time_utils` | Moved calendar utilities to core.time_utils. |
| 4 | `legoesm.core -> legoesm.runtime.backend` | Left: deferred runtime imports avoid initialization cycles; changing ownership/init protocol needs design. |
| 4 | `legoesm.core.conservation -> legoesm.runtime.backend` | Left: deferred runtime imports avoid initialization cycles; changing ownership/init protocol needs design. |
| 4 | `legoesm.core.precision -> legoesm.runtime.backend` | Left: deferred runtime imports avoid initialization cycles; changing ownership/init protocol needs design. |
| 4 | `legoesm.parallel.voronoi_mpi -> legoesm.diagnostics.process_ledger` | Left: pure ledger source is being rewritten in open PR #2770; defer implementation move. Its column-integral import alone follows the relocated helper. |
| 4 | `legoesm.grids.geography -> legoesm.land.surface_data.schema` | Moved schema + producer writer to grids.surfdata_schema. |
| 4 | `legoesm.grids.factory -> legoesm.ocean.dynamics.ocean_model_fesom` | Moved FesomOceanGrid and three mesh helpers to grids.fesom. |
| 4 | `legoesm.parallel.voronoi_spmd_ocean -> legoesm.ocean.dynamics.advection_mpas` | Left: consumer is being rewritten by open PR #2910; defer helper extraction/config plumbing there. |
| 4 | `legoesm.parallel.voronoi_spmd_ocean -> legoesm.ocean.dynamics.mpas_fill` | Left: consumer is being rewritten by open PR #2910; defer helper extraction/config plumbing there. |
| 4 | `legoesm.parallel.voronoi_spmd_ocean -> legoesm.ocean.mpas_config` | Left: consumer is being rewritten by open PR #2910; defer helper extraction/config plumbing there. |
