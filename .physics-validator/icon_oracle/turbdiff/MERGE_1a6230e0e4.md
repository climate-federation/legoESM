# Merge of main 1a6230e0e4 into 48e393eb5c

Locations refer to the original conflict markers.

- `packages/core/legoesm/core/physics_output.py:115` | Branch appends the packed ICON turbulence, KOE state and KOE heating outputs. | Main appends the convection diagnostic mapping. | **union**. Retain all four optional outputs with their defaults.
- `packages/coupler/legoesm/driver/compiled_segments.py:417` | Branch accepts the ICON turbulence and KOE carry seeds. | Main accepts the segment's convection diagnostic sums. | **union**. Keep the three independent keyword arguments so packing can seed each option.
- `packages/coupler/legoesm/driver/compiled_segments.py:1465` | Branch passes updated turbulence and KOE leaves through the split step. | Main passes instantaneous convection diagnostics to the segment accumulator. | **union**. Keep all three fields for their respective consumers.
- `packages/coupler/legoesm/driver/config.py:2722` | Branch adds optional KOE configuration. | Main adds two opt-in ICON Bechtold lightning flags. | **union**. Retain all names and defaults, with keyword construction on the configuration paths.
- `tests/atmosphere/test_icon_tb_wiring.py:315` | Branch expects one inactive KOE plume slot in the pinned output tree. | Main expects four inactive lightning slots and extends the pin to Tiedtke. | **rewritten**. Expect all five slots on the Bechtold and Tiedtke trees and retain exact comparisons of the original carries and array bytes.

## Auto-merge audit

- `convection/output.py` interleaved the KOE field with the lightning method. All option fields now precede the method, with the branch's KOE slot followed by main's four lightning slots. The production bitwise pin checks that the four new slots are `None` before comparing every baseline leaf.
- Main adds no prognostic `PhysicsState` fields in this interval. Its lightning sums use a diagnostic-only tuple derived from the merged `SegmentCarry._fields`, and both the initial and per-step wrapping retain `icon_turb_state` and `qc_sgs`. Driver restart state for those fields and the lightning sidecar retain their existing paths. The existing named moisture carry still reaches compiled physics and segment readback. The AMIP flags-off tree pin checks that the two branch leaves are trailing `None` slots before comparing the rest of the tree and every NetCDF byte.
- Main's ICON 2-moment and AES helper additions add no scheme-selection or moisture-state change. The KOE construction guards on CLOUDSC, macmic substeps and ICON Bechtold remain in place. Main's lightning flags require ICON Bechtold, so a KOE deck still cannot use those diagnostics. Main's strict learned-physics/ICON-Kessler guard now runs in `validate_strict()` as intended by #3013. The existing fused-KOE/ICON-Kessler test exercises the supported pairing.
- The shared constants module has no edits on either side in this merge interval. The declaration scan found no duplicate constants in the changed microphysics modules. The duplicate `subgrid_autoconversion`, `bechtold_epsilon_deep` and `bechtold_delta_deep` declarations in `ExperimentConfig` have the same defaults in both parents and predate this merge.
- A two-step compiled scan with synthetic tendencies advanced both ICON carry arrays and accumulated the supplied diagnostic. Suppressing the diagnostic triggered main's missing-diagnostics guard.

VOTE-PENDING: none introduced in this merge.
