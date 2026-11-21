# CAM6 Beljaars TOFD implementation pre-registration

Production base 0be5e7ca017ba2305d1fd1b24ef92176f986c084. Default OFF.
Specification: /work/bb1596/b309178/diffESM/amip_cam6bias_2026-11/tuning_strategy/virtual_T/tofd/SPEC_TOFD.md.
User-authorized ballot: 1A,2C,3A (native energy-adjoint),4B,5A,6A,7A,8A,9A.
Author + independent codex reviewer agreed each; initial GLM vote recorded by user separately.

Before measurement: hard-limit JAX CAM rate/stress must match independent NumPy
translation of pinned beljaars_drag.F90:102–145 at rtol=1e-12, atol=1e-15.
Default wind width .1 m/s: record absolute rate gaps per fixture; compare each
stored gap at rtol=1e-6, atol=1e-12. Require finite nonzero gradients, check_grads,
including calm/weak winds. No physical height/terrain guards or new land mask.

Budget CONFIRM: native energy closure using kinetic_energy_cell_3d and surface
stress equals actual reconstructed native momentum removal within 64 fp64 eps
times max(1,sum absolute weighted terms). REFUTE: exceeds that bound. Omitted
heat, reversed stress and duplicate application MUST fail the same gates.
Isolated columns must close finite-step KE-to-heat (midpoint winds). Native
heat is energy-adjoint: cp*dT=-R(u_mid_edge) dot delta_w_cell; it is not the
local TRiSK energy difference. Applied stress uses R(delta_u_edge), with
source-cell stress and CAM pre-solve atmospheric stress reported separately.

Data gates: SHA256, exact cell IDs and canonical fp64 mesh coordinates/topology;
nonnegative finite metres; variance remap constants/zeros, pole/seam controls;
planted checksum, reordered ID and wrong mesh must fail. No second interpolation.

Integration gates: off leaves original implementation path bitwise unchanged;
TOFD follows completed macmic at N=1 and N>1, precedes radiation/GWD; physics
cadence applies once with full interval; canopy stress survives separately.
MPI 2/4 ranks: isolated native operator and production step on/off effects,
including upstream turbulence and macmic subcycles. Same roundoff/reference
thresholds as existing MPI tests (state rtol/atol 1e-8; effect gap <1%).

Offline: Jan day30 / Jul day210 checkpoints from s19_split_4342086877_1yr,
actual configured physics interval. Compare all-cell applied and intended BE
stress, hard/default CAM old-wind stress against prior fields_Jan/Jul.npz.
Reuse prior area*landfraction regional masks/weights without changing scheme
scope. Report differences due to smoothing, implicit damping, native projection
separately. This is a consistency check, not a climate-response experiment.

Detail ballot D1–D5: author YES; independent codex reviewer YES (2026-11-21).
D1 preserves existing N1 parallel pre/sub then TOFD then sequential once modules.
D2 native adjoint heat and actual reconstructed surface stress as above.
D3 optional driver-injected halo exchange: refresh inputs and intended/projection
increments; no new prognostic state. D4 exact canonical fp64 asset validation.
D5 oracle/budget thresholds above. GLM receipt in requested impl/ directory;
majority already author+codex, GLM recorded independently when available.

Review follow-up detail votes D6–D8 (before edits): author YES, independent
codex reviewers YES; GLM findings recorded separately in impl/ review receipts.
D6 refuses TOFD with CLOUDSC's incompatible original-state turbulence split.
D7 shared validation requires nonnegative prefactors (zero allowed), positive
formula denominator scales and nonnegative wind width. D8 retains refreshed
complete intermediate MPI states (all sorted tracers), enabled path only,
so subsequent radiation/GWD sees owner-computed post-TOFD inputs.
