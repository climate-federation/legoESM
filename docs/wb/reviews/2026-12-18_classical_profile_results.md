# Lead-5 profiling follow-up — ACTIVE, independent review pending

Runtime snapshot `7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8`;
instrument worktree `wt_wbclassical`. Claude + GLM HOLD from handoff 4 remains
in force. This file is updated with results only after their completion
markers are inspected. No training, parameter freeze, push, merge, or v9 edit.
Preregistration: `2026-12-18_classical_profile_plan.md`.
Raw evidence root: `/scratch/b/b381103/nrprof/profile5/`.

## Completed cheap checks

Inventory job 29832196 found only aggregate VG finite/nonzero counts in the
saved profile4 records, together with the parameter path list. No per-leaf
gradient values were saved, so historical leaf identity cannot be recovered
by indexing the aggregate count. A new named-leaf VG measurement is necessary.
nsys 2025.6.3 is installed. No claim that it captures this program yet.

CPU checks 29832209: **28 passed, 1 deselected**, 84.57 s; completion marker
`PROFILE_CPU_COMPLETE checks`. The sole deselection is the owner-held exact
all-Morrison-decks naming assertion, unchanged from handoff 4. No global skip,
test weakening or v9 CI edit. New planted controls cover zero/nonfinite/missing
gradient leaves, interval overlap and missing/partial HLO symbol attribution,
and a dominant sedimentation bar beyond a fixed plotting bound.

CPU shape preflights: 29832210 production policy, 29832245 fp64 policy,
29832246 convection off. All completed 0:0 with `PROFILE_COMPLETE` and
`PROFILE_CPU_COMPLETE` markers. An abstract trace is not a GPU execution or
a gradient reachability result. The fp64 preflight has float64/int32 sample
leaves, float64 parameter/gradient shapes, but explicit objective fp32 islands
remain; the output dtype alone does not certify full-fp64 arithmetic.

## Surface and static figure correction

The actual resolved production configuration is recorded in
`29832210/shape_setup_rank0.json`: `surface_bulk=constant`,
`era5_surface_fluxes=true`, and `era5_flux_climatology=true` in the input deck.
It does not select COARE3. The snapshot's
`scale_build.py:1123` resolves the bulk selector, `:1156` removes prescribed
surface knobs from the trainable set, and `:2672` supplies climatology frames.
`neural_gcm_spectral.py:1407` initializes their flux override and `:1785`
resets the physics state's slots each step. Thus a zero surface-attributed
compiler count does not establish zero surface exchange or zero elapsed cost.
The three audited source files match the immutable snapshot byte-for-byte.

Context renderer 29832280 completed with `PLOTS_COMPLETE` and
`RENDER_FINAL_COMPLETE`. `plots/component_comparison.png` now sets its upper
limit to 1.08 times the largest cumulative component bar. Visual inspection
confirms the full sedimentation bar is visible. Historical values remain
launch shares; the static census remains an upper bound, not component time.
Initial follow-up renderer 29832617 completed with
`FOLLOWUP_FIGURES_COMPLETE`, creating resolved-surface and calendar figures.

## Thin proposal B revision

Claude B + GLM B majority replaces the original month-start proposal; Codex
accepts B. Sixty windows now stagger day of month by
`1 + (11*k) % 28`, `k=12*(year-2015)+month-1`. The exact deterministic rule
has Codex YES; Claude/GLM VOTE-PENDING. Production-indexer output remains
240 ICs/pass and 960 maximum updates versus v9 7292 / 29168. This is
reduced-budget training, expected to undertrain relative to v9; unchanged
evaluation means the same yardstick, not preserved skill. Proposal only.
The production deck remains byte-unchanged. Stop-rule choices remain pending.

## Execution and detail votes

All measurements run through SLURM account bb1596 (GPU maps to bb1596_gpu).
Saturated compute scheduling held CPU jobs; only our pending checks/shapes
and renderer moved to shared, with 16 GB for preflights and unchanged science.
Historical MaxRSS was below 6 GB. This resource detail has Codex YES;
Claude/GLM VOTE-PENDING. Tests retained a 5-minute cap; shapes retained 30.
The first resource-update spelling `16G` was rejected by scontrol; numeric
16384 MiB succeeded, and no rejected request executed. Other jobs untouched.

Remaining GPU measurements and final handoff are pending. Full-fp64 math,
the seven leaf identities, multi-scene intersection, runtime launch counts,
component seconds and the primal mismatch remain UNVERIFIED here.
