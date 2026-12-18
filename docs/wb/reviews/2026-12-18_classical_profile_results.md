# Lead-5 profiling follow-up — HOLD, independent review pending

Runtime snapshot `7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8`;
instrument worktree `wt_wbclassical`. Claude + GLM HOLD from handoff 4 remains
in force. Preregistration: `2026-12-18_classical_profile_plan.md`.
Raw evidence and chronological execution ledger:
`/scratch/b/b381103/nrprof/profile5/` (`status.md`). All numbers below are
provisional pending independent review; no physics or production v9 changes,
training, parameter freezes, push or merge. Runtime work is still completing.

## Seven arrays: observed intersection, no freeze decision

Saved profile4 records had counts, not per-leaf gradient records. The new
full T63/32-level, 12-step forecast/six-step adjoint rescore uses January 1,
April 1 and July 1 2015 at 00 UTC, two A100-80 GPUs, same initialization and
explicit 90% allocator pool. Every scene has 115 finite gradient arrays,
108 nonzero. Exact-zero intersection, JAX zero-based flat index → leaf path:

| Index | Leaf path |
| ---: | --- |
| 65 | `.core.schemes.raw_values['atm.turb.CLUBBParams.C1c']` |
| 80 | `.core.schemes.raw_values['atm.turb.CLUBBParams.C7c']` |
| 108 | `.head.layers[0].weight` |
| 109 | `.head.layers[0].bias` |
| 110 | `.head.layers[1].weight` |
| 111 | `.head.layers[1].bias` |
| 114 | `.head.pos_embed` |

January: `29835104/vg_day0_rank0.json`. April/July:
`29835880/vg_rank0.json` (COMPLETED, 61m01s, both scene/final markers).
January's later cache failure does not invalidate its completed scene record.
The reconciler checks scene completeness, parameter/gradient leaf identities,
model/deck/program/grid/precision/device/hardware/pool and flags across retries.
Its planted missing/duplicate-scene and protocol/identity mismatches must fail.
`plots/gradient_intersection.json`, `gradient_leaves.tsv` and
`zero_gradient_intersection.png` retain the sets, all leaves and input hashes.

The five head/embedding zeros are expected at the actual initialization:
`packages/ml/legoesm/training/near_surface_head.py:75-77` zeros the final
layer's weight and bias. Earlier layers/embedding initially have zero output
derivatives. Its existing `probe_view` at :166 perturbs the last layer for
production reachability; the trainer uses it at :1777-1779. This profiling
rescore uses untouched initialization. No optimizer update or production
eight-step gradient gate was run; neither global inertness nor a freeze follows.
The two CLUBB coefficients remain owner decisions requiring further reachability
work. January primal 14.047541470416633 and one warm VG 188.514674365s are not
a controlled timing comparison with one-GPU FWD or historical 16-GPU programs.

## Loss mismatch: fallback control failed, cause unresolved

Full-fp64 GPU math was not run. CPU fp64-policy shape preflight passed, but
`packages/ml/legoesm/training/neural_gcm_spectral.py:2497,2527,2535` explicitly
casts forecast/weights to fp32. A policy-only pair cannot distinguish
reassociation from different equations at 1e-12 without changing runtime math.
The authorized one-ulp FWD fallback instead ran on GPU, full original January
program, same compiled executable, no profiler: baseline A, perturbed B,
return to the original unperturbed input arguments A.

| Scalar observation | Loss (dimensionless) |
| --- | ---: |
| Warm baseline A | 14.048301354804668 |
| One-ulp perturbed B | 14.046727901129447 |
| Returned baseline A | 14.040506440254688 |
| B minus first A | −0.0015734536752205486 |
| Returned A minus first A | −0.0077949145499793815 |

Job `29836428` completed (24m29s), all application/fallback markers inspected.
The registered strict baseline-return control **FAILED**; drift exceeds the
perturbation contrast. Input-only sensitivity and FWD/VG equivalence are
withheld. This return follows an intervening perturbed call; it does not
measure consecutive unperturbed-call variance. No input-buffer post-hash was
captured. Cause remains unmeasured; do not assign it to rounding, equations,
command buffers or mutation. `plots/loss_precision_discriminator.png` labels
the failed control and full-fp64 equivalence UNMEASURED.

Retraction in tool: legacy `29832625` mixed a profiled baseline with an
unprofiled perturbation. Its +0.0031949201834731156 contrast is withdrawn as
input-only sensitivity. Raw evidence remains; renderer excludes that protocol,
and the probe rejects capture plus perturbation. Its failed Nsight importer
also invalidates runtime counts from that report, regardless of scheduler exit.

## Static convection ablation and corrected source taxonomy

Matched one-GPU VG compiles: on `29832283/vg_compiled_rank0.json`, off
`29834576/off_compiled_rank0.json` (off is intentionally compile-only).
The A/B validator requires same January scene/hardware/deck/program/grid/
precision/flags and only the convection selector changed; factory's existing
explicit unfilled-family ablation route omits ten convection trainable arrays.
The on executable later OOMed; its completed HLO remains valid for static work.

| Static upper bound, kernel calls / loss execution | ZM on | Convection off |
| --- | ---: | ---: |
| Total | 35,849,227 | 30,373,738 |
| ZM labels, corrected v2 | 4,566,336 | 0 |
| Candidate arrays | 115 | 105 |

Total off-minus-on is −5,475,489; corrected ZM label change −4,566,336.
These are static bounds, not elapsed costs. Fusion, shared-code and tree
changes prevent treating the difference as exclusive ZM cost. Library and
communication thunks are outside these bounds. Machine values and validated
figure: `plots/convection_ablation.json`, `convection_static_ablation.png`.

**Taxonomy correction:** v1 omitted extracted helpers `_zm_dilute`/`_zm_cam6`,
which active `convection/zhang_mcfarlane.py:54,61` imports. Runtime inspection
found dilute entropy kernels falsely labeled loss/other. The classifier now
recognizes `convection/_zm_*`; planted aliases and an unrelated similarly
named module test the correction. v1's 279 directly labeled calls (and old
profile4's 567 narrow labels) are superseded as ZM totals, not evidence that
ZM is absent. Original JSONs retained as `*_census_v1.json`; corrected CPU
rescore `29838066` preserves both total counts exactly. Historical context
plots retain their original narrow taxonomy and cannot support ownership
rankings. No new runtime or physics code is inferred from this relabeling.

## Surface scheme and clipped sedimentation figure

Resolved setup `29832210/shape_setup_rank0.json` says constant bulk,
ERA5 prescribed surface fluxes and flux climatology active; COARE3 is not
selected. `scale_build.py:1123,1156,2672` resolves the selector, removes
prescribed-surface trainables and supplies climatology frames;
`neural_gcm_spectral.py:1407,1785` initializes/resets their override slots.
Audited sources match the immutable snapshot. Zero surface-attributed HLO
does not mean zero exchange or elapsed cost. Figure:
`plots/surface_resolved_configuration.png`.

`plots/component_comparison.png` now sets its upper bound from 1.08 times
the largest cumulative data bar. A planted dominant sedimentation bar proves
the limit must expand; visual inspection confirms no clipping. Historical
static values remain launch bounds, not component times.

## Thin proposal B: staggered reduced-budget training

Claude B + GLM B majority accepted; Codex accepts B. Proposal only:
60 windows in 2015–2019, day of month `1 + (11*k) % 28`,
`k=12*(year-2015)+month-1`. Exact deterministic rule: Codex YES,
Claude/GLM VOTE-PENDING. Production indexer still gives 240 ICs/pass,
960 maximum updates versus v9 7292 / 29168. Expected undertraining relative
to v9 is explicit. Evaluation stays the same yardstick, not a promise of
unchanged skill. No training or stop-rule installation. v9 byte-unchanged.
`plots/thin_staggered_calendar.png` and `thin_deck_proposal.png` show the
calendar and budget. Exact v9 naming-test exception A remains approved by
Claude/GLM/Codex: one test id only, visible deselection, v9 CI untouched.

## Runtime capture and validation — pending final VG

One-GPU January FWD startup diagnostic completed in `29835883`: same full
grid/32 levels, two forecast/two adjoint steps, original six-hour target
retained only to differentiate the scalar. No skill, full-window, backward
increment or 16-GPU extrapolation. VG is still running in the same allocation.
Separate HLO directories preserve both programs. CUDA-only Nsight 2025.6.3
avoids the rejected legacy Arrow payload overflow.

FWD raw report/SQLite/native CSV/summary are under `29835883/`. CPU parser
reconciles execution count and summed nanoseconds exactly with native Nsight;
planted count/time mismatches must reject. Mapping uses exact sanitized HLO
symbols and innermost model source; unknowns remain unknown. Compiler-generated
roots and their canonical deduplicated bodies can lack source metadata.
No caller is guessed. Single-source fused labels can hide other components;
summed kernel time includes overlap and is not component wall time. Library
shares are name-identified only; one GPU cannot test inter-GPU communication.
Native reconciliation and missing-source control records accompany summaries.

No 16-GPU >=10-call retime has been run: no decision in this follow-up relies
on the historical 5.5s delta, which remains unresolved. It is not isolated
backward cost. The reduced capture is the permitted lower-cost launch premise
test; its profiler overhead must be reported before interpreting busy/span.

## Resource failures, data isolation and verification

All measurement/analysis/plot/test compute uses SLURM account bb1596
(GPU mapping bb1596_gpu). Budgets stated before >1 GPU-hour submissions.
Only owned jobs touched; GPU scheduler polls every 10–15 minutes until terminal
status, with completion markers and collector errors checked independently.
Chronological logs preserve a brief 32s overlap caused by an `afterany`/CPU
timeout dependency race: only the owned startup job was cancelled; revised
dependencies waited for every live GPU predecessor. Do not claim perfect
sequential scheduling. Completed SLURM ids expire quickly; rejected expired-id
submissions created no jobs. Later CPU jobs were submitted after explicitly
reading completion markers instead of depending on expired ids.

One-GPU full VG `29832283` failed first execution allocating 74.52 GiB temp
(41m23s). Default-pool two-GPU VG `29834429` failed allocating 58.40 GiB on
GPU0 while GPU1 waited in a clique; only that failed/stuck allocation was
cancelled (53m46s). No gradient result comes from either. Queried physical
capacity 81920 MiB/device; pool size is distinct from physical capacity.
Explicit 90% pool then completed January and the remaining scenes; changes
in compiler memory budget/rematerialization forbid an isolated timing claim.
`plots/memory_capacity_diagnostics.png` records compiled buffer requirements.

January run `29835104` later stopped at unchanged April cache coverage guard.
CPU `29835879` generated 24 April/July records in isolated `seasonal_cache`,
passed fresh-record/coverage checks and shape preflight; finalized climatology
was copied with 1099 per-file matching checksums. Original shared cache is
unchanged; no tag alias or guard bypass. Opt-in training-only cache-builder
selection preserves ordinary validation inclusion and has stale/missing/
selection controls. Initial expanded checks timed out; dependents were
cancelled without execution. Replacement checks passed; no failed run is green.

Latest pre-runtime-correction checks `29836418`: 47 passed, 1 exact owner-held
deselection. New source/native-parser changes have a fresh CPU check pending.
Tests include synthetic missing/partial symbols, interval overlap, mismatched
counts/time, scene identity, baseline drift, nonfinite gradients and clipped
bars. Full production gate and whole-repository suite are not claimed passed.
Final figures/checksums, job audit and handoff 5 remain to be completed.
