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

Full-fp64 GPU math was not run. CPU fp64-policy shape preflight passed.
**Source-rationale retraction:** the earlier fp32-cast quote from
neural_gcm_spectral._spectral_state_loss_components belongs to a different
loss path and cannot justify skipping or certifying this probe's GPUfp64.
The active path is scale_build.multi_lead_loss:2272-2288 ->
losses.combined_loss_terms:867 -> carry_mse_terms/_carry_terms_per_level:680-712
plus surface_field_terms:716+. Carry scales/masks use float64. Physics precision
still needs an active-HLO audit; no full-fp64 impossibility is established.
Original one-GPU capacity failures led to the authorized one-ulp FWD fallback,
which ran on GPU, full original January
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

## Runtime capture and validation — T31 pair pending

One-GPU January FWD startup diagnostic completed in `29835883`: same full
grid/32 levels, two forecast/two adjoint steps, original six-hour target
retained only to differentiate the scalar. No skill, full-window, backward
increment or 16-GPU extrapolation. The 32-level VG later OOMed before its first warm result (74.61GiB allocation);
job29835883 FAILED1:0 after58m55s. No accepted32-level VGtrace exists.
The 16-level pair29838818 passed cache/shape checks but FAILED at53m57s:
VG compiled (40,327,471,480 temporary bytes), then warm primal was nonfinite.
The finite-value guard refused capture. No accepted16-level VGtrace or pair
verdict exists. Its valid FWD has4,398,478 kernel executions, warm18.571412456s,
captured27.941687154s; separate figures under plots/startup16. Analysis29838819
completed FWD native reconciliation then failed the missing-VG guard; renderer
29838821 was cancelled without execution. Do not combine sizes or censor failure.
The first 16-level shape gate correctly rejected four 32-entry residual-scale
profiles (losses.py:662); its GPU dependency never executed. The isolated
diagnostic deck now uses adjacent-pair arithmetic means for those four
profiles, with before/after JSON and deck hashes. These are runtime diagnostic
weights, not recalibrated physical normalization or a skill/equivalence claim.
CPU29838815 passed all original cache/fresh-record/shape guards (9m42s).
Its deck SHA is3c8f8963c4cb52fa7dee7d2ec04fe5d9d1a8fd580a0f1606c3a578dc20b4c159.
Twelve true 16-level records and identical-grid, byte-verified climatology live
in startup16_cache. Original shared cache and production deck remain unchanged.
Original32-level/T63 pair29840554 FAILED1:0 at59m19s: same74.61GiB
allocation at VGexecution. CPUshape29840552 had passed; it did not certify GPUfit. Source audit found the existing radiation g-point batching control:
scale_build.py:1278-1316, aimip_params.py:1759-1773 and
radiation/rrtmgp/rte/two_stream.py:289-307. v9 already selects batch8; diagnostic
batch2 bounds activation buffers while processing every g-point. Geometry,
loss profiles, cache, scene and physics selectors remain original; botharms
share the batch2 deck/hash. Accumulation grouping/reassociation and runtime
change, so no productionbatch8 component ranking or equivalence claim follows.
The batch2control did not address this measured peak. Post-hoc saved buffer
inspection found large arrays explicitly labeled _sedimentation_substepped;
no exclusive memory total is inferred. Do not retry an unrelated radiation
knob as a proven memory fix. Author missed the exposed controls before the
16-level attempt, and their relevance still required measurement. Preregistered
7338587f51 before jobs; budget1.25expected/2cappedGPUh. No guard is bypassed.
The next diagnostic reduces horizontal geometry to T31/48x96, retains original
32levels/normalizers/schemes/all115arrays/gpointbatch8, twoforecast/twoadjoint
steps. No finalizedT31climatology exists, so botharms explicitly use the
existing instantaneous ERA5 prescribed-flux path. It is not a productionv9
climatology fidelity/timing rescore. True T31fresh states are generated in an
isolated root; no resampled values are disguised under canonical cachetags.
CPUqueue remainedPriority/no ETA despite resource/partition changes, so three
ownedpending jobs were cancelled with0execution. Combined1GPU29844612 runs
CPUdata/cache/shape first, then GPUcapture, then CPUanalysis/rendering; budget
1.5expected/2.5cappedGPUh stated before submission and includes idleGPUduring
CPUwork. All gates retained, no otherjobsaltered. Runtimepair currently pending.
Separate HLO directories preserve both programs. CUDA-only Nsight 2025.6.3
avoids the rejected legacy Arrow payload overflow.

FWD raw report/SQLite/native CSV/summary are under `29835883/`. CPU parser
reconciles execution count and summed nanoseconds exactly with native Nsight;
planted count/time mismatches must reject. Mapping uses exact sanitized HLO
symbols and innermost model source; unknowns remain unknown. Compiler-generated
roots and their canonical deduplicated bodies can lack source metadata.
For those roots, unique explicit enclosing-while metadata supplies a labeled
fallback. Unknown or disagreeing callers withhold attribution; planted missing
parent/second unknown caller tests prove that. The dominant scatter loops
explicitly trace to grids/gaussian.py:272 (_synthesis_legendre_gemm). No caller
is guessed from a name or shape. Missing direct-source labels initially hid
this cost; old summaries are superseded, raw traces unchanged. Single-source fused labels can hide other components;
summed kernel time includes overlap and is not component wall time. Library
shares are name-identified only; one GPU cannot test inter-GPU communication.
Native reconciliation and missing-source control records accompany summaries.

| 32-level FWD, one warm captured call | Measurement |
| --- | ---: |
| Runtime GPU kernel executions | 4,894,596 |
| Summed kernel time (s) | 15.686417440 |
| Kernel interval union / span (s) | 15.684470203 / 35.859023563 |
| Top10 names / top10 individual invocations, kernel-time share | 68.7036% / 0.691968% |
| Median / p90 / p99 / maximum invocation (µs) | 2.112 / 2.816 / 23.776 / 20425.36 |
| Name-identified FFT / BLAS kernel-time share | 0.125913% / 0.228058% |
| Unprofiled warm / captured wall time (s) | 23.138977103 / 35.864380934 |

No communication-named kernels observed on oneGPU; this does not measure
multi-GPU communication. Top names represent repeated microkernels, not a few
long invocations. Capture overhead1.54996× blocks a quantitative unprofiled
launch-bound verdict from its43.74% busy/span alone. The16-GPU premise remains
unverified. Do not treat name-unclassified kernels as proven non-library work.

Corrected summed kernel source seconds: dycore/transforms 7.889127865,
CLUBB 2.004980353, ZM 1.732727268, MG2/other microphysics 1.569177032,
shared timestepping 1.376106056, shared tridiagonal 0.530122241,
radiation 0.257312718, sedimentation 0.143250546, loss/other 0.109921051,
BLAS 0.035774207, FFT 0.019751279, GWD 0.016466433,
unattributed 0.000980579, unmatched 0.000719812.
These are biased source-labeled kernel-duration sums, not exclusive component
wall times. Separate32-level figures and source TSV:
`plots/startup32/kernel_runtime_distribution.png`,
`plots/startup32/runtime_source_attribution.png`,
`plots/startup32/runtime_kernel_sources.tsv`. CPUrender29838535 completed;
visual inspection confirms legibility and data-driven bounds.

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

Latest checks `29838256`: **49 passed, 1 exact owner-held deselection**,
70.53s, completed0:0 with CPUcompletion marker. This covers corrected ZM
helpers, native reconciliation, guarded enclosing-loop source recovery and
matched-runtime-pair input validation. The subsequent figure title-only change
is checked by rendering; no additional science change.
Tests include synthetic missing/partial symbols, interval overlap, mismatched
counts/time, scene identity, baseline drift, nonfinite gradients and clipped
bars. Full production gate and whole-repository suite are not claimed passed.
Final figures/checksums, job audit and handoff 5 remain to be completed.
