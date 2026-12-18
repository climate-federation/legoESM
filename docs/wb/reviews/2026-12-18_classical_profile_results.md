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

## First GPU measurements and collector rejection

One-GPU full VG 29832283 compiled, then failed at its first execution with
`RESOURCE_EXHAUSTED`: requested 74.52 GiB temporary allocation. Compiled
memory analysis: temp 80,016,307,832 bytes; arguments 327,918,040 bytes;
outputs 1,230,208 bytes. No gradients or trace were produced. Allocation
elapsed 41m23s (0.689722 GPU-hours); this failure is not a zero-gradient result.
Its valid optimized HLO gives a **static** upper bound 35,849,227 kernel calls
(CPU census 29834436, completion marker present). It is the one-GPU on arm
for the pending compile-only convection A/B, not a runtime measurement.

One-GPU full FWD 29832625 completed with application scene/final markers and
`PROFILE_FOLLOWUP_COMPLETE fwd` despite an nsys importer failure. January 1,
2015 00 UTC, unchanged full T63/12-step forecast, six-step setting, same
initial parameter/sample SHA as the failed one-GPU VG:
`db457719a39106f50ebfc9ed8591104a84aff992e28ee085261f9108f72134b9`.

| Application measurement | Result |
| --- | ---: |
| First call (s) | 152.730045707 |
| One unprofiled warm call (s) | 150.149694157 |
| Captured call, instrumented (s) | 244.060744989 |
| Unperturbed primal loss | 14.051291605451894 |
| One-ulp IC-perturbed loss | 14.054486525635367 |
| Legacy mixed-protocol contrast (not input-only) | 0.0031949201834731156 |

The perturbation moves every floating IC entry one representable value toward
positive infinity in its own dtype; targets and forcing stay unchanged. This
first record mixes a captured baseline and an unprofiled perturbation, so it
is **not accepted as an input-only sensitivity**. The renderer no longer labels
legacy records as valid sensitivity, and the probe refuses that flag pairing.
Different GPU layouts also cannot
be silently treated as a controlled primal-equivalence pair. The unchanged
loss source has explicit fp32 forecast/weight casts even under fp64 policy;
a policy-only result cannot establish full-fp64 arithmetic. The owner-approved
fallback is being rerun fully unprofiled with an identical baseline repeat;
baseline drift will withhold causal input attribution. Full equivalence remains
unmeasured, regardless of the legacy mixed-protocol contrast.

The CUDA range started/ended, but nsys reported `TargetProfilingFailed` and
an Arrow payload-list capacity overflow. Raw .qdstrm/.nsys-rep remain in the
job directory; **no runtime count or share from that report is accepted**.
Scheduler exit 0 does not override the collector's explicit failure.
Allocated time 34m51s = 0.580833 GPU-hours. A replacement matched one-GPU pair
uses only two forecast/two adjoint steps, full grid, CUDA-only collection;
the original target is retained solely to differentiate a runtime scalar.
That startup trace carries no six-hour skill/full-window/equivalence claim.
Only our pending replaced trace job 29834430 was cancelled; all other jobs
were left alone. The full three-scene gradient run remains 12/six steps on
two GPUs; no leaves are removed or frozen.

Two-GPU default-pool 29834429 also reached compilation but GPU0 failed to
allocate a 58.40 GiB temp buffer; GPU1 stayed in a clique rendezvous waiting
for it. Temp 62,705,614,336 bytes, arguments 183,411,160 bytes, outputs
1,230,208 bytes. Querying only that allocation through srun showed 81920 MiB
physical memory on each GPU, with 9005 MiB used on GPU0 and 61657 MiB on GPU1.
Only this failed/stuck allocation was cancelled, terminal elapsed 53m46s.
No gradient or timing verdict comes from it. Its compiler artifact is retained.

The replacement full two-GPU run explicitly sets the installed allocator's
`XLA_CLIENT_MEM_FRACTION=0.9`, removes the deprecated alias, and retains
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Runtime sidecar 29835104 confirms it.
Measured setup footprint plus required temp fits this pool and the physical
devices; execution is still required to establish fit. Pool selection changes
the compiler memory budget and may change rematerialization, so no isolated
performance comparison to the failed default-pool compilation is made.
Resource choice: Codex YES; Claude/GLM VOTE-PENDING. Budget before submission:
2.5 expected / 4 capped GPU-hours, two GPUs for at most two hours. Only our
off-job dependency was held/relinked/released to preserve sequential allocations.

## Named-gradient intersection across January, April and July

January is in `29835104/vg_day0_rank0.json`; April/July are in the completed
`29835880/vg_rank0.json` (61m01s, both scene/final markers).
Each scene has all 115 gradient arrays finite and 108 nonzero. The January parameter/sample
fingerprint exactly matches the one-GPU FWD and compiled one-GPU VG. The
flat indices refer to JAX's zero-based parameter leaf order, verified against
the gradient treedef and path sequence by the committed probe:

| Flat index | Exactly-zero leaf in all three scenes (observed intersection) |
| ---: | --- |
| 65 | `.core.schemes.raw_values['atm.turb.CLUBBParams.C1c']` |
| 80 | `.core.schemes.raw_values['atm.turb.CLUBBParams.C7c']` |
| 108 | `.head.layers[0].weight` |
| 109 | `.head.layers[0].bias` |
| 110 | `.head.layers[1].weight` |
| 111 | `.head.layers[1].bias` |
| 114 | `.head.pos_embed` |

Five are head/embedding arrays, not physical coefficients. The unchanged
`near_surface_head.py:75` constructor sets the last layer's weight and bias
to zero, so its initial output has zero derivatives with respect to the
earlier head layers and embedding. `:166` already supplies a perturbed
`probe_view` for production reachability assessment; this profiling run uses
the actual untouched initialization instead. No extra perturbation, optimizer
update, gate pass or freeze is implied. The source matches the immutable
snapshot byte-for-byte. The same seven arrays are zero in all three scenes;
this establishes an observed intersection, not global inertness. No leaf is
removed or frozen. The production eight-step gradient gate has not run.

January primal 14.047541470416633; one warm two-GPU VG call 188.514674365 s.
These are not a controlled comparison with the one-GPU FWD or old 16-GPU
program difference. CPU reconciliation `29836889` verified matching model,
deck, full forecast/adjoint/grid/dtype, device/hardware/pool and leaf identities;
its planted controls refuse missing/duplicate scenes or protocol/identity
mismatches. `plots/gradient_intersection.json` records per-scene zero sets,
intersection and source-file hashes; the PNG shows the exact named cells and
the TSV retains every leaf. Historical profile4 stored counts, not identities; the table
is a new rescore, not retroactively recovered historical gradient values.

## Seasonal data preparation and static convection control

The first explicit-pool run's unchanged coverage guard stopped after January
because April lacked all 12 needed cache times. It did not lose the completed
January measurement. CPU job 29835879 prepared/checks 24 April/July analysis
records in an isolated `profile5/seasonal_cache`, copied the finalized flux
climatology with 1099 per-file checksums, and passed the original fresh-record
gate/abstract trace (`SEASONAL_CACHE_READY`, 34m26s). The original shared cache
was not extended or overwritten; the same correctly generated state tag
`286b25288d823bca` describes real fresh records, not an alias. The opt-in
cache-builder training-only flag retains all requested training leads and
preserves default validation inclusion for ordinary callers. Its selection,
stale-record, missing-time and immutable-time controls passed. Initial
expanded checks timed out; their dependents were cancelled without execution.
A subsequent full check run passed, as recorded below; no failed summary is
reported as a pass.

The compile-only off arm 29834576 completed with its own markers in 37m25s.
CPU census 29836064 and validated renderer 29836148 completed. The A/B uses
one-GPU compiled programs and validates matching scene/hardware/deck/dtype/
grid/timestep/forecast/adjoint/flags, with only the convection selector changed.
It is not the historical 16-GPU census.

| Static upper-bound measurement | ZM on | Convection off | Off minus on |
| --- | ---: | ---: | ---: |
| Total kernel calls / loss execution | 35,849,227 | 30,373,738 | −5,475,489 |
| Directly ZM-labeled calls | 279 | 0 | −279 |
| Candidate arrays | 115 | 105 | −10 |

Metadata visibility responds to the actual ablation. The much larger total
change includes fusion, shared-code and parameter-tree changes; it does not
price ZM or validate a component runtime ranking. Library/communication thunks
remain outside these static bounds. `plots/convection_ablation.json` and
`convection_static_ablation.png` expose the distinction; runtime seconds are
not inferred from these counts.

Remaining clean FWD/runtime measurements and final handoff are pending. Full-fp64 math,
runtime launch counts,
component seconds and the primal mismatch remain UNVERIFIED here.

## Clean unprofiled loss control — baseline return failed

Job 29836428 ran the full original January FWD without nsys or CUDA capture,
then the one-ulp perturbed IC, then the original unperturbed input arguments
again, using the same compiled executable throughout. The committed helper
reports finite values and exposes baseline drift rather than assigning it to
the input perturbation:

| Scalar loss observation | Value |
| --- | ---: |
| Unprofiled warm baseline A | 14.048301354804668 |
| One-ulp perturbed B | 14.046727901129447 |
| Return to unperturbed arguments A | 14.040506440254688 |
| B minus first A | −0.0015734536752205486 |
| Returned A minus first A | −0.0077949145499793815 |

The registered strict baseline-return control **FAILED**. The baseline drift
is larger than the perturbation contrast, so isolated input sensitivity is
not established. This return follows an intervening perturbed call; it is not
a measurement of consecutive unperturbed-call variance. No input-buffer
post-hash was captured, and the cause is unmeasured. Do not assign it to
rounding, different equations, command-buffer behavior or mutation without
a discriminating measurement. The original between-arm loss difference is
still not an objective-equivalence test. Full-fp64 GPU math remains unmeasured;
the authorized fallback exposed a failed repeatability control instead.

The renderer accepts sensitivity records only with the explicit unprofiled
protocol stamp, plots the baseline return drift, and labels the failed control.
It no longer labels the legacy profiled-baseline contrast as valid input-only
sensitivity. Targeted checks after this correction: 47 passed, 1 exact
owner-held deselection (29836418, 118.85s). Startup capture remains pending.
