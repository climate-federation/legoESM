# Lead-5 preregistration — HOLD follow-up

Owner authorized profiling only, SLURM account bb1596 (GPU partition maps to
bb1596_gpu). No training, freezing, push, merge, or changes to v9 or the
immutable runtime snapshot 7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8.
Read handoff 4 including Claude/GLM HOLD and profile4/status.md.
All results provisional pending their independent review in handoff 5.

Cheapest first: inventory saved records and profiler availability; annotate
surface resolver; repair plot limits and revise the proposal; CPU controls;
GPU gradient-scene pilot, runtime trace, precision discriminator; conditional
runtime attribution and 16-GPU repetitions only when justified by evidence.

## Registered measurements

1. Saved per-array gradient records, or minimal T63 VG rerun if absent:
   flat zero-based leaf index, keystr path, shape, dtype, finite/nonzero flags,
   maximum absolute gradient. Repeat January 1, April 1, July 1 2015 at 00 UTC
   (days 0/90/181), same initialization, 12-step forecast, six-step adjoint.
   Report exact-zero intersection and scene differences. Never infer globally
   inert parameters or freeze. Missing cache/data is a failure, not zeros.
2. One GPU, same program FWD/VG separately, one synchronized unprofiled warmup
   then exactly one warm CUDA-profiler capture per arm. nsys CUDA trace includes
   device kernels and runtime API launches; check trace has complete capture
   and expected boundaries. Report number of kernel executions (including
   library kernels), top-10 name-group share and top-10 individual invocation
   share, summed GPU kernel time, capture wall time, kernel duration distribution,
   FFT/BLAS/communication identifiable shares with unresolved names separate.
   Few-heavy-kernel discriminator: top-10 name groups >50% of summed kernel
   duration. This does not by itself prove a launch-latency bottleneck: report
   kernel busy time versus capture span and profiler overhead explicitly.
   Static HLO bounds are not runtime counts; no 16-GPU extrapolation.
   If necessary use a reduced-size diagnostic with explicit grid/step stamps.
3. GPU fp64 FWD/VG, same scene and inputs, smallest allocation that fits.
   Absolute primal discrepancy <=1e-12 supports rounding/fusion explanation;
   larger discrepancy rejects that explanation at this registered bar, subject
   to an actual full-fp64 audit (hardcoded fp32 islands must be disclosed).
   Failure to obtain a valid fp64 run triggers owner-authorized one-ulp FWD
   input sensitivity control. Do not silently relax the threshold.
4. Compile-only ZM on/off A/B, same settings except convection selection;
   compare total static HLO kernel upper bound and ZM-attributed bound.
   Nonzero total-count response with absent off-arm ZM metadata supports
   attribution visibility; no response or persistent ZM metadata refutes it.
   Disclose fusion/shared-solver shifts; never label this causal runtime cost.
   Surface: record resolved selector and actual prescribed-flux path first.
5. Conditional on few-heavy result: join kernel symbols to optimized-HLO
   instructions and source metadata, with ambiguous/unmatched weight explicit.
   Validate by name/coverage reconciliation and planted missing-source control.
   Single-source fused-kernel ownership biases shares; generic library/solver
   kernels retain separate ownership. Do not allocate unknown cost by guess.
6. Set component figure bounds from cumulative stacked values; preserve all
   components. Controls include a deliberately dominant sedimentation entry.
7. Thin proposal only: 60 windows with deterministic staggered day of month,
   240 ICs/pass, unchanged evaluation. Reduced-budget training is expected to
   undertrain relative to v9. It is not expected to preserve v9 evaluation
   skill. Preserve other approved proposal settings and production v9 bytes.

For every GPU job >1 GPU-hour, state expected and capped allocated GPU-hours
before submission, and why existing records/CPU cannot answer. One owned GPU
allocation at a time; leave others alone; poll owned SLURM jobs every 10–15
minutes until terminal status and inspect completion markers. CPU jobs may
run while own GPU job is active. Every result gets an Okabe-Ito figure with
units and SHA/date/n, raw provenance and tables; artifacts stay in profile5.

## Detail votes

Owner authorized execution now with author vote + VOTE-PENDING. Codex votes:
reuse T63/stage1/six-step setup when it fits one A100-80; Jan/Apr/Jul scenes;
one unprofiled warm call and one captured warm call; top-10 grouped and
individual shares; >50% grouped heavy criterion; deterministic proposal days
`1 + ((12*year_index + month_index)*11) % 28` (all months valid, broad days);
data-derived figure upper limit = 1.08 times largest cumulative bar.
All new detail choices: Claude/GLM VOTE-PENDING, no majority invented.
Thin revision B itself already has Claude B + GLM B majority; author accepts B.
Exact test deselect A has Claude A + GLM A + Codex A; retain visible exception
and the unchanged v9 CI test. Other review findings stay open until measured.

Precision diagnostic implementation: use the existing fp32 persistent-state
store under its original fp32 policy/sigma and unchanged fresh-record gate,
then upcast validated input and parameter arrays to fp64; build the model
under fp64 policy and explicitly disable the radiation fp32 optimization.
No cache tag aliasing, writes, guard bypass or v9 edit. Report fp32 islands
from optimized HLO before interpreting primal agreement. Codex YES;
Claude/GLM VOTE-PENDING. Input hashes must agree across the two fp64 arms.
Compile-only convection off uses the factory's existing explicit
`allow_unfilled_families=True` ablation route, never a production escape.
The off parameter tree legitimately omits convection trainables; report that
and fusion shifts with the total/static-ZM count changes. Codex YES;
Claude/GLM VOTE-PENDING. No runtime cost is inferred from this ablation.

Precision-source rationale — **RETRACTED**: the original citation of
`neural_gcm_spectral.py::_spectral_state_loss_components` was a different loss
path, not the active carry-based objective in this probe. It does not prove
that GPUfp64 is impossible or the active objective forcedfp32. See the later
retraction and live results report for the actual call chain. Full-fp64 GPU
math remains unmeasured; the authorized ULP fallback's return control failed.
No mathematical-equivalence verdict follows, and the 1e-12 bar is unchanged.

## Measured one-GPU capacity failure and next allocations

29832283 compiled the full T63/six-step VG but failed before its first result:
74.52 GiB temporary allocation exhausted memory. No nsys report, gradients or
runtime counts were produced. Compiled memory/HLO artifacts remain useful for
the static on/off comparison. Actual failed allocation: 41m23s, one GPU.
Do not treat this failure as a numerical-zero result.

Next full-gradient run retains T63, 12 forecast steps, six adjoint steps,
Jan/Apr/Jul scenes and all 115 candidate arrays; two GPUs on one node,
expected 2.5 GPU-hours / capped 4 (two x 2h), after the current FWD job.
Existing records have no per-leaf gradient values; CPU cannot supply the
requested GPU result. Codex YES; Claude/GLM VOTE-PENDING for resource detail.

For one-GPU runtime capture, retain full grid, scene and 12-step forecast;
reduce only the adjoint to two steps (one radiation interval). Separate
FWD/VG processes both receive the same two-step setting. This is the owner's
authorized reduced-size diagnostic, not a rescore of the original six-step
VG or a measurement of the 16-GPU delta. Expected 1.25 GPU-hours / capped 2
for the pair in one allocation. It cannot answer the full-window zero-leaf
question. Codex YES; Claude/GLM VOTE-PENDING for exact reduced diagnostic.
No additional one-GPU full-size allocator gamble; retain measured failure.

Further measured collector failure: the full FWD CUDA range started/ended,
but nsys import reported `TargetProfilingFailed`, Arrow payload list capacity
overflow (2,147,483,646 elements). The resulting report is not accepted for
runtime counts or shares. Application completion/control values are separate.
Cancel only our still-pending trace-pair job 29834430 and replace it with a
two-forecast-step/two-adjoint-step startup trace (full T63 grid). Keep the
original ERA5 target for differentiating a scalar of the same program in both
arms; explicitly label the shortened forecast/target horizon mismatch and
withhold skill/loss-equivalence/full-window claims. Collect CUDA only, dropping
unneeded NVTX payload. Same budget: 1.25 expected / 2 capped GPU-hours, one GPU.
Full two-GPU gradient scenes remain 12 forecast/six adjoint steps. Codex YES;
Claude/GLM VOTE-PENDING for exact reduced diagnostic. Save unprofiled warm loss
and timing before invoking the collector, so another import failure does not
erase completed application evidence.

## Two-GPU allocator failure (measured) — resource-only retry

29834429 compiled full T63/six-step VG but GPU0 failed to allocate a 58.40 GiB
temp buffer; GPU1 stayed in a two-participant clique rendezvous. No gradient
result. Querying only that allocation through srun showed physical capacities
81920 MiB each, usage 9005 MiB on GPU0 and 61657 MiB on GPU1. Temp bytes
62,705,614,336; arguments 183,411,160; outputs 1,230,208. The requested temp
plus measured GPU0 setup footprint fits physical memory, but the default pool
cannot supply it. Do not spend the remaining allocation on the failed clique.
Cancel only this failed owned allocation; preserve all compile/log evidence.

Retry the same full three-scene/two-GPU measurement with explicitly stamped
`XLA_CLIENT_MEM_FRACTION=0.9`, preallocation still false. Read installed
jaxlib/xla_client.py option handling; unset its deprecated alias to avoid
conflicting settings. GPU0 setup plus temp is below the 72 GiB pool and
80 GiB physical capacity. No model/scheme/dtype/window/cache change. This
changes the compiler memory budget and may change rematerialization; report
that bias, never call it an isolated performance comparison to the failed
default-pool compile. Expected 2.5 / capped 4 allocated GPU-hours, stated
before submission. Existing/CPU records still cannot provide gradient values.
Codex YES; Claude/GLM VOTE-PENDING. Hold only our pending off job while
replacing its dependency, then release it; startup trace remains after off.

## Seasonal cache coverage failure — prepare before more GPU work

29835104 successfully scored January, then the unchanged cache guard refused
April: all 12 needed ERA5 times missing. Do not bypass the guard or freeze.
Preserve January and rerun only April/July after CPU cache preparation/checks.
Use an isolated `profile5/seasonal_cache` root, leaving the shared original
store untouched. Copy the already-finalized flux climatology byte-for-byte
with file checksums; build fresh state records with the same snapshot's
existing `wb_state_record`, geometry, fp32 record format and tag generation.
No cache tag aliasing/renaming, scheme/source/precision change or shared-store
extension. Runtime root override is explicit and stamped; all original loader
fresh-record/coverage gates remain active.

Extend the existing cache builder with opt-in `--training-only` so this
diagnostic prepares only the requested April/July windows and all their
original leads, not an unrequested validation deck. Default still includes
validation; planted index-control shows an actual validation time disappears
only under explicit opt-in. Build/check on CPU, then abstract GPU-program
shape/data preflight on CPU before submitting remaining full-gradient scenes.
Codex YES; Claude/GLM VOTE-PENDING for isolated root and exact preparation.

## ULP protocol correction before final reporting

The first full FWD record's baseline loss came from its captured call, while
the perturbation was unprofiled. Its 0.0031949201834731156 difference is not
accepted as an input-only causal contrast. The renderer must stop labeling
legacy records as validated input sensitivity. Do not edit the raw record.
Run the same full one-GPU January FWD without nsys/capture: unprofiled warm
baseline, one-ulp IC perturbation, then identical unperturbed baseline again.
Report baseline repeat drift and withhold input-only interpretation if it is
nonzero; no invented tolerance. The probe refuses simultaneous capture and
ULP flags. Planted baseline-drift/nonfinite controls must fire. New clean
control expected0.4/capped1 GPU-hour, before startup trace, after remaining
scenes. Codex YES; Claude/GLM VOTE-PENDING. This does not resolve full-fp64
math: the authorized fallback remains separate from objective equivalence.

Runtime audit amendment (2026-12-18 06:10 UTC; before corrected rescore):
source mapping v1 omitted extracted ZM helpers. Active zhang_mcfarlane.py:54,61
imports _zm_cam6/_zm_dilute; classify convection/_zm_* as ZM. Preserve v1
artifacts; regenerate v2 static and runtime labels. Total counts must remain
identical or REFUTE this label-only correction. Exact Nsight native CSV
execution and nanosecond totals must match the SQLite parser or reject its
summary; planted count and time mismatches must fail. Compiler-generated
roots with no source stay unattributed: inspection of their fused bodies and
canonical deduplicated instructions did not recover model source. No inferred
caller assignment. Codex YES; Claude/GLM VOTE-PENDING.

Follow-on source recovery amendment (06:16 UTC, before rescore): unknown FWD
roots input_reduce_fusion.57/loop_add_fusion.263 are in while_body.80.sunk.clone;
its explicit while.4870 callsite carries stack_frame_id23669. Likewise
loop_dynamic_update_slice_fusion.293 is in while_body.86.sunk.clone; parent
while.4872 has stack_frame_id23130. Recover only unique explicit enclosing
while-body/condition metadata, labeled as such. Any unknown or differing caller
must retain unknown; no shape-based or name-prefix guess. Check planted second
unknown caller and removed parent metadata. Counts/durations must stay unchanged.
Codex YES; Claude/GLM VOTE-PENDING. This does not claim exclusive component
wall time or introduce source recovery into historical static bounds.

Capacity fallback preregistration (06:18 UTC, current VG still compiling):
rematerializer reports74.46GiB temp for32-level startup, above default pool.
If execution fails, repeat BOTH warm/captured arms on1GPU with16 sigma levels,
same96x192 grid/T63, schemes, January00UTC and2forecast/2adjoint steps. Build
fresh16-level ERA5 records in isolated startup16_cache; finalized climatology
is identical-grid and copied with byte checks. No cache alias, guard bypass,
production edit or combining the32-level FWD with16-level VG. Prepare CPU cache
now to avoid idle time if needed; GPU retry only after current owned allocation
is terminal and cache/shape gates pass. Same counts/distribution/source outputs,
exact native count/ns reconciliation and guarded caller-source controls.
New pair expected1.25/capped2GPU-hours; any further failure must remain explicit.
Codex YES; Claude/GLM VOTE-PENDING. This16-level program is runtime diagnosis,
not full32-level fidelity, gradient reachability or16-GPU timing evidence.

16-level loss-scale correction preregistration (06:48 UTC): CPU shape guard
rejected32-entry T/u/v/q residual-scale vectors against16levels
(losses.py:662); no GPUexecuted. In isolated diagnostic deck only, replace
four positive32-entry profiles by adjacent-pair arithmetic means, yielding16
entries each. Both arms use the identical resulting deck/hash and retained
fresh16-level records; original deck and failed shape evidence stay intact.
These are runtime-diagnostic weights, not recalibrated physical normalization
or a skill/loss-equivalence claim. Reject any other profile length/nonfinite/
nonpositive value. Re-run fresh-record/shape guard before GPUrelease; same
1.25expected/2cappedGPUh budget. CodexYES; Claude/GLM VOTE-PENDING.

32-level memory-control retry preregistration (committed08:04:55 UTC):16-levelVGcompiled
with37.56GiB temp but warm loss wasnonfinite, so captureguard rejectedit.
Do not use it as valid VGtiming or bypass finite checks. Existing source exposes
a preferable memory control:scale_build.py:1278-1316 passes radiation g-point
batch size into the classical factory; aimip_params.py:1759-1773 documents
bounded block activations; rte/two_stream.py:289-307 executes all g-points in
those blocks. v9 already uses8 (not the library default16). Retry original
T63/32levels, original32-entry loss profiles/cache/scene, two forecast/twoadjoint
steps, g-pointbatch2 in BOTH FWD/VG. Keep segment_rematfalse. CPUshape/freshguard
first,1GPU after priorGPUterminalverified. Expected1.25/capped2GPU-hours stated
before submission. This modifies radiation accumulation grouping/memory and
may reassociate floating math; it is a diagnostic program, not productionv9
component ranking or fp64equivalence. Require finite warm/captured losses and
gradients, nativecount/ns reconciliation, sameinputpair validation. Preserve
allfailed/superseded evidence. CodexYES; Claude/GLM VOTE-PENDING. Author missed
this exposed control before the less suitable16-level attempt; no modelsource
fix or scheme substitution is authorized or implied.

Conditional horizontal reduction (09:31 UTC, before new cache/run): batch2
compile warning retains the same74.46GiB, refuting radiation g-point batching
as a fix for this peak. Post-hoc inspection of the saved29835883 memory/buffer
reports shows large f64[32,8,18432,32] arrays explicitly labeled
_sedimentation_substepped (not a preregistered exclusive memory attribution).
Do not treat radiation column chunking as a fix for an unmeasured owner.
Prepare T31/48x96, original32levels/32-entry normalizers, January00UTC, same
schemes/all115arrays, originalgpointbatch8 and twoforecast/twoadjoint steps.
No finalized T31 flux climatology exists in the original root. Use the existing
instantaneous ERA5 prescribed-flux path (era5_flux_climatology:false,
era5_surface_fluxes:true), NOT resampled data masquerading as a canonical
climatology. This forcing-path change is diagnostic and blocks extrapolation
to v9's climatology timing/fidelity; both arms must share it and inputhashes.
Generate genuine fresh T31 states in isolated startupT31_cache, no cachealiases,
production edits or guard bypass. CPUdata/fresh-record/shape first, no new GPU
until current owned allocation is terminal and outcome read. Conditional GPU
pair would be1.25expected/2cappedGPUh (restate before submission). Require finite
warm/capturedloss/gradients and exact native reconciliation; preserve failures.
CodexYES; Claude/GLM VOTE-PENDING. If current pair succeeds, do not launch an
unnecessary fallback. No sedimentation solver, loop limit or physics coefficient
is changed to make the program fit.

Queue/resource amendment (10:29 UTC): ownedCPUpreparation/analysis remain
PENDINGPriority with no predictedstart aftershared/compute/backfill changes.
No otherjobs may be changed. Replace pending ownedCPUchain by one1GPUallocation
that first runs the exact T31data/fresh-record/shape script withJAX_PLATFORMS=cpu,
then matched GPUFWD/VG, then nativeCPUanalysis/rendering. Expected1.5/capped2.5
GPU-hours stated before submission; includes idleGPUduring CPUpreparation,
compilation, traceexport and plotting. Cancel only replaced ownedpendingjobs,
verify terminal state, preserve rawfailed evidence. Both finite/source/native/
inputidentity gates unchanged. Analyze oldbatch2FWD separately as an archived
partial record; never manufacture its missingVG. CodexYES; Claude/GLM VOTE-PENDING.

Retraction of precision-source rationale (11:12 UTC): active probe loss_fn calls
scale_build.multi_lead_loss:2272-2288 -> losses.combined_loss_terms:867 ->
carry_mse_terms/_carry_terms_per_level:680-712 plus surface_field_terms:716+.
The earlier neural_gcm_spectral._spectral_state_loss_components fp32-cast
citation is a DIFFERENT/dead loss path for this probe. Withdraw it as a reason
to skip/certify GPUfp64. Carry-loss scales/masks explicitly usefloat64; physics
precision would need an active-HLO audit. No GPUfull-fp64 result was measured;
original one-GPU capacity failures led to the authorizedULP fallback, whose
strict baseline-return control failed. That fallback cannot distinguish
reassociation from different math. Do not claim full-fp64 impossible or the
active objective forcedfp32 from the withdrawn quote. This correction is in
the live report/tool wording, not just this commit message. CodexHOLD;
Claude/GLM VOTE-PENDING. No bar relaxation or new physics change.

Short-arm scheduling amendment (11:35 UTC, before replacement jobs): GPUstill
PENDINGPriority, CPU29844817 completedallgates. Split FWD/VG into sequential
1GPUrequests capped30/60min (total<=1.5GPUh, no higher budget). Reuse completed
CPUpreflight only after verifying its deck/probe hashes, model/grid/scene/status
and planted wrong-hash/model controls. Each GPUarm still performs unchanged
fresh-record loading and finite warm/captured loss/gradient gates. No cached
abstract result replaces those checks. Different physicalcards/nodes may be
used; same A100-80 hardware type, source flags, pool, code and exact parameter+
scene digest required before comparison. This adds hardware-clock/cross-job
noise bias; no unprofiled performance delta claim. Rawrecords retainjobids.
Join evidence by explicit symlinks, never cache aliases or rewritten records;
CUPTInative reconciliation and source attribution/figures follow afterbotharms.
Cancel only replaced ownedpendingcombinedjob. CodexYES; Claude/GLM VOTE-PENDING.

Collector control amendment before pending split arms run: searchedexisting
scriptsforTargetProfilingFailed/collector-gate/dropped-eventhandling; none.
Save per-arm collectorstdout/stderr, enforce pipefail plus known importer/
Arrowcapacity/dropped-event rejection and nonemptyreport before wrapperprints
completion. Planted successful-message and knownfailure/drop messages prove
this gatecanfail; unknownwarnings stillrequireloginspection. This corrects
legacyfalsecomplete behavior, not mathematicaloutputs or Nsightcaptureflags.
CodexYES; Claude/GLM VOTE-PENDING. Nativecounts/time/sourcecontrols remain.
