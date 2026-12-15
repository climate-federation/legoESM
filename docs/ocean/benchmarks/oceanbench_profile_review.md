# Profile detail votes — 2026-12-15

All choices below PENDING-VOTE: Codex votes yes; Claude/GLM review after report,
as requested by the lead brief. No claim of completed external review.

1. Reuse trainer loss with an opt-in OWB_PROFILE early exit; no optimizer update.
2. One day, one seed-0 sample; two warm repetitions; six-day x16 scaling estimated.
3. Label VG-minus-forward as backward increment, not isolated backward time.
4. Use JAX trace + executable memory analysis, not a new physics implementation.
5. FP32 comparison only as user decision; no adopted precision change.
6. Plot measured savings upper bounds; unknown levers excluded from numeric ranking.

ASKED: user brief authorizes profiling jobs, local commits and report; bans
training, pushes and production-default changes.

Claude initial review: YES 1,3,4,5; 2 conditional on second rollout length;
NO 6 until MAE measured. Disposition: add 2-day point, actual epoch MAE and
representative initialized-Adam checkpoint timing, compiled HLO dtype evidence,
output dtype controls, derive launch denominator and reject ambiguous traces.
These measurement additions are PENDING-VOTE (Codex YES).

FP32 job 29752719 refuted the input-only cast: scan carry kept fp64 geometry
while returning fp32. Codex pick PENDING-VOTE: rebuild the entire probe model
through run_omip's existing fp32 precision policy, gated by OWB_PROFILE only;
then verify no f64 operations and float32 loss/gradient outputs. The production
precision remains fp64. No extrapolation from the failed arm.

PENDING-VOTE: measure batch capacity using the existing WB data-parallel helper's
single-device vmap branch on two identical replicas; no optimizer updates.
This tests fit directly rather than extrapolating allocator peaks. It cannot
establish trajectory equivalence to sequential Adam. Codex YES.

FP32 construction job 29752795 hit the unchanged strict ORAS5 grid-identity gate
(float32 latitude conversion). No gate relaxation. Superseding PENDING-VOTE pick:
keep the entire setup and grid validation fp64, cast ALL scan-carry state fields
(including static geometry/masks) before profiling, then disable x64 only while
tracing/executing the probe and verify no f64 HLO. This isolates rollout precision
and preserves the validated geometry inputs. Codex YES; construction-in-fp32 pick
withdrawn and no longer selected by the tool.

Second-pass votes: Claude YES 1-5, conditional YES 6 after per-day scaling fix;
GLM YES 1-4,6,batch; precision YES in principle, blocker based on closure-dtype
prediction. Discriminating measurement: captured-fp64-constant analytic test
passed on CPU job 29752798; full ocean compiled HLO still required. GLM's claim
that timed(None) raises is tested directly (JAX supports empty pytrees).
Plotter now emits a batch capacity summary instead of requiring a scalar forward
record, and scales by actual rollout days. Matched fp64/fp32 windows enforced.
Production compile ceiling excludes the probe-only forward executable.

PENDING-VOTE: Chrome export contains exactly 1,000,057 total events and apparent
VG idle disagrees with device utilization. Use the existing raw XPlane protobuf
artifact, read with Google's protobuf runtime and the published OpenXLA schema,
rather than treating the capped JSON as complete. Nonzero synthetic protobuf
control verifies timestamp alignment, launch count and an idle gap. Codex YES.

Actual precision measurement: outputs f32, but forward/gradient HLO retain
15/966 f64 type mentions. Therefore this is a float32-state/mixed-HLO rollout,
NOT a clean all-fp32 benchmark. The pure-FP32 labeling gate remains zero f64.
The report/figure may display its measured speed with that explicit mixed label,
and with INVALID GRADIENTS: loss changes 0.0745%, but multiple gradients change
orders of magnitude/sign. No adoption. Codex YES; labeling PENDING-VOTE.
GLM B1 ocean closure concern was confirmed in the compiled HLO; its analytic-test
prediction was refuted by job 29752798. No claim that all closure constants were
converted. Further precision partitioning remains a user design decision.

Final Claude vote: YES 1–5, capacity/raw-XPlane/mixed labels; item 6 conditional.
Dispositions for the two blockers:
1. Remove the invalid-gradient precision arm from ranked savings entirely. Its
   runtime difference remains in the precision comparison as a rejected probe,
   not a claimed training saving; no pure arithmetic attribution (solver work
   may differ). Codex YES, adopting Claude's conservative disposition.
2. Chrome-only idle is now UNKNOWN; multiple XPlanes are rejected. Only exactly
   one full raw XPlane permits an idle statistic. Synthetic missing-XPlane and
   truncated-export controls cover both paths. Codex YES.
GLM final review approved all six main detail choices, no blockers; advisory
static mixed-label and multi-XPlane cases were also addressed. No user design,
precision or training-schedule change has been adopted.

## Final status — COMPLETE

All measurement/implementation details selected for this profile are VOTED:
Codex YES; Claude YES on all six choices in profile_claude_closeout.md and
APPROVE on the corrected fixture in profile_claude_test_closeout.md; GLM YES on
all six in profile_glm_closeout.md and APPROVE in profile_glm_test_closeout.md.
Final CPU job 29753193: 16 passed. Final figure job 29753088: completed.

| Selected detail | Codex | Claude | GLM | Status |
|---|---|---|---|---|
| Reuse trainer loss, opt-in exit, no updates | YES | YES | YES | VOTED |
| One day plus two-day scaling check, fixed date | YES | YES | YES | VOTED |
| Backward increment, not isolated adjoint | YES | YES | YES | VOTED |
| Trace/executable memory, actual MAE/checkpoint timing | YES | YES | YES | VOTED |
| Lower-precision comparison only; reject invalid gradients | YES | YES | YES | VOTED |
| Ceilings/estimates, no stacking, no invalid-run savings bar | YES | YES | YES | VOTED |
| Capacity via existing WB helper, no optimizer updates | YES | YES | YES | VOTED |
| Raw protobuf trace; unknown idle on incomplete/missing data | YES | YES | YES | VOTED |
| Nonzero/planted controls, including fixed final fixture | YES | APPROVE | APPROVE | VOTED |

ASKED: scope/jobs/local commits/report/no training/no production-default changes,
as explicitly authorized in brief_profile.md. No push.
PENDING-VOTE / USER DECISION: future adoption of changed precision, sample update
sequence, diagnostic cadence, rematerialization/solver policy. None adopted.
Historical PENDING-VOTE entries above are resolved by the final table or explicitly
withdrawn (input-only cast and whole-setup-fp32 construction). No UNASKED choices.

Additional review dispositions:
- Claude's final test nits require no code change: the plotter never interprets
  the word 'capped' in a filename, only the matching file format. Precision arms
  are deliberately never an eligible savings bar in this profile, regardless of
  dtype count or a numerical acceptance tolerance; there is no hidden gradient
  acceptance gate. The evidence table carries the actual errors.
- D2H solver-loop-exit attribution remains unconfirmed; only transfer counts and
  durations are claimed. Kernel/host scheduling has a labeled post-hoc ceiling.
- Unsupported-backend memory_analysis=None, empty raw planes and multidimensional
  future parameter layouts are outside this A100, eight-scalar-parameter probe.
  Current devices, shapes and executable memory were measured; no portability
  claim is made. Ambiguous multi-file raw traces are explicitly rejected.
- Pool high-water at the allocator limit does not certify six-day batch fit or
  batch-4 capacity. Only executed one-day batch-2 FIT is claimed.
- The two-day job's startup and imported-profiler Git stamps differ; both are
  retained in the report. Physics sources were unchanged across every arm.


## Round 2 — 2026-12-15: complete and independently approved

This section supersedes the earlier one-day batch saving and short-rollout
budget estimates. The active report is `oceanbench_profile_report.md`.

| Original Claude finding | Final disposition |
|---|---|
| Missing startup gate | Include 2590 s/job, including cold gradient compile. Rank fewer samples and first-gradient reuse as unimplemented candidates. |
| Approximately 16-minute epoch gap | Actual six-day gradient is 150.4888 s; the trainer runs five full MAE rollouts per sample. Their measured cost is 69.4972 s/sample. Gradient, actual MAE and MAE compile/5 explain 59.6766 of 59.86 min/epoch; retain +11.00 s unattributed. |
| Missing final D20 cost | Include 536 s/job diagnostic window and 20 s shutdown. Disclose checkpoint/I/O boundary uncertainty. |
| Ranked chart missing costs | Regenerate both charts with explicit per-job/per-epoch denominators, gate, MAE, compile, signed unattributed cost and batch OOM annotation. |
| Six-day batch fit untested | Job 29759406 fails its first synchronized execution requesting 44.61 GiB. Withdraw the 0.230 GPU-h estimate and prevent legacy short-window extrapolations from printing it again. |

Measurement jobs 29759405 (24m08s, complete) and 29759406 (8m27s, OOM) both
started and imported the probe at 06ee9d8442. They prepare all 16 original
samples, preserve pooled normalizers, and select epoch 30/sample 7/date
2005-10-02 with the original resumed parameters. All eight gradients are finite
and nonzero; repeated losses/gradients are bit-identical. No optimizer updates
on ocean data were performed. Historical source and log verify the post-gate
metadata anchor, no initial MAE and one MAE table per epoch.

CPU checks: 57 passed in job 29759690; nine final plotting controls passed in
29760010. Controls cover exact Adam/EMA/state identity with logging on/off,
actual five-call order, negative residual preservation, planted missing MAE,
both sides of the pre-registered attribution test, OOM exclusion and an
attractive short-window batch saving that must remain absent. Earlier trace,
precision and finite-difference controls are retained.

Claude and GLM independently APPROVE the full diff and report, then APPROVE
CLOSURE based on artifact receipts. All five methodological detail votes are
YES from Codex, Claude and GLM. Their runtime conditions were verified. The
first Claude closure transport produced unexecuted tool-call text rather than
a verdict; it was discarded, and the explicit receipt-only retry was counted.
No reviewer claimed direct filesystem access in that receipt-only assessment.

The queued CPU rendering job 29759719 was cancelled before allocation. The
identical command and CPU backend completed in seven seconds as job 29760887
on one allocated A100, capped at two minutes. This rendering-only fallback
received Codex YES, Claude YES and GLM YES. Slurm confirms both states. It adds
0.00194 allocated GPU-h and performs no model computation.

Artifact verification confirms both PNG headers/dimensions and SHA-256 values;
generated estimates exactly match the reviewed budget, including five epochs,
3591.6 s/epoch, +11.00186 s residual, 889.43025 s duplicated MAE, CONFIRM verdict,
OOM status, no batch/precision saving and 21470 s total job windows. Figure
paths and digests are recorded in the report. Runtime artifacts remain outside
Git as required.

Non-blocking findings were dispositioned explicitly: clarify the omit-MAE
value as a warm-execution ceiling; defer the unused legacy six-day format's
missing FIT guard until its next touch (the active real6 path requires FIT);
refute the claimed missing no-Batch assertion with the exact key-set assertion
at `tests/plot/test_plot_ocean_wb_profile.py:107`; and verify the normalizer,
thickness digest and scalar timing receipts. Units are already explicit on
the ranking axis and report table.

PENDING-VOTE: adopting fewer gate samples, gate-gradient reuse or MAE output
reuse. USER DECISION: precision policy, averaged-gradient training, diagnostic
cadence and rematerialization/solver design. None adopted. UNASKED choices:
none. No training launch, production-default change, solver change, push or PR.

Detailed handoff receipts: `profile_r2_claude_final_review.md`,
`profile_r2_glm_final_review.md`, `profile_r2_claude_closure_retry.md`,
`profile_r2_glm_closure.md`, `profile_r2_figure_verification.json`,
`profile_r2_review_dispositions.md`, and `review_requests_profile.md` under
`/scratch/b/b381103/oceanwb/handoff/`.

## Round 3 — requested duplicate MAE fix

ASKED: shared MAE fix, two six-day sample paired Slurm job <=1GPU-h, counting
regression, before/after figure, local commits/report; no push/training/default
change. A gate opt-in, B MAE helper, C paired measurement: Codex YES, GLM YES,
Claude YES. Receipts in handoff/profile_r3_{glm,claude}_choices.md. Adopt Claude's
old-vs-old determinism condition (Codex/Claude YES majority); no default move.
Opt-in example: oceanbench_profile_gate_optin.args. No scientific calculation
changed by MAE scheduling. Gate mode explicitly reduces adjoint date coverage.
Preimplementation searches across production, scripts and tests found the sole
shared MAE table and historical profile_real6; extend existing profile/plot
scripts and direct tests. Branch already ocean/oceanbench-profile, energy head
ef21fbb011 is ancestor; no merge needed. Worktree list receipt in handoff.

# Round-3 review dispositions — 2026-12-15

Choices A/B/C: YES Codex / GLM / Claude, receipts profile_r3_{glm,claude}_choices.md.
A bare16->1 rejected (Codex NO / Claude NO); majority counterproposal implemented
opt-in --gate-grad-samples1, default0 unchanged all-date gradients. Forward-only
remaining dates check finite daily T/S/u/v/eta and aggregate loss, NOT gradients.
Single-date inert rejection is conservative. Additional forward compile unmeasured;
no net gate speedup or equivalent coverage claimed. Example .args committed.

Initial exact-diff reviews:
- Codex independent agent APPROVE0656ecaac7, APPROVE followup through7cbd5e5869.
- GLM NOT APPROVED due _cache_size API allegation. REFUTED by actual pinned-JAX
  CPU65passed, real jitted paired lane/cache assertion; prior round2 also uses it.
  No speculative replacement or new stub pretending API compatibility adopted.
- Claude A1 missing loss-closure context: full actual loss_fn/truncate/run_day/
  forward_check supplied, plus AST test executes actual closures with JIT/AD,
  both TBPTT0/2, planted forcing change must disagree. CPU66passed. CLEARED.
- Claude C1 possible JSON failure: REFUTED by actual field_std returning float;
  ep0 Python/JSONint, selected.tolist Pythonints, timing marks Pythonfloat.
- GLM as_text/params.raw verification: actual TrainableOceanParams.raw confirmed;
  CPU real compiled object tested; actual CUDA receipt pending. No unsupported-
  backend silent fallback added to registered CUDA lane.

Followup receipts profile_r3_{glm,claude}_followup_review.md:
GLM APPROVE no blockers; Claude APPROVE conditional on new CPU receipt (66passed,
29772546) and final CUDA CONFIRM (pending). No author self-review counted.

Nonblocking findings:
- Aggregation ordering: improve stub lane to1e16,1,-1e16 across samples and
  preserve call-order assertion. Actual historical helper substitution makes
  the actual counting test fail: CPU29772508, repeated29772546. No source revert.
- Compile caption: AOT compile reported separately, no once/process guarantee;
  stable warmed jit wrapper/cache is evidence for old/new same executable.
- Boundary metadata: grad_count==samplecount labelled all_gradients even when
  explicit flagN; remaining-forward count0. Default values unchanged.
- Timing event semantics labelled layout=one_call_per_sample; no field-grouping
  epoch_mae consumers found in repository scripts/tests. Historical real6 lane
  retained to reproduce round2 measurements; current production uses helper.
- Extra-key concern REFUTED: actual O.field_mae loops only O.FIELDS; five keys.
- Per-epoch multiplicity verified actual on_epoch one mae_table call. Heldout
  separate eval invocation uses same table for initial/trained. Its other seven
  rollouts -> three restructure remains deferred; no new rollout fusion.
- Clean-tree checks present in every Slurm wrapper at start/submission.
- Cache-growth gate: add planted real-jit wrapper counter increase; instrument
  must emit INCONCLUSIVE_RECOMPILE and raise. CPU12passed29772583.
- Statistical startup sample concern: initial built samples deterministic;
  statistical samples only constructed later by samples_for after startup gate.
- Independent Codex followup APPROVE includes new planted cache-growth test.

All verification and figure/report closure conditions must be checked before
claiming completion. Physics/solver/state budgets untouched by diagnostic-only
MAE scheduling; no new ocean loss/gradient or conserved-total comparison claimed.

Runtime conditions discharged:
- CUDA29772495 CONFIRM; cache1->1,60finite raw arrays,15arrays/pass×6leads,
  old/new/baseline dtype/shape/bytes all identical. Pinned CUDA as_text succeeded.
- Original normalizers match run5; indices7/4, dates2005-10-02/1999-09-25.
- Wall ABBA140.299264517/28.044159304/28.047197086/140.238170587s.
 16-sample estimate1122.149740416->224.365425560s, saving0.2493845319GPUh.
- CPU plot verification29772591 checks60arrays/digests/arithmetic and PNG;
  axis label clipped in first image, rendering-only wrap0383920e43, rerender
  job29773170 with existing plot tests. Final figure digest updated in receipt.
No actual ocean opt-in gate run or net gate-saving claim. No new conserved-total
or loss/gradient comparison; no physics/solver/optimizer arithmetic touched.

Final Claude and GLM reviews: APPROVE CLOSURE, no blockers. Fixture/label votes
YES from both. CPU29773170 elapsed14s (initial draft7s corrected from sacct),
10plot tests passed, final figure hash7256325ab77ae97529b13afb51ee612e0242c2bd1961d39d17a0d76abe66f616.
Raw params list is exactly equal to round2real6; canonical JSON vector hash
c9609fadff792cb496159dc2debbe7b7a07eaded62eeeb9fd9a45575ae7275ca. Report clarifies same run4-history vector used at run5 startup,
and title/report date versus sample dates. No code change from final review.
Final docs-only commit recorded below after commit. All ASKED/VOTED choices
closed; pending gradient reuse is a separate unimplemented lever.

Current round3 state supersedes earlier pending MAE/gate entries.
ASKED MAE fix and paired measurement: COMPLETE.
VOTED A/B/C CodexYES/ClaudeYES/GLMYES; fixture/labelYES both reviewers.
PENDING-VOTE only gradient reuse (unimplemented). USER DECISION remains
production defaults/cadence/precision/averaged Adam/solver. UNASKED none.
No training/push/default change. Final report/figure dual closure APPROVED.
