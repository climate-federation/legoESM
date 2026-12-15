# OceanBench physics-arm compute profile — round 2

Date: 2026-12-15. All five Claude round-2 findings addressed. No optimization
adopted. Retain fp64 and sequential Adam. The leading candidate that is expected
to preserve numbers is reusing repeated MAE rollout outputs: **0.2471 estimated
GPU-h/epoch**. It is not implemented or certified as an optimized trainer.
**WITHDRAWN: 0.230 GPU-h/epoch batch saving**; batch 2 fails the real six-day
memory test under the tested preparation and allocator policy.

## Scope and reproducibility

This measures the actual deterministic trainer loss and MAE, 180 × 360 C-grid,
L75, KPP, bulk forcing, 1800 s timestep, eight raw trainable parameters,
JAX 0.10.0, one A100-80. Statistical energy-score training is excluded.
No training launch, optimizer updates on ocean data, production-default change,
solver change, push or PR. This is a compute profile, not a NEMO-fidelity claim.

Round-2 probes prepared all 16 original run-5 samples and their pooled loss
normalizers, resumed the same run-4 history parameters, then selected epoch 30's
first shuffled sample: index 7, **2005-10-02**. Normalizer values match run 5's
log exactly, and generated layer thickness files are byte-identical. No reduced
sample set or short-rollout extrapolation is used for the current cost model.
The two probe jobs both started and imported the instrument at **06ee9d8442**;
later commits change plotting/reporting only. The profile returns before the
ordinary gate and optimizer path. The historical run-5 source is **a573bfd48c74**.

Pre-registration: `docs/ocean/benchmarks/oceanbench_profile_prereg.md`, committed
before submission. Confirm duplicated-MAE majority attribution only if
16 × (five-call MAE − single-call MAE) > 480 s/epoch; otherwise refute it.
Measured **889.43 s/epoch: CONFIRM**. The pre-registered test is against the prior
approximately 16-minute gap; it is not a new tolerance for model numbers.

## Complete run-5 job budget

Source: job **29701913**, its preserved log and artifact mtimes under
`/work/bb1596/b309178/diffESM/ocean_wb/train/run5_s5_6d`.
The following clock times are Europe/Brussels (UTC+1).

| Window | Seconds/job | GPU-h/job | Boundary/evidence |
|---|---:|---:|---|
| Setup and pre-gate work | 366 | 0.1017 | Start 18:46:00 to inferred gate start; includes all preparation, not just initial model setup |
| Startup finite/nonzero-gradient gate, including gradient compile | 2590 | 0.7194 | Rounded GATE PASSED elapsed; all 16 full six-day gradients |
| Five epoch window | 17958 | 4.9883 | run_meta 19:35:16 to last history/checkpoint 00:34:34 |
| Final diagnostic window | 536 | 0.1489 | Last history/checkpoint to d20_diagnostic.npz 00:43:30 |
| Shutdown | 20 | 0.0056 | D20 artifact to Slurm end 00:43:50 |
| Entire allocated one-GPU job | 21470 | 5.9639 | 5 h 57 min 50 s |

The epoch window averages **3591.6 s = 59.86 min/epoch**, not 44 minutes.
The gate costs 12.1% of the entire allocated job (14.4% relative to the epoch
window). Its 2590 s includes cold gradient compilation; do not add that compile
again to the job budget. This production gate checks finite gradients on all
samples and nonzero access across samples; it does **not** run finite differences.
The earlier probe-only AD/FD sweep must not be confused with this cost.

Source verification: run_meta is written once after GATE PASSED and before
epochs. Run 5 has exactly 30 MAE epoch lines (5 epochs × 6 leads), with no initial
MAE table. The D20 MAE line is separate. History is appended just before each
checkpoint save; therefore the final diagnostic window includes the final
checkpoint tail, diagnostic compilation, rollouts, isotherm calculation and I/O.
These are historical windows at one-second timestamp resolution, not separately
synchronized kernel measurements. Profile outputs use separate job directories
and never write into run 5.

## Real six-day measurement and reconciliation

Job **29759405** measures the trainer's actual functions at the original sample
and parameters, without updates. Compilation is separated from synchronized
execution. Two warm repetitions are used for each reported median.

| Six-day component | Seconds | Evidence |
|---|---:|---|
| Geometry/input I/O, all-sample setup | 41.613 | Setup marker |
| Model setup | 21.120 | Setup marker |
| All 16 samples/forcing/normalizers | 258.572 | Once before profiling, not per epoch |
| Gradient compilation | 174.381 | lower().compile(), including lowering |
| First loss + gradient execution | 151.817 | Synchronized |
| Warm loss + gradient | 150.489 | Warm runs 150.6573 and 150.3202 s |
| MAE compilation | 304.111 | Slow constant-folding alarms captured |
| One warm MAE rollout (returns all fields) | 13.908 | All five field outputs |
| Actual five-call MAE pattern | 69.497 | Warm runs 69.5056 and 69.4888 s |

The loss is **0.14925662545586155**. All eight gradients are finite and nonzero.
The cold and both warm gradient results are **bit-identical**; all eight raw
gradient values also match the original run-5 first-step log. Repeated single
MAE outputs are bit-identical. This tests fixed sample/parameters/executable
repeatability; it does not certify an implemented gradient cache or optimized
MAE table. The five-call outputs were timed, not separately compared bitwise
against a rewritten table. No six-day FD sweep was performed.

The original and current `mae_table` both iterate over fields outside samples:
for every field, they call `lead_mae` on every sample. Each call already returns
all five fields after a full rollout. Thus every epoch executes **80 MAE
rollouts**, with **64 duplicate rollouts**. This call pattern was preserved in
the probe and production code; no deduplication optimization is hidden here.

| Epoch reconciliation | Minutes/epoch |
|---|---:|
| 16 × measured six-day gradient | 40.1303 |
| 16 × measured actual five-call MAE | 18.5326 |
| One cold MAE compile / five epochs | 1.0137 |
| Signed unattributed residual | 0.1834 |
| Observed run-5 average | 59.8600 |

The residual is **+11.00 s/epoch**, not a saving. It may contain optimizer/EMA,
logging, checkpoint/host work, sample/parameter/hardware variability and boundary
uncertainty; none is assigned a measured share. This is one actual six-day
sample scaled over 16 samples, **not a measured optimized epoch or a new training
run**. The fit to run 5 does not establish every sample takes the same time.
The four duplicated MAE passes account for **14.82 min/epoch** and explain the
majority of the previously unexplained gap. The gradient itself remains close
to the earlier short-rollout estimate; no nonlinear rematerialization penalty
is needed to reconcile this sample's compute budget.

`OWB_WALL_TIMING` adds opt-in synchronized per-sample timestamps in the trainer
for the startup gate, gradient, Adam, parameter update, EMA and each MAE call.
Rows contain start/end Unix nanoseconds, elapsed seconds, epoch/sample/field
metadata where applicable. When disabled, values and ordinary log behavior are
unchanged. Actual optimizer-phase times remain unmeasured on ocean data because
training was not launched. No persistent compilation cache-hit deployment was
measured.

## Six-day memory and batch verdict

Scalar six-day gradient executable temporary allocation: **25.351 GB**.
Cumulative JAX live peak: **33.674 GB**; pool high-water **51.546 GB**;
allocator limit **63.820 GB**. GB means 10^9 bytes. These are distinct from the
nominal device capacity; the cumulative peak includes setup/gradient/MAE and
cannot be attributed to MAE alone. Existing nested checkpointing is unchanged:
checkpointed step scan inside a day, checkpointed day scan inside the loss.

Job **29759406** used the existing WB `data_parallel_value_and_grad` helper on
two identical replicas of the same six-day sample and parameters, after the
same 16-sample preparation. Compilation completed, but its **first synchronized
execution failed** with RESOURCE_EXHAUSTED requesting **44.61 GiB
(47,904,822,528 bytes)**. **FIT: NO.** No batch warm time, loss/gradient comparison,
or six-day training saving is available. That allocation request is not a peak
memory measurement. This is failure under the tested preparation/allocator
policy, not proof that every possible memory layout fails on an A100-80.

Both jobs requested exactly one GPU and forced the CUDA backend. The existing
helper's one-device branch uses vmap and mean reduction, with no MPI/pmap
communication. Source: `packages/ml/legoesm/training/data_parallel.py:562`.
The one-day 44.493 GB-live FIT remains historical capacity evidence only; it
cannot support six-day savings. The plotting tool now withholds short-rollout
batch extrapolations even in its legacy path and labels the actual six-day OOM.
Changing to averaged-gradient Adam would remain a USER DECISION even if a future
capacity policy fits. Batch 4 is unmeasured.

## Ranked levers (conditional; no optimization adopted)

All epoch estimates use a **16 six-day sample denominator**, scaled from the
one measured sample. Startup savings are
per-job costs divided by **five epochs**, explicitly shown below. Savings and
ceilings overlap and must not be added. None certifies complete training
trajectory equivalence or conserved-total equivalence for a proposed physics
change; no physics change was made.

| Lever | Measured or estimated GPU-h/epoch saved | Changes numbers? | Evidence | Risk |
|---|---:|---|---|---|
| Reuse all-field MAE outputs instead of recomputing four times | **0.2471 estimated** | Expected none if output/aggregation order retained; not certified | 16 × (69.4972 − 13.9078) / 3600 | No implementation; pair-check all diagnostic values before adoption |
| Omit/decrease epoch MAE cadence (warm execution) | **0.3089 ceiling** | Changes diagnostic output/cadence | Actual five-call cost ×16 | USER DECISION; overlaps MAE reuse |
| Gate on fewer samples (16 → 1 candidate) | **0.1254 estimated**, or **0.6270/job** | No arithmetic change; changes validation coverage | 15 × 150.4888 s; sample 7 alone has all eight finite/nonzero gradients | PENDING-VOTE; finite-gradient checks on other samples would be lost; not implemented |
| Reuse first training sample's gate gradient | **0.00836 estimated**, or **0.04180/job** | Expected none only for identical sample, parameters and executable | Three fixed-argument calls bit-identical; actual first sample/order reproduced | PENDING-VOTE; invalid after parameter/sample change or post-gate checkpoint restore; not implemented |
| Persistent compilation reuse | **0.02658 ceiling**, or **0.13291/job** | Expected none with identical cached executable | (174.381 + 304.111) / 3600 / 5 | No cache-hit deployment; overlaps gate compile |
| Batch 2 on one GPU | **WITHHELD: six-day OOM** | Yes: averaged gradient changes sequential Adam updates | Job 29759406 failed first execution | No available saving under tested policy; USER DECISION even if later fit |
| Unattributed epoch cost | **+0.00306 cost, not saving** | Not applicable | Observed minus measured/scaled components; 11.00 s/epoch | Cause unassigned; grey hatched bar |
| Launch scheduling, static caches, remat/solver changes | **Unmeasured eligible saving** | Depends on implementation | One-day trace and source audit below | No solver/default change; budgets and all loss/gradients must be checked |
| Float32-state / mixed-HLO probe | **Rejected; no eligible saving** | Yes, large gradient changes/sign reversals | Retained one-day comparison below | Do not use for equivalent training |

## Retained one-day trace evidence

The full raw XPlane artifact has no collection warnings. The Chrome JSON export
contained 1,000,057 total events and omitted most backward activity; its apparent
88.8% backward idle was **invalid and is withdrawn**. The report uses the raw
protobuf and a tested reader of the published [OpenXLA XPlane schema](https://raw.githubusercontent.com/openxla/xla/main/third_party/tsl/tsl/profiler/protobuf/xplane.proto).
OpenXLA explicitly [caps trace-viewer exports](https://raw.githubusercontent.com/openxla/xla/main/xla/tsl/profiler/convert/xplane_to_trace_events.cc).

| Full one-day trace window | Forward | Loss + gradients |
|---|---:|---:|
| Profiled window [s] | 2.4421 | 26.5184 |
| GPU kernel launches | 154,984 | 720,405 |
| Kernel launches/model step | 3,228.8 | 15,008.4 |
| GPU stream gap fraction | 14.32% | 7.45% |
| H2D transfers, count / seconds | 10 / 0.01409 | 10 / 0.01424 |
| D2H transfers, count / seconds | 5,838 / 0.01177 | 25,064 / 0.05008 |
| D2D transfers, count / seconds | 41,952 / 0.17239 | 169,977 / 0.58405 |

Gap fraction uses the union of GPU-stream intervals inside synchronized host
annotations, not sampled utilization or occupancy. Profiling adds overhead;
use the unprofiled warm timings for throughput. Kernel counts exclude named
Memcpy transfers, while `memcpy32_post` remains a kernel. No recompilation was
observed across same-signature repeats (one forward and one gradient cache
entry); this is not a cross-date or curriculum-shape retracing survey.

Top gradient kernels by cumulative time in this trace:

| Kernel | Launches | Sum GPU time [s] |
|---|---:|---:|
| loop_divide_multiply_fusion_15 | 48 | 2.9351 |
| input_add_divide_multiply_negate_reduce_fusion | 48 | 2.3150 |
| input_add_divide_multiply_reduce_fusion | 48 | 0.9285 |
| loop_divide_fusion_93 | 48 | 0.6320 |
| input_multiply_reduce_fusion_14 | 48 | 0.5557 |

These are compiler kernel names, not an attribution to a specific physical
scheme. The largest forward arithmetic kernels were two transpose fusions
(0.1015 and 0.0757 s over 48 launches each). Full ranked event names are in the
XPlane summary. A solver change is not justified by these names alone.


## Precision result: retain fp64 for training

Retained comparison: one-day jobs 29752831 and 29752653, sample 2014-04-07
at initial parameters, separate from the resumed six-day sample above.

The lower-precision rollout uses float32 carried state, loss and gradient outputs,
with the SAME fp64-validated setup and grid. It is **not clean all-fp32**:
forward HLO retains 15 f64 type mentions, gradient HLO 966 (including geometry
constants and loop-carried values). Counts are type occurrences, not operation
counts or FLOP shares. Saved HLO is the evidence; output dtype alone is insufficient.

Warm combined time is 9.3081 s versus 25.0620 s, a 2.69× speedup for this mixed
arm. Forward is 1.4601 s versus 2.1916 s. The loss is 0.1641114801 versus
0.1642338875, a −0.0745% change. This small loss change hides unusable gradients:

| Raw parameter gradient | fp64 | Reduced-precision arm | Absolute relative error |
|---|---:|---:|---:|
| A_h | 0.018140111 | 0.11841837 | 5.52798 |
| B_h | 7.3923862e-08 | 1.4754498e-07 | 0.995905 |
| C_smag_lap | 2.6317425e-05 | 8.376289e-05 | 2.18279 |
| K_h | -1.7102912e-05 | -0.7996574 | 46754.6 |
| A_v | 0.00011624169 | 1.0172273 | 8749.97 |
| K_v | 2.5749243e-05 | -1.0908655 | 42366 |
| bottom_drag_r | -4.0367671e-05 | 0.00010578202 | 3.62046 |
| bottom_drag_bg_velocity | 7.5187694e-05 | 6.1905303e-05 | 0.176656 |

K_v and bottom-drag-r gradients reverse sign. A_v, K_v and K_h absolute relative gradient errors
are approximately 8,750–46,755. The measured lower-precision
path is unsuitable for an equivalent training trajectory. Its lower runtime
is **a rejected-run measurement, not an available training saving**. Solver
iteration work may also differ; this does not isolate a pure arithmetic speedup.
No precision change is adopted.

This whole-rollout probe establishes that the current fp64 gradient path cannot
be replaced by this reduced-precision path. It does not isolate a minimum dtype
for every physical operator or prove which kernel causes the divergence. Any
mixed policy retaining selected solver/EOS/reduction work in fp64 needs a new
paired loss/gradient and budget study; no such design choice is taken here.


## Parallelism and caching

The trainer applies Adam after each individual sample. Averaging gradients from
parallel samples changes the update sequence, even if raw gradient roundoff is
tiny. Independent held-out samples can be sharded to reduce wall time; ideal
GPU-hours are unchanged and duplicated startup/communication can add GPU-hours.
The existing WB helper was reused rather than building another parallel loop.

Static masks, face walls and model step caches are already created once per
process. Samples, targets and forcing arrays are built once per curriculum
stage, not each epoch. Targets/weights remain host arrays; IC/forcing arrays are
device arrays. Bulk fluxes depend on evolving SST, and EOS depends on changing
T/S/pressure; caching their results would change physics. No extra EOS table or
mask/forcing optimization was adopted. Sharing held-out rollouts between final
fields, losses and MAE remains an unmeasured opportunity; it is outside this
six-day epoch ranking.

## Evidence, figures and checks

Active figures (Okabe-Ito colors; run, date, sample count and units in titles/axes):

- [Wall-time job/epoch budget](/scratch/b/b381103/oceanwb/handoff/profile_figures/r2/wall_split.png)
- [Conditional lever ranking](/scratch/b/b381103/oceanwb/handoff/profile_figures/r2/ranked_levers.png)
- [Machine-readable arithmetic](/scratch/b/b381103/oceanwb/handoff/profile_figures/r2/estimates.json)

The wall chart separates per-job windows from the six-day measured/scaled epoch
budget. The lever chart explicitly normalizes startup costs over five epochs,
includes gate, MAE, compile and signed unattributed cost, and annotates batch OOM
without inventing a zero-valued savings bar. Figure artifacts exist and their arithmetic matches the reviewed report exactly;
PNG headers/dimensions and SHA-256 digests are recorded in
`profile_r2_figure_verification.json`. Earlier figures/estimates under
29752762 are historical and superseded. Precision remains excluded from savings.

Raw artifacts: `/work/bb1596/b309178/diffESM/ocean_wb/profile/<job>/`.
Round 2 uses `real6.json`; batch retains its unmodified partial record plus the
explicit failure log. The six-day jobs omit FD sweeps and device tracing, as
pre-registered, to stay within their 55-minute caps. Earlier one/two-day probes
passed all 32 FD comparisons; they are not new six-day FD evidence.

| Job | Purpose | Result |
|---|---|---|
| 29759405 | Real six-day scalar gradient + five-call MAE, all 16 prepared samples | COMPLETE; no updates |
| 29759406 | Six-day batch-2 capacity | OOM on first synchronized execution |
| 29759407 | Initial round-2 CPU controls | 18 passed |
| 29759690 | Profiling, plotting and trainer controls | 57 passed, one intentional analytic dtype warning |
| 29760010 | Final legacy-withholding and plotting controls | 9 passed |
| 29760887 | Regenerate final figures with CPU backend on an A100 allocation | COMPLETE, 7 s |
| 29752653 | Retained one-day fp64 trace and FD evidence | Completed |
| 29752762 | Retained two-day fp64/MAE/checkpoint evidence | Completed |
| 29752811 | Historical one-day batch-2 evidence | Short-window FIT only; saving withdrawn |
| 29752831 | Retained reduced-precision comparison | Invalid gradients; saving rejected |

The queued CPU rendering job 29759719 was cancelled before execution. The
identical rendering command ran as job 29760887 with the CPU backend, one A100
allocation and a two-minute cap, finishing in seven seconds (0.00194 allocated
GPU-h). No model compute was run in that render job.

All GPU probes used sbatch, one GPU, <=55-minute limits and clean-tree preflight;
no gate or allocator policy was relaxed. Round-2 scalar took approximately
24 minutes and batch failed after approximately 8.5 minutes. Reviewer caches
were moved outside the checkout; no purge restoration was required.

Controls include nonzero analytic gradients, planted wrong gradients rejected
by FD, five-call MAE call-count/order, bitwise Adam/EMA/optimizer-state identity
with logging off/on, signed over-prediction preserved, a planted missing-MAE-call
budget change, both sides of the pre-registered attribution rule, failed batch
excluded from savings, faster short-window batch extrapolation withheld,
overlapping GPU streams/idle gap, raw XPlane timestamp alignment, and capped
exports withheld. No numerical/solver change was shipped, so no new conserved-
total comparison is claimed. Claude and GLM approved the full report/diff content; their figure-closure
conditions have been checked against the generated artifacts. Final independent
report/diff reviews are recorded
in `profile_r2_claude_final_review.md` and `profile_r2_glm_final_review.md`.

## Choices and local commits

ASKED: the user's brief/review authorize profiling, pure diagnostic logging,
six-day scalar/batch probes, local commits and report/figure updates; forbid
training, production defaults and push. All respected.

VOTED: the five round-2 detail choices in `profile_r2_choices.txt` received
Codex YES, GLM YES and Claude YES (Claude's runtime conditions were verified:
correct sample/normalizers, post-gate metadata anchor, no initial MAE and one-GPU
helper branch). Exact votes and dispositions are in `review_requests_profile.md`
and `profile_r2_review_dispositions.md`. Final report reviews approved content independently of plan votes. Both reviewers approved closure after receipt verification. The rendering
fallback also received Codex YES, Claude YES and GLM YES; no scientific
computation changed. Closure receipts are `profile_r2_claude_closure_retry.md`
and `profile_r2_glm_closure.md`.

PENDING-VOTE: adopting fewer gate samples, gate-gradient reuse or MAE output reuse.
USER DECISION: changed diagnostic cadence, averaged-gradient training, precision
policy or remat/solver design. None adopted. UNASKED implementation choices: none.

Branch: `ocean/oceanbench-profile`, base `ef21fbb011`. Round-2 implementation:

- `11bbdfd133` synchronized trainer phases and real-six-day probe/preregistration
- `06ee9d8442` job windows, conditional levers, bitwise Adam/EMA timing control
- `99196168f1` attribution verdict and paired batch-delta reporting
- `ee21df3041` explicit six-day OOM annotation and exclusion
- `62e485d8b3` legacy short-window batch-saving withholding and control

Earlier instrument/report history is retained through `aab6ea5c8d`; the report,
preregistration and review register are committed under `docs/ocean/benchmarks/`.
Final documentation commit is identifiable by this report's revision in Git.
No push or PR.

Artifact SHA-256:

- `29759405/real6.json`: `0288d6509a6fad926aff2ed755d1040b01f579c3416343e8ae36f57bc92a9e42`
- `29759406/real6.json`: `bda4464d72a28e93a7a0124e9e5fa6948e8ce510080978334203584a4f18c1ed`

Figure artifact digests:

- `wall_split.png`: `74c9a5c273ee05ac4b983e357b9cce6dc5c2a081a6f3dd09c1b010f7c721482b`
- `ranked_levers.png`: `1f7ecd58172b45e205b9d08785042c3f53d799c2aa8bc96025100b740f6937e4`
- `estimates.json`: `d346fbe2e8ace5926f4e02615b660f25643b0f17962b2d597f8a634325a98ed6`
