# OceanBench physics-arm compute profile

Date: 2026-12-15. COMPLETE. Retain fp64 and the current sequential optimizer.
The largest measured runtime reduction has invalid gradients and is rejected.
Batching offers an estimated 0.230 GPU-h/epoch reduction but changes Adam's
update sequence. Omitting epoch diagnostics and reusing compilation have
0.062 and 0.026 GPU-h/epoch ceilings; neither has been adopted or benchmarked
as a deployed optimization. No training, push, solver change or production
configuration/default change was performed.

## Scope and reproducibility

Production trainer loss, 180 × 360 C-grid, L75, KPP, bulk forcing, 1800 s steps,
eight raw trainable parameters. Fixed start date 2014-04-07, one IC sample and
its own pooled loss normalizers, initial resolved parameters. This is a compute
profile, not an ORAS5 skill or NEMO-fidelity claim. Statistical energy-score
training is excluded; run-5's deterministic phase is the requested baseline.

The committed preregistration is
`docs/ocean/benchmarks/oceanbench_profile_prereg.md`. Reused the trainer's loss,
step/day checkpointing and `training.data_parallel` helper; no independent
physics implementation. Probes use `OWB_PROFILE=1`, exit before the ordinary
training gate/optimizer loop, and are limited to 55 minutes per GPU job.

## Measured wall split

One-day fp64 probe 29752653, JAX 0.10.0, single A100-80:

| Component | Seconds | Interpretation |
|---|---:|---|
| Geometry and input I/O | 17.910 | Includes depth cap and native-grid face walls |
| Model setup | 8.814 | Includes geometry validation and setup operations |
| Sample preparation and forcing | 24.245 | Includes ORAS5 placement, weights, normalizer and ERA5/climatology arrays |
| Remaining setup | 0.764 | Config/caches/loss construction |
| Forward compile | 291.533 | Probe-only separate forward executable |
| Gradient compile | 167.252 | Includes lowering; first execution excluded |
| Warm forward | 2.192 | Median of two synchronized executions |
| Warm loss + gradients | 25.062 | Median of two synchronized executions |
| Backward increment | 22.870 | Combined minus forward; not an isolated adjoint timing |
| Probe finite-difference checks | 70.342 | Eight knobs × two epsilon values × central differences |

All 16 finite-difference checks passed the trainer's existing criterion. Both
warm JIT caches stayed at one entry. Warm repeated loss and gradients were
bit-identical. The production startup gate checks finite/nonzero gradients on
every sample; it does **not** automatically run finite differences. Do not add
the probe-only FD or forward compilation costs to every production epoch.

One-day executable temporary allocation: forward 1.782 GB, gradient 22.520 GB.
JAX peak live allocation 23.557 GB; pool high-water 42.956 GB; allocator limit
63.820 GB. GB here means 10^9 bytes. These are distinct from device capacity.

The two-day probe also measured the actual epoch MAE: median 4.6842 s/sample,
compiled in 292.669 s. Representative checkpoint serialization (initialized
Adam, same production checkpoint function, no optimizer updates) took 0.00295 s;
it is not a full trained-checkpoint or filesystem-throughput benchmark. Its
per-epoch cost is negligible compared with the rollout. Both one-day and two-day
fp64 probes passed all 16 FD comparisons (32 checks total). Two-day FD probing
took 150.016 s; it remains probe overhead, not the production startup gate.

Two-day check (29752762): forward median 4.6267 s (2.3133 s/day), combined
median 50.0538 s (25.0269 s/day). Relative to the one-day probe, combined cost
per day differs by −0.14%, forward by +5.56%. Linear six-day ×16-sample
execution estimate: **0.667–0.668 GPU-h/epoch**, excluding startup gate,
compilation, epoch diagnostics and I/O. It is not a measured six-day epoch,
and cannot reproduce the brief's full run-5 wall time by itself.

## GPU trace and capacity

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

Batch-2 capacity, using the existing WB helper on two identical one-day replicas:
**FIT**. Combined batch median 32.8519 s versus 50.1240 s for two serial calls;
peak live 44.493 GB, executable temporary memory 42.767 GB, pool high-water at
the 63.820 GB allocator limit. This demonstrates one-day capacity only. Six-day
batch capacity was not tested. No batch-4 claim is made. Batch loss differs
from serial by 3.05e-16; all gradients differ slightly under vectorization.
Maximum batch-versus-serial gradient absolute difference is 1.67e-14; maximum
relative difference is 3.47e-10 (K_v). These small differences do not establish
conserved-total equivalence, which was not tested for a proposed physics change.
Sequential Adam trajectory equivalence is not established by this test.

## Precision result: retain fp64 for training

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

## Levers

No optimization has been adopted or certified to preserve the complete training
trajectory. Figures and estimates use 16 six-day samples per epoch. This is a
single-date, two-repeat profile; six-day savings are **linear estimates**, not
measured full epochs. Ceilings cannot be added: they overlap and have different
operational conditions.

| Lever | Measured or estimated GPU-h/epoch saved | Changes numbers? | Evidence | Risk |
|---|---:|---|---|---|
| Batch 2 on one GPU | **0.2303 estimated** | Yes: averaged gradient replaces sequential Adam updates; tiny roundoff differences also measured | 32.8519 s/two replicas vs 50.1240 s/two serial calls; 44.493 GB live | USER DECISION; only one-day capacity tested; not equivalent training |
| Omit/decrease epoch MAE cadence | **0.06246 ceiling** | Training state unchanged; diagnostic output/cadence changes | Actual MAE 4.6842 s per two-day sample, called on all samples once per epoch | USER DECISION; moving it to another GPU saves no total GPU-hours |
| Reduce launch/host scheduling gaps | **0.05266 post-hoc ceiling** | Expected none only if arithmetic/order preserved | 7.45% gap in the 26.5184 s one-day raw-trace window, scaled to 96 sample-days | Absolute optimistic bound; profiling overhead and no implementation; budgets/gradients must be checked |
| Persistent compilation reuse | **0.02616 ceiling**, amortized over five epochs | Expected none with identical cached executable | (178.135 s gradient + 292.669 s MAE compile)/5/3600 | Startup only; no paired cache-hit deployment measured; probe-only forward compile excluded |
| Prefetch host targets/weights | **0.000380 post-hoc transfer-time ceiling** | Expected none | H2D 0.01424 s per one-day sample in full raw trace | Very small; overlap/capacity not benchmarked; cannot remove required data |
| Reuse static masks/forcing/EOS | Unknown; already cached at setup/stage boundaries | Only static data safe; SST-dependent flux caching changes physics | Static geometry/caches once/process, samples once/stage | No measured additional optimization; EOS is state-dependent |
| Change rematerialization/solver | Unknown | Not established | Backward increment dominates, nested remat already active | No change made; requires conserved totals and loss/all gradients unchanged to fp64 roundoff |
| Float32-state / mixed-HLO probe | **Rejected; no eligible saving** | Yes: gradients differ by orders of magnitude and reverse signs | 9.3081 s vs 25.0620 s, loss −0.0745%; full table above | Do not use for equivalent training; 0.4201 GPU-h/epoch runtime delta is diagnostic only and excluded from savings figure |

A separate held-out-evaluation opportunity is to share each parameter set's
rollout outputs between final fields, scalar loss and lead-day MAE. The current
eval branch runs initial/trained final fields (two rollouts), initial/trained/EMA
losses (three), and initial/trained MAE (two): seven total. Reusing the first two
trajectories for their three outputs could reduce this to three rollouts. The
**post-hoc compute-only ceiling is about 0.47 GPU-h per 32 six-day evaluation
samples**, from four avoided forward passes at the one-day measured cost.
Per-epoch savings depend on evaluation cadence, so this is not in the epoch
ranking. It is not a measured optimized evaluation, and excludes I/O/compile.
Exact fields, losses, MAE, gradients and budgets need a paired check before
adoption; no implementation was made.

## Parallelism and caching

Current memory policy is nested rematerialization: a checkpointed step inside
each 48-step day scan (`run_day`, trainer line 1053), and a checkpointed day
inside the loss's day scan (line 1073). No rematerialization policy was changed.
Peak live memory grows from 23.557 GB at one day to 24.852 GB at two days
(two-day executable temporary allocation 23.470 GB); do not infer a linear six-day batch-memory bound.

Source anchors: trainer `run_epochs:465`, `forcing_arrays:518`, `build_sample:558`,
`prime_step_caches:1005`, `on_epoch:1478`, `samples_for:1504`; existing WB helper
`packages/ml/legoesm/training/data_parallel.py:547`, MPI loop `:396`, compiled
value/gradient factory `:248`. These are current branch line numbers.

`run_epochs` applies Adam after each individual sample. Averaging gradients from
multiple simultaneous samples changes the update sequence and effective batch.
The existing WB data-parallel helper can be reused technically, but adopting it
for training is a user decision, not a number-preserving speedup. Independent
held-out samples can be sharded; ideal wall time falls with GPU count while
ideal total GPU-hours stay constant, and startup/communication can increase
GPU-hours.

Static masks, face walls and model step caches are already created once per
process. Samples, targets and forcing arrays are built once per curriculum
stage, rather than each epoch. Targets and weights deliberately remain NumPy
host arrays; IC/forcing arrays are device arrays. Bulk surface forcing depends
on evolving SST and is recomputed each model step by design. Caching that
result would change numbers. No state-independent EOS table substitution has
been validated; EOS depends on changing T/S/pressure.

## Evidence, figures, checks and review

Raw artifacts: `/work/bb1596/b309178/diffESM/ocean_wb/profile/<job>/`.
Each successful probe stores setup timings, JAX version, date, days, devices,
parameters, Git stamp, loss/gradients and allocator/executable memory. Later
probes also store HLO, output dtypes, repeat equality and representative checkpoint
timing. Logs: `/scratch/b/b381103/oceanwb/logs/owb_prof*_<job>.out`.
The model physics did not change across these commits. The two-day job began
at one instrument commit and imported the separately extended profiler at another;
both stamps are listed below rather than implying one checkout snapshot.

| GPU job | Measurement | Startup SHA | Profile stamp | Elapsed |
|---|---|---|---|---|
| 29752653 | one-day fp64 | 9d8d0fe05b | 9d8d0fe05b | 12m11s |
| 29752762 | two-day fp64 + MAE/checkpoint | 2827608833 | 8df805b322 | 20m43s |
| 29752811 | one-day batch-2 capacity | 5fc4c54365 | 5fc4c54365 | 6m03s |
| 29752831 | float32 state/mixed-HLO diagnostic | f6a2623cdc | f6a2623cdc | 13m57s |

All GPU probes completed successfully within the one-GPU-hour cap individually.
Earlier failures were not used for numerical claims: 29752654 (unsupported JAX
API), 29752719 (scan carry dtype mismatch), 29752795 (fp32 setup failed strict
grid identity), and 29752695/29752696 (clean-tree preflight rejected reviewer
cache files). Reviewer caches were moved outside the checkout; no gate or grid
tolerance was relaxed. No scratch purge restoration was required.

Final figures (Okabe-Ito colors, units, date and sample count):

- [Wall-time split](/scratch/b/b381103/oceanwb/handoff/profile_figures/29752762/wall_split.png)
- [Ranked levers](/scratch/b/b381103/oceanwb/handoff/profile_figures/29752762/ranked_levers.png)

The first chart deliberately displays separate cold setup/compile/probe-control
costs alongside warm execution; it is not a recurring-epoch stacked budget.
The savings chart excludes the rejected precision run and shows the measured
batch throughput estimate, epoch-MAE ceiling and compile-reuse ceiling. Unknown
levers and speculative scheduling ceilings are not assigned bars.

Machine-readable summaries:

- `/scratch/b/b381103/oceanwb/handoff/profile_figures/29752653/xplane_summary.json` — full one-day GPU trace used for kernel/transfer/idle claims.
- `/scratch/b/b381103/oceanwb/handoff/profile_figures/29752762/estimates.json` — epoch costs and ranked-lever arithmetic.
- `/scratch/b/b381103/oceanwb/handoff/profile_figures/29752762/precision_comparison.json` — all mixed-arm gradient differences; `eligible_training_saving=false`.

The two-day trace contains host events only; it cannot measure GPU idle. The
one-day raw XPlane supplies that measurement. No cause is assigned to the missing
two-day device events. Missing GPU data and missing raw files produce unknown
idle, not a numerical verdict. No occupancy claim is made.

Validation: **16 tests passed** in final CPU sbatch job **29753193**. Controls
include nonzero analytic gradients, a planted incorrect gradient rejected by FD,
output/HLO dtype checks, batch-2 helper execution, overlapping GPU streams and an
idle gap, raw protobuf timestamp alignment, a demonstrably truncated export,
a kernel-bearing Chrome-only export that must withhold its false idle number,
two-day normalization, precision exclusion from savings, and ambiguous raw files.
The dtype warning comes from intentionally tracing a captured fp64 constant under
the disabled-x64 analytic control. Figures were generated by CPU sbatch job
**29753088**. Earlier successful CPU checks: 29752724, 29752798, 29752843,
29752935, 29753006, 29753081 and 29753133.

Claude and GLM independently reviewed code and claims, including raw-trace
handling and precision interpretation. Their reports, exact blocker dispositions
and final test correction are in this handoff directory. GLM's initial exhausted
response containing only a heading is not counted as review. Reviewer disagreement
was resolved by actual HLO, a non-array checkpoint test and raw event counts.
Claude identified a vacuous missing-raw-file fixture; the final fixture plants a
GPU kernel and first proves the unguarded summary would report 80% idle. It now
fails if the completeness guard is removed. Numerical/solver speed changes were
not shipped, so no conserved-total equivalence is claimed for a proposed change.

## Choices and local commits

ASKED: the user's brief authorizes profiling jobs, local commits and this report;
it forbids training, pushes and production-default changes. All were respected.

VOTED (Codex/Claude/GLM all YES): opt-in early exit using the actual loss;
one-day fixture plus two-day scaling check; backward-increment labeling;
JAX trace/executable memory; precision comparison with no adoption; estimates
and ceilings kept separate; existing-helper capacity check; full raw-XPlane
summary; invalid-gradient runs excluded from savings; incomplete exports withhold
idle. Exact votes and review history: `review_requests_profile.md`.

PENDING-VOTE: adopting any precision partition, averaged-gradient training,
changed diagnostic cadence or rematerialization/solver policy remains a USER
DECISION. No such change is selected. Further per-operator precision partitioning,
six-day batch fit, actual cache-hit speedup and shared-output held-out evaluation
remain unmeasured follow-up work. UNASKED implementation choices: none; unresolved
detail history is explicitly retained in the vote register.

Branch: `ocean/oceanbench-profile`, base `ef21fbb011`. Implementation commits:

- `f48646f465` Add an opt-in OceanBench loss profiling probe and register its measurements
- `9d8d0fe05b` Connect the profiling probe to the existing trainer before its training gate
- `99f43c34b1` Add profile figures and GPU stream accounting with overlap and idle controls
- `edceae79ee` Use the installed JAX precision context and exercise both profile arms analytically
- `1acd4ac79b` Address profile review with executable precision evidence and actual diagnostic timings
- `2827608833` Construct the FP32 probe with the existing model precision policy
- `8df805b322` Register and measure two-sample capacity using the existing WB parallel helper
- `6d808d9f77` Preserve validated geometry and cast the full scan carry for the precision probe
- `5fc4c54365` Add a planted incorrect-gradient control for the profile finite-difference gate
- `f6a2623cdc` Correct profile extrapolation and disposition independent review findings
- `c51521e158` Summarize raw XPlane streams to avoid capped Chrome trace conclusions
- `d7e080b5cf` Include measured two-sample throughput in the decision-only lever ranking
- `33e619a5d4` Withhold idle estimates from demonstrably truncated trace exports
- `1ca395f94e` Label the measured lower-precision arm as mixed HLO with invalid gradients
- `bc5b51efe9` Keep precision labels measurement-specific and reject ambiguous raw traces
- `28af3fb2dc` Exclude invalid-gradient runs from savings and require raw trace completeness for idle
- `a821bf53de` Make the missing-raw-trace control fail on a real false-idle value

The report and preregistration are also committed under `docs/ocean/benchmarks/`. No push or PR.

Profile artifact SHA-256 digests:

- `29752653/profile.json`: `862c515910529a6c104cf92213a6e0ccd2fb053ad9e6bed854b32001db720119`
- `29752762/profile.json`: `c5e05851bf723f8c773b95d6b25755db063c73fa43f4cc5bbd1c5da3bb89561b`
- `29752811/profile.json`: `d04cc6165015bc1acc25eef890f390f21dc13cae112877e1f982232ffcf3e59d`
- `29752831/profile.json`: `cf4423907c5ba969592288a46624554c440ce6e06dfa79195275529d5d56d60e`
