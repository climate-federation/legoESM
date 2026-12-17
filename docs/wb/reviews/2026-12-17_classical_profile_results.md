# Cleared-snapshot profiling — provisional review evidence

Runtime: immutable `wbsurface_frozen/cls_7e641f9efd`, model SHA
`7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8`. All runs used SLURM;
no training, push, merge, production change or other session's job mutation.
Instrument and results await Claude + GLM review. These are measurements of
this snapshot, not an isolated merge speedup or a training approval.

Artifacts: `/scratch/b/b381103/nrprof/profile4/`; figures and tables in `plots/`.
Every figure uses the existing Okabe-Ito plotter, labelled axes/units,
snapshot/date/sample-count titles and embedded runtime metadata, also retained
in `plots/runtime_provenance.json`.

## Checks and the owner-held exception

Original jobs 29823846 and 29823870 failed only at
`tests/unit/test_morrison_warm_rain_unset.py::test_every_morrison_deck_names_its_warm_rain_law`,
naming the pre-existing v9 omission. Owner requires v9 unchanged and exactly
that node deselected. The assertion remains unpassed, not repaired or waived
repository-wide. Commit `f5ac070020` records the exception; Claude vote A
(owner relayed), Codex author vote A, GLM VOTE-PENDING.

Retries: 29829986 prints **1 passed, 1 deselected**, 29829987 prints
**25 passed, 1 deselected**. Both print `PROFILE_CPU_COMPLETE`; every other
original check is retained, including the thin-deck comparison, Morrison
resolver, counter/plot controls and two SPEEDY integration/tracer AD checks.
Shape job 29829989 prints `PROFILE_COMPLETE` and `PROFILE_CPU_COMPLETE shape`;
its final JSON is `shape_validated`. Existing cache gates passed without
rebuilding or aliasing. Shape validation is not a finite-gradient execution.

## Task 2: 16-GPU loss/gradient profile

FWD job 29830263 and VG job 29830802 each completed with exit 0, four final
rank records, `PROFILE_COMPLETE` for each rank and `PROFILE16_COMPLETE`.
They ran sequentially, on four A100-SXM4-80GB nodes / 16 GPUs. Wall allocations
23m13s and 51m41s consumed 6.1911 and 13.7822 GPU-hours, 19.9733 total;
the pre-announced pair budget was about 40 expected / 64 capped GPU-hours.

Unchanged v9 scene: 2015-01-01 00 UTC, T63 96x192x32, dt 1800 s,
12-step first-stage forecast, six-step adjoint, one scene, three warm calls
following a first call, no optimizer update. JAX and jaxlib 0.10.0; production
fp32 precision policy with x64 enabled. No parameter was frozen.

Both arms stamp the same model/deck hashes, scene, precision, backend policy
hash and effective flags, allowing rank-0 dump-directory differences:
`--xla_gpu_autotune_level=0`, cuDNN GEMM fusion level 3, latency-hiding and
highest-priority async stream enabled, shard autotuning false, fusion
autotuner false, command buffer `FUSION,CUSTOM_CALL`. Persistent JIT cache is
explicitly disabled. Cold compile includes rank-0 HLO dump overhead; trace
and lowering are separate. All rank runtime/setup/compiled/final sidecars
retain these settings. Nonzero-rank effective flags omit dump options.

Rank-0 results, seconds (raw per-rank JSON and `plots/profile_comparison.tsv`
retain full precision; `plots/profile_review.png` shows historical context):

| Phase | FWD | Value + gradient |
| --- | ---: | ---: |
| Component build | 3.717077 | 6.755552 |
| Table warmup | 3.289641 | 3.209562 |
| Sample list + fresh/cache gate | 387.534269 | 386.878617 |
| First lazy sample read | 8.295447 | 8.405230 |
| Repeat lazy sample read | 8.683427 | 8.864132 |
| Placement | 0.268903 | 0.259648 |
| Abstract shape trace | 26.092945 | 240.564497 |
| Lowering | 35.903903 | 309.158506 |
| Cold compile | 386.872897 | 1550.715163 |
| First synchronized call | 131.047228 | 135.672022 |
| Warm median, n=3 | 125.828954 | 131.305284 |
| Warm min–max | 123.585783–125.995422 | 122.024821–131.312910 |

Other-rank warm medians: FWD 125.829014, 125.828955, 125.828962 s;
VG 131.305196, 131.305420, 131.305434 s. Ranks participate in the same
executions, not four independent samples. First-call times include waiting
for the last compiler and initial communication setup; VG nonzero ranks
recorded 178.113923, 178.108288, 164.073629 s. Logs retain compiler warnings,
VG clique initialization waits subsequently reported unstuck, and FWD
post-final-record peer-shutdown warnings; both jobs completed normally.

**Open finding, no equivalence claim:** FWD loss is 14.04407953386316;
VG primal loss is 14.052684529907312, difference 0.008604996044152.
All ranks agree within each arm. Cause is unmeasured. The 5.476330 s
VG-minus-FWD difference is descriptive between separately compiled programs;
it is not an isolated backward timer or evidence that AD is almost free.
No numerical tolerance was introduced to accept the loss difference.

VG has zero nonfinite gradient arrays and 108 nonzero arrays out of 115 in
this scene. Seven zero arrays are not identified by the existing counter,
not frozen and not cleared for training. The production eight-step gradient
reachability gate has not run. Candidate census remains 153,711 scalars:
108 core and 153,603 head/embedding; `plots/parameter_census.png` shows the
pre-gate tree. `plots/cpu_preflight.png` shows the separate CPU preflight.

The preregistered descriptive VG <=193 s threshold is met for this measured
program. Historical 541/193 s came from different programs and cannot
establish a causal speedup. Later curriculum stages remain unpriced.

## Component evidence: launch upper bounds, no component seconds

Census jobs 29830804 (FWD) and 29832030 (VG) completed with
`KERNEL_CENSUS_UPPER_BOUND_COMPLETE`, using each rank-0 optimized HLO,
thunk sequence and metadata plus its own final profile JSON. Records stamp
all input/profile/probe hashes, jaxlib and effective flags. No unknown dynamic
loop was encountered; conditionals and N+1 loop checks remain upper bounds.
FFT, BLAS, collectives, copies and other non-kKernel thunks are excluded and
listed in each JSON. A later sequence additionally wraps command buffers;
the registered input here is `module_1191.jit_loss_fn.thunk_sequence.txt`.

VG static attribution (`plots/component_comparison.png` and
`plots/component_launches.tsv`):

| Component | Forward label bound | Transpose label bound | Unknown direction bound |
| --- | ---: | ---: | ---: |
| Dycore/transforms | 69,844 | 143,936 | 0 |
| Radiation | 71,801 | 130,506 | 0 |
| CLUBB | 2,888,803 | 5,185,062 | 0 |
| ZM | 159 | 408 | 0 |
| MG2/other microphysics | 631,506 | 1,249,860 | 0 |
| Sedimentation | 4,430,766 | 3,877,116 | 0 |
| GWD | 51,114 | 187,692 | 0 |
| Surface | 0 | 0 | 0 |
| Shared tridiagonal | 4,612,812 | 94,158 | 0 |
| Shared timestepping | 2,982,678 | 1,495,692 | 0 |
| Loss/other | 2,170,364 | 2,916,987 | 0 |
| Unattributed | 336,057 | 8 | 481,173 |

Zero means no compiler-attributed kKernel here, not zero physical component
cost. Fused kernels have one source label; generic solvers do not establish
their caller. The total VG bound is 34,008,502. Of known-source,
known-direction launches, 15,281,417 / 33,191,264 = 46.0405% have transpose
labels: the registered >50% metadata criterion is not met. This does not
settle backward runtime dominance.

The separate FWD bound is 38,997,500, including 29,851,090 unknown-source /
unknown-direction and 100,612 source-unattributed forward launches. Its
large missing attribution and different optimized control flow prevent a
subtraction-based interpretation of the two census totals.

Historical 49/21/8/7 percent values are backward launch shares of particular
routines (CLUBB mixing length, ZM entropy solve, tridiagonal, sedimentation),
not elapsed-time shares or whole-scheme shares. No launch counts are
multiplied by wall seconds. **All component seconds and step-time shares
remain UNMEASURED**; the requested runtime breakdown is not established by
these tools. No component is named as the runtime bottleneck.

## Task 3: dry CPU dycore comparison and feasibility

CPU job 29832025 completed, printing `BENCH_COMPLETE` and
`PROFILE_CPU_COMPLETE dycore`. Raw `29832025/dycore.json` retains five warm
calls, cold compile, CPU affinity 0–15, source/deck/helper hashes, flags and
jaxlib 0.10.0. Both arms use fp64, the same perturbed input, nominal T63
96x192x32 grid, sigma levels/constants, dt 1800 s, zero tracers and no CAM6.
Figure/table: `plots/dycore_cpu_review.png`, `plots/dycore_cpu.tsv`.

| Quantity | Spectral SI RK3 | SPEEDY leapfrog |
| --- | ---: | ---: |
| Warm full-state forward median (s) | 3.750888162 | 0.299372278 |
| Forward min–max (s) | 3.730535874–3.773937280 | 0.289509063–0.300824103 |
| Forward cold compile (s) | 1.012560158 | 2.224360698 |
| Warm scalar loss + gradient median (s) | 6.993546235 | 0.426429041 |
| Gradient cold compile (s) | 1.886696526 | 2.496304168 |
| Temperature-mode derivative | 1.213532061285213e-13 | 4.451359045052647e-13 |
| Central finite difference | 1.213532061299144e-13 | 4.451359045052784e-13 |
| FD interval / rtol / atol | 1e-3 / 1e-5 / 0 | 1e-3 / 1e-5 / 0 |
| SPEEDY startup median (s) | n/a | 0.531988642 |

Spectral/SPEEDY forward ratio 12.529176673 meets the registered >1 dry CPU
cost discriminator. The VG call differentiates one scalar about a closure-held
base state, permitting compiler simplification; it is not a full-state or
physics-parameter backward benchmark. No CAM6, moist or GPU extrapolation.

| Configuration difference | Spectral | SPEEDY |
| --- | --- | --- |
| Time scheme | SI RK3, three substeps | SI leapfrog, two-level RAW |
| Effective spectral cut | v9-pinned 0.667 | Full band |
| Diffusion | del4 coefficient 2.5e15; order-8 filter 0.01 | npowhd=4; thd/thdd=2.4 h; top thds=12 h |
| Linear temperature reference | 300 K | sigma-dependent, surface 288 K |
| Time-level input | One perturbed state | Same state at both levels; no spinup |

Current-snapshot feasibility was re-read, not inferred from old prose:
`train_weatherbench_scale.py:30,807` has no SPEEDY selector;
`scale_build.py:1945-1995` has no SPEEDY builder arm and restricts column
sharding to spectral physics. Its classical segment calls `spectral_rollout`
at lines 1499–1521 with physics state, cached radiation and step clock.
`speedy_pe.py:842-882` has pure two-level/tracer `SpeedyCarry`, without those
CAM6 carry fields; pure startup/leapfrog at 884/923 accept physics tendencies.
The eager driver at 1090–1123 publishes prognostic physics through mutable
side channels. A common spectral-state/physics calling convention exists;
it does not implement the WB pure CAM6 training adapter. Full CAM6/SPEEDY
parameter-gradient programs measured: zero. Switching dycore stays the owner's
call; no adapter or design change is proposed as an approved implementation.

## Task 1 proposal, votes and remaining review

Revisited the existing thin proposal after tasks 2/3: same 60 month-start
windows in 2015–2019, 240 ICs/pass, at most 960 updates versus v9's 7,292
ICs/pass and 29,168 updates. These are production-indexer planned counts,
not training outcomes or a GPU-hour extrapolation. v9 remains unchanged;
`plots/thin_deck_proposal.png` and `plots/thin_counts.json` retain the counts.
Explicit kk2000 spelling records the inherited factory pin. The proposal's
validation baseline, two-transition plateau checks, head/embedding movement
and four-epoch ceiling remain unimplemented supervisor requirements and
VOTE-PENDING Claude/GLM; no training is authorized by this result.

Author votes remain those registered in `2026-12-17_classical_profile_plan.md`
and `2026-12-15_classical_thin_proposal.md`. Only the exact-node exception
has the owner-relayed Claude A plus Codex A; GLM is pending there. No reviewer
votes or independent-review pass are invented. UNASKED choice list: empty;
execution and exact exclusion are owner-ordered, all other instrument choices
reuse the registered protocol with author votes and reviewer votes pending.

UNVERIFIED: FWD/VG primal-loss discrepancy; which seven leaves were zero and
the production eight-step reachability gate; component runtime attribution;
full CAM6/SPEEDY gradient/adapter; later-stage costs, full thin-cache coverage,
plateau-supervisor implementation, independent reviews and pending votes.
