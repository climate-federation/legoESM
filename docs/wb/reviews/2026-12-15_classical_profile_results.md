# Classical profiling handoff — provisional, incomplete

Runtime model: immutable `cls_b3b7586c91`; original classification commits
unchanged. No GPU job, training, push or merge. Claude + GLM review PENDING;
instrument outputs below are **UNREVIEWED** CPU development evidence, not reviewed findings.

## Task 2: current 16-GPU profile remains UNMEASURED

The exact-loss instrument and unsubmitted launcher are committed. They use
the production multi-lead objective, current surface head, column mesh,
12-step first-stage forecast, and six-step adjoint per segment. They do not
time the optimizer update, the startup eight-step gate, or later curriculum
stages. This is a loss/gradient profile, not an entire production-job budget.

| Metric | Historical before | October 8 after | Current merged code |
|---|---:|---:|---|
| Value + gradient, 12 steps, 16 GPUs (s) | 541 | 193 | UNMEASURED |
| Forward (s) | UNMEASURED | UNMEASURED | UNMEASURED |
| Backward increment (s) | UNMEASURED | UNMEASURED | UNMEASURED |
| Compile, shape trace, data, placement (s) | UNMEASURED | UNMEASURED | UNMEASURED |
| Component elapsed seconds | UNMEASURED | UNMEASURED | UNMEASURED |

Historical source: `/scratch/b/b381103/nrprof/plots/plot_oct_profile.py` and
the supplied `oct_profile_baseline.png`. The old 49/21/8/7 percent shares are
**pre-speedup backward kKernel counts** for CLUBB mixing length, ZM entropy
solve, tridiagonal solves, sedimentation. They are not component times, not
whole-scheme shares, and not measurements of the October 8 optimized code.
The original old probe's full adjoint and simple loss differ from this v9
program. No isolated merge speedup or regression is inferred.

`profile_wb_classical.py` records setup, table warmup, sample-list construction,
first/cached sample read, placement, shape tracing, lowering, compilation,
first call and three warm synchronized calls, loss, gradient finiteness,
trainable scalar count, package locations and precision policy. The launcher
only enables x64; the profiler preserves its actual policy. The independent
dry comparison below explicitly sets fp64 on both arms.

CPU shape preflights stopped before the loss: 29754385 used the initial
wrong policy and selected an absent `1c61aad892ba64b7` state cache; 29754689
preserved production policy and selected an absent `286b25288d823bca` cache.
Minimal cache preparation uses the unchanged snapshot builder, with first-day
training coverage and the first validation initialization; no existing cache
is replaced, no tag aliased, and no cache equality guard disabled.

Cache job 29754852 completed normally: `written 17/17`, `MIN_CACHE_COMPLETE`.
That is probe coverage only, not the full proposed training/validation cache.
The exact-loss CPU preflight 29754917 then printed `PROFILE_COMPLETE` and
`CPU_SHAPE_COMPLETE`; `cpu_shape_rank0.json` has status `shape_validated`.
It traced the complete loss/parameter gradient schema without executing a
forecast or testing finite/nonzero gradient values. No gradient gate passed
is claimed.

| CPU preflight phase | Wall seconds |
|---|---:|
| Build | 3.283 |
| Table warmup | 2.497 |
| Sample-list construction including fresh/cache gate | 383.737 |
| First lazy sample read | 22.153 |
| Repeat lazy sample read | 24.149 |
| Placement and synchronization | 0.139 |
| Abstract loss/gradient shape trace | 290.993 |

These are CPU wall phases, not 16-GPU step/compile timings or a cold-versus-
warm filesystem experiment. The repeat read still assembles a sample; no
cause for its cost is assigned. `cpu_preflight.png` shows these phases.

The source counter is a guarded extension of the existing `_kcount.py`.
It refuses unknown loop lengths, retains unattributed kernels, and labels
all totals **upper bounds** because condition execution depends on the
installed GPU runtime. Library FFT/BLAS and communication thunks are excluded
from kKernel counts and listed separately. It cannot certify exact runtime
shares or assign elapsed seconds. The initial N+1-exact claim is withdrawn
in the executable tool and its tests; see the preregistration correction.

Budget before any future submission: approximately 20 GPU-hours per 16-GPU
arm, 32 GPU-hours hard ceiling per two-hour arm; approximately 40 expected
total. These estimates come from historical compilation, not a current
pilot. Dual instrument review and a fresh account-wide GPU-job-cap check
are prerequisites. The current launcher is unsubmitted.

## Task 3: numbers (CPU, dry T63L32; PROVISIONAL)

| Quantity | Spectral SI RK3 | SPEEDY leapfrog |
|---|---:|---:|
| n_max | 63 | 63 |
| Latitude x longitude x levels | 96 x 192 x 32 | 96 x 192 x 32 |
| dt (s) | 1800 | 1800 |
| Tracers / active CAM6 schemes | 0 / 0 | 0 / 0 |
| Warm forward median (s) | 3.764270900 | 0.303442585 |
| Warm forward min--max (s) | 3.722426843--3.805205472 | 0.301197586--0.304599329 |
| Forward lowering / compilation (s) | 0.152359347 / 0.970696922 | 0.244761049 / 0.527308341 |
| Warm perturbation-loss + gradient median (s) | 7.093836746 | 0.431837315 |
| Perturbation-loss + gradient min--max (s) | 7.055970784--7.148241503 | 0.423053819--0.439442724 |
| Gradient lowering / compilation (s) | 0.399929085 / 1.881082996 | 0.182255821 / 2.460894750 |
| Temperature-mode derivative | 1.213532061285213e-13 | 4.451359045052647e-13 |
| Central finite difference | 1.213532061299144e-13 | 4.451359045052784e-13 |
| FD interval / relative tolerance | 1e-3 / 1e-5 | 1e-3 / 1e-5 |
| Warm repetitions | 5 | 5 |
| Startup forward median (s) | n/a | 0.532660689 |
| CPU spectral/SPEEDY forward ratio | 12.405216295 | 1 |

| Configuration difference | Spectral | SPEEDY |
|---|---|---|
| Time scheme | SI RK3, 3 substeps | SI leapfrog, two-level RAW |
| Spectral cut fraction | WB-pinned 0.667 | Full band |
| Dry nonlinear tendency calls / external step | 9 | 1 (startup: 2) |
| Diffusion | del4 coefficient 2.5e15; spectral order-8 filter strength 0.01 | npowhd=4; thd/thdd=2.4 h; top del2 thds=12 h |
| Linear temperature reference | 300 K | sigma-dependent lapse-rate reference, surface 288 K |
| Time-level input | One perturbed state | Same state used at both levels; no spinup |

| Feasibility quantity | Value | Evidence |
|---|---:|---|
| Pure dycore finite/nonzero gradients versus FD, this benchmark | 2 / 2 | CPU job 29755485 |
| Existing SPEEDY integration/tracer AD tests rerun | 2 passed | CPU job 29754688 |
| SPEEDY WB training-core selector entries | 0 | `scripts/run/train_weatherbench_scale.py:30`; `scale_build.py:1945` |
| Spectral-state interface shared with classical CAM6 physics | 1 | `aimip_params.py:1545`; `speedy_pe.py:790` |
| Existing stateful driver physics pathway | 1 | `speedy_pe.py:914` and `:978` |
| Measured full CAM6 + SPEEDY parameter-gradient programs | 0 | UNMEASURED, not a differentiability verdict |
| WB pure SPEEDY adapter with physics carry / radiation cache / step clock | 0 | Current builder uses `spectral_rollout`; SPEEDY pure carry alone is not that adapter |

Raw provenance: `/scratch/b/b381103/nrprof/profile2/cpu_dycore_wb_config.json`;
`cpu_dycore_wb_29755485.out` prints `11 passed`, `BENCH_COMPLETE`, and
`CPU_DYCORE_WB_COMPLETE`. Runtime package path is the immutable snapshot;
instrument SHA256 `9a49182affe99085034f559cdcfbf9286e88c9d3d1009d91e69f34c71f182a2f`.
CPU node `l20146`, 16 logical CPUs (mask 0--15), JAX 0.10.0; every resolved
setting is in the JSON. Both arms share the same nominal grid and sigma
levels, not the same effective spectral cutoff. These dry fixed-input costs
do not establish GPU cost, moist transport cost, or full CAM6 training cost.
The forward call takes the complete state as a dynamic argument. The VG
call varies a scalar temperature mode about a closure-held base state, so
the compiler can simplify invariant fields. It validates that derivative;
its timing is not full-state/physics-parameter VG timing. Do not subtract
these CPU FWD/VG costs to infer backward time.

The first run (`cpu_dycore.json`, job 29754688) is retained separately as a
library-full-band/unbound-affinity case: 2.607520495 versus 0.255903948 s
forward. It is not the WB setting. Its OpenBLAS warning and the subsequent
unbound WB rerun's thread-region crash prompted the registered affinity fix;
do not mix its absolute timings with the bound table or interpret their delta
as a cut-fraction effect. The failed rerun 29755292 produced no timing verdict.

## Task 1 proposal and artifacts

The new deck and stop protocol are in
`2026-12-15_classical_thin_proposal.md`. Production indexing verifies 240 ICs
per pass versus 7,292 in v9 (the last 12 original ICs target held-out 2020 and
are excluded). At the retained maximum four epochs, 960 updates versus
29,168 for v9's four full passes. These are planned counts, not a training
result or GPU-hour prediction. All detail votes are Codex YES,
VOTE-PENDING Claude / GLM. No majority, dual review or launch approval claimed.

Primary PNG/TSV output directory: `/scratch/b/b381103/nrprof/profile2/plots_wb_config/`.
`profile_review.png` shows historical context and explicitly missing current
measurements; `dycore_cpu_review.png` shows the provisional CPU numbers;
`thin_deck_proposal.png` shows planned counts. The component table retains
UNMEASURED cells; it is not a completed component profile.
The earlier `/plots/` directory belongs to the separately retained full-band
CPU case and is superseded for the WB-config comparison.

The initialization census (`cpu_shape_setup_rank0.json`) exposes 115 candidate
array leaves / 153,711 scalar entries: 108 physics-core scalars and 153,603
surface-head scalars. Those are **before** the production gradient gate;
they do not establish nonzero gradients. The current deck is not only the
small physics-knob vector. No head, embedding or core parameter was frozen.
The stop proposal explicitly covers both groups; `parameter_census.png`
shows the split. Setup policy is fp32 compute/storage with x64 enabled;
the actual recorded head leaves are float64, core leaves float32.

Latest direct controls: CPU job 29755607 reports `11 passed in 13.44s`,
`PLOTS_COMPLETE` and `PLOT_WB_FINAL_COMPLETE`. This checks the current
four-epoch proposal, index counts, stage selection, synchronous timing,
unknown-trip refusal, visible missing-source attribution, zero-trip bounds,
conditional upper bounds, shared-solver attribution and rejection of CPU
data labeled as a GPU profile.
It is a development check, not either independent adversarial review.

UNVERIFIED: current 16-GPU timings and per-component runtime attribution;
installed-XLA condition execution semantics; full CAM6/SPEEDY gradients;
later curriculum memory/time; automatic stop supervisor; all pending votes
and both independent reviews. No physics or production default changed.
