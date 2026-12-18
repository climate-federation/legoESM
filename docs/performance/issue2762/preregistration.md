# Issue 2762: preregistered profiling only

B64 option 1, approved 2026-12-16. No production code, defaults, or numerical
algorithm changes. Base: origin/main 32c9d46149. Read only the abstract of
https://arxiv.org/abs/2609.37693 (2026-12-18): the authors describe modular
FP64 emulation, optimize low-precision GEMM counts, and report Blackwell GPU
speedups. These are author claims, not legoESM measurements. No full text read.

## Measurement contract (before execution)

One exclusive CPU node, four pinned cores, compute partition, 15-minute limit;
zero GPUs / GPU-hours. No tests or other work in the allocation during timing.
CPU measurements cannot establish GPU benefit. Two actual model step paths:

* Spectral primitive equations, existing perturbed dry baroclinic-wave IC,
  T42, 20 sigma levels, cubic grid, SSP-RK3, 60 s; other config defaults
  serialized in the receipt. No physics callback; this is a dycore step,
  not a coupled production climate step.
* SFNO primitive-equation state_update step on the same initial state/grid,
  82 channels, embedding 64, four blocks, MLP expansion 4, deterministic key 0,
  mass correction enabled, no moisture tracer, dt=21600 s. Random weights:
  real model computation, synthetic/untrained accuracy context, no skill claim.

Each path runs existing legacy and existing GEMM Legendre implementations,
changing only LEGOESM_SH_GEMM. bf16 disabled. fp64 policy explicitly selected;
actual operand/weight dtypes recorded, including SFNO's internal fp32 casts.
JIT compile and initialization excluded. Three warmups, fifteen blocked repeated
calls at the same nonzero initial state (repeatable one-step workload, not a
trajectory), report all durations, median/min/max and quartiles. Separate trace
of five blocked steps; HLO dot operations mapped to source, shape and dtype.
Use union of dot-event intervals within step spans (never sum overlapping
threads). Missing dot attribution refuses a numeric verdict. Capture overhead
reported against clean timings. Shapes and eval_shape checked before timing.

Accuracy: compare legacy and GEMM one-step outputs and JVPs for each prognostic
array, absolute maximum and relative L2; no equivalence declared beyond existing
native precision. Band-limited transform round-trip error is recorded separately.
No solver or physics is changed, so budget change due to this patch is exactly
zero; implementation-level output equivalence is measured, not a closure claim.

## Decision and controls

Report union dot time / traced whole-step time p for each path, by family where
attributable. Infinite matrix acceleration ceiling = 1/(1-p), scoped to this
specific dycore step and CPU. No whole coupled-model or GPU extrapolation.
CONFIRM a CPU follow-up target if p >= 0.20 and native path output and JVP
relative errors <= 1e-10; REFUTE that target if p < 0.20 or errors exceed that.
This is a screening threshold, not a relaxed physics fidelity bar. Otherwise
mark UNMEASURED. A GPU target needs a separate hardware-specific contract.

Parser controls must reject absent/unmapped dot events, distinguish non-dot
work, and avoid double counting overlapping intervals. New tests are run with
the parser removed to establish failure. Existing driver/integration tests and
five required CI ratchets run in a separate compute allocation, pinned per
file. Any baseline failures are reproduced from the base revision. F821/F401
on all touched Python precedes final commit. Claude + GLM review afterwards,
as the unit brief specifies; this author does not supply their verdicts.
