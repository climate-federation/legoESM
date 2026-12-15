# OceanBench profile preregistration — 2026-12-15

Scope: deterministic physics-arm loss, one fixed sample selected with the existing
seed-0 sampler, 1-day rollout (48 steps), production 180x360 L75, bulk forcing.
No optimizer updates. Extrapolate warm execution linearly to six days and 16
samples per epoch, explicitly as an estimate; setup/compile are per process.

Measure separately synchronized forward and value-and-gradient execution twice;
report backward **increment** = combined minus forward, not an isolated adjoint.
Compile measured using lower().compile(), excluding execution. Record setup
milestones, executable memory analysis, device allocator peak, warm trace, JIT
cache sizes, and the production AD/FD criterion at both FD_GATE_EPS values.
A speed lever is confirmed only by a paired time reduction with unchanged loss,
all gradients and conserved totals to fp64 roundoff. No solver lever adopted.
FP32 is a probe-only user decision: compare finite loss and every raw gradient
against fp64, without declaring any tolerance acceptable. If compilation fails,
report the failure rather than substituting a smaller grid or different physics.
Memory capacity alone does not establish batch fit; a batch trial is needed.

Controls: tests use nonzero analytic gradients, intentionally wrong FD values,
and real trace fixtures with overlapping intervals and an idle gap. Warm cache
must stop growing; two timed fp64 calls must reproduce loss and gradients exactly.
Figures use measured values only; unmeasured savings stay unknown, never zero.
No training, no production defaults, no push. Each GPU probe capped at 55 minutes.

Pre-run amendment: directly test two identical sample replicas on one GPU with
`training.data_parallel.data_parallel_value_and_grad` (single-device branch),
without optimizer updates. Outcome: FIT only if compilation and synchronized
execution succeed, with allocator peak and executable memory recorded. Compare
loss and all gradients to the serial one-day probe; no claim that averaging
samples preserves sequential Adam updates. This is a capacity/performance
measurement, not an adopted training schedule. Add 2-day scalar loss/gradient,
actual epoch MAE and initialized-Adam checkpoint serialization measurements.


Round-2 preregistration (before six-day jobs, 2026-12-15): reproduce run-5's
16 sample dates and pooled normalizers with its run4 history parameters. Select
epoch 30's first shuffled sample (index 7, 2005-10-02). No Adam updates. Measure
explicit compilation, synchronized repeated gradient calls, and actual MAE's
five full lead_mae calls per sample (one per O.FIELDS member), preserving call
order. Repeated gate/training values must be bitwise identical at fixed params
and sample; this does not authorize caching across updates. A one-sample gate
candidate passes access only if all eight gradients are finite and nonzero;
full sample-domain validation remains a distinct requirement. No gate change.

Discriminating measurement: five-call MAE minus one-call MAE, scaled over 16
six-day samples, explains the majority of the prior ~16 min/epoch discrepancy
if >8 min; <=8 min refutes majority attribution. Preserve the remaining signed
run-5 timing residual as unattributed; one sample cannot reconstruct all dates
or historical load. Gate 2590 s/job includes cold gradient compile, D20 has a
separate ~9 min/job budget. Neither is recurring per epoch.

Separate batch-2 six-day job: reuse the existing WB helper, same sample and
parameters, compile then synchronize three executions. FIT only if they finish;
OOM/timeout is not FIT. Record live/pool/allocator memory separately. No batch
saving quoted from one-day fit. No FD sweeps or device trace in these six-day
jobs: prior FD instrument controls remain, while these jobs answer wall-time
and capacity. Every job <=55 min and clean committed tree at submission/start.
All detail choices recorded PENDING-VOTE until independent review replies.


Round-3 preregistration (before paired MAE job, 2026-12-15): run5 setup, same
16 pooled normalizers/resumed params, first TWO seed1+epoch30 shuffled samples,
six days/1800s, one A10080 <=55min. No gradient, optimizer or training. Compare
historical field-outer/sample-inner mean against production one-call/sample
helper, SAME lead_mae executable, dtype/order/scaling unchanged. Warm each date;
time old/new/new/old (10/2/2/10 calls). Save every field's six-lead per-sample
array plus means, SHA256, parameters, dates, JAX/cache/executable/Git/job stamps.
CONFIRM = finite, identical dtype/shape/bytes in both pairs, old-vs-old stable,
cache count unchanged. REFUTE = any pair byte mismatch with deterministic
finite baseline. INCONCLUSIVE = nonfinite, old-vs-old mismatch or recompilation;
do not attribute nondeterminism to refactor. Raw arrays allow independent check.
Report observed two-sample times, scaled16/samplecount=8 estimates separately;
compile unchanged/excluded from warm savings. No whole-training speed claim.
Counting stub must fail on historical comprehension; planted nonzero mismatch,
nonfinite and nondeterminism must fail byte gate. Shared heldout MAE path fixed;
other7->3 rollouts remain deferred. Opt-in gate choice A and details B/C voted
YES Codex/Claude/GLM; Claude old-vs-old condition adopted (Codex YES).
