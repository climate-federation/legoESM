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
