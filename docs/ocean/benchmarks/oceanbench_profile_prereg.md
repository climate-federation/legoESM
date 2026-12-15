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
