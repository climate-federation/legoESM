# Issue 2982: preregistration (2026-12-24)

Part 2 first. Reuse tests/parallel/test_icon_nh_spmd_parity.py's level-3,
20-level, dt=900 s terrain/JW fixture and global_reference on three virtual
CPU devices. No production changes. Candidate causes:

* A: tied limiter operations. Compare the original constant tracer and a
  smooth tracer varying with latitude, longitude AND height; replace the
  relative `_min_nonneg` origin branch in the probe only, then abs/min
  operations individually if needed. Confirmation requires an intervention
  closing the tracer gradient gap while recording its forward change.
* B: a different forward computation. Compare native outputs and a common
  explicitly supplied output cotangent (VJP), not only the scalar loss.
* C: cotangent reduction. Compare gradients with identical explicit seeds
  versus the scalar loss's compiled reduction. Closure only with common
  seeds supports C; persistence refutes reduction as the sole cause.

Report full-field maximum relative gradient error, forward maximum error,
central directional finite differences at h=1e-4 and h=5e-5 for both
compilations and both tracer cases. Use tracer-only squared loss to avoid
cancellation against the ~theta^2 loss. Record the original scalar-loss gap
too. Probe the location of the largest gradient difference with a coordinate
perturbation, plus a smooth direction. Existing parity gate 1e-10 is retained;
FD test uses the existing check_grads practice (two central steps explicitly
reported), with its tolerance selected from truncation/roundoff evidence,
not used to certify differentiability at a kink.

No numerical fix unless existing smooth practice dictates it AND default
forward arrays are bit-identical. Otherwise record options for a vote.

Part 1: use existing ICON total_mass/tracer_mass and diagnostic
column_mass_integral. Compare finite-lid inventories, with the source
pressure-level humidity convention explicitly stated. Reuse existing
horizontal weights and vertical interpolator; separate contributions only
where that operation chain is identifiable. Synthetic constant-q/isothermal
case has an analytic finite-lid pressure integral; plant a nonzero density
loss and require the report to change by its known air/water amounts.
Run the actual driver startup on cached local ERA5 at the resolved production
level count; no input writes, remap changes, defaults or configuration edits.
Search production decks first; if no ICON-NH ERA5 deck fixes levels, use and
label the driver's resolved default rather than claiming a production deck.

All JAX execution: SLURM compute nodes via supplied node.sbatch, <=2 jobs,
<=1 hour each. Source revision, precision, input paths and selected time are
recorded. Read-only GitHub; findings remain local by user instruction.
