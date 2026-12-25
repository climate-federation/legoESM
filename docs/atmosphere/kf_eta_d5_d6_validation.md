# D5/D6 validation registration (#2280, round 2)

Registered before numerical runs, starting at 8b1dadd0a1.

Scope: opt-in WRF KF-Eta only. No production/campaign selection changes.
D5 sign uses a centred C2 branch weight, full width 0.1 m/s; D6 uses
centred C2 weights between the original polynomial and constants, full width
0.1 kft at each splice. Width zero retains the original expressions, including
ties. Existing C1 efficiency bounds are reused. Alternatives: 0.01 or 1.0 in
the respective units; these remain detail choices for review, not calibrated
physical parameters. Every efficiency consumer must read the one shared PEFF.

Measurements and falsifiers:

* Evaluate original branches and slopes at zero speed difference / CBH 3,25.
  A nonzero limiting value difference confirms a jump; equal values with
  unequal slopes confirms only a kink. Report raw and bounded coefficients.
* Hard path: exact equality of local formulas including ties, plus existing
  WRF oracle tolerance 1e-10. Smooth gaps: reuse per arm/column/output max
  absolute errors with rtol 1e-6 and atol 1e-12, no changed tolerance.
* Gradients: order-2 check_grads in both modes inside each of the three bands;
  require finite nonzero derivatives. Hardening each helper must fail its
  smooth tests. New gap/registry tests must fail on the preceding code.
* Water: sum layer mass times all six water tendencies plus surface rain,
  compare against existing 1e-9 relative water tolerance. Energy: sensible,
  vapour latent and frozen-condensate latent tendencies, pressure-mass
  weighting, include precipitation phase export. Compare residual with
  floating-point summation roundoff, not oracle error. Report pre-existing
  energy failure separately, retaining the strict check; do not correct
  unrelated thermodynamics or disguise failure with a widened tolerance.
* Fixture arms and physically modified columns inside all three bands; print
  actual coefficient inputs to prove placement. No claim of band coverage
  from a monkeypatched coefficient alone.
* Cost: 32 fixture columns, CPU fp64; JIT forward and gradient after warmup,
  synchronized median of 5 repeats, same inputs/loss for hard, prior default
  (new widths zero), and new default. Compilation separately timed.

Energy closure failure on the preceding implementation is an explicit finding
and blocks a claim of full roundoff closure. MPI unavailable in the supplied
environment. Numerical execution only through the user's clean SLURM runner.
