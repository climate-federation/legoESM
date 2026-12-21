# Proposed follow-up acceptance contract — issue 2762

**Proposal for Claude + GLM review, not an accepted production contract.**
B64 authorizes profiling only. No emulation implementation, dependency, custom
AD rule, production default change, or additional GPU experiment is included.
The measured target and CPU ceiling belong in results.md after the run.

## Target selection and scope

Select one existing contraction only after it accounts for at least 20% of
its real step on the intended hardware (the preregistered screening threshold).
Retain its shapes, batch dimensions, operand dtypes, transpose/conjugation,
source, and caller. A GPU target needs a GPU profile: CPU percentages cannot
satisfy that gate. An isolated square GEMM benchmark cannot substitute for the
actual batched, often narrow, Legendre / SFNO / wind-inverse contractions.

The native CPU default uses gather/reduction Legendre transforms, not HLO dot.
A zero dot share there does not establish zero Legendre cost. Its Amdahl bound
applies only to accelerating existing compiled dots, not to replacing that
whole transform implementation. The existing GEMM path is measured separately.

## Accuracy and conserved quantities

Compare a future candidate against the **same existing native GEMM path** on
the same hardware, with byte-identical input state, weights, grid and config.
Do not confuse legacy-versus-GEMM reduction-order differences with the error of
an as-yet-unimplemented emulation. Cover real and complex operands, both
signs, cancellation, zeros, non-square batches, and the measured dynamic range.

Proposed numerical gates, pending votes:

* Per contraction, real and imaginary components separately agree with the
  native fp64 result at relative L2 <= 1e-12; exactly zero reference norm
  requires absolute max <= 1e-14 in a dimensionless scaled fixture.
* Per prognostic field, one-step output relative L2 <= 1e-10 (the screening
  bound); zero-reference fields must remain exactly zero. All outputs finite.
  Report maximum absolute error in each field's own units as well.
* Transform projection/round-trip tests and existing model accuracy,
  conservation, and fidelity gates must pass unchanged. No tolerance or physics
  default is relaxed. For a solver-affecting candidate, mass, energy and
  momentum totals before/after must agree to round-off, with explicit sources,
  sinks and storage. Trained SFNO forecast skill needs a trained checkpoint;
  the current untrained network cannot certify it.

## Gradients, JIT and purity

The desired derivative is that of the mathematical matrix product. A modular
or quantized implementation's accidental zero derivative is unacceptable.
Any proposed AD rule must preserve input **and weight** derivatives: JVP and
VJP, real and complex cases, scalar-loss gradients through a complete step,
and finite nonzero active parameter gradients. Compare against native fp64 at
relative L2 <= 1e-10, with exact-zero handling as above. Independently run
`jax.test_util.check_grads(..., order=2)` on scaled non-degenerate small cases
at rtol/atol 1e-6; finite-difference checks supplement, not replace, native VJP
comparison. Prove these controls fail if gradients are zeroed or conjugation is
removed. No host callback or traced-state mutation; JIT, vmap, pytrees and
checkpointed training must work. The current profile measures one all-ones
**state JVP** only; it is not this complete derivative certification.

## Hardware and performance

Name the exact GPU, CPU, software/driver versions and math modes before a
follow-up. Compare native and candidate on that same device. Preserve the CPU
fallback and existing supported backends. The paper abstract's Blackwell
speedups are not predictions for another GPU or for legoESM.

Run compilation separately, warm up, block on every result, run no concurrent
work in the timing allocation, retain every sample, and report median and
spread. Profile a separate window and report its overhead. Proposed acceptance:
>=10% median improvement of the complete targeted model step, no regression in
its p95, and all accuracy/AD/budget gates above. A faster kernel alone does not
pass. Report the measured dot fraction and infinite-acceleration ceiling
1/(1-p); for any finite kernel speedup s, whole-step speedup is at most
1/(1-p+p/s). A coupled production ESM claim additionally requires profiling
that actual coupled step; dry dycore and untrained SFNO profiles do not supply
its p. New compute remains a separately approved follow-up, not part of this
profile-only work unit.
