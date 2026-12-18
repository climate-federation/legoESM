# MPAS auto → AS83 (#2977)

Owner-approved 2026-12-18. Preregistered before measurement.

## Measurement contract

Report the signed area-mean surface-pressure-filter energy work [W m-2]
using the #2832 dry hydrostatic total-energy functional (`dycore_column_energy`,
TRiSK cell kinetic energy), differentiated by JVP. Positive adds energy.
Compare tendencies at pressure-filter scales 0, 0.5 and 1, all other settings
identical. Use production MPAS res6/CAM L32 and production-derived coefficient,
explicit fp64 policy, no mass or energy fixer. Restore the existing
`amip_runs/cam6_suite60/checkpoint_day_0005.npz` state, all stored tracers and
terrain, without initializing physics. This is a day-5 offline sample, not a
climate drift estimate or a restart compatibility certification.

Instrument controls: zero scale must give exact zero; half scale must give
half the work within the existing #2832 tolerances (rtol 1e-12, atol 1e-15).
JVP work must equal the analytic `(cp*T+KE)*d(dp)+phis*dps` rate to those same
tolerances. Air and water semi-discrete rates must close at 1e-12 of gross
filter transport, as in #2832; planted uncompensated tracer tendency must fail.
Finite positive/negative work outside roundoff confirms unresolved energy debt;
zero within roundoff refutes resolved debt for this sample only. No sink added.
Run paired one-step pressure scales 0/1 at production dt (112.5 s), report
energy and water inventory differences without imposing climate-skill gates.
Plot this real checkpoint sample separately from the supplied synthetic census.

## Resolution audit

The shared driver factory resolves MPAS auto once, before model construction.
The per-step, column and compiled consumers receive that model; none re-resolve
vertical form. MPAS production dispatches to `_run_column`; generic compiled
and per-step loops have no distinct MPAS auto policy. The generic low-level
resolver accepts auto only for its lat-lon config; MPAS auto there is rejected,
not resolved to legacy. Direct MPAS config legacy default remains explicit.

## Resolved deck diff

To be filled from the committed YAML inventory before the final commit.
