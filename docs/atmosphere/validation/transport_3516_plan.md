# Theta transport regression experiment (PR 3516)

Pre-registration, before new measurements. Baseline revision: b369de6348.
All execution uses scheduled CPU workers, float64 precision policy, mass fixer
and damping of balanced flow off. No production default is changed in this lane.

## Controlled attribution

Run the sound-damping and full-split test files on the head and on two isolated
controls. Control C changes only theta_vertical_transport to centred. Control H
removes only the added heat increment from the theta update. Preserve original
tests and tolerances. C passing and H failing attributes it to transport; both passing attributes
it to heat conditional on upwind3. The centred branch has no upwind heat.
A heat-with-centred arm would not be a defined production configuration. Record each energy rate and the first nonfinite sound sample.

## A: acoustic stability

Use the sound test's T10, 20-level, alternating vertical velocity (1e-3 m/s),
flat dry rest state. Compare centred, upwind3, and upwind3 without heat, at
sound_damping=0.1 and 0.0. Following independent review, before execution,
replace the phase-sensitive final-sample criterion with a finite-horizon
maximum: scan upward in Courant from 0.1 to 1.2, then bisect the first
unstable interval over 2000 substeps. All samples must be finite and their
maximum amplitude at most 1000 times the true initial amplitude (before any
substep). Bracket to 1e-4 in Courant; this is a measured finite-horizon bound,
not an exact theorem. At 0.999 of the filtered guard also require final
amplitude smaller than its true initial amplitude. Report both endpoints,
seconds, and the model's refusal bound. A smaller measured stable
bound than the existing refusal bound requires a code fix, with a failing
regression. A nonfinite state only beyond an already refused bound does not
establish a smaller stable step. Keep the existing linear amplification test
on the form for which it was derived if nonlinear growth makes it inapplicable;
add a check of the new default below and above its refusal boundary.

## B: integrator ordering

Balanced 20 m/s flow, T10, 10 levels, 12 acoustic substeps, explicit and implicit
vertical acoustics. For each of the same three theta variants, measure the
one-step energy rate at dt=5 and 2.5 s, and total energy drift over 600 and
7200 s at dt=5 s. Use the existing probe's total energy (internal + kinetic +
potential), divided by area and elapsed time. Also report dry-mass residual and
maximum vertical wind. Check dt=2.5 s at 600 s to distinguish a transient from
a time-splitting error. Smaller absolute energy drift is the energy ranking;
finite survival and convergence must be stated separately. Do not select or
change an integrator default based on a single-step signed inequality.

## Acceptance

Both original files pass without weakened tolerances; theta transport tests
pass; repository guards pass. New conservation controls must have nonzero
exchange and fail under the planted missing-return defect. Record unresolved
physical budgets rather than presenting a proxy as exact total conservation.
Claude and GLM review the final implementation; check each finding against
source or a discriminating measurement. All measured numbers retain revision,
configuration, precision and worker provenance in logs.

## Instrument review disposition, before execution

Accepted: true sample-zero norm; phase-independent maximum over 2000 steps;
explicit resolved-config assertions and logs; cache clearing and trace-count
control for the missing-heat patch; restore precision policy; explicit zero
sound damping in balanced flow; report alternative interface-averaged vertical
KE and floating-point energy resolution.

Refuted: silent config-key filtering -- `_config_kwargs` forwards every allowed
key directly into the config constructor, which rejects unknown fields.
Refuted: a reused inner acoustic executable -- acoustic kernels are not jitted;
model step's static cache key includes each newly constructed model instance.
Cache clearing remains a useful additional ablation control.
Refuted: an infinite bound silently skips the filter's guard -- infinity is the
existing documented no-filter contract; the revised measurement explicitly
asserts finite bounds for positive damping and infinity for zero damping.
The requested small-amplitude test flow is retained. A different 1 or 10 m/s
flow would measure a different nonlinear stability question.
