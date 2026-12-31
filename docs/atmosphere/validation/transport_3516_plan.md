# Theta transport regression experiment (PR 3516)

Pre-registration, before new measurements. Baseline revision: b369de6348.
All execution uses scheduled CPU workers, float64 precision policy, mass fixer
and damping of balanced flow off. No production default is changed in this lane.

## Controlled attribution

Run the sound-damping and full-split test files on the head and on two isolated
controls. Control C changes only theta_vertical_transport to centred. Control H
removes only the added heat increment from the theta update. Preserve original
tests and tolerances. C passing alone attributes the regression to transport;
H passing alone attributes it to heat; both passing requires an interaction
measurement. Record each energy rate and the first nonfinite sound sample.

## A: acoustic stability

Use the sound test's T10, 20-level, alternating vertical velocity (1e-3 m/s),
flat dry rest state. Compare centred, upwind3, and upwind3 without heat, at
sound_damping=0.1 and 0.0. Scan/bisect the stable Courant boundary over 200
substeps. Define finite-horizon stability before seeing results: all samples
finite and the final wave amplitude no more than e times its initial value.
Bracket the boundary to 1e-4 in Courant number; report the definition and both
endpoints, seconds, and the model's refusal bound. A smaller measured stable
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
