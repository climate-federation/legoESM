# PR 2690 round 2: preregistered action budget

Before measurement: tests/wave/unit/test_action_budget_round2.py defines
synthetic fp64 single-step cases, no oracle/skill claim. Budget outputs are
variance integral [m4] and wave action integral E/(2 pi f) [m4 s]. Confirm
closure if relative change is at most 64 fp64 eps; refute otherwise. Run the
same committed tests before and after each fix. Polar cases exercise all
three flux schemes with/without all-wet shoreline handling and both signs;
projection includes a net-negative cell, fixed boundary and excluded dry cell.
Each frequency must close independently, so variance and action both close.
Each regression must fail against its separately reverted fix.

Search before build: core/conservation.py has conservative_positive_clip and
its global wrapper; the former's weighted trailing-axis borrowing is reused
per batch/frequency. Exclude dry and prescribed boundary cells, retain finite
input/positive weight/safe denominator rules. A net-negative frequency pool
cannot be both nonnegative and conserved: keep its signed input rather than
invent action; tiny pools also retain their signed input. This is a known
behaviour difference from WADEN clipping. The reused helper is piecewise
differentiable (max/clip), like the existing projection; no new state threshold
or smoothing parameter is introduced. Test finite nonzero derivatives through
borrowing and numerical forward/reverse gradients away from switch points.
Boundary replacement and shoreline absorption precede borrowing; neither is
restored. No borrowing between frequencies or ensemble members.

The historical audit_clipping output is potential variance creation by a
naive clip, not action and not actual creation after conserving projection.
Two-way wave/ocean momentum and energy exchange remains an explicit HOLD;
this unit does not claim coupled budget closure. Defaults/tunables unchanged.
Wet-only Stokes remapping reuses grid_remap.masked_conservative_mean, including
its existing zero result at no wet overlap; no fallback prescribed drift.
