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
per batch/frequency, first over the directions of each cell and then, only
for cells that cannot repay themselves, over all active cells. Exclude dry and prescribed boundary cells, retain finite
input/positive weight/safe denominator rules. A net-negative frequency pool
cannot be both nonnegative and conserved: apply the same borrow to -E and
return the negative result rather than invent action. Above the tiny-pool
threshold the result is zero at zero pool total, so it is continuous there. Tiny pools
retain their signed input. This is a known behaviour difference from WADEN
clipping. The reused helper is piecewise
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

## Measured synthetic result (2026-12-18)

For the preregistered 512-bin, one-second cases, polar action creation was
+467582.265625 m4 s before closure and -0.015625 m4 s afterwards (initial
action 99954850682996.5 m4 s). Naive projection created
+1763770016612.4531 m4 s; conserving projection leaves -0.03125 m4 s residual
(initial post-source action 102864137226602.23 m4 s). The candidate residuals
are roundoff, not coupled skill measurements. Each frequency also closes in
variance; real shoreline loss and fixed boundary values remain unchanged.

Evidence is in campaign_2026-12-14/i2690/r2_tested_manifest.json,
r2_revert_combined_budgets.json, r2_candidate_budgets.json and r2_budgets.png
under the campaign log directory. The manifest records model/instrument
revisions, file hashes, precision and the corrected baseline provenance.
Independent reversions of wind, polar closure, projection and coastal remap
all fail their targeted tests. Initial projection/Stokes fixture API errors
are withdrawn as evidence; corrected independent reverts provide the results.

## Limited source step

The released source network asks for more than bins hold everywhere. Measured
with its trained weights on the NeuralSWM demo (Fujian coast, 1-2 January
2022, ERA5 wind 0-15 m/s, 1 h steps, 48 steps, 981 interior cells, float32):
every cell overdraws in some frequency at every step. Restarting each hour
from the analysed sea, the net request is -34 % of the sea's energy per step, and
the shortfall of the cell-frequency pools is 23 % of the sea's energy.

| Source step, free 48 h rollout | Wave-height RMSE, mean over hours | last hour |
| --- | --- | --- |
| repaid by the conserving borrow (d61705df00) | 1.953 m, energy negative | 1.832 m |
| limit per cell and frequency | 0.730 m | 0.734 m |
| limit per frequency-direction bin, hard | 0.269 m | 0.278 m |
| same, smooth, width 0.1 (default) | 0.269 m | 0.278 m |
| original clip after every step | 0.269 m | 0.278 m |
| persistence | 0.385 m | 0.562 m |

Each bin now gives at most what it holds. The sampled widths (0, 0.1,
0.5, 1, 2) change the mean RMSE by about 0.002 m or less. KNOWN DIFFERENCE from WADEN: at the default width a bin
keeps up to 1.25 % of its energy when the sink is within 5 % of emptying it;
`wave.physics.sink_limit_width = 0` is the WADEN clip. Sinks beyond that band
still have zero gradient: the bin is empty either way.

With `audit_clipping=True` the audit reports `source_variance` (applied) and
`source_unmet_variance` (requested but not available). The transport steps
keep the conserving borrow.

Final targeted regression: 23 passed; actual coupled integration: 2 passed.
Latest runs across 34 modules: 953 passed, 1 skipped (optional external
NeuralSWM reference), and one unrelated inline-coefficient ratchet failure in
si3_orca2_state.py, reproduced on merged main f8e60a3771. The other four
required CI ratchets pass. Ruff F821/F401 passes on every touched Python file.
Claude/GLM review and detail votes follow implementation per the unit brief.
