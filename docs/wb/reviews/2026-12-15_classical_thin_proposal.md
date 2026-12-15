# Thinned classical deck proposal — no training launch

Codex proposal only. VOTE-PENDING Claude/GLM for each detail below. Owner
already selected thinning, 2015--2019 training and untouched evaluation; the
owner retains the dycore/physics/trainable-set decision. No SPEEDY switch.
This proposal is independent of unmeasured GPU performance; no GPU-hours
estimate for training may be inferred from October's timing.

New file beside v9: `spectral_t63_cam6_tier3_v10_thin_proposal.yaml`.
v9 is byte-unchanged. The only parsed-key differences are:

| Field | v9 | Thin proposal | Codex reason |
|---|---|---|---|
| train_windows | Full 2015--2019 calendar | First calendar day of each month in each of 2015--2019 | 60 seasonal scenes, no random-date ambiguity, four diurnal ICs per day |
| n_epochs | 4 | Maximum 12 | Three complete passes per existing curriculum stage, enough final-stage checkpoints to test a plateau |
| n_val_windows | Absent (trainer resolves 0) | 24 | Run the deck's existing held-out validation; a validation block alone does not enable scoring |

Same train years, 6 h cadence, leads `[6,12,24,72]`, loss and curriculum,
optimizer, learning rate, 200-step warmup, parameter choices, head/embedding,
physics and geometry. Same validation year 2014, 24 initializations every
360 h; same evaluation year 2020, untouched. Thinning does not remove any
trainable leaf. All zero/inert-gradient failures still stop for the owner.

The calendar design contains 60 days = 240 ICs per pass, at most 2,880
optimizer updates at grad_accum=1 in the column-sharded single-sample lane.
These are planned counts, to be verified against the production indexer.
Targets may use the following days through 72 h; "60 days" describes the IC
deck, not the total number of distinct ERA5 analyses read. Leap-year offsets
are explicit. Repeated passes are not additional independent scenes.

## Proposed stop rule (not implemented in the trainer)

Use the existing epoch checkpoints and `training_history.jsonl`. The current
trainer has no automatic plateau stop; a supervisor/manual check is required
before launch. Do not invent inert YAML stop keys or represent this prose as
an installed controller. Never launch ten afterany-linked jobs in advance.

1. Rehearse the unchanged production eight-step gradient gate on this deck;
   any inert or nonfinite leaf stops for the owner, with no automatic freeze.
   No plateau decision before the 72 h curriculum stage has completed its
   first two epochs (epoch 11 of 12, human one-based numbering).
2. Score the same 24 validation ICs with the full `[6,12,24,72]` loss after
   every epoch. The production validation path already uses the last stage's
   loss, regardless of the current training stage. Never compare changing
   training objectives as a validation plateau. Do not select on 2020.
3. Let `V_e` be that fixed validation loss and `B_e=min(V_1,...,V_e)`.
   Stop at an epoch checkpoint when both `(B_(e-2)-B_e)/B_(e-2) < 0.005`
   (positive finite denominator required) and every physical trainable scalar
   has `abs(p_e-p_(e-1))/(hi-lo) < 0.001` on each of the last two transitions.
   Reached only at epoch 11 or later under rule 1. Negative/nonfinite losses
   or absent/degenerate parameter bounds withhold a plateau verdict.
4. The parameter test must include every trained array entry with a physical
   bound. The head and spatial embedding are unbounded learned arrays; for
   each such leaf require `norm(x_e-x_(e-1))/max(norm(x_(e-1)),1) < 0.001`
   on both transitions. Do not use the history's physical-parameter map alone:
   it omits the head/embedding. Read the matching complete checkpoints.
5. Hard stop at 12 completed epochs, even without a plateau. Stop immediately
   on any nonfinite loss/gradient or the existing gradient gate failure. Keep
   the complete optimizer/schedule checkpoint at every stop. Score the best
   validation checkpoint; ties retain the earlier checkpoint. Report to the
   owner before extending or changing the deck. A wall-time interruption is
   resumable progress, not a plateau or an invitation to restart the schedule.

Vote slate: one day/month; month starts; max 12 epochs; enable 24 existing
validation ICs; no stop before epoch 11; two transitions; 0.5% best-validation
improvement; 0.1% bounded-parameter movement; 0.1% unbounded-leaf relative norm
with denominator floor 1; earlier-checkpoint tie; keep empty production JIT
cache until its independent vote. Codex votes YES to each. VOTE-PENDING:
Claude / GLM for each. None is a majority or production approval.

UNVERIFIED: actual GPU time at each curriculum stage; sample-cache availability;
the total live scalar count; the head/embedding contribution to convergence;
plateau-controller implementation. Dual review PENDING. No training launched.
