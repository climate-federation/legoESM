# Thinned classical deck proposal — no training launch

Codex proposal only. VOTE-PENDING Claude/GLM for each detail below. Owner
already selected thinning, 2015--2019 training and untouched evaluation; the
owner retains the dycore/physics/trainable-set decision. No SPEEDY switch.
This proposal is independent of unmeasured GPU performance; no GPU-hours
estimate for training may be inferred from October's timing.

New file beside v9: `spectral_t63_cam6_tier3_v10_thin_proposal.yaml`.
v9 is byte-unchanged. The sampling/validation differences are:

| Field | v9 | Thin proposal | Codex reason |
|---|---|---|---|
| train_windows | Full 2015--2019 calendar | One staggered calendar day of each month in each of 2015--2019 | 60 seasonal days, four diurnal ICs per day; stagger prevents repeated month-start sampling |
| n_val_windows | Absent (trainer resolves 0) | 24 | Run the deck's existing held-out validation; a validation block alone does not enable scoring |

The proposal also explicitly spells `warm_rain_scheme: kk2000` under the
Morrison fixed parameters. This records the existing v9 classical factory
pin; it does not select the generic mg default or change the warm-rain law.
The sampling-diff test normalizes that inherited spelling before comparing
the other keys. The owner holds v9 unchanged, including its pre-existing
missing explicit spelling; the all-decks naming assertion is therefore a
known exception in profile checks, not a passed check.

Same train years, 6 h cadence, leads `[6,12,24,72]`, loss and curriculum,
optimizer, learning rate, 200-step warmup, parameter choices, head/embedding,
physics and geometry. Same validation year 2014, 24 initializations every
360 h; same evaluation year 2020, untouched. Thinning does not remove any
trainable leaf. All zero/inert-gradient failures still stop for the owner.

The calendar design contains 60 days = 240 ICs per pass, at most 960
optimizer updates at grad_accum=1 in the column-sharded single-sample lane.
The production indexer verifies the planned IC count. Four epochs and the
four existing curriculum stages are retained. The cosine schedule contracts
with the smaller total update count; keeping the peak LR and 200-step warmup
does not preserve the old learning-rate sequence. This is a new proposal,
not an isolated sampling-only experiment.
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
   The proposed supervisor must also preserve the initial parameter checkpoint
   and score a baseline `V_0` with the exact fixed validation loss **before
   the first optimizer update**. The current trainer does not emit that
   baseline automatically. Without it, withhold early stopping.
2. Score the same 24 validation ICs with the full `[6,12,24,72]` loss after
   every epoch. The production validation path already uses the last stage's
   loss, regardless of the current training stage. Never compare changing
   training objectives as a validation plateau. Do not select on 2020.
3. Let `V_e` be that fixed validation loss and `B_e=min(V_0,...,V_e)`.
   Stop at an epoch checkpoint when both `(B_(e-2)-B_e)/B_(e-2) < 0.005`
   (positive finite denominator required) and every physical trainable scalar
   has `abs(p_e-p_(e-1))/(hi-lo) < 0.001` on each of the last two transitions.
   Evaluate only after two completed epochs (epoch 2, human one-based), using
   initial -> epoch 1 -> epoch 2 checkpoints for the first decision.
   Negative/nonfinite losses
   or absent/degenerate parameter bounds withhold a plateau verdict.
4. The parameter test must include every trained array entry with a physical
   bound. The head and spatial embedding are unbounded learned arrays; for
   each such leaf require `norm(x_e-x_(e-1))/max(norm(x_(e-1)),1) < 0.001`
   on both transitions. Do not use the history's physical-parameter map alone:
   it omits the head/embedding. Read the matching complete checkpoints.
5. Hard stop at 4 completed epochs, even without a plateau. Stop immediately
   on any nonfinite loss/gradient or the existing gradient gate failure. Keep
   the complete optimizer/schedule checkpoint at every stop. Score the best
   validation checkpoint; ties retain the earlier checkpoint. Report to the
   owner before extending or changing the deck. A wall-time interruption is
   resumable progress, not a plateau or an invitation to restart the schedule.

An early stop can precede the 24/72 h training stages; it still judges the
same full-horizon validation objective. That is an explicit consequence of
the proposed saturation rule, not evidence that the later stages cannot help.
No such early termination is authorized for production by this document.

Vote slate: one day/month; month starts; retain max 4 epochs; enable 24 existing
validation ICs; preserve initial checkpoint and full-horizon `V_0`; no stop
before epoch 2; two transitions; 0.5% best-validation
improvement; 0.1% bounded-parameter movement; 0.1% unbounded-leaf relative norm
with denominator floor 1; earlier-checkpoint tie; keep empty production JIT
cache until its independent vote. Codex votes YES to each. VOTE-PENDING:
Claude / GLM for each. None is a majority or production approval.

Codex revision before review: the first draft proposed 12 epochs to create
more within-stage checkpoints. Withdrawn: that triples the thin deck's maximum
update/forecast work. Retain four and use an explicit baseline for the plateau
test. Old draft numbers are not the current recommendation.

UNVERIFIED: actual GPU time at each curriculum stage; full thin-deck cache coverage;
gradient reachability of the candidate scalars; the head/embedding contribution to convergence;
plateau-controller implementation. Dual review PENDING. No training launched.

## B-majority revision — 2026-12-18

Claude B + GLM B overturn the author's original month-start A vote; Codex now
accepts B. This is reduced-budget training. With 240 instead of 7292 ICs/pass
and 960 instead of 29168 maximum updates, expect undertraining relative to v9.
The unchanged held-out validation/evaluation defines the same yardstick, not
a promise of unchanged evaluation skill. No production training approval.

Exact deterministic proposal: for zero-based month index `k=12*(year-2015)+month-1`,
choose day-of-month `1 + (11*k) % 28`. All dates exist, leap-year day-of-year
offsets are explicit, 60 distinct windows remain. Codex vote YES to this detail;
Claude/GLM VOTE-PENDING for the exact rule. The broad B revision already has
a majority. All other unvoted stop-rule choices remain VOTE-PENDING.
