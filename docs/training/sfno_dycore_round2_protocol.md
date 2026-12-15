# SFNO review round 2 measurement protocol (2026-12-15)

Authorized scope: review_requests.md Review round 1 and the owner's explicit
follow-up: V4, coverage CPU float64 control, paired bootstrap for all five sets,
q tick labels, regenerated figures/numbers, commit and handoff update only.
No physics, evaluator, training or generation changes; no PR or push.

## Registered before jobs

- V4: existing evaluate_sfno_dycore_emulator.py, unmodified, single precision,
  3 h, 2 timing calls, pinned epoch_0059.eqx (A, no shifts) and epoch_0041.eqx
  (B, shifts). Copy each checkpoint and unchanged run.json/stats/metrics into
  a sealed run view containing only that checkpoint. Use --split all --data
  on a sealed symlink view of A's exact 23 base validation starts. Original
  runs/manifests remain untouched. CPU hashes every source file before/after.
- To obtain the requested start-paired bootstrap, score all five sets in the
  SAME ONE GPU job (two models x five sets). Existing legacy aggregates cannot
  supply per-start squared errors. A Python trace observer copies the existing
  evaluator's cumulative sums after each start, then differences them; it does
  not alter inference, masks, metric weights, sums or checkpoint loading.
  Aggregate reconstruction must match the saved scores. Shifted reruns must
  reproduce legacy scores; V4 A must reproduce its original 23-start score.
  B's legacy 31-start base score is expressly excluded.
- Report every channel's B-minus-A pooled area-weighted RMSE and paired
  percentile interval: 10,000 resamples of 23 whole starts with replacement,
  seed 20261215, central 95%, shared draw indices for A/B and channels within
  each set. Recompute sqrt(sum squared error / sum weight) for each resample;
  never average per-start RMSE. These are pointwise intervals, no multiplicity
  correction or causal augmentation claim. Negative delta favors B. Interval
  wholly negative/positive supports lower/higher error for these saved models;
  one crossing zero is unresolved. Unequal training epochs and normalization
  remain confounders. Shifted sets measure robustness, not general superiority.
- Coverage CPU control: reuse captured single-precision latitude weights and
  the exact input/target finite masks. Compare existing float32 broadcast-sum
  numerator/denominator against the identical calculation after float64 weight
  casting, including a fully finite surface-pressure field. Prediction errors
  are not recomputed or corrected. Float64 removes the excess if fully finite
  coverage is within 1e-12 of one while float32 reproduces the saved excess;
  otherwise rounding alone is refuted. Planted missing-cell control must
  decrease float64 coverage by that cell's analytically normalized weight.
- Non-vacuity: bootstrap known constant offset, swapped arms, mismatched start
  identity; observer toy loop and reconstructed sums; coverage missing cell.
  Run controls/tests via SLURM CPU, not on the login node.
- q labels: scientific notation, same kg/kg values and units. Existing plotter
  remains provisional; all five rows must pass its support/protocol checks.

Artifacts include source SHA, source content hashes, sample order, pinned
checkpoint hashes, evaluator hash, unchanged score JSONs, per-start sums,
coverage controls, bootstrap CSV, comparison PNG/PDF and summary numbers.
Detail implementation choices above are explicit Codex proposals for round-2
Claude + GLM review, not invented reviewer votes. The owner has authorized
these measurements with the existing evaluator; new analysis stays UNREVIEWED
until that requested review. No new GPU inference implementation is used.

Pre-implementation search: existing SFNO evaluator/plotter and tests have no
per-start error export or bootstrap; packages and scripts searched for bootstrap
and resample. Existing other-campaign bootstrap helpers target tower/site/block
statistics, not pooled channel RMSE; reuse NumPy and evaluator sums here.

CPU control correction, before reporting any result: first analysis job
29753774 rejected the coverage replay (max error 3.97364299e-8). The control
had divided each start's weight sum in float32, then averaged fractions;
the evaluator instead accumulates float32 broadcast sums into float64 and
only then divides by (N * float32 latitude-weight sum * longitude count).
The control now preserves that exact order and dtype; the float64 arm changes
only the latitude-weight dtype. A 6/7 planted regression distinguishes the
previous final-division rounding. No tolerance was relaxed and no GPU score
was changed. Both this correction and the original failed receipt belong in
round-2 review.

Legacy-reproduction deviation (post-run, explicitly not a passed gate): retry
29754030 passed 8 tests and the base controls, then rejected shifted legacy
RMSE replay at rtol=1e-12, atol=0 (first shifted set: largest absolute channel
difference 0.00022393, largest relative difference 1.31380108e-5). Cause is
UNEXPLAINED; do not infer a mechanism or legacy content identity. The strict
criterion remains unchanged and its failures are now exported per channel in
checks.json rather than stopping the requested fresh paired analysis. This
is a disclosed change to the registered procedure, NOT legacy reproduction
or an all-gates-pass claim. Only fresh scores enter the new five-set figure and
bootstrap; both arms share hashed data, evaluator, support and precision.
Current-score aggregate reconstruction and source-content checks still fail
hard. This distinction and the failed original replay require round-2 review;
all results remain PROVISIONAL / UNREVIEWED. No further GPU work or out-of-scope
investigation of legacy drift is undertaken.
