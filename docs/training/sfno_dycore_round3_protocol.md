# SFNO handoff round 3 — pre-registered scope (2026-12-15)

Owner authorizes a–d in handoff/review_requests.md and brief.md. All compute
uses SLURM. No generation/remap, medium training, benchmark, push or PR launch.
Claude + GLM review is requested after a–d; do not execute reviewers this round.
Detail choices below are candidates: Codex YES, Claude PENDING, GLM PENDING.
No majority is claimed and no new training code runs on GPU before review.

## a. Same-GPU determinism check

One short GPU allocation, two successive fresh Python processes, unchanged
round-2 evaluator and trainer frozen from this protocol commit; checkpoint B
(epoch_0041.eqx), val_dTm2 (23 starts), single inference, same sealed round-2
run/data views. Choose this arm because it had the largest reported legacy ps
difference (0.0002670809751634806 Pa). Transform environment unset, same as R2.
Record GPU UUID/hardware, software, code/checkpoint/grid/sample content hashes
and SLURM receipts. Verify round-2 manifest before/after via CPU content audit.
No trace observer or changed inference/scoring. Timing is descriptive only.

Registered statistic: per-channel absolute RMSE difference between repetitions,
and difference / abs(repetition 1 RMSE); exact equality and the existing strict
rtol=1e-12, atol=0 replay criterion. Compare each channel's repeat difference
to its legacy-vs-round2 difference. A nonzero repeat difference demonstrates
run-to-run variability in this configuration; repeat differences at least as
large as historical drift support its scale as a possible explanation. Exact
repeats refute observing such a floor here, not all GPU nondeterminism. Two
runs cannot estimate a distribution or establish the historical drift's cause.
Report all channels in CSV and physical-unit variable panels, no mixed-unit max.

## b. Candidate date manifest (CPU only)

Reuse existing 1940-01-01 inclusive to 2024-01-01 exclusive source interval,
trainer validation years 1958/1978/1998/2018 and test years 1959/1979/1999/2020.
Exactly 10,000 unshifted TRAIN starts, plus 50 per dT=-4,-2,+2,+4 K (200).
All existing base/shifted validation/test stores, including valyears directories,
are inventoried separately with source paths/hashes; no held-out data generated
or field arrays opened. Identical timestamps for augmentations are explicit
paired variants, not independent samples. Use 200 distinct selected base starts
as augmentation parents. Min 48 h applies to distinct parent times, including
cross-split boundaries; retained legacy exceptions, if any, are reported.

Candidate detail algorithm: distribute counts across 76 training years with
yearly totals differing by at most one; rotate remainder months across years.
Within each month spread timestamps over its interior, at least 72 h from
month boundaries, rotating through all 24 analysis hours and enforcing >=48 h.
The 72 h margin also excludes a 3 h target from a held-out year with >=48 h
clearance. Select 200 evenly spaced base indices; interleave shifts. Report
exact year/month/season/hour counts for base, each shift and held-out splits;
minimum/quantiles/histograms of unique-parent gaps and cross-split clearance.
Check balance, counts, split inheritance, duplicate keys and planted leakage,
short-gap and changed-hash violations. Inspect expected ERA5 daily source paths
(existence only, no source fetch); missing/unreadable files remain visible and
block any generation launch. Hour/level/content coverage remains unverified.
Figure: counts by year/month/hour and gap histogram, Okabe–Ito, sample counts,
units. Spacing and balance do not establish statistical independence.

## c. Step-level trainer checkpoints (code + SLURM CPU tests only)

Reuse shared atomic save_checkpoint/load_checkpoint and existing optimizer
(the schedule step counter is part of opt_state). Retain epoch checkpoint
format for evaluator/legacy compatibility. Candidate explicit opt-in cadence:
--checkpoint-every-steps (0 retains legacy epoch-only behavior), production
launcher passes CHECKPOINT_EVERY_STEPS explicitly. New format contains model,
full optimizer, epoch, next batch/sample position, exact permutation, shuffle
RNG state, accumulated losses, global step and run identity. Deterministic
SFNO has dropout=0 and no post-initialization JAX RNG use. Save seed + epoch
PCG64 state/order rather than introducing a different shuffle or schedule.
One atomic rolling checkpoint, epoch checkpoints retained. Resume selects most
advanced consistent state, rejects bad identity/position/order/corruption,
never silently falls back past an invalid partial file. Partial checkpoint at
last batch reruns validation before publishing epoch state. Metrics repair must
avoid duplicate completed epochs after interruption; wall time is not parity.

Registered gate: tiny actual SFNO, x64, same total epochs/schedule/batch order;
interrupt after saved batch including epoch-final and later-epoch boundaries,
resume, compare every model/optimizer leaf and all losses exactly with the
uninterrupted run. Planted optimizer reset, order/position/RNG/identity changes
must fail parity or validation. Test legacy resume and single precision too.
Write reload parity figure + exact leaf/loss differences; no model architecture,
loss, normalization, physics, or conservation calculation changes.

## d. Pilot specifications only

Write generation/remap (~20 starts) and width256/8-block subset-training pilot
specs with exact candidate counts, optimizer-step budget, synchronized timing,
bytes, memory, finite/nonzero gradients, reload parity and native budget gates.
Explicit confirmation/refutation criteria and unresolved production precision,
source availability, date-manifest ingestion and fp32-fix gates. No pilot runs.
Review both code and spec before either launch; no full 10,200-start campaign.

## Implementation correction before date-manifest production

CPU 29754570's planted-instrument suite rejected the first date allocator:
nearest-hour rounding could put the final monthly timestamp past the 72 h
interior. No manifest/figures produced by that job. Correct the implementation
by reserving 49 h per remaining rotating-hour start and projecting each target
onto the feasible hour lattice. Keep the 48 h minimum, 72 h boundary margin,
counts and hour balance unchanged. This is a feasibility bug, not a relaxed bar.

Before producing the manifest, replace the proposed every-fourth-index shifted
selection: a ~201-index stride can alias the base's rotating 24-hour sequence.
Candidate selection instead uses scipy's assignment solver: 50 slots per shift,
each with a fixed cyclic hour and season, matched to 50 distinct training years;
exclude all already used parent timestamps. Minimize a cost preferring less-used
years across shifts, then distance to an evenly spaced index target. This keeps
200 distinct parents; per shift hour counts are 2/3, season counts 12/13 and
yearly counts 0/1. Exact monthly counts are reported, not forced equal for N=50.
These are pending detail votes, not an independence claim. New control asserts
these balance properties before exporting any dates.

## Receipts / deviations to review

- GPU 29754379 failed before inference: this venv has no pip module, so its
  software-record command aborted after 4 s. GPU 29754416 is the only allocation
  that performed inference: importlib.metadata recorded package versions; both
  fresh evaluator processes completed (3:30 allocation). Frozen evaluator and
  trainer, checkpoint, run and statistics hashes match before/after. The failed
  allocation is retained, not counted as a successful repeat.
- Fresh data-content hashes were not read immediately before these repeats.
  The CPU audit compares post-repeat content to round-2's pre/post manifest;
  it cannot exclude a transient concurrent modification restored before audit.
  This is a timing deviation from the proposed fresh pre/post data audit,
  disclosed separately from the unchanged code/checkpoint pre/post hashes.
- CPU 29754407 passed 16 trainer/evaluator tests. A stronger actual reset-Adam
  trajectory violation was then added; CPU 29754693 retests that candidate.
- CPU 29754570 failed 1/2 instrument tests before any date manifest or repeat
  summary was produced. CPU 29754695 retests the feasible date allocation,
  balanced shifts and all analysis/figures. Retain the failed receipt.
- CPU requests were reduced while pending to 8 GiB and 10 min (tests) /20 min
  (analysis), based on the prior suite's measured ~2.1 GiB and 1:27 runtime.
  No scientific configuration changed. Other jobs were neither modified nor
  cancelled. The global running GPU count was below five at submission.

CPU 29754695 rejected the corrected allocator before export because its
feasible-bound calculation can return a NumPy integer, which datetime64 does
not accept as the scalar constructor argument. Convert explicitly to Python
int; no date-selection rule or acceptance criterion changes. CPU 29754693
passed all 16 trainer/evaluator tests in 81.60 s, including actual reset-Adam
model-trajectory failure and fp64-only floating checkpoint leaves.

CPU 29754896 passed both numerical instrument tests (5.43 s), then spent its
allocation in the serial per-file source-archive stat audit before export.
Cancelled only this task's job; no numerical failure or missing file inferred.
Replace 70,001 individual stat calls with per-directory scandir name/type
inventories. Direct regular files count present, absent names missing; symlink
targets and unreadable directories remain explicitly UNMEASURED. No source
bytes are fetched and no link is followed to claim availability. New planted
regular/missing/symlink/unreadable controls test the labels. This changes the
availability instrument only; all selection/spacing/count bars stay fixed.
Any missing OR unmeasured source blocks generation until resolved in review.
Detail proposal Codex YES / Claude PENDING / GLM PENDING.

First exported candidate (CPU 29755197, retained at round3/dates.json): base
season counts 2501 DJF /2491 MAM /2500 JJA /2508 SON. Refine before final
review: each eligible year has 132 starts except 32 years with131; distribute
those 32 omitted starts eight per season, rotating among its months. New hard
checks require exactly2500/season and monthly counts differing by at most one,
retaining all prior year/hour/spacing/boundary checks. This is a stricter
post-candidate selection revision, pre-registered here before its final run;
not a claim that the first candidate met exact seasonal balance.

The first held-out metadata inventory looked only for Zarr v2 root metadata,
so its maps were empty for actual v3 stores. Correct to hash v2/v3 metadata
including relative names (zarr.json at group/array levels); empty inventories
fail. A changed-v3-content planted control checks the new hash. No weather
field chunks are read for this manifest inventory. The repeat audit separately
retains its FULL content checks. Export final dates to round3/dates_final/,
preserving the first candidate. Use log-spaced gap histogram bins so normal
2–3 day gaps remain visible alongside held-out-year gaps; no statistics change.
Detail proposals still Codex YES / Claude PENDING / GLM PENDING.
